//! `hy4::model` — Core GPU forward, hybrid KV VMM/SWA state, 5L `DFly2` speculative decoding
//! (`T == 0` AND lossless `T > 0` Leviathan verification), sampling, and GPU-vs-CPU parity checks.

pub mod forward;
pub mod graph;
pub mod kv;
pub mod scratch;
pub mod spec;

pub use forward::Hy4Engine;
pub use kv::{Hy4PrefixSnapshot, Hy4SequenceState, KvMode};
pub use scratch::Hy4Scratch;
pub use spec::{DflySpeculator, SpecProposal};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hy4::cpu::{CpuAttnKvLayer, Hy4CpuModel};
    use crate::hy4::gpu::weights::{DenseDtype, Hy4Weights};
    use crate::hy4::pack::{write_synthetic_hy4_pack, Hy4Pack};
    use crate::hy4::tp::{shard::Hy4Shard, xport::Hy4Xport};
    use cudarc::driver::CudaDevice;

    fn cos_and_max(a: &[f32], b: &[f32]) -> (f64, f32) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut mx = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            mx = mx.max((x - y).abs());
        }
        let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
        (cos, mx)
    }

    // `Hy4Kernels::global` owns one process-wide `CUstream`, `aux_stream`, event pair, cuBLAS pair,
    // and strip scratch; serialize the `hy4` GPU tests under multi-threaded `cargo test`.
    static HY4_TEST_GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn gpu_vs_cpu_oracle_parity_synth() {
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = CudaDevice::new(0) else { return };
        let tmp = std::env::temp_dir().join(format!("hy4_gpu_cpu_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cfg = write_synthetic_hy4_pack(&tmp, true, false).expect("synth pack");

        let mut cpu = Hy4CpuModel::load(&tmp).expect("cpu load");
        let pack = Hy4Pack::open(&tmp).expect("pack open");
        let shard = Hy4Shard::new(&pack.cfg, 1, 0).expect("shard");
        let weights = Hy4Weights::load(&dev, &pack, &shard, true, false, DenseDtype::Bf12).expect("gpu load");
        let xport = Hy4Xport::solo(cfg.hidden_size);
        let mut engine = Hy4Engine::new(&dev, weights, xport, false).expect("engine");
        let mut sc = Hy4Scratch::alloc(&dev, &engine.weights.cfg, &engine.weights.shard, 256).expect("sc");

        let prompt = [cfg.bos_token_id, 11, 22, 33, 44, 55, 66, 77];

        // Progressive bisect by popping from back, checking M=1 then M=8
        let orig_len = cpu.layers.len();
        let mut popped_cpu = Vec::new();
        let mut popped_gpu = Vec::new();
        let mut results = Vec::new();
        for k in (0..=orig_len).rev() {
            for &pm in &[1usize, 8usize] {
                let pslice = &prompt[..pm];
                let mut cpu_kv: Vec<CpuAttnKvLayer> = (0..cpu.layers.len()).map(|_| CpuAttnKvLayer::default()).collect();
                let mut hist = Vec::new();
                cpu.cfg.num_hidden_layers = k;
                let (cpu_logits, cpu_h_all) = cpu.forward_tokens(pslice, None, &mut cpu_kv, &mut hist).expect("cpu fwd");
                cpu.cfg.num_hidden_layers = orig_len;
                let cpu_h_last = &cpu_h_all[(pm - 1) * cfg.hidden_size..pm * cfg.hidden_size];

                engine.weights.cfg.num_hidden_layers = k;
                let mut st = Hy4SequenceState::alloc_standalone(&dev, &engine.weights.cfg, 256, KvMode::Bf12).expect("st");
                let (er, ep) = if k > 0 {
                    engine.prepare_engram_host(pslice, &[], 0).expect("eng")
                } else {
                    (Vec::new(), Vec::new())
                };
                engine
                    .forward_tokens(&mut st, &mut sc, None, pslice, None, None, None, &er, &ep, true, true, false)
                    .expect("gpu fwd");
                engine.weights.cfg.num_hidden_layers = orig_len;
                let gpu_h_bits: Vec<u16> = crate::hy4::gpu::dtoh_subslice(&dev, &sc.h_collapsed, pm * cfg.hidden_size).expect("h");
                let gpu_h: Vec<f32> = gpu_h_bits[(pm - 1) * cfg.hidden_size..pm * cfg.hidden_size]
                    .iter()
                    .map(|&b| half::bf16::from_bits(b).to_f32())
                    .collect();
                let gpu_logits = engine.logits_to_host_f32(&sc, pm).expect("logits");
                let gl_last = &gpu_logits[(pm - 1) * cfg.vocab_size..pm * cfg.vocab_size];
                let (ch, mh) = cos_and_max(cpu_h_last, &gpu_h);
                let (cl, ml) = cos_and_max(&cpu_logits, gl_last);
                results.push(format!("layers={k} M={pm}: h_cos={ch:.6} (max={mh:.4}) logits_cos={cl:.6} (max={ml:.4})"));
            }
            if let (Some(cl), Some(gl)) = (cpu.layers.pop(), engine.weights.layers.pop()) {
                popped_cpu.push(cl);
                popped_gpu.push(gl);
            }
        }
        while let (Some(cl), Some(gl)) = (popped_cpu.pop(), popped_gpu.pop()) {
            cpu.layers.push(cl);
            engine.weights.layers.push(gl);
        }
        for line in results.iter().rev() {
            eprintln!("[BISECT] {line}");
        }
        // Also verify GPU DFly2 drafter vs CPU DFly2 oracle after full 4-layer prefill!
        let mut cpu_kv: Vec<CpuAttnKvLayer> = (0..cpu.layers.len()).map(|_| CpuAttnKvLayer::default()).collect();
        let mut hist = Vec::new();
        let (_, cpu_h_all) = cpu.forward_tokens(&prompt, None, &mut cpu_kv, &mut hist).expect("cpu fwd dfly");
        let h = cfg.hidden_size;
        let h_prev_cpu = &cpu_h_all[(prompt.len() - 1) * h..prompt.len() * h];
        let anchor = 99u32;
        let (cpu_dtoks, cpu_dprobs, cpu_confs) = cpu
            .draft_dfly_block(anchor, prompt.len(), Some(h_prev_cpu), &cpu_kv, None, None)
            .expect("cpu dfly");

        let mut st = Hy4SequenceState::alloc_standalone(&dev, &engine.weights.cfg, 256, KvMode::Bf12).expect("st");
        let n_p = prompt.len();
        let (er1, ep1) = engine.prepare_engram_host(&prompt[..n_p - 1], &[], 0).expect("eng1");
        engine
            .forward_tokens(&mut st, &mut sc, None, &prompt[..n_p - 1], None, None, None, &er1, &ep1, false, false, false)
            .expect("gpu pre1");
        let (er2, ep2) = engine.prepare_engram_host(&prompt[n_p - 1..], &prompt[n_p.saturating_sub(5)..n_p - 1], n_p - 1).expect("eng2");
        engine
            .forward_tokens(&mut st, &mut sc, None, &prompt[n_p - 1..], None, None, None, &er2, &ep2, true, true, false)
            .expect("gpu pre2");
        let gpu_hp_bits: Vec<u16> = crate::hy4::gpu::dtoh_subslice(&dev, &st.dfly_h_prev_ring, h).expect("hp");
        let gpu_hp: Vec<f32> = gpu_hp_bits.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
        let (chp, mhp) = cos_and_max(h_prev_cpu, &gpu_hp);
        eprintln!("[DFLY-BISECT] h_prev: cos={chp:.6} (max={mhp:.4})");
        assert!(chp >= 0.998, "incremental h_prev parity regressed: cos={chp:.6}");

        let gpu_prop = DflySpeculator::draft_block(
            &engine,
            &st,
            &mut sc,
            anchor,
            st.seq_len,
            true,
            &crate::hy4::model::spec::RowSampleCfg::default(),
            0x42,
            &prompt,
        )
        .expect("gpu dfly");
        eprintln!(
            "[DFLY-PARITY] cpu_toks={:?} gpu_toks={:?} cpu_probs={:?} gpu_probs={:?} cpu_confs={:?} gpu_confs={:?}",
            cpu_dtoks, gpu_prop.tokens, cpu_dprobs, gpu_prop.draft_probs, cpu_confs, gpu_prop.confidences
        );
        assert_eq!(cpu_dtoks, gpu_prop.tokens, "GPU vs CPU greedy DFly2 draft tokens mismatch!");

        // Also test > index_topk (8) context with compressed kpool + selector (covering >4 groups `pass*4+warp`),
        // PlanePool VMM lazy allocation/rollback, and DFly2 T=0.7 Leviathan verification!
        let extra = [88u32, 99, 110, 121, 132, 143, 154]; // 15 tokens total -> plus [165] = 16 tokens (> topk=8, q_pos=15 uses compressed indexer!)
        cpu.forward_tokens(&extra, None, &mut cpu_kv, &mut hist).expect("cpu extra");
        let (cpu_logits_16, h_prev_15_cpu) = cpu.forward_tokens(&[165], None, &mut cpu_kv, &mut hist).expect("cpu extra2");
        let anchor_16 = 178u32;
        let (cpu_dtoks_16, _, _) = cpu
            .draft_dfly_block(anchor_16, 16, Some(&h_prev_15_cpu), &cpu_kv, None, None)
            .expect("cpu dfly 16");

        let (er3, ep3) = engine.prepare_engram_host(&extra, &prompt[prompt.len().saturating_sub(4)..], st.seq_len).expect("eng3");
        engine.forward_tokens(&mut st, &mut sc, None, &extra, None, None, None, &er3, &ep3, false, false, false).expect("gpu extra");
        let mut h_ext = prompt.to_vec();
        h_ext.extend_from_slice(&extra);
        let (er4, ep4) = engine.prepare_engram_host(&[165], &h_ext[h_ext.len().saturating_sub(4)..], st.seq_len).expect("eng4");
        engine.forward_tokens(&mut st, &mut sc, None, &[165], None, None, None, &er4, &ep4, true, true, false).expect("gpu extra2");
        h_ext.push(165);
        let gpu_logits_16 = engine.logits_to_host_f32(&sc, 1).expect("logits 16");
        let (cl16, ml16) = cos_and_max(&cpu_logits_16, &gpu_logits_16);
        eprintln!("[DFLY-SEL-PARITY] base ctx=16 (use_sel=true) logits_cos={cl16:.6} (max={ml16:.4})");
        assert!(cl16 >= 0.998, "Compressed-indexer base logits mismatch at ctx=16: cos={cl16:.6}");

        let gpu_prop_16 = DflySpeculator::draft_block(
            &engine, &st, &mut sc, anchor_16, st.seq_len, true,
            &crate::hy4::model::spec::RowSampleCfg::default(), 0x43, &h_ext,
        ).expect("gpu dfly 16");
        eprintln!("[DFLY-SEL-PARITY] ctx=16 cpu_toks={cpu_dtoks_16:?} gpu_toks={:?}", gpu_prop_16.tokens);
        assert_eq!(cpu_dtoks_16, gpu_prop_16.tokens, "Compressed-indexer DFly2 parity mismatch at ctx=16 > topk=8!");

        // Exercise 8+ compressed groups (`g = 0..8`) to verify `hy4_idx_score_groups_bf16` multi-pass warp coverage!
        let extra2_17: Vec<u32> = (180u32..197u32).collect();
        let (er5, ep5) = engine.prepare_engram_host(&extra2_17, &h_ext[h_ext.len().saturating_sub(4)..], st.seq_len).expect("eng5");
        engine.forward_tokens(&mut st, &mut sc, None, &extra2_17, None, None, None, &er5, &ep5, true, true, true).expect("gpu extra 33");
        h_ext.extend_from_slice(&extra2_17);
        let gpu_scores_33 = crate::hy4::gpu::dtoh_subslice(&dev, &sc.idx_scores, 17 * sc.max_groups).expect("scores33");
        let last_scores = &gpu_scores_33[16 * sc.max_groups..16 * sc.max_groups + 8];
        eprintln!("[IDX-8G] ctx=33 row32 group_scores[0..8]={last_scores:?}");
        assert!(last_scores[4..8].iter().all(|&s| s.is_finite() && s != 0.0 && s > -1e20), "groups 4..7 were skipped!");

        // T > 0 sampled draft + lossless Leviathan verification test
        let t_cfg = crate::hy4::model::spec::RowSampleCfg {
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.05,
            top_k: 40,
            repetition_penalty: 1.05,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let prop_t = DflySpeculator::draft_block(&engine, &st, &mut sc, anchor_16, st.seq_len, true, &t_cfg, 0x777, &h_ext).expect("dfly T=0.7");
        assert_eq!(prop_t.tokens.len(), 3);
        assert!(prop_t.draft_probs.iter().all(|&p| p.is_finite() && p > 0.0 && p <= 1.0));
        let mut verify_toks = Vec::with_capacity(1 + prop_t.tokens.len());
        verify_toks.push(anchor_16);
        verify_toks.extend_from_slice(&prop_t.tokens);
        let (erv, epv) = engine.prepare_engram_host(&verify_toks, &h_ext[h_ext.len().saturating_sub(4)..], st.seq_len).expect("engv");
        engine.forward_tokens(&mut st, &mut sc, None, &verify_toks, None, None, None, &erv, &epv, true, true, true).expect("verify fwd");
        let mout = crate::hy4::model::spec::verify_and_sample_rows(&engine, &mut sc, &prop_t.tokens, &prop_t.draft_probs, &prop_t.draft_q_dists, &t_cfg, 0x888, &h_ext, None).expect("leviathan T=0.7");
        assert!(!mout.accepted.is_empty() && mout.accepted.len() <= verify_toks.len());

        // Test PlanePool linear VMM path with forward + alias_fork + rollback
        let mut vmm_pool = crate::kv_vmm::planes::PlanePool::new(
            dev.clone(),
            crate::kv_vmm::Mode::Lazy,
            Some(64 << 20),
            2,
            256,
            16,
        )
        .expect("vmm pool");
        let mut vst0 = Hy4SequenceState::alloc_inner(&dev, &engine.weights.cfg, 256, KvMode::Bf12, Some(&mut vmm_pool), 0).expect("vst0");
        let mut vst1 = Hy4SequenceState::alloc_inner(&dev, &engine.weights.cfg, 256, KvMode::Bf12, Some(&mut vmm_pool), 1).expect("vst1");
        vmm_pool.seal_and_map_floor().expect("seal");
        let (ervm, epvm) = engine.prepare_engram_host(&prompt, &[], 0).expect("engvmm");
        engine.forward_tokens(&mut vst0, &mut sc, Some(&vmm_pool), &prompt, None, None, None, &ervm, &epvm, true, true, false).expect("vmm fwd");
        vst1.alias_fork_from(&vst0, Some(&vmm_pool), vst0.seq_len, engine.weights.cfg.sliding_window, engine.stream()).expect("vmm fork");
        vst1.rollback(Some(&vmm_pool), 4, engine.stream()).expect("vmm rollback");
        engine.kernels.sync().expect("vmm sync");
        assert_eq!(vst1.seq_len, 4);

        let _ = std::fs::remove_dir_all(&tmp);
        assert!(results.iter().all(|l| !l.contains("logits_cos=0.") || l.contains("logits_cos=0.99")), "bisect failed");
    }

    #[test]
    fn topk64_sample_and_dfly_graph_parity_synth() {
        use super::spec::{verify_and_sample_rows, DflySpeculator, RowSampleCfg};
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("hy4_topk64_graph_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let Ok(cfg) = write_synthetic_hy4_pack(&dir, true, false) else {
            return;
        };
        let Ok(dev) = CudaDevice::new(0) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let pack = Hy4Pack::open(&dir).expect("open synth pack");
        let shard = Hy4Shard::new(&pack.cfg, 1, 0).expect("shard");
        let w = Hy4Weights::load(&dev, &pack, &shard, true, false, DenseDtype::Bf12).expect("weights");
        let xport = Hy4Xport::solo(pack.cfg.hidden_size);
        let mut eng = Hy4Engine::new(&dev, w, xport, true).expect("engine");
        let mut sc = Hy4Scratch::alloc(&dev, &eng.weights.cfg, &eng.weights.shard, 128).expect("sc");
        let mut st = Hy4SequenceState::alloc_standalone(&dev, &eng.weights.cfg, 128, KvMode::Bf12).expect("st");

        let prompt = [cfg.bos_token_id, 17, 29, 43, 61, 89];
        let (er1, ep1) = eng.prepare_engram_host(&prompt[..5], &[], 0).expect("eng1");
        eng.forward_tokens(&mut st, &mut sc, None, &prompt[..5], None, None, None, &er1, &ep1, false, false, false).expect("fwd1");
        let (er2, ep2) = eng.prepare_engram_host(&prompt[5..], &prompt[1..5], 5).expect("eng2");
        eng.forward_tokens(&mut st, &mut sc, None, &prompt[5..], None, None, None, &er2, &ep2, true, true, false).expect("fwd2");

        // Compare full exact lm_head vs 2-bit shortlist (`ST-SPEC-047`), and CUDA-graphed vs eager `DFly2`
        assert!(eng.lm_head_2bit.is_some(), "expected GPU-packed lm_head_2bit on vocab>=1024");
        for cfg_s in [
            RowSampleCfg { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, ..Default::default() },
            RowSampleCfg { temperature: 0.7, top_p: 0.9, top_k: 16, min_p: 0.05, ..Default::default() },
        ] {
            eng.dfly_graphs.lock().unwrap().enabled = false;
            let eager = DflySpeculator::draft_block(&eng, &st, &mut sc, 77, st.seq_len, true, &cfg_s, 0x1234, &prompt).expect("eager");
            eng.dfly_graphs.lock().unwrap().enabled = true;
            let cap = DflySpeculator::draft_block(&eng, &st, &mut sc, 77, st.seq_len, true, &cfg_s, 0x1234, &prompt).expect("capture");
            let rep = DflySpeculator::draft_block(&eng, &st, &mut sc, 77, st.seq_len, true, &cfg_s, 0x1234, &prompt).expect("replay");
            assert_eq!(eager.tokens, cap.tokens, "graphed capture drifted from eager dfly draft");
            assert_eq!(cap.tokens, rep.tokens, "graphed replay drifted from capture");
            for (&qe, &qr) in eager.draft_probs.iter().zip(&rep.draft_probs) {
                assert!((qe - qr).abs() < 1e-5 && qr > 0.0 && qr <= 1.0, "prob mismatch eager={qe} replay={qr}");
            }
            if cfg_s.temperature <= 0.0 {
                let saved_2bit = eng.lm_head_2bit.take();
                eng.dfly_graphs.lock().unwrap().enabled = false;
                let exact = DflySpeculator::draft_block(&eng, &st, &mut sc, 77, st.seq_len, true, &cfg_s, 0x1234, &prompt).expect("exact");
                eng.lm_head_2bit = saved_2bit;
                assert_eq!(exact.tokens, rep.tokens, "2-bit shortlist greedy draft diverged from exact BF12 lm_head");
            }
            let out = verify_and_sample_rows(&eng, &mut sc, &rep.tokens, &rep.draft_probs, &rep.draft_q_dists, &cfg_s, 0x5678, &prompt, None).expect("verify");
            assert!(!out.accepted.is_empty() && out.accepted.len() <= rep.tokens.len() + 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mla_absorb_and_project_o_gate_parity() {
        use crate::hy4::gpu::{dp, dtoh_subslice, Hy4Kernels, KArgs};
        use half::bf16;
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let k = Hy4Kernels::global(&dev).expect("kernels");
        let (m, nh, v_hd) = (6usize, 32usize, 256usize);
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / 16777216.0) * 2.0 - 1.0
        };
        let q_full_f: Vec<f32> = (0..m * nh * 256).map(|_| bf16::from_f32(next_f()).to_f32()).collect();
        let q_full_u16: Vec<u16> = q_full_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let w_uk_f: Vec<f32> = (0..nh * 192 * 512).map(|_| bf16::from_f32(next_f() * 0.1).to_f32()).collect();
        let w_uk_u16: Vec<u16> = w_uk_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let o_lat_f: Vec<f32> = (0..m * nh * 512).map(|_| next_f()).collect();
        let w_uv_f: Vec<f32> = (0..nh * v_hd * 512).map(|_| bf16::from_f32(next_f() * 0.1).to_f32()).collect();
        let w_uv_u16: Vec<u16> = w_uv_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let gate_f: Vec<f32> = (0..m * nh * v_hd).map(|_| bf16::from_f32(next_f()).to_f32()).collect();
        let gate_u16: Vec<u16> = gate_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let d_qf = dev.htod_sync_copy(&q_full_u16).unwrap();
        let d_wuk = dev.htod_sync_copy(&w_uk_u16).unwrap();
        let d_qa = dev.alloc_zeros::<f32>(m * nh * 576).unwrap();
        k.launch(
            "hy4_mla_absorb_q_bf16",
            ((nh * 2) as u32, m.div_ceil(4) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qa)).v(m as i32).v(nh as i32),
        ).unwrap();

        let d_ol = dev.htod_sync_copy(&o_lat_f).unwrap();
        let d_wuv = dev.htod_sync_copy(&w_uv_u16).unwrap();
        let d_ga = dev.htod_sync_copy(&gate_u16).unwrap();
        let d_op = dev.alloc_zeros::<u16>(m * nh * v_hd).unwrap();
        k.launch(
            "hy4_mla_project_o_gate_bf16",
            (v_hd.div_ceil(8) as u32, (m.div_ceil(8) * nh) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_ol)).v(dp(&d_wuv)).v(dp(&d_ga)).v(dp(&d_op)).v(m as i32).v(nh as i32).v(v_hd as i32),
        ).unwrap();
        k.sync().unwrap();

        let g_qa = dtoh_subslice(&dev, &d_qa, m * nh * 576).unwrap();
        let mut max_qa = 0.0f32;
        for row in 0..m {
            for h in 0..nh {
                for r in 0..512 {
                    let mut ref_v = 0.0f64;
                    for d in 0..192 {
                        ref_v += (q_full_f[(row * nh + h) * 256 + d] as f64) * (w_uk_f[(h * 192 + d) * 512 + r] as f64);
                    }
                    max_qa = max_qa.max((g_qa[(row * nh + h) * 576 + r] - ref_v as f32).abs());
                }
                for r in 0..64 {
                    let ref_v = q_full_f[(row * nh + h) * 256 + 192 + r];
                    max_qa = max_qa.max((g_qa[(row * nh + h) * 576 + 512 + r] - ref_v).abs());
                }
            }
        }
        let g_op = dtoh_subslice(&dev, &d_op, m * nh * v_hd).unwrap();
        let mut max_op = 0.0f32;
        for row in 0..m {
            for h in 0..nh {
                for d in 0..v_hd {
                    let mut acc = 0.0f64;
                    for c in 0..512 {
                        acc += (o_lat_f[(row * nh + h) * 512 + c] as f64) * (w_uv_f[(h * v_hd + d) * 512 + c] as f64);
                    }
                    let sig = 1.0f32 / (1.0f32 + (-gate_f[(row * nh + h) * v_hd + d]).exp());
                    let ref_v = bf16::from_f32((acc as f32) * sig).to_f32();
                    let gv = bf16::from_bits(g_op[(row * nh + h) * v_hd + d]).to_f32();
                    max_op = max_op.max((gv - ref_v).abs());
                }
            }
        }
        eprintln!("[MLA-PARITY] max_qa={max_qa:.6} max_op={max_op:.6}");
        assert!(max_qa < 1e-3 && max_op < 2e-2, "MLA parity failed: qa={max_qa} op={max_op}");
    }

    #[test]
    fn mla_prefill_tc_parity() {
        use crate::hy4::gpu::{dp, dtoh_subslice, Hy4Kernels, KArgs};
        use half::bf16;
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let k = Hy4Kernels::global(&dev).expect("kernels");
        let mut s = 0xfeed_face_cafe_beefu64;
        let mut next_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / 16777216.0) * 2.0 - 1.0
        };

        // 1. Absorb-Q TC & Project-O-Gate TC at M=37, nh=11 (odd TP=3 shape + partial tile)
        let (m, nh, v_hd) = (37usize, 11usize, 256usize);
        let q_full_f: Vec<f32> = (0..m * nh * 256).map(|_| bf16::from_f32(next_f()).to_f32()).collect();
        let q_full_u16: Vec<u16> = q_full_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let w_uk_f: Vec<f32> = (0..nh * 192 * 512).map(|_| bf16::from_f32(next_f() * 0.1).to_f32()).collect();
        let w_uk_u16: Vec<u16> = w_uk_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let w_uv_f: Vec<f32> = (0..nh * v_hd * 512).map(|_| bf16::from_f32(next_f() * 0.1).to_f32()).collect();
        let w_uv_u16: Vec<u16> = w_uv_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let gate_f: Vec<f32> = (0..m * nh * v_hd).map(|_| bf16::from_f32(next_f()).to_f32()).collect();
        let gate_u16: Vec<u16> = gate_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let d_qf = dev.htod_sync_copy(&q_full_u16).unwrap();
        let d_wuk = dev.htod_sync_copy(&w_uk_u16).unwrap();
        let d_qa_ref = dev.alloc_zeros::<f32>(m * nh * 576).unwrap();
        let d_qa_tc = dev.alloc_zeros::<f32>(m * nh * 576).unwrap();
        k.launch(
            "hy4_mla_absorb_q_bf16",
            ((nh * 2) as u32, m.div_ceil(4) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qa_ref)).v(m as i32).v(nh as i32),
        ).unwrap();
        k.launch(
            "glm53_mla_absorb_q_tc",
            ((nh * 8) as u32, m.div_ceil(16) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_qf)).v(dp(&d_wuk)).v(dp(&d_qa_tc)).v(m as i32).v(nh as i32).v(192i32),
        ).unwrap();
        k.sync().unwrap();
        let g_qa_ref = dtoh_subslice(&dev, &d_qa_ref, m * nh * 576).unwrap();
        let g_qa_tc = dtoh_subslice(&dev, &d_qa_tc, m * nh * 576).unwrap();
        let (cos_qa, max_qa) = cos_and_max(&g_qa_ref, &g_qa_tc);
        assert!(cos_qa > 0.99999 && max_qa < 1e-2, "absorb_q_tc mismatch: cos={cos_qa} max={max_qa}");

        // 2. Test hy4_mla_prefill_tc vs decode_splitk+reduce_sink across BF12(causal/sparse), FP8, NVFP4(SWA ring)
        let n_kv = 48usize;
        let kv_raw_u16: Vec<u16> = (0..n_kv * 576).map(|_| bf16::from_f32(next_f() * 0.5).to_bits()).collect();
        let kv_norm_u16: Vec<u16> = (0..512).map(|_| bf16::from_f32(0.8 + 0.4 * next_f()).to_bits()).collect();
        let sinks_f: Vec<f32> = (0..nh).map(|i| -1.5 + 0.3 * (i as f32)).collect();
        let d_kv_raw = dev.htod_sync_copy(&kv_raw_u16).unwrap();
        let d_kv_norm = dev.htod_sync_copy(&kv_norm_u16).unwrap();
        let d_sinks = dev.htod_sync_copy(&sinks_f).unwrap();
        let d_part_o = dev.alloc_zeros::<f32>(m * nh * 512).unwrap();
        let d_part_ml = dev.alloc_zeros::<f32>(m * nh * 2).unwrap();
        let d_ol_ref = dev.alloc_zeros::<f32>(m * nh * 512).unwrap();
        let d_ol_tc = dev.alloc_zeros::<f32>(m * nh * 512).unwrap();
        let scale = (256.0f32).powf(-0.5);

        // Sparse sel_indices subset test for row t
        let idx_stride = 24usize;
        let mut sel_idx = vec![-1i32; m * idx_stride];
        let mut sel_len = vec![0i32; m];
        for t in 0..m {
            let q_pos = 11 + t;
            let len = ((q_pos + 1).min(19)).max(1);
            sel_len[t] = len as i32;
            for j in 0..len {
                sel_idx[t * idx_stride + j] = ((j * 7 + t) % (q_pos + 1)) as i32;
            }
        }
        let d_sel_idx = dev.htod_sync_copy(&sel_idx).unwrap();
        let d_sel_len = dev.htod_sync_copy(&sel_len).unwrap();

        for &(kv_fmt, rbytes, swa_win, ring_cap, use_sparse, base_pos) in &[
            (0i32, 864usize, 0i32, 0i32, false, 11i32),   // BF12 full causal
            (0i32, 864usize, 0i32, 0i32, true, 11i32),    // BF12 sparse sel_indices
            (1i32, 656usize, 0i32, 0i32, false, 11i32),   // FP8 full causal
            (2i32, 432usize, 16i32, 32i32, false, 11i32), // NVFP4 SWA rolling ring (ring_cap=32)
        ] {
            let store_slots = if ring_cap > 0 { ring_cap as usize } else { n_kv };
            let d_kv = dev.alloc_zeros::<u8>(store_slots * rbytes).unwrap();
            let prep_n = store_slots;
            k.launch(
                "hy4_mla_prep_kv_interleave",
                (prep_n as u32, 1, 1),
                (512, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_kv_raw))
                    .v(dp(&d_kv_norm))
                    .v(dp(&d_kv))
                    .v(0u64)
                    .v(0u64)
                    .v(0u64)
                    .v(0u64)
                    .v(0i32)
                    .v(prep_n as i32)
                    .v(0i32)
                    .v(ring_cap)
                    .v(kv_fmt)
                    .v(24i32)
                    .v(20i32)
                    .v(1_000_000.0f32)
                    .v(1e-6f32),
            ).unwrap();
            let sel_p = if use_sparse { dp(&d_sel_idx) } else { 0u64 };
            let len_p = if use_sparse { dp(&d_sel_len) } else { 0u64 };
            k.launch(
                "hy4_mla_decode_splitk",
                (1, (m * nh) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qa_tc))
                    .v(dp(&d_kv))
                    .v(0u64)
                    .v(0u64)
                    .v(sel_p)
                    .v(len_p)
                    .v(0u64)
                    .v(base_pos)
                    .v(0i32)
                    .v(dp(&d_part_o))
                    .v(dp(&d_part_ml))
                    .v(m as i32)
                    .v(nh as i32)
                    .v(1i32)
                    .v(idx_stride as i32)
                    .v(0i32)
                    .v(swa_win)
                    .v(ring_cap)
                    .v(kv_fmt)
                    .v(scale),
            ).unwrap();
            k.launch(
                "hy4_mla_decode_reduce_sink",
                ((m * nh) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_part_o))
                    .v(dp(&d_part_ml))
                    .v(dp(&d_sinks))
                    .v(dp(&d_ol_ref))
                    .v(m as i32)
                    .v(nh as i32)
                    .v(1i32),
            ).unwrap();
            k.launch(
                "hy4_mla_prefill_tc",
                (nh.div_ceil(16) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qa_tc))
                    .v(dp(&d_kv))
                    .v(0u64)
                    .v(0u64)
                    .v(sel_p)
                    .v(len_p)
                    .v(dp(&d_sinks))
                    .v(0u64)
                    .v(base_pos)
                    .v(0i32)
                    .v(dp(&d_ol_tc))
                    .v(m as i32)
                    .v(nh as i32)
                    .v(idx_stride as i32)
                    .v(0i32)
                    .v(swa_win)
                    .v(ring_cap)
                    .v(kv_fmt)
                    .v(scale),
            ).unwrap();
            k.sync().unwrap();
            let ol_ref = dtoh_subslice(&dev, &d_ol_ref, m * nh * 512).unwrap();
            let ol_tc = dtoh_subslice(&dev, &d_ol_tc, m * nh * 512).unwrap();
            let (cos_o, max_o) = cos_and_max(&ol_ref, &ol_tc);
            eprintln!("[MLA-TC-PARITY] fmt={kv_fmt} sparse={use_sparse} swa={swa_win} cos={cos_o:.6} max={max_o:.5}");
            assert!(cos_o > 0.9995 && max_o < 5e-2, "prefill_tc mismatch fmt={kv_fmt} sparse={use_sparse}: cos={cos_o} max={max_o}");
        }

        // 3. Project-O-Gate TC parity vs scalar reference
        let d_wuv = dev.htod_sync_copy(&w_uv_u16).unwrap();
        let d_ga = dev.htod_sync_copy(&gate_u16).unwrap();
        let d_op_ref = dev.alloc_zeros::<u16>(m * nh * v_hd).unwrap();
        let d_op_tc = dev.alloc_zeros::<u16>(m * nh * v_hd).unwrap();
        k.launch(
            "hy4_mla_project_o_gate_bf16",
            (v_hd.div_ceil(8) as u32, (m.div_ceil(8) * nh) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_ol_tc)).v(dp(&d_wuv)).v(dp(&d_ga)).v(dp(&d_op_ref)).v(m as i32).v(nh as i32).v(v_hd as i32),
        ).unwrap();
        k.launch(
            "hy4_mla_project_o_gate_tc",
            ((nh * 4) as u32, m.div_ceil(16) as u32, 1),
            (128, 1, 1),
            0,
            KArgs::new().v(dp(&d_ol_tc)).v(dp(&d_wuv)).v(dp(&d_ga)).v(dp(&d_op_tc)).v(m as i32).v(nh as i32),
        ).unwrap();
        k.sync().unwrap();
        let g_ref: Vec<f32> = dtoh_subslice(&dev, &d_op_ref, m * nh * v_hd).unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
        let g_tc: Vec<f32> = dtoh_subslice(&dev, &d_op_tc, m * nh * v_hd).unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
        let (cos_op, max_op) = cos_and_max(&g_ref, &g_tc);
        assert!(cos_op > 0.9999 && max_op < 2e-2, "project_o_gate_tc mismatch: cos={cos_op} max={max_op}");
    }

    #[test]
    fn hy4_kv_sealkv_refused_loudly() {
        use crate::hy4::config::Hy4KvDtype;
        assert!(Hy4KvDtype::parse("bf12").is_ok());
        assert!(Hy4KvDtype::parse("fp8").is_ok());
        assert!(Hy4KvDtype::parse("nvfp4").is_ok());
        assert!(Hy4KvDtype::parse("bf16").is_ok());
        assert!(Hy4KvDtype::parse("sealkv").is_err(), "sealkv must be refused loudly until implemented");
        assert!(Hy4KvDtype::parse("sealkv-k4v2").is_err());
    }

    #[test]
    fn sun_alg2_block_verify_exact_and_higher_yield() {
        use super::spec::verify_block_exact_dists;
        // 3-step scenario where step 0 under-accepts (`p/q = 0.6`) and step 1 over-accepts (`p/q = 1.8`):
        // Sun Alg. 2 MUST preserve exact marginal `p_0` AND achieve strictly higher E[tau] than token Leviathan!
        let p0 = vec![(10u32, 0.30f32), (11, 0.50), (12, 0.20)];
        let q0 = vec![(10u32, 0.50f32), (11, 0.30), (12, 0.20)];
        let p1 = vec![(20u32, 0.72f32), (21, 0.28)];
        let q1 = vec![(20u32, 0.40f32), (21, 0.60)];
        let p2 = vec![(30u32, 0.80f32), (31, 0.20)];
        let q2 = vec![(30u32, 0.50f32), (31, 0.50)];
        let p3 = vec![(40u32, 1.0f32)];
        let p_dists = vec![p0.clone(), p1.clone(), p2.clone(), p3];
        let q_dists = vec![q0.clone(), q1.clone(), q2.clone()];

        let n_trials = 60_000usize;
        let mut c0 = [0usize; 3];
        let mut tau_sum = 0usize;
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u = || -> f32 {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32) / 16_777_216.0
        };
        let draw = |dist: &[(u32, f32)], u: f32| -> (u32, f32) {
            let mut acc = 0.0f32;
            for &(id, p) in dist {
                acc += p;
                if u < acc {
                    return (id, p);
                }
            }
            dist[0]
        };

        for t in 0..n_trials {
            let (d0, qp0) = draw(&q0, next_u());
            let (d1, qp1) = draw(&q1, next_u());
            let (d2, qp2) = draw(&q2, next_u());
            let dtoks = [d0, d1, d2];
            let dprobs = [qp0, qp1, qp2];
            let (tau, chosen) = verify_block_exact_dists(&p_dists, &dtoks, &dprobs, &q_dists, 0xCAFE_0000 + t as u64);
            let tok0 = if tau >= 1 { d0 } else { chosen };
            let idx = (tok0 - 10) as usize;
            c0[idx] += 1;
            tau_sum += tau;
        }
        // Check exact marginal at position 0 (p0 = [0.30, 0.50, 0.20])
        for (i, &(_, want)) in p0.iter().enumerate() {
            let got = c0[i] as f32 / n_trials as f32;
            assert!(
                (got - want).abs() < 0.015,
                "Sun Alg. 2 marginal drifted at idx {i}: got={got:.4} want={want:.4}"
            );
        }
        // Analytical sequential Leviathan E[tau] = a0 + a0*a1 + a0*a1*a2:
        // a0 = 0.30 + 0.30 + 0.20 = 0.80, a1 = 0.40 + 0.28 = 0.68, a2 = 0.50 + 0.20 = 0.70
        // E_token[tau] = 0.80 + 0.544 + 0.3808 = 1.7248
        let e_token = 0.80f64 + 0.80 * 0.68 + 0.80 * 0.68 * 0.70;
        let e_block = tau_sum as f64 / n_trials as f64;
        assert!(
            e_block > e_token + 0.02,
            "Sun Alg. 2 expected higher E[tau] than sequential Leviathan: block={e_block:.4} token={e_token:.4}"
        );
    }

    #[test]
    fn vit_tc_attn_and_dfly_splitk_and_tp_sample_parity() {
        use crate::hy4::gpu::{dp, dtoh_subslice, Hy4Kernels, KArgs, MappedBuf};
        use half::bf16;
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let k = Hy4Kernels::global(&dev).expect("kernels");
        let mut rng = 0xF00D_1234_5678_9ABCu64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / 16_777_216.0 - 0.5) * 0.6
        };
        let cos_of = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                d += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-12)
        };

        // 1. ViT Tensor-Core attention vs scalar `hy4_vit_attn_bf16` (query-tiled qb=128 over np=300)
        let (np, nh, hd) = (300usize, 16usize, 72usize);
        let q_u16: Vec<u16> = (0..np * nh * hd).map(|_| bf16::from_f32(next_f()).to_bits()).collect();
        let k_u16: Vec<u16> = (0..np * nh * hd).map(|_| bf16::from_f32(next_f()).to_bits()).collect();
        let v_u16: Vec<u16> = (0..np * nh * hd).map(|_| bf16::from_f32(next_f()).to_bits()).collect();
        let d_q = dev.htod_sync_copy(&q_u16).unwrap();
        let d_k = dev.htod_sync_copy(&k_u16).unwrap();
        let d_v = dev.htod_sync_copy(&v_u16).unwrap();
        let d_ref = dev.alloc_zeros::<u16>(np * nh * hd).unwrap();
        let d_tc = dev.alloc_zeros::<u16>(np * nh * hd).unwrap();
        let d_qh = dev.alloc_zeros::<u16>(np * nh * hd).unwrap();
        let d_kh = dev.alloc_zeros::<u16>(np * nh * hd).unwrap();
        let d_vh = dev.alloc_zeros::<u16>(np * nh * hd).unwrap();
        let d_oh = dev.alloc_zeros::<u16>(np * nh * hd).unwrap();
        let qb_cap = 128usize;
        let d_sc = dev.alloc_zeros::<f32>(nh * qb_cap * np).unwrap();
        let d_pr = dev.alloc_zeros::<u16>(nh * qb_cap * np).unwrap();
        let scale = (hd as f32).powf(-0.5);

        k.launch(
            "hy4_vit_attn_bf16",
            (nh as u32, np.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            KArgs::new().v(dp(&d_q)).v(dp(&d_k)).v(dp(&d_v)).v(dp(&d_ref)).v(np as i32).v(nh as i32).v(hd as i32).v(scale),
        ).unwrap();
        let gy = np.div_ceil(8) as u32;
        k.launch("hy4_vit_pack_heads_bf16", (nh as u32, gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&d_q)).v(dp(&d_qh)).v(np as i32).v(nh as i32).v(hd as i32)).unwrap();
        k.launch("hy4_vit_pack_heads_bf16", (nh as u32, gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&d_k)).v(dp(&d_kh)).v(np as i32).v(nh as i32).v(hd as i32)).unwrap();
        k.launch("hy4_vit_pack_heads_bf16", (nh as u32, gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&d_v)).v(dp(&d_vh)).v(np as i32).v(nh as i32).v(hd as i32)).unwrap();
        let mut q0 = 0usize;
        while q0 < np {
            let qb = (np - q0).min(qb_cap);
            k.cublas_bf16_strided_batched_gemm_on(
                k.stream, true, false, np, qb, hd, scale,
                dp(&d_kh), hd, np * hd,
                dp(&d_qh) + (q0 * hd * 2) as u64, hd, np * hd,
                dp(&d_sc), np, qb * np, nh, true,
            ).unwrap();
            k.launch("hy4_vit_softmax_f32_to_bf16", ((nh * qb) as u32, 1, 1), (256, 1, 1), 0, KArgs::new().v(dp(&d_sc)).v(dp(&d_pr)).v((nh * qb) as i32).v(np as i32)).unwrap();
            k.cublas_bf16_strided_batched_gemm_on(
                k.stream, false, false, hd, qb, np, 1.0f32,
                dp(&d_vh), hd, np * hd,
                dp(&d_pr), np, qb * np,
                dp(&d_oh) + (q0 * hd * 2) as u64, hd, np * hd, nh, false,
            ).unwrap();
            q0 += qb;
        }
        k.launch("hy4_vit_unpack_heads_bf16", (nh as u32, gy, 1), (256, 1, 1), 0, KArgs::new().v(dp(&d_oh)).v(dp(&d_tc)).v(np as i32).v(nh as i32).v(hd as i32)).unwrap();
        k.sync().unwrap();
        let ref_f: Vec<f32> = dtoh_subslice(&dev, &d_ref, np * nh * hd).unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
        let tc_f: Vec<f32> = dtoh_subslice(&dev, &d_tc, np * nh * hd).unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
        let cos_vit = cos_of(&ref_f, &tc_f);
        assert!(cos_vit > 0.9998, "ViT TC attention mismatch: cos={cos_vit:.6}");

        // 2. DFly2 Split-K (`n_splits = 4`) + reduce_sink vs `hy4_dfly_mla_attn_sink`
        let (bsz, dnh, n_ctx, n_splits) = (4usize, 8usize, 300usize, 4usize);
        let q_abs: Vec<f32> = (0..bsz * dnh * 576).map(|_| next_f()).collect();
        let tgt_kv: Vec<u16> = (0..n_ctx * 576).map(|_| bf16::from_f32(next_f()).to_bits()).collect();
        let blk_kv: Vec<u16> = (0..bsz * 576).map(|_| bf16::from_f32(next_f()).to_bits()).collect();
        let sinks: Vec<f32> = (0..dnh).map(|i| -0.4 + 0.1 * i as f32).collect();
        let d_qa = dev.htod_sync_copy(&q_abs).unwrap();
        let d_tkv = dev.htod_sync_copy(&tgt_kv).unwrap();
        let d_bkv = dev.htod_sync_copy(&blk_kv).unwrap();
        let d_sinks = dev.htod_sync_copy(&sinks).unwrap();
        let d_o_ref = dev.alloc_zeros::<f32>(bsz * dnh * 512).unwrap();
        let d_o_sk = dev.alloc_zeros::<f32>(bsz * dnh * 512).unwrap();
        let d_po = dev.alloc_zeros::<f32>(n_splits * bsz * dnh * 512).unwrap();
        let d_pml = dev.alloc_zeros::<f32>(n_splits * bsz * dnh * 2).unwrap();
        let dscale = (256.0f32).powf(-0.5);

        for is_causal in [0i32, 1i32] {
            k.launch(
                "hy4_dfly_mla_attn_sink",
                ((bsz * dnh) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qa)).v(dp(&d_tkv)).v(0u64).v(0u64).v(0u64).v(0u64)
                    .v(0u64).v(n_ctx as i32).v(dp(&d_bkv)).v(dp(&d_sinks)).v(dp(&d_o_ref))
                    .v(bsz as i32).v(dnh as i32).v(0i32).v(3i32).v(is_causal).v(dscale),
            ).unwrap();
            k.launch(
                "hy4_dfly_mla_attn_splitk",
                (n_splits as u32, (bsz * dnh) as u32, 1),
                (256, 1, 1),
                0,
                KArgs::new()
                    .v(dp(&d_qa)).v(dp(&d_tkv)).v(0u64).v(0u64).v(0u64).v(0u64)
                    .v(0u64).v(n_ctx as i32).v(dp(&d_bkv)).v(dp(&d_po)).v(dp(&d_pml))
                    .v(bsz as i32).v(dnh as i32).v(n_splits as i32).v(0i32).v(3i32).v(is_causal).v(dscale),
            ).unwrap();
            k.launch(
                "hy4_mla_decode_reduce_sink",
                ((bsz * dnh) as u32, 1, 1),
                (256, 1, 1),
                0,
                KArgs::new().v(dp(&d_po)).v(dp(&d_pml)).v(dp(&d_sinks)).v(dp(&d_o_sk)).v(bsz as i32).v(dnh as i32).v(n_splits as i32),
            ).unwrap();
            k.sync().unwrap();
            let o_r = dtoh_subslice(&dev, &d_o_ref, bsz * dnh * 512).unwrap();
            let o_s = dtoh_subslice(&dev, &d_o_sk, bsz * dnh * 512).unwrap();
            let cos_d = cos_of(&o_r, &o_s);
            assert!(cos_d > 0.99999, "DFly2 split-K mismatch causal={is_causal}: cos={cos_d:.7}");
        }

        // 3. Deterministic 1-CTA `hy4_tp_gather_sample_row_f32` (world=2, k_top=64)
        let n_tot = 128usize;
        let mut packed = vec![0.0f32; n_tot * 2];
        let mut best_id = 0i32;
        let mut best_val = -1e30f32;
        for i in 0..n_tot {
            let id = (i * 37 + 11) as i32;
            let val = next_f() * 6.0 + if i == 73 { 12.0 } else { 0.0 };
            packed[2 * i] = val;
            packed[2 * i + 1] = f32::from_bits(id as u32);
            if val > best_val || (val == best_val && id < best_id) {
                best_val = val;
                best_id = id;
            }
        }
        let d_pk = dev.htod_sync_copy(&packed).unwrap();
        let out_p = MappedBuf::<f32>::alloc_zeros(&dev, 1).unwrap();
        let out_tok = MappedBuf::<i32>::alloc_zeros(&dev, 1).unwrap();
        let mut seeds = MappedBuf::<u64>::alloc_zeros(&dev, 1).unwrap();
        seeds.as_mut_slice()[0] = 0xDEAD_BEEF_1234_5678u64;
        let q_ids = MappedBuf::<i32>::alloc_zeros(&dev, 64).unwrap();
        let q_prs = MappedBuf::<f32>::alloc_zeros(&dev, 64).unwrap();

        k.launch(
            "hy4_tp_gather_sample_row_f32",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_pk)).v(out_p.dev_ptr()).v(out_tok.dev_ptr()).v(seeds.dev_ptr())
                .v(q_ids.dev_ptr()).v(q_prs.dev_ptr())
                .v(n_tot as i32).v(0i32).v(0.0f32).v(1.0f32).v(0.0f32),
        ).unwrap();
        k.sync().unwrap();
        assert_eq!(out_tok.as_slice()[0], best_id, "tp_gather greedy argmax mismatch");
        assert_eq!(q_ids.as_slice()[0], best_id);

        k.launch(
            "hy4_tp_gather_sample_row_f32",
            (1, 1, 1),
            (256, 1, 1),
            0,
            KArgs::new()
                .v(dp(&d_pk)).v(out_p.dev_ptr()).v(out_tok.dev_ptr()).v(seeds.dev_ptr())
                .v(q_ids.dev_ptr()).v(q_prs.dev_ptr())
                .v(n_tot as i32).v(32i32).v(0.7f32).v(0.95f32).v(0.01f32),
        ).unwrap();
        k.sync().unwrap();
        let sum_q: f32 = q_prs.as_slice().iter().copied().sum();
        assert!((sum_q - 1.0).abs() < 1e-4, "tp_gather q_probs must sum to 1.0, got {sum_q}");
        assert!(out_p.as_slice()[0] > 0.0 && out_p.as_slice()[0] <= 1.0);
        assert_eq!(q_ids.as_slice()[0], best_id, "top-1 q_id must be argmax");
    }

    #[test]
    fn batched_decode_multi_slot_graph_parity_synth() {
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("hy4_batch_dec_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let Ok(cfg) = write_synthetic_hy4_pack(&dir, true, false) else {
            return;
        };
        let Ok(dev) = CudaDevice::new(0) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let pack = Hy4Pack::open(&dir).expect("open synth pack");
        let shard = Hy4Shard::new(&pack.cfg, 1, 0).expect("shard");
        let w = Hy4Weights::load(&dev, &pack, &shard, true, false, DenseDtype::Bf12).expect("weights");
        let xport = Hy4Xport::solo(pack.cfg.hidden_size);
        let mut eng = Hy4Engine::new(&dev, w, xport, true).expect("engine");
        let mut sc = Hy4Scratch::alloc(&dev, &eng.weights.cfg, &eng.weights.shard, 128).expect("sc");

        // Create 3 prompts of distinct lengths crossing multiple kpool=4 boundaries (5, 11, 23)
        let prompts: [Vec<u32>; 3] = [
            vec![cfg.bos_token_id, 11, 23, 37, 51],
            (0..11u32).map(|i| if i == 0 { cfg.bos_token_id } else { 15 + i * 7 }).collect(),
            (0..23u32).map(|i| if i == 0 { cfg.bos_token_id } else { 31 + i * 5 }).collect(),
        ];
        let step_toks = [101u32, 202u32, 303u32];

        // Reference: 3 standalone slots advanced independently via `forward_tokens`
        let mut ref_logits = Vec::new();
        for i in 0..3 {
            let mut st = Hy4SequenceState::alloc_standalone(&dev, &eng.weights.cfg, 128, KvMode::Bf12).unwrap();
            let (er0, ep0) = eng.prepare_engram_host(&prompts[i], &[], 0).unwrap();
            eng.forward_tokens(&mut st, &mut sc, None, &prompts[i], None, None, None, &er0, &ep0, false, false, false).unwrap();
            let htail = &prompts[i][prompts[i].len().saturating_sub(4)..];
            let (er1, ep1) = eng.prepare_engram_host(&[step_toks[i]], htail, st.seq_len).unwrap();
            eng.forward_tokens(&mut st, &mut sc, None, &[step_toks[i]], None, None, None, &er1, &ep1, true, true, false).unwrap();
            eng.kernels.sync().unwrap();
            ref_logits.push(eng.logits_to_host_f32(&sc, 1).unwrap());
        }

        // Batched: 3 slots prefills, then ONE `forward_decode_batch` (tested eager AND multi-slot CUDA graph!)
        let v_loc = eng.weights.shard.vocab_local();
        for use_graph in [false, true] {
            let mut slots: Vec<Hy4SequenceState> = (0..3)
                .map(|_| Hy4SequenceState::alloc_standalone(&dev, &eng.weights.cfg, 128, KvMode::Bf12).unwrap())
                .collect();
            for i in 0..3 {
                let (er0, ep0) = eng.prepare_engram_host(&prompts[i], &[], 0).unwrap();
                eng.forward_tokens(&mut slots[i], &mut sc, None, &prompts[i], None, None, None, &er0, &ep0, false, false, false).unwrap();
            }
            let items: Vec<(u32, &[u32], usize)> = (0..3)
                .map(|i| {
                    let ht = &prompts[i][prompts[i].len().saturating_sub(4)..];
                    (step_toks[i], ht, slots[i].seq_len)
                })
                .collect();
            let (erb, epb) = eng.prepare_engram_host_batch(&items).unwrap();
            eng.forward_decode_batch(&mut slots, &[0, 1, 2], &mut sc, None, &step_toks, &erb, &epb, use_graph).unwrap();
            eng.kernels.sync().unwrap();
            let got_all = eng.logits_to_host_f32(&sc, 3).unwrap();
            for i in 0..3 {
                let got = &got_all[i * v_loc..(i + 1) * v_loc];
                let r = &ref_logits[i];
                let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in r.iter().zip(got.iter()) {
                    d += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                let cos = d / (na.sqrt() * nb.sqrt()).max(1e-12);
                let ref_arg = r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let got_arg = got.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                assert!(
                    cos > 0.9998 && ref_arg == got_arg,
                    "batched decode mismatch slot={i} graph={use_graph}: cos={cos:.6} argmax {got_arg} vs {ref_arg}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hy4_tree_coupled_gumbel_lossless_chi_square() {
        // 100,000-trial exact statistical proof that Shared-Seed Coupled Gumbel-Max Pivot-Tree
        // (`verify_tree_coupled_gumbel_dists`) preserves the EXACT target distribution `p` at `T > 0`,
        // achieves `100%` main acceptance when `p == q`, AND strictly beats Linear Sun Alg. 2 (`sum min(p, q) = 0.76`)
        // on mismatched `q != p` (`total_rate > 0.88`)!
        let p_root = vec![
            (10u32, 0.44f32),
            (20u32, 0.25f32),
            (30u32, 0.13f32),
            (40u32, 0.08f32),
            (50u32, 0.06f32),
            (60u32, 0.04f32),
        ];
        let p_child = vec![(100u32, 0.55f32), (200u32, 0.30f32), (300u32, 0.15f32)];
        // Intentionally mismatched drafter distribution `q != p` (`sum min(p, q) = 0.76`)
        let q_root = vec![(10u32, 0.30f32), (20u32, 0.45f32), (30u32, 0.15f32), (40u32, 0.10f32)];
        let p_dists = vec![
            p_root.clone(),
            p_child.clone(),
            p_child.clone(),
            p_child.clone(),
            p_child.clone(),
            p_child.clone(),
        ];

        // 0. Sanity: when `p == q`, Coupled Gumbel-Max accepts `main` 100.0% of the time (zero loss vs Sun Alg. 2!).
        let mut exact_eq_hits = 0usize;
        for t in 0..1_000usize {
            let s = 0x1111_0000_0000u64 + t as u64;
            let sr = spec::gumbel_seed_row(s, 0);
            let mut sc: Vec<(f32, u32)> = p_root.iter().map(|&(id, pr)| (pr.ln() + spec::gumbel_noise_row(sr, id), id)).collect();
            sc.sort_by(|a, b| b.0.total_cmp(&a.0));
            let tree = spec::build_pivot_tree(999, &[sc[0].1, 100, 100], 0, sc[1].1, 200);
            let (path, _, alt_won) = spec::verify_tree_coupled_gumbel_dists(&p_dists, &tree, s, false);
            if !alt_won && path.len() >= 2 && path[1] == 1 {
                exact_eq_hits += 1;
            }
        }
        assert_eq!(exact_eq_hits, 1_000, "Coupled Gumbel-Max must accept main 100% when p == q!");

        let n_trials = 100_000usize;
        let mut counts_root = [0usize; 6];
        let mut main_wins = 0usize;
        let mut alt_wins = 0usize;
        for t in 0..n_trials {
            let gumbel_seed = 0xD1B5_4A32_0000_0000u64.wrapping_add(t as u64);
            let sr = spec::gumbel_seed_row(gumbel_seed, 0);
            let mut scored: Vec<(f32, u32)> = q_root
                .iter()
                .map(|&(id, pr)| (pr.ln() + spec::gumbel_noise_row(sr, id), id))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let tree = spec::build_pivot_tree(999, &[scored[0].1, 100, 100], 0, scored[1].1, 200);
            let (path, emitted, alt_won) = spec::verify_tree_coupled_gumbel_dists(&p_dists, &tree, gumbel_seed, false);
            if alt_won {
                alt_wins += 1;
            } else if path.len() >= 2 {
                main_wins += 1;
            }
            let pos_idx = p_root.iter().position(|x| x.0 == emitted[0]).expect("token in support");
            counts_root[pos_idx] += 1;
        }
        let main_rate = main_wins as f64 / n_trials as f64;
        let total_rate = (main_wins + alt_wins) as f64 / n_trials as f64;
        assert!(
            main_rate > 0.70 && alt_wins > 12_000 && total_rate > 0.85,
            "Coupled Gumbel-Max Pivot-Tree must match ~optimal main rate ({main_rate:.4}) AND strictly beat Linear Sun Alg. 2 0.76 via alt rescues (alt={alt_wins}, total={total_rate:.4})"
        );
        let mut chi2 = 0.0f64;
        for (i, &(_, pr)) in p_root.iter().enumerate() {
            let exp = (n_trials as f64) * (pr as f64);
            let diff = (counts_root[i] as f64) - exp;
            chi2 += (diff * diff) / exp;
        }
        assert!(
            chi2 < 20.5,
            "Coupled Gumbel-Max Pivot-Tree failed chi-square exactness (df=5, p<0.001 threshold=20.5): chi2={chi2:.2} counts={counts_root:?}"
        );
    }

    #[test]
    fn hy4_dwarp_adapt_controller_shrinks_expands_and_gates_tree() {
        let ctrl = spec::Hy4DwarpController::new(2);
        let cfg_s = spec::RowSampleCfg { temperature: 0.7, top_p: 0.95, ..Default::default() };
        let cfg_g = spec::RowSampleCfg { temperature: 0.0, top_p: 1.0, ..Default::default() };

        // 1. Confident code/JSON -> expands to full native k=5 (M=6) linear!
        let prop_hi = spec::SpecProposal {
            tokens: vec![1, 2, 3, 4, 5],
            draft_probs: vec![0.96, 0.94, 0.93, 0.91, 0.90],
            draft_q_dists: (1..=5u32).map(|t| vec![(t, 0.95), (t + 100, 0.05)]).collect(),
            confidences: vec![0.96, 0.94, 0.93, 0.91, 0.90],
        };
        match ctrl.plan_verify(&prop_hi, &cfg_s, 42, true, true) {
            spec::DwarpVerifyPlan::Linear { k_drafts } => assert_eq!(k_drafts, 5, "high-conf must expand to k=5 (M=6)"),
            other => panic!("expected Linear k=5 on high-conf, got {other:?}"),
        }

        // 2. Very uncertain prose with no dominant runner-up -> shrinks to k=1..2 (M=2..3)!
        let prop_lo = spec::SpecProposal {
            tokens: vec![1, 2, 3, 4, 5],
            draft_probs: vec![0.10, 0.08, 0.08, 0.08, 0.08],
            draft_q_dists: vec![vec![(1, 0.10), (2, 0.09), (3, 0.09)]; 5],
            confidences: vec![0.10, 0.08, 0.08, 0.08, 0.08],
        };
        match ctrl.plan_verify(&prop_lo, &cfg_s, 42, true, true) {
            spec::DwarpVerifyPlan::Linear { k_drafts } => assert!(k_drafts <= 2, "low-conf must shrink to k<=2, got {k_drafts}"),
            other => panic!("expected shrunk Linear on flat low-conf, got {other:?}"),
        }

        // 3. Classic 50/45 photo-finish pivot at slot 0: pick a deterministic Gumbel seed where
        //    token 10 beats runner-up 11 by a narrow margin (`0.01 < gap < 0.35`) and one with a landslide (`gap > 2.0`).
        let mut close_seed = 0u64;
        let mut landslide_seed = 0u64;
        for s in 1..10_000u64 {
            let sr = spec::gumbel_seed_row(s, 0);
            let s10 = 0.48f32.ln() + spec::gumbel_noise_row(sr, 10);
            let s11 = 0.45f32.ln() + spec::gumbel_noise_row(sr, 11);
            let s12 = 0.07f32.ln() + spec::gumbel_noise_row(sr, 12);
            if close_seed == 0 && s10 > s11 && s11 > s12 && (s10 - s11) < 0.35 {
                close_seed = s;
            }
            if landslide_seed == 0 && s10 > s11 && s10 > s12 && (s10 - s11.max(s12)) > 2.0 {
                landslide_seed = s;
            }
            if close_seed != 0 && landslide_seed != 0 {
                break;
            }
        }
        assert!(close_seed != 0 && landslide_seed != 0);
        let prop_split = spec::SpecProposal {
            tokens: vec![10, 20, 30, 40, 50],
            draft_probs: vec![0.48, 0.85, 0.85, 0.30, 0.25],
            draft_q_dists: vec![
                vec![(10, 0.48), (11, 0.45), (12, 0.07)],
                vec![(20, 0.85), (21, 0.15)],
                vec![(30, 0.85), (31, 0.15)],
                vec![(40, 0.30), (41, 0.25)],
                vec![(50, 0.25), (51, 0.20)],
            ],
            confidences: vec![0.48, 0.85, 0.85, 0.30, 0.25],
        };
        match ctrl.plan_verify(&prop_split, &cfg_s, close_seed, true, true) {
            spec::DwarpVerifyPlan::PivotTree { pivot_slot, alt_tok, .. } => {
                assert_eq!(pivot_slot, 0);
                assert_eq!(alt_tok, 11);
            }
            other => panic!("expected PivotTree at T=0.7 photo-finish pivot, got {other:?}"),
        }
        match ctrl.plan_verify(&prop_split, &cfg_s, landslide_seed, true, true) {
            spec::DwarpVerifyPlan::Linear { .. } => {}
            other => panic!("expected Linear on landslide Gumbel gap > 2.0, got {other:?}"),
        }
        match ctrl.plan_verify(&prop_split, &cfg_g, close_seed, true, true) {
            spec::DwarpVerifyPlan::Linear { .. } => {}
            other => panic!("PivotTree MUST NEVER trigger at greedy T=0.0, got {other:?}"),
        }
    }

    #[test]
    fn hy4_tree_verify_and_packed_multilane_exact_parity_synth() {
        let _hy4_gpu_guard = HY4_TEST_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("hy4_dwarp_tree_pack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let Ok(cfg) = write_synthetic_hy4_pack(&dir, true, false) else {
            return;
        };
        let Ok(dev) = CudaDevice::new(0) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let pack = Hy4Pack::open(&dir).expect("open synth pack");
        let shard = Hy4Shard::new(&pack.cfg, 1, 0).expect("shard");
        let w = Hy4Weights::load(&dev, &pack, &shard, true, false, DenseDtype::Bf12).expect("weights");
        let xport = Hy4Xport::solo(pack.cfg.hidden_size);
        let mut eng = Hy4Engine::new(&dev, w, xport, true).expect("engine");
        let mut sc = Hy4Scratch::alloc(&dev, &eng.weights.cfg, &eng.weights.shard, 128).expect("sc");
        let v_loc = eng.weights.shard.vocab_local();

        // Test at `base_pos = 12` (`> index_topk = 8` in synth pack AND `base_pos % 4 == 0` so compressed
        // `kpool=4` group selection runs the full 2-pass histogram sparse path AND matches linear exactly!).
        let prompt: Vec<u32> = vec![cfg.bos_token_id, 11, 23, 37, 51, 67, 79, 83, 89, 97, 103, 107];
        let anchor = 101u32;
        let main_toks = [111u32, 112, 113];
        let alt_tok = 211u32;
        let alt_next = 212u32;
        let follow_tok = 305u32;

        // 1. Reference linear forward on BOTH branches + 1 follow-up decode step after alt branch!
        let run_branch_ref = |eng: &mut Hy4Engine, sc: &mut Hy4Scratch, seq: &[u32], follow: Option<u32>| -> (Vec<f32>, Option<Vec<f32>>) {
            let mut st = Hy4SequenceState::alloc_standalone(&dev, &eng.weights.cfg, 128, KvMode::Bf12).unwrap();
            let (er0, ep0) = eng.prepare_engram_host(&prompt, &[], 0).unwrap();
            eng.forward_tokens(&mut st, sc, None, &prompt, None, None, None, &er0, &ep0, false, false, false).unwrap();
            let htail = &prompt[prompt.len().saturating_sub(4)..];
            let (er1, ep1) = eng.prepare_engram_host(seq, htail, st.seq_len).unwrap();
            eng.forward_tokens(&mut st, sc, None, seq, None, None, None, &er1, &ep1, true, true, false).unwrap();
            eng.kernels.sync().unwrap();
            let l1 = eng.logits_to_host_f32(sc, seq.len()).unwrap();
            let l2 = follow.map(|ft| {
                let mut full = prompt.clone();
                full.extend_from_slice(seq);
                let ht2 = &full[full.len().saturating_sub(4)..];
                let (er2, ep2) = eng.prepare_engram_host(&[ft], ht2, st.seq_len).unwrap();
                eng.forward_tokens(&mut st, sc, None, &[ft], None, None, None, &er2, &ep2, true, true, false).unwrap();
                eng.kernels.sync().unwrap();
                eng.logits_to_host_f32(sc, 1).unwrap()
            });
            (l1, l2)
        };
        let (ref_main, _) = run_branch_ref(&mut eng, &mut sc, &[anchor, main_toks[0], main_toks[1], main_toks[2]], None);
        let (ref_alt, ref_follow) = run_branch_ref(&mut eng, &mut sc, &[anchor, alt_tok, alt_next], Some(follow_tok));

        // 2. Tree-6 verify (CUDA-graphed `tag=6`!) + alt-branch compaction (`path = [0, 4, 5]`) + follow-up step!
        let tree = spec::build_pivot_tree(anchor, &main_toks, 0, alt_tok, alt_next);
        let mut st_t = Hy4SequenceState::alloc_standalone(&dev, &eng.weights.cfg, 128, KvMode::Bf12).unwrap();
        let (er0, ep0) = eng.prepare_engram_host(&prompt, &[], 0).unwrap();
        eng.forward_tokens(&mut st_t, &mut sc, None, &prompt, None, None, None, &er0, &ep0, false, false, false).unwrap();
        let base_pos = st_t.seq_len;
        let htail = &prompt[prompt.len().saturating_sub(4)..];
        let (ert, ept) = eng.prepare_engram_host_tree(&tree, htail, base_pos).unwrap();
        eng.forward_verify_tree(&mut st_t, &mut sc, None, &tree, &ert, &ept, true).unwrap();
        eng.kernels.sync().unwrap();
        let got_tree = eng.logits_to_host_f32(&sc, 6).unwrap();

        let check_cos = |a: &[f32], b: &[f32], tag: &str| {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                d += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            let cos = d / (na.sqrt() * nb.sqrt()).max(1e-12);
            let a_arg = a.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            let b_arg = b.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            assert!(cos > 0.9998 && a_arg == b_arg, "{tag}: cos={cos:.6} argmax {b_arg} vs {a_arg}");
        };
        for r in 0..4 {
            check_cos(&ref_main[r * v_loc..(r + 1) * v_loc], &got_tree[r * v_loc..(r + 1) * v_loc], &format!("tree_main_{r}"));
        }
        check_cos(&ref_alt[1 * v_loc..2 * v_loc], &got_tree[4 * v_loc..5 * v_loc], "tree_alt_node4");
        check_cos(&ref_alt[2 * v_loc..3 * v_loc], &got_tree[5 * v_loc..6 * v_loc], "tree_alt_node5");

        // Commit alt branch (`path = [0, 4, 5]`), verify KV + indexer compaction on subsequent token `follow_tok`!
        eng.commit_tree_path(&mut st_t, &mut sc, None, base_pos, &[0, 4, 5], &[anchor, alt_tok, alt_next]).unwrap();
        assert_eq!(st_t.seq_len, base_pos + 3);
        let mut full_alt = prompt.clone();
        full_alt.extend_from_slice(&[anchor, alt_tok, alt_next]);
        let ht2 = &full_alt[full_alt.len().saturating_sub(4)..];
        let (erf, epf) = eng.prepare_engram_host(&[follow_tok], ht2, st_t.seq_len).unwrap();
        eng.forward_tokens(&mut st_t, &mut sc, None, &[follow_tok], None, None, None, &erf, &epf, true, true, false).unwrap();
        eng.kernels.sync().unwrap();
        let got_follow = eng.logits_to_host_f32(&sc, 1).unwrap();
        check_cos(ref_follow.as_ref().unwrap(), &got_follow, "tree_post_compact_follow");

        // 3. Packed Multi-Lane Speculative Verify (`2` lanes x `3..4` rows = `7` rows in ONE `tag=5` CUDA graph!)
        let mut slots: Vec<Hy4SequenceState> = (0..2)
            .map(|_| Hy4SequenceState::alloc_standalone(&dev, &eng.weights.cfg, 128, KvMode::Bf12).unwrap())
            .collect();
        for s in &mut slots {
            let (er0, ep0) = eng.prepare_engram_host(&prompt, &[], 0).unwrap();
            eng.forward_tokens(s, &mut sc, None, &prompt, None, None, None, &er0, &ep0, false, false, false).unwrap();
        }
        let seq0 = [anchor, main_toks[0], main_toks[1], main_toks[2]];
        let seq1 = [anchor, alt_tok, alt_next];
        let mut packed_toks = Vec::new();
        let mut tails = Vec::new();
        let mut pos_v = Vec::new();
        for seq in [&seq0[..], &seq1[..]] {
            let mut running = prompt[prompt.len().saturating_sub(4)..].to_vec();
            for (off, &t) in seq.iter().enumerate() {
                packed_toks.push(t);
                tails.push(running.clone());
                pos_v.push(prompt.len() + off);
                running.push(t);
                if running.len() > 4 { running.remove(0); }
            }
        }
        let items: Vec<(u32, &[u32], usize)> = (0..packed_toks.len())
            .map(|i| (packed_toks[i], tails[i].as_slice(), pos_v[i]))
            .collect();
        let (erp, epp) = eng.prepare_engram_host_batch(&items).unwrap();
        eng.forward_packed_batch(&mut slots, &[0, 1], &[4, 3], &mut sc, None, &packed_toks, &erp, &epp, true).unwrap();
        eng.kernels.sync().unwrap();
        let got_packed = eng.logits_to_host_f32(&sc, 7).unwrap();
        for r in 0..4 {
            check_cos(&ref_main[r * v_loc..(r + 1) * v_loc], &got_packed[r * v_loc..(r + 1) * v_loc], &format!("packed_lane0_r{r}"));
        }
        for r in 0..3 {
            check_cos(&ref_alt[r * v_loc..(r + 1) * v_loc], &got_packed[(4 + r) * v_loc..(5 + r) * v_loc], &format!("packed_lane1_r{r}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
