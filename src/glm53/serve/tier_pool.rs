//! `glm53::serve::tier_pool` — Host-RAM Tier-2 PrefixPool (`ST-KV-029` via `HostKvStager`),
//! `FrontierReplay` (`ST-PF-016`), `--turn-resume` (`ST-PF-019`), `--lane-reserve` (`ST-SERV-021`),
//! zero-penalty `Op::Park` (`ST-SERV-003`), and `ArmMeterV2` (`ST-SERV-005`).

use crate::dma_bypass::{align_up, FastEvent};
use crate::glm53::drafter::DrafterKvSnapshot;
use crate::glm53::gpu::{dp, Glm53Kernels};
use crate::glm53::model::state::{KvMode, KvSnapshot};
use crate::host_kv_stage::{
    resolve_host_prefix_pool_bytes, AsyncStream, CopySpan, HostKvStager, StageChunkOp,
    MAX_TILES_PER_CHUNK, STAGE_BUF_BYTES,
};
use crate::moe_tier::slab::PinnedHostBuf;
use crate::prefix_pool::{Entry, Pool, PFXPOOL2_MAX_DEPTH};
use anyhow::{Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

const FRONTIER_REPLAY_CAP: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontierMode {
    Off,
    Auto,
    On,
}

impl FrontierMode {
    pub fn from_opts() -> Self {
        match crate::opts::lookup("frontier-replay")
            .and_then(crate::opts::get)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("off" | "0" | "false" | "no") => Self::Off,
            Some("on" | "1" | "true" | "yes") => Self::On,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub fn enabled(self) -> bool {
        self != Self::Off
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct MlaLayerHostToc {
    kv: usize,
    kv_sc: usize,
    kv_rope: usize,
    idx_k: usize,
    idx_gate: usize,
    idx_pool: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostGlm53Meta {
    pub row_start: usize,
    pub mtp_row_start: usize,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub kv_mode_code: u8,
    pub byte_cost: usize,
    pub total_payload_bytes: usize,
    mtp_last_h: usize,
    mla: Vec<MlaLayerHostToc>,
    mtp_toc: Option<MlaLayerHostToc>,
    kda_lens: Vec<(usize, usize, usize, usize)>,
    drafter: Option<(usize, Vec<usize>, Vec<usize>)>,
}

fn encode_kv_mode(m: KvMode) -> u8 {
    match m {
        KvMode::Bf16 => 0,
        KvMode::Bf12 => 1,
        KvMode::Fp8 => 2,
        KvMode::Nvfp4 => 3,
    }
}

fn decode_kv_mode(c: u8) -> KvMode {
    match c {
        0 => KvMode::Bf16,
        1 => KvMode::Bf12,
        2 => KvMode::Fp8,
        _ => KvMode::Nvfp4,
    }
}

#[inline]
pub fn kv_mode_code(m: KvMode) -> u8 {
    encode_kv_mode(m)
}

pub struct Glm53StagerCtx {
    pub stager: HostKvStager,
    pub compute: AsyncStream,
    pub ev_sync: FastEvent,
}

pub fn new_glm53_stager(dev: &Arc<CudaDevice>) -> Result<Glm53StagerCtx> {
    dev.bind_to_thread()?;
    let module = "glm53_host_kv_stage";
    if dev.get_func(module, "stage_gather_tiles_b").is_none() {
        let ptx = cudarc::nvrtc::Ptx::from_src(crate::ptx_embed::GPU_BATCH);
        dev.load_ptx(ptx, module, &["stage_gather_tiles_b", "stage_scatter_tiles_b"])
            .context("load glm53 host_kv_stage kernels")?;
    }
    let gfn = dev
        .get_func(module, "stage_gather_tiles_b")
        .context("missing stage_gather_tiles_b")?;
    let sfn = dev
        .get_func(module, "stage_scatter_tiles_b")
        .context("missing stage_scatter_tiles_b")?;
    Ok(Glm53StagerCtx {
        stager: HostKvStager::new(dev, gfn, sfn)?,
        compute: AsyncStream::new(dev, "glm53_stage_cmp")?,
        ev_sync: FastEvent::new(dev)?,
    })
}

fn pack_stage_chunks(raw_spans: &[(u64, usize)]) -> (Vec<StageChunkOp>, usize) {
    let mut chunks: Vec<StageChunkOp> = Vec::new();
    let mut total_slab = 0usize;
    let mut cur_spans: Vec<CopySpan> = Vec::new();
    let mut cur_off = 0usize;
    let mut cur_tiles = 0usize;

    for &(ptr, bytes) in raw_spans {
        if ptr == 0 || bytes == 0 {
            continue;
        }
        let mut done = 0usize;
        while done < bytes {
            let max_rem_tiles = MAX_TILES_PER_CHUNK.saturating_sub(cur_tiles);
            let max_rem_bytes = STAGE_BUF_BYTES.saturating_sub(cur_off);
            if max_rem_tiles == 0 || max_rem_bytes < 16 {
                let c_bytes = align_up(cur_off, 16);
                chunks.push(StageChunkOp {
                    slab_off: total_slab,
                    slab_bytes: c_bytes,
                    spans: std::mem::take(&mut cur_spans),
                });
                total_slab += c_bytes;
                cur_off = 0;
                cur_tiles = 0;
                continue;
            }
            let cap = max_rem_bytes.min(max_rem_tiles * 65_536);
            let take = (bytes - done).min(cap);
            let take_aligned = if take == (bytes - done) { take } else { take & !15 };
            let step = take_aligned.max(take.min(16));
            cur_spans.push(CopySpan {
                gpu_ptr: ptr + done as u64,
                stage_off: cur_off,
                n_bytes: step,
            });
            cur_tiles += step.div_ceil(65_536);
            cur_off = align_up(cur_off + step, 16);
            done += step;
        }
    }
    if !cur_spans.is_empty() {
        let c_bytes = align_up(cur_off, 16);
        chunks.push(StageChunkOp {
            slab_off: total_slab,
            slab_bytes: c_bytes,
            spans: cur_spans,
        });
        total_slab += c_bytes;
    }
    (chunks, total_slab)
}

pub fn offload_snapshot_to_host(
    dev: &Arc<CudaDevice>,
    k: &Glm53Kernels,
    st: &mut Glm53StagerCtx,
    snap: &KvSnapshot,
    dsnap: Option<&DrafterKvSnapshot>,
) -> Result<(HostGlm53Meta, Arc<PinnedHostBuf>)> {
    let mut raw_spans: Vec<(u64, usize)> = Vec::new();
    let mtp_last_h = push_span_u16(&mut raw_spans, &snap.mtp_last_h);
    let mut mla = Vec::with_capacity(snap.mla_kv.len());
    for i in 0..snap.mla_kv.len() {
        mla.push(MlaLayerHostToc {
            kv: push_span_u8(&mut raw_spans, &snap.mla_kv[i]),
            kv_sc: push_span_f32(&mut raw_spans, &snap.mla_kv_sc[i]),
            kv_rope: push_span_u16(&mut raw_spans, &snap.mla_kv_rope[i]),
            idx_k: push_span_u16(&mut raw_spans, &snap.mla_idx_k[i]),
            idx_gate: push_span_u16(&mut raw_spans, &snap.mla_idx_gate[i]),
            idx_pool: push_span_u16(&mut raw_spans, &snap.mla_idx_pool[i]),
        });
    }
    let has_mtp = snap.mtp_kv.is_some()
        || snap.mtp_kv_sc.is_some()
        || snap.mtp_kv_rope.is_some()
        || snap.mtp_idx_k.is_some()
        || snap.mtp_idx_gate.is_some()
        || snap.mtp_idx_pool.is_some();
    let mtp_toc = has_mtp.then(|| MlaLayerHostToc {
        kv: push_span_u8(&mut raw_spans, &snap.mtp_kv),
        kv_sc: push_span_f32(&mut raw_spans, &snap.mtp_kv_sc),
        kv_rope: push_span_u16(&mut raw_spans, &snap.mtp_kv_rope),
        idx_k: push_span_u16(&mut raw_spans, &snap.mtp_idx_k),
        idx_gate: push_span_u16(&mut raw_spans, &snap.mtp_idx_gate),
        idx_pool: push_span_u16(&mut raw_spans, &snap.mtp_idx_pool),
    });
    let mut kda_lens = Vec::with_capacity(snap.kda_states.len());
    for (qc, kc, vc, rs) in &snap.kda_states {
        raw_spans.push((dp(qc), qc.len() * 2));
        raw_spans.push((dp(kc), kc.len() * 2));
        raw_spans.push((dp(vc), vc.len() * 2));
        raw_spans.push((dp(rs), rs.len() * 4));
        kda_lens.push((qc.len(), kc.len(), vc.len(), rs.len()));
    }
    let drafter = dsnap.map(|ds| {
        let mut kl = Vec::with_capacity(ds.k_rings.len());
        let mut vl = Vec::with_capacity(ds.v_rings.len());
        for (ko, vo) in ds.k_rings.iter().zip(ds.v_rings.iter()) {
            let kn = if let Some(b) = ko {
                raw_spans.push((dp(b), b.len() * 2));
                b.len()
            } else {
                0
            };
            let vn = if let Some(b) = vo {
                raw_spans.push((dp(b), b.len() * 2));
                b.len()
            } else {
                0
            };
            kl.push(kn);
            vl.push(vn);
        }
        (ds.ctx_len, kl, vl)
    });

    let (chunks, total_payload_bytes) = pack_stage_chunks(&raw_spans);
    let total_alloc = total_payload_bytes.max(16);
    let mut slab = PinnedHostBuf::alloc(dev, total_alloc, true)?;
    if !chunks.is_empty() {
        st.ev_sync.record(k.stream)?;
        st.ev_sync.wait_on_stream(st.compute.raw())?;
        st.stager
            .gather_to_host(st.compute.cuda_stream(), &mut slab, &chunks)?;
    }

    let meta = HostGlm53Meta {
        row_start: snap.row_start,
        mtp_row_start: snap.mtp_row_start,
        seq_len: snap.seq_len,
        mtp_seq_len: snap.mtp_seq_len,
        kv_mode_code: encode_kv_mode(snap.kv_mode),
        byte_cost: snap.byte_cost,
        total_payload_bytes,
        mtp_last_h,
        mla,
        mtp_toc,
        kda_lens,
        drafter,
    };
    Ok((meta, Arc::new(slab)))
}

pub fn restore_snapshot_from_host(
    dev: &Arc<CudaDevice>,
    k: &Glm53Kernels,
    st: &mut Glm53StagerCtx,
    meta: &HostGlm53Meta,
    slab: &Arc<PinnedHostBuf>,
) -> Result<(KvSnapshot, Option<DrafterKvSnapshot>)> {
    dev.bind_to_thread()?;
    let mut raw_spans: Vec<(u64, usize)> = Vec::new();
    let mtp_last_h = alloc_span_u16(dev, &mut raw_spans, meta.mtp_last_h)?;
    let mut mla_kv = Vec::with_capacity(meta.mla.len());
    let mut mla_kv_sc = Vec::with_capacity(meta.mla.len());
    let mut mla_kv_rope = Vec::with_capacity(meta.mla.len());
    let mut mla_idx_k = Vec::with_capacity(meta.mla.len());
    let mut mla_idx_gate = Vec::with_capacity(meta.mla.len());
    let mut mla_idx_pool = Vec::with_capacity(meta.mla.len());
    for t in &meta.mla {
        mla_kv.push(alloc_span_u8(dev, &mut raw_spans, t.kv)?);
        mla_kv_sc.push(alloc_span_f32(dev, &mut raw_spans, t.kv_sc)?);
        mla_kv_rope.push(alloc_span_u16(dev, &mut raw_spans, t.kv_rope)?);
        mla_idx_k.push(alloc_span_u16(dev, &mut raw_spans, t.idx_k)?);
        mla_idx_gate.push(alloc_span_u16(dev, &mut raw_spans, t.idx_gate)?);
        mla_idx_pool.push(alloc_span_u16(dev, &mut raw_spans, t.idx_pool)?);
    }
    let (mtp_kv, mtp_kv_sc, mtp_kv_rope, mtp_idx_k, mtp_idx_gate, mtp_idx_pool) =
        if let Some(ref t) = meta.mtp_toc {
            (
                alloc_span_u8(dev, &mut raw_spans, t.kv)?,
                alloc_span_f32(dev, &mut raw_spans, t.kv_sc)?,
                alloc_span_u16(dev, &mut raw_spans, t.kv_rope)?,
                alloc_span_u16(dev, &mut raw_spans, t.idx_k)?,
                alloc_span_u16(dev, &mut raw_spans, t.idx_gate)?,
                alloc_span_u16(dev, &mut raw_spans, t.idx_pool)?,
            )
        } else {
            (None, None, None, None, None, None)
        };
    let mut kda_states = Vec::with_capacity(meta.kda_lens.len());
    for &(ql, kl, vl, rl) in &meta.kda_lens {
        let qc = alloc_span_u16(dev, &mut raw_spans, ql)?.unwrap();
        let kc = alloc_span_u16(dev, &mut raw_spans, kl)?.unwrap();
        let vc = alloc_span_u16(dev, &mut raw_spans, vl)?.unwrap();
        let rs = alloc_span_f32(dev, &mut raw_spans, rl)?.unwrap();
        kda_states.push((qc, kc, vc, rs));
    }

    let mut d_byte_cost = 0usize;
    let dsnap = if let Some((ctx_len, ref kl, ref vl)) = meta.drafter {
        let mut k_rings = Vec::with_capacity(kl.len());
        let mut v_rings = Vec::with_capacity(vl.len());
        for (&kn, &vn) in kl.iter().zip(vl.iter()) {
            d_byte_cost += (kn + vn) * 2;
            k_rings.push(alloc_span_u16(dev, &mut raw_spans, kn)?);
            v_rings.push(alloc_span_u16(dev, &mut raw_spans, vn)?);
        }
        Some(DrafterKvSnapshot {
            k_rings,
            v_rings,
            ctx_len,
            byte_cost: d_byte_cost,
        })
    } else {
        None
    };

    let (chunks, total_need) = pack_stage_chunks(&raw_spans);
    anyhow::ensure!(
        total_need == meta.total_payload_bytes,
        "host restore payload mismatch: {total_need} vs {}",
        meta.total_payload_bytes
    );
    if !chunks.is_empty() {
        st.stager
            .scatter_from_host(st.compute.cuda_stream(), slab, &chunks, false)?;
        st.stager.wait_op_on_stream(k.stream)?;
        // Also complete scatter before GPU allocations inside `chunks` drop if caller uses `k.stream`.
        k.sync()?;
    }

    let kv = KvSnapshot {
        row_start: meta.row_start,
        mtp_row_start: meta.mtp_row_start,
        seq_len: meta.seq_len,
        mtp_seq_len: meta.mtp_seq_len,
        kv_mode: decode_kv_mode(meta.kv_mode_code),
        mtp_last_h,
        mla_kv,
        mla_kv_sc,
        mla_kv_rope,
        mla_idx_k,
        mla_idx_gate,
        mla_idx_pool,
        mtp_kv,
        mtp_kv_sc,
        mtp_kv_rope,
        mtp_idx_k,
        mtp_idx_gate,
        mtp_idx_pool,
        kda_states,
        byte_cost: meta.byte_cost,
    };
    Ok((kv, dsnap))
}

#[derive(Clone, Debug, Default)]
struct ArmStats {
    spec_rate: f32,
    plain_rate: f32,
    steps: usize,
    use_spec: bool,
    probing_arm: Option<bool>,
    probe_tokens: usize,
    probe_ms: f32,
    probe_steps: usize,
}

/// `--spec-lanes-max auto` / Arm Meter v2 (`ST-SERV-005`): dynamically measures sustained
/// delivered `tok/ms` per concurrency `B` between speculative steps and plain shared steps.
pub struct ArmMeterV2 {
    enabled: bool,
    per_b: Vec<ArmStats>,
}

impl ArmMeterV2 {
    pub fn from_opts(max_batch: usize) -> Self {
        let val = crate::opts::lookup("spec-lanes-max")
            .and_then(crate::opts::get)
            .map(|s| s.trim().to_ascii_lowercase());
        let enabled = !matches!(val.as_deref(), Some("0" | "off" | "false" | "no" | "1"));
        let mut per_b = vec![ArmStats::default(); max_batch + 1];
        for b in 0..=max_batch {
            per_b[b].use_spec = true;
        }
        Self { enabled, per_b }
    }

    pub fn should_spec(&mut self, b: usize) -> bool {
        if !self.enabled || b <= 1 {
            return true;
        }
        let Some(st) = self.per_b.get_mut(b) else {
            return true;
        };
        if let Some(pa) = st.probing_arm {
            return pa;
        }
        if st.steps > 0 && st.steps % 192 == 0 {
            let alt = !st.use_spec;
            st.probing_arm = Some(alt);
            st.probe_tokens = 0;
            st.probe_ms = 0.0;
            st.probe_steps = 0;
            return alt;
        }
        st.use_spec
    }

    pub fn observe(&mut self, b: usize, ran_spec: bool, delivered_toks: usize, elapsed_ms: f32) {
        let Some(st) = self.per_b.get_mut(b) else {
            return;
        };
        let dt = elapsed_ms.max(0.1);
        let rate = (delivered_toks as f32) / dt;
        st.steps += 1;
        if let Some(pa) = st.probing_arm {
            if pa == ran_spec {
                st.probe_tokens += delivered_toks;
                st.probe_ms += dt;
                st.probe_steps += 1;
                if st.probe_steps >= 16 {
                    let p_rate = (st.probe_tokens as f32) / st.probe_ms.max(0.1);
                    if pa {
                        st.spec_rate = p_rate;
                    } else {
                        st.plain_rate = p_rate;
                    }
                    if st.spec_rate > 0.0 && st.plain_rate > 0.0 {
                        st.use_spec = st.spec_rate >= st.plain_rate * 0.98;
                    }
                    st.probing_arm = None;
                }
            }
            return;
        }
        let alpha = 0.15f32;
        if ran_spec {
            st.spec_rate = if st.spec_rate <= 0.0 {
                rate
            } else {
                st.spec_rate * (1.0 - alpha) + rate * alpha
            };
        } else {
            st.plain_rate = if st.plain_rate <= 0.0 {
                rate
            } else {
                st.plain_rate * (1.0 - alpha) + rate * alpha
            };
        }
    }
}

pub struct Glm53TierMgr {
    pub host_pool: Pool<(u64, u64, HostGlm53Meta, Arc<PinnedHostBuf>)>,
    pub stager: Option<Glm53StagerCtx>,
    pub frontier_mode: FrontierMode,
    pub lane_cfg: crate::lane_reserve::Cfg,
    pub lane_state: crate::lane_reserve::State,
    pub turn_nt: crate::turn_resume::NtMode,
    pub idle_park_ms: u64,
    pub tail_ckpt_level: usize,
    pub slot_finished_at: Vec<Option<Instant>>,
    pub slot_normal_finish: Vec<bool>,
    pub arm_meter: ArmMeterV2,
}

impl Glm53TierMgr {
    pub fn from_opts(prefix_on: bool, world: usize, max_batch: usize) -> Self {
        let host_gb_opt = crate::opts::lookup("prefix-pool-host-gb")
            .and_then(crate::opts::get)
            .and_then(|s| {
                let t = s.trim();
                if t.eq_ignore_ascii_case("auto") {
                    Some(-1)
                } else {
                    t.parse::<i64>().ok()
                }
            })
            .unwrap_or(-1);
        let is_uma = crate::memwatch::is_integrated_uma();
        let avail = crate::memwatch::mem_available_bytes();
        let pool_gb_req = crate::opts::lookup("prefix-pool-gb")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(8);
        let vram_pool_gb = if is_uma { pool_gb_req } else { 0 };
        let host_bytes = resolve_host_prefix_pool_bytes(
            prefix_on,
            is_uma,
            world,
            vram_pool_gb,
            pool_gb_req,
            host_gb_opt,
            6,
            avail,
        );
        if host_bytes > 0 {
            crate::boot_report::notice(&format!(
                "glm53 Host-RAM Tier-2 PrefixPool: {:.1} GiB (HostKvStager DMA)",
                host_bytes as f64 / (1u64 << 30) as f64
            ));
        }

        let lr_s = crate::opts::lookup("lane-reserve")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let lr_pat = crate::opts::lookup("lane-reserve-patience")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(150);
        let lr_swap = crate::opts::lookup("lane-reserve-swap")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(60);
        let lane_cfg = if lr_s > 0 {
            crate::lane_reserve::Cfg::on(lr_s, lr_pat, lr_swap)
        } else {
            crate::lane_reserve::Cfg::off()
        };

        let turn_on = crate::opts::lookup("turn-resume")
            .and_then(crate::opts::get)
            .map_or(false, |s| crate::opts::is_on_value(&s));
        let turn_nt = if turn_on {
            crate::opts::lookup("next-turn-prefill")
                .and_then(crate::opts::get)
                .map(|s| crate::turn_resume::NtMode::parse(s.trim()))
                .filter(|&m| m != crate::turn_resume::NtMode::Off)
                .unwrap_or(crate::turn_resume::NtMode::On)
        } else {
            crate::turn_resume::NtMode::Off
        };
        if turn_nt != crate::turn_resume::NtMode::Off {
            crate::turn_resume::set_accepting(true);
            crate::turn_resume::MODE_RESUME.store(1, std::sync::atomic::Ordering::Relaxed);
            crate::turn_resume::MODE_NTP.store(1, std::sync::atomic::Ordering::Relaxed);
        }

        let idle_park_ms = crate::opts::lookup("dsv41-idle-park-ms")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1000);
        let tail_ckpt_level = crate::opts::lookup("prefix-tail-ckpt")
            .and_then(crate::opts::get)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);

        Self {
            host_pool: Pool::new(host_bytes),
            stager: None,
            frontier_mode: FrontierMode::from_opts(),
            lane_cfg,
            lane_state: crate::lane_reserve::State::new(),
            turn_nt,
            idle_park_ms,
            tail_ckpt_level,
            slot_finished_at: vec![None; max_batch],
            slot_normal_finish: vec![false; max_batch],
            arm_meter: ArmMeterV2::from_opts(max_batch),
        }
    }

    pub fn ensure_stager(&mut self, dev: &Arc<CudaDevice>) -> Result<&mut Glm53StagerCtx> {
        if self.stager.is_none() {
            self.stager = Some(new_glm53_stager(dev)?);
        }
        Ok(self.stager.as_mut().unwrap())
    }

    pub fn handle_tier1_evictions(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &Glm53Kernels,
        tp_coord: &mut Option<crate::glm53::tp::TpCoordinator>,
        evicted: Vec<Entry<(u64, u64, KvSnapshot, Option<DrafterKvSnapshot>)>>,
    ) {
        for e in evicted {
            let (key, vl_digest, snap, dsnap) = e.buf;
            if self.host_pool.on()
                && e.parent.is_none()
                && snap.row_start == 0
                && (snap.byte_cost as u64) <= self.host_pool.cap_bytes()
            {
                let res = (|| -> Result<()> {
                    if let Some(c) = tp_coord.as_mut() {
                        c.broadcast(&crate::glm53::tp::TpOp::HostOffloadPrefix { key })?;
                    }
                    let st = self.ensure_stager(dev)?;
                    let (meta, slab) =
                        offload_snapshot_to_host(dev, k, st, &snap, dsnap.as_ref())?;
                    let bc = (meta.total_payload_bytes as u64).max(1);
                    let host_evicted = self
                        .host_pool
                        .insert_marked_matching(
                            e.toks.clone(),
                            bc,
                            (key, vl_digest, meta, slab),
                            e.marks.clone(),
                            None,
                            Vec::new(),
                            |&(_, vd, _, _)| vd == vl_digest,
                        )
                        .1;
                    for he in host_evicted {
                        if let Some(c) = tp_coord.as_mut() {
                            c.broadcast(&crate::glm53::tp::TpOp::HostEvictPrefix { key: he.buf.0 })?;
                        }
                    }
                    Ok(())
                })();
                if let Err(err) = res {
                    crate::dreprintln!("[glm53-host-kv] offload failed: {err:#}");
                }
            }
            if let Some(c) = tp_coord.as_mut() {
                let _ = c.broadcast(&crate::glm53::tp::TpOp::EvictPrefix { key });
            }
            drop(snap);
            drop(dsnap);
        }
    }

    /// Check Host-RAM Tier-2 PrefixPool for a deeper hit than `tier1_best` and promote directly
    /// into Tier-1 GPU `prefix_pool` in TP lockstep!
    pub fn maybe_promote_host_hit(
        &mut self,
        dev: &Arc<CudaDevice>,
        k: &Glm53Kernels,
        tp_coord: &mut Option<crate::glm53::tp::TpCoordinator>,
        prefix_pool: &mut Pool<(u64, u64, KvSnapshot, Option<DrafterKvSnapshot>)>,
        prompt: &[u32],
        max_match: usize,
        vl_digest: u64,
        kv_mode: KvMode,
    ) -> Result<bool> {
        if !self.host_pool.on() || self.host_pool.is_empty() {
            return Ok(false);
        }
        let kvc = encode_kv_mode(kv_mode);
        let Some((hi, h_n)) = self
            .host_pool
            .lookup_matching(prompt, max_match, |&(_, vd, ref m, _)| {
                vd == vl_digest && m.seq_len > 0 && m.kv_mode_code == kvc
            })
        else {
            return Ok(false);
        };
        let tier1_best = prefix_pool
            .lookup_matching(prompt, max_match, |&(_, vd, ref s, _)| {
                vd == vl_digest && s.kv_mode == kv_mode
            })
            .map_or(0, |(_, n)| n);
        if h_n <= tier1_best {
            return Ok(false);
        }
        self.host_pool.touch(hi);
        let entry = self.host_pool.get(hi).unwrap();
        let toks = entry.toks.clone();
        let marks = entry.marks.clone();
        let key = entry.buf.0;
        let meta = entry.buf.2.clone();
        let slab = entry.buf.3.clone();
        let st = self.ensure_stager(dev)?;
        let (snap, dsnap) = restore_snapshot_from_host(dev, k, st, &meta, &slab)?;
        let sbytes = (snap.byte_cost + dsnap.as_ref().map_or(0, |d| d.byte_cost)) as u64;
        if let Some(c) = tp_coord.as_mut() {
            c.broadcast(&crate::glm53::tp::TpOp::RestoreHostPrefix { key })?;
        }
        if let Some(ev) = prefix_pool.make_room(sbytes, toks.len()) {
            self.handle_tier1_evictions(dev, k, tp_coord, ev);
        }
        let _ = prefix_pool.insert_marked(
            toks.clone(),
            sbytes.max(1),
            (key, vl_digest, snap, dsnap),
            marks,
            None,
            vec![(toks.len(), key)],
        );
        Ok(true)
    }

    /// Conversation-aware admission choice (`--lane-reserve`, `ST-SERV-021`):
    /// matches pending jobs against warm idle slots and returns `(pending_idx, free_slot)`.
    pub fn pick_admission_and_slot(
        &mut self,
        pending: &VecDeque<(crate::glm53::serve::Job, Instant)>,
        slot_busy: &[bool],
        slot_toks: &[(Vec<u32>, u64)],
        slot_last_used: &[u64],
        max_alloc_slots: usize,
        allow_prefix: bool,
    ) -> (usize, Option<usize>) {
        if pending.is_empty() {
            return (0, None);
        }
        let free_slots: Vec<usize> = (0..max_alloc_slots).filter(|&s| !slot_busy[s]).collect();
        if free_slots.is_empty() {
            return (0, None);
        }

        let find_warm_slot = |job: &crate::glm53::serve::Job| -> Option<(usize, usize)> {
            free_slots
                .iter()
                .copied()
                .filter(|&s| slot_toks[s].1 == job.vl_digest && !slot_toks[s].0.is_empty())
                .filter_map(|s| {
                    let lcp = slot_toks[s]
                        .0
                        .iter()
                        .zip(job.prompt_ids.iter())
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(job.prompt_ids.len().saturating_sub(1));
                    (lcp >= 64).then_some((lcp, s))
                })
                .max_by_key(|&(lcp, _)| lcp)
                .map(|(lcp, s)| (s, lcp))
        };

        // First: fast conversation / warm-prefix affinity match even when --lane-reserve == 0
        if allow_prefix && self.lane_cfg.reserve.is_zero() {
            let mut best: Option<(usize, usize, usize)> = None;
            for (pi, (job, _)) in pending.iter().enumerate() {
                if let Some((s, lcp)) = find_warm_slot(job) {
                    if best.map_or(true, |(bl, _, _)| lcp > bl) {
                        best = Some((lcp, pi, s));
                    }
                }
            }
            if let Some((_, pi, s)) = best {
                return (pi, Some(s));
            }
            let lru = free_slots.into_iter().min_by_key(|&s| slot_last_used[s]);
            return (0, lru);
        }

        if !self.lane_cfg.reserve.is_zero() {
            let now = Instant::now();
            let sviews: Vec<crate::lane_reserve::SlotView> = (0..max_alloc_slots)
                .map(|s| crate::lane_reserve::SlotView {
                    busy: slot_busy[s],
                    has_snapshot: !slot_toks[s].0.is_empty(),
                    released_at: self.slot_finished_at[s],
                    normal_finish: self.slot_normal_finish[s],
                })
                .collect();
            let wviews: Vec<crate::lane_reserve::WaitView> = pending
                .iter()
                .map(|(jb, arr)| crate::lane_reserve::WaitView {
                    arrived_at: *arr,
                    own_slot: find_warm_slot(jb).map(|(s, _)| s),
                })
                .collect();
            let pl = crate::lane_reserve::plan(&self.lane_cfg, &mut self.lane_state, now, &sviews, &wviews);
            if let crate::lane_reserve::Plan::Admit {
                waiting_index,
                allowed,
                kind,
            } = pl
            {
                let chosen = match kind {
                    crate::lane_reserve::Kind::Own => allowed.first().copied(),
                    _ => allowed
                        .iter()
                        .copied()
                        .filter(|&s| slot_toks[s].0.is_empty())
                        .min_by_key(|&s| slot_last_used[s])
                        .or_else(|| allowed.iter().copied().min_by_key(|&s| slot_last_used[s])),
                };
                return (waiting_index, chosen);
            }
        }
        let lru = free_slots.into_iter().min_by_key(|&s| slot_last_used[s]);
        (0, lru)
    }

    pub fn frontier_replay_match(
        &self,
        slot_len: usize,
        slot_toks: &(Vec<u32>, u64),
        prompt_ids: &[u32],
        vl_digest: u64,
        ckpt_pos: usize,
    ) -> Option<usize> {
        if !self.frontier_mode.enabled() || slot_toks.1 != vl_digest || slot_len < 64 {
            return None;
        }
        let max_lcp = slot_len.min(slot_toks.0.len()).min(prompt_ids.len().saturating_sub(1));
        let lcp = slot_toks.0[..max_lcp]
            .iter()
            .zip(prompt_ids[..max_lcp].iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp >= 64 && lcp >= ckpt_pos && (ckpt_pos == 0 || lcp - ckpt_pos <= FRONTIER_REPLAY_CAP) {
            Some(lcp)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_meter_v2_and_lane_reserve_unit_sanity() {
        let mut arm = ArmMeterV2::from_opts(8);
        assert!(arm.should_spec(2));
        arm.observe(2, true, 12, 10.0);
        arm.observe(2, false, 6, 10.0);
        assert!(arm.per_b[2].spec_rate > arm.per_b[2].plain_rate);

        let now = Instant::now();
        let mgr_cfg = crate::lane_reserve::Cfg::on(20, 150, 60);
        let slots = vec![
            crate::lane_reserve::SlotView {
                busy: false,
                has_snapshot: true,
                released_at: Some(now),
                normal_finish: true,
            },
            crate::lane_reserve::SlotView {
                busy: false,
                has_snapshot: true,
                released_at: Some(now),
                normal_finish: true,
            },
        ];
        let mut st = crate::lane_reserve::State::new();
        let waits = vec![crate::lane_reserve::WaitView {
            arrived_at: now,
            own_slot: Some(1),
        }];
        let pl = crate::lane_reserve::plan(&mgr_cfg, &mut st, now, &slots, &waits);
        assert!(matches!(
            pl,
            crate::lane_reserve::Plan::Admit {
                waiting_index: 0,
                kind: crate::lane_reserve::Kind::Own,
                ..
            }
        ));
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn host_tier2_stager_roundtrip_parity() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let k = Glm53Kernels::global(&dev)?;
        let mut st = new_glm53_stager(&dev)?;

        let q = dev.htod_sync_copy(&(0..256u16).collect::<Vec<_>>())?;
        let kc = dev.htod_sync_copy(&(100..356u16).collect::<Vec<_>>())?;
        let vc = dev.htod_sync_copy(&(200..456u16).collect::<Vec<_>>())?;
        let rs = dev.htod_sync_copy(&(0..128usize).map(|i| i as f32 * 0.25).collect::<Vec<_>>())?;
        let mla = dev.htod_sync_copy(&(0..4096usize).map(|i| (i & 0xFF) as u8).collect::<Vec<_>>())?;
        let idx_k = dev.htod_sync_copy(&(500..1012u16).collect::<Vec<_>>())?;
        let kr = dev.htod_sync_copy(&(700..956u16).collect::<Vec<_>>())?;
        let vr = dev.htod_sync_copy(&(900..1156u16).collect::<Vec<_>>())?;

        let snap = KvSnapshot {
            row_start: 0,
            mtp_row_start: 0,
            seq_len: 16,
            mtp_seq_len: 0,
            kv_mode: KvMode::Bf12,
            mtp_last_h: None,
            mla_kv: vec![Some(mla)],
            mla_kv_sc: vec![None],
            mla_kv_rope: vec![None],
            mla_idx_k: vec![Some(idx_k)],
            mla_idx_gate: vec![None],
            mla_idx_pool: vec![None],
            mtp_kv: None,
            mtp_kv_sc: None,
            mtp_kv_rope: None,
            mtp_idx_k: None,
            mtp_idx_gate: None,
            mtp_idx_pool: None,
            kda_states: vec![(q, kc, vc, rs)],
            byte_cost: 10_000,
        };
        let dsnap = DrafterKvSnapshot {
            k_rings: vec![Some(kr)],
            v_rings: vec![Some(vr)],
            ctx_len: 16,
            byte_cost: 1024,
        };

        let (meta, slab) = offload_snapshot_to_host(&dev, k, &mut st, &snap, Some(&dsnap))?;
        let (r_snap, r_dsnap) = restore_snapshot_from_host(&dev, k, &mut st, &meta, &slab)?;
        let r_ds = r_dsnap.expect("dsnap restored");
        assert_eq!(r_snap.seq_len, 16);
        assert_eq!(
            dev.dtoh_sync_copy(snap.mla_kv[0].as_ref().unwrap())?,
            dev.dtoh_sync_copy(r_snap.mla_kv[0].as_ref().unwrap())?
        );
        assert_eq!(
            dev.dtoh_sync_copy(&snap.kda_states[0].3)?,
            dev.dtoh_sync_copy(&r_snap.kda_states[0].3)?
        );
        assert_eq!(
            dev.dtoh_sync_copy(dsnap.k_rings[0].as_ref().unwrap())?,
            dev.dtoh_sync_copy(r_ds.k_rings[0].as_ref().unwrap())?
        );
        Ok(())
    }
}

fn push_span_u8(raw_spans: &mut Vec<(u64, usize)>, s: &Option<CudaSlice<u8>>) -> usize {
    if let Some(b) = s {
        raw_spans.push((dp(b), b.len()));
        b.len()
    } else {
        0
    }
}

fn push_span_u16(raw_spans: &mut Vec<(u64, usize)>, s: &Option<CudaSlice<u16>>) -> usize {
    if let Some(b) = s {
        raw_spans.push((dp(b), b.len() * 2));
        b.len()
    } else {
        0
    }
}

fn push_span_f32(raw_spans: &mut Vec<(u64, usize)>, s: &Option<CudaSlice<f32>>) -> usize {
    if let Some(b) = s {
        raw_spans.push((dp(b), b.len() * 4));
        b.len()
    } else {
        0
    }
}

fn alloc_span_u8(
    dev: &Arc<CudaDevice>,
    raw_spans: &mut Vec<(u64, usize)>,
    len: usize,
) -> Result<Option<CudaSlice<u8>>> {
    if len == 0 {
        return Ok(None);
    }
    let b = unsafe { dev.alloc::<u8>(len)? };
    raw_spans.push((dp(&b), len));
    Ok(Some(b))
}

fn alloc_span_u16(
    dev: &Arc<CudaDevice>,
    raw_spans: &mut Vec<(u64, usize)>,
    len: usize,
) -> Result<Option<CudaSlice<u16>>> {
    if len == 0 {
        return Ok(None);
    }
    let b = unsafe { dev.alloc::<u16>(len)? };
    raw_spans.push((dp(&b), len * 2));
    Ok(Some(b))
}

fn alloc_span_f32(
    dev: &Arc<CudaDevice>,
    raw_spans: &mut Vec<(u64, usize)>,
    len: usize,
) -> Result<Option<CudaSlice<f32>>> {
    if len == 0 {
        return Ok(None);
    }
    let b = unsafe { dev.alloc::<f32>(len)? };
    raw_spans.push((dp(&b), len * 4));
    Ok(Some(b))
}
