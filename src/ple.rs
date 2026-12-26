//! qwen4_exp (Qwen3.8-Flash-Next) PLE — the hashed n-gram embedding table.
//!
//! The PLE layer looks up, for every token, `ngram_heads` rows of a 320M-row table, indexed by
//! hashes of the token's 2-gram and 3-gram contexts (the current token plus the 1–2 preceding ones,
//! with an EOS-resets-the-context rule). This module owns everything that is NOT a GPU kernel:
//!
//!   * the hash (`PleHash`): splitmix64-seeded per-position multipliers, the per-head prime vocab
//!     sizes and offsets, and the EOS context rule — a line-by-line transcription of
//!     `Qwen4ExpTextNGramEmbedding` (modeling_qwen4_exp.py). The device kernel `ple_hash_b`
//!     computes the same ids from the same tables; this host version is the reference for it AND
//!     the producer of row ids when the table is offloaded to SSD;
//!   * the on-disk table produced by `--quantize` (`ple_ngram_nvfp4.bin` + `.json`, see
//!     `quant::quantize_ple_rows`): 96-B NVFP4 row records, one reciprocal global scale per source
//!     shard;
//!   * the SSD reader (`PleSsd`): `pread` of the requested records, fanned out over threads, into
//!     a host staging buffer the GPU dequantizes. Random 96-B reads: 16 per decode token, N*16 per
//!     prefill chunk — the NVMe page cache keeps the hot rows.

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::Path;

const MASK64: u128 = (1u128 << 64) - 1;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let mut v = v.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// `_build_layer_multipliers`: one odd multiplier per n-gram position, bounded so token*mult never
/// exceeds i64::MAX (the reference multiplies in int64 and never wraps — see the assert below).
pub fn layer_multipliers(unigram_vocab: u64, ngram_size: usize, ple_layer_index: u64, seed: u64) -> Vec<i64> {
    let max_long: u64 = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size).map(|i| {
        let v = ((base_seed as u128 + (SPLITMIX_GAMMA as u128) * (i as u128 + 1)) & MASK64) as u64;
        (2 * (splitmix64(v) % half_bound) + 1) as i64
    }).collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 { return false; }
    if v % 2 == 0 { return v == 2; }
    let mut d = 3u64;
    while d * d <= v { if v % d == 0 { return false; } d += 2; }
    true
}

/// `_find_nth_prime_after(start, count)`: the count-th prime strictly greater than `start`.
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count { p += 1; while !is_prime(p) { p += 1; } }
    p
}

/// The n-gram hash tables for one PLE layer.
#[derive(Clone, Debug)]
pub struct PleHash {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub multipliers: Vec<i64>,     // [ngram_size]
    pub head_vocab: Vec<i64>,      // [ngram_heads]
    pub head_offset: Vec<i64>,     // [ngram_heads]
    pub total_rows: usize,         // padded to the config divisor
    pub eos: i32,
}

impl PleHash {
    pub fn new(cfg: &crate::qwen::Config) -> Self {
        let ngram_size = cfg.ple_ngram_size;
        let heads = cfg.ple_heads();
        let mut head_vocab = Vec::with_capacity(heads);
        let mut head_offset = Vec::with_capacity(heads);
        let mut total = 0u64;
        // Primes are consecutive: p_{k+1} = next prime after p_k, so walk once instead of k times.
        let mut p = cfg.ple_vocab_base as u64 - 1;
        for _ in 0..heads {
            p = nth_prime_after(p, 1);
            head_vocab.push(p as i64);
            head_offset.push(total as i64);
            total += p;
        }
        let div = cfg.ple_vocab_divisor as u64;
        let total_rows = (total.div_ceil(div) * div) as usize;
        Self {
            ngram_size, heads_per_ngram: cfg.ple_heads_per_ngram,
            multipliers: layer_multipliers(cfg.vocab_size as u64, ngram_size, 0, cfg.ple_seed),
            head_vocab, head_offset, total_rows, eos: cfg.eos_token_id as i32,
        }
    }

    pub fn ngram_heads(&self) -> usize { self.head_vocab.len() }

    /// The i64 table the device kernel reads: [multipliers | head_vocab | head_offset].
    pub fn device_table(&self) -> Vec<i64> {
        let mut t = self.multipliers.clone();
        t.extend_from_slice(&self.head_vocab);
        t.extend_from_slice(&self.head_offset);
        t
    }

    /// Row ids for one token. `ctx` is the token's context OLDEST FIRST, `ngram_size` long, ending
    /// with the token itself (`ctx[ngram_size-1]`); missing history is EOS. The EOS rule of
    /// `_shift_right_ignore_eos`: the token `p` positions back is replaced by EOS if any token in
    /// positions [i-p, i-1] is EOS (an EOS resets the n-gram context of everything after it).
    pub fn row_ids(&self, ctx: &[i32], out: &mut [i64]) {
        let n = self.ngram_size;
        debug_assert_eq!(ctx.len(), n);
        debug_assert_eq!(out.len(), self.ngram_heads());
        // shifted[p] = token p back (EOS-normalized)
        let mut shifted = [0i64; 8];
        shifted[0] = ctx[n - 1] as i64;
        let mut blocked = false;
        for p in 1..n {
            let t = ctx[n - 1 - p];
            if t == self.eos { blocked = true; }
            shifted[p] = if blocked { self.eos as i64 } else { t as i64 };
        }
        for ng in 2..=n {
            let start = (ng - 2) * self.heads_per_ngram;
            let mut mixed: i64 = shifted[0].wrapping_mul(self.multipliers[0]);
            for p in 1..ng { mixed ^= shifted[p].wrapping_mul(self.multipliers[p]); }
            for j in 0..self.heads_per_ngram {
                let h = start + j;
                out[h] = mixed.rem_euclid(self.head_vocab[h]) + self.head_offset[h];
            }
        }
    }
}

/// `ple_ngram_nvfp4.json` — the quantizer's table sidecar.
#[derive(Clone, Debug)]
pub struct PleTableMeta {
    pub file: std::path::PathBuf,
    pub dim: usize,
    pub record_bytes: usize,
    pub num_shards: usize,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub shard_global_scales: Vec<f32>,
}

impl PleTableMeta {
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let p = model_dir.join("ple_ngram_nvfp4.json");
        let raw = std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("{}: {e} (quantize with `pletable:nvfp4`)", p.display()))?;
        let j: serde_json::Value = serde_json::from_str(&raw)?;
        anyhow::ensure!(j["format"].as_str() == Some("ple-rows-nvfp4-v1"), "unknown PLE table format {:?}", j["format"]);
        anyhow::ensure!(j["complete"].as_bool() == Some(true), "PLE table is marked INCOMPLETE (smoke-run artifact?)");
        let scales: Vec<f32> = j["shard_global_scales"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let m = Self {
            file: model_dir.join(j["file"].as_str().unwrap_or("ple_ngram_nvfp4.bin")),
            dim: j["dim"].as_u64().unwrap() as usize,
            record_bytes: j["record_bytes"].as_u64().unwrap() as usize,
            num_shards: j["num_shards"].as_u64().unwrap() as usize,
            rows_per_shard: j["rows_per_shard"].as_u64().unwrap() as usize,
            total_rows: j["total_rows"].as_u64().unwrap() as usize,
            shard_global_scales: scales,
        };
        anyhow::ensure!(m.shard_global_scales.len() == m.num_shards, "PLE sidecar: scale count != shard count");
        let exp_rb = crate::quant::ple_nvfp4_rec_bytes(m.dim);
        anyhow::ensure!(m.dim > 0 && m.dim % crate::quant::BLOCK == 0 && m.record_bytes == exp_rb && m.record_bytes <= 128,
                        "PLE sidecar geometry {}x{} unsupported (expected {}x{exp_rb})", m.dim, m.record_bytes, m.dim);
        let len = std::fs::metadata(&m.file)?.len();
        anyhow::ensure!(len == (m.total_rows * m.record_bytes) as u64,
                        "{}: {len} bytes, expected {}", m.file.display(), m.total_rows * m.record_bytes);
        Ok(m)
    }
}

/// ModelOpt sharded NVFP4 PLE metadata discovered directly from `model.safetensors.index.json`
/// (`model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{0..N-1}.{weight,weight_scale}`
/// + `weight_scale_2`), enabling zero-conversion boot of ModelOpt FP4-Local checkpoints (e.g.
/// `nvidia/Qwen4-35B-A3B-FP4-Local`).
#[derive(Clone, Debug)]
pub struct PleNvfp4ShardLoc {
    pub w_file: std::path::PathBuf,
    pub w_offset: u64,
    pub s_file: std::path::PathBuf,
    pub s_offset: u64,
    pub rows: usize,
    /// Reciprocal global scale for `ple_dequant_rows_b` (`w = e2m1 * e4m3 / inv_gs`, so `inv_gs = 1 / weight_scale_2`).
    pub inv_gs: f32,
}

#[derive(Clone, Debug)]
pub struct PleNvfp4ShardedMeta {
    pub dim: usize,
    pub record_bytes: usize,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub shards: Vec<PleNvfp4ShardLoc>,
    pub shard_global_scales: Vec<f32>,
}

impl PleNvfp4ShardedMeta {
    pub fn discover(model_dir: &Path, ple_layer: usize) -> anyhow::Result<Option<Self>> {
        use std::io::Read;
        use std::os::unix::fs::FileExt;
        let idx_path = model_dir.join("model.safetensors.index.json");
        if !idx_path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&idx_path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let Some(wm) = v.get("weight_map").and_then(|x| x.as_object()) else { return Ok(None); };
        let prefix_ng = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_");
        let prefix_direct = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.shard_");
        let mut by_idx: Vec<(usize, String, String, String)> = Vec::new();
        for (k, fv) in wm {
            let matched = k.strip_prefix(&prefix_ng).map(|r| (r, &prefix_ng))
                .or_else(|| k.strip_prefix(&prefix_direct).map(|r| (r, &prefix_direct)));
            if let Some((rest, pref)) = matched {
                if let Some(num_s) = rest.strip_suffix(".weight") {
                    if let (Ok(idx), Some(fname)) = (num_s.parse::<usize>(), fv.as_str()) {
                        let stem = format!("{pref}{num_s}");
                        by_idx.push((idx, k.clone(), stem, fname.to_string()));
                    }
                }
            }
        }
        if by_idx.is_empty() {
            return Ok(None);
        }
        by_idx.sort_by_key(|x| x.0);
        let mut hdr_cache: HashMap<String, (u64, serde_json::Value)> = HashMap::new();
        fn ensure_hdr(hdr_cache: &mut HashMap<String, (u64, serde_json::Value)>, model_dir: &Path, fname: &str) -> anyhow::Result<()> {
            use std::io::Read;
            if !hdr_cache.contains_key(fname) {
                let p = model_dir.join(fname);
                let mut f = std::fs::File::open(&p)?;
                let mut lenb = [0u8; 8];
                f.read_exact(&mut lenb)?;
                let hlen = u64::from_le_bytes(lenb);
                anyhow::ensure!(hlen > 0 && hlen <= (1 << 28), "{}: bad safetensors header length {hlen}", p.display());
                let mut hbuf = vec![0u8; hlen as usize];
                f.read_exact(&mut hbuf)?;
                let hj: serde_json::Value = serde_json::from_slice(&hbuf)?;
                hdr_cache.insert(fname.to_string(), (8 + hlen, hj));
            }
            Ok(())
        }
        // Peek shard 0: only claim U8 NVFP4 shards (BF16/FP8 fall through to PleBf16Meta).
        ensure_hdr(&mut hdr_cache, model_dir, &by_idx[0].3)?;
        let dt0 = hdr_cache[&by_idx[0].3].1.get(&by_idx[0].1)
            .and_then(|m| m.get("dtype")).and_then(|d| d.as_str()).unwrap_or("");
        if dt0 != "U8" {
            return Ok(None);
        }

        let read_scalar_f32 = |hdr_cache: &mut HashMap<String, (u64, serde_json::Value)>, key: &str, fname: &str| -> anyhow::Result<f32> {
            ensure_hdr(hdr_cache, model_dir, fname)?;
            let (base, hj) = &hdr_cache[fname];
            let smeta = hj.get(key).ok_or_else(|| anyhow::anyhow!("{fname}: missing {key}"))?;
            let sdt = smeta["dtype"].as_str().unwrap_or("");
            let soffs = smeta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{key}: missing data_offsets"))?;
            let so0 = soffs[0].as_u64().unwrap();
            let so1 = soffs[1].as_u64().unwrap();
            let blen = (so1 - so0) as usize;
            let mut sb = vec![0u8; blen];
            std::fs::File::open(model_dir.join(fname))?.read_exact_at(&mut sb, base + so0)?;
            let val = match sdt {
                "F32" if blen >= 4 => f32::from_le_bytes(sb[..4].try_into().unwrap()),
                "BF16" if blen >= 2 => half::bf16::from_bits(u16::from_le_bytes([sb[0], sb[1]])).to_f32(),
                "F16" if blen >= 2 => half::f16::from_bits(u16::from_le_bytes([sb[0], sb[1]])).to_f32(),
                other => anyhow::bail!("{key}: unsupported scale_2 dtype {other} ({blen} bytes)"),
            };
            anyhow::ensure!(val.is_finite() && val > 0.0, "{key}: invalid NVFP4 weight_scale_2 {val}");
            Ok(val)
        };

        let shared_s2_key_ng = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale_2");
        let shared_s2_key_dir = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.weight_scale_2");
        let shared_s2: Option<f32> = if let Some(sf) = wm.get(&shared_s2_key_ng).and_then(|x| x.as_str()) {
            Some(read_scalar_f32(&mut hdr_cache, &shared_s2_key_ng, sf)?)
        } else if let Some(sf) = wm.get(&shared_s2_key_dir).and_then(|x| x.as_str()) {
            Some(read_scalar_f32(&mut hdr_cache, &shared_s2_key_dir, sf)?)
        } else {
            None
        };

        let mut shards = Vec::with_capacity(by_idx.len());
        let mut shard_global_scales = Vec::with_capacity(by_idx.len());
        let mut dim = 0usize;
        let mut rows_per_shard = 0usize;
        let mut total_rows = 0usize;
        for (expected, (idx, wname, stem, wfname)) in by_idx.into_iter().enumerate() {
            anyhow::ensure!(idx == expected, "NVFP4 PLE shards non-contiguous: expected {expected}, got {idx}");
            ensure_hdr(&mut hdr_cache, model_dir, &wfname)?;
            let (w_base, whj) = &hdr_cache[&wfname];
            let wmeta = whj.get(&wname).ok_or_else(|| anyhow::anyhow!("{wfname}: missing {wname}"))?;
            let wdt = wmeta["dtype"].as_str().unwrap_or("");
            anyhow::ensure!(wdt == "U8", "{wname}: expected U8 NVFP4 PLE shard, got {wdt}");
            let wshape = wmeta["shape"].as_array().ok_or_else(|| anyhow::anyhow!("{wname}: missing shape"))?;
            anyhow::ensure!(wshape.len() == 2, "{wname}: expected 2D shape");
            let r = wshape[0].as_u64().unwrap() as usize;
            let k2 = wshape[1].as_u64().unwrap() as usize;
            let d = k2 * 2;
            anyhow::ensure!(d > 0 && d % crate::quant::BLOCK == 0, "{wname}: dim {d} not a multiple of 16");
            let woffs = wmeta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{wname}: missing data_offsets"))?;
            let (wo0, wo1) = (woffs[0].as_u64().unwrap(), woffs[1].as_u64().unwrap());
            anyhow::ensure!((wo1 - wo0) as usize == r * k2, "{wname}: weight byte len mismatch");
            let w_offset = w_base + wo0;

            let sname = format!("{stem}.weight_scale");
            let sfname = wm.get(&sname).and_then(|x| x.as_str())
                .ok_or_else(|| anyhow::anyhow!("NVFP4 PLE shard {wname} missing sibling {sname}"))?
                .to_string();
            ensure_hdr(&mut hdr_cache, model_dir, &sfname)?;
            let (s_base, shj) = &hdr_cache[&sfname];
            let smeta = shj.get(&sname).ok_or_else(|| anyhow::anyhow!("{sfname}: missing {sname}"))?;
            let sdt = smeta["dtype"].as_str().unwrap_or("");
            anyhow::ensure!(sdt == "F8_E4M3" || sdt == "U8", "{sname}: expected F8_E4M3/U8 scale, got {sdt}");
            let sshape = smeta["shape"].as_array().ok_or_else(|| anyhow::anyhow!("{sname}: missing shape"))?;
            anyhow::ensure!(sshape.len() == 2 && sshape[0].as_u64().unwrap() as usize == r
                && sshape[1].as_u64().unwrap() as usize == d / crate::quant::BLOCK,
                "{sname}: scale shape {sshape:?} != [{r}, {}]", d / crate::quant::BLOCK);
            let soffs = smeta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{sname}: missing data_offsets"))?;
            let (so0, so1) = (soffs[0].as_u64().unwrap(), soffs[1].as_u64().unwrap());
            anyhow::ensure!((so1 - so0) as usize == r * (d / crate::quant::BLOCK), "{sname}: scale byte len mismatch");
            let s_offset = s_base + so0;

            let s2_key = format!("{stem}.weight_scale_2");
            let s2 = if let Some(s2f) = wm.get(&s2_key).and_then(|x| x.as_str()) {
                read_scalar_f32(&mut hdr_cache, &s2_key, s2f)?
            } else {
                shared_s2.ok_or_else(|| anyhow::anyhow!("NVFP4 PLE shard {wname} missing {s2_key} and shared weight_scale_2"))?
            };
            let inv_gs = 1.0f32 / s2;

            if dim == 0 {
                dim = d;
                rows_per_shard = r;
            } else {
                anyhow::ensure!(d == dim && r == rows_per_shard,
                    "{wname}: inconsistent shard shape [{r}, {d}] vs [{rows_per_shard}, {dim}]");
            }
            total_rows += r;
            shard_global_scales.push(inv_gs);
            shards.push(PleNvfp4ShardLoc {
                w_file: model_dir.join(&wfname),
                w_offset,
                s_file: model_dir.join(&sfname),
                s_offset,
                rows: r,
                inv_gs,
            });
        }
        let record_bytes = crate::quant::ple_nvfp4_rec_bytes(dim);
        Ok(Some(Self { dim, record_bytes, rows_per_shard, total_rows, shards, shard_global_scales }))
    }

    /// Read one ModelOpt NVFP4 shard's `weight` + `weight_scale` tensors and interleave them into
    /// `[rows * rec_bytes]` row records (`[dim/2 nibbles | dim/16 E4M3 scales | zero pad]`).
    pub fn interleave_shard_into(sh: &PleNvfp4ShardLoc, dim: usize, rec_bytes: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        use std::os::unix::fs::FileExt;
        let qw_b = dim / 2;
        let sc_b = dim / crate::quant::BLOCK;
        anyhow::ensure!(dst.len() == sh.rows * rec_bytes, "interleave_shard_into dst len mismatch");
        let mut w_raw = vec![0u8; sh.rows * qw_b];
        let mut s_raw = vec![0u8; sh.rows * sc_b];
        let wf = std::fs::File::open(&sh.w_file)?;
        wf.read_exact_at(&mut w_raw, sh.w_offset)?;
        crate::cluster::evict_file_cache(&wf, sh.w_offset as i64, w_raw.len() as i64);
        let sf = std::fs::File::open(&sh.s_file)?;
        sf.read_exact_at(&mut s_raw, sh.s_offset)?;
        crate::cluster::evict_file_cache(&sf, sh.s_offset as i64, s_raw.len() as i64);
        for r in 0..sh.rows {
            let rec = &mut dst[r * rec_bytes..(r + 1) * rec_bytes];
            rec[..qw_b].copy_from_slice(&w_raw[r * qw_b..(r + 1) * qw_b]);
            rec[qw_b..qw_b + sc_b].copy_from_slice(&s_raw[r * sc_b..(r + 1) * sc_b]);
            if qw_b + sc_b < rec_bytes {
                rec[qw_b + sc_b..].fill(0);
            }
        }
        Ok(())
    }
}

/// Raw BF16 sharded PLE metadata discovered directly from `model.safetensors.index.json`
/// (`model.language_model.layers.{ple_layer}.ple.ple_embedding.shard_{0..N-1}.weight`), enabling
/// zero-conversion boot of raw Hugging Face BF16 `qwen4_moe` / `qwen4_exp` checkpoints.
#[derive(Clone, Debug)]
pub struct PleBf16ShardLoc {
    pub file: std::path::PathBuf,
    pub byte_offset: u64,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub struct PleBf16Meta {
    pub dim: usize,
    pub record_bytes: usize,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub shards: Vec<PleBf16ShardLoc>,
    pub is_fp8: bool,
    pub fp8_scale: f32,
}

impl PleBf16Meta {
    pub fn discover(model_dir: &Path, ple_layer: usize) -> anyhow::Result<Option<Self>> {
        use std::io::Read;
        use std::os::unix::fs::FileExt;
        let idx_path = model_dir.join("model.safetensors.index.json");
        if !idx_path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&idx_path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let Some(wm) = v.get("weight_map").and_then(|x| x.as_object()) else { return Ok(None); };
        let prefix_ng = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_");
        let prefix_direct = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.shard_");
        let mut by_idx: Vec<(usize, String, String)> = Vec::new();
        for (k, fv) in wm {
            if let Some(rest) = k.strip_prefix(&prefix_ng).or_else(|| k.strip_prefix(&prefix_direct)) {
                if let Some(num_s) = rest.strip_suffix(".weight") {
                    if let (Ok(idx), Some(fname)) = (num_s.parse::<usize>(), fv.as_str()) {
                        by_idx.push((idx, k.clone(), fname.to_string()));
                    }
                }
            }
        }
        if by_idx.is_empty() {
            return Ok(None);
        }
        by_idx.sort_by_key(|x| x.0);
        // Cache parsed headers per safetensors file so we read each file header at most once.
        let mut hdr_cache: HashMap<String, (u64, serde_json::Value)> = HashMap::new();
        fn ensure_hdr(hdr_cache: &mut HashMap<String, (u64, serde_json::Value)>, model_dir: &Path, fname: &str) -> anyhow::Result<()> {
            use std::io::Read;
            if !hdr_cache.contains_key(fname) {
                let p = model_dir.join(fname);
                let mut f = std::fs::File::open(&p)?;
                let mut lenb = [0u8; 8];
                f.read_exact(&mut lenb)?;
                let hlen = u64::from_le_bytes(lenb);
                anyhow::ensure!(hlen > 0 && hlen <= (1 << 28), "{}: bad safetensors header length {hlen}", p.display());
                let mut hbuf = vec![0u8; hlen as usize];
                f.read_exact(&mut hbuf)?;
                let hj: serde_json::Value = serde_json::from_slice(&hbuf)?;
                hdr_cache.insert(fname.to_string(), (8 + hlen, hj));
            }
            Ok(())
        }
        let mut shards = Vec::with_capacity(by_idx.len());
        let mut dim = 0usize;
        let mut rows_per_shard = 0usize;
        let mut total_rows = 0usize;
        let mut is_fp8: Option<bool> = None;
        for (expected, (idx, tname, fname)) in by_idx.into_iter().enumerate() {
            anyhow::ensure!(idx == expected, "PLE shards non-contiguous: expected {expected}, got {idx}");
            ensure_hdr(&mut hdr_cache, model_dir, &fname)?;
            let (data_base, hj) = &hdr_cache[&fname];
            let meta = hj.get(&tname).ok_or_else(|| anyhow::anyhow!("{fname}: missing header entry {tname}"))?;
            let dtype = meta["dtype"].as_str().unwrap_or("");
            let elem_bytes = match dtype {
                "BF16" => {
                    anyhow::ensure!(is_fp8 != Some(true), "{tname}: mixed BF16/FP8 PLE shards");
                    is_fp8 = Some(false);
                    2usize
                }
                "F8_E4M3" => {
                    anyhow::ensure!(is_fp8 != Some(false), "{tname}: mixed BF16/FP8 PLE shards");
                    is_fp8 = Some(true);
                    1usize
                }
                other => anyhow::bail!("{tname}: expected BF16 or F8_E4M3 PLE shard, got {other}"),
            };
            let shape = meta["shape"].as_array().ok_or_else(|| anyhow::anyhow!("{tname}: missing shape"))?;
            anyhow::ensure!(shape.len() == 2, "{tname}: expected 2D shape");
            let r = shape[0].as_u64().unwrap() as usize;
            let d = shape[1].as_u64().unwrap() as usize;
            let offs = meta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{tname}: missing data_offsets"))?;
            let off0 = offs[0].as_u64().unwrap();
            let off1 = offs[1].as_u64().unwrap();
            anyhow::ensure!((off1 - off0) as usize == r * d * elem_bytes, "{tname}: byte len mismatch");
            if dim == 0 {
                dim = d;
                rows_per_shard = r;
            } else {
                anyhow::ensure!(d == dim && r == rows_per_shard, "{tname}: inconsistent shard shape [{r}, {d}] vs [{rows_per_shard}, {dim}]");
            }
            total_rows += r;
            shards.push(PleBf16ShardLoc { file: model_dir.join(&fname), byte_offset: data_base + off0, rows: r });
        }
        let fp8 = is_fp8.unwrap_or(false);
        let fp8_scale = if fp8 {
            let skey = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale");
            let sfname = wm.get(&skey).and_then(|x| x.as_str())
                .ok_or_else(|| anyhow::anyhow!("FP8 PLE shards found but missing {skey} in weight_map"))?;
            ensure_hdr(&mut hdr_cache, model_dir, sfname)?;
            let (sbase, shj) = &hdr_cache[sfname];
            let smeta = shj.get(&skey).ok_or_else(|| anyhow::anyhow!("{sfname}: missing {skey}"))?;
            let sdt = smeta["dtype"].as_str().unwrap_or("");
            let soffs = smeta["data_offsets"].as_array().ok_or_else(|| anyhow::anyhow!("{skey}: missing data_offsets"))?;
            let so0 = soffs[0].as_u64().unwrap();
            let so1 = soffs[1].as_u64().unwrap();
            let blen = (so1 - so0) as usize;
            let mut sb = vec![0u8; blen];
            std::fs::File::open(model_dir.join(sfname))?.read_exact_at(&mut sb, sbase + so0)?;
            let s = match sdt {
                "F32" if blen >= 4 => f32::from_le_bytes(sb[..4].try_into().unwrap()),
                "BF16" if blen >= 2 => half::bf16::from_bits(u16::from_le_bytes([sb[0], sb[1]])).to_f32(),
                "F16" if blen >= 2 => half::f16::from_bits(u16::from_le_bytes([sb[0], sb[1]])).to_f32(),
                other => anyhow::bail!("{skey}: unsupported dtype {other} ({blen} bytes)"),
            };
            anyhow::ensure!(s.is_finite() && s > 0.0, "{skey}: invalid fp8 scale {s}");
            s
        } else {
            1.0f32
        };
        let record_bytes = if fp8 { dim } else { dim * 2 };
        Ok(Some(Self { dim, record_bytes, rows_per_shard, total_rows, shards, is_fp8: fp8, fp8_scale }))
    }
}

/// SSD-resident raw BF16 sharded PLE reader (zero conversion needed for raw HF checkpoints).
pub struct PleBf16Ssd {
    files: Vec<std::fs::File>,
    /// When staged to local NVMe (`ple_cache`), holds the flat concatenated table + `flock(LOCK_SH)`.
    staged: Option<crate::ple_cache::StagedPleFile>,
    pub meta: PleBf16Meta,
    threads: usize,
    cache: parking_lot::Mutex<HashMap<i64, Vec<u8>>>,
    cache_cap: usize,
    pub stats: parking_lot::Mutex<PleSsdStats>,
}

impl PleBf16Ssd {
    pub fn open(meta: PleBf16Meta) -> anyhow::Result<Self> {
        let ranges: Vec<crate::ple_cache::ByteRangeSrc> = meta
            .shards
            .iter()
            .map(|s| crate::ple_cache::ByteRangeSrc {
                path: s.file.clone(),
                offset: s.byte_offset,
                len: (s.rows * meta.record_bytes) as u64,
            })
            .collect();
        let tag = if meta.is_fp8 { "qwen4-fp8" } else { "qwen4-bf16" };
        let staged = crate::ple_cache::stage_byte_ranges(
            tag,
            &ranges,
            &[
                meta.total_rows as u64,
                meta.dim as u64,
                meta.record_bytes as u64,
                meta.is_fp8 as u64,
            ],
        )?;
        let files = if staged.is_some() {
            Vec::new()
        } else {
            let mut v = Vec::with_capacity(meta.shards.len());
            for s in &meta.shards {
                v.push(std::fs::File::open(&s.file)?);
            }
            v
        };
        let threads = crate::opts::var(crate::opt!("ple-ssd-threads")).ok().and_then(|v| v.parse().ok()).unwrap_or(32usize).max(1);
        let cache_cap = crate::opts::var(crate::opt!("ple-ssd-cache-rows")).ok().and_then(|v| v.parse().ok()).unwrap_or(1usize << 17);
        Ok(Self {
            files, staged, meta, threads,
            cache: parking_lot::Mutex::new(HashMap::new()),
            cache_cap,
            stats: parking_lot::Mutex::new(PleSsdStats::default()),
        })
    }

    /// Path of the local NVMe staged flat file when active, or `None` when reading directly from shards.
    pub fn staged_path(&self) -> Option<&Path> {
        self.staged.as_ref().map(|s| s.path.as_path())
    }

    pub fn gather(&self, rows: &[i64], out: &mut [u8]) -> anyhow::Result<()> {
        let rb = self.meta.record_bytes;
        assert_eq!(out.len(), rows.len() * rb);
        let t0 = std::time::Instant::now();
        let mut hits = 0u64;
        let mut misses: Vec<(usize, i64)> = Vec::new();
        {
            let c = self.cache.lock();
            for (i, &r) in rows.iter().enumerate() {
                if let Some(rec) = c.get(&r) { out[i * rb..(i + 1) * rb].copy_from_slice(rec); hits += 1; }
                else { misses.push((i, r)); }
            }
        }
        if !misses.is_empty() {
            let total = self.meta.total_rows as i64;
            let rps = self.meta.rows_per_shard as i64;
            for &(_, r) in &misses { anyhow::ensure!(r >= 0 && r < total, "PLE BF16 row {r} out of range [0,{total})"); }
            let nthr = self.threads.min(misses.len());
            let per = misses.len().div_ceil(nthr);
            let files = &self.files;
            let staged_file = self.staged.as_ref().map(|s| &s.file);
            let shards = &self.meta.shards;
            let out_ptr = out.as_mut_ptr() as usize;
            let res: Vec<std::io::Result<()>> = std::thread::scope(|sc| {
                let hs: Vec<_> = misses.chunks(per).map(|chunk| {
                    sc.spawn(move || -> std::io::Result<()> {
                        use std::os::unix::io::AsRawFd;
                        if let Some(flat) = staged_file {
                            for &(_, r) in chunk {
                                unsafe { libc::posix_fadvise(flat.as_raw_fd(), r * rb as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
                            }
                            for &(i, r) in chunk {
                                let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb) };
                                flat.read_exact_at(dst, r as u64 * rb as u64)?;
                            }
                        } else {
                            for &(_, r) in chunk {
                                let sidx = (r / rps) as usize;
                                let off = shards[sidx].byte_offset + ((r % rps) as u64) * (rb as u64);
                                unsafe { libc::posix_fadvise(files[sidx].as_raw_fd(), off as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
                            }
                            for &(i, r) in chunk {
                                let sidx = (r / rps) as usize;
                                let off = shards[sidx].byte_offset + ((r % rps) as u64) * (rb as u64);
                                let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb) };
                                files[sidx].read_exact_at(dst, off)?;
                            }
                        }
                        Ok(())
                    })
                }).collect();
                hs.into_iter().map(|h| h.join().expect("ple bf16 ssd thread")).collect()
            });
            for r in res { r?; }
            let mut c = self.cache.lock();
            if c.len() + misses.len() > self.cache_cap { c.clear(); }
            for &(i, r) in &misses {
                c.insert(r, out[i * rb..(i + 1) * rb].to_vec());
            }
        }
        let mut s = self.stats.lock();
        s.gathers += 1; s.rows += rows.len() as u64; s.cache_hits += hits;
        s.read_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }
}

/// `O_DIRECT` + `io_uring` `READ_FIXED` batch reader for [`PleSsd`] (zero OS page-cache growth,
/// single-syscall batch submission for 16–64 PLE misses/token; transparent fallback to `pread`).
struct PleUringReader {
    _o_direct_file: std::fs::File,
    fd: i32,
    ring: crate::tier_io::uring::Ring,
    stage: crate::tier_io::uring::AlignedBuf,
    depth: usize,
    fixed_file: bool,
    fixed_bufs: bool,
}

impl PleUringReader {
    const SLOT_BYTES: usize = 8192;

    fn try_open(path: &Path, depth: usize) -> Option<Self> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        let f = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .ok()?;
        let fd = f.as_raw_fd();
        let mut ring = crate::tier_io::uring::Ring::new(depth.next_power_of_two().max(64) as u32).ok()?;
        let stage = crate::tier_io::uring::AlignedBuf::new(depth * Self::SLOT_BYTES);
        let fixed_file = ring.register_files(&[fd]).is_ok();
        let iov = [stage.as_iovec()];
        let fixed_bufs = unsafe { ring.register_buffers(&iov) }.is_ok();
        Some(Self {
            _o_direct_file: f,
            fd,
            ring,
            stage,
            depth,
            fixed_file,
            fixed_bufs,
        })
    }

    fn read_misses(
        &mut self,
        fallback_file: &std::fs::File,
        misses: &[(usize, i64)],
        rb: usize,
        out: &mut [u8],
    ) -> anyhow::Result<()> {
        let stage_ptr = self.stage.as_mut_ptr();
        let fd_arg = if self.fixed_file { 0i32 } else { self.fd };
        let mut pos = 0usize;
        while pos < misses.len() {
            let take = (misses.len() - pos).min(self.depth);
            let mut metas: Vec<(usize, usize, u64)> = Vec::with_capacity(take);
            for j in 0..take {
                let (out_i, row_id) = misses[pos + j];
                let abs_off = (row_id as u64) * (rb as u64);
                let aligned_off = abs_off & !4095u64;
                let intra = (abs_off - aligned_off) as usize;
                let aligned_len = ((intra + rb + 4095) & !4095) as u32;
                metas.push((out_i, intra, abs_off));
                let slot_ptr = unsafe { stage_ptr.add(j * Self::SLOT_BYTES) };
                let ok = if self.fixed_bufs {
                    self.ring.push_read_fixed(
                        fd_arg,
                        slot_ptr,
                        aligned_len,
                        aligned_off,
                        0,
                        j as u64,
                        self.fixed_file,
                        0,
                    )
                } else {
                    self.ring.push_read_ex(
                        fd_arg,
                        slot_ptr,
                        aligned_len,
                        aligned_off,
                        j as u64,
                        self.fixed_file,
                        0,
                    )
                };
                anyhow::ensure!(ok, "ple io_uring SQ full at {j}/{take}");
            }
            self.ring.submit_and_wait(take as u32)?;
            let mut got = 0usize;
            while got < take {
                if let Some((ud, res)) = self.ring.pop() {
                    let j = ud as usize;
                    let (out_i, intra, abs_off) = metas[j];
                    let dst = &mut out[out_i * rb..(out_i + 1) * rb];
                    if res >= (intra + rb) as i32 {
                        let src = unsafe {
                            std::slice::from_raw_parts(stage_ptr.add(j * Self::SLOT_BYTES + intra), rb)
                        };
                        dst.copy_from_slice(src);
                    } else {
                        fallback_file.read_exact_at(dst, abs_off)?;
                    }
                    got += 1;
                } else {
                    self.ring.submit_and_wait((take - got) as u32)?;
                }
            }
            pos += take;
        }
        Ok(())
    }
}

/// Fixed-size 4-way set-associative flat row cache for [`PleSsd`] and [`PleBf16Ssd`].
/// Eliminates per-miss `Vec`/heap allocations and avoids `HashMap::clear()` mass eviction cliffs.
struct PleFlatCache {
    set_mask: usize,
    rec_bytes: usize,
    tags: Vec<i64>,
    clock: Vec<u8>,
    data: Vec<u8>,
}

impl PleFlatCache {
    const WAYS: usize = 4;

    fn new(capacity_rows: usize, rec_bytes: usize) -> Self {
        let raw_sets = (capacity_rows.max(Self::WAYS) / Self::WAYS).next_power_of_two();
        let total_slots = raw_sets * Self::WAYS;
        Self {
            set_mask: raw_sets - 1,
            rec_bytes,
            tags: vec![-1i64; total_slots],
            clock: vec![0u8; raw_sets],
            data: vec![0u8; total_slots * rec_bytes],
        }
    }

    #[inline]
    fn set_of(&self, row: i64) -> usize {
        ((row as u64).wrapping_mul(SPLITMIX_GAMMA) as usize) & self.set_mask
    }

    #[inline]
    fn get_into(&self, row: i64, dst: &mut [u8]) -> bool {
        let rb = self.rec_bytes;
        let base = self.set_of(row) * Self::WAYS;
        for w in 0..Self::WAYS {
            if self.tags[base + w] == row {
                let off = (base + w) * rb;
                dst[..rb].copy_from_slice(&self.data[off..off + rb]);
                return true;
            }
        }
        false
    }

    #[inline]
    fn insert(&mut self, row: i64, src: &[u8]) {
        let rb = self.rec_bytes;
        let set = self.set_of(row);
        let base = set * Self::WAYS;
        for w in 0..Self::WAYS {
            if self.tags[base + w] == row {
                let off = (base + w) * rb;
                self.data[off..off + rb].copy_from_slice(&src[..rb]);
                return;
            }
        }
        for w in 0..Self::WAYS {
            if self.tags[base + w] < 0 {
                self.tags[base + w] = row;
                let off = (base + w) * rb;
                self.data[off..off + rb].copy_from_slice(&src[..rb]);
                return;
            }
        }
        let victim = (self.clock[set] as usize) & (Self::WAYS - 1);
        self.clock[set] = ((victim + 1) & (Self::WAYS - 1)) as u8;
        self.tags[base + victim] = row;
        let off = (base + victim) * rb;
        self.data[off..off + rb].copy_from_slice(&src[..rb]);
    }
}

/// Read-only file-backed `mmap(PROT_READ, MAP_SHARED)` + `MADV_RANDOM` for discrete-GPU PLE tables.
/// Consumes 0 B anonymous/pinned `Committed_AS`, lets Linux cache hot PLE pages in all spare Host
/// RAM automatically, and turns cached gathers into zero-syscall `memcpy`s!
struct PleReadMmap {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PleReadMmap {}
unsafe impl Sync for PleReadMmap {}

impl PleReadMmap {
    fn try_map(file: &std::fs::File, len: usize) -> Option<Self> {
        use std::os::fd::AsRawFd;
        if len == 0 {
            return None;
        }
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            return None;
        }
        unsafe {
            // 72..256 B random n-gram hash lookups: suppress wasteful 128 KiB sequential readahead.
            let _ = libc::madvise(raw, len, libc::MADV_RANDOM);
        }
        Some(Self {
            ptr: raw as *mut u8,
            len,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn prefetch_rows(&self, misses: &[(usize, i64)], rb: usize) {
        if misses.len() < 24 {
            return;
        }
        const PAGE: usize = 4096;
        for &(_, r) in misses {
            let off = (r as usize).saturating_mul(rb);
            if off + rb <= self.len {
                let p0 = off & !(PAGE - 1);
                let p1 = ((off + rb + PAGE - 1) & !(PAGE - 1)).min(self.len);
                if p1 > p0 {
                    unsafe {
                        let _ = libc::madvise(
                            self.ptr.add(p0) as *mut libc::c_void,
                            p1 - p0,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }
    }
}

impl Drop for PleReadMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// SSD-resident PLE table:
/// - On integrated UMA (GB10): reads misses via `tier_io` `O_DIRECT` + `io_uring` `READ_FIXED` so
///   unified memory is never consumed by file page cache.
/// - On discrete GPUs (RTX Blackwell): uses zero-commit file-backed `mmap(PROT_READ)` (`MADV_RANDOM`
///   + batch `MADV_WILLNEED`) so Linux caches hot PLE pages across all spare Host RAM with zero syscalls!
pub struct PleSsd {
    file: std::fs::File,
    /// Actual backing file path (local NVMe staged cache path when auto-staged from NAS/HDD, else `meta.file`).
    pub backing_path: std::path::PathBuf,
    pub meta: PleTableMeta,
    /// Reads in flight per gather: one thread per `rows_per_thread` records (wide-prefill / fallback path).
    threads: usize,
    /// Discrete-GPU zero-commit read-only `mmap` view (`None` on integrated UMA).
    mmap: Option<PleReadMmap>,
    /// Integrated-UMA `O_DIRECT` + `io_uring` `READ_FIXED` batch reader (`None` on discrete GPUs).
    uring: Option<parking_lot::Mutex<PleUringReader>>,
    /// 4-way set-associative flat application cache (zero `clear()` cliffs, zero heap churn).
    cache: parking_lot::Mutex<PleFlatCache>,
    pub stats: parking_lot::Mutex<PleSsdStats>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct PleSsdStats { pub gathers: u64, pub rows: u64, pub cache_hits: u64, pub read_ns: u64 }

impl PleSsd {
    pub fn open(meta: PleTableMeta) -> anyhow::Result<Self> {
        let total_bytes = (meta.total_rows * meta.record_bytes) as u64;
        let staged = crate::ple_cache::stage_single_file(
            "qwen4-nvfp4",
            &meta.file,
            total_bytes,
            &[meta.total_rows as u64, meta.dim as u64, meta.record_bytes as u64],
        )?;
        let (file, backing_path) = match staged {
            Some(s) => (s.file, s.path),
            None => (std::fs::File::open(&meta.file)?, meta.file.clone()),
        };
        let threads = crate::opts::var(crate::opt!("ple-ssd-threads")).ok().and_then(|v| v.parse().ok()).unwrap_or(32usize).max(1);
        let cache_cap = crate::opts::var(crate::opt!("ple-ssd-cache-rows")).ok().and_then(|v| v.parse().ok()).unwrap_or(1usize << 18);
        let is_uma = crate::memwatch::is_integrated_uma();
        let mmap = if !is_uma {
            PleReadMmap::try_map(&file, total_bytes as usize)
        } else {
            None
        };
        let uring = if mmap.is_none() && meta.record_bytes <= 4096 {
            PleUringReader::try_open(&backing_path, 64).map(parking_lot::Mutex::new)
        } else {
            None
        };
        let cache = parking_lot::Mutex::new(PleFlatCache::new(cache_cap, meta.record_bytes));
        Ok(Self {
            file,
            backing_path,
            meta,
            threads,
            mmap,
            uring,
            cache,
            stats: parking_lot::Mutex::new(PleSsdStats::default()),
        })
    }

    /// Read the records for `rows` into `out` (`rows.len() * meta.record_bytes` bytes), in order.
    pub fn gather(&self, rows: &[i64], out: &mut [u8]) -> anyhow::Result<()> {
        let rb = self.meta.record_bytes;
        assert_eq!(out.len(), rows.len() * rb);
        let t0 = std::time::Instant::now();
        let mut hits = 0u64;
        // 1. cache pass: fill what we have, collect the misses.
        let mut misses: Vec<(usize, i64)> = Vec::new();
        {
            let c = self.cache.lock();
            for (i, &r) in rows.iter().enumerate() {
                if c.get_into(r, &mut out[i * rb..(i + 1) * rb]) {
                    hits += 1;
                } else {
                    misses.push((i, r));
                }
            }
        }
        // 2. Read misses via discrete zero-syscall `mmap` (when active), UMA `O_DIRECT` `io_uring`, or `pread`.
        if !misses.is_empty() {
            let total = self.meta.total_rows as i64;
            for &(_, r) in &misses { anyhow::ensure!(r >= 0 && r < total, "PLE row {r} out of range [0,{total})"); }
            if let Some(ref mm) = self.mmap {
                mm.prefetch_rows(&misses, rb);
                let src = mm.as_slice();
                if misses.len() <= 64 {
                    for &(i, r) in &misses {
                        let s0 = (r as usize) * rb;
                        out[i * rb..(i + 1) * rb].copy_from_slice(&src[s0..s0 + rb]);
                    }
                } else {
                    let nthr = self.threads.min(8).min(misses.len());
                    let per = misses.len().div_ceil(nthr);
                    let out_ptr = out.as_mut_ptr() as usize;
                    std::thread::scope(|sc| {
                        for chunk in misses.chunks(per) {
                            sc.spawn(move || {
                                for &(i, r) in chunk {
                                    let s0 = (r as usize) * rb;
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb)
                                    };
                                    dst.copy_from_slice(&src[s0..s0 + rb]);
                                }
                            });
                        }
                    });
                }
            } else if let Some(ref u) = self.uring {
                u.lock().read_misses(&self.file, &misses, rb, out)?;
            } else {
                let nthr = self.threads.min(misses.len());
                let per = misses.len().div_ceil(nthr);
                let file = &self.file;
                let out_ptr = out.as_mut_ptr() as usize;
                let res: Vec<std::io::Result<()>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = misses.chunks(per).map(|chunk| {
                        sc.spawn(move || -> std::io::Result<()> {
                            use std::os::unix::io::AsRawFd;
                            for &(_, r) in chunk {
                                unsafe { libc::posix_fadvise(file.as_raw_fd(), r * rb as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
                            }
                            for &(i, r) in chunk {
                                let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr + i * rb) as *mut u8, rb) };
                                file.read_exact_at(dst, r as u64 * rb as u64)?;
                            }
                            Ok(())
                        })
                    }).collect();
                    hs.into_iter().map(|h| h.join().expect("ple ssd thread")).collect()
                });
                for r in res { r?; }
            }
            let mut c = self.cache.lock();
            for &(i, r) in &misses {
                c.insert(r, &out[i * rb..(i + 1) * rb]);
            }
        }
        let mut s = self.stats.lock();
        s.gathers += 1; s.rows += rows.len() as u64; s.cache_hits += hits;
        s.read_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }
}

/// Maximum PLE records handled in one CUDA-graphed [`PleDoorbellWorker`] call (`MAX_VERIFY * 16 = 2048`).
pub const PLE_DOORBELL_MAX_RECS: usize = 2048;

/// Cacheline-separated mapped host-device PLE SSD doorbell header (`sizeof == 16512` B, matching
/// `struct PleSsdDoorbell` in `13_gdn_rollback_fp8_ple.cuh` byte-for-byte!).
/// Followed immediately at byte `16512` by `resp_bytes[PLE_DOORBELL_MAX_RECS * max_rec_bytes]`.
#[repr(C, align(64))]
pub struct PleSsdDoorbellHdr {
    pub req_seq: std::sync::atomic::AtomicU64,
    pub gpu_seq: u64,
    pub n_req: std::sync::atomic::AtomicU32,
    pub rec_bytes: std::sync::atomic::AtomicU32,
    pub cache_dev_ptr: u64,
    pub cache_set_mask: u32,
    pub cache_entry_u32: u32,
    pub _pad0: [u32; 6],

    pub ack_seq: std::sync::atomic::AtomicU64,
    pub abort_flag: std::sync::atomic::AtomicU32,
    pub _pad1: [u32; 13],

    pub req_ids: [i64; PLE_DOORBELL_MAX_RECS],
}

const _: () = assert!(std::mem::size_of::<PleSsdDoorbellHdr>() == 16_512);
const _: () = assert!(std::mem::offset_of!(PleSsdDoorbellHdr, cache_dev_ptr) == 24);
const _: () = assert!(std::mem::offset_of!(PleSsdDoorbellHdr, cache_set_mask) == 32);
const _: () = assert!(std::mem::offset_of!(PleSsdDoorbellHdr, cache_entry_u32) == 36);
const _: () = assert!(std::mem::offset_of!(PleSsdDoorbellHdr, ack_seq) == 64);
const _: () = assert!(std::mem::offset_of!(PleSsdDoorbellHdr, req_ids) == 128);

/// 64-bit SplitMix finalizer matching `ple_ssd_cache_set` in `13_gdn_rollback_fp8_ple.cuh` bit-for-bit.
#[inline]
pub fn ple_gpu_cache_hash(row: u64, set_mask: u32) -> (usize, usize) {
    let mut h = row.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (((h as u32) & set_mask) as usize, ((h >> 32) as usize) & 3)
}

/// 4-way set-associative GPU-readable PLE row cache over a flat byte buffer (`MappedHostBuf` in
/// production, or `Vec<u64>` in unit tests). Each entry holds `[i64 tag = row_id + 1 (0 = empty) | rec_bytes]`
/// padded to an even number of `u32` words (`entry_u32 * 4` is 8-byte aligned).
///
/// Mutated ONLY by `PleDoorbellWorker` while `ple_ssd_doorbell_b` spins on `ack_seq`, so GPU reads
/// and CPU inserts are strictly separated by system-scope acquire/release barriers (`0` data race).
pub(crate) struct PleGpuCacheOps {
    set_mask: u32,
    entry_u32: usize,
    rec_bytes: usize,
    inserts: u64,
}

impl PleGpuCacheOps {
    pub(crate) fn new(num_rows_pow2: usize, rec_bytes: usize) -> Option<Self> {
        if num_rows_pow2 < 16 || !num_rows_pow2.is_power_of_two() || rec_bytes < 4 || rec_bytes % 4 != 0 {
            return None;
        }
        let num_sets = num_rows_pow2 / 4;
        if num_sets < 4 || !num_sets.is_power_of_two() || num_sets > (u32::MAX as usize) {
            return None;
        }
        let entry_u32 = (2 + (rec_bytes / 4) + 1) & !1;
        Some(Self {
            set_mask: (num_sets - 1) as u32,
            entry_u32,
            rec_bytes,
            inserts: 0,
        })
    }

    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        ((self.set_mask as usize) + 1) * 4 * self.entry_u32 * 4
    }

    #[inline]
    pub(crate) unsafe fn probe_into(&self, base_ptr: *const u8, row: i64, out: &mut [u8]) -> bool {
        if row < 0 || out.len() != self.rec_bytes {
            return false;
        }
        let want_tag = row + 1;
        let (set_idx, _) = ple_gpu_cache_hash(row as u64, self.set_mask);
        let entry_bytes = self.entry_u32 * 4;
        let set_base = base_ptr.add(set_idx * 4 * entry_bytes);
        for way in 0..4usize {
            let e_ptr = set_base.add(way * entry_bytes);
            let tag = *(e_ptr as *const i64);
            if tag == want_tag {
                std::ptr::copy_nonoverlapping(e_ptr.add(8), out.as_mut_ptr(), self.rec_bytes);
                return true;
            }
        }
        false
    }

    #[inline]
    pub(crate) unsafe fn insert(&mut self, base_ptr: *mut u8, row: i64, rec: &[u8]) {
        if row < 0 || rec.len() != self.rec_bytes {
            return;
        }
        let want_tag = row + 1;
        let (set_idx, way_hint) = ple_gpu_cache_hash(row as u64, self.set_mask);
        let entry_bytes = self.entry_u32 * 4;
        let set_base = base_ptr.add(set_idx * 4 * entry_bytes);
        let mut empty_way: Option<usize> = None;
        for way in 0..4usize {
            let e_ptr = set_base.add(way * entry_bytes);
            let tag = *(e_ptr as *const i64);
            if tag == want_tag {
                return;
            }
            if tag == 0 && empty_way.is_none() {
                empty_way = Some(way);
            }
        }
        let victim = empty_way.unwrap_or_else(|| {
            let w = (way_hint.wrapping_add(self.inserts as usize)) & 3;
            self.inserts = self.inserts.wrapping_add(1);
            w
        });
        let dst_entry = set_base.add(victim * entry_bytes);
        std::ptr::copy_nonoverlapping(rec.as_ptr(), dst_entry.add(8), self.rec_bytes);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        *(dst_entry as *mut i64) = want_tag;
    }
}

struct MappedPleGpuCache {
    buf: crate::moe_tier::slab::MappedHostBuf,
    ops: PleGpuCacheOps,
    num_rows: usize,
}

impl MappedPleGpuCache {
    fn try_alloc(
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        num_rows_pow2: usize,
        rec_bytes: usize,
    ) -> Option<Self> {
        let ops = PleGpuCacheOps::new(num_rows_pow2, rec_bytes)?;
        let total = ops.total_bytes();
        let mut buf = crate::moe_tier::slab::MappedHostBuf::alloc(dev, total).ok()?;
        unsafe {
            std::ptr::write_bytes(buf.as_mut_ptr(), 0, total);
        }
        Some(Self {
            buf,
            ops,
            num_rows: num_rows_pow2,
        })
    }
}

struct MappedPleDoorbell {
    dev: std::sync::Arc<cudarc::driver::CudaDevice>,
    raw_ptr: *mut u8,
    dev_ptr: u64,
    resp_cap_bytes: usize,
}

unsafe impl Send for MappedPleDoorbell {}
unsafe impl Sync for MappedPleDoorbell {}

impl MappedPleDoorbell {
    fn alloc(
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        max_rec_bytes: usize,
    ) -> anyhow::Result<Self> {
        use cudarc::driver::sys as cu;
        dev.bind_to_thread()?;
        let resp_cap_bytes = PLE_DOORBELL_MAX_RECS
            .checked_mul(max_rec_bytes.max(128))
            .ok_or_else(|| anyhow::anyhow!("MappedPleDoorbell size overflow"))?;
        let total_bytes = std::mem::size_of::<PleSsdDoorbellHdr>() + resp_cap_bytes;
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = (cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE) as u32;
        let r0 = unsafe { cu::cuMemHostAlloc(&mut raw, total_bytes, flags) };
        anyhow::ensure!(
            r0 == cu::CUresult::CUDA_SUCCESS && !raw.is_null(),
            "cuMemHostAlloc(MappedPleDoorbell, {total_bytes} B) failed: {r0:?}"
        );
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, total_bytes);
        }
        let mut dptr: cu::CUdeviceptr = 0;
        let r1 = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dptr, raw, 0) };
        if r1 != cu::CUresult::CUDA_SUCCESS || dptr == 0 {
            unsafe {
                let _ = cu::cuMemFreeHost(raw);
            }
            anyhow::bail!("cuMemHostGetDevicePointer(MappedPleDoorbell) failed: {r1:?}");
        }
        Ok(Self {
            dev: std::sync::Arc::clone(dev),
            raw_ptr: raw as *mut u8,
            dev_ptr: dptr as u64,
            resp_cap_bytes,
        })
    }

    #[inline]
    fn hdr(&self) -> &PleSsdDoorbellHdr {
        unsafe { &*(self.raw_ptr as *const PleSsdDoorbellHdr) }
    }

    #[inline]
    fn hdr_mut(&self) -> &mut PleSsdDoorbellHdr {
        unsafe { &mut *(self.raw_ptr as *mut PleSsdDoorbellHdr) }
    }

    #[inline]
    unsafe fn resp_mut(&self, nbytes: usize) -> &mut [u8] {
        debug_assert!(nbytes <= self.resp_cap_bytes);
        std::slice::from_raw_parts_mut(
            self.raw_ptr.add(std::mem::size_of::<PleSsdDoorbellHdr>()),
            nbytes,
        )
    }
}

impl Drop for MappedPleDoorbell {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        unsafe {
            let _ = cudarc::driver::sys::cuMemFreeHost(self.raw_ptr as *mut std::ffi::c_void);
        }
    }
}

/// Backing gather source serviced by [`PleDoorbellWorker`] inside captured CUDA graphs.
pub enum PleDoorbellSource {
    Nvfp4Ssd(std::sync::Arc<PleSsd>),
    Nvfp4Host(std::sync::Arc<PleHostBuf>),
    Bf16Ssd(std::sync::Arc<PleBf16Ssd>),
    Bf16Host(std::sync::Arc<PleHostBuf>),
    Fp8Ssd {
        ssd: std::sync::Arc<PleBf16Ssd>,
        scale: f32,
    },
    Fp8Host {
        buf: std::sync::Arc<PleHostBuf>,
        scale: f32,
    },
}

/// Host paging worker servicing `ple_ssd_doorbell_b` so SSD and pageable Host-RAM PLE tables run
/// 100% inside captured decode and `DWarp-v2` verify CUDA graphs (`decode_graphs_supported() == true`).
pub struct PleDoorbellWorker {
    db: std::sync::Arc<MappedPleDoorbell>,
    gpu_cache_info: Option<(usize, usize)>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thr: Option<std::thread::JoinHandle<()>>,
}

impl PleDoorbellWorker {
    pub fn spawn(
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        max_out_rec_bytes: usize,
        source: PleDoorbellSource,
    ) -> anyhow::Result<Self> {
        Self::spawn_with_gpu_cache(dev, max_out_rec_bytes, source, 0)
    }

    pub fn spawn_with_gpu_cache(
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        max_out_rec_bytes: usize,
        source: PleDoorbellSource,
        gpu_cache_rows: usize,
    ) -> anyhow::Result<Self> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let db = std::sync::Arc::new(MappedPleDoorbell::alloc(dev, max_out_rec_bytes)?);
        let mut gpu_cache = if gpu_cache_rows >= 16 {
            MappedPleGpuCache::try_alloc(dev, gpu_cache_rows, max_out_rec_bytes)
        } else {
            None
        };
        let gpu_cache_info = gpu_cache.as_ref().map(|c| {
            let h = db.hdr_mut();
            h.cache_dev_ptr = c.buf.dev_ptr();
            h.cache_set_mask = c.ops.set_mask;
            h.cache_entry_u32 = c.ops.entry_u32 as u32;
            (c.num_rows, c.ops.total_bytes())
        });
        std::sync::atomic::fence(Ordering::Release);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let db_c = std::sync::Arc::clone(&db);
        let stop_c = std::sync::Arc::clone(&stop);
        let thr = std::thread::Builder::new()
            .name("ple-ssd-db".into())
            .spawn(move || {
                let mut last_seq = 0u64;
                let mut last_active = std::time::Instant::now();
                let mut fp8_tmp: Vec<u8> = Vec::new();
                while !stop_c.load(Ordering::Relaxed) {
                    let hdr = db_c.hdr();
                    let req = hdr.req_seq.load(Ordering::Acquire);
                    if req != last_seq {
                        last_active = std::time::Instant::now();
                        last_seq = req;
                        let nrec = (hdr.n_req.load(Ordering::Relaxed) as usize)
                            .min(PLE_DOORBELL_MAX_RECS);
                        let rb_out = hdr.rec_bytes.load(Ordering::Relaxed) as usize;
                        let ids = &hdr.req_ids[..nrec];
                        let total_out = nrec.saturating_mul(rb_out);
                        if total_out == 0 || total_out > db_c.resp_cap_bytes {
                            hdr.abort_flag.store(1, Ordering::Release);
                            hdr.ack_seq.store(req, Ordering::Release);
                            continue;
                        }
                        let dst = unsafe { db_c.resp_mut(total_out) };
                        let res: anyhow::Result<()> = match &source {
                            PleDoorbellSource::Nvfp4Ssd(ssd) => ssd.gather(ids, dst),
                            PleDoorbellSource::Nvfp4Host(ram) => ram.gather(ids, dst),
                            PleDoorbellSource::Bf16Ssd(ssd) => ssd.gather(ids, dst),
                            PleDoorbellSource::Bf16Host(ram) => ram.gather(ids, dst),
                            PleDoorbellSource::Fp8Ssd { ssd, scale } => {
                                let raw_rb = ssd.meta.record_bytes;
                                fp8_tmp.resize(nrec * raw_rb, 0);
                                ssd.gather(ids, &mut fp8_tmp).map(|()| {
                                    let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst);
                                    for (o, &b) in dst_u16.iter_mut().zip(fp8_tmp.iter()) {
                                        *o = half::bf16::from_f32(
                                            crate::quant::e4m3_to_f32(b) * (*scale),
                                        )
                                        .to_bits();
                                    }
                                })
                            }
                            PleDoorbellSource::Fp8Host { buf, scale } => {
                                let raw_rb = buf.record_bytes;
                                fp8_tmp.resize(nrec * raw_rb, 0);
                                buf.gather(ids, &mut fp8_tmp).map(|()| {
                                    let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst);
                                    for (o, &b) in dst_u16.iter_mut().zip(fp8_tmp.iter()) {
                                        *o = half::bf16::from_f32(
                                            crate::quant::e4m3_to_f32(b) * (*scale),
                                        )
                                        .to_bits();
                                    }
                                })
                            }
                        };
                        match res {
                            Ok(()) => {
                                if let Some(ref mut gc) = gpu_cache {
                                    if rb_out == gc.ops.rec_bytes {
                                        let base = gc.buf.as_mut_ptr();
                                        for (k, &row_id) in ids.iter().enumerate() {
                                            unsafe {
                                                gc.ops.insert(
                                                    base,
                                                    row_id,
                                                    &dst[k * rb_out..(k + 1) * rb_out],
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                crate::reprintln!("[ple-ssd-db] FATAL gather error: {e:#}");
                                hdr.abort_flag.store(1, Ordering::Release);
                            }
                        }
                        std::sync::atomic::fence(Ordering::Release);
                        hdr.ack_seq.store(req, Ordering::Release);
                        continue;
                    }
                    if last_active.elapsed() < std::time::Duration::from_millis(2) {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                }
                drop(gpu_cache);
            })
            .map_err(|e| anyhow::anyhow!("spawn ple-ssd-db failed: {e}"))?;
        Ok(Self {
            db,
            gpu_cache_info,
            stop,
            thr: Some(thr),
        })
    }

    #[inline]
    pub fn gpu_cache_info(&self) -> Option<(usize, usize)> {
        self.gpu_cache_info
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.db.dev_ptr
    }

    /// Synchronize `compute_stream` ONLY when running eagerly (not inside CUDA graph capture),
    /// preventing subsequent eager `cuMemAlloc` driver calls from holding the submit lock while
    /// `ple_ssd_doorbell_b` awaits host acknowledgment.
    #[inline]
    pub fn drain_if_eager(&self, compute_stream: cudarc::driver::sys::CUstream) {
        use cudarc::driver::sys as cu;
        let mut cap_status = cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let is_cap = unsafe { cu::cuStreamIsCapturing(compute_stream, &mut cap_status) }
            == cu::CUresult::CUDA_SUCCESS
            && cap_status != cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        if !is_cap {
            unsafe {
                let _ = cu::cuStreamSynchronize(compute_stream);
            }
        }
    }
}

impl Drop for PleDoorbellWorker {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(h) = self.thr.take() {
            let _ = h.join();
        }
    }
}

/// Host-RAM-resident PLE table (`--ple-offload ram` / discrete `--ple-offload auto`):
/// - On discrete GPUs (`!is_integrated_uma()`), tries `cuMemHostAlloc(DEVICEMAP | PORTABLE)` first
///   so GPU kernels (`ple_gather_rows_b` / `ple_gather_fp8_b`) read rows directly over PCIe with
///   **0 bytes VRAM** and **100% full CUDA-graph capture**.
/// - If pinned host allocation fails (e.g., restricted container `RLIMIT_MEMLOCK`) or when pinning
///   is disabled (UMA), falls back transparently to anonymous `mmap` + `MADV_HUGEPAGE` Host RAM
///   with zero-syscall, zero-disk-I/O `gather()` (`0-ULP` bit-identical to resident/SSD PLE).
pub struct PleHostBuf {
    host_ptr: *mut u8,
    len: usize,
    /// Non-zero GPU device pointer iff allocated via `cuMemHostAlloc(DEVICEMAP | PORTABLE)`.
    dev_ptr: u64,
    cuda_pinned: bool,
    pub total_rows: usize,
    pub record_bytes: usize,
}

unsafe impl Send for PleHostBuf {}
unsafe impl Sync for PleHostBuf {}

impl Drop for PleHostBuf {
    fn drop(&mut self) {
        if self.host_ptr.is_null() || self.len == 0 {
            return;
        }
        if self.cuda_pinned {
            unsafe {
                let _ = cudarc::driver::sys::cuMemFreeHost(self.host_ptr as *mut std::ffi::c_void);
            }
        } else {
            unsafe {
                let _ = libc::munmap(self.host_ptr as *mut libc::c_void, self.len);
            }
        }
        self.host_ptr = std::ptr::null_mut();
        self.len = 0;
        self.dev_ptr = 0;
    }
}

impl PleHostBuf {
    fn alloc_backing(
        dev: Option<&cudarc::driver::CudaDevice>,
        total_rows: usize,
        record_bytes: usize,
        try_pin_devicemap: bool,
    ) -> anyhow::Result<Self> {
        let len = total_rows.checked_mul(record_bytes)
            .ok_or_else(|| anyhow::anyhow!("PLE host RAM size overflow ({total_rows} * {record_bytes})"))?;
        anyhow::ensure!(len > 0, "PLE host RAM allocation must be non-empty");
        if try_pin_devicemap {
            if let Some(d) = dev {
                if d.bind_to_thread().is_ok() {
                    use cudarc::driver::sys;
                    let mut host: *mut std::ffi::c_void = std::ptr::null_mut();
                    let flags = (sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) as u32;
                    let r0 = unsafe { sys::cuMemHostAlloc(&mut host, len, flags) };
                    if r0 == sys::CUresult::CUDA_SUCCESS && !host.is_null() {
                        let mut dptr: sys::CUdeviceptr = 0;
                        let r1 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, host, 0) };
                        if r1 == sys::CUresult::CUDA_SUCCESS && dptr != 0 {
                            return Ok(Self {
                                host_ptr: host as *mut u8,
                                len,
                                dev_ptr: dptr as u64,
                                cuda_pinned: true,
                                total_rows,
                                record_bytes,
                            });
                        }
                        unsafe { let _ = sys::cuMemFreeHost(host); }
                    }
                }
            }
        }
        // Pageable anonymous mmap with THP hint (no RLIMIT_MEMLOCK requirement; clean munmap on Drop).
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        anyhow::ensure!(
            ptr != libc::MAP_FAILED && !ptr.is_null(),
            "mmap({len} B) for Host-RAM PLE failed: {}",
            std::io::Error::last_os_error()
        );
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = libc::madvise(ptr, len, libc::MADV_HUGEPAGE);
        }
        Ok(Self {
            host_ptr: ptr as *mut u8,
            len,
            dev_ptr: 0,
            cuda_pinned: false,
            total_rows,
            record_bytes,
        })
    }

    #[inline]
    pub fn dev_ptr(&self) -> Option<u64> {
        (self.cuda_pinned && self.dev_ptr != 0).then_some(self.dev_ptr)
    }

    #[inline]
    pub fn len_bytes(&self) -> usize { self.len }

    #[inline]
    pub fn is_pinned_devicemap(&self) -> bool { self.cuda_pinned && self.dev_ptr != 0 }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
    }

    /// Load an NVFP4 flat PLE file (`ple_ngram_nvfp4.bin`) into Host RAM in parallel,
    /// evicting OS file page cache per chunk so host memory is never double-counted.
    pub fn load_nvfp4(
        dev: Option<&cudarc::driver::CudaDevice>,
        meta: &PleTableMeta,
        try_pin_devicemap: bool,
    ) -> anyhow::Result<Self> {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut buf = Self::alloc_backing(dev, meta.total_rows, meta.record_bytes, try_pin_devicemap)?;
        let total = buf.len;
        let workers = crate::opts::var(crate::opt!("load-workers"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
            .unwrap_or(8);
        let chunk = (total / workers).max(1);
        let base_addr = buf.as_mut_slice().as_mut_ptr() as usize;
        let abort = AtomicBool::new(false);
        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for w in 0..workers {
                let lo = w * chunk;
                if lo >= total { break; }
                let hi = if w + 1 == workers { total } else { (lo + chunk).min(total) };
                let path = meta.file.clone();
                let abort = &abort;
                hs.push(s.spawn(move || -> anyhow::Result<()> {
                    let f = std::fs::File::open(&path)?;
                    let step = 32usize << 20;
                    let mut off = lo;
                    while off < hi {
                        if abort.load(Ordering::Relaxed) { return Ok(()); }
                        let n = (hi - off).min(step);
                        let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, n) };
                        if let Err(e) = f.read_exact_at(dst, off as u64) {
                            abort.store(true, Ordering::Relaxed);
                            return Err(e.into());
                        }
                        crate::cluster::evict_file_cache(&f, off as i64, n as i64);
                        off += n;
                    }
                    Ok(())
                }));
            }
            for h in hs {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => { first_err.get_or_insert(e); }
                    Err(_) => {
                        abort.store(true, Ordering::Relaxed);
                        first_err.get_or_insert(anyhow::anyhow!("PLE host-RAM NVFP4 reader panicked"));
                    }
                }
            }
        });
        if let Some(e) = first_err { return Err(e); }
        if let Ok(f) = std::fs::File::open(&meta.file) { crate::cluster::evict_file_cache(&f, 0, 0); }
        Ok(buf)
    }

    /// Load ModelOpt sharded NVFP4 PLE tensors (`shard_{0..N-1}.{weight,weight_scale}`) directly
    /// into contiguous interleaved `[total_rows * rec_bytes]` Host RAM in parallel.
    pub fn load_nvfp4_sharded(
        dev: Option<&cudarc::driver::CudaDevice>,
        meta: &PleNvfp4ShardedMeta,
        try_pin_devicemap: bool,
    ) -> anyhow::Result<Self> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut buf = Self::alloc_backing(dev, meta.total_rows, meta.record_bytes, try_pin_devicemap)?;
        let base_addr = buf.as_mut_slice().as_mut_ptr() as usize;
        let dim = meta.dim;
        let rb = meta.record_bytes;
        let mut tasks: Vec<(usize, usize, &PleNvfp4ShardLoc)> = Vec::with_capacity(meta.shards.len());
        let mut off = 0usize;
        for sh in &meta.shards {
            let nbytes = sh.rows * rb;
            tasks.push((off, nbytes, sh));
            off += nbytes;
        }
        let workers = crate::opts::var(crate::opt!("load-workers"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
            .unwrap_or(8)
            .min(tasks.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for _ in 0..workers {
                let tasks = &tasks;
                let next = &next;
                let abort = &abort;
                hs.push(s.spawn(move || -> anyhow::Result<()> {
                    loop {
                        if abort.load(Ordering::Relaxed) { return Ok(()); }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= tasks.len() { break; }
                        let (dst_off, nbytes, sh) = tasks[i];
                        let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + dst_off) as *mut u8, nbytes) };
                        if let Err(e) = PleNvfp4ShardedMeta::interleave_shard_into(sh, dim, rb, dst) {
                            abort.store(true, Ordering::Relaxed);
                            return Err(e);
                        }
                    }
                    Ok(())
                }));
            }
            for h in hs {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => { first_err.get_or_insert(e); }
                    Err(_) => {
                        abort.store(true, Ordering::Relaxed);
                        first_err.get_or_insert(anyhow::anyhow!("PLE host-RAM NVFP4 sharded reader panicked"));
                    }
                }
            }
        });
        if let Some(e) = first_err { return Err(e); }
        Ok(buf)
    }

    /// Load sharded raw BF16 or FP8 PLE tensors directly into contiguous Host RAM,
    /// evicting OS file page cache per shard.
    pub fn load_bf16_or_fp8(
        dev: Option<&cudarc::driver::CudaDevice>,
        meta: &PleBf16Meta,
        try_pin_devicemap: bool,
    ) -> anyhow::Result<Self> {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut buf = Self::alloc_backing(dev, meta.total_rows, meta.record_bytes, try_pin_devicemap)?;
        let base_addr = buf.as_mut_slice().as_mut_ptr() as usize;
        let rb = meta.record_bytes;
        let mut tasks: Vec<(usize, usize, &PleBf16ShardLoc)> = Vec::with_capacity(meta.shards.len());
        let mut off = 0usize;
        for sh in &meta.shards {
            let nbytes = sh.rows * rb;
            tasks.push((off, nbytes, sh));
            off += nbytes;
        }
        let workers = crate::opts::var(crate::opt!("load-workers"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
            .unwrap_or(8)
            .min(tasks.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for _ in 0..workers {
                let tasks = &tasks;
                let next = &next;
                let abort = &abort;
                hs.push(s.spawn(move || -> anyhow::Result<()> {
                    loop {
                        if abort.load(Ordering::Relaxed) { return Ok(()); }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= tasks.len() { break; }
                        let (dst_off, nbytes, sh) = tasks[i];
                        let f = std::fs::File::open(&sh.file)?;
                        let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + dst_off) as *mut u8, nbytes) };
                        if let Err(e) = f.read_exact_at(dst, sh.byte_offset) {
                            abort.store(true, Ordering::Relaxed);
                            return Err(e.into());
                        }
                        crate::cluster::evict_file_cache(&f, sh.byte_offset as i64, nbytes as i64);
                    }
                    Ok(())
                }));
            }
            for h in hs {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => { first_err.get_or_insert(e); }
                    Err(_) => {
                        abort.store(true, Ordering::Relaxed);
                        first_err.get_or_insert(anyhow::anyhow!("PLE host-RAM shard reader panicked"));
                    }
                }
            }
        });
        if let Some(e) = first_err { return Err(e); }
        Ok(buf)
    }

    /// Zero-syscall, zero-disk-I/O gather from Host RAM into `out`.
    pub fn gather(&self, rows: &[i64], out: &mut [u8]) -> anyhow::Result<()> {
        let rb = self.record_bytes;
        assert_eq!(out.len(), rows.len() * rb);
        let total = self.total_rows as i64;
        let src = self.as_slice();
        for (i, &r) in rows.iter().enumerate() {
            anyhow::ensure!(r >= 0 && r < total, "PLE Host-RAM row {r} out of range [0,{total})");
            let s0 = (r as usize) * rb;
            out[i * rb..(i + 1) * rb].copy_from_slice(&src[s0..s0 + rb]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn primes_and_multipliers_match_reference() {
        // Reference values computed with the HF modeling code (sympy.nextprime chain from 19_999_999).
        assert_eq!(nth_prime_after(19_999_999, 1), 20_000_003);
        assert!(is_prime(20_000_003));
        // Exactly the `layer_multipliers` / `ngram_heads_vocab_sizes` buffers stored in the
        // Qwen3.8-Flash-Next checkpoints.
        let m = layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(m, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
        let mut p = 19_999_999u64; let mut primes = Vec::new();
        for _ in 0..16 { p = nth_prime_after(p, 1); primes.push(p); }
        assert_eq!(primes, vec![20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]);
        assert_eq!(primes.iter().sum::<u64>(), 320_001_446);
    }

    #[test]
    fn qwen4_35b_a3b_ple_geometry_matches_checkpoint() {
        // Exact Qwen/Qwen4-35B-A3B PLE parameters: 10M base, 16 heads, divisor 512, dim=128 (72-B NVFP4 rec).
        let mut p = 9_999_999u64;
        let mut primes = Vec::new();
        for _ in 0..16 { p = nth_prime_after(p, 1); primes.push(p); }
        assert_eq!(primes[0], 10_000_019);
        assert_eq!(primes[15], 10_000_339);
        let sum: u64 = primes.iter().sum();
        assert_eq!(sum.div_ceil(512) * 512, 160_003_584);
        assert_eq!(160_003_584usize / 128, 1_250_028);
        assert_eq!(crate::quant::ple_nvfp4_rec_bytes(128), 72);
        assert_eq!(crate::quant::ple_nvfp4_rec_bytes(160), 96);
    }

    #[test]
    fn ple_ssd_and_bf16_local_cache_gather_is_bit_identical() {
        let root = std::env::temp_dir().join(format!("gb10_ple_ssd_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache_dir = root.join("ple_cache");
        std::fs::create_dir_all(&root).unwrap();

        // 1. PleSsd (NVFP4 72-B rows): direct vs staged local NVMe cache.
        let nv_file = root.join("ple_ngram_nvfp4.bin");
        let n_rows = 256usize;
        let rb = 72usize;
        let payload: Vec<u8> = (0..(n_rows * rb)).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        std::fs::write(&nv_file, &payload).unwrap();
        let meta = PleTableMeta {
            file: nv_file.clone(),
            dim: 128,
            record_bytes: rb,
            num_shards: 4,
            rows_per_shard: 64,
            total_rows: n_rows,
            shard_global_scales: vec![1.0; 4],
        };
        let query = vec![0i64, 17, 63, 64, 129, 255, 17, 42];
        crate::opts::set(crate::opt!("ple-local-cache"), "off");
        let direct = PleSsd::open(meta.clone()).unwrap();
        assert_eq!(direct.backing_path, nv_file);
        let mut out_direct = vec![0u8; query.len() * rb];
        direct.gather(&query, &mut out_direct).unwrap();

        crate::opts::set(crate::opt!("ple-cache-dir"), &cache_dir.to_string_lossy());
        crate::opts::set(crate::opt!("ple-local-cache"), "on");
        let staged = PleSsd::open(meta.clone()).unwrap();
        assert!(staged.backing_path.starts_with(&cache_dir));
        let mut out_staged = vec![0u8; query.len() * rb];
        staged.gather(&query, &mut out_staged).unwrap();
        assert_eq!(out_direct, out_staged, "PleSsd direct vs local-NVMe staged gather mismatch");

        // 2. PleBf16Ssd (sharded raw BF16): direct vs staged flat local NVMe cache.
        let s0 = root.join("sh0.safetensors");
        let s1 = root.join("sh1.safetensors");
        let bf_rb = 64usize; // dim=32 bf16
        let rps = 32usize;
        let mut f0 = vec![0xAAu8; 48];
        let sh0: Vec<u8> = (0..(rps * bf_rb)).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        f0.extend_from_slice(&sh0);
        std::fs::write(&s0, &f0).unwrap();
        let mut f1 = vec![0xBBu8; 24];
        let sh1: Vec<u8> = (0..(rps * bf_rb)).map(|i| ((i * 23 + 91) & 0xff) as u8).collect();
        f1.extend_from_slice(&sh1);
        std::fs::write(&s1, &f1).unwrap();
        let bmeta = PleBf16Meta {
            dim: 32,
            record_bytes: bf_rb,
            rows_per_shard: rps,
            total_rows: rps * 2,
            shards: vec![
                PleBf16ShardLoc { file: s0, byte_offset: 48, rows: rps },
                PleBf16ShardLoc { file: s1, byte_offset: 24, rows: rps },
            ],
            is_fp8: false,
            fp8_scale: 1.0,
        };
        let bq = vec![0i64, 15, 31, 32, 47, 63, 31];
        crate::opts::set(crate::opt!("ple-local-cache"), "off");
        let b_direct = PleBf16Ssd::open(bmeta.clone()).unwrap();
        assert!(b_direct.staged_path().is_none());
        let mut bo_direct = vec![0u8; bq.len() * bf_rb];
        b_direct.gather(&bq, &mut bo_direct).unwrap();

        crate::opts::set(crate::opt!("ple-local-cache"), "on");
        let b_staged = PleBf16Ssd::open(bmeta.clone()).unwrap();
        assert!(b_staged.staged_path().unwrap().starts_with(&cache_dir));
        let mut bo_staged = vec![0u8; bq.len() * bf_rb];
        b_staged.gather(&bq, &mut bo_staged).unwrap();
        assert_eq!(bo_direct, bo_staged, "PleBf16Ssd direct vs local-NVMe staged gather mismatch");

        crate::opts::set(crate::opt!("ple-local-cache"), "auto");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ple_host_ram_gather_is_bit_identical_to_ssd() {
        let root = std::env::temp_dir().join(format!("gb10_ple_host_ram_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // 1. NVFP4 flat table: PleHostBuf vs PleSsd (0-ULP exact).
        let nv_file = root.join("ple_ngram_nvfp4.bin");
        let n_rows = 128usize;
        let rb = 72usize;
        let payload: Vec<u8> = (0..(n_rows * rb)).map(|i| ((i * 53 + 7) & 0xff) as u8).collect();
        std::fs::write(&nv_file, &payload).unwrap();
        let meta = PleTableMeta {
            file: nv_file,
            dim: 128,
            record_bytes: rb,
            num_shards: 2,
            rows_per_shard: 64,
            total_rows: n_rows,
            shard_global_scales: vec![1.0; 2],
        };
        let query = vec![0i64, 11, 63, 64, 99, 127, 11];
        crate::opts::set(crate::opt!("ple-local-cache"), "off");
        let ssd = PleSsd::open(meta.clone()).unwrap();
        let ram = PleHostBuf::load_nvfp4(None, &meta, false).unwrap();
        let mut out_ssd = vec![0u8; query.len() * rb];
        let mut out_ram = vec![0u8; query.len() * rb];
        ssd.gather(&query, &mut out_ssd).unwrap();
        ram.gather(&query, &mut out_ram).unwrap();
        assert_eq!(out_ssd, out_ram, "NVFP4 PleHostBuf gather must be bit-identical to PleSsd");

        // 2. Sharded raw BF16 table: PleHostBuf vs PleBf16Ssd (0-ULP exact).
        let s0 = root.join("sh0.safetensors");
        let s1 = root.join("sh1.safetensors");
        let bf_rb = 64usize;
        let rps = 32usize;
        let mut f0 = vec![0x11u8; 32];
        f0.extend((0..(rps * bf_rb)).map(|i| ((i * 29 + 3) & 0xff) as u8));
        std::fs::write(&s0, &f0).unwrap();
        let mut f1 = vec![0x22u8; 16];
        f1.extend((0..(rps * bf_rb)).map(|i| ((i * 41 + 19) & 0xff) as u8));
        std::fs::write(&s1, &f1).unwrap();
        let bmeta = PleBf16Meta {
            dim: 32,
            record_bytes: bf_rb,
            rows_per_shard: rps,
            total_rows: rps * 2,
            shards: vec![
                PleBf16ShardLoc { file: s0, byte_offset: 32, rows: rps },
                PleBf16ShardLoc { file: s1, byte_offset: 16, rows: rps },
            ],
            is_fp8: false,
            fp8_scale: 1.0,
        };
        let bq = vec![0i64, 7, 31, 32, 49, 63, 7];
        let bssd = PleBf16Ssd::open(bmeta.clone()).unwrap();
        let bram = PleHostBuf::load_bf16_or_fp8(None, &bmeta, false).unwrap();
        let mut bo_ssd = vec![0u8; bq.len() * bf_rb];
        let mut bo_ram = vec![0u8; bq.len() * bf_rb];
        bssd.gather(&bq, &mut bo_ssd).unwrap();
        bram.gather(&bq, &mut bo_ram).unwrap();
        assert_eq!(bo_ssd, bo_ram, "BF16 PleHostBuf gather must be bit-identical to PleBf16Ssd");

        // 3. ModelOpt sharded NVFP4 PLE (`shard_{0..1}.{weight,weight_scale}` + shared `weight_scale_2`):
        let mo_dir = root.join("modelopt_nvfp4_ple");
        std::fs::create_dir_all(&mo_dir).unwrap();
        let dim = 128usize;
        let qw_b = dim / 2;
        let sc_b = dim / crate::quant::BLOCK;
        let rps_m = 4usize;
        let s2_val = 0.0008544921875f32;
        let w0: Vec<u8> = (0..(rps_m * qw_b)).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        let sc0: Vec<u8> = (0..(rps_m * sc_b)).map(|i| 0x38u8.wrapping_add((i % 5) as u8)).collect();
        let w1: Vec<u8> = (0..(rps_m * qw_b)).map(|i| ((i * 59 + 3) & 0xff) as u8).collect();
        let sc1: Vec<u8> = (0..(rps_m * sc_b)).map(|i| 0x30u8.wrapping_add((i % 7) as u8)).collect();
        let s2_bytes = s2_val.to_le_bytes().to_vec();
        let pref = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let shard_bytes = safetensors::serialize(
            vec![
                (format!("{pref}.shard_0.weight"), safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![rps_m, qw_b], &w0).unwrap()),
                (format!("{pref}.shard_0.weight_scale"), safetensors::tensor::TensorView::new(safetensors::Dtype::F8_E4M3, vec![rps_m, sc_b], &sc0).unwrap()),
                (format!("{pref}.shard_1.weight"), safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![rps_m, qw_b], &w1).unwrap()),
                (format!("{pref}.shard_1.weight_scale"), safetensors::tensor::TensorView::new(safetensors::Dtype::F8_E4M3, vec![rps_m, sc_b], &sc1).unwrap()),
                (format!("{pref}.weight_scale_2"), safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![], &s2_bytes).unwrap()),
            ],
            None,
        ).unwrap();
        std::fs::write(mo_dir.join("model.safetensors"), &shard_bytes).unwrap();
        let idx = serde_json::json!({
            "weight_map": {
                format!("{pref}.shard_0.weight"): "model.safetensors",
                format!("{pref}.shard_0.weight_scale"): "model.safetensors",
                format!("{pref}.shard_1.weight"): "model.safetensors",
                format!("{pref}.shard_1.weight_scale"): "model.safetensors",
                format!("{pref}.weight_scale_2"): "model.safetensors",
            }
        });
        std::fs::write(mo_dir.join("model.safetensors.index.json"), serde_json::to_vec(&idx).unwrap()).unwrap();
        let nv_meta = PleNvfp4ShardedMeta::discover(&mo_dir, 1).unwrap().expect("discover NVFP4 sharded PLE");
        assert_eq!(nv_meta.dim, dim);
        assert_eq!(nv_meta.record_bytes, 72);
        assert_eq!(nv_meta.total_rows, rps_m * 2);
        assert!((nv_meta.shard_global_scales[0] - 1.0f32 / s2_val).abs() < 1e-3);
        let nv_ram = PleHostBuf::load_nvfp4_sharded(None, &nv_meta, false).unwrap();
        let mut rec_row = vec![0u8; 72];
        nv_ram.gather(&[5i64], &mut rec_row).unwrap();
        // row 5 == shard 1, local row 1
        assert_eq!(&rec_row[..qw_b], &w1[qw_b..2 * qw_b]);
        assert_eq!(&rec_row[qw_b..qw_b + sc_b], &sc1[sc_b..2 * sc_b]);

        crate::opts::set(crate::opt!("ple-local-cache"), "auto");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ple_gpu_cache_4way_exact_roundtrip_and_collision_rotation() {
        let rb = 72usize; // Qwen4-35B-A3B NVFP4 PLE record bytes (18 u32s -> entry_u32 = 20 -> 80 B)
        let mut ops = PleGpuCacheOps::new(64, rb).expect("64-row 4-way cache (16 sets)");
        assert_eq!(ops.entry_u32, 20);
        assert_eq!(ops.set_mask, 15);
        assert_eq!(ops.total_bytes(), 64 * 80);

        let mut backing_u64 = vec![0u64; ops.total_bytes() / 8];
        let base_ptr = backing_u64.as_mut_ptr() as *mut u8;
        let mut out = vec![0u8; rb];

        // Row 0 (`want_tag == 1`) must NOT falsely match empty (`tag == 0`), then must hit bit-identically.
        assert!(unsafe { !ops.probe_into(base_ptr, 0, &mut out) });
        let rec0: Vec<u8> = (0..rb).map(|i| (i as u8).wrapping_mul(13).wrapping_add(7)).collect();
        unsafe { ops.insert(base_ptr, 0, &rec0) };
        assert!(unsafe { ops.probe_into(base_ptr, 0, &mut out) });
        assert_eq!(out, rec0);

        // Duplicate insert of row 0 must be idempotent and not consume another way.
        unsafe { ops.insert(base_ptr, 0, &rec0) };
        assert!(unsafe { ops.probe_into(base_ptr, 0, &mut out) });
        assert_eq!(out, rec0);

        // Find 4 distinct rows mapping to the exact same set (`set == 3`) and verify all 4 ways coexist!
        let mut same_set_rows = Vec::new();
        for cand in 1u64..10_000 {
            if ple_gpu_cache_hash(cand, ops.set_mask).0 == 3 {
                same_set_rows.push(cand as i64);
                if same_set_rows.len() == 4 {
                    break;
                }
            }
        }
        assert_eq!(same_set_rows.len(), 4);
        for (idx, &r) in same_set_rows.iter().enumerate() {
            let rec: Vec<u8> = (0..rb).map(|b| ((idx * 53 + b * 7 + 1) & 0xff) as u8).collect();
            unsafe { ops.insert(base_ptr, r, &rec) };
        }
        for (idx, &r) in same_set_rows.iter().enumerate() {
            let expect: Vec<u8> = (0..rb).map(|b| ((idx * 53 + b * 7 + 1) & 0xff) as u8).collect();
            assert!(unsafe { ops.probe_into(base_ptr, r, &mut out) }, "way {idx} row {r} must hit");
            assert_eq!(out, expect);
        }
    }
}
