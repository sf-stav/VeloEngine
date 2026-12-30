//! Zero-repack `Tfp5ExpertExtentTable`: parses unmodified `VeloQ1` / `VeloQ2` `moe_L{ll}.tffp5`
//! (`TFP5` v5) headers at boot, pins only tiny per-block metadata (`sc`, `su`, `sv`, `rx2`,
//! `XXH64` — `~1–2%` of total MoE bytes), and builds 4 KiB-aligned single-read `O_DIRECT` disk
//! extents per `(layer, expert)` with multi-NVMe directory striping (`--tier-nvme-dirs`).
//!
//! Supports both:
//! - **3-matrix SwiGLU** packs (`eNNN.{gate,up,down}` / `w1,w3,w2`: Qwen4, Hy4, Inkling-2,
//!   DSv4.1, Kimi-K3.1, MiniCPM5, Flint, GLM-5.3), and
//! - **2-matrix** packs (`eNNN.{up,down}`: Ergo).
//!
//! Zero file conversion and zero duplicate disk storage: every public `VeloQ1` / `VeloQ2`
//! checkpoint streams directly off NVMe via Ring B [`super::qos::DualQosEngine`].

use super::qos::{BulkReadDone, DualQosConfig, DualQosEngine};
use super::uring::AlignedBuf;
use super::{align_down_u64, align_up_u64, backing_device_id, DIRECT_ALIGN};
use crate::tfq5::{xxh64, TFP5_MAGIC, TFP5_VERSION};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Number of matrices per expert in a `.tffp5` file (`3` = `{gate, up, down}`, `2` = `{up, down}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertMatrixLayout {
    /// Standard 3-matrix SwiGLU (`[0]=gate/w1`, `[1]=up/w3`, `[2]=down/w2`).
    Swiglu3,
    /// 2-matrix FFN (`[0]=up`, `[1]=down`; no gate projection).
    UpDown2,
}

impl ExpertMatrixLayout {
    #[inline]
    pub const fn n_mats(self) -> usize {
        match self {
            ExpertMatrixLayout::Swiglu3 => 3,
            ExpertMatrixLayout::UpDown2 => 2,
        }
    }
}

/// Metadata for one matrix inside a single streamed expert extent.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertMatrixSlice {
    /// Byte offset from the start of the 4 KiB-aligned `O_DIRECT` read buffer (includes `intra_pad`).
    pub buf_byte_off: u32,
    /// Exact payload size in bytes (`word_count * 4`).
    pub byte_len: u32,
    /// Exact `u32` word count (`byte_len / 4`).
    pub word_count: u32,
    /// Matrix dimensions `(r, c)`.
    pub r: u32,
    pub c: u32,
    /// Quantization rate × 2 (`3..=10`).
    pub rate_x2: u8,
    /// Offset into layer's pinned `scales` (`Vec<u16>`).
    pub sc_off: u32,
    /// Offset into layer's pinned `su_sv` (`Vec<u16>`).
    pub su_off: u32,
    /// Offset into layer's pinned `su_sv` (`Vec<u16>`).
    pub sv_off: u32,
    /// Expected `XXH64` of this matrix's exact weight bytes (`seed = 0`).
    pub weight_xxh64: u64,
    /// True when pre-sliced TP shard intentionally omitted XXH64 (`weight_xxh64 == 0`, validated by SHA-256).
    pub skip_xxh64: bool,
}

/// Single 4 KiB-aligned `O_DIRECT` disk extent covering all matrices of one `(layer, expert)`.
#[derive(Clone, Copy, Debug)]
pub struct ExpertExtent {
    /// Index into [`Tfp5ExpertExtentTable::files`] (matches `DualQosEngine` `file_idx`).
    pub file_idx: usize,
    /// Backing block device (`st_dev`).
    pub dev_id: u64,
    /// 4 KiB-aligned file offset where the single `O_DIRECT` read begins.
    pub aligned_off: u64,
    /// 4 KiB-aligned read length in bytes (always a non-zero multiple of 4096).
    pub aligned_len: u32,
    /// Leading alignment padding bytes before the first matrix's payload (`raw_start - aligned_off`).
    pub intra_pad: u32,
    /// Sum of exact payload bytes across all matrices of this expert.
    pub payload_bytes: u32,
    /// Number of valid entries in `mats` (`2` or `3`).
    pub n_mats: u8,
    /// Per-matrix slices (`[0]=gate/up`, `[1]=up/down`, `[2]=down` for Swiglu3).
    pub mats: [ExpertMatrixSlice; 3],
}

/// Pinned tiny metadata and per-expert disk extents for one `moe_L{ll}.tffp5` layer file.
pub struct LayerExtentTable {
    pub layer_idx: usize,
    pub path: PathBuf,
    pub file_idx: usize,
    pub dev_id: u64,
    pub file_bytes: u64,
    pub layout: ExpertMatrixLayout,
    pub num_experts: usize,
    /// Starting global expert index for EP-sharded ranks (`0` when full layer is indexed).
    pub ep_e0: usize,
    /// Total experts present in the backing `.tffp5` file before EP slicing.
    pub total_file_experts: usize,
    /// Pinned FP16 block scales for all experts in this layer (~0.8–1.5% of layer bytes).
    pub scales: Vec<u16>,
    /// Pinned FP16 `su` / `sv` vectors for all experts in this layer (~0.1–0.3% of layer bytes).
    pub su_sv: Vec<u16>,
    /// One 4 KiB-aligned extent per expert `0..num_experts`.
    pub experts: Vec<ExpertExtent>,
    /// Largest `aligned_len` across experts in this layer.
    pub max_aligned_len: usize,
}

impl LayerExtentTable {
    /// Host RAM bytes occupied by pinned metadata (`scales + su_sv + extent descriptors`).
    pub fn pinned_meta_bytes(&self) -> u64 {
        (self.scales.len() * 2
            + self.su_sv.len() * 2
            + self.experts.len() * std::mem::size_of::<ExpertExtent>()) as u64
    }

    /// Total raw expert weight payload bytes stored on disk for this layer.
    pub fn disk_weight_bytes(&self) -> u64 {
        self.experts.iter().map(|e| e.payload_bytes as u64).sum()
    }
}

/// Multi-layer, multi-NVMe zero-repack `.tffp5` extent index.
pub struct Tfp5ExpertExtentTable {
    pub layers: Vec<LayerExtentTable>,
    pub files: Vec<PathBuf>,
    /// Largest `aligned_len` across every expert in every indexed layer (Phase 2 L1/L2 slot size).
    pub max_expert_aligned_bytes: usize,
    /// Total pinned metadata bytes across all layers.
    pub total_pinned_meta_bytes: u64,
    /// Total on-disk `.tffp5` file bytes across all layers.
    pub total_disk_bytes: u64,
    /// Backing block device distribution: `st_dev -> (layer_count, total_file_bytes)`.
    pub device_distribution: BTreeMap<u64, (usize, u64)>,
}

/// Result returned by [`Tfp5ExpertExtentTable::stream_expert_verified`].
#[derive(Clone, Debug)]
pub struct StreamedExpertReport {
    pub layer_idx: usize,
    pub expert_idx: usize,
    pub extent: ExpertExtent,
    pub io_done: BulkReadDone,
    pub verified_xxh64: bool,
}

#[derive(Clone, Debug)]
struct RawTfp5Meta {
    name: String,
    r: u32,
    c: u32,
    rate_x2: u32,
    flags: u32,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    word_off: u64,
    word_count: u64,
    weight_xxh64: u64,
}

impl RawTfp5Meta {
    fn from_bytes(b: &[u8]) -> Self {
        let end = b[0..56].iter().position(|&x| x == 0).unwrap_or(56);
        let name = std::str::from_utf8(&b[0..end]).unwrap_or("").to_string();
        let r32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        Self {
            name,
            r: r32(56),
            c: r32(60),
            rate_x2: r32(72),
            flags: r32(76),
            sc_off: r32(80),
            su_off: r32(84),
            sv_off: r32(88),
            word_off: r64(96),
            word_count: r64(104),
            weight_xxh64: r64(112),
        }
    }
}

fn pread_chunked(file: &File, mut off: u64, dst: &mut [u8], what: &str) -> Result<()> {
    let mut pos = 0usize;
    while pos < dst.len() {
        let take = (dst.len() - pos).min(16 << 20);
        file.read_exact_at(&mut dst[pos..pos + take], off)
            .with_context(|| format!("tfp5_stream pread {what} off={off} len={take}"))?;
        off += take as u64;
        pos += take;
    }
    Ok(())
}

/// Resolve a layer filename (e.g. `moe_L07.tffp5`) across `--tier-nvme-dirs` (preferring any
/// striped local NVMe copy) before falling back to `model_dir`.
pub fn resolve_striped_layer_path(
    model_dir: &Path,
    extra_nvme_dirs: &[PathBuf],
    filename: &str,
) -> PathBuf {
    for d in extra_nvme_dirs {
        let cand = d.join(filename);
        if cand.is_file() {
            return cand;
        }
    }
    model_dir.join(filename)
}

/// Discover all `moe_L{NN}.tffp5` layer files across `model_dir` and optional `extra_nvme_dirs`,
/// sorted by ascending numeric layer index.
pub fn discover_tfp5_layers(
    model_dir: &Path,
    extra_nvme_dirs: &[PathBuf],
) -> Result<Vec<(usize, PathBuf)>> {
    let mut by_layer: BTreeMap<usize, PathBuf> = BTreeMap::new();
    // Scan model_dir first, then allow extra_nvme_dirs to override with striped NVMe copies.
    let mut scan_dirs: Vec<&Path> = vec![model_dir];
    for d in extra_nvme_dirs {
        scan_dirs.push(d.as_path());
    }
    for dir in scan_dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let fname = ent.file_name();
            let s = fname.to_string_lossy();
            if let Some(rest) = s.strip_prefix("moe_L").and_then(|r| r.strip_suffix(".tffp5")) {
                if let Ok(layer_idx) = rest.parse::<usize>() {
                    let p = ent.path();
                    if p.is_file() {
                        by_layer.insert(layer_idx, p);
                    }
                }
            }
        }
    }
    Ok(by_layer.into_iter().collect())
}

fn detect_layout(metas: &[RawTfp5Meta], path: &Path) -> Result<ExpertMatrixLayout> {
    ensure!(
        !metas.is_empty(),
        "{}: TFP5 file has 0 tensors",
        path.display()
    );
    if metas.len() >= 3 && metas.len() % 3 == 0 {
        let n0 = metas[0].name.as_str();
        let n1 = metas[1].name.as_str();
        let n2 = metas[2].name.as_str();
        let is_gud = (n0.ends_with(".gate") || n0.ends_with(".w1"))
            && (n1.ends_with(".up") || n1.ends_with(".w3"))
            && (n2.ends_with(".down") || n2.ends_with(".w2"));
        if is_gud {
            return Ok(ExpertMatrixLayout::Swiglu3);
        }
    }
    if metas.len() >= 2 && metas.len() % 2 == 0 {
        let n0 = metas[0].name.as_str();
        let n1 = metas[1].name.as_str();
        if n0.ends_with(".up") && n1.ends_with(".down") {
            return Ok(ExpertMatrixLayout::UpDown2);
        }
    }
    // Fallback heuristic by divisibility + matrix transpose symmetry:
    // SwiGLU has (ni, H), (ni, H), (H, ni); UpDown2 has (ni, H), (H, ni).
    if metas.len() >= 3
        && metas.len() % 3 == 0
        && metas[0].r == metas[1].r
        && metas[0].c == metas[1].c
        && metas[2].r == metas[0].c
        && metas[2].c == metas[0].r
    {
        return Ok(ExpertMatrixLayout::Swiglu3);
    }
    if metas.len() >= 2
        && metas.len() % 2 == 0
        && metas[1].r == metas[0].c
        && metas[1].c == metas[0].r
    {
        return Ok(ExpertMatrixLayout::UpDown2);
    }
    bail!(
        "{}: unrecognized TFP5 tensor grouping (num_tensors={}, first={:?})",
        path.display(),
        metas.len(),
        metas.get(0).map(|m| m.name.as_str())
    );
}

impl Tfp5ExpertExtentTable {
    /// Open and index a specific list of `(layer_idx, path)` `.tffp5` files.
    ///
    /// Reads ONLY the header, metadata table, `scales`, and `su_sv` (evicting the OS page cache
    /// immediately after reading metadata) — never reads the giant weight payload section!
    pub fn open_layers(layer_paths: &[(usize, PathBuf)]) -> Result<Self> {
        Self::open_layers_ep_range(layer_paths, None)
    }

    /// Open and index `(layer_idx, path)` `.tffp5` files restricted to an optional EP-sharded
    /// expert range `[e0, e1)` (re-indexed locally as `0..(e1 - e0)`).
    pub fn open_layers_ep_range(
        layer_paths: &[(usize, PathBuf)],
        ep_range: Option<(usize, usize)>,
    ) -> Result<Self> {
        Self::open_layers_ep_range_with_base(layer_paths, ep_range, None)
    }

    /// Open and index `(layer_idx, path)` `.tffp5` files with an optional in-file expert range
    /// `ep_range` AND an optional `global_e0_override` (used when reading pre-sliced `-moe2d` rank
    /// files where file experts `0..e_local` correspond to global expert ids `global_e0..`).
    pub fn open_layers_ep_range_with_base(
        layer_paths: &[(usize, PathBuf)],
        ep_range: Option<(usize, usize)>,
        global_e0_override: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            !layer_paths.is_empty(),
            "Tfp5ExpertExtentTable requires at least one .tffp5 layer file"
        );
        let mut layers = Vec::with_capacity(layer_paths.len());
        let mut files = Vec::with_capacity(layer_paths.len());
        let mut max_expert_aligned_bytes = 0usize;
        let mut total_pinned_meta_bytes = 0u64;
        let mut total_disk_bytes = 0u64;
        let mut device_distribution: BTreeMap<u64, (usize, u64)> = BTreeMap::new();

        for (file_idx, (layer_idx, path)) in layer_paths.iter().enumerate() {
            let layer = Self::index_one_layer(*layer_idx, file_idx, path, ep_range, global_e0_override)?;
            max_expert_aligned_bytes = max_expert_aligned_bytes.max(layer.max_aligned_len);
            total_pinned_meta_bytes += layer.pinned_meta_bytes();
            let indexed_bytes = if ep_range.is_some() {
                layer.disk_weight_bytes() + layer.pinned_meta_bytes()
            } else {
                layer.file_bytes
            };
            total_disk_bytes += indexed_bytes;
            let entry = device_distribution.entry(layer.dev_id).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += indexed_bytes;
            files.push(path.clone());
            layers.push(layer);
        }

        Ok(Self {
            layers,
            files,
            max_expert_aligned_bytes,
            total_pinned_meta_bytes,
            total_disk_bytes,
            device_distribution,
        })
    }

    /// Auto-discover and index all `moe_L{NN}.tffp5` files under `model_dir` (and optional
    /// `--tier-nvme-dirs` striped overrides). If `max_layers` is `Some(k)`, indexes only the
    /// first `k` discovered layers (useful for fast boot probes).
    pub fn open_dir(
        model_dir: &Path,
        extra_nvme_dirs: &[PathBuf],
        max_layers: Option<usize>,
    ) -> Result<Self> {
        let mut discovered = discover_tfp5_layers(model_dir, extra_nvme_dirs)?;
        ensure!(
            !discovered.is_empty(),
            "no moe_L*.tffp5 files found in {} (extra dirs: {:?})",
            model_dir.display(),
            extra_nvme_dirs
        );
        if let Some(k) = max_layers {
            discovered.truncate(k.max(1));
        }
        Self::open_layers(&discovered)
    }

    /// Peek `(total_file_experts, moe_ni_in_file)` from header + tensor[0] metadata (~192 bytes)
    /// to distinguish pre-sliced `-moe2d` rank files from full un-sliced `.tffp5` layer files.
    pub fn peek_layer_shape(path: &Path) -> Result<(usize, usize)> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hbuf = [0u8; 64];
        file.read_exact_at(&mut hbuf, 0)
            .with_context(|| format!("read TFP5 header {}", path.display()))?;
        let r32 = |o: usize| u32::from_le_bytes(hbuf[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(hbuf[o..o + 8].try_into().unwrap());
        let magic = r32(0);
        let ver = r32(4);
        let num_tensors = r32(8) as usize;
        let off_meta = r64(16);
        ensure!(
            magic == TFP5_MAGIC && ver == TFP5_VERSION && num_tensors > 0,
            "{}: bad TFP5 header magic={magic:#x} ver={ver} tensors={num_tensors}",
            path.display()
        );
        let mut mbuf = [0u8; 128];
        file.read_exact_at(&mut mbuf, off_meta)
            .with_context(|| format!("read first TFP5 meta {}", path.display()))?;
        let m0 = RawTfp5Meta::from_bytes(&mbuf);
        let name0 = m0.name.to_ascii_lowercase();
        let stride = if name0.contains("gate") { 3 } else { 2 };
        ensure!(
            num_tensors % stride == 0,
            "{}: num_tensors={num_tensors} not divisible by {stride}",
            path.display()
        );
        Ok((num_tensors / stride, m0.r as usize))
    }

    fn index_one_layer(
        layer_idx: usize,
        file_idx: usize,
        path: &Path,
        ep_range: Option<(usize, usize)>,
        global_e0_override: Option<usize>,
    ) -> Result<LayerExtentTable> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let file_bytes = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        let dev_id = backing_device_id(path);

        let mut hbuf = [0u8; 64];
        file.read_exact_at(&mut hbuf, 0)
            .with_context(|| format!("read TFP5 header {}", path.display()))?;
        let r32 = |o: usize| u32::from_le_bytes(hbuf[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(hbuf[o..o + 8].try_into().unwrap());
        let magic = r32(0);
        let ver = r32(4);
        let num_tensors = r32(8) as usize;
        let off_meta = r64(16);
        let off_scales = r64(24);
        let off_su_sv = r64(32);
        let off_weights = r64(40);
        let total_scale_halfs = r64(48) as usize;

        ensure!(
            magic == TFP5_MAGIC && ver == TFP5_VERSION,
            "{}: bad TFP5 header magic={magic:#x} ver={ver}",
            path.display()
        );
        ensure!(
            off_weights >= off_su_sv && off_weights <= file_bytes,
            "{}: malformed TFP5 section offsets (su_sv={off_su_sv}, weights={off_weights}, file={file_bytes})",
            path.display()
        );

        let mut mbuf = vec![0u8; num_tensors * 128];
        pread_chunked(&file, off_meta, &mut mbuf, "tfp5_meta")?;
        let metas: Vec<RawTfp5Meta> = (0..num_tensors)
            .map(|i| RawTfp5Meta::from_bytes(&mbuf[i * 128..(i + 1) * 128]))
            .collect();

        let layout = detect_layout(&metas, path)?;
        let stride = layout.n_mats();
        ensure!(
            num_tensors % stride == 0,
            "{}: num_tensors={num_tensors} not divisible by {stride}",
            path.display()
        );
        let total_file_experts = num_tensors / stride;
        let (ep_e0, ep_e1) = match ep_range {
            Some((a, b)) => {
                ensure!(
                    a < b && b <= total_file_experts,
                    "{}: invalid ep_range ({a}..{b}) for total_file_experts={total_file_experts}",
                    path.display()
                );
                (a, b)
            }
            None => (0, total_file_experts),
        };
        let num_experts = ep_e1 - ep_e0;

        let mut sc_raw = vec![0u8; total_scale_halfs * 2];
        pread_chunked(&file, off_scales, &mut sc_raw, "tfp5_scales")?;
        let scales: Vec<u16> = sc_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        let susv_bytes = (off_weights - off_su_sv) as usize;
        let mut susv_raw = vec![0u8; susv_bytes];
        pread_chunked(&file, off_su_sv, &mut susv_raw, "tfp5_susv")?;
        let su_sv: Vec<u16> = susv_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // Immediately evict metadata pages from OS page cache (weights were never touched!).
        crate::cluster::evict_file_cache(&file, 0, off_weights as i64);

        let mut experts = Vec::with_capacity(num_experts);
        let mut max_aligned_len = 0usize;

        for e in ep_e0..ep_e1 {
            let group = &metas[e * stride..(e + 1) * stride];
            let mut min_byte = u64::MAX;
            let mut max_byte = 0u64;
            let mut payload_bytes = 0u64;
            for m in group {
                let b0 = off_weights
                    .checked_add(m.word_off.checked_mul(4).context("word_off overflow")?)
                    .context("weight byte start overflow")?;
                let blen = m.word_count.checked_mul(4).context("word_count overflow")?;
                let b1 = b0.checked_add(blen).context("weight byte end overflow")?;
                ensure!(
                    b1 <= file_bytes,
                    "{}: tensor {} [{b0}..{b1}) exceeds file length {file_bytes}",
                    path.display(),
                    m.name
                );
                min_byte = min_byte.min(b0);
                max_byte = max_byte.max(b1);
                payload_bytes += blen;
            }
            let aligned_off = align_down_u64(min_byte, DIRECT_ALIGN as u64);
            let aligned_end = align_up_u64(max_byte, DIRECT_ALIGN as u64);
            let aligned_len_u64 = aligned_end - aligned_off;
            ensure!(
                aligned_len_u64 <= u32::MAX as u64 && aligned_len_u64 > 0,
                "{}: expert {e} extent length {aligned_len_u64} out of bounds",
                path.display()
            );
            // Sanity check: matrices of one expert should be tightly contiguous (zero multi-MB gaps).
            let span_bytes = max_byte - min_byte;
            ensure!(
                span_bytes <= payload_bytes + (64 << 10),
                "{}: expert {e} matrices are not contiguous (span={span_bytes}, payload={payload_bytes})",
                path.display()
            );

            let intra_pad = (min_byte - aligned_off) as u32;
            let mut mats = [ExpertMatrixSlice::default(); 3];
            for (mi, m) in group.iter().enumerate() {
                let b0 = off_weights + m.word_off * 4;
                let blen = (m.word_count * 4) as u32;
                mats[mi] = ExpertMatrixSlice {
                    buf_byte_off: (b0 - aligned_off) as u32,
                    byte_len: blen,
                    word_count: m.word_count as u32,
                    r: m.r,
                    c: m.c,
                    rate_x2: m.rate_x2 as u8,
                    sc_off: m.sc_off,
                    su_off: m.su_off,
                    sv_off: m.sv_off,
                    weight_xxh64: m.weight_xxh64,
                    skip_xxh64: m.weight_xxh64 == 0
                        && (m.flags & crate::dsv41::weights::tfq5::io::TFP5_FLAG_TP_SLICED) != 0,
                };
            }
            let aligned_len = aligned_len_u64 as u32;
            max_aligned_len = max_aligned_len.max(aligned_len as usize);
            experts.push(ExpertExtent {
                file_idx,
                dev_id,
                aligned_off,
                aligned_len,
                intra_pad,
                payload_bytes: payload_bytes as u32,
                n_mats: stride as u8,
                mats,
            });
        }

        Ok(LayerExtentTable {
            layer_idx,
            path: path.to_path_buf(),
            file_idx,
            dev_id,
            file_bytes,
            layout,
            num_experts,
            ep_e0: global_e0_override.unwrap_or(ep_e0),
            total_file_experts,
            scales,
            su_sv,
            experts,
            max_aligned_len,
        })
    }

    /// Open a [`DualQosEngine`] with every layer `.tffp5` file registered (in exact `file_idx` order).
    pub fn open_qos_engine(&self, cfg: DualQosConfig) -> Result<DualQosEngine> {
        DualQosEngine::open(&self.files, cfg)
    }

    /// Look up a layer by its model `layer_idx` (e.g. `0` for `moe_L00.tffp5`).
    pub fn layer_by_id(&self, layer_idx: usize) -> Option<&LayerExtentTable> {
        self.layers.iter().find(|l| l.layer_idx == layer_idx)
    }

    /// Stream one expert via Ring B (`O_DIRECT`) into `dst` and optionally validate exact `XXH64`
    /// on every matrix (`gate`/`up`/`down` or `up`/`down`).
    pub fn stream_expert_verified(
        &self,
        engine: &DualQosEngine,
        layer_pos: usize,
        expert_idx: usize,
        dst: &mut AlignedBuf,
        verify_xxh64: bool,
    ) -> Result<StreamedExpertReport> {
        let layer = self
            .layers
            .get(layer_pos)
            .with_context(|| format!("layer_pos {layer_pos} out of range ({})", self.layers.len()))?;
        let ext = *layer
            .experts
            .get(expert_idx)
            .with_context(|| format!("expert {expert_idx} out of range ({})", layer.num_experts))?;
        let io_done = engine.read_bulk_into(
            ext.file_idx,
            ext.aligned_off,
            ext.aligned_len as usize,
            dst,
        )?;
        if verify_xxh64 {
            let slice = dst.as_slice();
            for mi in 0..ext.n_mats as usize {
                let m = ext.mats[mi];
                if m.skip_xxh64 {
                    continue;
                }
                let b0 = m.buf_byte_off as usize;
                let b1 = b0 + m.byte_len as usize;
                let got = xxh64(&slice[b0..b1], 0);
                ensure!(
                    got == m.weight_xxh64,
                    "{} L{} E{} mat {mi}: streamed XXH64 mismatch ({got:#018x} != {:#018x})",
                    layer.path.display(),
                    layer.layer_idx,
                    expert_idx,
                    m.weight_xxh64
                );
            }
        }
        Ok(StreamedExpertReport {
            layer_idx: layer.layer_idx,
            expert_idx,
            extent: ext,
            io_done,
            verified_xxh64: verify_xxh64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tfq5::Tfq5SwigluLayerHost;

    fn make_synthetic_layer(n_experts: usize, hidden: usize, moe_ni: usize) -> Tfq5SwigluLayerHost {
        let nbr = moe_ni / 128;
        let nbc = hidden / 128;
        let n_sc = nbr * nbc;
        let mut gt_rx2 = Vec::new();
        let mut up_rx2 = Vec::new();
        let mut dn_rx2 = Vec::new();
        let mut gt_word_offs = Vec::new();
        let mut up_word_offs = Vec::new();
        let mut dn_word_offs = Vec::new();
        let mut gt_w = Vec::new();
        let mut up_w = Vec::new();
        let mut dn_w = Vec::new();
        let mut gt_sc = Vec::new();
        let mut up_sc = Vec::new();
        let mut dn_sc = Vec::new();
        let mut gt_su = Vec::new();
        let mut gt_sv = Vec::new();
        let mut up_su = Vec::new();
        let mut up_sv = Vec::new();
        let mut dn_su = Vec::new();
        let mut dn_sv = Vec::new();

        for e in 0..n_experts {
            // Mix heterogeneous VeloQ1/VeloQ2 bit-rates per expert!
            let rg = if e % 2 == 0 { 4u8 } else { 6u8 };
            let ru = if e % 2 == 0 { 5u8 } else { 6u8 };
            let rd = if e % 2 == 0 { 6u8 } else { 8u8 };
            gt_rx2.push(rg);
            up_rx2.push(ru);
            dn_rx2.push(rd);
            gt_word_offs.push(gt_w.len() as u64);
            up_word_offs.push(up_w.len() as u64);
            dn_word_offs.push(dn_w.len() as u64);

            for (rx2, dst, salt) in [(rg, &mut gt_w, 1u32), (ru, &mut up_w, 2u32), (rd, &mut dn_w, 3u32)] {
                let nwords = n_sc * 64 * 4 * (rx2 as usize);
                for k in 0..nwords {
                    dst.push(
                        (e as u32 + 1)
                            .wrapping_mul(0x9E37_79B1)
                            ^ salt.wrapping_mul(0x517C_C1B7)
                            ^ (k as u32),
                    );
                }
            }
            for sc in [&mut gt_sc, &mut up_sc, &mut dn_sc] {
                for k in 0..n_sc {
                    sc.push(half::f16::from_f32(0.25 + 0.01 * ((e + k) as f32)).to_bits());
                }
            }
            for _ in 0..hidden {
                gt_su.push(half::f16::from_f32(1.0).to_bits());
                up_su.push(half::f16::from_f32(1.0).to_bits());
                dn_sv.push(half::f16::from_f32(1.0).to_bits());
            }
            for _ in 0..moe_ni {
                gt_sv.push(half::f16::from_f32(1.0).to_bits());
                up_sv.push(half::f16::from_f32(1.0).to_bits());
                dn_su.push(half::f16::from_f32(1.0).to_bits());
            }
        }

        Tfq5SwigluLayerHost {
            e_local: n_experts,
            hidden,
            moe_ni,
            gt_rx2,
            up_rx2,
            dn_rx2,
            gt_word_offs,
            up_word_offs,
            dn_word_offs,
            gt_w,
            up_w,
            dn_w,
            gt_sc,
            up_sc,
            dn_sc,
            gt_su,
            gt_sv,
            up_su,
            up_sv,
            dn_su,
            dn_sv,
        }
    }

    #[test]
    fn zero_repack_tfp5_stream_matches_full_loader_bit_exact() {
        let dir = std::env::temp_dir().join(format!("tier_io_tfp5_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let l0_path = dir.join("moe_L00.tffp5");
        let l1_path = dir.join("moe_L01.tffp5");

        let host0 = make_synthetic_layer(6, 256, 256);
        let host1 = make_synthetic_layer(6, 256, 256);
        host0.write_tfp5(&mut File::create(&l0_path).unwrap()).unwrap();
        host1.write_tfp5(&mut File::create(&l1_path).unwrap()).unwrap();

        let table = Tfp5ExpertExtentTable::open_dir(&dir, &[], None).unwrap();
        assert_eq!(table.layers.len(), 2);
        assert_eq!(table.layers[0].layout, ExpertMatrixLayout::Swiglu3);
        assert_eq!(table.layers[0].num_experts, 6);
        assert!(table.total_pinned_meta_bytes < table.total_disk_bytes / 10);

        let engine = table.open_qos_engine(DualQosConfig::default()).unwrap();
        let mut buf = AlignedBuf::new(table.max_expert_aligned_bytes);

        for (lpos, host) in [(0usize, &host0), (1usize, &host1)] {
            for e in 0..6usize {
                let rep = table
                    .stream_expert_verified(&engine, lpos, e, &mut buf, true)
                    .unwrap();
                assert!(rep.verified_xxh64);
                let slice = buf.as_slice();
                // Compare every streamed u32 word bit-exact against Tfq5SwigluLayerHost!
                let ref_vecs = [&host.gt_w, &host.up_w, &host.dn_w];
                let ref_offs = [host.gt_word_offs[e], host.up_word_offs[e], host.dn_word_offs[e]];
                for mi in 0..3 {
                    let m = rep.extent.mats[mi];
                    let b0 = m.buf_byte_off as usize;
                    let b1 = b0 + m.byte_len as usize;
                    let streamed_words: Vec<u32> = slice[b0..b1]
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let ro = ref_offs[mi] as usize;
                    let ref_slice = &ref_vecs[mi][ro..ro + m.word_count as usize];
                    assert_eq!(
                        streamed_words.as_slice(),
                        ref_slice,
                        "L{lpos} E{e} mat {mi} word mismatch"
                    );
                }
            }
        }

        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ep_range_sharded_table_matches_full_table_zero_overlap() {
        let dir = std::env::temp_dir().join(format!("tier_io_tfp5_ep_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let l0_path = dir.join("moe_L00.tffp5");
        let host0 = make_synthetic_layer(6, 256, 256);
        host0.write_tfp5(&mut File::create(&l0_path).unwrap()).unwrap();

        let paths = vec![(0usize, l0_path)];
        let full = Tfp5ExpertExtentTable::open_layers(&paths).unwrap();
        let r0 = Tfp5ExpertExtentTable::open_layers_ep_range(&paths, Some((0, 3))).unwrap();
        let r1 = Tfp5ExpertExtentTable::open_layers_ep_range(&paths, Some((3, 6))).unwrap();

        assert_eq!(r0.layers[0].num_experts, 3);
        assert_eq!(r0.layers[0].ep_e0, 0);
        assert_eq!(r0.layers[0].total_file_experts, 6);
        assert_eq!(r1.layers[0].num_experts, 3);
        assert_eq!(r1.layers[0].ep_e0, 3);
        assert_eq!(r1.layers[0].total_file_experts, 6);
        // Zero overlap between rank 0 and rank 1 byte ranges, and exact match to full table!
        for loc in 0..3 {
            assert_eq!(r0.layers[0].experts[loc].aligned_off, full.layers[0].experts[loc].aligned_off);
            assert_eq!(r0.layers[0].experts[loc].payload_bytes, full.layers[0].experts[loc].payload_bytes);
            assert_eq!(r1.layers[0].experts[loc].aligned_off, full.layers[0].experts[loc + 3].aligned_off);
            assert_eq!(r1.layers[0].experts[loc].payload_bytes, full.layers[0].experts[loc + 3].payload_bytes);
        }
        assert_eq!(
            r0.layers[0].disk_weight_bytes() + r1.layers[0].disk_weight_bytes(),
            full.layers[0].disk_weight_bytes()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_presliced_moe2d_with_global_e0_override_works_for_upper_ep_ranks() {
        let dir = std::env::temp_dir().join(format!("tier_io_moe2d_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let l0_path = dir.join("moe_L00.tffp5");
        // Simulates TP=8 ranks 4..7 `-moe2d` file: already sliced to 8 local experts x ni=128 (H=256).
        let presliced = make_synthetic_layer(8, 256, 128);
        presliced.write_tfp5(&mut File::create(&l0_path).unwrap()).unwrap();

        let (tfe, fni) = Tfp5ExpertExtentTable::peek_layer_shape(&l0_path).unwrap();
        assert_eq!((tfe, fni), (8, 128));

        let paths = vec![(0usize, l0_path)];
        // Passing old global range (8..16) would fail, while file_ep_range=None + global_e0_override=Some(8) succeeds!
        let tbl = Tfp5ExpertExtentTable::open_layers_ep_range_with_base(&paths, None, Some(8)).unwrap();
        assert_eq!(tbl.layers[0].total_file_experts, 8);
        assert_eq!(tbl.layers[0].num_experts, 8);
        assert_eq!(tbl.layers[0].ep_e0, 8);
        assert_eq!(tbl.layers[0].experts.len(), 8);
        assert_eq!(tbl.layers[0].experts[0].mats[0].r, 128);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
