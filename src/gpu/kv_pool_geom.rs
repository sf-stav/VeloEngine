//! Extent/range math for the shared KV pool (`--kv-pool lazy|full`): every KV dtype
//! registers its positional planes (K/V or sealed, plus QSA raw keys) into one
//! `PoolGeom` registry, so map/drop/write/alias is written once.
//!
//! Dependency-free on purpose (the constants duplicated from `kv_vmm` are pinned by
//! `debug_assert`), so its tests run where there is no CUDA toolchain:
//! `rustc --edition 2021 --test src/gpu/kv_pool_geom.rs`.

/// Rows every lane maps at boot (capture warmup probes touch row 0).
pub const KV_POOL_FLOOR_ROWS: usize = 4096;
/// Rows mapped ahead of `pos` (verify block, seal lag, QSA read-ahead).
pub const KV_POOL_MARGIN_ROWS: usize = 1024;
/// Physical page size of the shared pool. Must equal `crate::kv_vmm::PAGE`.
pub const KV_POOL_PAGE: usize = 2 << 20;
/// Extent grid: mapped extents round up to a multiple of this many rows.
pub const KV_POOL_GRID_ROWS: usize = 4096;

/// `kv_vmm::rows_grid`: round `rows` up to the extent grid, capped at `cap`.
pub fn rows_grid(rows: usize, cap: usize) -> usize {
    rows.div_ceil(KV_POOL_GRID_ROWS).saturating_mul(KV_POOL_GRID_ROWS).min(cap)
}

/// Mapped extent (rows) for a lane about to touch position rows `< rows`.
pub fn extent_rows(rows: usize, cap: usize) -> usize {
    rows_grid(rows.saturating_add(KV_POOL_MARGIN_ROWS), cap)
}

/// The extent every lane keeps mapped even when idle/evicted.
pub fn floor_extent(cap: usize) -> usize {
    extent_rows(KV_POOL_FLOOR_ROWS, cap)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Smallest `rows` with `rows * row_bytes` a multiple of `KV_POOL_PAGE`: a `cap`
/// that is a multiple of it puts every (slot, head) range on a page boundary.
/// 144 B -> 131072 rows, 320/192 B -> 32768, 128 B -> 16384.
pub fn page_aligned_row_step(row_bytes: usize) -> usize {
    if row_bytes == 0 {
        return 1;
    }
    KV_POOL_PAGE / gcd(KV_POOL_PAGE, row_bytes)
}

/// Smallest sealed-block stride whose byte size is a whole number of pages.
pub fn page_aligned_stride_blocks(usable_blocks: usize, nsub: usize, blk_bytes: usize) -> usize {
    let unit = nsub * blk_bytes;
    if unit == 0 {
        return usable_blocks;
    }
    let step = KV_POOL_PAGE / gcd(KV_POOL_PAGE, unit);
    usable_blocks.div_ceil(step) * step
}

/// Pooled planes of one SealKV state; a QSA base of 0 = no QSA plane.
#[derive(Clone, Debug)]
pub struct SealPoolGeom {
    /// KV stride: positions per slot (the per-lane context cap).
    pub cap: usize,
    pub slots: usize,
    /// KV heads per slot (TP-local; the pool is TP=1 only, so this is the full count).
    pub nkv: usize,
    /// 128-dim sub-blocks per head (`head_dim / 128`).
    pub nsub: usize,
    /// Bytes per sealed 16-token block, per sub-block.
    pub blk_bytes: usize,
    /// Sealed-block stride per (slot, head). Lazy pads it to whole pages so every
    /// range is page-aligned; the descriptor sent to the kernels carries it.
    pub max_blocks: usize,
    /// Sealed blocks that can hold data at that stride.
    pub usable_blocks: usize,
    /// Sink capacity: positions below it live in the unpooled sink ring.
    pub sink_cap: usize,
    pub blk_tokens: usize,
    /// Bytes per QSA entry (0 = no QSA planes pooled; 256 for BF16 hdx=128, 128 for Q8/FP8).
    pub qsa_row_bytes: usize,
    /// Tokens represented by each QSA entry (`1` for raw-key plane, `ratio` e.g. `4` for pooled plane).
    pub qsa_ratio: usize,
    pub sealed_bases: Vec<u64>,
    pub qsa_bases: Vec<u64>,
}

/// Alias `shared_len` bytes at the source, copy the next `copy_len` privately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasRange {
    pub src_at: u64,
    pub dst_at: u64,
    pub shared_len: usize,
    pub copy_len: usize,
}

/// The full fork plan across every pooled plane (see `PoolGeom::alias_plan`).
#[derive(Clone, Debug, Default)]
pub struct AliasPlan {
    pub ranges: Vec<AliasRange>,
}

impl AliasPlan {
    pub fn shared_pages(&self) -> usize {
        self.ranges.iter().map(|r| r.shared_len / KV_POOL_PAGE).sum()
    }
    pub fn copy_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.copy_len).sum()
    }
}

impl SealPoolGeom {
    /// Bytes of one (slot, head) sealed plane.
    pub fn head_stride_bytes(&self) -> usize {
        self.max_blocks * self.nsub * self.blk_bytes
    }

    /// Sealed blocks covering positions `< rows` (mapping the full prefix is safe).
    pub fn sealed_blocks_for(&self, rows: usize) -> usize {
        rows.saturating_sub(self.sink_cap)
            .div_ceil(self.blk_tokens)
            .min(self.usable_blocks)
    }

    /// Prefix bytes of one (slot, head) sealed plane covering positions `< rows`.
    pub fn sealed_prefix_bytes(&self, rows: usize) -> usize {
        self.sealed_blocks_for(rows) * self.nsub * self.blk_bytes
    }

    /// Prefix bytes of one slot's QSA plane covering positions `< rows`.
    pub fn qsa_prefix_bytes(&self, rows: usize) -> usize {
        let ratio = self.qsa_ratio.max(1);
        rows.min(self.cap).div_ceil(ratio).min(self.cap / ratio) * self.qsa_row_bytes
    }

    /// Bytes of one slot's whole QSA plane.
    pub fn qsa_slot_bytes(&self) -> usize {
        let ratio = self.qsa_ratio.max(1);
        (self.cap / ratio) * self.qsa_row_bytes
    }
}

/// Pooled planes of one row-major state: per layer a K, a V and a QSA plane, laid
/// out `[kv_slots][nkv][stride][row_bytes]` (QSA `[kv_slots][stride/qsa_ratio][qsa_row_bytes]`).
/// No sink, no seal frontier: rows before the resume point are written and immutable.
#[derive(Clone, Debug)]
pub struct RowPoolGeom {
    pub cap: usize,
    pub slots: usize,
    pub nkv: usize,
    /// Bytes per position row, one head (k8v4 at head_dim 256: K 320, V 192; nvfp4: K 144, V 144).
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    /// Bytes per QSA entry (0 = no QSA planes pooled; 256 for BF16 hdx=128, 128 for Q8/FP8).
    pub qsa_row_bytes: usize,
    /// Tokens represented by each QSA entry (`1` for raw-key plane, `ratio` e.g. `4` for pooled plane).
    pub qsa_ratio: usize,
    pub k_bases: Vec<u64>,
    pub v_bases: Vec<u64>,
    pub qsa_bases: Vec<u64>,
}

impl RowPoolGeom {
    fn qsa_slot_bytes(&self) -> usize {
        let ratio = self.qsa_ratio.max(1);
        (self.cap / ratio) * self.qsa_row_bytes
    }
}

/// How a range's filled prefix grows with rows: linear, pooled blocks, or sealed blocks.
#[derive(Clone, Copy, Debug)]
pub enum PrefixKind {
    /// `rows * bytes_per_row`, capped at the range capacity.
    Linear { bytes_per_row: usize },
    /// Pooled QSA block plane: each block covers `ratio` tokens (`div_ceil` for mapping/drop,
    /// `floor` for immutable RO aliasing & write-barrier privatization so partial blocks at
    /// `reuse % ratio != 0` are never aliased read-only).
    Pooled { ratio: usize, block_bytes: usize },
    /// Sealed: blocks of `block_bytes`, at most `usable_blocks`; a fork stops at the
    /// source's seal frontier.
    Sealed { sink_cap: usize, blk_tokens: usize, block_bytes: usize, usable_blocks: usize },
    /// Fixed-size mutable recurrent state slot (e.g. 2 MiB-aligned GDN `s_state` per slot):
    /// mapped in full whenever `rows > 0`, unmapped when deep-evicted (`rows == 0`), and
    /// never read-only aliased (`immutable_prefix_bytes == 0`).
    RecurrentSlot { slot_bytes: usize },
}

impl PrefixKind {
    /// Bytes covering positions `< rows` (uses `div_ceil` for Pooled/Sealed so mapping and copy
    /// tails include any partial block covering `rows - 1`).
    fn prefix_bytes(&self, rows: usize, cap: usize, capacity: usize) -> usize {
        match *self {
            PrefixKind::Linear { bytes_per_row } =>
                rows.min(cap) * bytes_per_row,
            PrefixKind::Pooled { ratio, block_bytes } => {
                let r = ratio.max(1);
                rows.min(cap).div_ceil(r).min(cap / r) * block_bytes
            }
            PrefixKind::Sealed { sink_cap, blk_tokens, block_bytes, usable_blocks } =>
                rows.saturating_sub(sink_cap).div_ceil(blk_tokens)
                    .min(usable_blocks) * block_bytes,
            PrefixKind::RecurrentSlot { slot_bytes } =>
                if rows > 0 { slot_bytes } else { 0 },
        }.min(capacity)
    }

    /// Bytes strictly immutable once positions `< rows` are kept (uses `floor` for Pooled/Sealed so
    /// a partial block at `rows` — which suffix prefill overwrites/reseals — is NEVER aliased
    /// read-only and IS always covered by the write barrier).
    fn immutable_prefix_bytes(&self, rows: usize, cap: usize, capacity: usize) -> usize {
        match *self {
            PrefixKind::Linear { bytes_per_row } =>
                rows.min(cap) * bytes_per_row,
            PrefixKind::Pooled { ratio, block_bytes } => {
                let r = ratio.max(1);
                (rows.min(cap) / r).min(cap / r) * block_bytes
            }
            PrefixKind::Sealed { sink_cap, blk_tokens, block_bytes, usable_blocks } =>
                (rows.saturating_sub(sink_cap) / blk_tokens)
                    .min(usable_blocks) * block_bytes,
            PrefixKind::RecurrentSlot { .. } => 0,
        }.min(capacity)
    }

    fn is_sealed(&self) -> bool { matches!(self, PrefixKind::Sealed { .. }) }
}

/// One positional range: a byte prefix at `offset` in the slot's plane slice.
#[derive(Clone, Copy, Debug)]
pub struct RangeDesc {
    pub offset: usize,
    pub capacity: usize,
    pub prefix: PrefixKind,
    /// Keep up to the resume row (sealed: the 16-aligned boundary below it).
    pub qsa_keep: bool,
}

/// Role of a registered plane, for allocation-side base lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneRole { Sealed, K, V, Qsa, GdnS }

/// One reserved VA plane: `slots` slices of `slot_stride`, holding `ranges`.
#[derive(Clone, Debug)]
pub struct PlaneDesc {
    pub base: u64,
    pub role: PlaneRole,
    pub layer: usize,
    pub slot_stride: usize,
    pub ranges: Vec<RangeDesc>,
}

/// The registry of one state's pooled planes; scheduler and state code go through
/// these methods only.
#[derive(Clone, Debug)]
pub struct PoolGeom {
    pub cap: usize,
    pub slots: usize,
    pub planes: Vec<PlaneDesc>,
    /// SealKV descriptor stride when a sealed plane is registered.
    pub seal_max_blocks: Option<usize>,
}

impl PoolGeom {
    pub fn cap(&self) -> usize { self.cap }

    pub fn plane_base(&self, role: PlaneRole, layer: usize) -> u64 {
        self.planes.iter()
            .find(|p| p.role == role && p.layer == layer)
            .map(|p| p.base).unwrap_or(0)
    }
    pub fn qsa_base(&self, ord: usize) -> u64 { self.plane_base(PlaneRole::Qsa, ord) }

    /// Register a 2 MiB-page-aligned per-slot GDN `s_state` plane for full-model layer `layer`.
    pub fn push_gdn_s_plane(&mut self, layer: usize, base: u64, slot_bytes: usize) {
        if base == 0 || slot_bytes == 0 {
            return;
        }
        self.planes.push(PlaneDesc {
            base,
            role: PlaneRole::GdnS,
            layer,
            slot_stride: slot_bytes,
            ranges: vec![RangeDesc {
                offset: 0,
                capacity: slot_bytes,
                prefix: PrefixKind::RecurrentSlot { slot_bytes },
                qsa_keep: true,
            }],
        });
    }

    fn range_at(&self, plane: &PlaneDesc, range: &RangeDesc, slot: usize) -> u64 {
        plane.base + (slot * plane.slot_stride + range.offset) as u64
    }

    /// Virtual `(at, len)` ranges across all pooled `PlaneRole::GdnS` planes for state slot `slot`
    /// (supports auxiliary `--prefix-cache` prompt/ring checkpoint slots `slot >= self.slots`).
    pub fn gdn_s_slot_ranges(&self, slot: usize) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 || plane.role != PlaneRole::GdnS {
                continue;
            }
            for range in &plane.ranges {
                if range.capacity > 0 {
                    out.push((self.range_at(plane, range, slot), range.capacity));
                }
            }
        }
        out
    }

    pub fn slot_ranges(&self, slot: usize, rows: usize) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let len = range.prefix.prefix_bytes(rows, self.cap, range.capacity);
                if len > 0 {
                    out.push((self.range_at(plane, range, slot), len));
                }
            }
        }
        out
    }

    /// Ranges past `keep_rows` safe to drop during truncation (uses `prefix_bytes` so a
    /// partial block covering `keep_rows` is retained).
    pub fn slot_drop_ranges(&self, slot: usize, keep_rows: usize) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let keep = range.prefix.prefix_bytes(keep_rows, self.cap, range.capacity);
                if keep < range.capacity {
                    out.push((self.range_at(plane, range, slot) + keep as u64,
                              range.capacity - keep));
                }
            }
        }
        out
    }

    /// Ranges a resuming lane writes: from the immutable kept prefix, straddling page included.
    /// For Sealed planes, uses `immutable_prefix_bytes` (floor) so any partial 16-token block
    /// that suffix prefill may reseal is covered by the write barrier.
    pub fn slot_write_ranges_past(
        &self, slot: usize, sealed_keep_rows: usize, qsa_keep_rows: usize,
    ) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let keep_rows = if range.qsa_keep { qsa_keep_rows } else { sealed_keep_rows };
                let keep = range.prefix.immutable_prefix_bytes(keep_rows, self.cap, range.capacity);
                if keep < range.capacity {
                    out.push((self.range_at(plane, range, slot) + keep as u64,
                              range.capacity - keep));
                }
            }
        }
        out
    }

    /// Alias the completely filled IMMUTABLE pages of `[0, reuse)`, copy each range's partial
    /// tail privately (including any partial sealed block at `reuse` that `sealkv_rewind_slot`
    /// unpacks into the tail ring and suffix prefill later reseals). Sealed stops at `seal_end`;
    /// an unaligned range copies whole.
    pub fn alias_plan(&self, src: usize, dst: usize, reuse: usize, seal_end: usize) -> AliasPlan {
        let mut ranges = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let filled_rows = if range.prefix.is_sealed() {
                    seal_end.min(reuse)
                } else {
                    reuse
                };
                let filled = range.prefix.prefix_bytes(filled_rows, self.cap, range.capacity);
                if filled == 0 { continue; }
                let immutable = range.prefix.immutable_prefix_bytes(filled_rows, self.cap, range.capacity);
                let src_at = self.range_at(plane, range, src);
                let dst_at = self.range_at(plane, range, dst);
                let shared_len = if src_at.is_multiple_of(KV_POOL_PAGE as u64)
                    && dst_at.is_multiple_of(KV_POOL_PAGE as u64)
                {
                    immutable / KV_POOL_PAGE * KV_POOL_PAGE
                } else {
                    0
                };
                ranges.push(AliasRange {
                    src_at, dst_at, shared_len, copy_len: filled - shared_len,
                });
            }
        }
        AliasPlan { ranges }
    }

    pub fn slot_pages(&self, slot: usize, rows: usize) -> usize {
        union_pages(&self.slot_ranges(slot, rows))
    }

    pub fn floor_pages(&self) -> usize {
        let rows = floor_extent(self.cap);
        (0..self.slots).map(|s| self.slot_pages(s, rows)).sum()
    }

    /// Whether a single `rows`-token lane fits inside `pool_pages` once every other idle lane
    /// is deep-evicted down to `0` mapped rows.
    pub fn fits_alone(&self, rows: usize, pool_pages: usize) -> bool {
        if rows > self.cap || self.slots == 0 {
            return false;
        }
        self.slot_pages(0, extent_rows(rows, self.cap)) <= pool_pages
    }
}

impl SealPoolGeom {
    /// Register the sealed + QSA planes in the generic registry.
    pub fn pool_geom(&self) -> PoolGeom {
        let head_stride = self.head_stride_bytes();
        let mut planes = Vec::new();
        for (li, &base) in self.sealed_bases.iter().enumerate() {
            planes.push(PlaneDesc {
                base, role: PlaneRole::Sealed, layer: li,
                slot_stride: self.nkv * head_stride,
                ranges: (0..self.nkv).map(|h| RangeDesc {
                    offset: h * head_stride,
                    capacity: head_stride,
                    prefix: PrefixKind::Sealed {
                        sink_cap: self.sink_cap,
                        blk_tokens: self.blk_tokens,
                        block_bytes: self.nsub * self.blk_bytes,
                        usable_blocks: self.usable_blocks,
                    },
                    qsa_keep: false,
                }).collect(),
            });
            let qbase = self.qsa_bases.get(li).copied().unwrap_or(0);
            if qbase != 0 && self.qsa_row_bytes > 0 {
                let ratio = self.qsa_ratio.max(1);
                let prefix = if ratio == 1 {
                    PrefixKind::Linear { bytes_per_row: self.qsa_row_bytes }
                } else {
                    PrefixKind::Pooled { ratio, block_bytes: self.qsa_row_bytes }
                };
                planes.push(PlaneDesc {
                    base: qbase, role: PlaneRole::Qsa, layer: li,
                    slot_stride: self.qsa_slot_bytes(),
                    ranges: vec![RangeDesc {
                        offset: 0,
                        capacity: self.qsa_slot_bytes(),
                        prefix,
                        qsa_keep: true,
                    }],
                });
            }
        }
        PoolGeom { cap: self.cap, slots: self.slots, planes,
                   seal_max_blocks: Some(self.max_blocks) }
    }
}

impl RowPoolGeom {
    /// Register the K + V + QSA planes (row bytes are the only per-dtype difference).
    pub fn pool_geom(&self) -> PoolGeom {
        let mut planes = Vec::new();
        for (li, (&kb, &vb)) in self.k_bases.iter().zip(self.v_bases.iter()).enumerate() {
            for (base, role, row_bytes) in
                [(kb, PlaneRole::K, self.k_row_bytes), (vb, PlaneRole::V, self.v_row_bytes)]
            {
                let head_stride = self.cap * row_bytes;
                planes.push(PlaneDesc {
                    base, role, layer: li,
                    slot_stride: self.nkv * head_stride,
                    ranges: (0..self.nkv).map(|h| RangeDesc {
                        offset: h * head_stride,
                        capacity: head_stride,
                        prefix: PrefixKind::Linear { bytes_per_row: row_bytes },
                        qsa_keep: true,
                    }).collect(),
                });
            }
            let qbase = self.qsa_bases.get(li).copied().unwrap_or(0);
            if qbase != 0 && self.qsa_row_bytes > 0 {
                let ratio = self.qsa_ratio.max(1);
                let prefix = if ratio == 1 {
                    PrefixKind::Linear { bytes_per_row: self.qsa_row_bytes }
                } else {
                    PrefixKind::Pooled { ratio, block_bytes: self.qsa_row_bytes }
                };
                planes.push(PlaneDesc {
                    base: qbase, role: PlaneRole::Qsa, layer: li,
                    slot_stride: self.qsa_slot_bytes(),
                    ranges: vec![RangeDesc {
                        offset: 0,
                        capacity: self.qsa_slot_bytes(),
                        prefix,
                        qsa_keep: true,
                    }],
                });
            }
        }
        PoolGeom { cap: self.cap, slots: self.slots, planes, seal_max_blocks: None }
    }
}

/// Exact count of distinct `KV_POOL_PAGE` pages touched by `ranges` (VA, len).
pub fn union_pages(ranges: &[(u64, usize)]) -> usize {
    let mut iv: Vec<(u64, u64)> = ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(at, len)| (at / KV_POOL_PAGE as u64, (at + len as u64).div_ceil(KV_POOL_PAGE as u64)))
        .collect();
    iv.sort_unstable();
    let mut total = 0u64;
    let mut cur: Option<(u64, u64)> = None;
    for (a, b) in iv {
        match cur {
            Some((ca, cb)) if a <= cb => cur = Some((ca, cb.max(b))),
            Some((ca, cb)) => {
                total += cb - ca;
                cur = Some((a, b));
            }
            None => cur = Some((a, b)),
        }
    }
    if let Some((ca, cb)) = cur {
        total += cb - ca;
    }
    total as usize
}

/// Idle-lane eviction order: mapped past the floor, smallest extent first, keeping the
/// largest idle lane (the long conversation goes last).
pub fn victim_order(mapped_rows: &[usize], keep: &[bool], floor_rows: usize) -> Vec<usize> {
    let mut idle: Vec<(usize, usize)> = mapped_rows
        .iter()
        .enumerate()
        .filter(|&(s, &rows)| rows > floor_rows && !keep.get(s).copied().unwrap_or(true))
        .map(|(s, &rows)| (rows, s))
        .collect();
    idle.sort_unstable();
    if idle.len() > 1 {
        idle.pop();
    }
    idle.into_iter().map(|(_, s)| s).collect()
}

/// Deep idle-lane eviction order (Phase 2, after Phase 1 found no idle slot past floor):
/// any idle slot still holding mapped pages (`rows > 0`), smallest extent first, allowing
/// full unmap to `0` rows so a single long prompt can claim up to the entire pool.
pub fn deep_victim_order(mapped_rows: &[usize], keep: &[bool]) -> Vec<usize> {
    let mut idle: Vec<(usize, usize)> = mapped_rows
        .iter()
        .enumerate()
        .filter(|&(s, &rows)| rows > 0 && !keep.get(s).copied().unwrap_or(true))
        .map(|(s, &rows)| (rows, s))
        .collect();
    idle.sort_unstable();
    idle.into_iter().map(|(_, s)| s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B geometry at a 1M stride: 10 full-attention layers, 2 KV heads,
    /// head_dim 256 (nsub 2), SealKV k4v2 blocks, QSA indexer head dim 128 (BF16 = 256 B/row).
    fn qwen4_geom(slots: usize, cap: usize) -> SealPoolGeom {
        let layers = 10;
        SealPoolGeom {
            cap,
            slots,
            nkv: 2,
            nsub: 2,
            blk_bytes: 1888,
            max_blocks: page_aligned_stride_blocks((cap - 128).div_ceil(16), 2, 1888),
            usable_blocks: (cap - 128).div_ceil(16),
            sink_cap: 128,
            blk_tokens: 16,
            qsa_row_bytes: 256,
            qsa_ratio: 1,
            sealed_bases: (0..layers).map(|i| 0x1_0000_0000 + (i as u64) * 0x4000_0000).collect(),
            qsa_bases: (0..layers).map(|i| 0x2_0000_0000 + (i as u64) * 0x4000_0000).collect(),
        }
    }

    #[test]
    fn extent_grid_and_cap() {
        assert_eq!(extent_rows(0, 1 << 20), 4096);
        assert_eq!(extent_rows(4096, 1 << 20), 8192);
        assert_eq!(floor_extent(1 << 20), 8192);
        assert_eq!(extent_rows(100_000, 1 << 20), 102_400);
        assert_eq!(extent_rows(1 << 20, 1 << 20), 1 << 20);
        assert_eq!(floor_extent(4096), 4096);
    }

    #[test]
    fn sealed_prefix_boundaries() {
        let g = qwen4_geom(8, 1 << 20);
        assert_eq!(g.sealed_blocks_for(0), 0);
        assert_eq!(g.sealed_blocks_for(128), 0);
        assert_eq!(g.sealed_blocks_for(129), 1);
        assert_eq!(g.sealed_blocks_for(144), 1);
        assert_eq!(g.sealed_blocks_for(145), 2);
        assert_eq!(g.sealed_blocks_for(1 << 20), g.usable_blocks);
        assert_eq!(g.sealed_prefix_bytes(1 << 20), g.usable_blocks * g.nsub * g.blk_bytes);
        assert_eq!(g.head_stride_bytes() % KV_POOL_PAGE, 0);
        assert!(g.max_blocks >= g.usable_blocks);
        let mut g2 = g.clone();
        g2.blk_bytes = 1376;
        assert_eq!(g2.sealed_prefix_bytes(8192), g.sealed_prefix_bytes(8192) * 1376 / 1888);
    }

    #[test]
    fn slot_ranges_shape_and_offsets() {
        let g = qwen4_geom(8, 1 << 20);
        let rows = 100_000;
        let r = g.pool_geom().slot_ranges(3, rows);
        assert_eq!(r.len(), 10 * (2 + 1));
        let head_stride = g.head_stride_bytes();
        assert_eq!(r[0].0, g.sealed_bases[0] + (3 * 2 * head_stride) as u64);
        assert_eq!(r[0].1, g.sealed_prefix_bytes(rows));
        assert_eq!(r[1].0, r[0].0 + head_stride as u64);
        assert_eq!(r[2].0, g.qsa_bases[0] + (3 * g.qsa_slot_bytes()) as u64);
        assert_eq!(r[2].1, rows * 256);
        let mut gq = g.clone();
        gq.qsa_bases = vec![0; 10];
        assert_eq!(gq.pool_geom().slot_ranges(0, rows).len(), 20);
        let r0 = g.pool_geom().slot_ranges(0, 128);
        assert_eq!(r0.len(), 10);
        assert!(r0.iter().all(|&(_, len)| len == 128 * 256));
    }

    #[test]
    fn drop_ranges_complement_prefix() {
        let g = qwen4_geom(8, 1 << 20);
        let keep = floor_extent(g.cap);
        let pre = g.pool_geom().slot_ranges(1, keep);
        let drop = g.pool_geom().slot_drop_ranges(1, keep);
        assert_eq!(pre.len(), drop.len());
        for ((pa, pl), (da, dl)) in pre.iter().zip(drop.iter()) {
            assert_eq!(pa + *pl as u64, *da);
            let _ = dl;
        }
        let full_drop = g.pool_geom().slot_drop_ranges(0, g.cap);
        assert_eq!(full_drop.len(), 20);
        assert!(full_drop.iter().all(|&(_, len)| len == g.head_stride_bytes() - g.sealed_prefix_bytes(g.cap)));
    }

    #[test]
    fn page_aligned_row_step_matches_row_sizes() {
        assert_eq!(page_aligned_row_step(144), 131_072);
        assert_eq!(page_aligned_row_step(320), 32_768);
        assert_eq!(page_aligned_row_step(192), 32_768);
        assert_eq!(page_aligned_row_step(128), 16_384);
        assert_eq!(page_aligned_row_step(256), 8_192);
        assert_eq!(page_aligned_row_step(KV_POOL_PAGE), 1);
        for (row, step) in [(144, 131_072), (320, 32_768), (128, 16_384)] {
            assert_eq!((step * row) % KV_POOL_PAGE, 0);
            assert_ne!((step - 1) * row % KV_POOL_PAGE, 0);
        }
        assert_ne!(32_768 % page_aligned_row_step(144), 0);
        for cap in [131_072, 262_144, 524_288, 1_048_576] {
            assert_eq!(cap % page_aligned_row_step(144), 0);
        }
    }

    #[test]
    fn union_pages_exact() {
        let p = KV_POOL_PAGE as u64;
        assert_eq!(union_pages(&[]), 0);
        assert_eq!(union_pages(&[(0, 1)]), 1);
        assert_eq!(union_pages(&[(0, KV_POOL_PAGE)]), 1);
        assert_eq!(union_pages(&[(0, KV_POOL_PAGE + 1)]), 2);
        assert_eq!(union_pages(&[(0, 100), (100, 100)]), 1);
        assert_eq!(union_pages(&[(0, 100), (p, 100)]), 2);
        assert_eq!(union_pages(&[(p - 50, 100)]), 2);
    }

    #[test]
    fn pool_sizing_qwen4_1m() {
        let g = qwen4_geom(8, 1 << 20);
        let one_m = g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap)) * KV_POOL_PAGE;
        assert!(one_m > 5 << 30 && one_m < 8 << 30, "one 1M lane = {one_m} B");
        let floors = g.pool_geom().floor_pages() * KV_POOL_PAGE;
        assert!(floors < 1 << 30, "8 floors = {floors} B");
        let pool32 = (32usize << 30) / KV_POOL_PAGE;
        assert!(g.pool_geom().fits_alone(1 << 20, pool32));
        assert!(!g.pool_geom().fits_alone(1 << 20, (4usize << 30) / KV_POOL_PAGE));
        assert!(!g.pool_geom().fits_alone((1 << 20) + 1, pool32));
        let lane = g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap));
        assert!(3 * lane <= pool32 && 8 * lane > pool32);
    }

    #[test]
    fn alias_plan_shares_only_completely_filled_immutable_pages() {
        let g = qwen4_geom(8, 1 << 20);
        let plan = g.pool_geom().alias_plan(0, 1, 100_000, 200_000);
        assert_eq!(plan.ranges.len(), 30);
        for r in &plan.ranges {
            assert_eq!(r.shared_len % KV_POOL_PAGE, 0);
            assert!(r.copy_len <= KV_POOL_PAGE, "only the partial tail (+ at most 1 partial block) is copied");
            assert_eq!(r.src_at % KV_POOL_PAGE as u64, r.dst_at % KV_POOL_PAGE as u64);
        }
        let sealed = &plan.ranges[0];
        assert_eq!(sealed.shared_len, 11 * KV_POOL_PAGE);
        assert_eq!(sealed.shared_len + sealed.copy_len, g.sealed_prefix_bytes(100_000));
        let qsa = &plan.ranges[2];
        assert_eq!(qsa.shared_len, 12 * KV_POOL_PAGE);
        assert_eq!(qsa.shared_len + qsa.copy_len, 100_000 * 256);
        assert_eq!(plan.shared_pages(), 10 * (2 * 11 + 12));

        // P0-4 regression: non-16-aligned reuse where the partial block finishes a 2 MiB page!
        // Choose block_bytes = 2048 so 1024 blocks == 1 exact 2 MiB page.
        // At reuse = 128 + 1023 * 16 + 5 (inside block 1023, the 1024th block):
        // div_ceil = 1024 blocks = 2 MiB (exact page), floor = 1023 blocks = 2 MiB - 2048.
        // Block 1023 will be resealed by suffix prefill, so shared_len MUST be 0 (not 2 MiB!)
        // and copy_len MUST be 2 MiB (copied privately for rewind + reseal).
        let mut g_edge = qwen4_geom(8, 1 << 20);
        g_edge.blk_bytes = 1024; // nsub=2 -> block_bytes=2048
        g_edge.max_blocks = page_aligned_stride_blocks(g_edge.usable_blocks, 2, 1024);
        let edge_reuse = 128 + 1023 * 16 + 5;
        let edge_plan = g_edge.pool_geom().alias_plan(0, 1, edge_reuse, edge_reuse + 1024);
        assert_eq!(edge_plan.ranges[0].shared_len, 0,
            "partial sealed block finishing a 2 MiB page must NEVER be aliased RO");
        assert_eq!(edge_plan.ranges[0].copy_len, KV_POOL_PAGE,
            "partial sealed block must still be copied privately for sealkv_rewind_slot");

        // Source sealed only to 50K: sealed stops at seal frontier, QSA still shares.
        let lagging = g.pool_geom().alias_plan(0, 1, 100_000, 50_000);
        assert_eq!(lagging.ranges[0].shared_len + lagging.ranges[0].copy_len,
                   g.sealed_prefix_bytes(50_000));
        assert_eq!(lagging.ranges[2].shared_len, 12 * KV_POOL_PAGE);

        // Short fork: no completely filled page yet, everything is the copy tail.
        let short = g.pool_geom().alias_plan(0, 1, 4096, 8192);
        assert_eq!(short.shared_pages(), 0);
        assert!(short.copy_bytes() > 0);
    }

    #[test]
    fn alias_plan_copies_unaligned_qsa_stride() {
        let g = qwen4_geom(8, 100_000);
        let plan = g.pool_geom().alias_plan(0, 1, 50_000, 90_000);
        assert!(plan.ranges[0].shared_len > 0, "sealed ranges stay page-aligned");
        assert_eq!(plan.ranges[2].shared_len, 0);
        assert_eq!(plan.ranges[2].copy_len, 50_000 * 256);
    }

    #[test]
    fn alias_plan_copies_same_nonzero_phase_qsa() {
        let g = qwen4_geom(8, 12_288);
        let plan = g.pool_geom().alias_plan(1, 3, 8192, 8192);
        assert_eq!(plan.ranges[2].shared_len, 0);
        assert_eq!(plan.ranges[2].copy_len, 8192 * 256);
    }

    #[test]
    fn write_ranges_past_include_straddling_page_and_partial_sealed_block() {
        let g = qwen4_geom(8, 1 << 20);
        let keep = 32_768;
        let write = g.pool_geom().slot_write_ranges_past(1, keep, keep);
        assert_eq!(write.len(), 30);
        let expect = g.sealed_bases[0] + (2 * g.head_stride_bytes() + g.sealed_prefix_bytes(keep)) as u64;
        assert_eq!(write[0].0, expect);
        assert!(write[0].0 % KV_POOL_PAGE as u64 != 0);

        // Non-16-aligned sealed_keep must floor to the start of the partial block!
        let write_unaligned = g.pool_geom().slot_write_ranges_past(1, keep + 5, keep + 5);
        assert_eq!(write_unaligned[0].0, expect,
            "sealed write range must start at floor(keep), covering the partial block");
    }

    fn k8v4_geom(slots: usize, cap: usize) -> RowPoolGeom {
        let layers = 10;
        RowPoolGeom {
            cap,
            slots,
            nkv: 2,
            k_row_bytes: 320,
            v_row_bytes: 192,
            qsa_row_bytes: 256,
            qsa_ratio: 1,
            k_bases: (0..layers).map(|i| 0x1_0000_0000 + (i as u64) * 0x4_0000_0000).collect(),
            v_bases: (0..layers).map(|i| 0x3_0000_0000 + (i as u64) * 0x4_0000_0000).collect(),
            qsa_bases: (0..layers).map(|i| 0x2_0000_0000 + (i as u64) * 0x4_0000_0000).collect(),
        }
    }

    #[test]
    fn row_ranges_and_sizing_k8v4() {
        let g = k8v4_geom(8, 1 << 20);
        let r = g.pool_geom().slot_ranges(3, 100_000);
        assert_eq!(r.len(), 10 * (2 * 2 + 1));
        assert_eq!(r[0], (g.k_bases[0] + (3 * 2 * (1 << 20) * 320) as u64, 100_000 * 320));
        assert_eq!(r[2].1, 100_000 * 192);
        assert_eq!(r[4].1, 100_000 * 256);
        let lane_1m = g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap)) * KV_POOL_PAGE;
        assert_eq!(lane_1m, (1 << 20) * 12_800);
        let pool32 = 32_000_000_000usize / KV_POOL_PAGE;
        assert!(g.pool_geom().fits_alone(1 << 20, pool32));
        assert!(2 * g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap)) <= pool32);
        let keep = floor_extent(g.cap);
        let pre = g.pool_geom().slot_ranges(1, keep);
        let drop = g.pool_geom().slot_drop_ranges(1, keep);
        assert_eq!(pre.len(), drop.len());
        for ((pa, pl), (da, _)) in pre.iter().zip(drop.iter()) {
            assert_eq!(pa + *pl as u64, *da);
        }
    }

    #[test]
    fn row_alias_plan_k8v4() {
        let g = k8v4_geom(8, 1 << 20);
        let plan = g.pool_geom().alias_plan(0, 1, 25_000, 0);
        assert_eq!(plan.ranges.len(), 50);
        assert_eq!(plan.ranges[0].shared_len, 3 * KV_POOL_PAGE);
        assert_eq!(plan.ranges[0].shared_len + plan.ranges[0].copy_len, 25_000 * 320);
        assert_eq!(plan.ranges[2].shared_len, 2 * KV_POOL_PAGE);
        assert_eq!(plan.ranges[2].shared_len + plan.ranges[2].copy_len, 25_000 * 192);
        assert_eq!(plan.ranges[4].shared_len, 3 * KV_POOL_PAGE);
        assert!(plan.copy_bytes() <= 50 * KV_POOL_PAGE);
        let g2 = k8v4_geom(8, 100_000);
        let plan2 = g2.pool_geom().alias_plan(0, 1, 50_000, 0);
        assert_eq!(plan2.ranges[0].shared_len, 0);
        assert_eq!(plan2.ranges[0].copy_len, 50_000 * 320);
    }

    #[test]
    fn row_ranges_and_alias_plan_nvfp4_with_fp8_qsa() {
        // #76 + #77 bridge: NVFP4 uses 144 B K/V rows AND 128 B FP8 QSA rows!
        let mut g = k8v4_geom(8, 262_144);
        g.k_row_bytes = 144;
        g.v_row_bytes = 144;
        g.qsa_row_bytes = 128;
        let pool = g.pool_geom();
        // 262144 is a multiple of 131072 (144 B step) AND 16384 (128 B step) -> full aliasing!
        let r = pool.slot_ranges(2, 100_000);
        assert_eq!(r[0].1, 100_000 * 144);
        assert_eq!(r[2].1, 100_000 * 144);
        assert_eq!(r[4].0, g.qsa_bases[0] + (2 * 262_144 * 128) as u64);
        assert_eq!(r[4].1, 100_000 * 128);
        let plan = pool.alias_plan(0, 1, 100_000, 0);
        assert_eq!(plan.ranges[0].shared_len, (100_000 * 144 / KV_POOL_PAGE) * KV_POOL_PAGE);
        assert_eq!(plan.ranges[4].shared_len, (100_000 * 128 / KV_POOL_PAGE) * KV_POOL_PAGE);
        assert_eq!(plan.ranges[4].shared_len + plan.ranges[4].copy_len, 100_000 * 128);

        // At cap = 32768, 144 B K/V is unaligned (copies whole) while 128 B FP8 QSA IS aligned (aliases)!
        let mut g32 = g.clone();
        g32.cap = 32_768;
        let plan32 = g32.pool_geom().alias_plan(0, 1, 20_000, 0);
        assert_eq!(plan32.ranges[0].shared_len, 0);
        assert_eq!(plan32.ranges[0].copy_len, 20_000 * 144);
        assert_eq!(plan32.ranges[4].shared_len, KV_POOL_PAGE); // 20000 * 128 = 2.56M -> 1 full 2MiB page!
    }

    #[test]
    fn dtype_matrix_all_row_major_formats_register() {
        for (name, k_row, v_row, qsa_row) in [
            ("bf16", 512, 512, 256), ("q4", 192, 192, 256), ("k8v4", 320, 192, 256),
            ("k8v8", 320, 320, 256), ("nvfp4", 144, 144, 128), ("tq", 52, 52, 256), ("tq-b3", 68, 68, 256),
        ] {
            let mut g = k8v4_geom(8, 1 << 20);
            g.k_row_bytes = k_row;
            g.v_row_bytes = v_row;
            g.qsa_row_bytes = qsa_row;
            let pool = g.pool_geom();
            let r = pool.slot_ranges(0, 100_000);
            assert_eq!(r.len(), 50, "{name}");
            assert_eq!(r[0].1, 100_000 * k_row, "{name} K prefix");
            assert_eq!(r[2].1, 100_000 * v_row, "{name} V prefix");
            assert_eq!(r[4].1, 100_000 * qsa_row, "{name} QSA prefix");
            let plan = pool.alias_plan(0, 1, 100_000, 0);
            assert_eq!(plan.ranges.len(), 50, "{name}");
            for range in &plan.ranges {
                assert_eq!(range.shared_len % KV_POOL_PAGE, 0, "{name}");
                assert!(range.copy_len < KV_POOL_PAGE, "{name} tail copy");
            }
            assert!(pool.fits_alone(1 << 20, 64_000_000_000 / KV_POOL_PAGE), "{name}");
            let keep = floor_extent(pool.cap);
            let pre = pool.slot_ranges(1, keep);
            let drop = pool.slot_drop_ranges(1, keep);
            assert_eq!(pre.len(), drop.len(), "{name}");
            for ((pa, pl), (da, _)) in pre.iter().zip(drop.iter()) {
                assert_eq!(pa + *pl as u64, *da, "{name}");
            }
        }
        let mut g = qwen4_geom(8, 1 << 20);
        g.blk_bytes = 1376;
        g.max_blocks = page_aligned_stride_blocks(g.usable_blocks, 2, 1376);
        let pool = g.pool_geom();
        assert_eq!(pool.slot_ranges(0, 100_000).len(), 30);
        assert_eq!(pool.alias_plan(0, 1, 100_000, 200_000).ranges.len(), 30);
    }

    #[test]
    fn victim_order_smallest_first_largest_kept() {
        let floor = 8192;
        let mapped = [1 << 20, 65_536, 16_384, 524_288, floor];
        let keep = [true, false, false, false, false];
        assert_eq!(victim_order(&mapped, &keep, floor), vec![2, 1]);
        let keep2 = [true, true, true, false, true];
        assert_eq!(victim_order(&mapped, &keep2, floor), vec![3]);
        assert!(victim_order(&[floor, floor], &[false, false], floor).is_empty());
        assert!(victim_order(&mapped, &[true; 5], floor).is_empty());
        // Phase 2 deep eviction unmaps floor-only idle slots down to 0 rows.
        assert_eq!(deep_victim_order(&[floor, 0, floor, 16_384], &[true, false, false, false]), vec![2, 3]);
        assert!(deep_victim_order(&[0, 0, floor], &[false, false, true]).is_empty());
    }

    #[test]
    fn zero_floor_allows_256k_in_2gb_pool_with_32_slots() {
        let mut g = k8v4_geom(32, 262_144);
        g.k_row_bytes = 144;
        g.v_row_bytes = 144;
        g.qsa_row_bytes = 128;
        let pool = g.pool_geom();
        // 2 GB = 2_000_000_000 B -> 952 pages (1.86 GiB); 256K nvfp4 + fp8-qsa needs 880 pages (1.72 GiB).
        let pool_2gb = 2_000_000_000usize / KV_POOL_PAGE;
        assert!(pool.fits_alone(262_144, pool_2gb), "256K prompt must fit alone in 2 GB pool across 32 slots");
        assert!(pool.fits_alone(196_650, pool_2gb), "192K prompt must fit alone in 2 GB pool across 32 slots");
    }

    #[test]
    fn pooled_qsa_plane_alignment_immutability_and_1m_savings() {
        // BF16 pooled QSA (256 B/block, ratio=4 -> 8192 blocks = 32K tokens per 2 MiB page).
        let mut g = qwen4_geom(32, 1 << 20);
        g.qsa_ratio = 4;
        g.qsa_row_bytes = 256;
        let pool = g.pool_geom();
        // 1M tokens -> 262,144 blocks * 256 B = 64 MiB/layer * 10 = 640 MiB/slot (vs 2.5 GiB raw!).
        assert_eq!(g.qsa_slot_bytes(), 64 << 20);
        // Partial block finishing an exact 2 MiB page: block 8191 spans [32764..32768).
        // At reuse = 32765 (inside block 8191): div_ceil = 8192 blocks = 2 MiB, floor = 8191 blocks.
        // Block 8191 is NOT immutable (suffix prefill will finish it!), so shared_len MUST be 0!
        let edge = pool.alias_plan(0, 1, 32_765, 65_536);
        assert_eq!(edge.ranges[2].shared_len, 0,
            "partial pooled QSA block finishing a 2 MiB page must NEVER be aliased RO");
        assert_eq!(edge.ranges[2].copy_len, KV_POOL_PAGE);
        // At reuse = 32768 (block 8191 completed!): shared_len MUST be exact 2 MiB!
        let exact = pool.alias_plan(0, 1, 32_768, 65_536);
        assert_eq!(exact.ranges[2].shared_len, KV_POOL_PAGE);
        assert_eq!(exact.ranges[2].copy_len, 0);
        // Write barrier at reuse = 32765 starts at floor(32765/4)*256 = 8191*256 (covers block 8191!).
        let wr = pool.slot_write_ranges_past(0, 32_765, 32_765);
        assert_eq!(wr[2].0, g.qsa_bases[0] + (8191 * 256) as u64);

        // Q8 pooled QSA (128 B/block, ratio=4 -> 16384 blocks = 64K tokens per 2 MiB page).
        let mut g8 = k8v4_geom(32, 1 << 20);
        g8.k_row_bytes = 144;
        g8.v_row_bytes = 144;
        g8.qsa_ratio = 4;
        g8.qsa_row_bytes = 128;
        let p8 = g8.pool_geom();
        // 1M slot Q8 pooled QSA = 32 MiB/layer * 10 = 320 MiB/slot; full 1M NVFP4+Q8 lane = 6.08 GiB.
        assert_eq!(g8.qsa_slot_bytes(), 32 << 20);
        let plan8 = p8.alias_plan(0, 1, 131_072, 0);
        assert_eq!(plan8.ranges[4].shared_len, 2 * KV_POOL_PAGE);
        assert_eq!(plan8.ranges[4].copy_len, 0);
    }
}
