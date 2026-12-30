//! `nemochonk::tp` — Tensor + Inner-TP/EP + 128-aligned Vocabulary parallelism (`TP1/2/3/4/6/8`),
//! Velo-Fabric RDMA transport (`NemoChonkXport`), pre-sliced RoCEv2 shard shipper (`ship`), and
//! Head/Node lockstep coordinator (`launch`).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use crate::nemochonk::model::BatchedLaneDesc;
use serde::{Deserialize, Serialize};
use std::net::TcpStream;

/// Per-lane post-verify commit descriptor inside `TpOp::BatchedPostCommit`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchedCommitItem {
    pub slot_idx: usize,
    pub base_lane: usize,
    pub log_row_start: usize,
    pub do_rollback: bool,
    pub pre_pos: usize,
    pub n_keep: usize,
    pub mtp_set_pos: Option<usize>,
    pub mtp_commit_first_cur: Option<i32>,
    pub mtp_commit_extra: Vec<i32>,
    pub mtp_commit_h_off: usize,
    pub save_h_row: usize,
    #[serde(default)]
    pub save_h_done: bool,
}

/// Per-lane compact VP-TopS + SplitMix64 verify parameters (`ST-SAMP-016` / `020` / `011`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpVpLaneIn {
    pub slot_idx: usize,
    pub r0: usize,
    pub rlen: usize,
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub rep_pen: f32,
    pub freq_pen: f32,
    pub pres_pen: f32,
    pub rng_state: u64,
    pub q_dists: Vec<Vec<(u32, f32)>>,
}

/// Lockstep control message broadcast by rank 0 head to peer nodes `1..world`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpFrame {
    pub seq: u64,
    pub op: TpOp,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TpOp {
    EnsureSlot {
        slot_idx: usize,
    },
    Reset {
        slot_idx: usize,
    },
    PrefillChunk {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        /// Length (in `u16` elements) of raw LE BF16 Pixtral vision embeddings streamed directly
        /// after this `TpOp` frame (`vis_emb_raw_len * 2` bytes on wire — avoids 64 MiB JSON limit!).
        #[serde(default)]
        vis_emb_raw_len: usize,
        /// Chunk-local destination token positions for each row of the vision embeddings.
        #[serde(default)]
        vis_chunk_pos: Option<Vec<i32>>,
        compute_last_logits: bool,
        #[serde(default)]
        df2_commit_p0: Option<usize>,
        /// Coalesced `Reset` before prefill (`ST-SERV-004`: saves 1 TCP RPC round-trip on miss).
        #[serde(default)]
        reset_before: bool,
        /// Coalesced `VmmPrepare { keep, want, victims }` before prefill (`ST-SERV-004`).
        #[serde(default)]
        vmm_prepare: Option<(usize, usize, Vec<usize>)>,
    },
    DecodeOrVerify {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        record_journal: bool,
        all_row_logits: bool,
        use_graph: bool,
        #[serde(default)]
        want_taps: bool,
    },
    Rollback {
        slot_idx: usize,
        pre_pos: usize,
        n_accept: usize,
    },
    SaveSlotHFinal {
        slot_idx: usize,
        row_idx: usize,
    },
    MtpStep {
        slot_idx: usize,
        tok_ids_shifted: Vec<i32>,
        /// `0` = `sc.h_final[h_row_off..]`, `1` = `sc.mtp_h`, `2` = `slots[slot_idx].slot_h_final`
        h_src: u8,
        h_row_off: usize,
        compute_last_logits: bool,
        use_graph: bool,
    },
    MtpSetPos {
        slot_idx: usize,
        mtp_seq_len: usize,
    },
    /// Batched single-RPC MTP draft step (`forward_mtp_step_graphed` + `draft_sample_from_rerank`).
    MtpDraftStep {
        slot_idx: usize,
        tok_id: i32,
        h_src: u8,
        use_graph: bool,
        k_top: usize,
        #[serde(default)]
        oov_tokens: Vec<u32>,
    },
    /// Batched single-RPC verify + sample (`forward_trunk_tokens` + GPU verify / `argmax`/`topk64`).
    VerifyAndSample {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        record_journal: bool,
        use_graph: bool,
        pure_greedy: bool,
        k_top: usize,
        #[serde(default)]
        eos_mask: Option<(Vec<u32>, Vec<usize>)>,
        #[serde(default)]
        want_taps: bool,
        #[serde(default)]
        gpu_vp: Option<(TpVpLaneIn, bool)>,
        #[serde(default)]
        cs_argmax: bool,
        #[serde(default)]
        w4_cert: bool,
    },
    /// Batched single-RPC post-verify commit (optional rollback + MTP/DFlash2 commit + save `slot_h_final`).
    PostVerifyCommit {
        slot_idx: usize,
        do_rollback: bool,
        pre_pos: usize,
        n_keep: usize,
        mtp_set_pos: Option<usize>,
        mtp_commit_first_cur: Option<i32>,
        mtp_commit_extra: Vec<i32>,
        mtp_commit_h_off: usize,
        save_h_row: usize,
        use_graph: bool,
        #[serde(default)]
        df2_commit: Option<(usize, usize)>,
        #[serde(default)]
        save_h_done: bool,
        #[serde(default)]
        pen_bump: Vec<u32>,
    },
    /// Clear lazy per-slot penalty histogram on request admit/reset (`ST-SAMP-019`).
    PenHistClear {
        slot_idx: usize,
    },
    /// Batch-bump shard penalty histograms (`ST-SAMP-019`).
    PenHistBump {
        updates: Vec<(usize, Vec<u32>)>,
    },
    SchemaMask {
        row_masks: Vec<Option<Vec<u32>>>,
    },
    /// In-kernel `min_tokens` EOS masking (`ST-SAMP-004`) across local vocab shard.
    MaskEos {
        eos_ids: Vec<u32>,
        rows: Vec<usize>,
    },
    Argmax {
        m: usize,
    },
    Topk64 {
        m: usize,
        k_top: usize,
    },
    LogSoftmaxStats {
        m: usize,
        probe_ids: Vec<u32>,
    },
    SavePrefix {
        slot_idx: usize,
        key: u64,
        row_start: usize,
        #[serde(default)]
        include_h: bool,
        #[serde(default)]
        first_tok: Option<u32>,
    },
    RestorePrefix {
        slot_idx: usize,
        key: u64,
        parts: Vec<(u64, usize, usize)>,
    },
    EvictPrefix {
        key: u64,
    },
    VmmBootAgree {
        digest: u64,
    },
    VmmPrepare {
        slot_idx: usize,
        keep: usize,
        want: usize,
        victims: Vec<usize>,
    },
    VmmFork {
        src: usize,
        dst: usize,
        reuse: usize,
        want: usize,
        victims: Vec<usize>,
        gdp_snap_key: Option<u64>,
    },
    /// Boot-time CUDA Graph precapture (`ST-GRAPH-001`) on `slot_idx`.
    PrecaptureGraphs {
        slot_idx: usize,
        mtp_on: bool,
        #[serde(default)]
        want_taps: bool,
    },
    /// Multi-lane batched MTP draft step (`ST-SPEC-013`).
    BatchedMtpDraft {
        slot_idxs: Vec<usize>,
        tok_ids: Vec<i32>,
        from_slot_h: bool,
        k_top: usize,
        #[serde(default)]
        oov_tokens: Vec<Vec<u32>>,
    },
    /// Multi-depth single-sync GPU batched MTP drafting (`ST-SAMP-013` / `ST-SPEC-055`).
    BatchedMtpDraftGpu {
        slot_idxs: Vec<usize>,
        anchors: Vec<i32>,
        max_d_per_lane: Vec<usize>,
        temps: Vec<f32>,
        top_ps: Vec<f32>,
        min_ps: Vec<f32>,
        top_ks: Vec<usize>,
        rep_pens: Vec<f32>,
        freq_pens: Vec<f32>,
        pres_pens: Vec<f32>,
        rng_states: Vec<u64>,
        conf_stop: f32,
        #[serde(default)]
        oov_tokens: Vec<Vec<u32>>,
    },
    /// Lockstep multi-lane DFlash2 block-diffusion draft step (`1..=32` lanes).
    Df2DraftBatched {
        slot_ids: Vec<usize>,
        anchors: Vec<u32>,
        p0s: Vec<usize>,
        blk_len: usize,
        cap: usize,
        use_full_head: bool,
        #[serde(default)]
        temps: Vec<f32>,
        #[serde(default)]
        top_ps: Vec<f32>,
        #[serde(default)]
        min_ps: Vec<f32>,
        #[serde(default)]
        top_ks: Vec<usize>,
        #[serde(default)]
        carry: Option<crate::nemochonk::dflash2::Df2CarryIn>,
        #[serde(default)]
        oov_tokens: Vec<Vec<u32>>,
    },
    /// Lockstep single-lane Tree-DFlash2 conditional beam/Plackett-Luce draft step.
    Df2DraftTree {
        slot_idx: usize,
        anchor: u32,
        p0: usize,
        blk_len: usize,
        cap: usize,
        n_tot: usize,
        beam: usize,
        use_full_head: bool,
        #[serde(default)]
        temp: f32,
        #[serde(default)]
        top_p: f32,
        #[serde(default)]
        min_p: f32,
        #[serde(default)]
        top_k_sample: usize,
        #[serde(default)]
        carry: Option<crate::nemochonk::dflash2::Df2CarryIn>,
        #[serde(default)]
        oov_tokens: Vec<u32>,
    },
    /// Lockstep single-lane Tree-DFlash2 trunk verify + VP distribution extraction (`TP=1..8`).
    VerifyTreeAndSample {
        slot_idx: usize,
        tok_ids: Vec<i32>,
        parents: Vec<i32>,
        anc_masks: Vec<u32>,
        save_mask: u32,
        use_graph: bool,
        pure_greedy: bool,
        #[serde(default)]
        eos_mask: Option<(Vec<u32>, Vec<usize>)>,
        #[serde(default)]
        want_taps: bool,
        #[serde(default)]
        vp_cfg: Option<(usize, f32, f32, f32, usize, f32, f32, f32, bool)>,
        #[serde(default)]
        w4_cert: bool,
    },
    /// Lockstep single-lane Tree-DFlash2 state commit/rollback + DSA compaction + DFlash2 context commit.
    PostTreeCommit {
        slot_idx: usize,
        pre_pos: usize,
        path_nodes: Vec<usize>,
        use_graph: bool,
        #[serde(default)]
        mtp_commit_first_cur: Option<i32>,
        #[serde(default)]
        mtp_commit_extra: Vec<i32>,
        #[serde(default)]
        df2_commit: bool,
        #[serde(default)]
        pen_bump: Vec<u32>,
    },
    /// Multi-lane continuous batching trunk verify/decode + sample (`ST-SERV-001`/`ST-SPEC-013`).
    BatchedVerifyAndSample {
        lanes: Vec<BatchedLaneDesc>,
        tokens: Vec<i32>,
        record_journal: bool,
        row_masks: Option<Vec<Option<Vec<u32>>>>,
        pure_greedy: bool,
        k_top: usize,
        #[serde(default)]
        eos_mask: Option<(Vec<u32>, Vec<usize>)>,
        #[serde(default)]
        want_taps: bool,
        #[serde(default)]
        gpu_vp: Option<(Vec<TpVpLaneIn>, bool)>,
        #[serde(default)]
        cs_argmax: bool,
        #[serde(default)]
        w4_cert: bool,
    },
    /// Multi-lane post-verify commit (rollback slices + batched MTP/DFlash2 KV sync + `slot_h_final` save).
    BatchedPostCommit {
        items: Vec<BatchedCommitItem>,
        #[serde(default)]
        df2_commits: Vec<(usize, usize, usize, usize)>,
        #[serde(default)]
        pen_bumps: Vec<(usize, Vec<u32>)>,
    },
    EnsureFrontier {
        slot_idx: usize,
    },
    FrontierReplayGdp {
        slot_idx: usize,
        target_pos: usize,
        ext_base_pos: Option<usize>,
    },
    FrontierClamp {
        slot_idx: usize,
        seq_len: usize,
    },
    CopySlotHFinalToScRow {
        slot_idx: usize,
        sc_row: usize,
    },
    BatchedPrefill {
        lanes: Vec<BatchedLaneDesc>,
        tok_ids: Vec<i32>,
        done_lane_indices: Vec<usize>,
    },
    HostOffloadPrefix {
        key: u64,
        vl_digest: u64,
    },
    HostRestoreToGpu {
        key: u64,
    },
    HostEvictPrefix {
        key: u64,
    },
    Park,
    IdleNop,
    Shutdown,
}

pub struct TpCoordinator {
    pub peers: Vec<TcpStream>,
    pub seq_no: u64,
    tx_buf: Vec<u8>,
}

impl TpCoordinator {
    pub fn new(mut peers: Vec<TcpStream>) -> Self {
        for s in &mut peers {
            let _ = s.set_nodelay(true);
        }
        Self {
            peers,
            seq_no: 0,
            tx_buf: Vec::with_capacity(8192),
        }
    }

    pub fn broadcast(&mut self, op: &TpOp) -> anyhow::Result<()> {
        use std::io::Write as _;
        let seq = self.seq_no;
        self.seq_no = self.seq_no.wrapping_add(1);
        self.tx_buf.clear();
        self.tx_buf.extend_from_slice(&[0u8; 4]);
        if !try_encode_fast_tp_frame(seq, op, &mut self.tx_buf) {
            self.tx_buf.truncate(4);
            let frame = TpFrameRef { seq, op };
            serde_json::to_writer(&mut self.tx_buf, &frame)?;
        }
        let body_len = self.tx_buf.len() - 4;
        anyhow::ensure!(body_len <= 64 * 1024 * 1024, "nemochonk TP control frame too large ({body_len} B)");
        let hdr = (body_len as u32).to_be_bytes();
        self.tx_buf[..4].copy_from_slice(&hdr);
        for s in &mut self.peers {
            s.write_all(&self.tx_buf)?;
            s.flush()?;
        }
        Ok(())
    }

    /// Broadcast a control op requiring a 1-byte non-fatal success vote (`1` = ok, `0` = refused)
    /// from every peer rank. Returns `Ok(true)` iff all peers succeeded cleanly.
    pub fn broadcast_agree(&mut self, op: &TpOp) -> anyhow::Result<bool> {
        use std::io::Read as _;
        self.broadcast(op)?;
        let mut all_ok = true;
        for s in &mut self.peers {
            let mut ack = [0u8; 1];
            s.read_exact(&mut ack)?;
            all_ok &= ack[0] != 0;
        }
        Ok(all_ok)
    }

    /// Broadcast a `TpOp` control message followed immediately by raw little-endian `u16` binary
    /// payload bytes on every peer socket (bypasses JSON integer array overhead and 64 MiB cap).
    pub fn broadcast_with_u16_blob(&mut self, op: &TpOp, payload: &[u16]) -> anyhow::Result<()> {
        use std::io::Write as _;
        #[cfg(target_endian = "little")]
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(payload.as_ptr() as *const u8, std::mem::size_of_val(payload))
        };
        #[cfg(not(target_endian = "little"))]
        let owned: Vec<u8> = payload.iter().flat_map(|x| x.to_le_bytes()).collect();
        #[cfg(not(target_endian = "little"))]
        let bytes: &[u8] = &owned;
        self.broadcast(op)?;
        if !bytes.is_empty() {
            for s in &mut self.peers {
                s.write_all(bytes)?;
                s.flush()?;
            }
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct TpFrameRef<'a> {
    seq: u64,
    op: &'a TpOp,
}

const NC_TP_BIN_MAGIC: u8 = 0x01;

#[inline]
fn put_u8(b: &mut Vec<u8>, v: u8) {
    b.push(v);
}
#[inline]
fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_i32(b: &mut Vec<u8>, v: i32) {
    b.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_usize(b: &mut Vec<u8>, v: usize) {
    put_u64(b, v as u64);
}
#[inline]
fn put_i32s(b: &mut Vec<u8>, s: &[i32]) {
    put_u32(b, s.len() as u32);
    for &x in s {
        put_i32(b, x);
    }
}
#[inline]
fn put_usizes(b: &mut Vec<u8>, s: &[usize]) {
    put_u32(b, s.len() as u32);
    for &x in s {
        put_usize(b, x);
    }
}
#[inline]
fn put_u32s(b: &mut Vec<u8>, s: &[u32]) {
    put_u32(b, s.len() as u32);
    for &x in s {
        put_u32(b, x);
    }
}

/// Encode latency-critical per-step `TpOp`s directly into a compact binary frame (`0x01`),
/// eliminating `serde_json` formatting/parsing allocations on the TP control plane (`ST-TP-022`).
fn try_encode_fast_tp_frame(seq: u64, op: &TpOp, out: &mut Vec<u8>) -> bool {
    out.push(NC_TP_BIN_MAGIC);
    put_u64(out, seq);
    match op {
        TpOp::IdleNop => put_u8(out, 1),
        TpOp::Park => put_u8(out, 2),
        TpOp::Shutdown => put_u8(out, 3),
        TpOp::EnsureSlot { slot_idx } => {
            put_u8(out, 4);
            put_usize(out, *slot_idx);
        }
        TpOp::Reset { slot_idx } => {
            put_u8(out, 5);
            put_usize(out, *slot_idx);
        }
        TpOp::PenHistClear { slot_idx } => {
            put_u8(out, 6);
            put_usize(out, *slot_idx);
        }
        TpOp::Argmax { m } => {
            put_u8(out, 7);
            put_usize(out, *m);
        }
        TpOp::Topk64 { m, k_top } => {
            put_u8(out, 8);
            put_usize(out, *m);
            put_usize(out, *k_top);
        }
        TpOp::SaveSlotHFinal { slot_idx, row_idx } => {
            put_u8(out, 9);
            put_usize(out, *slot_idx);
            put_usize(out, *row_idx);
        }
        TpOp::CopySlotHFinalToScRow { slot_idx, sc_row } => {
            put_u8(out, 10);
            put_usize(out, *slot_idx);
            put_usize(out, *sc_row);
        }
        TpOp::MtpSetPos {
            slot_idx,
            mtp_seq_len,
        } => {
            put_u8(out, 11);
            put_usize(out, *slot_idx);
            put_usize(out, *mtp_seq_len);
        }
        TpOp::DecodeOrVerify {
            slot_idx,
            tok_ids,
            record_journal,
            all_row_logits,
            use_graph,
            want_taps,
        } => {
            put_u8(out, 12);
            put_usize(out, *slot_idx);
            put_i32s(out, tok_ids);
            let flags = u8::from(*record_journal)
                | (u8::from(*all_row_logits) << 1)
                | (u8::from(*use_graph) << 2)
                | (u8::from(*want_taps) << 3);
            put_u8(out, flags);
        }
        TpOp::MtpStep {
            slot_idx,
            tok_ids_shifted,
            h_src,
            h_row_off,
            compute_last_logits,
            use_graph,
        } => {
            put_u8(out, 13);
            put_usize(out, *slot_idx);
            put_i32s(out, tok_ids_shifted);
            put_u8(out, *h_src);
            put_usize(out, *h_row_off);
            let flags = u8::from(*compute_last_logits) | (u8::from(*use_graph) << 1);
            put_u8(out, flags);
        }
        TpOp::MtpDraftStep {
            slot_idx,
            tok_id,
            h_src,
            use_graph,
            k_top,
            oov_tokens,
        } => {
            put_u8(out, 14);
            put_usize(out, *slot_idx);
            put_i32(out, *tok_id);
            put_u8(out, *h_src);
            put_u8(out, u8::from(*use_graph));
            put_usize(out, *k_top);
            put_u32s(out, oov_tokens);
        }
        TpOp::BatchedMtpDraft {
            slot_idxs,
            tok_ids,
            from_slot_h,
            k_top,
            oov_tokens,
        } => {
            put_u8(out, 15);
            put_usizes(out, slot_idxs);
            put_i32s(out, tok_ids);
            put_u8(out, u8::from(*from_slot_h));
            put_usize(out, *k_top);
            put_u32(out, oov_tokens.len() as u32);
            for v in oov_tokens {
                put_u32s(out, v);
            }
        }
        TpOp::BatchedPrefill {
            lanes,
            tok_ids,
            done_lane_indices,
        } => {
            put_u8(out, 16);
            put_u32(out, lanes.len() as u32);
            for ln in lanes {
                put_usize(out, ln.slot_idx);
                put_usize(out, ln.row_start);
                put_usize(out, ln.row_len);
            }
            put_i32s(out, tok_ids);
            put_usizes(out, done_lane_indices);
        }
        TpOp::Rollback {
            slot_idx,
            pre_pos,
            n_accept,
        } => {
            put_u8(out, 17);
            put_usize(out, *slot_idx);
            put_usize(out, *pre_pos);
            put_usize(out, *n_accept);
        }
        TpOp::LogSoftmaxStats { m, probe_ids } => {
            put_u8(out, 19);
            put_usize(out, *m);
            put_u32s(out, probe_ids);
        }
        TpOp::EvictPrefix { key } => {
            put_u8(out, 20);
            put_u64(out, *key);
        }
        TpOp::HostEvictPrefix { key } => {
            put_u8(out, 21);
            put_u64(out, *key);
        }
        TpOp::HostRestoreToGpu { key } => {
            put_u8(out, 22);
            put_u64(out, *key);
        }
        TpOp::HostOffloadPrefix { key, vl_digest } => {
            put_u8(out, 23);
            put_u64(out, *key);
            put_u64(out, *vl_digest);
        }
        _ => return false,
    }
    true
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn read_u8(&mut self) -> anyhow::Result<u8> {
        anyhow::ensure!(self.pos < self.buf.len(), "truncated bin TP frame (u8)");
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn read_u32(&mut self) -> anyhow::Result<u32> {
        anyhow::ensure!(self.pos + 4 <= self.buf.len(), "truncated bin TP frame (u32)");
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn read_i32(&mut self) -> anyhow::Result<i32> {
        anyhow::ensure!(self.pos + 4 <= self.buf.len(), "truncated bin TP frame (i32)");
        let v = i32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn read_u64(&mut self) -> anyhow::Result<u64> {
        anyhow::ensure!(self.pos + 8 <= self.buf.len(), "truncated bin TP frame (u64)");
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn read_usize(&mut self) -> anyhow::Result<usize> {
        Ok(self.read_u64()? as usize)
    }
    fn read_i32s(&mut self) -> anyhow::Result<Vec<i32>> {
        let n = self.read_u32()? as usize;
        anyhow::ensure!(self.pos + n * 4 <= self.buf.len(), "truncated bin TP frame (i32s)");
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.read_i32()?);
        }
        Ok(v)
    }
    fn read_usizes(&mut self) -> anyhow::Result<Vec<usize>> {
        let n = self.read_u32()? as usize;
        anyhow::ensure!(self.pos + n * 8 <= self.buf.len(), "truncated bin TP frame (usizes)");
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.read_usize()?);
        }
        Ok(v)
    }
    fn read_u32s(&mut self) -> anyhow::Result<Vec<u32>> {
        let n = self.read_u32()? as usize;
        anyhow::ensure!(self.pos + n * 4 <= self.buf.len(), "truncated bin TP frame (u32s)");
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.read_u32()?);
        }
        Ok(v)
    }
}

/// Decode a compact binary frame (`0x01`) or JSON `TpFrame` from `buf` (`ST-TP-022`).
pub fn decode_tp_frame_slice(buf: &[u8]) -> anyhow::Result<TpFrame> {
    if buf.first() != Some(&NC_TP_BIN_MAGIC) {
        return Ok(serde_json::from_slice(buf)?);
    }
    let mut r = BinReader { buf: &buf[1..], pos: 0 };
    let seq = r.read_u64()?;
    let tag = r.read_u8()?;
    let op = match tag {
        1 => TpOp::IdleNop,
        2 => TpOp::Park,
        3 => TpOp::Shutdown,
        4 => TpOp::EnsureSlot { slot_idx: r.read_usize()? },
        5 => TpOp::Reset { slot_idx: r.read_usize()? },
        6 => TpOp::PenHistClear { slot_idx: r.read_usize()? },
        7 => TpOp::Argmax { m: r.read_usize()? },
        8 => TpOp::Topk64 { m: r.read_usize()?, k_top: r.read_usize()? },
        9 => TpOp::SaveSlotHFinal { slot_idx: r.read_usize()?, row_idx: r.read_usize()? },
        10 => TpOp::CopySlotHFinalToScRow { slot_idx: r.read_usize()?, sc_row: r.read_usize()? },
        11 => TpOp::MtpSetPos { slot_idx: r.read_usize()?, mtp_seq_len: r.read_usize()? },
        12 => {
            let slot_idx = r.read_usize()?;
            let tok_ids = r.read_i32s()?;
            let flags = r.read_u8()?;
            TpOp::DecodeOrVerify {
                slot_idx,
                tok_ids,
                record_journal: (flags & 1) != 0,
                all_row_logits: (flags & 2) != 0,
                use_graph: (flags & 4) != 0,
                want_taps: (flags & 8) != 0,
            }
        }
        13 => {
            let slot_idx = r.read_usize()?;
            let tok_ids_shifted = r.read_i32s()?;
            let h_src = r.read_u8()?;
            let h_row_off = r.read_usize()?;
            let flags = r.read_u8()?;
            TpOp::MtpStep {
                slot_idx,
                tok_ids_shifted,
                h_src,
                h_row_off,
                compute_last_logits: (flags & 1) != 0,
                use_graph: (flags & 2) != 0,
            }
        }
        14 => {
            let slot_idx = r.read_usize()?;
            let tok_id = r.read_i32()?;
            let h_src = r.read_u8()?;
            let use_graph = r.read_u8()? != 0;
            let k_top = r.read_usize()?;
            let oov_tokens = r.read_u32s()?;
            TpOp::MtpDraftStep {
                slot_idx,
                tok_id,
                h_src,
                use_graph,
                k_top,
                oov_tokens,
            }
        }
        15 => {
            let slot_idxs = r.read_usizes()?;
            let tok_ids = r.read_i32s()?;
            let from_slot_h = r.read_u8()? != 0;
            let k_top = r.read_usize()?;
            let n_oov = r.read_u32()? as usize;
            let mut oov_tokens = Vec::with_capacity(n_oov);
            for _ in 0..n_oov {
                oov_tokens.push(r.read_u32s()?);
            }
            TpOp::BatchedMtpDraft {
                slot_idxs,
                tok_ids,
                from_slot_h,
                k_top,
                oov_tokens,
            }
        }
        16 => {
            let nl = r.read_u32()? as usize;
            let mut lanes = Vec::with_capacity(nl);
            for _ in 0..nl {
                lanes.push(BatchedLaneDesc {
                    slot_idx: r.read_usize()?,
                    row_start: r.read_usize()?,
                    row_len: r.read_usize()?,
                });
            }
            let tok_ids = r.read_i32s()?;
            let done_lane_indices = r.read_usizes()?;
            TpOp::BatchedPrefill {
                lanes,
                tok_ids,
                done_lane_indices,
            }
        }
        17 => TpOp::Rollback { slot_idx: r.read_usize()?, pre_pos: r.read_usize()?, n_accept: r.read_usize()? },
        19 => TpOp::LogSoftmaxStats { m: r.read_usize()?, probe_ids: r.read_u32s()? },
        20 => TpOp::EvictPrefix { key: r.read_u64()? },
        21 => TpOp::HostEvictPrefix { key: r.read_u64()? },
        22 => TpOp::HostRestoreToGpu { key: r.read_u64()? },
        23 => TpOp::HostOffloadPrefix { key: r.read_u64()?, vl_digest: r.read_u64()? },
        other => anyhow::bail!("unknown binary TP opcode {other}"),
    };
    anyhow::ensure!(r.pos == r.buf.len(), "trailing bytes in binary TP frame");
    Ok(TpFrame { seq, op })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_tp_frame_binary_and_json_roundtrip() {
        let mut buf = Vec::new();
        let ops = vec![
            TpOp::IdleNop,
            TpOp::Park,
            TpOp::DecodeOrVerify {
                slot_idx: 3,
                tok_ids: vec![11, 22, 33],
                record_journal: true,
                all_row_logits: false,
                use_graph: true,
                want_taps: true,
            },
            TpOp::MtpDraftStep {
                slot_idx: 7,
                tok_id: 99,
                h_src: 2,
                use_graph: true,
                k_top: 256,
                oov_tokens: vec![50001, 50002],
            },
            TpOp::BatchedPrefill {
                lanes: vec![BatchedLaneDesc { slot_idx: 0, row_start: 0, row_len: 128 }],
                tok_ids: vec![1, 2, 3, 4],
                done_lane_indices: vec![0],
            },
        ];
        for (i, op) in ops.iter().enumerate() {
            buf.clear();
            assert!(try_encode_fast_tp_frame(i as u64, op, &mut buf));
            let dec = decode_tp_frame_slice(&buf).unwrap();
            assert_eq!(dec.seq, i as u64);
            assert_eq!(serde_json::to_string(&dec.op).unwrap(), serde_json::to_string(op).unwrap());
        }
    }

    #[test]
    fn broadcast_agree_returns_false_on_any_worker_refusal_and_keeps_seq_lockstep() {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;

        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr1 = l1.local_addr().unwrap();
        let addr2 = l2.local_addr().unwrap();

        let h1 = std::thread::spawn(move || {
            let (mut s, _) = l1.accept().unwrap();
            let mut len_b = [0u8; 4];
            s.read_exact(&mut len_b).unwrap();
            let mut body = vec![0u8; u32::from_be_bytes(len_b) as usize];
            s.read_exact(&mut body).unwrap();
            let f1 = decode_tp_frame_slice(&body).unwrap();
            assert_eq!(f1.seq, 0);
            s.write_all(&[1u8]).unwrap();
            s.flush().unwrap();

            s.read_exact(&mut len_b).unwrap();
            let mut body2 = vec![0u8; u32::from_be_bytes(len_b) as usize];
            s.read_exact(&mut body2).unwrap();
            let f2 = decode_tp_frame_slice(&body2).unwrap();
            assert_eq!(f2.seq, 1);
            assert!(matches!(f2.op, TpOp::EvictPrefix { key: 0xDEAD }));
        });
        let h2 = std::thread::spawn(move || {
            let (mut s, _) = l2.accept().unwrap();
            let mut len_b = [0u8; 4];
            s.read_exact(&mut len_b).unwrap();
            let mut body = vec![0u8; u32::from_be_bytes(len_b) as usize];
            s.read_exact(&mut body).unwrap();
            let f1 = decode_tp_frame_slice(&body).unwrap();
            assert_eq!(f1.seq, 0);
            s.write_all(&[0u8]).unwrap(); // Peer 2 refuses due to tight headroom
            s.flush().unwrap();

            s.read_exact(&mut len_b).unwrap();
            let mut body2 = vec![0u8; u32::from_be_bytes(len_b) as usize];
            s.read_exact(&mut body2).unwrap();
            let f2 = decode_tp_frame_slice(&body2).unwrap();
            assert_eq!(f2.seq, 1);
            assert!(matches!(f2.op, TpOp::EvictPrefix { key: 0xDEAD }));
        });

        let c1 = std::net::TcpStream::connect(addr1).unwrap();
        let c2 = std::net::TcpStream::connect(addr2).unwrap();
        let mut coord = TpCoordinator::new(vec![c1, c2]);
        let agreed = coord
            .broadcast_agree(&TpOp::SavePrefix {
                slot_idx: 0,
                key: 0xDEAD,
                row_start: 192_000,
                include_h: true,
                first_tok: Some(42),
            })
            .unwrap();
        assert!(!agreed, "worker refusal must report agreed=false");
        coord.broadcast(&TpOp::EvictPrefix { key: 0xDEAD }).unwrap();
        h1.join().unwrap();
        h2.join().unwrap();
    }
}
