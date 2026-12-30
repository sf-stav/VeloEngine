//! `glm53::tp` — Tensor + Expert + 128-aligned Vocabulary parallelism (`TP1 / TP2 / TP3 / TP4 / TP6 / TP8`),
//! Velo-Fabric RDMA transport (`Glm53Xport`), RoCEv2 shard planner (`ship`), and Head/Node
//! lockstep coordinator (`launch`).

pub mod launch;
pub mod shard;
pub mod ship;
pub mod xport;

use crate::glm53::drafter::DrafterBatchInjectItem;
use crate::glm53::model::{BatchRollbackItem, BatchSlotStep};
use serde::{Deserialize, Serialize};
use std::net::TcpStream;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TpOp {
    EnsureSlot {
        slot_idx: usize,
    },
    Reset {
        #[serde(default)]
        slot_idx: usize,
    },
    PrefillChunk {
        #[serde(default)]
        slot_idx: usize,
        tok_ids: Vec<u32>,
        vis_pos_map: Option<Vec<i32>>,
        compute_last_logits: bool,
        want_taps: bool,
        #[serde(default)]
        prime_mtp: bool,
    },
    PrimeMtpBridge {
        #[serde(default)]
        slot_idx: usize,
        tok_id: u32,
    },
    DecodeOrVerify {
        #[serde(default)]
        slot_idx: usize,
        tok_ids: Vec<u32>,
        record_snap: bool,
        use_graph: bool,
        want_taps: bool,
        /// Raw sampled token lockstep audit (`c3234cd4` invariant: recorded BEFORE `think_budget::filter_tok`!).
        prev_raw_tokens: Vec<u32>,
    },
    TreeVerify {
        #[serde(default)]
        slot_idx: usize,
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<i32>,
        anc_masks: Vec<u32>,
        use_graph: bool,
        want_taps: bool,
        prev_raw_tokens: Vec<u32>,
    },
    CommitTreePath {
        #[serde(default)]
        slot_idx: usize,
        verify_start: usize,
        accepted_path: Vec<usize>,
        compact_taps: bool,
    },
    DecodeBatch {
        steps: Vec<BatchSlotStep>,
        want_taps: bool,
    },
    Rollback {
        #[serde(default)]
        slot_idx: usize,
        verify_start: usize,
        verify_m: usize,
        accepted_drafts: usize,
    },
    RollbackBatch {
        items: Vec<BatchRollbackItem>,
    },
    MtpForward {
        #[serde(default)]
        slot_idx: usize,
        pos_start: usize,
        next_tokens: Vec<u32>,
        reuse_last_dsa_sel: bool,
    },
    SchemaMask {
        is_mtp: bool,
        rows: usize,
        row_masks: Vec<Option<Vec<u32>>>,
    },
    GatherTopk {
        is_mtp: bool,
        rows: usize,
    },
    LogSoftmaxStats {
        is_mtp: bool,
        rows: usize,
        probe_ids: Vec<i32>,
    },
    BanTokens {
        is_mtp: bool,
        rows: Vec<i32>,
        tok_ids: Vec<u32>,
    },
    LogSoftmaxStatsTemp {
        is_mtp: bool,
        row_ids: Vec<i32>,
        probe_ids: Vec<i32>,
        inv_temps: Vec<f32>,
    },
    NucleusBins {
        is_mtp: bool,
        row_ids: Vec<i32>,
        gmax: Vec<f32>,
        inv_temps: Vec<f32>,
    },
    NucleusCollect {
        is_mtp: bool,
        row_ids: Vec<i32>,
        thresh: Vec<f32>,
    },
    DrafterInject {
        #[serde(default)]
        slot_idx: usize,
        pos_start: usize,
        #[serde(default)]
        tap_row_off: usize,
        m: usize,
    },
    DrafterInjectBatch {
        items: Vec<DrafterBatchInjectItem>,
    },
    DrafterPropose {
        #[serde(default)]
        slot_idx: usize,
        anchor_token: u32,
        #[serde(default)]
        need_top20: bool,
        #[serde(default)]
        oov_tokens: Vec<u32>,
    },
    SavePrefix {
        #[serde(default)]
        slot_idx: usize,
        key: u64,
        #[serde(default)]
        row_start: usize,
    },
    RestorePrefix {
        #[serde(default)]
        slot_idx: usize,
        key: u64,
        /// `PFXPOOL2` ancestor-to-leaf row slices `(snap_key, lo, hi)` covering `[0..seq_len)`.
        /// Empty implies full standalone restore of `key`.
        #[serde(default)]
        parts: Vec<(u64, usize, usize)>,
    },
    EvictPrefix {
        key: u64,
    },
    /// Collapsed multi-lane rollback + drafter tap inject (`B >= 2` RPC reduction).
    CommitAndInjectBatch {
        rollback_items: Vec<BatchRollbackItem>,
        inject_items: Vec<DrafterBatchInjectItem>,
    },
    /// Offload Tier-1 GPU prefix snapshot to Host-RAM Tier-2 PrefixPool (`HostKvStager`).
    HostOffloadPrefix {
        key: u64,
    },
    /// Evict an entry from Host-RAM Tier-2 PrefixPool.
    HostEvictPrefix {
        key: u64,
    },
    /// Promote an entry from Host-RAM Tier-2 back into Tier-1 GPU `snaps`.
    RestoreHostPrefix {
        key: u64,
    },
    /// Zero-copy `FrontierReplay` live-slot rewind keeping positional MLA KV intact.
    KeepLivePrefix {
        slot_idx: usize,
        seq_len: usize,
    },
    /// Quiet-cluster idle park: sync stream, release L2 pinning, trim UMA/host caches.
    Park,
    /// Shared CUDA VMM KV pool lockstep ops (`--kv-pool lazy|full`).
    VmmBootAgree {
        digest: u64,
    },
    VmmPrepare {
        slot_idx: usize,
        keep: usize,
        want: usize,
        victims: Vec<usize>,
    },
    PrecaptureGraphs {
        slot_idx: usize,
        mtp_on: bool,
        want_taps: bool,
        want_vmm_pages: usize,
    },
    VmmFork {
        src: usize,
        dst: usize,
        reuse: usize,
        want: usize,
        victims: Vec<usize>,
        kda_snap_key: Option<u64>,
    },
    Shutdown,
}

pub struct TpCoordinator {
    pub peers: Vec<TcpStream>,
    broken: bool,
}

impl TpCoordinator {
    pub fn new(mut peers: Vec<TcpStream>) -> Self {
        for s in &mut peers {
            let _ = s.set_nodelay(true);
        }
        Self { peers, broken: false }
    }

    pub fn broadcast(&mut self, op: &TpOp) -> anyhow::Result<()> {
        for (idx, s) in self.peers.iter_mut().enumerate() {
            if let Err(e) = crate::cluster::send_json(s, op) {
                self.broken = true;
                return Err(e.context(format!("TP peer {} control stream broken", idx + 1)));
            }
        }
        Ok(())
    }

    pub fn gather<T: serde::de::DeserializeOwned>(&mut self) -> anyhow::Result<Vec<T>> {
        let mut out = Vec::with_capacity(self.peers.len());
        for (idx, s) in self.peers.iter_mut().enumerate() {
            match crate::cluster::recv_json::<T>(s) {
                Ok(v) => out.push(v),
                Err(e) => {
                    self.broken = true;
                    return Err(e.context(format!("TP peer {} control stream gather broken", idx + 1)));
                }
            }
        }
        Ok(out)
    }

    #[inline]
    pub fn is_broken(&self) -> bool {
        self.broken
    }

    /// Non-blocking TCP `MSG_PEEK` liveness probe across every TP worker control socket.
    /// Detects a dead/re-armed worker (`EOF` or `ECONNRESET`) even while the server is idle,
    /// returning `Some(dead_rank)` on the first failed peer (and latching `self.broken = true`).
    pub fn check_peers_alive(&mut self) -> Option<usize> {
        if self.broken {
            return Some(0);
        }
        let mut buf = [0u8; 1];
        for (idx, s) in self.peers.iter().enumerate() {
            let _ = s.set_nonblocking(true);
            let res = s.peek(&mut buf);
            let _ = s.set_nonblocking(false);
            match res {
                Ok(0) => {
                    self.broken = true;
                    return Some(idx + 1);
                }
                Ok(_) => {}
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.broken = true;
                    return Some(idx + 1);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::TpCoordinator;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn tp_coordinator_detects_idle_peer_eof_and_latches_broken() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer_side = TcpStream::connect(addr).unwrap();
        let (head_side, _) = listener.accept().unwrap();

        let mut coord = TpCoordinator::new(vec![head_side]);
        assert!(!coord.is_broken());
        assert_eq!(coord.check_peers_alive(), None);

        drop(peer_side);
        let mut detected = None;
        for _ in 0..50 {
            if let Some(rk) = coord.check_peers_alive() {
                detected = Some(rk);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(detected, Some(1));
        assert!(coord.is_broken());
    }
}
