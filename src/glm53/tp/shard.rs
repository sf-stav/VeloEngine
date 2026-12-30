//! `glm53::tp::shard` — Single-source-of-truth TP + EP + 128-aligned Vocab shard geometry
//! shared across `gpu::weights`, `gpu::stage`, `tp::ship`, and `model`.

use crate::glm53::config::Glm53Config;
use anyhow::{ensure, Result};

#[derive(Clone, Debug)]
pub struct Glm53Shard {
    pub world: usize,
    pub rank: usize,
    /// MLA attention head range `[h0, h1)` out of `num_attention_heads = 64`.
    pub h0: usize,
    pub h1: usize,
    /// KDA linear attention head range `[kda_h0, kda_h1)` out of `linear_num_heads = 64`.
    pub kda_h0: usize,
    pub kda_h1: usize,
    /// Dense MLP intermediate column slice `[dense_i0, dense_i1)` out of `intermediate_size = 12288`.
    pub dense_i0: usize,
    pub dense_i1: usize,
    /// Shared-expert intermediate column slice `[shared_i0, shared_i1)` out of `moe_intermediate_size = 2048`.
    pub shared_i0: usize,
    pub shared_i1: usize,
    /// 128-block-aligned vocabulary slice `[v0, v1)` out of `vocab_size = 154880`.
    pub v0: usize,
    pub v1: usize,
    /// Contiguous EP routed expert range `[e0, e1)` out of `n_routed_experts` (`256` or `288`).
    pub e0: usize,
    pub e1: usize,
}

/// Balanced contiguous partition `[lo, hi)` of `0..total` across `world` ranks
/// (first `total % world` ranks take `total / world + 1`, rest take `total / world`).
#[inline]
pub fn balanced_range(total: usize, world: usize, rank: usize) -> (usize, usize) {
    assert!(world >= 1 && rank < world, "balanced_range: invalid rank {rank} for world {world}");
    let base = total / world;
    let rem = total % world;
    let lo = rank * base + rank.min(rem);
    let hi = lo + base + usize::from(rank < rem);
    (lo, hi)
}

/// Balanced contiguous `align`-block-aligned partition `[lo, hi)` of `0..total` across `world` ranks.
#[inline]
pub fn aligned_balanced_range(total: usize, align: usize, world: usize, rank: usize) -> (usize, usize) {
    assert!(
        align >= 1 && total % align == 0 && world >= 1 && rank < world,
        "aligned_balanced_range: total={total} align={align} world={world} rank={rank}"
    );
    let (b0, b1) = balanced_range(total / align, world, rank);
    (b0 * align, b1 * align)
}

impl Glm53Shard {
    pub fn new(cfg: &Glm53Config, world: usize, rank: usize) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2 | 3 | 4 | 6 | 8),
            "GLM-5.3 supports TP world sizes 1, 2, 3, 4, 6, 8 (got {world})"
        );
        ensure!(rank < world, "rank {rank} >= world {world}");
        ensure!(
            cfg.num_attention_heads >= world,
            "MLA heads {} < world {world}",
            cfg.num_attention_heads
        );
        ensure!(
            cfg.linear_num_heads >= world,
            "KDA heads {} < world {world}",
            cfg.linear_num_heads
        );
        ensure!(
            cfg.intermediate_size % 128 == 0 && (cfg.intermediate_size / 128) >= world,
            "dense intermediate {} cannot be 128-aligned across world {world}",
            cfg.intermediate_size
        );
        ensure!(
            cfg.moe_intermediate_size % 128 == 0 && (cfg.moe_intermediate_size / 128) >= world,
            "shared expert intermediate {} cannot be 128-aligned across world {world}",
            cfg.moe_intermediate_size
        );

        let (h0, h1) = balanced_range(cfg.num_attention_heads, world, rank);
        let (kda_h0, kda_h1) = balanced_range(cfg.linear_num_heads, world, rank);
        let (dense_i0, dense_i1) = aligned_balanced_range(cfg.intermediate_size, 128, world, rank);
        let (shared_i0, shared_i1) = aligned_balanced_range(cfg.moe_intermediate_size, 128, world, rank);
        let (v0, v1) = cfg.vocab_band(world, rank);
        let (e0, e1) = cfg.expert_range(world, rank);

        Ok(Self {
            world,
            rank,
            h0,
            h1,
            kda_h0,
            kda_h1,
            dense_i0,
            dense_i1,
            shared_i0,
            shared_i1,
            v0,
            v1,
            e0,
            e1,
        })
    }

    #[inline]
    pub fn n_heads_local(&self) -> usize {
        self.h1 - self.h0
    }

    #[inline]
    pub fn n_kda_heads_local(&self) -> usize {
        self.kda_h1 - self.kda_h0
    }

    #[inline]
    pub fn kda_channels_local(&self) -> usize {
        self.n_kda_heads_local() * 128
    }

    #[inline]
    pub fn dense_inter_local(&self) -> usize {
        self.dense_i1 - self.dense_i0
    }

    #[inline]
    pub fn shared_inter_local(&self) -> usize {
        self.shared_i1 - self.shared_i0
    }

    #[inline]
    pub fn vocab_local(&self) -> usize {
        self.v1 - self.v0
    }

    #[inline]
    pub fn n_experts_local(&self) -> usize {
        self.e1 - self.e0
    }

    /// Balanced Inner-TP MoE sharding (`ST-MOE-026`): shard EVERY expert's `gate`/`up`/`down` along
    /// `[shared_i0..shared_i1)` across `world` TP ranks so active pairs & bytes read are 1.000x
    /// identical per rank (`0` EP binomial straggler stall). Opt out via `--glm53-exl3-moe-tp ep`.
    pub fn exl3_moe_inner_tp(cfg: &Glm53Config, world: usize) -> bool {
        if world <= 1 || cfg.pack_format.is_tfq5 {
            return false;
        }
        if matches!(
            crate::opts::lookup("glm53-exl3-moe-tp")
                .and_then(crate::opts::get)
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("ep" | "off" | "0" | "false" | "no")
        ) {
            return false;
        }
        cfg.moe_intermediate_size % 128 == 0 && (cfg.moe_intermediate_size / 128) >= world
    }

    /// Unified `(i0, i1, i_local, e0, e1)` MoE shard slice parameters across TFQ5, EXL3, and FP8-B32.
    #[inline]
    pub fn moe_slice_params(&self, cfg: &Glm53Config) -> (usize, usize, usize, usize, usize) {
        if Self::exl3_moe_inner_tp(cfg, self.world) || cfg.pack_format.is_tfq5 {
            (
                self.shared_i0,
                self.shared_i1,
                self.shared_inter_local(),
                0,
                cfg.n_routed_experts,
            )
        } else {
            (
                0,
                cfg.moe_intermediate_size,
                cfg.moe_intermediate_size,
                self.e0,
                self.e1,
            )
        }
    }

    pub fn fingerprint_words(&self) -> [u64; 12] {
        [
            self.world as u64,
            self.rank as u64,
            self.h0 as u64,
            self.h1 as u64,
            self.kda_h0 as u64,
            self.kda_h1 as u64,
            self.dense_i0 as u64,
            self.dense_i1 as u64,
            self.shared_i0 as u64,
            self.shared_i1 as u64,
            self.v0 as u64,
            self.e0 as u64,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_test_cfg(is_flash: bool, is_tfq5: bool) -> Glm53Config {
        let tag = format!(
            "glm53_shard_test_{}_{}_{}",
            std::process::id(),
            u8::from(is_flash),
            u8::from(is_tfq5)
        );
        let dir = std::env::temp_dir().join(tag);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let qcfg = if is_tfq5 {
            r#"{"quant_method":"asym_tfq5_chalice_v1","bits":2.25}"#
        } else {
            r#"{"quant_method":"exl3","bits":4}"#
        };
        let (mtype, n_exp) = if is_flash {
            ("glm5_next", 288usize)
        } else {
            ("glm_moe_dsa", 256usize)
        };
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{
  "model_type": "{mtype}",
  "vocab_size": 154880,
  "hidden_size": 4096,
  "intermediate_size": 12288,
  "moe_intermediate_size": 2048,
  "num_hidden_layers": 4,
  "first_k_dense_replace": 1,
  "num_attention_heads": 64,
  "num_key_value_heads": 64,
  "linear_num_heads": 64,
  "n_routed_experts": {n_exp},
  "num_experts_per_tok": 8,
  "quantization_config": {qcfg}
}}"#
            ),
        )
        .unwrap();
        let cfg = Glm53Config::load(&dir, None).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        cfg
    }

    #[test]
    fn glm53_shard_covers_all_worlds_including_tp3_and_tp6() {
        for is_flash in [true, false] {
            let cfg = load_test_cfg(is_flash, true);
            for world in [1usize, 2, 3, 4, 6, 8] {
                let shards: Vec<Glm53Shard> = (0..world)
                    .map(|r| Glm53Shard::new(&cfg, world, r).unwrap())
                    .collect();

                let mut h_end = 0;
                let mut kda_end = 0;
                let mut di_end = 0;
                let mut si_end = 0;
                let mut v_end = 0;
                let mut e_end = 0;
                for s in &shards {
                    assert_eq!(s.h0, h_end);
                    assert!(s.n_heads_local() > 0);
                    h_end = s.h1;

                    assert_eq!(s.kda_h0, kda_end);
                    assert!(s.n_kda_heads_local() > 0);
                    kda_end = s.kda_h1;

                    assert_eq!(s.dense_i0, di_end);
                    assert_eq!(s.dense_inter_local() % 128, 0);
                    assert!(s.dense_inter_local() >= 128);
                    di_end = s.dense_i1;

                    assert_eq!(s.shared_i0, si_end);
                    assert_eq!(s.shared_inter_local() % 128, 0);
                    assert!(s.shared_inter_local() >= 128);
                    si_end = s.shared_i1;

                    assert_eq!(s.v0, v_end);
                    assert_eq!(s.vocab_local() % 128, 0);
                    assert!(s.vocab_local() >= 128);
                    v_end = s.v1;

                    assert_eq!(s.e0, e_end);
                    assert!(s.n_experts_local() > 0);
                    e_end = s.e1;
                }
                assert_eq!(h_end, 64);
                assert_eq!(kda_end, 64);
                assert_eq!(di_end, 12288);
                assert_eq!(si_end, 2048);
                assert_eq!(v_end, 154880);
                assert_eq!(e_end, cfg.n_routed_experts);
            }

            // Explicit TP=3 geometry check on 64 heads / 2048 MoE inter
            let s3: Vec<Glm53Shard> = (0..3).map(|r| Glm53Shard::new(&cfg, 3, r).unwrap()).collect();
            let heads3: Vec<usize> = s3.iter().map(|s| s.n_heads_local()).collect();
            let shared3: Vec<usize> = s3.iter().map(|s| s.shared_inter_local()).collect();
            let dense3: Vec<usize> = s3.iter().map(|s| s.dense_inter_local()).collect();
            assert_eq!(heads3, vec![22, 21, 21]);
            assert_eq!(shared3, vec![768, 640, 640]);
            assert_eq!(dense3, vec![4096, 4096, 4096]);

            // Explicit TP=6 geometry check on 64 heads / 2048 MoE inter
            let s6: Vec<Glm53Shard> = (0..6).map(|r| Glm53Shard::new(&cfg, 6, r).unwrap()).collect();
            let heads6: Vec<usize> = s6.iter().map(|s| s.n_heads_local()).collect();
            let shared6: Vec<usize> = s6.iter().map(|s| s.shared_inter_local()).collect();
            let dense6: Vec<usize> = s6.iter().map(|s| s.dense_inter_local()).collect();
            assert_eq!(heads6, vec![11, 11, 11, 11, 10, 10]);
            assert_eq!(shared6, vec![384, 384, 384, 384, 256, 256]);
            assert_eq!(dense6, vec![2048, 2048, 2048, 2048, 2048, 2048]);

            // Unsupported worlds must fail cleanly
            for bad in [0usize, 5, 7, 16] {
                assert!(Glm53Shard::new(&cfg, bad, 0).is_err(), "world={bad} should fail");
            }
        }

        // EXL3 Inner-TP MoE works across TP=2,3,4,6,8 (and off for TP=1 & TFQ5)
        let exl3_cfg = load_test_cfg(true, false);
        assert!(!Glm53Shard::exl3_moe_inner_tp(&exl3_cfg, 1));
        for world in [2usize, 3, 4, 6, 8] {
            assert!(
                Glm53Shard::exl3_moe_inner_tp(&exl3_cfg, world),
                "EXL3 inner-TP should be enabled on TP={world}"
            );
        }
        let tfq5_cfg = load_test_cfg(true, true);
        for world in [1usize, 2, 3, 4, 6, 8] {
            assert!(!Glm53Shard::exl3_moe_inner_tp(&tfq5_cfg, world));
        }
    }
}
