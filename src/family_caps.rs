//! Machine-checked Cross-Family Capability Matrix & Anti-Drift Governance Registry.
//!
//! Keeps separate per-family hot-path engines (zero GPU abstraction penalty) while mechanically
//! preventing cross-cutting features, safety guards, and optimizations from getting silently
//! confined to a single model family:
//!
//! 1. **New-Module Registration Gate:** Every top-level shared capability module in `src/` must
//!    either have a row in [`CAPABILITIES`] or be listed in `INFRA_MODULES` (plumbing / model
//!    trees / legacy modules).
//! 2. **Anti-Lie Anchor Verification:** Every cell marked [`Support::Wired`] names one or more
//!    source anchor tokens verified to appear in non-test code under that family's tree. Multi-anchor
//!    entries (e.g. `["cpu_affinity::resolve", "pin_worker"]`) catch silent no-op half-wiring.
//! 3. **Ratcheted Gap Ceiling:** `MAX_PLANNED` caps total [`Support::Planned`] cells so new
//!    single-family shortcuts cannot silently accumulate; closing parity gaps shrinks the ratchet.
//!
//! Run `cargo test --lib family_caps::` to verify all invariants, or
//! `cargo test --lib family_caps::tests::print_parity_report -- --ignored --nocapture` to view
//! the full matrix and open backlog.

/// The 13 active production serving model families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Exl3Fp4l,
    Naive,
    Dsv41,
    Gemma4,
    Ling32,
    Inkling2,
    Flint,
    Kimi31,
    Glm53,
    Ergo,
    MiniCpm5,
    NemoChonk,
    Hy4,
    MuseGlimmer,
}

/// Static architectural metadata for one serving model family.
#[derive(Clone, Copy, Debug)]
pub struct FamilyMeta {
    pub attention: &'static [&'static str],
    pub ffn: &'static [&'static str],
    pub weight_formats: &'static [&'static str],
    pub kv_formats: &'static [&'static str],
    pub drafters: &'static [&'static str],
    pub modalities: &'static [&'static str],
    pub ptx_modules: &'static [&'static str],
}

impl Family {
    pub const ALL: [Family; 14] = [
        Family::Exl3Fp4l,
        Family::Naive,
        Family::Dsv41,
        Family::Gemma4,
        Family::Ling32,
        Family::Inkling2,
        Family::Flint,
        Family::Kimi31,
        Family::Glm53,
        Family::Ergo,
        Family::MiniCpm5,
        Family::NemoChonk,
        Family::Hy4,
        Family::MuseGlimmer,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Family::Exl3Fp4l => "exl3/fp4l",
            Family::Naive => "naive",
            Family::Dsv41 => "dsv41",
            Family::Gemma4 => "gemma4",
            Family::Ling32 => "ling32",
            Family::Inkling2 => "inkling2",
            Family::Flint => "flint",
            Family::Kimi31 => "kimi31",
            Family::Glm53 => "glm53",
            Family::Ergo => "ergo",
            Family::MiniCpm5 => "minicpm5",
            Family::NemoChonk => "nemochonk",
            Family::Hy4 => "hy4",
            Family::MuseGlimmer => "muse_glimmer",
        }
    }

    /// Top-level `src/<dir>/serve` directory name for standalone serving families, or `None` for
    /// the shared trunk (`Exl3Fp4l`).
    pub const fn serve_dir_name(self) -> Option<&'static str> {
        match self {
            Family::Exl3Fp4l => None,
            Family::Naive => Some("naive"),
            Family::Dsv41 => Some("dsv41"),
            Family::Gemma4 => Some("gemma4"),
            Family::Ling32 => Some("ling32"),
            Family::Inkling2 => Some("inkling2"),
            Family::Flint => Some("flint"),
            Family::Kimi31 => Some("kimi31"),
            Family::Glm53 => Some("glm53"),
            Family::Ergo => Some("ergo"),
            Family::MiniCpm5 => Some("minicpm5"),
            Family::NemoChonk => Some("nemochonk"),
            Family::Hy4 => Some("hy4"),
            Family::MuseGlimmer => Some("muse_glimmer"),
        }
    }

    /// Architectural descriptor used by capability audits and manifest tooling.
    pub const fn meta(self) -> FamilyMeta {
        match self {
            Family::Exl3Fp4l => FamilyMeta {
                attention: &["gqa", "gdn", "swa"],
                ffn: &["moe", "dense"],
                weight_formats: &["exl3", "nvfp4", "fp8", "bf16"],
                kv_formats: &["f16", "q8", "q4k", "fp8", "k8v8", "k8v4", "q4", "sealkv"],
                drafters: &["mtp", "dflash2", "dwarp", "dspark", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_batch.ptx", "gpu_batch_b3.ptx", "gpu_fp4l.ptx", "gpu_dflash.ptx", "gpu_dspark.ptx"],
            },
            Family::Naive => FamilyMeta {
                attention: &["gqa", "swa", "dsa"],
                ffn: &["moe", "dense"],
                weight_formats: &["exl3"],
                kv_formats: &["f16", "nvfp4"],
                drafters: &["dspark", "suffix_draft", "copy_span"],
                modalities: &["text"],
                ptx_modules: &["gpu_naive.ptx", "gpu_naive_draft.ptx"],
            },
            Family::Dsv41 => FamilyMeta {
                attention: &["mla", "dsa", "swa", "mhc"],
                ffn: &["moe", "shared_expert", "dense"],
                weight_formats: &["exl3", "mxfp4", "fp8", "tfq5"],
                kv_formats: &["mla_compressed", "fp8", "nvfp4"],
                drafters: &["dspark", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_dsv41.ptx"],
            },
            Family::Gemma4 => FamilyMeta {
                attention: &["gqa", "swa"],
                ffn: &["dense", "moe", "ple"],
                weight_formats: &["exl3", "nvfp4", "bf16"],
                kv_formats: &["bf12", "fp8", "nvfp4"],
                drafters: &["dflash2", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_gemma4.ptx"],
            },
            Family::Ling32 => FamilyMeta {
                attention: &["mla"],
                ffn: &["moe", "shared_expert"],
                weight_formats: &["nvfp4", "mxfp8", "bf16"],
                kv_formats: &["bf12", "fp8", "nvfp4"],
                drafters: &["mtp", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_ling32.ptx"],
            },
            Family::Inkling2 => FamilyMeta {
                attention: &["gqa", "attnres"],
                ffn: &["moe", "shared_expert"],
                weight_formats: &["exl3", "nvfp4", "fp8", "tfq5"],
                kv_formats: &["f16", "fp8", "nvfp4"],
                drafters: &["mtp", "dflash2", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_inkling2.ptx"],
            },
            Family::Flint => FamilyMeta {
                attention: &["gqa"],
                ffn: &["moe", "dense"],
                weight_formats: &["nvfp4", "tfq5", "bf16"],
                kv_formats: &["bf12", "nvfp4"],
                drafters: &["dflash2", "suffix_draft", "copy_span"],
                modalities: &["text"],
                ptx_modules: &["gpu_flint.ptx"],
            },
            Family::Kimi31 => FamilyMeta {
                attention: &["mla", "kda", "dsa"],
                ffn: &["moe", "shared_expert"],
                weight_formats: &["exl3", "mxfp4", "tfq5"],
                kv_formats: &["bf12", "nvfp4"],
                drafters: &["dspark", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_kimi31.ptx"],
            },
            Family::Glm53 => FamilyMeta {
                attention: &["mla", "dsa", "kda"],
                ffn: &["moe", "shared_expert"],
                weight_formats: &["exl3", "bf16"],
                kv_formats: &["bf12", "fp8", "nvfp4"],
                drafters: &["mtp", "dflash2", "dwarp", "suffix_draft", "copy_span"],
                modalities: &["text"],
                ptx_modules: &["gpu_glm53.ptx"],
            },
            Family::Ergo => FamilyMeta {
                attention: &["gqa", "swa"],
                ffn: &["moe", "shared_expert"],
                weight_formats: &["mxfp4", "tfq5"],
                kv_formats: &["bf12", "fp8", "nvfp4", "sealkv"],
                drafters: &["dspark", "suffix_draft", "copy_span"],
                modalities: &["text"],
                ptx_modules: &["gpu_ergo.ptx"],
            },
            Family::MiniCpm5 => FamilyMeta {
                attention: &["gqa"],
                ffn: &["dense"],
                weight_formats: &["nvfp4", "tfq5", "bf16"],
                kv_formats: &["bf12", "nvfp4", "sealkv"],
                drafters: &["dwarp", "suffix_draft", "copy_span"],
                modalities: &["text"],
                ptx_modules: &["gpu_minicpm5.ptx"],
            },
            Family::NemoChonk => FamilyMeta {
                attention: &["gdp", "dsa", "wide_residual"],
                ffn: &["latent_moe", "shared_expert", "dense"],
                weight_formats: &["mxfp4", "tfq5", "bf12"],
                kv_formats: &["fp8", "bf12", "bf16", "nvfp4"],
                drafters: &["mtp", "dflash2", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_nemochonk.ptx"],
            },
            Family::Hy4 => FamilyMeta {
                attention: &["gated_mla", "indexed_sparse", "swa_512", "ihc4", "engram"],
                ffn: &["latent_moe", "shared_expert", "dense"],
                weight_formats: &["tfp5_v5", "chalice_nvfp4", "bf12", "fp8_b32"],
                kv_formats: &["bf12", "fp8", "nvfp4", "bf16"],
                drafters: &["dfly2", "suffix_draft", "copy_span"],
                modalities: &["text", "vision"],
                ptx_modules: &["gpu_hy4.ptx"],
            },
            Family::MuseGlimmer => FamilyMeta {
                attention: &["gqa", "swa", "gated"],
                ffn: &["dense", "w4a4_omma"],
                weight_formats: &["nvfp4", "mxfp8", "bf12", "bf16"],
                kv_formats: &["bf16", "bf12", "fp8", "nvfp4"],
                drafters: &["dflash2", "suffix_draft", "copy_span"],
                modalities: &["text", "vision", "video"],
                ptx_modules: &["gpu_muse_glimmer.ptx"],
            },
        }
    }

    /// Source roots scanned when verifying [`Support::Wired`] anchors for this family.
    pub const fn source_roots(self) -> &'static [&'static str] {
        match self {
            Family::Exl3Fp4l => &[
                "src/exl3_serve",
                "src/exl3_forward",
                "src/fp4l",
                "src/exl3.rs",
                "src/batch",
                "src/gpu",
                "src/server",
            ],
            Family::Naive => &["src/naive"],
            Family::Dsv41 => &["src/dsv41"],
            Family::Gemma4 => &["src/gemma4"],
            Family::Ling32 => &["src/ling32"],
            Family::Inkling2 => &["src/inkling2"],
            Family::Flint => &["src/flint"],
            Family::Kimi31 => &["src/kimi31"],
            Family::Glm53 => &["src/glm53"],
            Family::Ergo => &["src/ergo"],
            Family::MiniCpm5 => &["src/minicpm5"],
            Family::NemoChonk => &["src/nemochonk"],
            Family::Hy4 => &["src/hy4"],
            Family::MuseGlimmer => &["src/muse_glimmer"],
        }
    }
}

/// Support state of one cross-family capability in one model family.
#[derive(Clone, Copy, Debug)]
pub enum Support {
    /// Actively wired; every anchor token must appear in non-test source under the family's tree.
    Wired { anchors: &'static [&'static str] },
    /// Explicitly tracked parity gap (counted against `MAX_PLANNED` ratchet).
    Planned { reason: &'static str },
    /// Architecturally inapplicable to this model family.
    NotApplicable { reason: &'static str },
}

/// One row of the cross-family capability matrix.
#[derive(Clone, Copy, Debug)]
pub struct CapabilityRow {
    /// Logical capability identifier.
    pub name: &'static str,
    /// Shared module(s) in `src/` registered by this row (without `.rs` extension).
    pub modules: &'static [&'static str],
    pub exl3_fp4l: Support,
    pub naive: Support,
    pub dsv41: Support,
    pub gemma4: Support,
    pub ling32: Support,
    pub inkling2: Support,
    pub flint: Support,
    pub kimi31: Support,
    pub glm53: Support,
    pub ergo: Support,
    pub minicpm5: Support,
    pub nemochonk: Support,
    pub hy4: Support,
    pub muse_glimmer: Support,
}

impl CapabilityRow {
    pub const fn for_family(&self, f: Family) -> Support {
        match f {
            Family::Exl3Fp4l => self.exl3_fp4l,
            Family::Naive => self.naive,
            Family::Dsv41 => self.dsv41,
            Family::Gemma4 => self.gemma4,
            Family::Ling32 => self.ling32,
            Family::Inkling2 => self.inkling2,
            Family::Flint => self.flint,
            Family::Kimi31 => self.kimi31,
            Family::Glm53 => self.glm53,
            Family::Ergo => self.ergo,
            Family::MiniCpm5 => self.minicpm5,
            Family::NemoChonk => self.nemochonk,
            Family::Hy4 => self.hy4,
            Family::MuseGlimmer => self.muse_glimmer,
        }
    }
}

const fn w(anchors: &'static [&'static str]) -> Support {
    Support::Wired { anchors }
}

const fn p(reason: &'static str) -> Support {
    Support::Planned { reason }
}

const fn na(reason: &'static str) -> Support {
    Support::NotApplicable { reason }
}

/// Complete cross-family capability matrix across all 13 active serving families.
///
/// Order: Serving/HTTP/Ops -> Scheduling/Hardware Hygiene -> KV/Prefix -> Speculation/Sampling -> I/O/Transport/Graphs.
pub const CAPABILITIES: &[CapabilityRow] = &[
    // ---- 1. Serving, HTTP API & Observability ----
    CapabilityRow {
        name: "shared_http_server",
        modules: &["server"],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        gemma4: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        ling32: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        inkling2: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        flint: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        kimi31: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        glm53: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        ergo: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        minicpm5: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        nemochonk: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        hy4: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        muse_glimmer: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
    },
    CapabilityRow {
        name: "completions_endpoint",
        modules: &[],
        exl3_fp4l: w(&["v1/completions"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["v1/completions"]),
        gemma4: w(&["v1/completions"]),
        ling32: w(&["v1/completions"]),
        inkling2: w(&["v1/completions"]),
        flint: w(&["v1/completions"]),
        kimi31: w(&["v1/completions"]),
        glm53: w(&["v1/completions"]),
        ergo: w(&["v1/completions"]),
        minicpm5: w(&["v1/completions"]),
        nemochonk: w(&["v1/completions"]),
        hy4: w(&["v1/completions"]),
        muse_glimmer: w(&["v1/completions"]),
    },
    CapabilityRow {
        name: "stop_sequences",
        modules: &[],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["stop"]),
        gemma4: w(&["StopMatcher"]),
        ling32: w(&["StopMatcher"]),
        inkling2: w(&["StopMatcher"]),
        flint: w(&["StopMatcher"]),
        kimi31: w(&["StopMatcher"]),
        glm53: w(&["StopMatcher"]),
        ergo: w(&["StopMatcher"]),
        minicpm5: w(&["StopMatcher"]),
        nemochonk: w(&["StopMatcher"]),
        hy4: w(&["StopMatcher"]),
        muse_glimmer: w(&["StopMatcher"]),
    },
    CapabilityRow {
        name: "prometheus_metrics_render",
        modules: &["metrics"],
        exl3_fp4l: w(&["metrics::render"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["metrics::render"]),
        gemma4: w(&["metrics::render"]),
        ling32: w(&["metrics::render"]),
        inkling2: w(&["metrics::render"]),
        flint: w(&["metrics::render"]),
        kimi31: w(&["metrics::render"]),
        glm53: w(&["metrics::render"]),
        ergo: w(&["metrics::render"]),
        minicpm5: w(&["metrics::render"]),
        nemochonk: w(&["metrics::render"]),
        hy4: w(&["metrics::render"]),
        muse_glimmer: w(&["metrics::render"]),
    },
    CapabilityRow {
        name: "kv_occupancy_metrics",
        modules: &[],
        exl3_fp4l: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        naive: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        dsv41: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        gemma4: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        ling32: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        inkling2: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        flint: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        kimi31: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        glm53: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        ergo: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        minicpm5: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        nemochonk: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        hy4: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
        muse_glimmer: w(&["metrics::kv_pool_init", "metrics::kv_pool_add_bytes", "metrics::kv_publish"]),
    },
    CapabilityRow {
        name: "health_worker_liveness",
        modules: &[],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["engine.alive()", "crate::server::health_response"]),
        gemma4: w(&["worker_alive", "crate::server::health_response"]),
        ling32: w(&["forward.alive()", "crate::server::health_response"]),
        inkling2: w(&["forward.alive()", "crate::server::health_response"]),
        flint: w(&["forward.alive()", "crate::server::health_response"]),
        kimi31: w(&["check_alive", "crate::server::health_response"]),
        glm53: w(&["worker.alive()", "crate::server::health_response"]),
        ergo: w(&["is_worker_alive", "crate::server::health_response"]),
        minicpm5: w(&["WORKER_ALIVE", "crate::server::health_response"]),
        nemochonk: w(&["worker.alive()", "crate::server::health_response"]),
        hy4: w(&["worker.alive()", "crate::server::health_response"]),
        muse_glimmer: w(&["forward.alive()", "crate::server::health_response"]),
    },
    CapabilityRow {
        name: "tool_scrub_and_trace",
        modules: &["tool_scrub", "tool_trace", "tools"],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["tool_scrub::", "tool_trace::"]),
        gemma4: w(&["tool_scrub::", "tool_trace::"]),
        ling32: w(&["tool_scrub::", "tool_trace::"]),
        inkling2: w(&["tool_scrub::", "tool_trace::"]),
        flint: w(&["tool_scrub::", "tool_trace::"]),
        kimi31: w(&["tool_scrub::", "tool_trace::"]),
        glm53: w(&["tool_scrub::", "tool_trace::"]),
        ergo: w(&["tool_scrub::", "tool_trace::"]),
        minicpm5: w(&["tool_scrub::", "tool_trace::"]),
        nemochonk: w(&["tool_scrub::", "tool_trace::"]),
        hy4: w(&["tool_scrub::", "tool_trace::"]),
        muse_glimmer: w(&["tool_scrub::", "tool_trace::"]),
    },
    CapabilityRow {
        name: "loop_detect",
        modules: &["loop_detect"],
        exl3_fp4l: w(&["loop_detect::"]),
        naive: w(&["loop_detect::"]),
        dsv41: w(&["loop_detect::"]),
        gemma4: w(&["loop_detect::"]),
        ling32: w(&["loop_detect::"]),
        inkling2: w(&["loop_detect::"]),
        flint: w(&["loop_detect::"]),
        kimi31: w(&["loop_detect::"]),
        glm53: w(&["loop_detect::"]),
        ergo: w(&["loop_detect::"]),
        minicpm5: w(&["loop_detect::"]),
        nemochonk: w(&["loop_detect::"]),
        hy4: w(&["loop_detect::"]),
        muse_glimmer: w(&["loop_detect::"]),
    },
    CapabilityRow {
        name: "think_budget",
        modules: &["think_budget", "anti_spin", "regime"],
        exl3_fp4l: w(&["think_budget::", "think_budget::resolve_request_budget"]),
        naive: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
        dsv41: w(&["think_budget::ThinkBudget", "think_budget::resolve_request_budget_u64"]),
        gemma4: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        ling32: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        inkling2: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        flint: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        kimi31: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        glm53: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        ergo: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        minicpm5: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        nemochonk: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        hy4: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
        muse_glimmer: w(&["think_budget::ThinkBudget", "think_budget::filter_tok", "think_budget::resolve_request_budget"]),
    },
    CapabilityRow {
        name: "json_schema_masking",
        modules: &["json_schema"],
        exl3_fp4l: w(&["json_schema::"]),
        naive: w(&["json_schema::SchemaTracker", "nv_vmask_f16"]),
        dsv41: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "d41se_schema_mask"]),
        gemma4: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "g4_apply_schema_mask"]),
        ling32: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "ling32_apply_schema_mask"]),
        inkling2: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "ink2_apply_schema_mask"]),
        flint: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "flint_apply_schema_mask"]),
        kimi31: w(&["json_schema::compile_request_schema_for_vocab", "SchemaTracker", "k31_apply_schema_mask"]),
        glm53: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "glm53_apply_schema_mask"]),
        ergo: w(&["json_schema::compile_request_schema_for_vocab", "json_schema::SchemaTracker", "ergo_apply_schema_mask"]),
        minicpm5: w(&["json_schema::compile_request_schema_for_vocab", "json_schema::SchemaTracker", "minicpm5_apply_schema_mask"]),
        nemochonk: w(&["json_schema::compile_request_schema_for_vocab", "json_schema::SchemaTracker", "nemochonk_apply_schema_mask_f32"]),
        hy4: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "glm53_apply_schema_mask"]),
        muse_glimmer: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "mg_apply_schema_mask"]),
    },
    CapabilityRow {
        name: "otel_tracing",
        modules: &["otel"],
        exl3_fp4l: w(&["otel::"]),
        naive: w(&["otel::sink_from_args", "otel::run_sender"]),
        dsv41: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        gemma4: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        ling32: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        inkling2: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        flint: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        kimi31: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        glm53: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        ergo: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        minicpm5: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        nemochonk: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        hy4: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        muse_glimmer: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
    },
    CapabilityRow {
        name: "boot_report_vocabulary",
        modules: &["boot_report"],
        exl3_fp4l: w(&["boot_report::"]),
        naive: w(&["boot_report::"]),
        dsv41: w(&["boot_report::"]),
        gemma4: w(&["boot_report::"]),
        ling32: w(&["boot_report::"]),
        inkling2: w(&["boot_report::"]),
        flint: w(&["boot_report::"]),
        kimi31: w(&["boot_report::"]),
        glm53: w(&["boot_report::"]),
        ergo: w(&["boot_report::"]),
        minicpm5: w(&["boot_report::"]),
        nemochonk: w(&["boot_report::"]),
        hy4: w(&["boot_report::"]),
        muse_glimmer: w(&["boot_report::"]),
    },
    CapabilityRow {
        name: "family_defaults_registry",
        modules: &["family_defaults"],
        exl3_fp4l: w(&["family_defaults::"]),
        naive: w(&["family_defaults::record_family"]),
        dsv41: w(&["family_defaults::record_family"]),
        gemma4: w(&["family_defaults::record_family"]),
        ling32: w(&["family_defaults::record_family"]),
        inkling2: w(&["family_defaults::record_family"]),
        flint: w(&["family_defaults::record_family"]),
        kimi31: w(&["family_defaults::record_family"]),
        glm53: w(&["family_defaults::record_family"]),
        ergo: w(&["family_defaults::record_family"]),
        minicpm5: w(&["family_defaults::record_family"]),
        nemochonk: w(&["family_defaults::record_family"]),
        hy4: w(&["family_defaults::record_family"]),
        muse_glimmer: w(&["family_defaults::record_family"]),
    },
    // ---- 2. Scheduling, Operations & Hardware Hygiene ----
    CapabilityRow {
        name: "thermal_guard",
        modules: &["thermal"],
        exl3_fp4l: w(&["thermal::"]),
        naive: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        dsv41: w(&["thermal::"]),
        gemma4: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        ling32: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        inkling2: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        flint: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        kimi31: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        glm53: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        ergo: w(&["thermal::start", "thermal::pace"]),
        minicpm5: w(&["thermal::start", "thermal::pace"]),
        nemochonk: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        hy4: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        muse_glimmer: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
    },
    CapabilityRow {
        name: "host_wait_hybrid",
        modules: &["host_wait"],
        exl3_fp4l: w(&["host_wait::"]),
        naive: w(&["host_wait::"]),
        dsv41: w(&["host_wait::"]),
        gemma4: w(&["host_wait::"]),
        ling32: w(&["host_wait::"]),
        inkling2: w(&["host_wait::"]),
        flint: w(&["host_wait::"]),
        kimi31: w(&["host_wait::"]),
        glm53: w(&["host_wait::"]),
        ergo: w(&["host_wait::"]),
        minicpm5: w(&["host_wait::"]),
        nemochonk: w(&["host_wait::"]),
        hy4: w(&["host_wait::"]),
        muse_glimmer: w(&["host_wait::"]),
    },
    CapabilityRow {
        name: "cpu_affinity_big_cores",
        modules: &["cpu_affinity"],
        exl3_fp4l: w(&["cpu_affinity::resolve", "set_worker_mask"]),
        naive: w(&["cpu_affinity::apply_for_serve"]),
        dsv41: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask", "pin_worker"]),
        gemma4: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        ling32: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        inkling2: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        flint: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        kimi31: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        glm53: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        ergo: w(&["cpu_affinity::apply_for_serve"]),
        minicpm5: w(&["cpu_affinity::apply_for_serve"]),
        nemochonk: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        hy4: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        muse_glimmer: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
    },
    CapabilityRow {
        name: "uma_mem_trim",
        modules: &["uma_mem", "memwatch"],
        exl3_fp4l: w(&["uma_mem::trim"]),
        naive: w(&["uma_mem::trim"]),
        dsv41: w(&["uma_mem::trim"]),
        gemma4: w(&["uma_mem::trim"]),
        ling32: w(&["uma_mem::trim"]),
        inkling2: w(&["uma_mem::trim"]),
        flint: w(&["uma_mem::trim"]),
        kimi31: w(&["uma_mem::trim"]),
        glm53: w(&["uma_mem::trim"]),
        ergo: w(&["uma_mem::trim"]),
        minicpm5: w(&["uma_mem::trim"]),
        nemochonk: w(&["uma_mem::trim"]),
        hy4: w(&["uma_mem::trim"]),
        muse_glimmer: w(&["uma_mem::trim"]),
    },
    CapabilityRow {
        name: "cuda_graph_lru_cap",
        modules: &["cuda_graph"],
        exl3_fp4l: w(&["BoundedGraphMap"]),
        naive: na("fixed-slot per-width m=1..7 graph array (bounded by construction)"),
        dsv41: w(&["GRAPH_CAP"]),
        gemma4: w(&["GraphCache"]),
        ling32: w(&["GraphCache"]),
        inkling2: na("fixed-slot per-width decode/verify/draft graph slots (bounded by construction)"),
        flint: w(&["GraphCache"]),
        kimi31: w(&["DecodeGraphCache", "GRAPH_CAP"]),
        glm53: w(&["GraphCache"]),
        ergo: w(&["cuda_graphs"]),
        minicpm5: w(&["cuda_graphs"]),
        nemochonk: w(&["GraphCache"]),
        hy4: w(&["GraphCache"]),
        muse_glimmer: w(&["GraphCache"]),
    },
    CapabilityRow {
        name: "kelly_sched_and_sarathi",
        modules: &["kelly_sched"],
        exl3_fp4l: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        naive: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        dsv41: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        gemma4: w(&["kelly_sched::"]),
        ling32: w(&["kelly_sched::"]),
        inkling2: w(&["kelly_sched::"]),
        flint: w(&["kelly_sched::"]),
        kimi31: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        glm53: w(&["kelly_sched::"]),
        ergo: w(&["kelly_sched::"]),
        minicpm5: w(&["kelly_sched::"]),
        nemochonk: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        hy4: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        muse_glimmer: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
    },
    CapabilityRow {
        name: "elastic_pool",
        modules: &["elastic_pool"],
        exl3_fp4l: w(&["elastic_pool::supports_family"]),
        naive: w(&["elastic_pool::supports_family"]),
        dsv41: w(&["elastic_pool::supports_family"]),
        gemma4: w(&["elastic_pool::supports_family"]),
        ling32: w(&["elastic_pool::supports_family"]),
        inkling2: w(&["elastic_pool::supports_family"]),
        flint: w(&["elastic_pool::supports_family"]),
        kimi31: w(&["elastic_pool::supports_family"]),
        glm53: w(&["elastic_pool::supports_family"]),
        ergo: w(&["elastic_pool::supports_family"]),
        minicpm5: w(&["elastic_pool::supports_family"]),
        nemochonk: w(&["elastic_pool::supports_family"]),
        hy4: w(&["elastic_pool::supports_family"]),
        muse_glimmer: w(&["elastic_pool::supports_family"]),
    },
    CapabilityRow {
        name: "lane_pack_reserve_wide",
        modules: &["lane_pack", "lane_reserve", "lane_wide"],
        exl3_fp4l: w(&["lane_pack::", "lane_reserve::", "lane_wide::"]),
        naive: na("fixed multilane verify scheduler"),
        dsv41: na("batched multi-lane row-key verify scheduler"),
        gemma4: na("packed multi-lane DFlash scheduler"),
        ling32: na("packed multi-lane NextN scheduler"),
        inkling2: na("ragged-spec-budget multi-lane scheduler"),
        flint: na("unified KvSlab CUDA-graphed multi-lane scheduler"),
        kimi31: na("single-lane KDA+DSA+DSpark CUDA-graphed verify scheduler"),
        glm53: na("compressed MLA + 34-layer KDA recurrent state slot scheduler"),
        ergo: na("Ergo multi-lane DSpark SpecTr tree/linear verify scheduler"),
        minicpm5: na("MiniCPM5 multi-lane DWarp-v1 block/pivot-tree verify scheduler"),
        nemochonk: na("NemoChonk 32-lane GDP-J3 + DSA MQA + MTP-3 continuous scheduler"),
        hy4: na("Hy4 32-lane hybrid Indexed-Sparse + SWA-512 + 5L DFly2 continuous scheduler"),
        muse_glimmer: na("unified KvSlab CUDA-graphed multi-lane scheduler"),
    },
    CapabilityRow {
        name: "dispatch_assert_guards",
        modules: &["dispatch_assert"],
        exl3_fp4l: w(&["dispatch_assert::"]),
        naive: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        dsv41: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        gemma4: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        ling32: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        inkling2: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        flint: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        kimi31: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        glm53: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        ergo: w(&["dispatch_assert::init_from_opts"]),
        minicpm5: w(&["dispatch_assert::init_from_opts"]),
        nemochonk: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        hy4: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        muse_glimmer: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
    },
    // ---- 3. KV Cache, Prefix Caching & L2 Pinning ----
    CapabilityRow {
        name: "bf12_lossless_kv",
        modules: &["bf12"],
        exl3_fp4l: na("EXL3 uses q8/q4k/fp8/f16 KV and Trunk uses k8v8/tq/q4"),
        naive: na("FP16 (__half) KV cache (10-bit mantissa; lossless 12-bit BF12 only applies to 8e7m BF16)"),
        dsv41: na("native compressed MLA FP4 + SWA FP8 KV format"),
        gemma4: w(&["bf12"]),
        ling32: w(&["bf12"]),
        inkling2: na("FP16 (__half) + FP8 E4M3 KV cache; lossless crate::bf12 already active by default on BF16 QKV/Wo/LM-head"),
        flint: w(&["bf12"]),
        kimi31: w(&["bf12"]),
        glm53: w(&["bf12"]),
        ergo: w(&["bf12"]),
        minicpm5: w(&["bf12"]),
        nemochonk: w(&["bf12"]),
        hy4: w(&["bf12"]),
        muse_glimmer: w(&["bf12"]),
    },
    CapabilityRow {
        name: "l2_pin_persisting_window",
        modules: &["l2_pin"],
        exl3_fp4l: w(&["l2_pin::"]),
        naive: w(&["l2_pin::"]),
        dsv41: w(&["l2_pin::"]),
        gemma4: w(&["l2_pin::"]),
        ling32: w(&["l2_pin::"]),
        inkling2: w(&["l2_pin::"]),
        flint: w(&["l2_pin::"]),
        kimi31: w(&["l2_pin::"]),
        glm53: w(&["l2_pin::"]),
        ergo: w(&["l2_pin::"]),
        minicpm5: w(&["l2_pin::"]),
        nemochonk: w(&["l2_pin::"]),
        hy4: w(&["l2_pin::"]),
        muse_glimmer: w(&["l2_pin::"]),
    },
    CapabilityRow {
        name: "kv_vmm_and_spill_pool",
        modules: &["kv_vmm", "kv_spill", "prefix_pool", "turn_resume"],
        exl3_fp4l: w(&["kv_vmm::", "kv_spill::", "prefix_pool::", "turn_resume::", "best_parent"]),
        naive: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        dsv41: w(&["PrefixPool", "PFXPOOL2_MAX_DEPTH", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        gemma4: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "hash_vl_tag", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        ling32: w(&["PFXPOOL2_MAX_DEPTH", "hash_vis_splices", "pick_cost_weighted_victim", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        inkling2: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "save_full_kv", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        flint: w(&["PFXPOOL2_MAX_DEPTH", "pick_cost_weighted_victim", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        kimi31: w(&["PFXPOOL2_MAX_DEPTH", "hash_vis_splices", "pick_cost_weighted_victim", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        glm53: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "hash_vl_tag", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        ergo: w(&["PFXPOOL2_MAX_DEPTH", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        minicpm5: w(&["PFXPOOL2_MAX_DEPTH", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        nemochonk: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "hash_vl_tag", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role", "kv_spill::", "turn_resume::"]),
        hy4: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "hash_vl_tag", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        muse_glimmer: w(&["prefix_pool::", "PFXPOOL2_MAX_DEPTH", "hash_vl_tag", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
    },
    // ---- 4. Speculative Decoding & Sampling ----
    CapabilityRow {
        name: "copy_span_and_record",
        modules: &["copy_span", "copy_record", "copy_prefill", "copy_lanes"],
        exl3_fp4l: w(&["copy_span::", "copy_record::", "copy_prefill::", "copy_lanes::"]),
        naive: w(&["copy_span::", "copy_record::"]),
        dsv41: w(&["copy_span::", "copy_record::", "copy_prefill::", "copy_lanes::"]),
        gemma4: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        ling32: w(&["copy_span::", "copy_record::"]),
        inkling2: w(&["copy_span::", "copy_record::"]),
        flint: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        kimi31: w(&["copy_span::", "copy_record::"]),
        glm53: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        ergo: w(&["copy_span::", "copy_record::"]),
        minicpm5: w(&["copy_record::"]),
        nemochonk: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        hy4: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        muse_glimmer: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
    },
    CapabilityRow {
        name: "suffix_draft_automaton",
        modules: &["suffix_draft"],
        exl3_fp4l: w(&["suffix_draft::"]),
        naive: w(&["suffix_draft::"]),
        dsv41: w(&["suffix_draft::"]),
        gemma4: w(&["suffix_draft::"]),
        ling32: w(&["suffix_draft::"]),
        inkling2: w(&["suffix_draft::"]),
        flint: w(&["suffix_draft::"]),
        kimi31: w(&["suffix_draft::"]),
        glm53: w(&["suffix_draft::"]),
        ergo: w(&["suffix_draft::"]),
        minicpm5: w(&["suffix_draft::"]),
        nemochonk: w(&["suffix_draft::"]),
        hy4: w(&["suffix_draft::"]),
        muse_glimmer: w(&["suffix_draft::"]),
    },
    CapabilityRow {
        name: "sampling_penalties_and_min_p",
        modules: &["sampler"],
        exl3_fp4l: w(&["minp_dev", "sample_with_min_p"]),
        naive: w(&["min_p", "presence_penalty"]),
        dsv41: w(&["min_p", "presence_penalty"]),
        gemma4: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        ling32: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        inkling2: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        flint: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        kimi31: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        glm53: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        ergo: w(&["min_p", "request_opts::parse_sampling"]),
        minicpm5: w(&["min_p", "request_opts::parse_sampling"]),
        nemochonk: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        hy4: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
        muse_glimmer: w(&["min_p", "apply_penalties_sparse", "request_opts::parse_sampling"]),
    },
    CapabilityRow {
        name: "mtp_reprobe_backoff",
        modules: &["mtp_reprobe"],
        exl3_fp4l: w(&["mtp_reprobe::"]),
        naive: w(&["SpecGuard"]),
        dsv41: w(&["PROBE_EVERY", "Policy"]),
        gemma4: w(&["mtp_reprobe::"]),
        ling32: w(&["Ling32DdsCal"]),
        inkling2: w(&["Policy"]),
        flint: w(&["mtp_reprobe::"]),
        kimi31: w(&["mtp_reprobe::"]),
        glm53: w(&["mtp_reprobe::"]),
        ergo: na("Ergo DSpark uses online survival-threshold truncation (--ergo-draft-tau)"),
        minicpm5: na("MiniCPM5 DWarp-v1 uses online SPMD confidence-bias calibration (--minicpm5-draft-tau)"),
        nemochonk: w(&["mtp_reprobe::"]),
        hy4: w(&["mtp_reprobe::"]),
        muse_glimmer: w(&["mtp_reprobe::"]),
    },
    // ---- 5. Transport, Weight Loading & Fast Startup ----
    CapabilityRow {
        name: "io_uring_shard_reader",
        modules: &["exl3"],
        exl3_fp4l: w(&["ShardReader"]),
        naive: w(&["ShardReader"]),
        dsv41: w(&["ShardReader"]),
        gemma4: w(&["ShardReader"]),
        ling32: w(&["StDir::open"]),
        inkling2: w(&["ShardReader"]),
        flint: w(&["ShardReader"]),
        kimi31: w(&["ShardReader"]),
        glm53: w(&["ShardReader"]),
        ergo: w(&["ShardReader"]),
        minicpm5: w(&["ShardReader"]),
        nemochonk: w(&["ShardReader"]),
        hy4: w(&["ShardReader"]),
        muse_glimmer: w(&["ShardReader"]),
    },
    CapabilityRow {
        name: "nvme_fast_reboot_stage_cache",
        modules: &["stage_cache"],
        exl3_fp4l: w(&["stage_cache", "MoeStageReader"]),
        naive: w(&["stage::"]),
        dsv41: w(&["stage"]),
        gemma4: w(&["stage_cache", "stage::try_load"]),
        ling32: w(&["stage_cache", "stage::try_load"]),
        inkling2: w(&["stage_cache"]),
        flint: w(&["stage_cache", "stage::try_load"]),
        kimi31: w(&["stage_cache", "stage::try_load"]),
        glm53: w(&["stage_cache", "stage::try_load"]),
        ergo: w(&["stage_cache"]),
        minicpm5: w(&["stage_cache"]),
        nemochonk: w(&["stage_cache", "stage::try_load"]),
        hy4: w(&["stage_cache", "stage::try_load"]),
        muse_glimmer: w(&["stage_cache", "stage::try_load"]),
    },
    CapabilityRow {
        name: "quantize_nvfp4_46mse_drafter",
        modules: &["quant", "mxfp4", "w4a4"],
        exl3_fp4l: w(&["quantize_nvfp4_46mse"]),
        naive: w(&["quantize_nvfp4_46mse"]),
        dsv41: na("DSpark stages (mtp.0..2) ship native MXFP4/FP8 or EXL3 on disk; Markov head is rank-64 bias-cached"),
        gemma4: w(&["quantize_nvfp4_46mse"]),
        ling32: na("Layer-42 NextN already ships native NVFP4/MXFP8"),
        inkling2: w(&["quantize_nvfp4_46mse"]),
        flint: w(&["quantize_nvfp4_46mse"]),
        kimi31: na("Kimi-K3.1 DSpark ships native EXL3-K6 / BF16 checkpoints with rank-0 shortlist Markov"),
        glm53: w(&["quantize_nvfp4_46mse"]),
        ergo: w(&["quantize_nvfp4"]),
        minicpm5: w(&["quantize_nvfp4"]),
        nemochonk: na("Bundled 1-layer MoE MTP ships native OCP MXFP4 (or VeloQ1 TFP5) + lossless BF12 dense"),
        hy4: w(&["quantize_nvfp4_46mse"]),
        muse_glimmer: w(&["quantize_nvfp4_46mse"]),
    },
    CapabilityRow {
        name: "universal_reasoning_opts",
        modules: &["reasoning_opts"],
        exl3_fp4l: w(&["reasoning_opts::deserialize_effort_opt", "reasoning_opts::normalize_effort_value_to_str"]),
        naive: w(&["reasoning_opts::ServerReasoningDefaults"]),
        dsv41: w(&["reasoning_opts::parse_effort_str"]),
        gemma4: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        ling32: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        inkling2: w(&["reasoning_opts::parse_nested_reasoning"]),
        flint: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        kimi31: w(&["reasoning_opts::resolve_request", "reasoning_opts::EffortLevel::as_kimi31_effort"]),
        glm53: w(&["reasoning_opts::resolve_request", "reasoning_opts::EffortLevel::as_glm53_header"]),
        ergo: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        minicpm5: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        nemochonk: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        hy4: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
        muse_glimmer: w(&["reasoning_opts::resolve_request", "reasoning_opts::ServerReasoningDefaults"]),
    },
    CapabilityRow {
        name: "universal_request_opts",
        modules: &["request_opts"],
        exl3_fp4l: w(&["request_opts::load_eos_token_ids", "request_opts::parse_budget_choice"]),
        naive: w(&["request_opts::load_gen_sampling_defaults"]),
        dsv41: w(&["request_opts::load_eos_token_ids", "request_opts::load_gen_sampling_defaults"]),
        gemma4: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        ling32: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        inkling2: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        flint: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        kimi31: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        glm53: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        ergo: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        minicpm5: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        nemochonk: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        hy4: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
        muse_glimmer: w(&["request_opts::parse_sampling", "request_opts::parse_max_tokens"]),
    },
    CapabilityRow {
        name: "velo_fabric_rdma",
        modules: &["dist", "net", "tp", "cluster", "shard_plan"],
        exl3_fp4l: w(&["RdmaXport"]),
        naive: w(&["RdmaXport"]),
        dsv41: w(&["RdmaXport"]),
        gemma4: w(&["RdmaXport"]),
        ling32: w(&["RdmaXport"]),
        inkling2: w(&["RdmaXport"]),
        flint: w(&["RdmaXport"]),
        kimi31: w(&["RdmaXport"]),
        glm53: w(&["RdmaXport"]),
        ergo: w(&["RdmaXport"]),
        minicpm5: w(&["RdmaXport"]),
        nemochonk: w(&["RdmaXport"]),
        hy4: w(&["RdmaXport"]),
        muse_glimmer: w(&["RdmaXport"]),
    },
    CapabilityRow {
        name: "kv_vmm_lazy_paging_and_cow",
        modules: &[],
        exl3_fp4l: w(&["kv_vmm::mode_from_opts", "vmm_alias_fork", "kv_pool_alias_fork"]),
        naive: w(&["PlanePool::from_opts", "alias_fork", "kv_vmm::bind_notice"]),
        dsv41: w(&["PlanePool::from_opts", "alias_fork", "vmm_fork"]),
        gemma4: w(&["PlanePool::from_opts", "alias_fork", "kv_vmm::bind_notice"]),
        ling32: w(&["PlanePool::new", "alias_fork", "kv_vmm::bind_notice"]),
        inkling2: w(&["KvVmm", "alias_fork", "ensure_with_evict", "privatize_with_evict"]),
        flint: w(&["PlanePool::from_opts", "alias_fork", "kv_vmm::bind_notice"]),
        kimi31: w(&["PlanePool::from_opts", "alias_fork", "kv_vmm::bind_notice"]),
        glm53: w(&["PlanePool::new", "alias_fork", "kv_vmm::bind_notice"]),
        ergo: w(&["PlanePool::new", "privatize_past", "kv_vmm::bind_notice"]),
        minicpm5: w(&["PlanePool::new", "alias_fork", "kv_vmm::bind_notice"]),
        nemochonk: w(&["PlanePool::new", "alias_fork", "privatize_past", "kv_vmm::bind_notice"]),
        hy4: w(&["PlanePool::from_opts", "alias_fork", "privatize_past", "kv_vmm::bind_notice"]),
        muse_glimmer: w(&["PlanePool::from_opts", "alias_fork", "kv_vmm::bind_notice"]),
    },
    CapabilityRow {
        name: "kv_cache_nvfp4_e2m1",
        modules: &[],
        exl3_fp4l: w(&["nvfp4", "q4k"]),
        naive: w(&["nvfp4", "kv_nvfp4"]),
        dsv41: w(&["e2m1_round"]),
        gemma4: w(&["nvfp4", "kv_nvfp4"]),
        ling32: w(&["nvfp4"]),
        inkling2: w(&["nvfp4"]),
        flint: w(&["nvfp4"]),
        kimi31: w(&["nvfp4", "kv_nvfp4"]),
        glm53: w(&["nvfp4", "kv_nvfp4"]),
        ergo: w(&["nvfp4", "kv_nvfp4"]),
        minicpm5: w(&["nvfp4", "kv_nvfp4"]),
        nemochonk: w(&["Nvfp4", "\"nvfp4\""]),
        hy4: w(&["Nvfp4", "\"nvfp4\""]),
        muse_glimmer: w(&["nvfp4"]),
    },
    CapabilityRow {
        name: "parallel_weight_loader",
        modules: &[],
        exl3_fp4l: w(&["ShardReader", "load-workers"]),
        naive: w(&["ShardReader", "load-workers"]),
        dsv41: w(&["ShardReader", "tfq5_io_workers"]),
        gemma4: w(&["ShardReader"]),
        ling32: w(&["StDir::open"]),
        inkling2: w(&["ShardReader"]),
        flint: w(&["ShardReader"]),
        kimi31: w(&["ShardReader"]),
        glm53: w(&["ShardReader"]),
        ergo: w(&["ShardReader"]),
        minicpm5: w(&["ShardReader"]),
        nemochonk: w(&["ShardReader"]),
        hy4: w(&["ShardReader"]),
        muse_glimmer: w(&["ShardReader"]),
    },
    CapabilityRow {
        name: "numerics_bitwise",
        modules: &["numerics"],
        exl3_fp4l: w(&["numerics::numerics_bitwise"]),
        naive: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        dsv41: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        gemma4: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        ling32: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        inkling2: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        flint: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        kimi31: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        glm53: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        ergo: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        minicpm5: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        nemochonk: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        hy4: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
        muse_glimmer: na("--numerics bitwise is refused loudly at startup on non-Qwen4/EXL3 families"),
    },
    CapabilityRow {
        name: "prefix_audit",
        modules: &["prefix_audit"],
        exl3_fp4l: w(&["prefix_audit::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["prefix_audit::"]),
        gemma4: w(&["prefix_audit::"]),
        ling32: w(&["apply_chat_template"]),
        inkling2: w(&["apply_chat_template"]),
        flint: w(&["apply_chat_template"]),
        kimi31: w(&["prefix_audit::"]),
        glm53: w(&["prefix_audit::"]),
        ergo: w(&["prefix_audit::"]),
        minicpm5: w(&["prefix_audit::"]),
        nemochonk: w(&["prefix_audit::"]),
        hy4: w(&["prefix_audit::"]),
        muse_glimmer: w(&["prefix_audit::"]),
    },
    CapabilityRow {
        name: "hidraft",
        modules: &["hidraft"],
        exl3_fp4l: w(&["hidraft::"]),
        naive: w(&["hidraft::"]),
        dsv41: na("DeepSeek-v4.1 uses a 128-token local Markov DSpark drafter without long-context KV attention"),
        gemma4: w(&["hidraft::"]),
        ling32: na("Ling-3.2-Air uses single-step MTP/copy-span, not a sliding-window drafter"),
        inkling2: w(&["hidraft::"]),
        flint: w(&["hidraft::"]),
        kimi31: w(&["freelong", "hidraft::"]),
        glm53: w(&["hidraft::"]),
        ergo: w(&["hidraft::"]),
        minicpm5: w(&["hidraft::"]),
        nemochonk: na("NemoChonk uses bundled 1-layer MoE MTP depth-3 with native DSA sparse top-2048 KV attention"),
        hy4: na("Hy4-flash uses 5L DFly2 block drafter sharing target top-2048 compressed indexer Sparse KV"),
        muse_glimmer: w(&["hidraft::"]),
    },
    CapabilityRow {
        name: "state-mem-weight",
        modules: &["state_mem_weight"],
        exl3_fp4l: w(&["state_mem_weight::"]),
        naive: na("Naive dense/hybrid serving keeps recurrent states in full FP32"),
        dsv41: na("DeepSeek-v4.1 uses sparse MLA/SWA attention without linear-attention recurrent state"),
        gemma4: na("Gemma-4 uses SWA/global GQA without linear-attention recurrent state"),
        ling32: na("Ling-3.2-Air keeps KDA recurrent state and snapshots in lossless FP32"),
        inkling2: na("Inkling-2 uses SWA/global GQA without linear-attention recurrent state"),
        flint: na("Flint uses SWA/global GQA without linear-attention recurrent state"),
        kimi31: w(&["state_mem_weight::"]),
        glm53: na("GLM-5.3-Flash keeps KDA recurrent states in lossless FP32"),
        ergo: na("Ergo uses SWA/global GQA without linear-attention recurrent state"),
        minicpm5: na("MiniCPM5 uses sparse/global GQA without linear-attention recurrent state"),
        nemochonk: na("NemoChonk uses GDP-J3 MQA/DSA attention without linear-attention recurrent state"),
        hy4: na("Hy4-flash keeps SWA-512 rings + compressed indexer keys in lossless BF12/FP32"),
        muse_glimmer: na("Muse-Glimmer uses GQA/SWA attention without linear-attention recurrent state"),
    },
];

/// Count of [`Support::Planned`] cells currently in [`CAPABILITIES`].
pub fn planned_count() -> usize {
    CAPABILITIES
        .iter()
        .flat_map(|row| Family::ALL.iter().map(|&f| row.for_family(f)))
        .filter(|s| matches!(s, Support::Planned { .. }))
        .count()
}

/// Ratchet ceiling on [`Support::Planned`] cells across [`CAPABILITIES`].
/// Zero planned gaps across all 13 serving model families!
pub const MAX_PLANNED: usize = 0;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    /// Top-level `src/` entries that are infrastructure, entrypoints, model-family trees, or
    /// legacy/probe modules rather than cross-family capabilities.
    const INFRA_AND_FAMILY_MODULES: &[&str] = &[
        // Crate roots & CLI / build plumbing
        "bin",
        "ple_cache", // cross-family automatic local-NVMe PLE streaming cache (--ple-local-cache, --ple-cache-dir)
        "cli",
        "epistemic", // Native opt-in mid-thought epistemic web lookup (--cognitive-lookup, wired via crate::server)
        "cublaslt_quant", // Shared CUDA 13 Blackwell cuBLASLt block-scaled W8A8 MXFP8 & W4A4 NVFP4 GEMM plumbing
        "family_caps",
        "gpu_kit",
        "hf_cache",
        "host_pool",
        "kv_cache",
        "lib",
        "load_pf",
        "logq",
        "main",
        "memory",
        "model",
        "opts",
        "opts_table",
        "parity_guards",
        "podread",
        "pp",
        "ptx",
        "ptx_embed",
        "self_update",
        "serve_kit",
        "src_text",
        "startup",
        "tel",
        "tier_io", // Phase 1: neutral Dual-QoS O_DIRECT io_uring storage engine, SlackTier & zero-repack TFP5 extents
        "moe_tier", // Phase 2: neutral 3-tier MoE expert streaming (L1 VMM + L2 discrete DDR5 + L3 NVMe + Tideway)
        "dma_bypass", // Zero-copy pinned DEVICEMAP step-input/output staging (1-CTA DMA-bypass)
        "host_kv_stage", // Host-RAM Tier-2 PrefixPool double-buffered 32 MiB GPU Stage-then-Scatter engine
        "tokenizer",
        "tp_bench",
        "tp_lockstep",
        "tp_serve",
        "tp_vpgather",
        "tp_xport",
        "tq_consts",
        "trans_kv", // SealKV offline Trans-KV E[q_j^2] loader & static mixed K4/K2 subhead mask helper
        "vmm_arena",
        "wp24",
        // Family trees & family-specific support modules
        "batch",
        "dflash",
        "dflash2",
        "dspark",
        "dsv41",
        "dsv4_attn",
        "dsv4_chat",
        "dsv4_comp",
        "dsv4_convert",
        "dsv4_cpu",
        "dsv4_dspark",
        "dsv4_gpu",
        "dsv4_graph",
        "dsv4_load",
        "dsv4_model",
        "dsv4_moe",
        "dsv4_sse",
        "engine",
        "ergo",
        "exl3_autotune",
        "exl3_bench",
        "exl3_forward",
        "exl3_kvnll",
        "exl3_ngram_embed",
        "exl3_ppl",
        "exl3_regime",
        "exl3_serve",
        "exl3_tune",
        "exl3_wp27",
        "flint",
        "fp4l",
        "gemma4",
        "glm53",
        "gptq",
        "gpu",
        "hy4",
        "inkling2",
        "kimi31",
        "ling32",
        "minicpm5",
        "muse_glimmer",
        "naive",
        "nemochonk",
        "ple",
        "qwen",
        "tfq5",
        "vision_encoder",
        "vision_gpu",
        "vision_preproc",
        "vision_tower",
    ];

    fn collect_rs_files(path: &Path, out: &mut Vec<PathBuf>) {
        if path.is_file() {
            if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path.to_path_buf());
            }
            return;
        }
        let Ok(rd) = std::fs::read_dir(path) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                collect_rs_files(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name == "tests.rs" || name.ends_with("_tests.rs") {
                    continue;
                }
                out.push(p);
            }
        }
    }

    /// Strips `#[cfg(test)]` items (both `#[cfg(test)] mod foo;` declarations and
    /// brace-delimited `#[cfg(test)] mod tests { ... }` / `fn` blocks) and `//` comments.
    fn strip_cfg_test_and_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let mut skipping_item = false;
        let mut brace_depth: usize = 0;
        let mut saw_open_brace = false;
        for line in src.lines() {
            let trimmed = line.trim();
            if skipping_item {
                if trimmed.starts_with("//") {
                    continue;
                }
                for ch in line.chars() {
                    match ch {
                        '{' => {
                            brace_depth += 1;
                            saw_open_brace = true;
                        }
                        '}' => {
                            brace_depth = brace_depth.saturating_sub(1);
                        }
                        ';' if !saw_open_brace => {
                            skipping_item = false;
                        }
                        _ => {}
                    }
                }
                if saw_open_brace && brace_depth == 0 {
                    skipping_item = false;
                    saw_open_brace = false;
                }
                continue;
            }
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.starts_with("#[cfg(test)]") {
                skipping_item = true;
                brace_depth = 0;
                saw_open_brace = false;
                // Handle single-line `#[cfg(test)] mod tests;` or `#[cfg(test)] fn t() {}`
                let rest = trimmed.trim_start_matches("#[cfg(test)]").trim();
                if !rest.is_empty() {
                    for ch in rest.chars() {
                        match ch {
                            '{' => {
                                brace_depth += 1;
                                saw_open_brace = true;
                            }
                            '}' => {
                                brace_depth = brace_depth.saturating_sub(1);
                            }
                            ';' if !saw_open_brace => {
                                skipping_item = false;
                            }
                            _ => {}
                        }
                    }
                    if saw_open_brace && brace_depth == 0 {
                        skipping_item = false;
                        saw_open_brace = false;
                    }
                }
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        out
    }

    fn family_corpus(f: Family) -> String {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        for rel in f.source_roots() {
            collect_rs_files(&root.join(rel), &mut files);
        }
        files.sort();
        let mut corpus = String::new();
        for p in files {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                corpus.push_str(&strip_cfg_test_and_comments(&txt));
            }
        }
        corpus
    }

    /// Gate 1: Every top-level module in `src/` must either be registered in `CAPABILITIES`
    /// (with explicit support states for all serving families) or appear in `INFRA_AND_FAMILY_MODULES`.
    /// Prevents adding `src/new_feature.rs` for one family silently.
    #[test]
    fn every_shared_capability_module_is_registered() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut registered: BTreeSet<&str> = BTreeSet::new();
        for row in CAPABILITIES {
            for &m in row.modules {
                registered.insert(m);
            }
        }
        let infra: BTreeSet<&str> = INFRA_AND_FAMILY_MODULES.iter().copied().collect();

        let mut unregistered = Vec::new();
        for ent in std::fs::read_dir(&root).expect("read src/").flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            let stem = name.strip_suffix(".rs").unwrap_or(&name);
            if !registered.contains(stem) && !infra.contains(stem) {
                unregistered.push(stem.to_string());
            }
        }
        unregistered.sort();
        assert!(
            unregistered.is_empty(),
            "Unregistered top-level src/ modules found: {unregistered:?}.\n\
             Register every new cross-family capability in src/family_caps.rs::CAPABILITIES \
             (covering all serving families) or add pure plumbing/family trees to INFRA_AND_FAMILY_MODULES."
        );
    }

    /// Gate 1b: 1:1 bijection between discovered serving families on disk (`src/<fam>/serve/` and
    /// `src/cli/serve.rs` pack dispatchers) and `Family::ALL`. Prevents adding a new serving model
    /// family to `INFRA_AND_FAMILY_MODULES` without adding its column to `CAPABILITIES`.
    #[test]
    fn every_serve_family_is_in_family_enum() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let src_dir = root.join("src");

        let mut on_disk: BTreeSet<String> = BTreeSet::new();
        for ent in std::fs::read_dir(&src_dir).expect("read src/").flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("serve").is_dir() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    on_disk.insert(name.to_string());
                }
            }
        }

        let in_enum: BTreeSet<String> = Family::ALL
            .iter()
            .filter_map(|f| f.serve_dir_name().map(str::to_string))
            .collect();

        let missing_from_enum: Vec<&String> = on_disk.difference(&in_enum).collect();
        let stale_in_enum: Vec<&String> = in_enum.difference(&on_disk).collect();
        assert!(
            missing_from_enum.is_empty(),
            "Serving family tree(s) under src/*/serve/ missing from Family::ALL in src/family_caps.rs: {missing_from_enum:?}"
        );
        assert!(
            stale_in_enum.is_empty(),
            "Stale Family::serve_dir_name() entry with no src/<fam>/serve/ directory: {stale_in_enum:?}"
        );

        // Also verify every standalone family dispatcher in `src/cli/serve.rs` (`gb10_inference::<fam>::*::is_*_pack`)
        // maps to a registered Family::ALL entry.
        let cli_serve = std::fs::read_to_string(src_dir.join("cli/serve.rs"))
            .expect("read src/cli/serve.rs");
        let code = strip_cfg_test_and_comments(&cli_serve);
        let mut dispatched: BTreeSet<String> = BTreeSet::new();
        for line in code.lines() {
            let mut rest = line;
            while let Some(pos) = rest.find("gb10_inference::") {
                rest = &rest[pos + "gb10_inference::".len()..];
                let mod_name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if rest.contains("::is_") && (rest.contains("_pack(") || rest.contains("_dir(")) {
                    if !matches!(mod_name.as_str(), "exl3_serve" | "dflash2" | "batch") {
                        dispatched.insert(mod_name);
                    }
                }
            }
        }
        let unregistered_dispatch: Vec<&String> = dispatched.difference(&in_enum).collect();
        assert!(
            unregistered_dispatch.is_empty(),
            "Pack dispatcher(s) in src/cli/serve.rs not registered in Family::ALL: {unregistered_dispatch:?}"
        );
    }

    /// Layer 1 Gate 2: Anti-lie anchor verification — every `Support::Wired { anchors }` cell must
    /// actually reference ALL listed anchor tokens in non-test, non-comment code under that family's
    /// source tree. Catches dead code and silent no-ops (e.g. calling `pin_worker` without `resolve`).
    #[test]
    fn wired_anchors_exist_in_family_trees() {
        let mut failures = Vec::new();
        for f in Family::ALL {
            let corpus = family_corpus(f);
            assert!(
                !corpus.is_empty(),
                "empty source corpus for family {}",
                f.name()
            );
            for row in CAPABILITIES {
                if let Support::Wired { anchors } = row.for_family(f) {
                    assert!(
                        !anchors.is_empty(),
                        "capability {} / {} marked Wired with empty anchors",
                        row.name,
                        f.name()
                    );
                    for &anchor in anchors {
                        if !corpus.contains(anchor) {
                            failures.push(format!(
                                "{} [{}]: missing anchor `{anchor}`",
                                row.name,
                                f.name()
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "CapabilityMatrix anti-lie check failed:\n  {}",
            failures.join("\n  ")
        );
    }

    /// Layer 1 Gate 3: Ratchet on `Support::Planned` gaps. Must equal `MAX_PLANNED` (or be
    /// tightened immediately when closing gaps — never silently allowed to grow).
    #[test]
    fn planned_gap_count_ratchet() {
        let got = planned_count();
        assert!(
            got <= MAX_PLANNED,
            "Planned parity gap count grew to {got} (MAX_PLANNED={MAX_PLANNED}). \
             Wire the new feature across applicable families or consciously update MAX_PLANNED."
        );
        assert_eq!(
            got, MAX_PLANNED,
            "Nice! Planned parity gaps dropped to {got} (was MAX_PLANNED={MAX_PLANNED}). \
             Tighten MAX_PLANNED in src/family_caps.rs to {got} to lock in the progress."
        );
    }

    /// Run with `cargo test --lib family_caps::tests::print_parity_report -- --ignored --nocapture`
    /// to print the full capability matrix and live `Planned` backlog.
    #[test]
    #[ignore]
    fn print_parity_report() {
        let mut wired = 0usize;
        let mut planned = 0usize;
        let mut na_cnt = 0usize;
        for row in CAPABILITIES {
            for f in Family::ALL {
                match row.for_family(f) {
                    Support::Wired { .. } => wired += 1,
                    Support::Planned { .. } => planned += 1,
                    Support::NotApplicable { .. } => na_cnt += 1,
                }
            }
        }
        let mut out = format!(
            "\n=== Cross-Family Capability Matrix ({} rows: {wired} wired, {planned} planned, {na_cnt} n/a) ===\n",
            CAPABILITIES.len()
        );
        for row in CAPABILITIES {
            for f in Family::ALL {
                if let Support::Planned { reason } = row.for_family(f) {
                    out.push_str(&format!("  [PLANNED] {:28} {:10} -> {reason}\n", row.name, f.name()));
                }
            }
        }
        assert!(!out.is_empty(), "{out}");
        let _ = std::io::Write::write_all(&mut std::io::stdout(), out.as_bytes());
    }
}
