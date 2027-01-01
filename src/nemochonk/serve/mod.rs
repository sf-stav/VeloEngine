//! `nemochonk::serve` — Production OpenAI-compatible HTTP/SSE server & speculative worker for
//! Mistral 5 / NemoChonk (`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B`, BOTH stock OCP `MXFP4`
//! AND `VeloQ1` `TFP5` v5 packs).
//!
//! Speculation stack (active at **both** `temperature == 0` AND `temperature > 0` via Sun et al.
//! 2024 Exact Optimal Block Verification / Leviathan rejection sampling — never gated behind greedy!):
//!   1. Copy-Span + Copy-Record + Copy-Prefill + Suffix Automaton (`copy_span::`, `copy_record::`, `copy_prefill::`, `suffix_draft::`)
//!   2. Bundled 1-layer MoE `MTP` (`depth = 1..=3`, default `3`, BF16 KV, `mtp_reprobe::ReProbe`)

pub mod http;
pub(super) mod int_draft;
pub mod metrics;
pub mod policy;
pub mod sample;
mod sched;

use self::http::{router, AppState, HttpSettings};
use self::sample::RowSampleCfg;
use self::sched::{run_continuous_scheduler, WorkerCtx};
use crate::nemochonk::chat::tekken::TekkenTokenizer;
use crate::nemochonk::config::{
    is_nemochonk_dir, NemoChonkConfig, NemoChonkDenseDtype, NemoChonkKvDtype, NemoChonkMtpPrec,
};
use crate::nemochonk::dflash2::{Df2Lane, Df2Work, NemoChonkDFlash2};
use crate::nemochonk::gpu::weights::NemoChonkModelDev;
use crate::nemochonk::gpu::{NemoChonkKernels, NC_MAX_VERIFY};
use crate::nemochonk::model::scratch::NemoChonkScratch;
use crate::nemochonk::model::state::{NemoChonkKvSnapshot, NemoChonkState};
use crate::nemochonk::tp::launch::boot_head;
use crate::nemochonk::tp::shard::{NemoChonkMoeLayout, NemoChonkShard};
use crate::nemochonk::tp::xport::NemoChonkXport;
use crate::nemochonk::tp::TpOp;
use crate::nemochonk::vision::preproc::PreprocessedImage;
use crate::nemochonk::vision::tower::NemoChonkVisionTower;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

pub(super) mod tier_pool;

pub const DEFAULT_CTX: usize = 262_144;
pub const DEFAULT_MAX_TOKENS: usize = 65_536;
pub const PREFIX_CACHE_MAX_ENTRIES: usize = 128;
pub const PREFIX_CACHE_MAX_TOKENS: usize = 262_144;
pub const MAX_LANES: usize = 32;

pub fn is_nemochonk_pack(dir: &str) -> bool {
    is_nemochonk_dir(Path::new(dir))
}

#[derive(Clone, Copy, Debug)]
pub enum EndReason {
    Stop,
    Length,
    LoopDetected,
}

pub enum WorkerEvent {
    Admitted(usize),
    Logprob(crate::request_opts::TokenLogprob),
    Token(u32),
    Done(EndReason),
    Error(String),
}

pub struct Job {
    pub prompt_ids: Vec<u32>,
    pub images: Vec<PreprocessedImage>,
    /// Ordered `(image_idx, token_start, num_img_tokens)` spans for `[IMG]` replacement.
    pub image_spans: Vec<(usize, usize, usize)>,
    pub vl_digest: u64,
    pub max_new_tokens: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub sample: RowSampleCfg,
    pub eos_ids: Vec<u32>,
    pub think_budget: Option<usize>,
    pub schema: Option<Arc<crate::json_schema::SchemaMask>>,
    pub loop_detect: Option<(usize, usize)>,
    pub logprobs: Option<u8>,
    pub tx: mpsc::UnboundedSender<WorkerEvent>,
}

pub struct WorkerHandle {
    tx: mpsc::UnboundedSender<Job>,
    alive: Arc<AtomicBool>,
}

impl WorkerHandle {
    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    pub fn submit(&self, job: Job) -> std::result::Result<(), ()> {
        self.tx.send(job).map_err(|_| ())
    }
}

struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
        if std::thread::panicking() {
            crate::server::set_engine_dead("nemochonk worker thread panicked");
            exit_if_asked_when_dead();
        }
    }
}

/// The engine is DEAD: with `--exit-on-dead on`, end the process (70) so a service manager restarts it.
fn exit_if_asked_when_dead() {
    if crate::opts::var(crate::opt!("exit-on-dead")).map_or(false, |v| v != "0") {
        std::thread::sleep(std::time::Duration::from_millis(300)); // let the error events reach the clients
        crate::logq::flush_and_exit(std::time::Duration::from_millis(300), 70);
    }
}

pub struct Setup {
    pub settings: HttpSettings,
    pub tp: usize,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_dtype: NemoChonkKvDtype,
    pub speed_profile: crate::nemochonk::config::NemoChonkSpeedProfile,
    pub gdp_state_fp16: bool,
    pub prefill_quant: bool,
    pub moe_k_min: usize,
    pub relu2_tau: f32,
    pub dsa_idx_u8: bool,
    pub global_sam_on: bool,
    pub dense_dtype: NemoChonkDenseDtype,
    pub mtp_prec: NemoChonkMtpPrec,
    pub mtp_patch: Option<PathBuf>,
    pub moe_layout: NemoChonkMoeLayout,
    pub ep_mirror: bool,
    pub kv_parallel: String,
    pub prefix_on: bool,
    pub draft_dir: Option<PathBuf>,
    pub df2_block: Option<usize>,
    pub df2_norm_tap: bool,
    pub df2_cand_sel: bool,
    pub df2_tap_kind: Option<crate::nemochonk::model::Df2TapKind>,
    pub df2_dense_dtype: NemoChonkDenseDtype,
    pub df2_full_head: bool,
    pub df2_tree: Option<usize>,
    pub df2_tree_beam: usize,
    pub mtp_on: bool,
    pub mtp_depth: usize,
    pub mtp_depth_dynamic: bool,
    pub mtp_conf_stop: f32,
    pub graphs_on: bool,
    pub copy_on: bool,
    pub copy_prefill_on: bool,
    pub copy_prefill_max_rows: usize,
    pub suffix_on: bool,
    pub history_drafts_on: bool,
    pub host: String,
    pub port: u16,
}

pub fn default_sampling(dir: &Path) -> (f32, f32, usize) {
    // NemoChonk official defaults: temperature=1.0, top_p=1.0 (paired with min_p=0.005).
    crate::request_opts::load_gen_sampling_defaults(dir, 1.0, 1.0, 0)
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let _ = crate::inkling2::tp::shard::set_shard_balance_from_args(args)?;
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let cfg = NemoChonkConfig::from_dir(dir)?;
    let tok = TekkenTokenizer::from_dir(dir)?;

    let tp_asked: usize = crate::parse_tp_world(args).unwrap_or(1);
    let tp = match tp_asked {
        0 | 1 => 1,
        2 => 2,
        3 => 3,
        4 | 5 => 4,
        6 | 7 => 6,
        _ => 8,
    };

    let def_ctx = DEFAULT_CTX.min(cfg.max_position_embeddings);
    let max_seq_len = arg("--max-seq-len")
        .map(|s| s.parse::<usize>())
        .transpose()
        .context("--max-seq-len")?
        .unwrap_or(def_ctx)
        .min(cfg.max_position_embeddings);

    let kv_raw = arg("--kv-cache").or_else(|| crate::opts::lookup("kv-cache").and_then(crate::opts::get));
    let kv_dtype = match kv_raw.as_deref() {
        Some(s) if !s.eq_ignore_ascii_case("auto") => NemoChonkKvDtype::parse(s)?,
        _ => NemoChonkKvDtype::Fp8,
    };

    let speed_profile = crate::nemochonk::config::NemoChonkSpeedProfile::from_args(args)?;
    let gdp_state_fp16 = speed_profile.gdp_state_fp16_from_args(args);
    let prefill_quant = speed_profile.prefill_quant_from_args(args);
    let moe_k_min = speed_profile.moe_k_min_from_args(args);
    let relu2_tau = speed_profile.relu2_tau_from_args(args);
    let dsa_idx_u8 = speed_profile.dsa_idx_u8_from_args(args);
    let global_sam_on = crate::nemochonk::config::NemoChonkSpeedProfile::global_sam_from_args(args);
    let dense_raw = arg("--dense-dtype")
        .or_else(|| crate::opts::lookup("dense-dtype").and_then(crate::opts::get));
    let dense_dtype = match dense_raw.as_deref() {
        Some(s) if !s.eq_ignore_ascii_case("auto") => NemoChonkDenseDtype::parse(s)?,
        _ => match speed_profile {
            crate::nemochonk::config::NemoChonkSpeedProfile::Exact => NemoChonkDenseDtype::Bf12,
            crate::nemochonk::config::NemoChonkSpeedProfile::Balanced
            | crate::nemochonk::config::NemoChonkSpeedProfile::Max => NemoChonkDenseDtype::Balanced,
        },
    };
    let mtp_prec_raw = arg("--mtp-prec")
        .or_else(|| crate::opts::lookup("mtp-prec").and_then(crate::opts::get))
        .or_else(|| arg("--drafter-dtype"))
        .or_else(|| crate::opts::lookup("drafter-dtype").and_then(crate::opts::get));
    let mtp_prec = match mtp_prec_raw.as_deref() {
        Some(s) if !s.eq_ignore_ascii_case("auto") => NemoChonkMtpPrec::parse(s)?,
        _ => NemoChonkMtpPrec::Auto,
    };
    let mtp_patch = arg("--mtp-patch")
        .or_else(|| crate::opts::lookup("mtp-patch").and_then(crate::opts::get))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "unset")
        .map(PathBuf::from);
    let moe_layout_raw = arg("--moe-layout")
        .or_else(|| crate::opts::lookup("moe-layout").and_then(crate::opts::get));
    let moe_layout = NemoChonkMoeLayout::parse(moe_layout_raw.as_deref());
    let ep_mirror = args.iter().any(|a| a == "--ep-mirror")
        || crate::opts::lookup("ep-mirror").is_some_and(crate::opts::on)
        || matches!(
            arg("--ep-mirror").map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "on" | "true" | "yes")
        );
    let kv_parallel = arg("--kv-parallel")
        .or_else(|| crate::opts::lookup("kv-parallel").and_then(crate::opts::get))
        .unwrap_or_else(|| "auto".into());

    let prefix_on = !matches!(
        arg("--prefix-cache")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let spec_src = crate::opt_or_arg(args, "--spec-source")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "auto".into());
    let mtp_raw = crate::opts::lookup("mtp")
        .and_then(crate::opts::get)
        .or_else(|| arg("--mtp"))
        .unwrap_or_else(|| "auto".into());
    let spec_enabled = !matches!(
        mtp_raw.trim().to_ascii_lowercase().as_str(),
        "off" | "0" | "false" | "none"
    ) && !matches!(spec_src.as_str(), "off" | "none");
    let draft_dir = if spec_enabled && !matches!(spec_src.as_str(), "mtp") {
        crate::opt_or_arg(args, "--draft-dir")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(|s| crate::nemochonk::dflash2::NemoChonkDFlash2Config::resolve_dir(Path::new(&s)))
    } else {
        None
    };
    let df2_block = arg("--df2-block")
        .and_then(|s| s.parse::<usize>().ok())
        .map(|b| b.clamp(2, 16));
    let df2_norm_tap = matches!(
        crate::opt_or_arg(args, "--df2-norm-tap")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1" | "on" | "true" | "yes")
    );
    let df2_tap_kind = crate::opt_or_arg(args, "--df2-tap-mode")
        .as_deref()
        .and_then(crate::nemochonk::model::Df2TapKind::parse_override);
    let df2_cand_sel = !matches!(
        crate::opt_or_arg(args, "--df2-cand-sel")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    );
    let df2_dtype_raw = crate::opt_or_arg(args, "--df2-dtype");
    let df2_dense_dtype = match df2_dtype_raw.as_deref() {
        Some(s) if !s.eq_ignore_ascii_case("auto") => NemoChonkDenseDtype::parse(s)?,
        _ => NemoChonkDenseDtype::Bf12,
    };
    let df2_full_head = args.iter().any(|a| a == "--df2-full-head")
        || crate::opt_or_arg(args, "--df2-full-head")
            .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false);
    let df2_tree = match crate::opt_or_arg(args, "--df2-tree")
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false" | "no") => Some(0),
        Some("1" | "on" | "true" | "yes") => Some(10),
        Some("auto") | None => {
            if args.iter().any(|a| a == "--df2-tree") {
                Some(10)
            } else {
                None
            }
        }
        Some(v) => v.parse::<usize>().ok().map(|n| n.clamp(2, 16)),
    };
    let df2_tree_beam = 3usize;
    let mtp_on = spec_enabled
        && cfg.mtp.is_some()
        && !matches!(spec_src.as_str(), "dflash2" | "df2");
    let default_depth = cfg.mtp.as_ref().map_or(3, |m| m.depth.max(7).clamp(1, 7));
    let mtp_depth = arg("--mtp-depth")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_depth)
        .clamp(1, 7);
    let mtp_depth_mode_raw = arg("--mtp-depth-mode")
        .or_else(|| crate::opts::lookup("mtp-depth-mode").and_then(crate::opts::get));
    let mtp_depth_dynamic = !matches!(
        mtp_depth_mode_raw.as_deref().map(str::trim),
        Some(s) if s.eq_ignore_ascii_case("fixed")
    );
    let mtp_conf_stop = arg("--mtp-conf-stop")
        .or_else(|| crate::opts::lookup("mtp-conf-stop").and_then(crate::opts::get))
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.25)
        .clamp(0.0, 0.99);

    let graphs_on = !args.iter().any(|a| a == "--no-cuda-graph" || a == "--no-decode-graphs")
        && !crate::opts::on(crate::opt!("no-decode-graphs"));
    let copy_on = !matches!(
        crate::opt_or_arg(args, "--copy-span")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let copy_prefill_on = copy_on
        && matches!(
            crate::opt_or_arg(args, "--copy-span-prefill")
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        );
    let copy_prefill_max_rows = crate::opt_or_arg(args, "--copy-span-prefill-max-rows")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(crate::copy_prefill::CPV_MAX_ROWS_DEFAULT)
        .clamp(32, 512);
    let suffix_on = !matches!(
        crate::opt_or_arg(args, "--suffix-drafter")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let history_drafts_on = !matches!(
        crate::opt_or_arg(args, "--history-drafts")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let loop_detect = crate::ling32::serve::parse_loop_detect(args)?;
    let (temperature, top_p, top_k) = default_sampling(dir);
    let eos_ids = crate::request_opts::load_eos_token_ids(dir, &[tok.special_ids.eos]);

    let default_max_tokens = arg("--max-tokens")
        .and_then(|s| s.parse().ok())
        .or(Some(DEFAULT_MAX_TOKENS));

    let settings = HttpSettings {
        model_name: crate::server::resolve_model_name(
            arg("--model-name").as_deref(),
            arg("--served-model-name").as_deref(),
            model_dir,
        ),
        has_vision: cfg.vision.is_some(),
        max_seq_len,
        default_max_tokens,
        temperature,
        top_p,
        top_k,
        default_min_p: 0.005,
        eos_ids,
        loop_detect,
        default_think_budget: crate::opt_or_arg(args, "--think-budget")
            .and_then(|s| s.parse::<usize>().ok()),
        reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults::from_args(args),
    };

    let max_batch = arg("--max-batch")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(MAX_LANES)
        .clamp(1, MAX_LANES);

    Ok(Setup {
        settings,
        tp,
        max_batch,
        max_seq_len,
        kv_dtype,
        speed_profile,
        gdp_state_fp16,
        prefill_quant,
        moe_k_min,
        relu2_tau,
        dsa_idx_u8,
        global_sam_on,
        dense_dtype,
        mtp_prec,
        mtp_patch,
        moe_layout,
        ep_mirror,
        kv_parallel,
        prefix_on,
        draft_dir,
        df2_block,
        df2_norm_tap,
        df2_cand_sel,
        df2_tap_kind,
        df2_dense_dtype,
        df2_full_head,
        df2_tree,
        df2_tree_beam,
        mtp_on,
        mtp_depth,
        mtp_depth_dynamic,
        mtp_conf_stop,
        graphs_on,
        copy_on,
        copy_prefill_on,
        copy_prefill_max_rows,
        suffix_on,
        history_drafts_on,
        host: arg("--host").unwrap_or_else(|| "0.0.0.0".into()),
        port: arg("--port").and_then(|s| s.parse().ok()).unwrap_or(9000),
    })
}

pub(super) fn hash_prefix_tokens(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    if h == 0 { 1 } else { h }
}

pub fn run(args: &[String], model_dir: &str) -> Result<()> {
    let su = setup(args, model_dir)?;
    NemoChonkKernels::set_global_runtime_profile(su.gdp_state_fp16, su.prefill_quant);
    NemoChonkKernels::set_global_max_profile_knobs(su.moe_k_min, su.relu2_tau, su.dsa_idx_u8);
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("nemochonk"));
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::family_defaults::record_family(
        "nemochonk",
        su.tp,
        vec![
            crate::family_defaults::resolved("speed-profile", su.speed_profile.as_str()),
            crate::family_defaults::resolved("kv-cache", su.kv_dtype.as_str()),
            crate::family_defaults::resolved("dense-dtype", su.dense_dtype.as_str()),
            crate::family_defaults::resolved("gdp-state", if su.gdp_state_fp16 { "fp16" } else { "fp32" }),
            crate::family_defaults::resolved("prefill-dtype", if su.prefill_quant { "quant" } else { "bf16" }),
            crate::family_defaults::resolved("moe-k-min", &su.moe_k_min.to_string()),
            crate::family_defaults::resolved("dsa-idx-u8", if su.dsa_idx_u8 { "on" } else { "off" }),
            crate::family_defaults::resolved("global-sam", if su.global_sam_on { "on" } else { "off" }),
            crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
            crate::family_defaults::resolved("mtp-depth", &su.mtp_depth.to_string()),
        ],
    );
    crate::boot_report::notice(&format!(
        "nemochonk --speed-profile {} (dense={}, gdp-state={}, prefill-dtype={}, moe-k-min={}, dsa-idx-u8={}, global-sam={})",
        su.speed_profile.as_str(),
        su.dense_dtype.as_str(),
        if su.gdp_state_fp16 { "fp16" } else { "fp32" },
        if su.prefill_quant { "quant" } else { "bf16" },
        su.moe_k_min,
        if su.dsa_idx_u8 { "on" } else { "off" },
        if su.global_sam_on { "on" } else { "off" },
    ));
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?}: Kelly-Stall admission + Sarathi chunking active"
    ));

    let dir = Path::new(model_dir);
    let tok = Arc::new(TekkenTokenizer::from_dir(dir)?);

    let (dev, mut model, xport, mut tp_coord, df2_loaded) = if su.tp >= 2 {
        let boot = boot_head(
            args,
            dir,
            su.tp,
            su.mtp_on,
            su.dense_dtype,
            su.mtp_prec,
            su.mtp_patch.as_deref(),
            su.moe_layout,
            su.ep_mirror,
            su.draft_dir.as_deref(),
            su.df2_dense_dtype,
            su.df2_block,
            su.df2_norm_tap,
            su.df2_cand_sel,
            su.df2_tap_kind,
            su.graphs_on,
        )?;
        crate::boot_report::notice(&format!("nemochonk TP={}: {}", su.tp, boot.describe));
        (boot.dev, boot.model, boot.xport, Some(boot.coord), boot.df2)
    } else {
        let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
        let cfg = NemoChonkConfig::from_dir(dir)?;
        let shard = NemoChonkShard::build_with_mirror(&cfg, 1, 0, su.moe_layout, su.ep_mirror)?;
        let mut model = NemoChonkModelDev::load_staged_with_mtp_prec(
            &dev, dir, &cfg, &shard, su.dense_dtype, su.mtp_prec, su.mtp_on,
        )?;
        model.refresh_draft_head_for_opt(&dev, dir)?;
        if let Some(pp) = su.mtp_patch.as_deref() {
            model.apply_mtp_patch(&dev, pp, su.dense_dtype, su.mtp_prec)?;
        }
        let df2_opt = if let Some(dd) = su.draft_dir.as_deref() {
            model.ensure_draft_head(&dev, dir)?;
            Some(NemoChonkDFlash2::load(
                dd,
                &cfg,
                &dev,
                0,
                1,
                su.df2_dense_dtype,
                su.graphs_on,
                su.df2_norm_tap,
                su.df2_cand_sel,
                su.df2_block,
                su.df2_tap_kind,
            )?)
        } else {
            None
        };
        let xport = NemoChonkXport::solo(cfg.dim + cfg.moe.expert_latent_dim);
        (dev, model, xport, None, df2_opt)
    };
    crate::memwatch::phase("nemochonk:loaded");

    let helix_world = crate::nemochonk::model::state::resolve_helix_world(
        &su.kv_parallel,
        xport.world,
        su.max_seq_len,
        xport.a2a_ready(),
    )?;
    if xport.world > 1 {
        crate::boot_report::notice(&format!(
            "nemochonk --kv-parallel={} -> helix_world={} (kv_cap={})",
            su.kv_parallel,
            helix_world,
            crate::nemochonk::model::state::helix_local_cap(su.max_seq_len, helix_world)
        ));
    }

    let kernels = NemoChonkKernels::load(&dev)?;
    if tp_coord.is_some() {
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
    }
    let mut scratch = NemoChonkScratch::alloc_with_helix(
        &dev,
        &model.cfg,
        &model.shard,
        su.max_seq_len,
        helix_world,
    )?;
    scratch.ensure_mtp_3tap(&dev, &model)?;
    scratch.init_output_cs(kernels, &model)?;
    let mut df2_bundle: Option<(NemoChonkDFlash2, Df2Work, Vec<Option<Df2Lane>>)> = match df2_loaded {
        Some(df2) => {
            let dfw = df2.new_work(&model, scratch.max_m)?;
            let dfl = df2.new_lazy_slots(su.max_batch);
            Some((df2, dfw, dfl))
        }
        None => None,
    };
    crate::memwatch::phase("nemochonk:scratch");
    let (mut seq_slots, vmm_pool) = NemoChonkState::alloc_serve_slots_ex(
        &dev,
        &model.cfg,
        &model.shard,
        su.max_batch,
        su.max_seq_len,
        su.kv_dtype,
        su.mtp_on,
        true,
        helix_world,
    )?;
    crate::memwatch::phase("nemochonk:kv");
    model.prepack_cublaslt_weights(kernels)?;
    seq_slots[0].apply_l2_pin(&dev, kernels);
    if let Some(c) = tp_coord.as_mut() {
        let digest = vmm_pool.as_ref().map_or(0, |p| p.boot_digest());
        c.broadcast(&TpOp::VmmBootAgree { digest })?;
    }
    crate::kv_vmm::bind_notice();

    crate::uma_mem::trim(&dev);
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[3, 4, 13, 14], "nemochonk")?;

    metrics::mark_start();
    metrics::set(&metrics::SERVING, 1);
    metrics::set(&metrics::WORLD, su.tp as u64);
    metrics::set(&metrics::PREFIX_ON, if su.prefix_on { 1 } else { 0 });
    crate::metrics::kv_pool_init(su.max_batch, su.max_seq_len);
    {
        if let Some(pool) = vmm_pool.as_ref() {
            crate::metrics::kv_pool_add_bytes(0, pool.pool_bytes() as u64);
            crate::metrics::kv_pool_add_bytes(1, 0);
            crate::metrics::kv_pool_add_bytes(2, 0);
        } else {
            let (trunk_b, idx_b, mtp_b) = seq_slots[0].kv_allocated_bytes();
            crate::metrics::kv_pool_add_bytes(0, trunk_b);
            crate::metrics::kv_pool_add_bytes(1, idx_b);
            crate::metrics::kv_pool_add_bytes(2, mtp_b);
        }
    }

    let model_dir_owned: PathBuf = dir.to_path_buf();
    let tok_bytes = std::fs::read(dir.join("tekken.json")).unwrap_or_default();
    let vocab_sz = model.cfg.vocab_size as u32;
    let copy_on = su.copy_on;
    let copy_prefill_on = su.copy_prefill_on;
    let copy_prefill_max_rows = su.copy_prefill_max_rows;
    let suffix_on = su.suffix_on;
    let global_sam_on = su.global_sam_on;
    let history_drafts_on = su.history_drafts_on;
    let prefix_on = su.prefix_on;
    let df2_full_head = su.df2_full_head;
    let has_mtp_3tap = model.has_mtp_3tap();
    let has_df2_boot = df2_bundle.is_some();
    let df2_block_boot = df2_bundle.as_ref().map_or(su.df2_block.unwrap_or(16), |(d, _, _)| d.block);
    let df2_tree_nodes = if let Some((d, _, _)) = df2_bundle.as_ref() {
        su.df2_tree.unwrap_or_else(|| {
            // DWarp-v2.5 (v25=true, ub_scales+prot) and shorter-block candidate-selector drafters
            // win with an 8-node tree (+12% C1 / +26% acc/round verified on silicon); non-v25
            // block-16 diffusion drafters use adaptive linear chains unless --df2-tree is set.
            if (d.v25.is_some() || d.block < 16) && d.cfg.selector_top_k >= 32 && d.use_cand_sel {
                8
            } else {
                0
            }
        })
    } else {
        0
    };
    let df2_tree_beam = su.df2_tree_beam;
    let mtp_on = su.mtp_on;
    let mtp_depth = su.mtp_depth;
    let mtp_depth_dynamic = su.mtp_depth_dynamic;
    let mtp_conf_stop = su.mtp_conf_stop;
    let graphs_on = su.graphs_on;
    let max_batch = su.max_batch;
    let max_seq_len = su.max_seq_len;
    let kv_dtype = su.kv_dtype;

    let tok_worker = Arc::clone(&tok);
    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<Job>();
    let alive = Arc::new(AtomicBool::new(true));
    let alive_worker = alive.clone();

    std::thread::Builder::new()
        .name("nemochonk-gpu-worker".into())
        .spawn(move || {
            let _guard = AliveGuard(alive_worker);
            let _ = dev.bind_to_thread();
            let _ = kernels.ptx.bind_ctx();
            crate::memwatch::record_current_cuda_ctx();
            crate::cpu_affinity::ensure_worker_mask(&[3, 4, 13, 14]);
            let worker_core = crate::cpu_affinity::resolve(crate::cpu_affinity::AffinityMode::Auto)
                .ok()
                .and_then(|(cpus, _)| cpus)
                .and_then(|v| v.into_iter().find(|c| !matches!(c, 3 | 4 | 13 | 14)))
                .unwrap_or(5);
            crate::net::pin_thread(worker_core as i32);
            if tp_coord.is_some() {
                crate::kv_vmm::note_tp_role();
            }

            crate::copy_prefill::set_max_rows(copy_prefill_max_rows);
            crate::copy_prefill::set_state(if copy_prefill_on {
                crate::copy_prefill::State::On
            } else {
                crate::copy_prefill::State::NotAsked
            });

            let mut copy_rec = if copy_on && history_drafts_on {
                let ident = crate::copy_record::Identity::from_tokenizer_bytes(&tok_bytes, vocab_sz);
                Some(crate::copy_record::CopyRecord::memory(ident, 16 << 20, false))
            } else {
                None
            };

            let reprobe_on = crate::opts::var(crate::opt!("mtp-reprobe"))
                .map_or(true, |v| !v.eq_ignore_ascii_case("off"));
            let reprobe_cfg = if crate::opts::var(crate::opt!("mtp-reprobe-drill")).is_ok() {
                crate::mtp_reprobe::ReProbeCfg::drill()
            } else {
                crate::mtp_reprobe::ReProbeCfg::default()
            };
            let mut pfx_cap = crate::prefix_pool::cap_bytes_from_opts_with_vram(
                32,
                crate::memwatch::is_integrated_uma(),
                crate::memwatch::device_available_bytes(),
                14u64 << 30,
                12u64 << 30,
            );
            if prefix_on && pfx_cap > 0 {
                let gib = 1024.0 * 1024.0 * 1024.0;
                if crate::memwatch::is_integrated_uma() {
                    let uma_cap = crate::prefix_pool::auto_cap_uma_bytes_live(pfx_cap, 2u64 << 30);
                    let floor_b = crate::prefix_pool::uma_effective_floor_bytes_live();
                    if uma_cap < pfx_cap {
                        crate::boot_report::notice(&format!(
                            "nemochonk Tier-1 UMA prefix pool auto-capped to {:.1} GiB for host headroom \
                             (eviction floor {:.1} GiB MemAvailable; override with --prefix-pool-gb N or --prefix-pool-floor-gb G)",
                            uma_cap as f64 / gib,
                            floor_b as f64 / gib,
                        ));
                        pfx_cap = uma_cap;
                    } else {
                        crate::boot_report::notice(&format!(
                            "nemochonk Tier-1 UMA prefix pool: {:.1} GiB \
                             (eviction floor {:.1} GiB MemAvailable via --prefix-pool-floor-gb / --mem-watchdog-gb)",
                            pfx_cap as f64 / gib,
                            floor_b as f64 / gib,
                        ));
                    }
                } else if crate::opts::lookup("prefix-pool-gb").and_then(crate::opts::get).is_none() {
                    crate::boot_report::notice(&format!(
                        "nemochonk Tier-1 GPU prefix pool auto-capped to {:.1} GiB for discrete VRAM headroom",
                        pfx_cap as f64 / gib,
                    ));
                }
            }
            let mut prefix_pool: crate::prefix_pool::Pool<(u64, u64, NemoChonkKvSnapshot)> =
                crate::prefix_pool::Pool::new(pfx_cap);
            let mut tier = self::tier_pool::TierMgr::from_opts(
                &model.cfg,
                max_batch,
                max_seq_len,
                xport.world,
                xport.rank,
                prefix_on,
                model.shard.gdp_hn,
            );
            let mut vision_tower: Option<NemoChonkVisionTower> = None;
            let graph_cap = if crate::memwatch::is_integrated_uma() { 512 } else { 128 };
            let mut graphs = crate::cuda_graph::GraphCache::new(graph_cap);
            let spec_lanes_mode = self::policy::SpecLanesMode::from_cli();
            let spec_policy = self::policy::SpecPolicy::new(40.0, 2.2, 1.5);
            let int_tbl = self::int_draft::NcAsciiIntTable::build(&tok_worker);

            let mut global_sam = global_sam_on.then(|| crate::suffix_draft::SuffixAutomaton::new(131_072));

            let mut ctx = WorkerCtx {
                dev: &dev,
                k: kernels,
                model: &model,
                xport: &xport,
                sc: &mut scratch,
                slots: &mut seq_slots,
                vmm_pool: vmm_pool.as_ref(),
                df2_bundle: &mut df2_bundle,
                df2_full_head,
                df2_tree_nodes,
                df2_tree_beam,
                tp_coord: &mut tp_coord,
                vision_tower: &mut vision_tower,
                graphs: &mut graphs,
                model_dir: &model_dir_owned,
                tok: &tok_worker,
                prefix_pool: &mut prefix_pool,
                tier: &mut tier,
                copy_rec: &mut copy_rec,
                global_sam: &mut global_sam,
                reprobe_cfg: &reprobe_cfg,
                reprobe_on,
                engine_ema_plain: 0.0,
                max_batch,
                max_seq_len,
                kv_dtype,
                prefix_on,
                mtp_on,
                mtp_depth,
                mtp_depth_dynamic,
                mtp_conf_stop,
                graphs_on,
                copy_on,
                copy_prefill_on,
                copy_prefill_max_rows,
                suffix_on,
                sched_pol,
                chunk_mode,
                spec_lanes_mode,
                spec_policy,
                int_tbl,
            };
            run_continuous_scheduler(&mut ctx, &mut job_rx);

            if let Some(c) = ctx.tp_coord.as_mut() {
                let _ = c.broadcast(&TpOp::Shutdown);
            }
            drop(ctx);
            drop(df2_bundle);
            drop(seq_slots);
            drop(vmm_pool);
        })?;

    let worker = Arc::new(WorkerHandle { tx: job_tx, alive });
    let otel_sink = crate::otel::sink_from_args(
        args,
        &su.settings.model_name,
        (su.tp >= 2).then_some(su.tp as u32),
    )?;
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let mtp_tag = if has_mtp_3tap { "mtp3t" } else { "mtp" };
    let spec_label = if has_df2_boot && su.mtp_on {
        let df_part = if df2_tree_nodes >= 2 {
            format!("dflash2(b={df2_block_boot},tree={df2_tree_nodes}x{df2_tree_beam})")
        } else {
            format!("dflash2(b={df2_block_boot})")
        };
        let mtp_part = if su.mtp_depth_dynamic {
            format!("{mtp_tag}1-{}(dyn)", su.mtp_depth)
        } else {
            format!("{mtp_tag}{}", su.mtp_depth)
        };
        format!("hybrid({df_part}+{mtp_part})+block-verify+copy+suffix")
    } else if has_df2_boot {
        if df2_tree_nodes >= 2 {
            format!("dflash2(b={df2_block_boot},tree={df2_tree_nodes}x{df2_tree_beam})+block-verify+copy+suffix")
        } else {
            format!("dflash2(b={df2_block_boot})+block-verify+copy+suffix")
        }
    } else if su.mtp_on {
        if su.mtp_depth_dynamic {
            format!("{mtp_tag}1-{}(dyn)+block-verify+copy+suffix", su.mtp_depth)
        } else {
            format!("{mtp_tag}{}+block-verify+copy+suffix", su.mtp_depth)
        }
    } else if su.copy_on {
        "copy+suffix".to_string()
    } else {
        "plain".to_string()
    };
    let _ = NC_MAX_VERIFY;

    let app = Arc::new(AppState {
        settings: su.settings.clone(),
        tok,
        worker,
        created,
        otel: otel_sink.clone(),
    });

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?;
    rt.block_on(async move {
        if let Some(sink) = otel_sink {
            tokio::spawn(crate::otel::run_sender(sink));
        }
        let addr = crate::server::http_bind_addr(su.port).unwrap_or_else(|_| {
            format!("{}:{}", su.host, su.port)
                .parse()
                .unwrap_or_else(|_| std::net::SocketAddr::from(([0, 0, 0, 0], su.port)))
        });
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind {addr}"))?;
        crate::boot_report::serving(&crate::boot_report::ServingLine {
            family: "nemochonk",
            model: &su.settings.model_name,
            tp: su.tp as u32,
            ctx: su.max_seq_len,
            batch: su.max_batch,
            kv: su.kv_dtype.as_str(),
            prefix: if su.prefix_on { "on" } else { "off" },
            mtp: if su.mtp_on { "on" } else { "off" },
            spec: &spec_label,
            port: su.port,
            url: format!("http://{addr}"),
        });
        crate::kv_vmm::bind_notice();
        axum::serve(listener, router(app))
            .tcp_nodelay(true)
            .await
            .context("axum serve")
    })
}
