//! `glm53::serve` — Production OpenAI-compatible HTTP/SSE server & speculative worker for
//! **both** GLM-5.3 (`GlmMoeDsaForCausalLM`, `model_type: "glm_moe_dsa"`) and
//! GLM-5.3-Flash (`Glm5NextForConditionalGeneration`, `model_type: "glm5_next"`).
//!
//! Speculation stack (active at **both** `temperature == 0` AND `temperature > 0` via exact
//! Leviathan rejection sampling — never gated behind greedy!):
//!   1. External DSpark (`RedHatAI/GLM-5.3-{Flash-,}speculator.dspark`) OR DFlash2 (`incoai/GLM-5.3-{Flash-,}DFlash2`)
//!   2. Bundled NextN MTP (`L78` on GLM-5.3, `L45` single-stream on GLM-5.3-Flash) + `mtp_reprobe::ReProbe`
//!   3. Tier-1 / Tier-2 Copy-Span (`copy_span::`, `copy_record::`, `copy_prefill::`) + `suffix_draft::`

pub mod http;
pub mod metrics;
pub mod sample;
mod sched;
pub(crate) mod tier_pool;

use self::http::{router, AppState, HttpSettings};
use self::sched::{run_continuous_scheduler, WorkerCtx};
use crate::glm53::config::{CoreView, Glm53Config};
use crate::glm53::drafter::litetree::{LiteTreeLogger, LiteTreeMode};
use crate::glm53::drafter::{DrafterKvSlot, DrafterKvSnapshot, DrafterWorkspace, Glm53Drafter};
use crate::glm53::gpu::weights::{DenseDtype, Glm53Weights};
use crate::glm53::model::scratch::{Glm53Scratch, MAX_M};
use crate::glm53::model::state::{Glm53SequenceState, KvMode, KvSnapshot};
use crate::glm53::model::{Glm53Engine, RowSampleCfg};
use crate::glm53::pack::Glm53Pack;
use crate::glm53::tok::load_tokenizer;
use crate::glm53::tp::launch::boot_head;
use crate::glm53::tp::shard::Glm53Shard;
use crate::glm53::tp::xport::Glm53Xport;
use crate::glm53::tp::TpOp;
use crate::glm53::vision::preproc::{PreparedImage, DEFAULT_MAX_IMAGE_TOKENS};
use crate::glm53::vision::tower::Glm53VisionTower;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

pub const DEFAULT_CTX_TP1: usize = 262_144;
pub const DEFAULT_CTX_TP_MULTI: usize = 262_144;
pub const PREFIX_CACHE_MAX_ENTRIES: usize = 32;
pub const PREFIX_CACHE_MIN_TOKENS: usize = 256;
pub const PREFIX_CACHE_MAX_TOKENS: usize = 262_144;
pub const MAX_LANES: usize = 32;

pub fn is_glm53_pack(dir: &str) -> bool {
    Glm53Config::is_glm53_dir(Path::new(dir))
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
    pub images: Vec<PreparedImage>,
    pub vl_digest: u64,
    pub vis_pos_map: Option<Vec<i32>>,
    pub max_new_tokens: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub sample: RowSampleCfg,
    pub seed: u64,
    pub eos_ids: Vec<u32>,
    pub think_budget: Option<usize>,
    pub schema: Option<Arc<crate::json_schema::SchemaMask>>,
    pub loop_detect: Option<(usize, usize)>,
    pub logprobs: Option<u8>,
    pub prefix_ckpt_positions: Vec<usize>,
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
    }
}

pub struct Setup {
    pub settings: HttpSettings,
    pub core_view: Option<CoreView>,
    pub tp: usize,
    pub max_batch: usize,
    pub max_seq_len: usize,
    pub kv_mode: KvMode,
    pub prefix_on: bool,
    pub mtp_on: bool,
    pub mtp_depth: usize,
    pub draft_dir: Option<PathBuf>,
    pub nvfp4_drafter: bool,
    pub litetree_mode: LiteTreeMode,
    pub litetree_dir: Option<PathBuf>,
    pub log_litetree_path: Option<PathBuf>,
    pub dense_dtype: DenseDtype,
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
    // Official GLM-5.3 / GLM-5.3-Flash generation_config.json defaults: temperature=1.0, top_p=0.95
    crate::request_opts::load_gen_sampling_defaults(dir, 1.0, 0.95, 0)
}

/// Parse and strictly validate `--tp <N>` upfront before hashing/shipping shards.
pub(crate) fn parse_glm53_tp_world(args: &[String]) -> Result<usize> {
    let tp_asked: usize = crate::parse_tp_world(args).unwrap_or(1);
    anyhow::ensure!(
        matches!(tp_asked, 1 | 2 | 3 | 4 | 6 | 8),
        "GLM-5.3 / GLM-5.3-Flash supports --tp 1, 2, 3, 4, 6, or 8 (got --tp {tp_asked})"
    );
    Ok(tp_asked)
}

/// Compute post-MoE UMA/VRAM headroom that `moe-tier` L1 auto-sizing MUST leave free so
/// subsequent allocations (`Glm53Scratch`, drafter weights + workspace + KV rings, `Glm53` KV/state,
/// internal tier metadata/QoS slack, and `memwatch` boot headroom) fit cleanly without failing `check_boot_kv_fit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_post_moe_vram_reserve_bytes(
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    max_batch: usize,
    max_seq_len: usize,
    kv_mode: KvMode,
    mtp_on: bool,
    lazy_vmm: bool,
    draft_dir: Option<&Path>,
    is_uma: bool,
    total_vram_bytes: u64,
    boot_headroom_bytes: u64,
) -> u64 {
    let vmm_mode = if lazy_vmm {
        Some(crate::kv_vmm::Mode::Lazy)
    } else {
        None
    };
    let init_n = if lazy_vmm { max_batch.max(1) } else { 1 };
    let kv_b = Glm53SequenceState::estimate_boot_bytes_for_mode(
        cfg,
        shard,
        max_batch,
        max_seq_len,
        kv_mode,
        mtp_on,
        vmm_mode,
    );
    let drafter_b = draft_dir.map_or(0, |dd| {
        DrafterKvSlot::estimate_boot_overhead_bytes(
            dd,
            shard.world,
            shard.vocab_local(),
            init_n,
            max_seq_len,
        )
    });
    let moe_i = if cfg.pack_format.is_tfq5 && shard.world <= 1 {
        cfg.moe_intermediate_size
    } else if cfg.pack_format.is_tfq5 {
        shard.shared_inter_local()
    } else {
        cfg.moe_intermediate_size
    };
    let scratch_b = Glm53Scratch::estimate_bytes(cfg, shard, max_seq_len, moe_i);
    // Margin for S3FIFO/DualQos host/UMA pinned buffers, VMM page tables, and CUDA graph capture workspace.
    const TIER_AND_GRAPH_SLACK: u64 = 5u64 << 30;
    let needed = kv_b
        .saturating_add(drafter_b)
        .saturating_add(scratch_b)
        .saturating_add(boot_headroom_bytes)
        .saturating_add(TIER_AND_GRAPH_SLACK);
    needed.max(crate::moe_tier::opts::default_vram_reserve_bytes(is_uma, total_vram_bytes))
}

pub(crate) fn compute_live_post_moe_reserve_bytes(
    cfg: &Glm53Config,
    shard: &Glm53Shard,
    su: &Setup,
    draft_dir: Option<&Path>,
) -> u64 {
    let is_uma = crate::memwatch::is_integrated_uma();
    let total_vram = if is_uma {
        crate::memwatch::mem_available_bytes().unwrap_or(64u64 << 30)
    } else {
        crate::memwatch::device_mem_info().map_or(16u64 << 30, |(_, t)| t)
    };
    let lazy_vmm = crate::kv_vmm::mode_from_opts().is_some();
    let headroom = crate::memwatch::default_boot_headroom_bytes(shard.world <= 1);
    estimate_post_moe_vram_reserve_bytes(
        cfg,
        shard,
        su.max_batch,
        su.max_seq_len,
        su.kv_mode,
        su.mtp_on,
        lazy_vmm,
        draft_dir,
        is_uma,
        total_vram,
        headroom,
    )
}

pub fn setup(args: &[String], model_dir: &str) -> Result<Setup> {
    let arg = |f: &str| crate::arg_value(args, f).map(str::to_string);
    let dir = Path::new(model_dir);
    let core_view = CoreView::parse(
        crate::opts::lookup("glm53-core-view")
            .and_then(crate::opts::get)
            .or_else(|| arg("--glm53-core-view"))
            .as_deref(),
    )?;
    let cfg = Glm53Config::load(dir, core_view)?;

    let tp = parse_glm53_tp_world(args)?;

    let def_ctx = if tp >= 2 {
        DEFAULT_CTX_TP_MULTI.min(cfg.max_position_embeddings)
    } else {
        DEFAULT_CTX_TP1.min(cfg.max_position_embeddings)
    };
    let max_seq_len = arg("--max-seq-len")
        .map(|s| s.parse::<usize>())
        .transpose()
        .context("--max-seq-len")?
        .unwrap_or(def_ctx)
        .min(cfg.max_position_embeddings);

    let kv_raw = arg("--kv-cache").or_else(|| crate::opts::lookup("kv-cache").and_then(crate::opts::get));
    let kv_mode = KvMode::parse(kv_raw.as_deref());

    let prefix_on = !matches!(
        arg("--prefix-cache")
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "no")
    );
    let mtp_raw = crate::opts::lookup("mtp")
        .and_then(crate::opts::get)
        .or_else(|| arg("--mtp"))
        .unwrap_or_else(|| "auto".into());
    let spec_enabled = !matches!(mtp_raw.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "none");
    let draft_dir = if spec_enabled {
        crate::opts::lookup("draft-dir")
            .and_then(crate::opts::get)
            .or_else(|| arg("--draft-dir"))
            .map(PathBuf::from)
    } else {
        None
    };
    let mtp_on = spec_enabled && draft_dir.is_none() && cfg.num_nextn_predict_layers > 0;
    let mtp_depth = arg("--mtp-depth")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 4);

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
        .clamp(32, MAX_M);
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

    let settings = HttpSettings {
        model_name: crate::server::resolve_model_name(
            arg("--model-name").as_deref(),
            arg("--served-model-name").as_deref(),
            model_dir,
        ),
        arch: cfg.arch,
        vision_cfg: cfg.vision.clone(),
        max_seq_len,
        default_max_tokens: arg("--max-tokens").and_then(|s| s.parse().ok()),
        temperature,
        top_p,
        top_k,
        eos_ids: cfg.eos_token_ids.clone(),
        image_token_id: cfg.image_token_id,
        image_max_tokens: arg("--image-max-tokens")
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_MAX_IMAGE_TOKENS),
        loop_detect,
        default_think_budget: crate::opt_or_arg(args, "--think-budget")
            .and_then(|s| s.parse::<usize>().ok()),
        reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults::from_args(args),
    };

    let nvfp4_drafter = match arg("--drafter-dtype")
        .or_else(|| crate::opts::lookup("drafter-dtype").and_then(crate::opts::get))
        .as_deref()
    {
        Some("bf12") | Some("bf16") => false,
        Some("nvfp4") | Some("auto") | None => true,
        _ => true,
    };
    let litetree_mode = LiteTreeMode::parse(
        crate::opt_or_arg(args, "--glm53-litetree").as_deref(),
    );
    let litetree_dir = crate::opt_or_arg(args, "--glm53-litetree-dir")
        .filter(|s| !s.is_empty() && s != "unset")
        .map(PathBuf::from);
    let log_litetree_path = crate::opt_or_arg(args, "--glm53-log-litetree")
        .filter(|s| !s.is_empty() && s != "unset")
        .map(PathBuf::from);
    let dense_dtype = match arg("--dense-dtype") {
        Some(s) => DenseDtype::parse(&s).ok_or_else(|| {
            anyhow::anyhow!("unknown --dense-dtype '{s}' (expected bf12, fp8-attn, fp8-all, or nvfp4-safe)")
        })?,
        None => DenseDtype::from_env(),
    };
    let max_batch = arg("--max-batch")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(MAX_LANES)
        .clamp(1, MAX_LANES);

    Ok(Setup {
        settings,
        core_view,
        tp,
        max_batch,
        max_seq_len,
        kv_mode,
        prefix_on,
        mtp_on,
        mtp_depth,
        draft_dir,
        nvfp4_drafter,
        litetree_mode,
        litetree_dir,
        log_litetree_path,
        dense_dtype,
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

fn hash_prefix_tokens(ids: &[u32]) -> u64 {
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
    crate::dispatch_assert::init_from_opts();
    debug_assert!(crate::elastic_pool::supports_family("glm53"));
    let (sched_pol, chunk_mode) = crate::kelly_sched::set_from_args(args)?;
    crate::family_defaults::record_family(
        "glm53",
        su.tp,
        vec![
            crate::family_defaults::resolved("kv-cache", su.kv_mode.label()),
            crate::family_defaults::resolved("dense-dtype", su.dense_dtype.label()),
            crate::family_defaults::resolved("prefix-cache", if su.prefix_on { "on" } else { "off" }),
            crate::family_defaults::resolved("arch", su.settings.arch.label()),
        ],
    );
    crate::boot_report::notice(&format!(
        "--scheduler {sched_pol:?} --chunked-prefill {chunk_mode:?}: Kelly-Stall admission + Sarathi chunking active"
    ));

    let dir = Path::new(model_dir);
    let tok = load_tokenizer(dir)?;

    let (mut engine, drafter, mut tp_coord) = if su.tp >= 2 {
        let cfg_probe = Glm53Config::load(dir, su.core_view)?;
        let shard0 = Glm53Shard::new(&cfg_probe, su.tp, 0)?;
        let reserve_b = compute_live_post_moe_reserve_bytes(
            &cfg_probe,
            &shard0,
            &su,
            su.draft_dir.as_deref(),
        );
        let boot = boot_head(
            args,
            dir,
            su.tp,
            su.core_view,
            su.mtp_on,
            su.graphs_on,
            su.draft_dir.as_deref(),
            su.nvfp4_drafter,
            su.dense_dtype,
            su.litetree_mode,
            su.litetree_dir.as_deref(),
            Some(reserve_b),
        )?;
        crate::boot_report::notice(&format!("glm53 TP={}: {}", su.tp, boot.describe));
        (boot.engine, boot.drafter, Some(boot.coord))
    } else {
        let dev = cudarc::driver::CudaDevice::new(crate::tp::cuda_device_ordinal()).context("CUDA device 0")?;
        let pack = Glm53Pack::open(dir, su.core_view)?;
        let shard = Glm53Shard::new(&pack.cfg, 1, 0)?;
        let reserve_b = compute_live_post_moe_reserve_bytes(
            &pack.cfg,
            &shard,
            &su,
            su.draft_dir.as_deref(),
        );
        let weights = Glm53Weights::load_with_options(
            &dev,
            &pack,
            &shard,
            su.mtp_on,
            su.dense_dtype,
            Some(reserve_b),
        )?;
        pack.evict_cache();
        let xport = Glm53Xport::solo(weights.cfg.hidden_size);
        let dr = match &su.draft_dir {
            Some(dd) => {
                let mut d = Glm53Drafter::load(&dev, dd, &weights, su.nvfp4_drafter)?;
                if let Some(lt_desc) = d.init_litetree(dd, su.litetree_dir.as_deref(), su.litetree_mode, &weights, &xport)? {
                    crate::boot_report::notice(&format!("glm53 TP=1: {lt_desc}"));
                }
                Some(d)
            }
            None => None,
        };
        let eng = Glm53Engine::new(&dev, weights, xport, su.graphs_on)?;
        (eng, dr, None)
    };

    if tp_coord.is_some() {
        crate::kv_vmm::note_tp_role();
        crate::kv_vmm::note_tp_shards(true);
    }
    let mut scratch = Glm53Scratch::alloc_with_i_moe(&engine.dev, &engine.weights.cfg, &engine.weights.shard, su.max_seq_len, engine.weights.tfq5_i_local())?;
    if let Some(ref d) = drafter {
        let init_n = if crate::kv_vmm::mode_from_opts().is_some() { su.max_batch.max(1) } else { 1 };
        let kv_b = Glm53SequenceState::estimate_boot_bytes(
            &engine.weights.cfg,
            &engine.weights.shard,
            su.max_batch,
            su.max_seq_len,
            su.kv_mode,
            su.mtp_on,
            true,
        );
        let d_b: u64 = (0..init_n)
            .map(|si| DrafterKvSlot::estimate_slot_bytes(&d.weights, su.max_seq_len, si))
            .sum();
        crate::memwatch::check_boot_kv_fit(
            "glm53+drafter",
            init_n,
            su.max_seq_len,
            kv_b.saturating_add(d_b),
            crate::memwatch::default_boot_headroom_bytes(tp_coord.is_none()),
        )?;
    }
    let (mut seq_slots, vmm_pool) = Glm53SequenceState::alloc_serve_slots(
        &engine.dev,
        &engine.weights.cfg,
        &engine.weights.shard,
        su.max_batch,
        su.max_seq_len,
        su.kv_mode,
        su.mtp_on,
        true,
    )?;
    seq_slots[0].apply_l2_pin(&engine.dev, engine.kernels);
    if let Some(c) = tp_coord.as_mut() {
        let digest = vmm_pool.as_ref().map_or(0, |p| p.boot_digest());
        c.broadcast(&TpOp::VmmBootAgree { digest })?;
    }
    crate::kv_vmm::bind_notice();

    let n_init_slots = seq_slots.len();
    let mut drafter_bundle = match drafter {
        Some(d) => {
            let dw = DrafterWorkspace::alloc(&engine.dev, &d.weights, engine.weights.shard.vocab_local())?;
            let mut dslots = Vec::with_capacity(n_init_slots);
            for si in 0..n_init_slots {
                dslots.push(DrafterKvSlot::alloc_with_hidraft_slot(&engine.dev, &d.weights, su.max_seq_len, si)?);
            }
            Some((d, dw, dslots))
        }
        None => None,
    };

    crate::uma_mem::trim(&engine.dev);
    crate::thermal::start();
    let _ = crate::cpu_affinity::apply_for_serve(args, &[5], "glm53")?;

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
            let (trunk_b, idx_b, draft_b) = seq_slots[0].kv_allocated_bytes();
            crate::metrics::kv_pool_add_bytes(0, trunk_b);
            crate::metrics::kv_pool_add_bytes(1, idx_b);
            crate::metrics::kv_pool_add_bytes(2, draft_b);
        }
    }

    let model_dir_owned = dir.to_path_buf();
    let tok_bytes = std::fs::read(dir.join("tokenizer.json")).unwrap_or_default();
    let vocab_sz = engine.weights.cfg.vocab_size as u32;
    let copy_on = su.copy_on;
    let copy_prefill_on = su.copy_prefill_on;
    let copy_prefill_max_rows = su.copy_prefill_max_rows;
    let suffix_on = su.suffix_on;
    let history_drafts_on = su.history_drafts_on;
    let prefix_on = su.prefix_on;
    let mtp_on = su.mtp_on;
    let mtp_depth = su.mtp_depth;
    let graphs_on = su.graphs_on;
    let dense_dtype = su.dense_dtype;
    let max_batch = su.max_batch;
    let max_seq_len = su.max_seq_len;
    let kv_mode = su.kv_mode;
    let litetree_mode = su.litetree_mode;
    let mut litetree_logger = match &su.log_litetree_path {
        Some(p) => {
            let l = LiteTreeLogger::open(p, engine.weights.cfg.hidden_size)?;
            crate::boot_report::notice(&format!("glm53: logging LiteTree training steps to {}", p.display()));
            Some(l)
        }
        None => None,
    };
    let litetree_active_boot = drafter_bundle
        .as_ref()
        .map_or(false, |(d, _, _)| d.litetree.is_some());

    let tok_worker = Arc::clone(&tok);
    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<Job>();
    let alive = Arc::new(AtomicBool::new(true));
    let alive_worker = alive.clone();

    std::thread::Builder::new()
        .name("glm53-gpu-worker".into())
        .spawn(move || {
            let _guard = AliveGuard(alive_worker);
            crate::cpu_affinity::ensure_worker_mask(&[5]);
            crate::net::pin_thread(5);
            if tp_coord.is_some() {
                crate::kv_vmm::note_tp_role();
            }

            let int_tbl = AsciiIntTable::build(&tok_worker, vocab_sz as usize);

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

            let reprobe_cfg = crate::mtp_reprobe::ReProbeCfg::default();
            let mut prefix_pool: crate::prefix_pool::Pool<(u64, u64, KvSnapshot, Option<DrafterKvSnapshot>)> =
                crate::prefix_pool::Pool::new(crate::prefix_pool::cap_bytes_from_opts(8));
            let mut tier = tier_pool::Glm53TierMgr::from_opts(prefix_on, engine.weights.shard.world, max_batch);
            let mut vision_tower: Option<Glm53VisionTower> = None;

            let mut ctx = WorkerCtx {
                engine: &mut engine,
                sc: &mut scratch,
                slots: &mut seq_slots,
                vmm_pool: vmm_pool.as_ref(),
                drafter_bundle: &mut drafter_bundle,
                tp_coord: &mut tp_coord,
                vision_tower: &mut vision_tower,
                model_dir: &model_dir_owned,
                tok: &tok_worker,
                int_tbl: &int_tbl,
                prefix_pool: &mut prefix_pool,
                tier: &mut tier,
                copy_rec: &mut copy_rec,
                reprobe_cfg: &reprobe_cfg,
                max_batch,
                max_seq_len,
                kv_mode,
                prefix_on,
                mtp_on,
                mtp_depth,
                graphs_on,
                dense_dtype,
                copy_on,
                copy_prefill_on,
                copy_prefill_max_rows,
                suffix_on,
                litetree_mode,
                litetree_logger: &mut litetree_logger,
            };
            run_continuous_scheduler(&mut ctx, &mut job_rx);
            crate::turn_resume::set_accepting(false);
            if let Some(lg) = ctx.litetree_logger.as_mut() {
                let _ = lg.flush();
            }

            if let Some(c) = ctx.tp_coord.as_mut() {
                let _ = c.broadcast(&TpOp::Shutdown);
            }
            drop(ctx);
            drop(seq_slots);
            drop(vmm_pool);
        })?;

    let worker = Arc::new(WorkerHandle {
        tx: job_tx,
        alive,
    });

    let otel_sink = crate::otel::sink_from_args(
        args,
        &su.settings.model_name,
        (su.tp >= 2).then_some(su.tp as u32),
    )?;
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let spec_label = if su.draft_dir.is_some() {
        if litetree_active_boot {
            "drafter+litetree+leviathan"
        } else {
            "drafter+leviathan"
        }
    } else if su.mtp_on {
        "mtp+leviathan"
    } else if su.copy_on {
        "copy+suffix"
    } else {
        "plain"
    };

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
            family: "glm53",
            model: &su.settings.model_name,
            tp: su.tp as u32,
            ctx: su.max_seq_len,
            batch: su.max_batch,
            kv: su.kv_mode.label(),
            prefix: if su.prefix_on { "on" } else { "off" },
            mtp: if su.draft_dir.is_some() || su.mtp_on { "on" } else { "off" },
            spec: spec_label,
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

/// Compact vocab lookup table for pure ASCII decimal digit tokens (used by Periodic Integer Drafter).
struct AsciiIntTable {
    vals: Vec<Option<i64>>,
}

impl AsciiIntTable {
    fn build(tok: &crate::tokenizer::QwenTokenizer, vocab_size: usize) -> Self {
        let mut vals = vec![None; vocab_size];
        for id in 0..vocab_size {
            if let Ok(s) = tok.decode(&[id as u32], false) {
                let b = s.as_bytes();
                if !b.is_empty() && b.len() <= 8 && b.iter().all(|c| c.is_ascii_digit()) {
                    if let Ok(v) = s.parse::<i64>() {
                        // Ignore multi-digit zero-padded tokens like "01" so width doesn't drift silently
                        if b.len() == 1 || b[0] != b'0' {
                            vals[id] = Some(v);
                        }
                    }
                }
            }
        }
        Self { vals }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<i64> {
        self.vals.get(id as usize).copied().flatten()
    }
}

/// Wave 7A-4: Periodic Constant-Stride ASCII Integer Drafter (`O(1)` fast-reject when fewer than
/// 2 digit tokens appear in the last 16 tokens; checks periods `1..=16` over the last 64 tokens for
/// `>= 3` consecutive cycles with identical non-numeric slots and constant non-zero stride `delta`!).
/// 100% lossless at ALL `T >= 0` via exact Leviathan target verification.
fn propose_periodic_int_draft(
    ctx: &[u32],
    tbl: &AsciiIntTable,
    tok: &crate::tokenizer::QwenTokenizer,
    vocab_size: usize,
    max_w: usize,
) -> Option<Vec<u32>> {
    if max_w < 2 || ctx.len() < 6 {
        return None;
    }
    let tail16 = &ctx[ctx.len().saturating_sub(16)..];
    let digit_cnt = tail16.iter().filter(|&&id| tbl.get(id).is_some()).count();
    if digit_cnt < 2 {
        return None;
    }
    let win_start = ctx.len().saturating_sub(64);
    let win = &ctx[win_start..];
    let n = win.len();

    for p in 1..=16usize {
        if n < 3 * p {
            continue;
        }
        let mut ok = true;
        let mut any_stride = false;
        let mut slot_delta = [0i64; 16];
        for r in 0..p {
            let t0 = win[n - 3 * p + r];
            let t1 = win[n - 2 * p + r];
            let t2 = win[n - p + r];
            if t0 == t1 && t1 == t2 {
                slot_delta[r] = 0;
            } else if let (Some(v0), Some(v1), Some(v2)) = (tbl.get(t0), tbl.get(t1), tbl.get(t2)) {
                let d1 = v1 - v0;
                let d2 = v2 - v1;
                if d1 == d2 && d1 != 0 && d1.abs() <= 10 {
                    slot_delta[r] = d1;
                    any_stride = true;
                } else {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok || !any_stride {
            continue;
        }
        let mut out = Vec::with_capacity(max_w);
        let mut cur_val = [0i64; 16];
        for r in 0..p {
            if slot_delta[r] != 0 {
                cur_val[r] = tbl.get(win[n - p + r]).unwrap_or(0);
            }
        }
        for step in 0..max_w {
            let r = step % p;
            if slot_delta[r] == 0 {
                let tid = win[n - p + r];
                if (tid as usize) >= vocab_size {
                    break;
                }
                out.push(tid);
            } else {
                cur_val[r] += slot_delta[r];
                if cur_val[r] < 0 {
                    break;
                }
                let txt = cur_val[r].to_string();
                match tok.encode(&txt, false) {
                    Ok(ids) if ids.len() == 1 && (ids[0] as usize) < vocab_size => out.push(ids[0]),
                    _ => break,
                }
            }
        }
        if out.len() >= 3 {
            return Some(out);
        }
    }
    None
}

/// Zero-Clock Deterministic Switcher between external Drafter (DFlash2/DSpark) and bundled MTP
/// using `7/8`-decayed token-yield windows / calibrated verify cost with `> 5%` hysteresis.
struct NeuralDrafterSwitcher {
    ema_ext_tok: f32,
    ema_mtp_tok: f32,
    prefer_mtp: bool,
    rounds_since_probe: usize,
}

impl NeuralDrafterSwitcher {
    fn new() -> Self {
        Self {
            ema_ext_tok: 4.5,
            ema_mtp_tok: 1.8,
            prefer_mtp: false,
            rounds_since_probe: 0,
        }
    }

    fn choose_mtp(&mut self, both_ready: bool) -> bool {
        if !both_ready {
            return false;
        }
        self.rounds_since_probe += 1;
        // Periodic probe every 32 rounds so neither backend stays permanently starved
        if self.rounds_since_probe >= 32 {
            self.rounds_since_probe = 0;
            return !self.prefer_mtp;
        }
        self.prefer_mtp
    }

    fn observe(&mut self, used_mtp: bool, kept: usize, ext_cost: f32, mtp_cost: f32) {
        let val = kept as f32;
        if used_mtp {
            self.ema_mtp_tok = 0.875 * self.ema_mtp_tok + 0.125 * val;
        } else {
            self.ema_ext_tok = 0.875 * self.ema_ext_tok + 0.125 * val;
        }
        let r_ext = self.ema_ext_tok / ext_cost.max(0.1);
        let r_mtp = self.ema_mtp_tok / mtp_cost.max(0.1);
        if self.prefer_mtp {
            if r_ext > r_mtp * 1.05 {
                self.prefer_mtp = false;
            }
        } else if r_mtp > r_ext * 1.05 {
            self.prefer_mtp = true;
        }
    }
}

/// Wave 4B + Wave 7A-4: Lossless Dual-EMA Global-Lambda Adaptive Speculative Depth (`K in {3, 4, 5, 7}`)
/// across ALL `TP = 1/2/4/8` with Zero-Bias Layer-0 `u_acc` Modulation (`E_u[(1-u)^((1-p)/p)] == p`)!
/// Depends strictly on the drafter's own `q` distribution, independent uniform `u_mod`, and past rounds'
/// EMA statistics (never inspects target `p` -> 100% exact Leviathan distribution preserved at ALL `T >= 0`!).
#[allow(clippy::too_many_arguments)]
/// BudgetSpec (`arXiv:2612.17739`): GLM-5.3 captured CUDA-graph verify buckets.
pub(super) const GLM53_VERIFY_BUCKETS: &[usize] = &[1, 2, 4, 5, 6, 8, 12, 16];

#[inline]
pub(super) fn glm53_ceil_bucket(m: usize) -> usize {
    let m = m.max(1);
    for &b in GLM53_VERIFY_BUCKETS {
        if b >= m {
            return b;
        }
    }
    m.div_ceil(16) * 16
}

/// Calibrated VeloQ1-2.25bpw verify step DRAM-equivalent cost (GB) priced at the real executed
/// CUDA-graph bucket `G = ceil_bucket(m_ver)` (`BudgetSpec`, `arXiv:2612.17739`), shared by BOTH
/// linear `choose_adaptive_draft_k` and `LiteTree` roofline-optimal `M* ∈ {4, 5, 6, 8}` pruning.
#[inline]
pub(super) fn glm53_verify_cost_gb(
    world: usize,
    dense_dtype: DenseDtype,
    n_experts: usize,
    topk_exp: usize,
    m_ver: usize,
) -> f32 {
    glm53_verify_cost_gb_with_extra(world, dense_dtype, n_experts, topk_exp, m_ver, 0.0)
}

pub(super) fn glm53_verify_cost_gb_with_extra(
    world: usize,
    dense_dtype: DenseDtype,
    n_experts: usize,
    topk_exp: usize,
    m_ver: usize,
    extra_ms_per_exp: f32,
) -> f32 {
    let g_ver = glm53_ceil_bucket(m_ver);
    let dense_gb = match dense_dtype {
        DenseDtype::Bf12 => 10.75f32,
        DenseDtype::Fp8Attn => 7.50f32,
        DenseDtype::Fp8All => 7.18f32,
        DenseDtype::Nvfp4Safe => 4.90f32,
    } / (world.max(1) as f32);
    let fixed_gb = 1.2f32 + if world >= 2 { 1.4f32 } else { 0.0f32 };
    let e_f = n_experts.max(1) as f32;
    let p_miss = (e_f - topk_exp as f32) / e_f;
    let per_exp_gb = (0.195f32 * (topk_exp.max(1) as f32 / 8.0f32)) / (world.max(1) as f32)
        + extra_ms_per_exp.max(0.0) * 0.273f32;
    let uniq_e = e_f * (1.0 - p_miss.powi(g_ver as i32));
    // Tensor-core 16-row tile step surcharge once verify crosses 16 rows
    let mma_tiles = g_ver.div_ceil(16) as f32;
    let tile_surcharge = if mma_tiles > 1.0 { (mma_tiles - 1.0) * 0.45 * dense_gb } else { 0.0 };
    dense_gb + tile_surcharge + uniq_e * per_exp_gb + fixed_gb
}

fn choose_adaptive_draft_k(
    world: usize,
    dense_dtype: DenseDtype,
    n_experts: usize,
    topk_exp: usize,
    tokens: &[u32],
    qdists: &[Vec<(u32, f32)>],
    max_room: usize,
    ema_cal: f32,
    ema_cal_j: &[f32],
    lambda_tok_per_ms: f32,
    u_mod: f32,
) -> (usize, Vec<f32>) {
    choose_adaptive_draft_k_with_extra(
        world,
        dense_dtype,
        n_experts,
        topk_exp,
        tokens,
        qdists,
        max_room,
        ema_cal,
        ema_cal_j,
        lambda_tok_per_ms,
        u_mod,
        0.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn choose_adaptive_draft_k_with_extra(
    world: usize,
    dense_dtype: DenseDtype,
    n_experts: usize,
    topk_exp: usize,
    tokens: &[u32],
    qdists: &[Vec<(u32, f32)>],
    max_room: usize,
    ema_cal: f32,
    ema_cal_j: &[f32],
    lambda_tok_per_ms: f32,
    u_mod: f32,
    extra_ms_per_exp: f32,
) -> (usize, Vec<f32>) {
    let cap = tokens.len().min(qdists.len()).min(max_room);
    let q_probs: Vec<f32> = (0..cap)
        .map(|j| {
            let tid = tokens[j];
            qdists[j]
                .iter()
                .find(|&&(id, _)| id == tid)
                .map_or(0.5, |&(_, p)| p)
                .clamp(0.05, 0.99)
        })
        .collect();
    if cap < 4 || n_experts < 64 {
        return (cap, q_probs);
    }
    let adaptive_on = crate::opts::lookup("glm53-adaptive-k")
        .and_then(crate::opts::get)
        .map(|v| crate::opts::is_on_value(&v))
        .unwrap_or(true);
    if !adaptive_on {
        return (cap, q_probs);
    }
    let _ = lambda_tok_per_ms;
    let cal_at = |j: usize| -> f32 {
        ema_cal_j.get(j).copied().unwrap_or(ema_cal).clamp(0.25, 1.35)
    };

    // Zero-bias layer-0 modulation: `E_u[(1 - u)^((1 - p) / p)] == p` gently smooths discrete K-boundaries
    let p0_base = (cal_at(0) * q_probs[0]).clamp(0.15, 0.98);
    let u_clamped = u_mod.clamp(1e-4, 0.9999);
    let p0_mod = ((1.0 - u_clamped).powf((1.0 - p0_base) / p0_base)).clamp(0.10, 0.99);
    let a0_eff = 0.85 * p0_base + 0.15 * p0_mod;

    let mut best_k = cap;
    let mut best_score = -1.0f32;
    let cands: &[usize] = if extra_ms_per_exp > 0.25 {
        &[0usize, 1, 2, 3, 4, 5, 7]
    } else {
        &[3usize, 4, 5, 7]
    };
    for &k_cand in cands {
        let k = k_cand.min(cap);
        let mut e_tok = 1.0f32;
        let mut surv = 1.0f32;
        for j in 0..k {
            let a = if j == 0 {
                a0_eff
            } else {
                (cal_at(j) * q_probs[j]).clamp(0.10, 0.98)
            };
            surv *= a;
            e_tok += surv;
        }
        let cost_gb = glm53_verify_cost_gb_with_extra(
            world,
            dense_dtype,
            n_experts,
            topk_exp,
            1 + k,
            extra_ms_per_exp,
        );
        let score = e_tok / cost_gb;
        if score > best_score {
            best_score = score;
            best_k = k;
        }
    }
    (best_k, q_probs)
}

#[cfg(test)]
mod budgetspec_tests {
    use super::*;

    #[test]
    fn glm53_budgetspec_graph_buckets_and_per_depth_cal() {
        assert_eq!(glm53_ceil_bucket(3), 4);
        assert_eq!(glm53_ceil_bucket(7), 8);
        assert_eq!(glm53_ceil_bucket(9), 12);
        assert_eq!(glm53_ceil_bucket(17), 32);

        // Verify widths mapping to the same CUDA-graph bucket have identical DRAM cost.
        let c3 = glm53_verify_cost_gb(4, DenseDtype::Bf12, 256, 8, 3);
        let c4 = glm53_verify_cost_gb(4, DenseDtype::Bf12, 256, 8, 4);
        assert!((c3 - c4).abs() < 1e-6, "m=3 ({c3}) and m=4 ({c4}) share bucket G=4");
        let c7 = glm53_verify_cost_gb(4, DenseDtype::Bf12, 256, 8, 7);
        let c8 = glm53_verify_cost_gb(4, DenseDtype::Bf12, 256, 8, 8);
        assert!((c7 - c8).abs() < 1e-6, "m=7 ({c7}) and m=8 ({c8}) share bucket G=8");

        // Per-depth calibration decay tightens chosen K without hurting well-calibrated prefix.
        let tokens = [10u32, 11, 12, 13, 14, 15, 16];
        let qdists: Vec<Vec<(u32, f32)>> = tokens.iter().map(|&t| vec![(t, 0.85)]).collect();
        let flat = [1.0f32; 16];
        let mut decay = [0.45f32; 16];
        decay[0] = 1.0;
        decay[1] = 0.95;
        let (k_flat, _) = choose_adaptive_draft_k(
            4, DenseDtype::Bf12, 256, 8, &tokens, &qdists, 7, 1.0, &flat, 0.1, 0.5,
        );
        let (k_decay, _) = choose_adaptive_draft_k(
            4, DenseDtype::Bf12, 256, 8, &tokens, &qdists, 7, 1.0, &decay, 0.1, 0.5,
        );
        assert!(
            k_decay < k_flat,
            "per-depth calibration decay should tighten K: flat={k_flat} decay={k_decay}"
        );
    }

    #[test]
    fn glm53_tp_validation_rejects_unsupported_topologies_upfront() {
        for ok_tp in ["1", "2", "3", "4", "6", "8"] {
            let args = vec!["--tp".into(), ok_tp.into()];
            assert_eq!(parse_glm53_tp_world(&args).unwrap(), ok_tp.parse::<usize>().unwrap());
        }
        assert_eq!(parse_glm53_tp_world(&[]).unwrap(), 1);
        for bad_tp in ["0", "5", "7", "9", "16"] {
            let args = vec!["--tp".into(), bad_tp.into()];
            let err = parse_glm53_tp_world(&args).expect_err("unsupported TP must fail upfront");
            let msg = format!("{err:#}");
            assert!(msg.contains("1, 2, 3, 4, 6, or 8"), "{msg}");
        }
    }

    #[test]
    fn glm53_tp1_post_moe_reserve_covers_32_lanes_256k_and_drafter() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("glm53_reserve_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("config.json"),
            r#"{
  "model_type": "glm5_next",
  "vocab_size": 154880,
  "hidden_size": 4096,
  "intermediate_size": 12288,
  "moe_intermediate_size": 2048,
  "num_hidden_layers": 45,
  "num_attention_heads": 64,
  "num_key_value_heads": 64,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 256,
  "qk_rope_head_dim": 0,
  "qk_head_dim": 256,
  "v_head_dim": 256,
  "n_routed_experts": 288,
  "max_position_embeddings": 262144,
  "quantization_config": {"quant_method": "veloq1-tfq5", "bits": 2.25}
}"#,
        )?;
        let cfg = Glm53Config::load(&dir, None)?;
        let shard = Glm53Shard::new(&cfg, 1, 0)?;

        // Compare small c=1 non-drafter (must keep >= 24 GiB default floor) vs full c=32 + 256K + drafter.
        let small = estimate_post_moe_vram_reserve_bytes(
            &cfg,
            &shard,
            1,
            8192,
            KvMode::Fp8,
            false,
            false,
            None,
            true,
            100u64 << 30,
            12u64 << 30,
        );
        assert_eq!(small, 24u64 << 30);

        let fake_draft_dir = Path::new("/nonexistent_glm53_draft_dir");
        let full = estimate_post_moe_vram_reserve_bytes(
            &cfg,
            &shard,
            32,
            262_144,
            KvMode::Fp8,
            false,
            true,
            Some(fake_draft_dir),
            true,
            100u64 << 30,
            12u64 << 30,
        );
        let _ = std::fs::remove_dir_all(&dir);
        // Must clear >= 35 GiB (covers KDA + 6 GiB auto lazy VMM pool + 32 DrafterKvSlots +
        // drafter + scratch + 12 GiB headroom + 5 GiB slack), trimming L1 to ~60-61 GiB so
        // MemAvailable stays cleanly > 10 GB past boot and never trips the 5.0 GB [memwatch] floor.
        assert!(
            full >= (35u64 << 30),
            "full reserve too small: {full} ({:.2} GiB)",
            full as f64 / (1u64 << 30) as f64
        );
        Ok(())
    }
}

