//! `glm53::serve::http` — Shared OpenAI-compatible HTTP/SSE router for GLM-5.3 & GLM-5.3-Flash:
//!   - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/*id`,
//!     `/v1/tokenize`, `/v1/detokenize`, `/health`, `/metrics`
//!   - Streaming `<think>...</think>` -> `reasoning_content` + `<tool_call>` -> `tool_calls`
//!   - `StopMatcher`, `tool_scrub::`, `tool_trace::`, `think_budget::`, `json_schema::`, `otel::`

use super::metrics as m;
use super::{EndReason, Job, WorkerEvent, WorkerHandle};
use crate::glm53::chat::{
    render_chat_request_with_defaults, ApiError, Delta, OutputAssembler, StopMatcher,
    ToolCatalogue,
};
use crate::glm53::config::{Glm53Arch, VisionConfig};
use crate::glm53::model::RowSampleCfg;
use crate::glm53::tok::expand_vision_placeholders;
use crate::glm53::vision::prepare_request_images;
use crate::tokenizer::QwenTokenizer;
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone, Debug)]
pub struct HttpSettings {
    pub model_name: String,
    pub arch: Glm53Arch,
    pub vision_cfg: Option<VisionConfig>,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub eos_ids: Vec<u32>,
    pub image_token_id: u32,
    pub image_max_tokens: usize,
    pub loop_detect: Option<(usize, usize)>,
    pub default_think_budget: Option<usize>,
    pub reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
}

pub struct AppState {
    pub settings: HttpSettings,
    pub tok: Arc<QwenTokenizer>,
    pub worker: Arc<WorkerHandle>,
    pub created: i64,
    pub otel: Option<Arc<crate::otel::OtelSink>>,
}

pub fn router(app: Arc<AppState>) -> Router {
    crate::server::apply_common_shell(
        Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(text_completions))
            .route("/v1/models", get(models))
            .route("/v1/models/*id", get(model_one))
            .route("/v1/tokenize", post(tokenize))
            .route("/v1/detokenize", post(detokenize))
            .route("/health", get(health))
            .route("/metrics", get(metrics)),
    )
    .with_state(app)
}

fn json_resp(status: u16, body: String) -> Response {
    crate::server::json_response(status, body)
}

fn model_json(a: &AppState) -> Value {
    crate::server::model_card(&a.settings.model_name, a.created, "velogb10", a.settings.max_seq_len)
}

async fn health(State(a): State<Arc<AppState>>) -> Response {
    crate::server::health_response(a.worker.alive())
}

async fn metrics(State(a): State<Arc<AppState>>) -> Response {
    crate::server::metrics_response(m::render_all(a.worker.alive()))
}

async fn models(State(a): State<Arc<AppState>>) -> Response {
    crate::server::models_list_response(model_json(&a))
}

async fn model_one(State(a): State<Arc<AppState>>, AxumPath(id): AxumPath<String>) -> Response {
    crate::server::model_one_response(&id, &a.settings.model_name, model_json(&a))
}

async fn tokenize(State(a): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let a2 = a.clone();
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    if v.get("messages").is_some() {
        let res = tokio::task::spawn_blocking(move || -> Result<Vec<u32>, ApiError> {
            let ren = render_chat_request_with_defaults(
                &v,
                a2.settings.arch,
                &a2.tok,
                &a2.settings.reasoning_defaults,
            )?;
            let has_imgs = !ren.image_urls.is_empty();
            let mut ids = if has_imgs {
                let vcfg = a2
                    .settings
                    .vision_cfg
                    .as_ref()
                    .ok_or_else(|| ApiError::bad("vision input requires GLM-5.3-Flash"))?;
                let (imgs, _) =
                    prepare_request_images(&ren.image_urls, vcfg, a2.settings.image_max_tokens)
                        .map_err(|e| ApiError::bad(format!("image decode failed: {e:#}")))?;
                let counts: Vec<usize> = imgs.iter().map(|im| im.num_tokens).collect();
                let (exp, _) = expand_vision_placeholders(&ren.prompt_ids, &counts, a2.settings.image_token_id)
                    .map_err(|e| ApiError::bad(format!("{e:#}")))?;
                exp
            } else {
                ren.prompt_ids
            };
            crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc_limit, has_imgs)
                .map_err(ApiError::bad)?;
            Ok(ids)
        })
        .await;
        match res {
            Ok(Ok(ids)) => json_resp(
                200,
                json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len}).to_string(),
            ),
            Ok(Err(e)) => json_resp(e.status, e.json()),
            Err(_) => json_resp(500, ApiError::bad("tokenize failed").json()),
        }
    } else if let Some(p) = v.get("prompt").and_then(Value::as_str) {
        let s = p.to_string();
        let add_special = v.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(true);
        match tokio::task::spawn_blocking(move || a2.tok.encode(&s, add_special)).await {
            Ok(Ok(mut ids)) => {
                if let Err(msg) = crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc_limit, false) {
                    return json_resp(400, ApiError::bad(msg).json());
                }
                json_resp(
                    200,
                    json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len}).to_string(),
                )
            }
            _ => json_resp(400, ApiError::bad("tokenization failed").json()),
        }
    } else {
        json_resp(400, ApiError::bad("provide 'messages' or 'prompt'").json())
    }
}

async fn detokenize(State(a): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let Some(arr) = v.get("tokens").and_then(Value::as_array) else {
        return json_resp(400, ApiError::bad("'tokens' array required").json());
    };
    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
    let skip = v.get("skip_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    match a.tok.decode(&ids, skip) {
        Ok(text) => json_resp(200, json!({"model": a.settings.model_name, "prompt": text}).to_string()),
        Err(e) => json_resp(400, ApiError::bad(format!("detokenize failed: {e}")).json()),
    }
}

fn scrub_deltas(sc: Option<&mut crate::tool_scrub::Scrubber>, ds: Vec<Delta>) -> Vec<Delta> {
    let Some(sc) = sc else { return ds };
    let mut out = Vec::with_capacity(ds.len());
    for d in ds {
        match d {
            Delta::Reasoning(t) => {
                let s = sc.push_reasoning(&t).into_owned();
                if !s.is_empty() {
                    out.push(Delta::Reasoning(s));
                }
            }
            Delta::Content(t) => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() {
                    out.push(Delta::Reasoning(r));
                }
                let s = sc.push_content(&t).into_owned();
                if !s.is_empty() {
                    out.push(Delta::Content(s));
                }
            }
            Delta::Call {
                index,
                id,
                name,
                arguments,
            } => {
                let r = sc.finish_reasoning("");
                if !r.is_empty() {
                    out.push(Delta::Reasoning(r));
                }
                let c = sc.finish_content("");
                if !c.is_empty() {
                    out.push(Delta::Content(c));
                }
                let arguments = sc.scrub_full(&arguments).into_owned();
                out.push(Delta::Call {
                    index,
                    id,
                    name,
                    arguments,
                });
            }
        }
    }
    out
}

fn scrub_tail(sc: Option<&mut crate::tool_scrub::Scrubber>) -> Vec<Delta> {
    let Some(sc) = sc else { return Vec::new() };
    let mut out = Vec::new();
    let r = sc.finish_reasoning("");
    if !r.is_empty() {
        out.push(Delta::Reasoning(r));
    }
    let c = sc.finish_content("");
    if !c.is_empty() {
        out.push(Delta::Content(c));
    }
    out
}

fn resolve_schema_input(v: &Value) -> Option<Value> {
    crate::request_opts::resolve_schema_input(v)
}

fn log_tool_trace(
    turn: Option<&crate::tool_trace::Turn>,
    tok: &QwenTokenizer,
    raw_ids: &[u32],
    raw_deltas: &[Delta],
    finish: &str,
) {
    let Some(turn) = turn else { return };
    let raw = tok.decode(raw_ids, false).unwrap_or_default();
    let after = raw.rsplit_once("</think>").map_or(raw.as_str(), |x| x.1);
    let mut content = String::new();
    let mut calls = Vec::new();
    for d in raw_deltas {
        match d {
            Delta::Content(s) => content.push_str(s),
            Delta::Call {
                id,
                name,
                arguments,
                ..
            } => calls.push(crate::tokenizer::ToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: crate::tokenizer::FunctionCall {
                    name: name.clone(),
                    arguments: arguments.clone(),
                },
            }),
            Delta::Reasoning(_) => {}
        }
    }
    crate::tool_trace::log(turn, &raw, after, Some(&content), &calls, finish);
}

fn finish_str(end: EndReason, has_calls: bool) -> &'static str {
    if has_calls && matches!(end, EndReason::Stop) {
        "tool_calls"
    } else {
        match end {
            EndReason::Stop => "stop",
            EndReason::Length => "length",
            EndReason::LoopDetected => "stop",
        }
    }
}

async fn chat_completions(
    State(a): State<Arc<AppState>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    if crate::server::admit_gate_busy() {
        return crate::server::server_busy();
    }
    m::add(&m::REQUESTS, 1);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Err(msg) = crate::request_opts::validate_n(&v) {
        return json_resp(400, ApiError::bad(msg).json());
    }
    let samp = match crate::request_opts::parse_sampling(
        &v,
        a.settings.temperature,
        a.settings.top_p,
        a.settings.top_k,
    ) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let (temperature, top_p, top_k) = (samp.temperature, samp.top_p, samp.top_k);
    crate::request_opts::note_top_k_shortlist(top_k, 64, "GLM-5.3");
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) = (
        samp.min_p,
        samp.repetition_penalty,
        samp.frequency_penalty,
        samp.presence_penalty,
    );
    let think_budget_choice = match crate::request_opts::parse_budget_choice(
        v.get("thinking_token_budget").or_else(|| v.get("think_budget")),
        "thinking_token_budget",
        true,
    ) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let seed = samp.seed.unwrap_or_else(crate::request_opts::random_seed);
    let stops = match crate::request_opts::parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let req_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let lp_req = match crate::request_opts::parse_chat_logprobs(&v) {
        Ok(l) => l,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());

    let scrub_mode = crate::tool_scrub::Mode::from_opt();
    let scrub_msgs = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::messages_from_json(v.get("messages")));
    let trace_ctx = crate::tool_trace::has_tool_context(&v);
    let otel_req = a.otel.as_ref().map(|sink| {
        let sid = headers.get("x-session-id").and_then(|h| h.to_str().ok());
        sink.open_from_json(sid, &v, &req_id).1
    });

    let raw_reasoning_summary = {
        let mut parts = Vec::new();
        for k in [
            "reasoning_effort",
            "thinking_effort",
            "enable_thinking",
            "thinking",
            "reasoning",
            "thinking_token_budget",
            "think_budget",
            "thinking_budget",
            "max_thinking_tokens",
        ] {
            if let Some(val) = v.get(k) {
                parts.push(format!("{k}={val}"));
            }
        }
        if let Some(ctk) = v.get("chat_template_kwargs").and_then(Value::as_object) {
            for k in ["reasoning_effort", "thinking_effort", "enable_thinking", "thinking"] {
                if let Some(val) = ctk.get(k) {
                    parts.push(format!("ctk.{k}={val}"));
                }
            }
        }
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(",")
        }
    };
    let rf_input = resolve_schema_input(&v);
    let a_prep = a.clone();
    let prep = tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
        let ren = render_chat_request_with_defaults(
            &v,
            a_prep.settings.arch,
            &a_prep.tok,
            &a_prep.settings.reasoning_defaults,
        )?;
        let (images, vl_digest, prompt_ids, vis_pos_map) = if !ren.image_urls.is_empty() {
            let vcfg = a_prep
                .settings
                .vision_cfg
                .as_ref()
                .ok_or_else(|| ApiError::bad("vision input requires GLM-5.3-Flash"))?;
            let (imgs, dig) =
                prepare_request_images(&ren.image_urls, vcfg, a_prep.settings.image_max_tokens)
                    .map_err(|e| ApiError::bad(format!("image decode failed: {e:#}")))?;
            let counts: Vec<usize> = imgs.iter().map(|im| im.num_tokens).collect();
            let (exp, pmap) =
                expand_vision_placeholders(&ren.prompt_ids, &counts, a_prep.settings.image_token_id)
                    .map_err(|e| ApiError::bad(format!("{e:#}")))?;
            (imgs, dig, exp, Some(pmap))
        } else {
            (Vec::new(), 0u64, ren.prompt_ids.clone(), None)
        };
        let next_turn_v = (crate::turn_resume::accepting() && images.is_empty()).then_some(v);
        Ok((ren, images, vl_digest, prompt_ids, vis_pos_map, next_turn_v))
    })
    .await;

    let (ren, images, vl_digest, mut prompt_ids, vis_pos_map, next_turn_v) = match prep {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return json_resp(e.status, e.json()),
        Err(_) => return json_resp(500, ApiError::bad("request preparation failed").json()),
    };
    if let Err(msg) = crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, !images.is_empty()) {
        return json_resp(400, ApiError::bad(msg).json());
    }

    let req_schema = crate::json_schema::compile_request_schema(
        rf_input.as_ref(),
        &a.tok,
        ren.enable_thinking,
        Some(crate::glm53::config::GLM53_THINK_END_ID),
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();

    if prompt_ids.len() >= a.settings.max_seq_len {
        return json_resp(
            400,
            ApiError::bad(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_ids.len(),
                a.settings.max_seq_len
            ))
            .code("context_length_exceeded")
            .json(),
        );
    }
    let room = a.settings.max_seq_len - prompt_ids.len();
    let max_new = req_max.unwrap_or(room).min(room).max(1);
    let prompt_len = prompt_ids.len();
    let n_imgs = images.len();
    let mut audit_snap = ren.audit_snap;
    let eff_think_budget = crate::think_budget::resolve_request_budget(
        max_new,
        think_budget_choice.resolve(ren.think_budget.or(a.settings.default_think_budget)),
        ren.enable_thinking,
    );
    let req_t0 = std::time::Instant::now();
    crate::rprintln!(
        "[glm53-req] START id={} stream={} pt={} imgs={} max_new={} T={:.2} top_p={:.2} top_k={} effort={} think={} think_budget={:?} raw=[{}]",
        req_id,
        stream,
        prompt_len,
        n_imgs,
        max_new,
        temperature,
        top_p,
        top_k,
        ren.effort_header.unwrap_or("Off"),
        ren.enable_thinking,
        eff_think_budget,
        raw_reasoning_summary,
    );

    let has_vis = !images.is_empty();
    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();
    let job = Job {
        prompt_ids,
        images,
        vl_digest,
        vis_pos_map,
        max_new_tokens: max_new,
        min_tokens,
        ignore_eos,
        sample: RowSampleCfg {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
        },
        seed,
        eos_ids: a.settings.eos_ids.clone(),
        think_budget: eff_think_budget,
        schema: req_schema.mask,
        loop_detect: a.settings.loop_detect,
        logprobs,
        prefix_ckpt_positions: if has_vis { Vec::new() } else { ren.prefix_ckpt_positions },
        tx,
    };
    if a.worker.submit(job).is_err() {
        return json_resp(503, ApiError::bad("GLM-5.3 worker unavailable").json());
    }

    let model_name = a.settings.model_name.clone();
    let created = a.created;
    let tok = a.tok.clone();
    let eos_ids = a.settings.eos_ids.clone();
    let a_turn = next_turn_v.map(|nv| (a.clone(), nv));
    let turn_trace = trace_ctx
        .then(|| crate::tool_trace::capture(&ren.prompt_text, json!({"id": req_id, "model": model_name})))
        .flatten();

    if stream {
        let backlog_cap = crate::server::stream_backlog_events().max(128);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<String, Infallible>>(backlog_cap);
        tokio::spawn(async move {
            let mut asm = OutputAssembler::new(
                ren.enable_thinking,
                ren.tools_offered,
                ren.catalogue,
                ren.max_calls,
                eos_ids.clone(),
                stops,
            )
            .with_eos_control(min_tokens, ignore_eos);
            let mut scrubber = scrub_msgs
                .as_ref()
                .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
            let mut raw_ids = Vec::new();
            let mut all_raw_deltas = Vec::new();
            let mut end_reason = EndReason::Stop;
            let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();

            let role_chunk_str = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": Value::Null}]
            })
            .to_string();
            if let Some(ref ot) = otel_req {
                ot.start(&role_chunk_str);
            }
            let _ = sse_tx.send(Ok(format!("data: {role_chunk_str}\n\n"))).await;

            let mut cached_toks = 0usize;
            while let Some(ev) = rx.recv().await {
                match ev {
                    WorkerEvent::Admitted(c) => {
                        cached_toks = c;
                        crate::prefix_audit::observe_admission(audit_snap.take(), c);
                    }
                    WorkerEvent::Logprob(lp) => {
                        next_tok_lp = Some(lp);
                    }
                    WorkerEvent::Token(id) => {
                        let tok_lp = next_tok_lp.take();
                        if id == crate::glm53::config::GLM53_THINK_START_ID
                            || id == crate::glm53::config::GLM53_THINK_END_ID
                        {
                            pending_lps.clear();
                        } else if want_lp && !eos_ids.contains(&id) {
                            if let Some(lp) = tok_lp {
                                pending_lps.push(lp);
                            }
                        }
                        raw_ids.push(id);
                        let ds = asm.push_token(&tok, id);
                        all_raw_deltas.extend(ds.clone());
                        for d in scrub_deltas(scrubber.as_mut(), ds) {
                            let lp_chunk = match &d {
                                Delta::Content(_) if want_lp && !pending_lps.is_empty() => {
                                    let items = std::mem::take(&mut pending_lps);
                                    Some(crate::request_opts::chat_logprobs_json(&items, |tid| {
                                        tok.token_bytes(tid, false)
                                    }))
                                }
                                Delta::Reasoning(_) | Delta::Call { .. } => {
                                    pending_lps.clear();
                                    None
                                }
                                _ => None,
                            };
                            let delta_json = match d {
                                Delta::Reasoning(r) => json!({"reasoning_content": r}),
                                Delta::Content(c) => json!({"content": c}),
                                Delta::Call {
                                    index,
                                    id,
                                    name,
                                    arguments,
                                } => json!({
                                    "tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": arguments}
                                    }]
                                }),
                            };
                            let mut choice = json!({"index": 0, "delta": delta_json, "finish_reason": Value::Null});
                            if let Some(lpv) = lp_chunk {
                                choice["logprobs"] = lpv;
                            }
                            let chunk_str = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [choice]
                            })
                            .to_string();
                            if let Some(ref ot) = otel_req {
                                ot.delta(&chunk_str);
                            }
                            if sse_tx.send(Ok(format!("data: {chunk_str}\n\n"))).await.is_err() {
                                return;
                            }
                        }
                        if asm.stopped() {
                            break;
                        }
                    }
                    WorkerEvent::Done(er) => {
                        if matches!(er, EndReason::LoopDetected) {
                            crate::boot_report::warn(&format!("glm53 loop_detected ({req_id}): stopped after {} tokens", asm.tokens));
                        }
                        end_reason = er;
                        break;
                    }
                    WorkerEvent::Error(msg) => {
                        let err_ch = json!({"error": {"message": msg, "type": "server_error"}});
                        let _ = sse_tx.send(Ok(format!("data: {err_ch}\n\n"))).await;
                        let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        return;
                    }
                }
            }

            let tail = asm.finish();
            all_raw_deltas.extend(tail.clone());
            let mut final_ds = scrub_deltas(scrubber.as_mut(), tail);
            final_ds.extend(scrub_tail(scrubber.as_mut()));
            for d in final_ds {
                let lp_chunk = match &d {
                    Delta::Content(_) if want_lp && !pending_lps.is_empty() => {
                        let items = std::mem::take(&mut pending_lps);
                        Some(crate::request_opts::chat_logprobs_json(&items, |tid| {
                            tok.token_bytes(tid, false)
                        }))
                    }
                    Delta::Reasoning(_) | Delta::Call { .. } => {
                        pending_lps.clear();
                        None
                    }
                    _ => None,
                };
                let delta_json = match d {
                    Delta::Reasoning(r) => json!({"reasoning_content": r}),
                    Delta::Content(c) => json!({"content": c}),
                    Delta::Call {
                        index,
                        id,
                        name,
                        arguments,
                    } => json!({
                        "tool_calls": [{
                            "index": index,
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        }]
                    }),
                };
                let mut choice = json!({"index": 0, "delta": delta_json, "finish_reason": Value::Null});
                if let Some(lpv) = lp_chunk {
                    choice["logprobs"] = lpv;
                }
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [choice]
                });
                let _ = sse_tx.send(Ok(format!("data: {chunk}\n\n"))).await;
            }

            let fin = finish_str(end_reason, asm.calls_emitted > 0);
            let dt = req_t0.elapsed().as_secs_f64();
            crate::rprintln!(
                "[glm53-req] DONE id={} pt={} gen={} wall={:.2}s ({:.1} tok/s) finish={}",
                req_id,
                prompt_len,
                asm.tokens,
                dt,
                asm.tokens as f64 / dt.max(1e-6),
                fin,
            );
            log_tool_trace(turn_trace.as_ref(), &tok, &raw_ids, &all_raw_deltas, fin);
            let done_chunk_str = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]
            })
            .to_string();
            if let Some(ot) = otel_req {
                ot.end(&done_chunk_str);
            }
            let _ = sse_tx.send(Ok(format!("data: {done_chunk_str}\n\n"))).await;
            if include_usage {
                let comp_toks = asm.tokens;
                let u_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_len + comp_toks,
                        "prompt_tokens_details": { "cached_tokens": cached_toks }
                    }
                });
                let _ = sse_tx.send(Ok(format!("data: {u_chunk}\n\n"))).await;
            }
            let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
            if matches!(end_reason, EndReason::Stop) {
                if let Some((a_t, nv)) = a_turn {
                    spawn_turn_resume_from_deltas(&a_t, nv, scrub_mode, all_raw_deltas);
                }
            }
        });

        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(sse_rx)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        resp.headers_mut()
            .insert(header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        let mut asm = OutputAssembler::new(
            ren.enable_thinking,
            ren.tools_offered,
            ren.catalogue,
            ren.max_calls,
            eos_ids.clone(),
            stops,
        )
        .with_eos_control(min_tokens, ignore_eos);
        let mut scrubber = scrub_msgs
            .as_ref()
            .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
        let mut raw_ids = Vec::new();
        let mut raw_deltas = Vec::new();
        let mut end_reason = EndReason::Stop;
        let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
        let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut content_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();

        let mut cached_toks = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Admitted(c) => {
                    cached_toks = c;
                    crate::prefix_audit::observe_admission(audit_snap.take(), c);
                }
                WorkerEvent::Logprob(lp) => {
                    next_tok_lp = Some(lp);
                }
                WorkerEvent::Token(id) => {
                    let tok_lp = next_tok_lp.take();
                    if id == crate::glm53::config::GLM53_THINK_START_ID
                        || id == crate::glm53::config::GLM53_THINK_END_ID
                    {
                        pending_lps.clear();
                    } else if want_lp && !eos_ids.contains(&id) {
                        if let Some(lp) = tok_lp {
                            pending_lps.push(lp);
                        }
                    }
                    raw_ids.push(id);
                    let ds = asm.push_token(&tok, id);
                    for d in &ds {
                        match d {
                            Delta::Content(_) if want_lp && !pending_lps.is_empty() => {
                                content_lps.append(&mut pending_lps);
                            }
                            Delta::Reasoning(_) | Delta::Call { .. } => {
                                pending_lps.clear();
                            }
                            _ => {}
                        }
                    }
                    raw_deltas.extend(ds);
                    if asm.stopped() {
                        break;
                    }
                }
                WorkerEvent::Done(er) => {
                    end_reason = er;
                    break;
                }
                WorkerEvent::Error(msg) => {
                    return json_resp(500, ApiError { status: 500, code: "server_error", message: msg }.json());
                }
            }
        }
        let tail = asm.finish();
        for d in &tail {
            if matches!(d, Delta::Content(_)) && want_lp && !pending_lps.is_empty() {
                content_lps.append(&mut pending_lps);
            } else if matches!(d, Delta::Reasoning(_) | Delta::Call { .. }) {
                pending_lps.clear();
            }
        }
        raw_deltas.extend(tail);
        let fin = finish_str(end_reason, asm.calls_emitted > 0);
        log_tool_trace(turn_trace.as_ref(), &tok, &raw_ids, &raw_deltas, fin);

        let mut scrubbed = scrub_deltas(scrubber.as_mut(), raw_deltas);
        scrubbed.extend(scrub_tail(scrubber.as_mut()));

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for d in scrubbed {
            match d {
                Delta::Reasoning(r) => reasoning.push_str(&r),
                Delta::Content(c) => content.push_str(&c),
                Delta::Call {
                    id,
                    name,
                    arguments,
                    ..
                } => tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments}
                })),
            }
        }
        let mut msg = serde_json::Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert(
            "content".into(),
            if content.is_empty() && !tool_calls.is_empty() {
                Value::Null
            } else {
                json!(content)
            },
        );
        if !reasoning.is_empty() {
            msg.insert("reasoning_content".into(), json!(reasoning));
        }
        let tool_calls_turn = if a_turn.is_some() { tool_calls.clone() } else { Vec::new() };
        if !tool_calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        let comp_toks = asm.tokens;
        let dt = req_t0.elapsed().as_secs_f64();
        crate::rprintln!(
            "[glm53-req] DONE id={} pt={} gen={} wall={:.2}s ({:.1} tok/s) finish={}",
            req_id,
            prompt_len,
            comp_toks,
            dt,
            comp_toks as f64 / dt.max(1e-6),
            fin,
        );
        let lp_field = if want_lp {
            crate::request_opts::chat_logprobs_json(&content_lps, |tid| tok.token_bytes(tid, false))
        } else {
            Value::Null
        };
        let resp_json = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "logprobs": lp_field,
                "finish_reason": fin
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_len + comp_toks,
                "prompt_tokens_details": { "cached_tokens": cached_toks }
            }
        });
        let _ = ToolCatalogue::default();
        if matches!(end_reason, EndReason::Stop) {
            if let Some((a_t, nv)) = a_turn {
                spawn_turn_resume_assistant_msg(a_t, nv, content, tool_calls_turn);
            }
        }
        let mut resp = json_resp(200, resp_json.to_string());
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    }
}

fn spawn_turn_resume_from_deltas(
    a: &Arc<AppState>,
    nv: Value,
    scrub_mode: crate::tool_scrub::Mode,
    raw_deltas: Vec<Delta>,
) {
    let mut scrubber = (scrub_mode != crate::tool_scrub::Mode::Off)
        .then(|| crate::tool_scrub::Scrubber::new(scrub_mode, &crate::tool_scrub::messages_from_json(nv.get("messages"))));
    let mut scrubbed = scrub_deltas(scrubber.as_mut(), raw_deltas);
    scrubbed.extend(scrub_tail(scrubber.as_mut()));
    let mut content = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    for d in scrubbed {
        match d {
            Delta::Reasoning(_) => {}
            Delta::Content(c) => content.push_str(&c),
            Delta::Call { id, name, arguments, .. } => {
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments}
                }));
            }
        }
    }
    spawn_turn_resume_assistant_msg(Arc::clone(a), nv, content, tool_calls);
}

fn spawn_turn_resume_assistant_msg(
    a: Arc<AppState>,
    mut nv: Value,
    content: String,
    tool_calls: Vec<Value>,
) {
    if content.is_empty() && tool_calls.is_empty() {
        return;
    }
    let Some(msgs) = nv.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let mut amsg = serde_json::Map::new();
    amsg.insert("role".into(), json!("assistant"));
    if !content.is_empty() {
        amsg.insert("content".into(), json!(content));
    } else {
        amsg.insert("content".into(), Value::Null);
    }
    if !tool_calls.is_empty() {
        amsg.insert("tool_calls".into(), Value::Array(tool_calls));
    }
    msgs.push(Value::Object(amsg));
    nv["add_generation_prompt"] = Value::Bool(false);
    tokio::task::spawn_blocking(move || {
        if let Ok(ren) = render_chat_request_with_defaults(
            &nv,
            a.settings.arch,
            &a.tok,
            &a.settings.reasoning_defaults,
        ) {
            if ren.prompt_ids.len() >= 128 {
                crate::turn_resume::post(ren.prompt_ids);
            }
        }
    });
}

async fn text_completions(State(a): State<Arc<AppState>>, body: String) -> Response {
    if crate::server::admit_gate_busy() {
        return crate::server::server_busy();
    }
    m::add(&m::REQUESTS, 1);
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let Some(prompt_str) = v.get("prompt").and_then(Value::as_str) else {
        return json_resp(400, ApiError::bad("'prompt' string is required").json());
    };
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if let Err(msg) = crate::request_opts::validate_n(&v) {
        return json_resp(400, ApiError::bad(msg).json());
    }
    let samp = match crate::request_opts::parse_sampling(
        &v,
        a.settings.temperature,
        a.settings.top_p,
        a.settings.top_k,
    ) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let (temperature, top_p, top_k) = (samp.temperature, samp.top_p, samp.top_k);
    crate::request_opts::note_top_k_shortlist(top_k, 64, "GLM-5.3");
    let (min_p, repetition_penalty, frequency_penalty, presence_penalty) = (
        samp.min_p,
        samp.repetition_penalty,
        samp.frequency_penalty,
        samp.presence_penalty,
    );
    let stops = match crate::request_opts::parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let seed = samp.seed.unwrap_or_else(crate::request_opts::random_seed);
    let req_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let min_tokens = match crate::request_opts::parse_min_tokens(&v) {
        Ok(m) => m,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let ignore_eos = match crate::request_opts::parse_ignore_eos(&v) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let lp_req = match crate::request_opts::parse_completion_logprobs(&v) {
        Ok(l) => l,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let as_token_ids = match crate::request_opts::parse_return_tokens_as_token_ids(&v) {
        Ok(b) => b,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let logprobs = crate::request_opts::gate_logprobs_with_scrub(lp_req);
    let want_lp = logprobs.is_some();
    let rf_input = resolve_schema_input(&v);
    let req_schema = crate::json_schema::compile_request_schema(
        rf_input.as_ref(),
        &a.tok,
        false,
        None,
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();

    let mut prompt_ids = if prompt_str.len() >= 65_536 {
        let tok_enc = Arc::clone(&a.tok);
        let p_owned = prompt_str.to_string();
        match tokio::task::spawn_blocking(move || tok_enc.encode(&p_owned, false)).await {
            Ok(Ok(ids)) if !ids.is_empty() => ids,
            Ok(Ok(_)) => return json_resp(400, ApiError::bad("'prompt' encoded to 0 tokens").json()),
            Ok(Err(e)) => return json_resp(400, ApiError::bad(format!("encode failed: {e}")).json()),
            Err(_) => return json_resp(500, ApiError::bad("tokenization task failed").json()),
        }
    } else {
        match a.tok.encode(prompt_str, false) {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => return json_resp(400, ApiError::bad("'prompt' encoded to 0 tokens").json()),
            Err(e) => return json_resp(400, ApiError::bad(format!("encode failed: {e}")).json()),
        }
    };
    if let Err(msg) = crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false) {
        return json_resp(400, ApiError::bad(msg).json());
    }
    if prompt_ids.len() >= a.settings.max_seq_len {
        return json_resp(
            400,
            ApiError::bad("prompt exceeds max_seq_len")
                .code("context_length_exceeded")
                .json(),
        );
    }
    let room = a.settings.max_seq_len - prompt_ids.len();
    let max_new = req_max.unwrap_or(room).min(room).max(1);
    let prompt_len = prompt_ids.len();
    let req_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());

    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();
    let job = Job {
        prompt_ids,
        images: Vec::new(),
        vl_digest: 0,
        vis_pos_map: None,
        max_new_tokens: max_new,
        min_tokens,
        ignore_eos,
        sample: RowSampleCfg {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
        },
        seed,
        eos_ids: a.settings.eos_ids.clone(),
        think_budget: crate::think_budget::resolve_request_budget(max_new, None, true),
        schema: req_schema.mask,
        loop_detect: a.settings.loop_detect,
        logprobs,
        prefix_ckpt_positions: Vec::new(),
        tx,
    };
    if a.worker.submit(job).is_err() {
        return json_resp(503, ApiError::bad("GLM-5.3 worker unavailable").json());
    }

    let model_name = a.settings.model_name.clone();
    let created = a.created;
    let tok = a.tok.clone();
    let eos_ids = a.settings.eos_ids.clone();

    if stream {
        let backlog_cap = crate::server::stream_backlog_events().max(128);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<String, Infallible>>(backlog_cap);
        tokio::spawn(async move {
            let mut dec = tok.stream_decoder();
            let mut stop_m = StopMatcher::new(stops);
            let mut comp_toks = 0usize;
            let mut end_reason = EndReason::Stop;
            let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut lp_char_off = 0usize;
            let mut cached_toks = 0usize;
            while let Some(ev) = rx.recv().await {
                match ev {
                    WorkerEvent::Admitted(c) => {
                        cached_toks = c;
                    }
                    WorkerEvent::Logprob(lp) => {
                        next_tok_lp = Some(lp);
                    }
                    WorkerEvent::Token(id) => {
                        let tok_lp = next_tok_lp.take();
                        if eos_ids.contains(&id)
                            && crate::request_opts::eos_stop_allowed(comp_toks, min_tokens, ignore_eos)
                        {
                            break;
                        }
                        if want_lp {
                            if let Some(lp) = tok_lp {
                                pending_lps.push(lp);
                            }
                        }
                        comp_toks += 1;
                        let piece = dec.push(id);
                        let vis = stop_m.push(&piece);
                        if !vis.is_empty() {
                            let lpv = if want_lp && !pending_lps.is_empty() {
                                let items = std::mem::take(&mut pending_lps);
                                let j = crate::request_opts::completion_logprobs_json_ex(
                                    &items,
                                    lp_char_off,
                                    |tid| tok.token_bytes(tid, false),
                                    as_token_ids,
                                );
                                lp_char_off += vis.chars().count();
                                j
                            } else {
                                Value::Null
                            };
                            let ch = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": vis, "logprobs": lpv, "finish_reason": Value::Null}]
                            });
                            if sse_tx.send(Ok(format!("data: {ch}\n\n"))).await.is_err() {
                                return;
                            }
                        }
                        if stop_m.stopped {
                            break;
                        }
                    }
                    WorkerEvent::Done(er) => {
                        end_reason = er;
                        break;
                    }
                    WorkerEvent::Error(msg) => {
                        let err_ch = json!({"error": {"message": msg, "type": "server_error"}});
                        let _ = sse_tx.send(Ok(format!("data: {err_ch}\n\n"))).await;
                        let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        return;
                    }
                }
            }
            let rem = dec.finish();
            let vis_tail = format!("{}{}", stop_m.push(&rem), stop_m.finish());
            if !vis_tail.is_empty() {
                let lpv = if want_lp && !pending_lps.is_empty() {
                    let items = std::mem::take(&mut pending_lps);
                    crate::request_opts::completion_logprobs_json_ex(&items, lp_char_off, |tid| {
                        tok.token_bytes(tid, false)
                    }, as_token_ids)
                } else {
                    Value::Null
                };
                let ch = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": vis_tail, "logprobs": lpv, "finish_reason": Value::Null}]
                });
                let _ = sse_tx.send(Ok(format!("data: {ch}\n\n"))).await;
            }
            let fin = finish_str(end_reason, false);
            let done_ch = json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "", "logprobs": Value::Null, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_len + comp_toks,
                    "prompt_tokens_details": { "cached_tokens": cached_toks }
                }
            });
            let _ = sse_tx.send(Ok(format!("data: {done_ch}\n\n"))).await;
            let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
        });

        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(sse_rx)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        resp.headers_mut()
            .insert(header::HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        let mut dec = tok.stream_decoder();
        let mut stop_m = StopMatcher::new(stops);
        let mut out_text = String::new();
        let mut comp_toks = 0usize;
        let mut end_reason = EndReason::Stop;
        let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
        let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut all_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut cached_toks = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Admitted(c) => {
                    cached_toks = c;
                }
                WorkerEvent::Logprob(lp) => {
                    next_tok_lp = Some(lp);
                }
                WorkerEvent::Token(id) => {
                    let tok_lp = next_tok_lp.take();
                    if eos_ids.contains(&id)
                        && crate::request_opts::eos_stop_allowed(comp_toks, min_tokens, ignore_eos)
                    {
                        break;
                    }
                    if want_lp {
                        if let Some(lp) = tok_lp {
                            pending_lps.push(lp);
                        }
                    }
                    comp_toks += 1;
                    let piece = dec.push(id);
                    let vis = stop_m.push(&piece);
                    if !vis.is_empty() {
                        out_text.push_str(&vis);
                        if want_lp {
                            all_lps.append(&mut pending_lps);
                        }
                    }
                    if stop_m.stopped {
                        break;
                    }
                }
                WorkerEvent::Done(er) => {
                    end_reason = er;
                    break;
                }
                WorkerEvent::Error(msg) => {
                    return json_resp(500, ApiError { status: 500, code: "server_error", message: msg }.json());
                }
            }
        }
        let rem = dec.finish();
        let vis_tail = format!("{}{}", stop_m.push(&rem), stop_m.finish());
        if !vis_tail.is_empty() {
            out_text.push_str(&vis_tail);
            if want_lp {
                all_lps.append(&mut pending_lps);
            }
        }
        let fin = finish_str(end_reason, false);
        let lp_field = if want_lp {
            crate::request_opts::completion_logprobs_json_ex(&all_lps, 0, |tid| tok.token_bytes(tid, false), as_token_ids)
        } else {
            Value::Null
        };
        let mut resp = json_resp(
            200,
            json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": out_text, "logprobs": lp_field, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_len + comp_toks,
                    "prompt_tokens_details": { "cached_tokens": cached_toks }
                }
            })
            .to_string(),
        );
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    }
}
