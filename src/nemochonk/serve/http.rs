//! `nemochonk::serve::http` — Full-parity OpenAI-compatible HTTP/SSE router for NemoChonk
//! (`Nano-95B` & `Flash-422B`):
//!   - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/*id`,
//!     `/v1/tokenize`, `/v1/detokenize`, `/health`, `/metrics`
//!   - Tekken v15 `[THINK]`/`[/THINK]` -> `reasoning_content` & `[TOOL_CALLS]`/`[ARGS]` -> `tool_calls`
//!   - Universal `crate::reasoning_opts` (`reasoning_effort: 0` emits 0 reasoning tokens!)
//!   - Universal `crate::request_opts` + exact full-vocab `logprobs` + `return_tokens_as_token_ids`
//!   - `StopMatcher`, `tool_scrub::`, `tool_trace::`, `think_budget::`, `json_schema::`, `otel::`,
//!     `prompt_tokens_details.cached_tokens`, and 30-layer Pixtral Vision multimodal images!

use super::metrics as m;
use super::sample::RowSampleCfg;
use super::{EndReason, Job, WorkerEvent, WorkerHandle};
use crate::nemochonk::chat::parser::{NemoChonkStreamDelta, NemoChonkStreamParser};
use crate::nemochonk::chat::tekken::{TekkenStreamDecoder, TekkenTokenizer};
use crate::nemochonk::chat::template::{
    render_chat_prompt, NemoChonkChunk, NemoChonkMessage, NemoChonkRenderedPrompt,
    NemoChonkToolCall, NemoChonkToolDef,
};
use crate::nemochonk::vision::preproc::{
    process_image_urls_batch, PreprocessedImage, MAX_IMAGES_PER_REQUEST, MAX_TOTAL_PATCHES,
};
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
    pub has_vision: bool,
    pub max_seq_len: usize,
    pub default_max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub default_min_p: f32,
    pub eos_ids: Vec<u32>,
    pub loop_detect: Option<(usize, usize)>,
    pub default_think_budget: Option<usize>,
    pub reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
}

pub struct AppState {
    pub settings: HttpSettings,
    pub tok: Arc<TekkenTokenizer>,
    pub worker: Arc<WorkerHandle>,
    pub created: i64,
    pub otel: Option<Arc<crate::otel::OtelSink>>,
}

struct ApiError {
    status: u16,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn bad(msg: impl Into<String>) -> Self {
        Self {
            status: 400,
            code: "invalid_request_error",
            message: msg.into(),
        }
    }

    fn code(mut self, c: &'static str) -> Self {
        self.code = c;
        self
    }

    fn json(&self) -> String {
        json!({
            "error": {
                "message": self.message,
                "type": self.code,
                "code": self.code
            }
        })
        .to_string()
    }
}

/// Linear KMP-backed streaming stop-sequence matcher (`ST-SERV-010`) with exact partial-prefix
/// holdback so split stop prefixes are never leaked into SSE chunks even for multi-KB stop strings.
pub struct StopMatcher {
    stops: Vec<String>,
    buf: String,
    pub stopped: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            buf: String::new(),
            stopped: false,
        }
    }

    pub fn push(&mut self, piece: &str) -> String {
        if self.stopped || piece.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return piece.to_string();
        }
        let prev_len = self.buf.len();
        self.buf.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            let mut start = prev_len.saturating_sub(s.len().saturating_sub(1));
            while start > 0 && !self.buf.is_char_boundary(start) {
                start -= 1;
            }
            if let Some(pos) = self.buf[start..].find(s.as_str()) {
                let abs = start + pos;
                earliest = Some(earliest.map_or(abs, |e| e.min(abs)));
            }
        }
        if let Some(pos) = earliest {
            self.stopped = true;
            let out = self.buf[..pos].to_string();
            self.buf.clear();
            return out;
        }
        let keep = self
            .stops
            .iter()
            .map(|st| crate::server::helpers::partial_overlap(&self.buf, st.as_str()))
            .max()
            .unwrap_or(0);
        if self.buf.len() > keep {
            let mut cut = self.buf.len() - keep;
            while cut > 0 && !self.buf.is_char_boundary(cut) {
                cut -= 1;
            }
            let out = self.buf[..cut].to_string();
            self.buf.drain(..cut);
            out
        } else {
            String::new()
        }
    }

    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}

pub fn router(app: Arc<AppState>) -> Router {
    crate::server::apply_common_shell(
        Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(text_completions))
            .route("/v1/models", get(models))
            .route("/v1/models/*id", get(model_one))
            .route("/v1/tokenize", post(tokenize))
            .route("/tokenize", post(tokenize))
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

struct NemoChonkNextTurn {
    tok: Arc<TekkenTokenizer>,
    msgs: Vec<NemoChonkMessage>,
    tools: Vec<NemoChonkToolDef>,
    resolved: crate::reasoning_opts::ResolvedReasoning,
    rf_input: Option<Value>,
}

impl NemoChonkNextTurn {
    fn post_parsed(
        self,
        content: String,
        parsed: &[crate::nemochonk::chat::parser::NemoChonkParsedToolCall],
    ) {
        let tool_calls = parsed
            .iter()
            .map(|tc| NemoChonkToolCall {
                id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            })
            .collect();
        self.post(content, tool_calls);
    }

    fn post(mut self, content: String, tool_calls: Vec<NemoChonkToolCall>) {
        let eos_tok = self.tok.special_ids.eos;
        self.msgs.push(NemoChonkMessage::Assistant {
            thinking: None,
            thinking_closed: false,
            content,
            tool_calls,
            prefix: false,
        });
        let job = move || {
            if let Ok(mut ren) = render_chat_prompt(
                &self.tok,
                &self.msgs,
                &self.tools,
                &self.resolved,
                self.rf_input.as_ref(),
            ) {
                if let Some(pos) = ren.tokens.iter().rposition(|&t| t == eos_tok) {
                    ren.tokens.truncate(pos + 1);
                    crate::turn_resume::post(ren.tokens);
                }
            }
        };
        match tokio::runtime::Handle::try_current() {
            Ok(h) => {
                h.spawn_blocking(job);
            }
            Err(_) => job(),
        }
    }
}

struct PreparedChat {
    rendered: NemoChonkRenderedPrompt,
    images: Vec<PreprocessedImage>,
    vl_digest: u64,
    enable_thinking: bool,
    effort_label: String,
    think_budget: Option<usize>,
    tools_active: bool,
    known_tool_names: Option<Vec<String>>,
    prompt_text_for_trace: String,
    audit_snap: Option<crate::prefix_audit::AuditSnap>,
    next_turn: Option<NemoChonkNextTurn>,
    /// Tokens appended to the prompt to force a tool call; the reply parser must see them first.
    forced_call: Vec<u32>,
}

fn parse_content_chunks(
    content: Option<&Value>,
    tok: &TekkenTokenizer,
    has_vision: bool,
    allow_images: bool,
    images: &mut Vec<PreprocessedImage>,
    total_patches: &mut usize,
) -> Result<Vec<NemoChonkChunk>, ApiError> {
    let mut chunks = Vec::new();
    let Some(c) = content else {
        return Ok(chunks);
    };
    if c.is_null() {
        return Ok(chunks);
    }
    if let Some(s) = c.as_str() {
        if !s.is_empty() {
            chunks.push(NemoChonkChunk::Text(s.to_string()));
        }
        return Ok(chunks);
    }
    if let Some(arr) = c.as_array() {
        enum PendingPart<'a> {
            Text(&'a str),
            Img(usize),
        }
        let mut order: Vec<PendingPart<'_>> = Vec::with_capacity(arr.len());
        let mut img_urls: Vec<&str> = Vec::new();
        for item in arr {
            let ty = item.get("type").and_then(Value::as_str).unwrap_or("text");
            match ty {
                "text" | "input_text" => {
                    if let Some(t) = item.get("text").and_then(Value::as_str) {
                        if !t.is_empty() {
                            order.push(PendingPart::Text(t));
                        }
                    }
                }
                "image_url" | "input_image" => {
                    if !allow_images {
                        return Err(ApiError::bad("system messages cannot contain images"));
                    }
                    if !has_vision {
                        return Err(ApiError::bad("vision encoder not present in this model"));
                    }
                    if images.len() + img_urls.len() >= MAX_IMAGES_PER_REQUEST {
                        return Err(ApiError::bad(format!(
                            "too many images in request (max {MAX_IMAGES_PER_REQUEST})"
                        )));
                    }
                    let url = item
                        .get("image_url")
                        .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                        .or_else(|| item.get("url").and_then(Value::as_str))
                        .ok_or_else(|| ApiError::bad("image_url missing 'url'"))?;
                    order.push(PendingPart::Img(img_urls.len()));
                    img_urls.push(url);
                }
                other => {
                    return Err(ApiError::bad(format!(
                        "unsupported content part type '{other}'"
                    )));
                }
            }
        }
        let decoded = process_image_urls_batch(&img_urls, tok.image_cfg)
            .map_err(|e| ApiError::bad(format!("image preprocess failed: {e:#}")))?;
        let mut base_img_idx = images.len();
        for pre in &decoded {
            *total_patches += pre.n_patches();
            if *total_patches > MAX_TOTAL_PATCHES {
                return Err(ApiError::bad(format!(
                    "total image patches {} exceeds limit {MAX_TOTAL_PATCHES}",
                    *total_patches
                )));
            }
        }
        for part in order {
            match part {
                PendingPart::Text(t) => chunks.push(NemoChonkChunk::Text(t.to_string())),
                PendingPart::Img(local_idx) => {
                    let pre = &decoded[local_idx];
                    chunks.push(NemoChonkChunk::Image {
                        image_idx: base_img_idx + local_idx,
                        width_tokens: pre.n_cols,
                        height_tokens: pre.n_rows,
                    });
                }
            }
        }
        images.extend(decoded);
        return Ok(chunks);
    }
    Err(ApiError::bad("message 'content' must be a string, array, or null"))
}

fn prepare_chat_request(
    v: &Value,
    tok: &Arc<TekkenTokenizer>,
    has_vision: bool,
    reasoning_defaults: &crate::reasoning_opts::ServerReasoningDefaults,
) -> Result<PreparedChat, ApiError> {
    let raw_msgs = v
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad("'messages' array is required"))?;
    let mut msgs = Vec::with_capacity(raw_msgs.len());
    let mut images = Vec::new();
    let mut total_patches = 0usize;
    let mut prompt_text_for_trace = String::new();

    for m in raw_msgs {
        if m.get("audio").is_some_and(|x| !x.is_null()) {
            return Err(ApiError::bad("audio message inputs are not supported"));
        }
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("message missing 'role'"))?;
        match role {
            "system" | "developer" => {
                let chunks = parse_content_chunks(
                    m.get("content"),
                    tok,
                    has_vision,
                    false,
                    &mut images,
                    &mut total_patches,
                )?;
                let mut s = String::new();
                for ch in chunks {
                    if let NemoChonkChunk::Text(t) = ch {
                        if !s.is_empty() {
                            s.push('\n');
                        }
                        s.push_str(&t);
                    }
                }
                prompt_text_for_trace.push_str(&s);
                prompt_text_for_trace.push('\n');
                msgs.push(NemoChonkMessage::System(s));
            }
            "user" => {
                let chunks = parse_content_chunks(
                    m.get("content"),
                    tok,
                    has_vision,
                    true,
                    &mut images,
                    &mut total_patches,
                )?;
                for ch in &chunks {
                    if let NemoChonkChunk::Text(t) = ch {
                        prompt_text_for_trace.push_str(t);
                        prompt_text_for_trace.push('\n');
                    }
                }
                msgs.push(NemoChonkMessage::User(chunks));
            }
            "assistant" => {
                let chunks = parse_content_chunks(
                    m.get("content"),
                    tok,
                    has_vision,
                    false,
                    &mut images,
                    &mut total_patches,
                )?;
                let mut content = String::new();
                for ch in chunks {
                    if let NemoChonkChunk::Text(t) = ch {
                        content.push_str(&t);
                    }
                }
                let thinking = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(Value::as_str)
                    .map(|s| s.to_string());
                let prefix = m.get("prefix").and_then(Value::as_bool).unwrap_or(false);
                let mut tool_calls = Vec::new();
                if let Some(arr) = m.get("tool_calls").and_then(Value::as_array) {
                    for tc in arr {
                        let id = tc.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                        let arguments = match f.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        tool_calls.push(NemoChonkToolCall { id, name, arguments });
                    }
                } else if let Some(fc) = m.get("function_call").and_then(Value::as_object) {
                    let name = fc.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                    let arguments = match fc.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => "{}".to_string(),
                    };
                    tool_calls.push(NemoChonkToolCall {
                        id: String::new(),
                        name,
                        arguments,
                    });
                }
                msgs.push(NemoChonkMessage::Assistant {
                    thinking,
                    thinking_closed: !prefix || !content.is_empty() || !tool_calls.is_empty(),
                    content,
                    tool_calls,
                    prefix,
                });
            }
            "tool" | "function" => {
                let tool_call_id = m
                    .get("tool_call_id")
                    .or_else(|| m.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let chunks = parse_content_chunks(
                    m.get("content"),
                    tok,
                    has_vision,
                    true,
                    &mut images,
                    &mut total_patches,
                )?;
                msgs.push(NemoChonkMessage::Tool {
                    tool_call_id,
                    chunks,
                });
            }
            other => return Err(ApiError::bad(format!("unsupported message role '{other}'"))),
        }
    }

    let mut parsed_tools = Vec::new();
    if let Some(raw_tools) = v.get("tools") {
        if !raw_tools.is_null() {
            let arr = raw_tools
                .as_array()
                .ok_or_else(|| ApiError::bad("'tools' must be an array"))?;
            for (ti, t) in arr.iter().enumerate() {
                let ty = t.get("type").and_then(Value::as_str).unwrap_or("function");
                if ty != "function" {
                    return Err(ApiError::bad(format!(
                        "tools[{ti}]: unsupported tool type '{ty}'"
                    )));
                }
                let f = t.get("function").unwrap_or(t);
                let name = f
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad(format!("tools[{ti}]: tool missing 'name'")))?
                    .to_string();
                if name.is_empty()
                    || name.len() > 64
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Err(ApiError::bad(format!(
                        "tools[{ti}]: function name '{name}' must match [A-Za-z0-9_-]{{1,64}}"
                    )));
                }
                if f.get("strict").and_then(Value::as_bool) == Some(true) {
                    return Err(ApiError::bad(format!(
                        "strict tools are not supported (function '{name}': strict=true)"
                    )));
                }
                let description = f
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let parameters = match f.get("parameters") {
                    None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
                    Some(p) if p.is_object() => p.clone(),
                    Some(_) => {
                        return Err(ApiError::bad(format!(
                            "tools[{ti}]: parameters must be a JSON object"
                        )));
                    }
                };
                parsed_tools.push(NemoChonkToolDef {
                    name,
                    description,
                    parameters,
                });
            }
        }
    }

    let tc_act = crate::request_opts::parse_tool_choice(v.get("tool_choice")).map_err(ApiError::bad)?;
    if !parsed_tools.is_empty() && v.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
        return Err(ApiError::bad("parallel_tool_calls=false is not supported"));
    }
    let keep_on_none = crate::request_opts::keep_tools_when_none_enabled();
    let (tools, tools_active, known_tool_names) = if parsed_tools.is_empty() {
        (Vec::new(), false, None)
    } else if tc_act.is_none() {
        if keep_on_none {
            (parsed_tools, false, None)
        } else {
            (Vec::new(), false, None)
        }
    } else if let Some(named) = tc_act.named() {
        let matched: Vec<NemoChonkToolDef> = parsed_tools
            .into_iter()
            .filter(|t| t.name == named)
            .collect();
        if matched.is_empty() {
            return Err(ApiError::bad(format!(
                "tool_choice specified unknown function '{named}'"
            )));
        }
        (matched, true, Some(vec![named.to_string()]))
    } else {
        let names: Vec<String> = parsed_tools.iter().map(|t| t.name.clone()).collect();
        (parsed_tools, true, Some(names))
    };

    let rf_input = crate::request_opts::resolve_schema_input(v);
    if tools_active {
        if let Some(rf) = rf_input.as_ref() {
            let rty = rf.get("type").and_then(Value::as_str).unwrap_or("text");
            if rty == "json_object" || rty == "json_schema" {
                return Err(ApiError::bad(
                    "cannot combine active tools with JSON response_format",
                ));
            }
        }
    }

    let resolved = crate::reasoning_opts::resolve_request(v, reasoning_defaults, true)
        .map_err(ApiError::bad)?;
    let mut rendered = render_chat_prompt(tok, &msgs, &tools, &resolved, rf_input.as_ref())
        .map_err(|e| ApiError::bad(format!("chat template render failed: {e:#}")))?;

    // tool_choice "required" / named function: the reply starts inside the call, as the template
    // would write it (`[TOOL_CALLS]`, then name and `[ARGS]` when named). It has no reasoning part.
    let mut forced_call = Vec::new();
    let forced = tc_act.named().is_some() || tc_act == crate::request_opts::ToolChoiceAction::Required;
    if tools_active && forced && !rendered.starts_in_reasoning {
        forced_call.push(tok.special_ids.tool_calls);
        if let Some(name) = tc_act.named() {
            forced_call.extend(tok.encode_ordinary(name));
            forced_call.push(tok.special_ids.args);
        }
        rendered.tokens.extend_from_slice(&forced_call);
    }

    let vl_digest = if images.is_empty() {
        0u64
    } else {
        let slices: Vec<&[u8]> = images.iter().map(|im| im.sha256.as_slice()).collect();
        crate::prefix_pool::hash_vl_tag(&slices)
    };
    let effort_label = if !resolved.enable_thinking {
        "off".to_string()
    } else {
        resolved
            .effort
            .map(|e| format!("{e:?}"))
            .unwrap_or_else(|| "default".to_string())
    };

    let audit_snap = if crate::prefix_audit::Mode::audit_enabled() {
        let first_role = raw_msgs
            .first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let first_text = raw_msgs
            .first()
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let raw_tools = v.get("tools").and_then(Value::as_array).map(Vec::as_slice);
        let tc_none = tc_act.is_none();
        Some(crate::prefix_audit::AuditSnap::build(
            &prompt_text_for_trace,
            &rendered.tokens,
            first_role,
            first_text,
            raw_tools,
            tools_active,
            tc_none,
            resolved.enable_thinking,
        ))
    } else {
        None
    };

    let enable_thinking = resolved.enable_thinking && forced_call.is_empty();
    let think_budget = resolved.budget;
    let next_turn = (crate::turn_resume::accepting() && images.is_empty()).then(|| NemoChonkNextTurn {
        tok: Arc::clone(tok),
        msgs,
        tools,
        resolved,
        rf_input,
    });

    Ok(PreparedChat {
        rendered,
        images,
        vl_digest,
        enable_thinking,
        effort_label,
        think_budget,
        tools_active,
        known_tool_names,
        prompt_text_for_trace,
        audit_snap,
        next_turn,
        forced_call,
    })
}

async fn tokenize(State(a): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return json_resp(400, ApiError::bad(format!("invalid JSON: {e}")).json()),
    };
    let trunc_limit = match crate::request_opts::parse_truncate_prompt_tokens(&v) {
        Ok(t) => t,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let a2 = a.clone();
    if v.get("messages").is_some() {
        let res = tokio::task::spawn_blocking(move || -> Result<Vec<u32>, ApiError> {
            let mut prep = prepare_chat_request(
                &v,
                &a2.tok,
                a2.settings.has_vision,
                &a2.settings.reasoning_defaults,
            )?;
            crate::request_opts::apply_truncate_prompt_tokens(
                &mut prep.rendered.tokens,
                trunc_limit,
                !prep.images.is_empty(),
            )
            .map_err(ApiError::bad)?;
            Ok(prep.rendered.tokens)
        })
        .await;
        match res {
            Ok(Ok(ids)) => json_resp(
                200,
                json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len})
                    .to_string(),
            ),
            Ok(Err(e)) => json_resp(e.status, e.json()),
            Err(_) => json_resp(500, ApiError::bad("tokenize failed").json()),
        }
    } else if let Some(p) = v.get("prompt").or_else(|| v.get("text")).and_then(Value::as_str) {
        let s = p.to_string();
        let add_special = v.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(true);
        match tokio::task::spawn_blocking(move || -> Vec<u32> {
            let mut ids = Vec::new();
            if add_special {
                ids.push(a2.tok.special_ids.bos);
            }
            ids.extend(a2.tok.encode_ordinary(&s));
            ids
        })
        .await
        {
            Ok(mut ids) => {
                if let Err(msg) =
                    crate::request_opts::apply_truncate_prompt_tokens(&mut ids, trunc_limit, false)
                {
                    return json_resp(400, ApiError::bad(msg).json());
                }
                json_resp(
                    200,
                    json!({"tokens": ids, "count": ids.len(), "max_model_len": a.settings.max_seq_len})
                        .to_string(),
                )
            }
            Err(_) => json_resp(400, ApiError::bad("tokenization failed").json()),
        }
    } else {
        json_resp(400, ApiError::bad("provide 'messages', 'prompt', or 'text'").json())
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
    let mut ids = Vec::with_capacity(arr.len());
    for x in arr {
        let Some(u) = x.as_u64().and_then(|n| u32::try_from(n).ok()) else {
            return json_resp(400, ApiError::bad("'tokens' must contain valid non-negative integer IDs").json());
        };
        ids.push(u);
    }
    let skip = v
        .get("skip_special_tokens")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    match a.tok.decode(&ids, skip) {
        Ok(text) => json_resp(
            200,
            json!({"model": a.settings.model_name, "text": text, "prompt": text}).to_string(),
        ),
        Err(e) => json_resp(400, ApiError::bad(format!("detokenize failed: {e}")).json()),
    }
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

fn log_tool_trace(
    turn: Option<&crate::tool_trace::Turn>,
    tok: &TekkenTokenizer,
    raw_ids: &[u32],
    content: &str,
    parser: &NemoChonkStreamParser,
    finish: &str,
) {
    let Some(turn) = turn else { return };
    let raw = tok.decode(raw_ids, false).unwrap_or_default();
    let after = raw.rsplit_once("[/THINK]").map_or(raw.as_str(), |x| x.1);
    let calls: Vec<crate::tokenizer::ToolCall> = parser
        .finalized_tool_calls()
        .iter()
        .map(|tc| crate::tokenizer::ToolCall {
            id: tc.id.clone(),
            kind: "function".into(),
            function: crate::tokenizer::FunctionCall {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            },
        })
        .collect();
    crate::tool_trace::log(turn, &raw, after, Some(content), &calls, finish);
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
    let min_p = if v.get("min_p").is_some() {
        samp.min_p
    } else if samp.temperature > 0.0 {
        a.settings.default_min_p
    } else {
        0.0
    };
    crate::request_opts::note_top_k_shortlist(samp.top_k, 64, "NemoChonk");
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
    let req_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false)
    {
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

    let rf_input = crate::request_opts::resolve_schema_input(&v);
    let a_prep = a.clone();
    let prep_res = tokio::task::spawn_blocking(move || {
        prepare_chat_request(
            &v,
            &a_prep.tok,
            a_prep.settings.has_vision,
            &a_prep.settings.reasoning_defaults,
        )
    })
    .await;

    let mut prep = match prep_res {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return json_resp(e.status, e.json()),
        Err(_) => return json_resp(500, ApiError::bad("request preparation failed").json()),
    };
    if let Err(msg) = crate::request_opts::apply_truncate_prompt_tokens(
        &mut prep.rendered.tokens,
        trunc_limit,
        !prep.images.is_empty(),
    ) {
        return json_resp(400, ApiError::bad(msg).json());
    }

    let vocab_tbl = a.tok.vocab_table();
    let open_think_tok = (!prep.rendered.starts_in_reasoning).then_some(a.tok.special_ids.think);
    let req_schema = crate::json_schema::compile_request_schema_for_vocab_with_optional_open(
        rf_input.as_ref(),
        &vocab_tbl,
        prep.enable_thinking,
        open_think_tok,
        Some(a.tok.special_ids.end_think),
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();

    if prep.rendered.tokens.len() >= a.settings.max_seq_len {
        return json_resp(
            400,
            ApiError::bad(format!(
                "prompt length {} exceeds max_seq_len {}",
                prep.rendered.tokens.len(),
                a.settings.max_seq_len
            ))
            .code("context_length_exceeded")
            .json(),
        );
    }
    let prompt_len = prep.rendered.tokens.len();
    let room = a.settings.max_seq_len - prompt_len;
    let max_new = req_max.unwrap_or(room).min(room).max(1);
    let eff_think_budget = crate::think_budget::resolve_request_budget(
        max_new,
        think_budget_choice.resolve(prep.think_budget.or(a.settings.default_think_budget)),
        prep.enable_thinking,
    );
    let req_t0 = std::time::Instant::now();
    crate::rprintln!(
        "[nemochonk-req] START id={} stream={} pt={} imgs={} max_new={} T={:.2} top_p={:.2} min_p={:.4} top_k={} effort={} think={} think_budget={:?}",
        req_id,
        stream,
        prompt_len,
        prep.images.len(),
        max_new,
        samp.temperature,
        samp.top_p,
        min_p,
        samp.top_k,
        prep.effort_label,
        prep.enable_thinking,
        eff_think_budget,
    );

    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();
    let job = Job {
        prompt_ids: prep.rendered.tokens,
        images: prep.images,
        image_spans: prep.rendered.image_spans,
        vl_digest: prep.vl_digest,
        max_new_tokens: max_new,
        min_tokens,
        ignore_eos,
        sample: RowSampleCfg {
            temperature: samp.temperature,
            top_p: samp.top_p,
            min_p,
            top_k: samp.top_k,
            repetition_penalty: samp.repetition_penalty,
            frequency_penalty: samp.frequency_penalty,
            presence_penalty: samp.presence_penalty,
            seed,
            seed_explicit: samp.seed.is_some(),
        },
        eos_ids: a.settings.eos_ids.clone(),
        think_budget: eff_think_budget,
        schema: req_schema.mask,
        loop_detect: a.settings.loop_detect,
        logprobs,
        tx,
    };
    if a.worker.submit(job).is_err() {
        return json_resp(503, ApiError::bad("NemoChonk worker unavailable").json());
    }

    let model_name = a.settings.model_name.clone();
    let created = a.created;
    let tok = a.tok.clone();
    let eos_ids = a.settings.eos_ids.clone();
    let starts_in_reasoning = prep.rendered.starts_in_reasoning;
    let tools_active = prep.tools_active;
    let known_tool_names = prep.known_tool_names.clone();
    let mut req_metrics = crate::metrics::Req::start(prompt_len);
    let mut audit_snap = prep.audit_snap;
    let next_turn = prep.next_turn;
    let forced_call = prep.forced_call;
    let turn_trace = trace_ctx
        .then(|| {
            crate::tool_trace::capture(
                &prep.prompt_text_for_trace,
                json!({"id": req_id, "model": model_name}),
            )
        })
        .flatten();

    if stream {
        let backlog_cap = crate::server::stream_backlog_events().max(128);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<String, Infallible>>(backlog_cap);
        tokio::spawn(async move {
            let mut parser = NemoChonkStreamParser::with_tool_policy(
                starts_in_reasoning,
                tools_active,
                known_tool_names,
            );
            let mut stop_m = StopMatcher::new(stops);
            let mut scrubber = scrub_msgs
                .as_ref()
                .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
            let mut active_tool_idx: Option<usize> = None;
            let mut raw_ids = forced_call.clone();
            let mut content_acc = String::new();
            let mut comp_toks = 0usize;
            let mut end_reason = EndReason::Stop;
            let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut cached_toks = 0usize;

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

            let sp = tok.special_ids;
            for &id in &forced_call {
                if let NemoChonkStreamDelta::ToolCallStart { index, id, name, initial_args } =
                    parser.push_token(&tok, id)
                {
                    active_tool_idx = Some(index);
                    let ch = json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": initial_args}}]}, "finish_reason": Value::Null}]
                    });
                    let s = ch.to_string();
                    if let Some(ref ot) = otel_req {
                        ot.delta(&s);
                    }
                    let _ = sse_tx.send(Ok(format!("data: {s}\n\n"))).await;
                }
            }
            loop {
                // A client that hangs up while nothing is being sent (prompt reading, held-back text) is seen
                // here, not at the next chunk: dropping `rx` frees the lane on both ranks.
                let ev = tokio::select! { ev = rx.recv() => ev, _ = sse_tx.closed() => return };
                let Some(ev) = ev else { break };
                match ev {
                    WorkerEvent::Admitted(c) => {
                        cached_toks = c;
                        req_metrics.cached(c as u64);
                        crate::prefix_audit::observe_admission(audit_snap.take(), c);
                    }
                    WorkerEvent::Logprob(lp) => next_tok_lp = Some(lp),
                    WorkerEvent::Token(id) => {
                        let tok_lp = next_tok_lp.take();
                        let allowed_eos = eos_ids.contains(&id)
                            && crate::request_opts::eos_stop_allowed(comp_toks, min_tokens, ignore_eos);
                        if allowed_eos {
                            let _ = parser.push_token(&tok, sp.eos);
                            break;
                        }
                        if id == sp.think || id == sp.end_think {
                            pending_lps.clear();
                        } else if want_lp {
                            if let Some(lp) = tok_lp {
                                pending_lps.push(lp);
                            }
                        }
                        comp_toks += 1;
                        req_metrics.tok();
                        raw_ids.push(id);
                        let delta = parser.push_token(&tok, id);
                        let (delta_json, lp_chunk) = match delta {
                            NemoChonkStreamDelta::None => continue,
                            NemoChonkStreamDelta::Stop { .. } => break,
                            NemoChonkStreamDelta::Reasoning(r) => {
                                pending_lps.clear();
                                let out = if let Some(sc) = scrubber.as_mut() {
                                    sc.push_reasoning(&r).into_owned()
                                } else {
                                    r
                                };
                                if out.is_empty() {
                                    continue;
                                }
                                (json!({"reasoning_content": out}), None)
                            }
                            NemoChonkStreamDelta::Content(c) => {
                                let vis = stop_m.push(&c);
                                if vis.is_empty() {
                                    if stop_m.stopped {
                                        break;
                                    }
                                    continue;
                                }
                                content_acc.push_str(&vis);
                                let out = if let Some(sc) = scrubber.as_mut() {
                                    sc.push_content(&vis).into_owned()
                                } else {
                                    vis
                                };
                                if out.is_empty() {
                                    if stop_m.stopped {
                                        break;
                                    }
                                    continue;
                                }
                                let lpv = if want_lp && !pending_lps.is_empty() {
                                    let items = std::mem::take(&mut pending_lps);
                                    Some(crate::request_opts::chat_logprobs_json(&items, |tid| {
                                        tok.token_raw_bytes(tid)
                                    }))
                                } else {
                                    None
                                };
                                (json!({"content": out}), lpv)
                            }
                            NemoChonkStreamDelta::ToolCallStart {
                                index,
                                id,
                                name,
                                initial_args,
                            } => {
                                pending_lps.clear();
                                if let Some(prev_idx) = active_tool_idx.replace(index) {
                                    if let Some(sc) = scrubber.as_mut() {
                                        let rem = sc.finish_tool_args("");
                                        if !rem.is_empty() {
                                            let fl = json!({
                                                "id": req_id, "object": "chat.completion.chunk", "created": created,
                                                "model": model_name,
                                                "choices": [{"index": 0, "delta": {"tool_calls": [{"index": prev_idx, "function": {"arguments": rem}}]}, "finish_reason": Value::Null}]
                                            });
                                            let _ = sse_tx.send(Ok(format!("data: {fl}\n\n"))).await;
                                        }
                                    }
                                }
                                let args = if let Some(sc) = scrubber.as_mut() {
                                    sc.push_tool_args(&initial_args).into_owned()
                                } else {
                                    initial_args
                                };
                                (
                                    json!({
                                        "tool_calls": [{
                                            "index": index,
                                            "id": id,
                                            "type": "function",
                                            "function": {"name": name, "arguments": args}
                                        }]
                                    }),
                                    None,
                                )
                            }
                            NemoChonkStreamDelta::ToolCallArgsDelta { index, delta } => {
                                pending_lps.clear();
                                let args = if let Some(sc) = scrubber.as_mut() {
                                    sc.push_tool_args(&delta).into_owned()
                                } else {
                                    delta
                                };
                                if args.is_empty() {
                                    continue;
                                }
                                (
                                    json!({
                                        "tool_calls": [{
                                            "index": index,
                                            "function": {"arguments": args}
                                        }]
                                    }),
                                    None,
                                )
                            }
                        };
                        let mut choice =
                            json!({"index": 0, "delta": delta_json, "finish_reason": Value::Null});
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
                        if stop_m.stopped {
                            break;
                        }
                    }
                    WorkerEvent::Done(er) => {
                        end_reason = er;
                        break;
                    }
                    WorkerEvent::Error(msg) => {
                        req_metrics.finish("error");
                        let err_ch = json!({"error": {"message": msg, "type": "server_error"}});
                        let _ = sse_tx.send(Ok(format!("data: {err_ch}\n\n"))).await;
                        let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        return;
                    }
                }
            }

            let tail = stop_m.finish();
            if !tail.is_empty() {
                content_acc.push_str(&tail);
                let out = if let Some(sc) = scrubber.as_mut() {
                    sc.push_content(&tail).into_owned()
                } else {
                    tail
                };
                if !out.is_empty() {
                    let lpv = if want_lp && !pending_lps.is_empty() {
                        let items = std::mem::take(&mut pending_lps);
                        Some(crate::request_opts::chat_logprobs_json(&items, |tid| {
                            tok.token_raw_bytes(tid)
                        }))
                    } else {
                        None
                    };
                    let mut ch_obj = json!({"index": 0, "delta": {"content": out}, "finish_reason": Value::Null});
                    if let Some(lpv) = lpv {
                        ch_obj["logprobs"] = lpv;
                    }
                    let ch = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [ch_obj]
                    });
                    let _ = sse_tx.send(Ok(format!("data: {ch}\n\n"))).await;
                }
            }
            if let Some(sc) = scrubber.as_mut() {
                if let Some(prev_idx) = active_tool_idx.take() {
                    let t_rem = sc.finish_tool_args("");
                    if !t_rem.is_empty() {
                        let ch = json!({
                            "id": req_id, "object": "chat.completion.chunk", "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": prev_idx, "function": {"arguments": t_rem}}]}, "finish_reason": Value::Null}]
                        });
                        let _ = sse_tx.send(Ok(format!("data: {ch}\n\n"))).await;
                    }
                }
                let r_rem = sc.finish_reasoning("");
                if !r_rem.is_empty() {
                    let ch = json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"reasoning_content": r_rem}, "finish_reason": Value::Null}]
                    });
                    let _ = sse_tx.send(Ok(format!("data: {ch}\n\n"))).await;
                }
                let c_rem = sc.finish_content("");
                if !c_rem.is_empty() {
                    let lpv = if want_lp && !pending_lps.is_empty() {
                        let items = std::mem::take(&mut pending_lps);
                        Some(crate::request_opts::chat_logprobs_json(&items, |tid| {
                            tok.token_raw_bytes(tid)
                        }))
                    } else {
                        None
                    };
                    let mut ch_obj = json!({"index": 0, "delta": {"content": c_rem}, "finish_reason": Value::Null});
                    if let Some(lpv) = lpv {
                        ch_obj["logprobs"] = lpv;
                    }
                    let ch = json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                        "model": model_name,
                        "choices": [ch_obj]
                    });
                    let _ = sse_tx.send(Ok(format!("data: {ch}\n\n"))).await;
                }
            }

            let fin = finish_str(end_reason, parser.has_tool_calls());
            req_metrics.finish(fin);
            if let Some(nt) = next_turn {
                if !matches!(end_reason, EndReason::LoopDetected) {
                    nt.post_parsed(content_acc.clone(), parser.finalized_tool_calls());
                }
            }
            let dt = req_t0.elapsed().as_secs_f64();
            crate::rprintln!(
                "[nemochonk-req] DONE id={} pt={} cached={} gen={} wall={:.2}s ({:.1} tok/s) finish={}",
                req_id,
                prompt_len,
                cached_toks,
                comp_toks,
                dt,
                comp_toks as f64 / dt.max(1e-6),
                fin,
            );
            log_tool_trace(turn_trace.as_ref(), &tok, &raw_ids, &content_acc, &parser, fin);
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
        });

        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(sse_rx)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        resp.headers_mut().insert(
            header::HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        let mut parser = NemoChonkStreamParser::with_tool_policy(
            starts_in_reasoning,
            tools_active,
            known_tool_names,
        );
        let mut stop_m = StopMatcher::new(stops);
        let mut scrubber = scrub_msgs
            .as_ref()
            .map(|ms| crate::tool_scrub::Scrubber::new(scrub_mode, ms));
        let mut raw_ids = forced_call.clone();
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut comp_toks = 0usize;
        let mut end_reason = EndReason::Stop;
        let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
        let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut content_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
        let mut cached_toks = 0usize;
        let sp = tok.special_ids;
        for &id in &forced_call {
            let _ = parser.push_token(&tok, id);
        }

        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Admitted(c) => {
                    cached_toks = c;
                    req_metrics.cached(c as u64);
                    crate::prefix_audit::observe_admission(audit_snap.take(), c);
                }
                WorkerEvent::Logprob(lp) => next_tok_lp = Some(lp),
                WorkerEvent::Token(id) => {
                    let tok_lp = next_tok_lp.take();
                    if eos_ids.contains(&id)
                        && crate::request_opts::eos_stop_allowed(comp_toks, min_tokens, ignore_eos)
                    {
                        let _ = parser.push_token(&tok, sp.eos);
                        break;
                    }
                    if id == sp.think || id == sp.end_think {
                        pending_lps.clear();
                    } else if want_lp {
                        if let Some(lp) = tok_lp {
                            pending_lps.push(lp);
                        }
                    }
                    comp_toks += 1;
                    req_metrics.tok();
                    raw_ids.push(id);
                    match parser.push_token(&tok, id) {
                        NemoChonkStreamDelta::None => {}
                        NemoChonkStreamDelta::Stop { .. } => break,
                        NemoChonkStreamDelta::Reasoning(r) => {
                            pending_lps.clear();
                            reasoning.push_str(&r);
                        }
                        NemoChonkStreamDelta::Content(c) => {
                            let vis = stop_m.push(&c);
                            if !vis.is_empty() {
                                content.push_str(&vis);
                                if want_lp {
                                    content_lps.append(&mut pending_lps);
                                }
                            }
                            if stop_m.stopped {
                                break;
                            }
                        }
                        NemoChonkStreamDelta::ToolCallStart { .. }
                        | NemoChonkStreamDelta::ToolCallArgsDelta { .. } => {
                            pending_lps.clear();
                        }
                    }
                }
                WorkerEvent::Done(er) => {
                    end_reason = er;
                    break;
                }
                WorkerEvent::Error(msg) => {
                    req_metrics.finish("error");
                    return json_resp(
                        500,
                        ApiError {
                            status: 500,
                            code: "server_error",
                            message: msg,
                        }
                        .json(),
                    );
                }
            }
        }
        let _ = parser.push_token(&tok, sp.eos);
        let tail = stop_m.finish();
        if !tail.is_empty() {
            content.push_str(&tail);
            if want_lp {
                content_lps.append(&mut pending_lps);
            }
        }
        let fin = finish_str(end_reason, parser.has_tool_calls());
        req_metrics.finish(fin);
        if let Some(nt) = next_turn {
            if !matches!(end_reason, EndReason::LoopDetected) {
                nt.post_parsed(content.clone(), parser.finalized_tool_calls());
            }
        }
        log_tool_trace(turn_trace.as_ref(), &tok, &raw_ids, &content, &parser, fin);

        if let Some(sc) = scrubber.as_mut() {
            reasoning = sc.scrub_full(&reasoning).into_owned();
            content = sc.scrub_full(&content).into_owned();
        }
        let tool_calls: Vec<Value> = parser
            .finalized_tool_calls()
            .iter()
            .map(|tc| {
                let args = if let Some(sc) = scrubber.as_mut() {
                    sc.scrub_full(&tc.arguments).into_owned()
                } else {
                    tc.arguments.clone()
                };
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": args}
                })
            })
            .collect();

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
        if !tool_calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        let dt = req_t0.elapsed().as_secs_f64();
        crate::rprintln!(
            "[nemochonk-req] DONE id={} pt={} cached={} gen={} wall={:.2}s ({:.1} tok/s) finish={}",
            req_id,
            prompt_len,
            cached_toks,
            comp_toks,
            dt,
            comp_toks as f64 / dt.max(1e-6),
            fin,
        );
        let lp_field = if want_lp {
            crate::request_opts::chat_logprobs_json(&content_lps, |tid| tok.token_raw_bytes(tid))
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
        let mut resp = json_resp(200, resp_json.to_string());
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    }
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
    let (prompt_ids, echo_prefix): (Vec<u32>, Option<String>) = match v.get("prompt") {
        Some(Value::String(prompt_str)) => {
            let add_special = v.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(true);
            let mut ids = if add_special {
                vec![a.tok.special_ids.bos]
            } else {
                Vec::new()
            };
            if prompt_str.len() >= 16_384 {
                let s = prompt_str.clone();
                let a2 = a.clone();
                match tokio::task::spawn_blocking(move || a2.tok.encode_ordinary(&s)).await {
                    Ok(enc) => ids.extend(enc),
                    Err(_) => {
                        return json_resp(500, ApiError::bad("tokenization failed").json());
                    }
                }
            } else {
                ids.extend(a.tok.encode_ordinary(prompt_str));
            }
            let echo = v
                .get("echo")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                .then(|| prompt_str.clone());
            (ids, echo)
        }
        Some(Value::Array(arr)) if !arr.is_empty() && arr[0].is_u64() => {
            let mut ids = Vec::with_capacity(arr.len());
            for x in arr {
                let Some(u) = x.as_u64().and_then(|n| u32::try_from(n).ok()) else {
                    return json_resp(400, ApiError::bad("invalid token ID in 'prompt'").json());
                };
                if (u as usize) >= a.tok.vocab_size {
                    return json_resp(400, ApiError::bad(format!("token ID {u} >= vocab_size")).json());
                }
                ids.push(u);
            }
            let echo = if v.get("echo").and_then(Value::as_bool).unwrap_or(false) {
                a.tok.decode(&ids, false).ok()
            } else {
                None
            };
            (ids, echo)
        }
        _ => {
            return json_resp(
                400,
                ApiError::bad("'prompt' string or token-ID array is required").json(),
            );
        }
    };
    let prompt_ids = prompt_ids;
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
    let min_p = if v.get("min_p").is_some() {
        samp.min_p
    } else if samp.temperature > 0.0 {
        a.settings.default_min_p
    } else {
        0.0
    };
    crate::request_opts::note_top_k_shortlist(samp.top_k, 64, "NemoChonk");
    let stops = match crate::request_opts::parse_stops(v.get("stop")) {
        Ok(s) => s,
        Err(msg) => return json_resp(400, ApiError::bad(msg).json()),
    };
    let seed = samp.seed.unwrap_or_else(crate::request_opts::random_seed);
    let req_max = match crate::request_opts::parse_max_tokens(&v, a.settings.default_max_tokens, false)
    {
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
    let rf_input = crate::request_opts::resolve_schema_input(&v);
    let vocab_tbl = a.tok.vocab_table();
    let req_schema = crate::json_schema::compile_request_schema_for_vocab(
        rf_input.as_ref(),
        &vocab_tbl,
        false,
        None,
    );
    let schema_enforced = req_schema.enforced();
    let schema_unenforced = req_schema.is_unenforced();

    let mut prompt_ids = prompt_ids;
    if let Err(msg) =
        crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false)
    {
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
    let prompt_len = prompt_ids.len();
    let room = a.settings.max_seq_len - prompt_len;
    let max_new = req_max.unwrap_or(room).min(room).max(1);
    let req_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());

    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();
    let job = Job {
        prompt_ids,
        images: Vec::new(),
        image_spans: Vec::new(),
        vl_digest: 0,
        max_new_tokens: max_new,
        min_tokens,
        ignore_eos,
        sample: RowSampleCfg {
            temperature: samp.temperature,
            top_p: samp.top_p,
            min_p,
            top_k: samp.top_k,
            repetition_penalty: samp.repetition_penalty,
            frequency_penalty: samp.frequency_penalty,
            presence_penalty: samp.presence_penalty,
            seed,
            seed_explicit: samp.seed.is_some(),
        },
        eos_ids: a.settings.eos_ids.clone(),
        think_budget: crate::think_budget::resolve_request_budget(max_new, None, true),
        schema: req_schema.mask,
        loop_detect: a.settings.loop_detect,
        logprobs,
        tx,
    };
    if a.worker.submit(job).is_err() {
        return json_resp(503, ApiError::bad("NemoChonk worker unavailable").json());
    }

    let model_name = a.settings.model_name.clone();
    let created = a.created;
    let tok = a.tok.clone();
    let eos_ids = a.settings.eos_ids.clone();
    let mut req_metrics = crate::metrics::Req::start(prompt_len);

    if stream {
        let backlog_cap = crate::server::stream_backlog_events().max(128);
        let (sse_tx, sse_rx) = mpsc::channel::<Result<String, Infallible>>(backlog_cap);
        tokio::spawn(async move {
            let mut dec = TekkenStreamDecoder::new();
            let mut stop_m = StopMatcher::new(stops);
            let mut comp_toks = 0usize;
            let mut end_reason = EndReason::Stop;
            let mut next_tok_lp: Option<crate::request_opts::TokenLogprob> = None;
            let mut pending_lps: Vec<crate::request_opts::TokenLogprob> = Vec::new();
            let mut lp_char_off = 0usize;
            let mut cached_toks = 0usize;
            if let Some(ep) = echo_prefix {
                if !ep.is_empty() {
                    let ch = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": ep, "logprobs": Value::Null, "finish_reason": Value::Null}]
                    });
                    if sse_tx.send(Ok(format!("data: {ch}\n\n"))).await.is_err() {
                        return;
                    }
                }
            }
            loop {
                // A client that hangs up while nothing is being sent (prompt reading, held-back text) is seen
                // here, not at the next chunk: dropping `rx` frees the lane on both ranks.
                let ev = tokio::select! { ev = rx.recv() => ev, _ = sse_tx.closed() => return };
                let Some(ev) = ev else { break };
                match ev {
                    WorkerEvent::Admitted(c) => {
                        cached_toks = c;
                        req_metrics.cached(c as u64);
                    }
                    WorkerEvent::Logprob(lp) => next_tok_lp = Some(lp),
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
                        req_metrics.tok();
                        let piece = dec.push_token(&tok, id);
                        let vis = stop_m.push(&piece);
                        if !vis.is_empty() {
                            let lpv = if want_lp && !pending_lps.is_empty() {
                                let items = std::mem::take(&mut pending_lps);
                                let j = crate::request_opts::completion_logprobs_json_ex(
                                    &items,
                                    lp_char_off,
                                    |tid| tok.token_raw_bytes(tid),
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
                        req_metrics.finish("error");
                        let err_ch = json!({"error": {"message": msg, "type": "server_error"}});
                        let _ = sse_tx.send(Ok(format!("data: {err_ch}\n\n"))).await;
                        let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        return;
                    }
                }
            }
            let rem = dec.flush();
            let vis_tail = format!("{}{}", stop_m.push(&rem), stop_m.finish());
            if !vis_tail.is_empty() {
                let lpv = if want_lp && !pending_lps.is_empty() {
                    let items = std::mem::take(&mut pending_lps);
                    crate::request_opts::completion_logprobs_json_ex(
                        &items,
                        lp_char_off,
                        |tid| tok.token_raw_bytes(tid),
                        as_token_ids,
                    )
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
            req_metrics.finish(fin);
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
        resp.headers_mut().insert(
            header::HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
        crate::json_schema::attach_schema_header(&mut resp, schema_enforced, schema_unenforced);
        resp
    } else {
        let mut dec = TekkenStreamDecoder::new();
        let mut stop_m = StopMatcher::new(stops);
        let mut out_text = echo_prefix.unwrap_or_default();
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
                    req_metrics.cached(c as u64);
                }
                WorkerEvent::Logprob(lp) => next_tok_lp = Some(lp),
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
                    req_metrics.tok();
                    let piece = dec.push_token(&tok, id);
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
                    req_metrics.finish("error");
                    return json_resp(
                        500,
                        ApiError {
                            status: 500,
                            code: "server_error",
                            message: msg,
                        }
                        .json(),
                    );
                }
            }
        }
        let rem = dec.flush();
        let vis_tail = format!("{}{}", stop_m.push(&rem), stop_m.finish());
        if !vis_tail.is_empty() {
            out_text.push_str(&vis_tail);
            if want_lp {
                all_lps.append(&mut pending_lps);
            }
        }
        let fin = finish_str(end_reason, false);
        req_metrics.finish(fin);
        let lp_field = if want_lp {
            crate::request_opts::completion_logprobs_json_ex(
                &all_lps,
                0,
                |tid| tok.token_raw_bytes(tid),
                as_token_ids,
            )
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
