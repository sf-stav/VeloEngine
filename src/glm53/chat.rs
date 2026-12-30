//! `glm53::chat` — Exact GLM-5.3 & GLM-5.3-Flash chat template renderer and streaming
//! `<think>...</think>` + `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>`
//! + `StopMatcher` output assembler.

use super::config::Glm53Arch;
use crate::tokenizer::{QwenTokenizer, StreamByteDecoder};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static CALL_SEQ: AtomicU64 = AtomicU64::new(0);

const TOOL_XML_LRU_CAP: usize = 1024;

#[derive(Clone, Debug)]
struct ToolXmlEntry {
    id: String,
    name: String,
    canon_args: String,
    raw_xml: String,
}

fn tool_xml_lru() -> &'static Mutex<VecDeque<ToolXmlEntry>> {
    static CACHE: OnceLock<Mutex<VecDeque<ToolXmlEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(TOOL_XML_LRU_CAP)))
}

fn canonicalize_value(v: &Value) -> Value {
    crate::prefix_audit::canonicalize_json(v)
}

fn canonical_args_key_from_str(args_json: &str) -> String {
    match serde_json::from_str::<Value>(args_json) {
        Ok(v) => serde_json::to_string(&canonicalize_value(&v)).unwrap_or_else(|_| args_json.to_string()),
        Err(_) => args_json.trim().to_string(),
    }
}

fn canonical_args_key_from_map(mp: &Map<String, Value>) -> String {
    serde_json::to_string(&canonicalize_value(&Value::Object(mp.clone()))).unwrap_or_else(|_| "{}".to_string())
}

/// Record the verbatim `<tool_call>...</tool_call>` XML emitted by the model so multi-turn agent
/// requests replaying OpenAI JSON `tool_calls` re-serialize bit-identically for prefix cache hits!
pub fn record_verbatim_tool_xml(id: &str, name: &str, args_json: &str, raw_xml: &str) {
    if name.is_empty() || raw_xml.is_empty() {
        return;
    }
    let canon_args = canonical_args_key_from_str(args_json);
    if let Ok(mut guard) = tool_xml_lru().lock() {
        if !id.is_empty() {
            if let Some(pos) = guard.iter().position(|e| e.id == id) {
                guard.remove(pos);
            }
        }
        if guard.len() >= TOOL_XML_LRU_CAP {
            guard.pop_front();
        }
        guard.push_back(ToolXmlEntry {
            id: id.to_string(),
            name: name.to_string(),
            canon_args,
            raw_xml: raw_xml.to_string(),
        });
    }
}

fn lookup_verbatim_tool_xml(id: Option<&str>, name: &str, canon_args: &str) -> Option<String> {
    let mut guard = tool_xml_lru().lock().ok()?;
    // 1. Exact `(id, name, canon_args)` match (guards against client-modified args)
    if let Some(cid) = id {
        if let Some(pos) = guard
            .iter()
            .rposition(|e| e.id == cid && e.name == name && e.canon_args == canon_args)
        {
            let entry = guard.remove(pos)?;
            let xml = entry.raw_xml.clone();
            guard.push_back(entry);
            return Some(xml);
        }
    }
    // 2. Fallback: most recent `(name, canon_args)` match (when client strips or rewrites `call_id`)
    if let Some(pos) = guard
        .iter()
        .rposition(|e| e.name == name && e.canon_args == canon_args)
    {
        let entry = guard.remove(pos)?;
        let xml = entry.raw_xml.clone();
        guard.push_back(entry);
        return Some(xml);
    }
    None
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub fn bad(msg: impl Into<String>) -> Self {
        Self { status: 400, code: "invalid_request_error", message: msg.into() }
    }
    pub fn code(mut self, c: &'static str) -> Self {
        self.code = c;
        self
    }
    pub fn json(&self) -> String {
        json!({
            "error": {
                "message": self.message,
                "type": self.code,
                "code": self.code,
            }
        })
        .to_string()
    }
}

/// Maps `(tool_name, param_name) -> schema_type` so `<arg_value>` strings vs numbers/booleans/objects
/// round-trip identically to GLM-5.3's `v | tojson if v is not string else v` convention!
#[derive(Clone, Debug, Default)]
pub struct ToolCatalogue {
    pub param_types: HashMap<(String, String), String>,
}

impl ToolCatalogue {
    pub fn from_tools(tools: &[Value]) -> Self {
        let mut param_types = HashMap::new();
        for t in tools {
            let fn_obj = t.get("function").unwrap_or(t);
            let Some(tname) = fn_obj.get("name").and_then(Value::as_str) else { continue };
            if let Some(props) = fn_obj
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
            {
                for (pname, pschema) in props {
                    if let Some(ty) = pschema.get("type").and_then(Value::as_str) {
                        param_types.insert((tname.to_string(), pname.clone()), ty.to_string());
                    }
                }
            }
        }
        Self { param_types }
    }

    pub fn parse_arg_value(&self, tool_name: &str, key: &str, raw: &str) -> Value {
        let expected = self
            .param_types
            .get(&(tool_name.to_string(), key.to_string()))
            .map(String::as_str);
        match expected {
            Some("string") => Value::String(raw.to_string()),
            Some("integer") => raw
                .trim()
                .parse::<i64>()
                .map(|n| json!(n))
                .or_else(|_| serde_json::from_str(raw.trim()))
                .unwrap_or_else(|_| Value::String(raw.to_string())),
            Some("number") => raw
                .trim()
                .parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .or_else(|| serde_json::from_str(raw.trim()).ok())
                .unwrap_or_else(|| Value::String(raw.to_string())),
            Some("boolean") => match raw.trim() {
                "true" | "True" => Value::Bool(true),
                "false" | "False" => Value::Bool(false),
                _ => Value::String(raw.to_string()),
            },
            Some("object" | "array") => serde_json::from_str(raw.trim())
                .unwrap_or_else(|_| Value::String(raw.to_string())),
            _ => {
                // Heuristic when no parameter type is declared: parse JSON objects/arrays/bools/numbers, keep text as string.
                let tr = raw.trim();
                if tr.starts_with('{') || tr.starts_with('[') || tr == "true" || tr == "false" || tr == "null" {
                    if let Ok(v) = serde_json::from_str::<Value>(tr) {
                        return v;
                    }
                }
                if let Ok(n) = tr.parse::<i64>() {
                    return json!(n);
                }
                if let Ok(f) = tr.parse::<f64>() {
                    if let Some(num) = serde_json::Number::from_f64(f) {
                        return Value::Number(num);
                    }
                }
                Value::String(raw.to_string())
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderedRequest {
    pub prompt_text: String,
    pub prompt_ids: Vec<u32>,
    pub image_urls: Vec<String>,
    pub enable_thinking: bool,
    pub effort_header: Option<&'static str>,
    pub think_budget: Option<usize>,
    pub tools_offered: bool,
    pub catalogue: ToolCatalogue,
    pub max_calls: Option<usize>,
    pub audit_snap: Option<crate::prefix_audit::AuditSnap>,
    /// Pre-computed token-count checkpoint positions (`--prefix-tail-ckpt`) for multi-turn / tool prompts.
    pub prefix_ckpt_positions: Vec<usize>,
}

fn tool_to_json_clean(tool: &Map<String, Value>) -> String {
    let mut parts = Vec::with_capacity(tool.len());
    for (k, v) in tool {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        let k_json = serde_json::to_string(k).unwrap_or_else(|_| format!("\"{k}\""));
        let v_json = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
        parts.push(format!("{k_json}: {v_json}"));
    }
    format!("{{{}}}", parts.join(", "))
}

fn extract_media_url(item: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for &k in keys {
        if let Some(v) = item.get(k) {
            if let Some(s) = v.as_str() {
                return Some(s.to_string());
            }
            if let Some(u) = v.get("url").and_then(Value::as_str) {
                return Some(u.to_string());
            }
        }
    }
    None
}

fn render_visible_content(
    content: Option<&Value>,
    arch: Glm53Arch,
    image_urls: &mut Vec<String>,
) -> Result<String, ApiError> {
    let Some(c) = content else { return Ok(String::new()) };
    match c {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                    continue;
                }
                let Some(obj) = item.as_object() else { continue };
                let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match ty {
                    "text" | "input_text" | "output_text" | "" => {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    "image" | "image_url" | "input_image" => {
                        if arch == Glm53Arch::NextFlash {
                            let Some(u) = extract_media_url(obj, &["image_url", "image", "url"]) else {
                                return Err(ApiError::bad("image content part is missing a valid URL"));
                            };
                            image_urls.push(u);
                            out.push_str("<|begin_of_image|><|image|><|end_of_image|>");
                        } else {
                            out.push_str("<reminder>You are unable to process this image because you don't have multi-modal input ability. Try different methods.</reminder>");
                        }
                    }
                    "video" | "video_url" | "input_video" => {
                        if arch == Glm53Arch::NextFlash {
                            return Err(ApiError::bad(format!(
                                "content part type '{ty}' is not supported (text and images only)"
                            )));
                        } else {
                            out.push_str("<reminder>You are unable to process this video because you don't have multi-modal input ability. Try different methods.</reminder>");
                        }
                    }
                    "audio" | "audio_url" | "input_audio" => {
                        if arch == Glm53Arch::NextFlash {
                            return Err(ApiError::bad(format!(
                                "content part type '{ty}' is not supported (text and images only)"
                            )));
                        } else {
                            out.push_str("<reminder>You are unable to process this audio because you don't have multi-modal input ability. Try different methods.</reminder>");
                        }
                    }
                    other => {
                        return Err(ApiError::bad(format!(
                            "content part type '{other}' is not supported"
                        )));
                    }
                }
            }
            Ok(out)
        }
        other => Ok(other.to_string()),
    }
}

fn id_of(obj: &Value) -> Option<&str> {
    obj.get("tool_call_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| obj.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()))
}

fn render_single_tool_msg(
    m: &Value,
    arch: Glm53Arch,
    image_urls: &mut Vec<String>,
) -> Result<String, ApiError> {
    let txt = match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        other => render_visible_content(other, arch, image_urls)?,
    };
    Ok(format!("<tool_response>{txt}</tool_response>"))
}

/// Exact implementation of official `GLM-5.3` & `GLM-5.3-Flash` `chat_template.jinja`
/// (with OpenAI `tool_choice`, `enable_thinking`, `reasoning_effort`, `thinking`, `reasoning`,
/// and string `arguments` normalization).
pub fn render_chat_request(
    req: &Value,
    arch: Glm53Arch,
    tok: &QwenTokenizer,
) -> Result<RenderedRequest, ApiError> {
    let defaults = crate::reasoning_opts::ServerReasoningDefaults::default();
    render_chat_request_with_defaults(req, arch, tok, &defaults)
}

pub fn render_chat_request_with_defaults(
    req: &Value,
    arch: Glm53Arch,
    tok: &QwenTokenizer,
    defaults: &crate::reasoning_opts::ServerReasoningDefaults,
) -> Result<RenderedRequest, ApiError> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad("'messages' array is required"))?;
    if msgs.is_empty() {
        return Err(ApiError::bad("'messages' must not be empty"));
    }

    let add_generation_prompt = req
        .get("add_generation_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if let Some(ctk) = req.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        if !ctk.is_object() {
            return Err(ApiError::bad("'chat_template_kwargs' must be a JSON object"));
        }
    }
    let parse_opt_bool = |v: Option<&Value>, name: &str| -> Result<Option<bool>, ApiError> {
        match v.filter(|x| !x.is_null()) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(other) => Err(ApiError::bad(format!("'{name}' must be a boolean (got {other})"))),
        }
    };
    let clear_thinking = if let Some(b) = parse_opt_bool(
        req.pointer("/chat_template_kwargs/clear_thinking"),
        "chat_template_kwargs.clear_thinking",
    )? {
        b
    } else if let Some(b) = parse_opt_bool(req.get("clear_thinking"), "clear_thinking")? {
        b
    } else if let Some(b) = parse_opt_bool(
        req.pointer("/chat_template_kwargs/preserve_thinking"),
        "chat_template_kwargs.preserve_thinking",
    )? {
        !b
    } else if let Some(b) = parse_opt_bool(req.get("preserve_thinking"), "preserve_thinking")? {
        !b
    } else {
        false
    };

    // Universal reasoning effort & thinking toggle resolution (`crate::reasoning_opts`):
    // handles numeric `0`/`0.0`, `"0"`, `"none"`, `"off"`, `"no_think"`, `"disabled"`, `"minimal"`,
    // `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, `thinking`, `reasoning`, `enable_thinking`,
    // `chat_template_kwargs`, and server CLI `--reasoning-effort` / `--thinking`.
    let resolved = crate::reasoning_opts::resolve_request(req, defaults, true)
        .map_err(ApiError::bad)?;
    let enable_thinking = resolved.enable_thinking;
    let effective_effort =
        crate::reasoning_opts::EffortLevel::as_glm53_header(resolved.effort, enable_thinking);

    // Tool choice validation, catalogue filtering, and prompt-level forcing (`crate::request_opts`)
    let tc_act = crate::request_opts::parse_tool_choice(req.get("tool_choice"))
        .map_err(ApiError::bad)?;
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let all_tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut raw_tools: Vec<Value> = if tc_act.is_none() && !keep_none {
        Vec::new()
    } else if let Some(name) = tc_act.named() {
        let filt: Vec<Value> = all_tools
            .iter()
            .filter(|t| crate::request_opts::tool_def_name(t) == Some(name))
            .cloned()
            .collect();
        if filt.is_empty() { all_tools } else { filt }
    } else {
        all_tools
    };
    let audit_raw_tools = (crate::prefix_audit::Mode::audit_enabled() && !raw_tools.is_empty())
        .then(|| raw_tools.clone());
    if crate::prefix_audit::Mode::canon_enabled() && !raw_tools.is_empty() {
        raw_tools = crate::prefix_audit::canonicalize_tools(&raw_tools);
    }
    let max_calls = if req.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
        Some(1)
    } else {
        None
    };
    let prompt_has_tools = !raw_tools.is_empty();
    let tools_offered = prompt_has_tools && !tc_act.is_none();
    let catalogue = if tools_offered {
        ToolCatalogue::from_tools(&raw_tools)
    } else {
        ToolCatalogue::default()
    };
    let tc_force_line = tc_act.force_line(prompt_has_tools, keep_none);

    let mut prompt = String::with_capacity(2048);
    prompt.push_str("[gMASK]<sop>");
    if let Some(eff_hdr) = effective_effort {
        prompt.push_str("<|system|>Reasoning Effort: ");
        prompt.push_str(eff_hdr);
    }

    if prompt_has_tools {
        prompt.push_str("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in &raw_tools {
            let fn_val = t.get("function").unwrap_or(t);
            if let Some(obj) = fn_val.as_object() {
                if obj.get("defer_loading").and_then(Value::as_bool) != Some(true) {
                    prompt.push_str(&tool_to_json_clean(obj));
                    prompt.push('\n');
                }
            }
        }
        prompt.push_str("</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>");
    }

    // Track message/header byte offsets for `--prefix-tail-ckpt` multi-turn KV sharing.
    let mut header_end_byte: Option<usize> = prompt_has_tools.then_some(prompt.len());
    let mut msg_tail_bytes: Vec<(usize, usize)> = Vec::new();

    let mut last_user_idx: isize = -1;
    for (i, m) in msgs.iter().enumerate() {
        if m.get("role").and_then(Value::as_str) == Some("user") {
            last_user_idx = i as isize;
        }
    }

    let mut image_urls = Vec::new();
    let mut i = 0usize;
    while i < msgs.len() {
        let m = &msgs[i];
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "system" | "developer" => {
                prompt.push_str("<|system|>");
                prompt.push_str(&render_visible_content(m.get("content"), arch, &mut image_urls)?);
                if msg_tail_bytes.is_empty() {
                    header_end_byte = Some(prompt.len());
                }
            }
            "user" => {
                prompt.push_str("<|user|>");
                prompt.push_str(&render_visible_content(m.get("content"), arch, &mut image_urls)?);
                if i + 1 < msgs.len() {
                    msg_tail_bytes.push((i, prompt.len()));
                }
            }
            "assistant" => {
                prompt.push_str("<|assistant|>");
                let mut content = render_visible_content(m.get("content"), arch, &mut image_urls)?;
                let reasoning: Option<String> = if let Some(rc) = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    Some(rc.to_string())
                } else if let Some((before, after)) = content.split_once("</think>") {
                    let r = before.rsplit_once("<think>").map_or(before, |x| x.1).to_string();
                    content = after.to_string();
                    Some(r)
                } else {
                    None
                };
                if (!clear_thinking || (i as isize) > last_user_idx) && reasoning.is_some() {
                    prompt.push_str("<think>");
                    prompt.push_str(reasoning.as_deref().unwrap_or(""));
                    prompt.push_str("</think>");
                } else {
                    prompt.push_str("<think></think>");
                }
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    prompt.push_str(trimmed);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let fn_v = tc.get("function").unwrap_or(tc);
                        let name = fn_v.get("name").and_then(Value::as_str).unwrap_or("");
                        let args_map: Option<Map<String, Value>> = match fn_v.get("arguments") {
                            Some(Value::Object(mp)) => Some(mp.clone()),
                            Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s).ok(),
                            _ => None,
                        };
                        let canon_key = args_map
                            .as_ref()
                            .map(canonical_args_key_from_map)
                            .unwrap_or_else(|| "{}".to_string());
                        if let Some(raw_xml) = lookup_verbatim_tool_xml(id_of(tc), name, &canon_key) {
                            prompt.push_str(&raw_xml);
                            continue;
                        }
                        prompt.push_str("<tool_call>");
                        prompt.push_str(name);
                        if let Some(mp) = args_map {
                            for (k, v) in mp {
                                prompt.push_str("<arg_key>");
                                prompt.push_str(&k);
                                prompt.push_str("</arg_key><arg_value>");
                                match v {
                                    Value::String(sv) => prompt.push_str(&sv),
                                    other => prompt.push_str(&serde_json::to_string(&other).unwrap_or_default()),
                                }
                                prompt.push_str("</arg_value>");
                            }
                        }
                        prompt.push_str("</tool_call>");
                    }
                }
                if i + 1 < msgs.len() {
                    msg_tail_bytes.push((i, prompt.len()));
                }
            }
            "tool" => {
                // Consecutive tool messages form one `<|observation|>` block, sorted to match preceding assistant `tool_calls` IDs when bijective!
                prompt.push_str("<|observation|>");
                let block_start = i;
                let mut block_end = i;
                while block_end + 1 < msgs.len()
                    && msgs[block_end + 1].get("role").and_then(Value::as_str) == Some("tool")
                {
                    block_end += 1;
                }
                let prev_tcs = if block_start > 0
                    && msgs[block_start - 1].get("role").and_then(Value::as_str) == Some("assistant")
                {
                    msgs[block_start - 1].get("tool_calls").and_then(Value::as_array)
                } else {
                    None
                };

                let mut sorted_ok = false;
                if let Some(tcs) = prev_tcs {
                    let mut tc_ids = Vec::with_capacity(tcs.len());
                    let mut tc_seen = HashSet::new();
                    let mut all_tc_valid = !tcs.is_empty();
                    for tc in tcs {
                        if let Some(id) = id_of(tc) {
                            if !tc_seen.insert(id) {
                                all_tc_valid = false;
                                break;
                            }
                            tc_ids.push(id);
                        } else {
                            all_tc_valid = false;
                            break;
                        }
                    }
                    if all_tc_valid {
                        let mut by_id: HashMap<&str, &Value> = HashMap::new();
                        let mut all_res_valid = true;
                        for k in block_start..=block_end {
                            if let Some(rid) = id_of(&msgs[k]) {
                                if !tc_seen.contains(rid) || by_id.insert(rid, &msgs[k]).is_some() {
                                    all_res_valid = false;
                                    break;
                                }
                            } else {
                                all_res_valid = false;
                                break;
                            }
                        }
                        if all_res_valid {
                            for tid in tc_ids {
                                if let Some(tm) = by_id.get(tid) {
                                    prompt.push_str(&render_single_tool_msg(tm, arch, &mut image_urls)?);
                                }
                            }
                            sorted_ok = true;
                        }
                    }
                }
                if !sorted_ok {
                    for k in block_start..=block_end {
                        prompt.push_str(&render_single_tool_msg(&msgs[k], arch, &mut image_urls)?);
                    }
                }
                if block_end + 1 < msgs.len() {
                    msg_tail_bytes.push((block_end, prompt.len()));
                }
                i = block_end + 1;
                continue;
            }
            other => {
                return Err(ApiError::bad(format!("unsupported message role '{other}'")));
            }
        }
        i += 1;
    }

    if let Some(ref line) = tc_force_line {
        prompt.push_str("\n\n");
        prompt.push_str(line);
    }

    if add_generation_prompt {
        if enable_thinking {
            prompt.push_str("<|assistant|><think>");
        } else {
            prompt.push_str("<|assistant|><think></think>");
        }
    }

    let prompt_ids = tok
        .encode(&prompt, false)
        .map_err(|e| ApiError::bad(format!("tokenization failed: {e}")))?;

    let prefix_ckpt_positions = {
        let mut bytes_cand: Vec<usize> = Vec::with_capacity(3);
        if let Some(hb) = header_end_byte {
            if hb > 0 && hb < prompt.len() {
                bytes_cand.push(hb);
            }
        }
        let mut tail_cands: Vec<usize> = msg_tail_bytes
            .into_iter()
            .filter(|&(idx, bo)| {
                bo > 0 && bo < prompt.len() && (!clear_thinking || (idx as isize) > last_user_idx)
            })
            .map(|(_, bo)| bo)
            .collect();
        if tail_cands.len() > 2 {
            let n = tail_cands.len();
            tail_cands = vec![tail_cands[n - 2], tail_cands[n - 1]];
        }
        bytes_cand.extend(tail_cands);
        bytes_cand.dedup();
        let max_ckpt = prompt_ids.len().saturating_sub(1);
        let mut tok_pos: Vec<usize> = Vec::with_capacity(bytes_cand.len());
        for bo in bytes_cand {
            if let Ok(ids) = tok.encode(&prompt[..bo], false) {
                let p = ids.len();
                if p >= 256 && p < max_ckpt {
                    tok_pos.push(p);
                }
            }
        }
        tok_pos.sort_unstable();
        tok_pos.dedup();
        tok_pos
    };

    let audit_snap = crate::prefix_audit::Mode::audit_enabled().then(|| {
        let (first_role, first_text) = msgs
            .first()
            .map(|m| {
                let r = m.get("role").and_then(Value::as_str).unwrap_or("");
                let t = m
                    .get("content")
                    .map(crate::prefix_audit::normalize_content_for_hash)
                    .unwrap_or_default();
                (r, t)
            })
            .unwrap_or(("", String::new()));
        crate::prefix_audit::AuditSnap::build(
            &prompt,
            &prompt_ids,
            first_role,
            &first_text,
            audit_raw_tools.as_deref(),
            prompt_has_tools,
            tc_act.is_none(),
            enable_thinking,
        )
    });

    Ok(RenderedRequest {
        prompt_text: prompt,
        prompt_ids,
        image_urls,
        enable_thinking,
        effort_header: effective_effort,
        think_budget: resolved.budget,
        tools_offered,
        catalogue,
        max_calls,
        audit_snap,
        prefix_ckpt_positions,
    })
}

// =============================================================================
// Streaming Output Parser (`<think>...</think>` + `<tool_call>...` + `StopMatcher`)
// =============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    Call {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

pub fn partial_overlap(s: &str, marker: &str) -> usize {
    let mut best = 0;
    for (k, _) in marker.char_indices().skip(1) {
        if s.ends_with(&marker[..k]) {
            best = k;
        }
    }
    best
}

pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    pub stopped: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, held: String::new(), stopped: false }
    }
    pub fn push(&mut self, s: &str) -> String {
        if self.stopped || s.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return s.to_string();
        }
        self.held.push_str(s);
        self.settle(false)
    }
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        self.settle(true)
    }
    fn settle(&mut self, all: bool) -> String {
        if self.stops.is_empty() || self.held.is_empty() {
            return String::new();
        }
        if let Some(i) = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min() {
            let keep = self.held[..i].to_string();
            self.held.clear();
            self.stopped = true;
            return keep;
        }
        let hold = if all {
            0
        } else {
            self.stops.iter().map(|st| partial_overlap(&self.held, st)).max().unwrap_or(0)
        };
        let cut = self.held.len().saturating_sub(hold);
        if cut > 0 {
            self.held.drain(..cut).collect()
        } else {
            String::new()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Thinking,
    Content,
    ToolCall,
}

pub struct OutputAssembler {
    dec: Option<StreamByteDecoder>,
    mode: ParseMode,
    buf: String,
    tools_enabled: bool,
    catalogue: ToolCatalogue,
    max_calls: Option<usize>,
    eos_ids: Vec<u32>,
    stops: StopMatcher,
    pub calls_emitted: usize,
    pub tokens: usize,
    eos_hit: bool,
    min_tokens: usize,
    ignore_eos: bool,
}

impl OutputAssembler {
    pub fn new(
        in_thinking: bool,
        tools_enabled: bool,
        catalogue: ToolCatalogue,
        max_calls: Option<usize>,
        eos_ids: Vec<u32>,
        stops: Vec<String>,
    ) -> Self {
        Self {
            dec: None,
            mode: if in_thinking { ParseMode::Thinking } else { ParseMode::Content },
            buf: String::new(),
            tools_enabled,
            catalogue,
            max_calls,
            eos_ids,
            stops: StopMatcher::new(stops),
            calls_emitted: 0,
            tokens: 0,
            eos_hit: false,
            min_tokens: 0,
            ignore_eos: false,
        }
    }

    pub fn with_eos_control(mut self, min_tokens: usize, ignore_eos: bool) -> Self {
        self.min_tokens = min_tokens;
        self.ignore_eos = ignore_eos;
        self
    }

    pub fn stopped(&self) -> bool {
        self.eos_hit || self.stops.stopped || self.max_calls.map_or(false, |mc| self.calls_emitted >= mc)
    }

    pub fn push_token(&mut self, tok: &QwenTokenizer, id: u32) -> Vec<Delta> {
        if self.eos_ids.contains(&id)
            && crate::request_opts::eos_stop_allowed(self.tokens, self.min_tokens, self.ignore_eos)
        {
            self.eos_hit = true;
            return Vec::new();
        }
        self.tokens += 1;
        let text = self
            .dec
            .get_or_insert_with(|| tok.stream_decoder())
            .push(id);
        if text.is_empty() {
            return Vec::new();
        }
        self.push_str(&text)
    }

    pub fn push_str(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        let tail = self.dec.as_mut().map_or_else(String::new, |d| d.finish());
        if !tail.is_empty() {
            self.buf.push_str(&tail);
        }
        let mut out = self.drain(true);
        let st_tail = self.stops.finish();
        if !st_tail.is_empty() {
            out.push(Delta::Content(st_tail));
        }
        out
    }

    fn drain(&mut self, flush_all: bool) -> Vec<Delta> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            match self.mode {
                ParseMode::Thinking => {
                    // Strip leading `<think>` if emitted redundantly
                    if self.buf.starts_with("<think>") {
                        self.buf.drain(..7);
                        continue;
                    }
                    if let Some(pos) = self.buf.find("</think>") {
                        let r: String = self.buf.drain(..pos).collect();
                        self.buf.drain(..8);
                        if !r.is_empty() {
                            out.push(Delta::Reasoning(r));
                        }
                        self.mode = ParseMode::Content;
                        continue;
                    }
                    let hold = if flush_all {
                        0
                    } else {
                        partial_overlap(&self.buf, "</think>").max(partial_overlap(&self.buf, "<think>"))
                    };
                    let cut = self.buf.len().saturating_sub(hold);
                    if cut > 0 {
                        let r: String = self.buf.drain(..cut).collect();
                        out.push(Delta::Reasoning(r));
                    }
                    break;
                }
                ParseMode::Content => {
                    let think_pos = self.buf.find("<think>");
                    let tool_pos = if self.tools_enabled { self.buf.find("<tool_call>") } else { None };
                    match (think_pos, tool_pos) {
                        (Some(tp), Some(cp)) if tp < cp => {
                            if tp > 0 {
                                let before: String = self.buf.drain(..tp).collect();
                                let filtered = self.stops.push(&before);
                                if !filtered.is_empty() {
                                    out.push(Delta::Content(filtered));
                                }
                                if self.stops.stopped {
                                    self.buf.clear();
                                    break;
                                }
                            }
                            self.buf.drain(..7);
                            self.mode = ParseMode::Thinking;
                            continue;
                        }
                        (Some(tp), None) => {
                            if tp > 0 {
                                let before: String = self.buf.drain(..tp).collect();
                                let filtered = self.stops.push(&before);
                                if !filtered.is_empty() {
                                    out.push(Delta::Content(filtered));
                                }
                                if self.stops.stopped {
                                    self.buf.clear();
                                    break;
                                }
                            }
                            self.buf.drain(..7);
                            self.mode = ParseMode::Thinking;
                            continue;
                        }
                        (_, Some(pos)) => {
                            let before: String = self.buf.drain(..pos).collect();
                            self.buf.drain(..11);
                            let filtered = self.stops.push(&before);
                            if !filtered.is_empty() {
                                out.push(Delta::Content(filtered));
                            }
                            if self.stops.stopped {
                                self.buf.clear();
                                break;
                            }
                            self.mode = ParseMode::ToolCall;
                            continue;
                        }
                        (None, None) => {}
                    }
                    let hold = if flush_all {
                        0
                    } else {
                        let h1 = partial_overlap(&self.buf, "<think>");
                        let h2 = if self.tools_enabled {
                            partial_overlap(&self.buf, "<tool_call>")
                        } else {
                            0
                        };
                        h1.max(h2)
                    };
                    let cut = self.buf.len().saturating_sub(hold);
                    if cut > 0 {
                        let chunk: String = self.buf.drain(..cut).collect();
                        let filtered = self.stops.push(&chunk);
                        if !filtered.is_empty() {
                            out.push(Delta::Content(filtered));
                        }
                    }
                    break;
                }
                ParseMode::ToolCall => {
                    if let Some(end_pos) = self.buf.find("</tool_call>") {
                        let inner: String = self.buf.drain(..end_pos).collect();
                        self.buf.drain(..12);
                        if self.max_calls.map_or(true, |mc| self.calls_emitted < mc) {
                            let (name, arguments) = parse_glm53_tool_body(&inner, &self.catalogue);
                            let id = format!(
                                "call_{:08x}",
                                CALL_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
                            );
                            let raw_xml = format!("<tool_call>{inner}</tool_call>");
                            record_verbatim_tool_xml(&id, &name, &arguments, &raw_xml);
                            let idx = self.calls_emitted;
                            self.calls_emitted += 1;
                            out.push(Delta::Call { index: idx, id, name, arguments });
                        }
                        self.mode = ParseMode::Content;
                        continue;
                    }
                    if flush_all {
                        // Incomplete tool call at max_tokens: salvage if name exists, else drop cleanly
                        let inner = std::mem::take(&mut self.buf);
                        if !inner.trim().is_empty() && self.max_calls.map_or(true, |mc| self.calls_emitted < mc) {
                            let (name, arguments) = parse_glm53_tool_body(&inner, &self.catalogue);
                            if !name.is_empty() {
                                let id = format!(
                                    "call_{:08x}",
                                    CALL_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
                                );
                                let idx = self.calls_emitted;
                                self.calls_emitted += 1;
                                out.push(Delta::Call { index: idx, id, name, arguments });
                            }
                        }
                    }
                    break;
                }
            }
        }
        out
    }
}

/// Parse `{function-name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...` into `(name, json_args)`.
pub fn parse_glm53_tool_body(inner: &str, cat: &ToolCatalogue) -> (String, String) {
    let trimmed = inner.trim();
    let (name_part, mut rest) = match trimmed.find("<arg_key>") {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    let name = name_part.trim().to_string();
    let mut args = Map::new();
    while let Some(k_pos) = rest.find("<arg_key>") {
        rest = &rest[k_pos + 9..];
        let Some(k_end) = rest.find("</arg_key>") else { break };
        let key = rest[..k_end].trim().to_string();
        rest = &rest[k_end + 10..];
        let Some(v_pos) = rest.find("<arg_value>") else { break };
        rest = &rest[v_pos + 11..];
        let (val_raw, after) = match rest.find("</arg_value>") {
            Some(v_end) => (&rest[..v_end], &rest[v_end + 12..]),
            None => (rest, ""),
        };
        rest = after;
        let parsed = cat.parse_arg_value(&name, &key, val_raw);
        args.insert(key, parsed);
    }
    let json_args = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
    (name, json_args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_glm53_think_and_xml_tool_calls_streaming() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"}
                    }
                }
            }
        })];
        let cat = ToolCatalogue::from_tools(&tools);
        let mut asm = OutputAssembler::new(true, true, cat, None, vec![154820], vec![]);
        let chunks = [
            "Let me check ",
            "the weather.</th",
            "ink>Sure!<tool_",
            "call>get_weather<arg_key>city</arg_key><arg_value>90210</arg_value>",
            "<arg_key>days</arg_key><arg_value>3</arg_value>",
            "<arg_key>metric</arg_key><arg_value>true</arg_value></tool_call>",
        ];
        let mut deltas = Vec::new();
        for c in chunks {
            deltas.extend(asm.push_str(c));
        }
        deltas.extend(asm.finish());

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut call_name = String::new();
        let mut call_args = String::new();
        for d in deltas {
            match d {
                Delta::Reasoning(r) => reasoning.push_str(&r),
                Delta::Content(c) => content.push_str(&c),
                Delta::Call { name, arguments, .. } => {
                    call_name = name;
                    call_args = arguments;
                }
            }
        }
        assert_eq!(reasoning, "Let me check the weather.");
        assert_eq!(content, "Sure!");
        assert_eq!(call_name, "get_weather");
        let parsed: Value = serde_json::from_str(&call_args).unwrap();
        // `city` stays a JSON string ("90210") because schema says "string", while `days` is integer 3!
        assert_eq!(parsed["city"], json!("90210"));
        assert_eq!(parsed["days"], json!(3));
        assert_eq!(parsed["metric"], json!(true));
    }

    #[test]
    fn renders_flash_vision_and_moedsa_reminder_parity() {
        let tok_dir = std::path::Path::new("/mnt/models2/GLM-5.3-Flash-EXL3-K4-MC-MUL1");
        if !tok_dir.exists() {
            return;
        }
        let tok = crate::glm53::tok::load_tokenizer(tok_dir).unwrap();
        let req = json!({
            "reasoning_effort": "high",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                    {"type": "text", "text": "Describe this."}
                ]
            }]
        });
        let r_flash = render_chat_request(&req, Glm53Arch::NextFlash, &tok).unwrap();
        assert_eq!(
            r_flash.prompt_text,
            "[gMASK]<sop><|system|>Reasoning Effort: High<|user|><|begin_of_image|><|image|><|end_of_image|>Describe this.<|assistant|><think>"
        );
        assert_eq!(r_flash.image_urls.len(), 1);

        let r_moe = render_chat_request(&req, Glm53Arch::MoeDsa, &tok).unwrap();
        assert!(r_moe.prompt_text.contains("<reminder>You are unable to process this image"));
        assert!(r_moe.image_urls.is_empty());
    }

    #[test]
    fn verbatim_tool_call_xml_lru_replays_original_arg_order() {
        // Non-alphabetical arg order + whitespace that standard Map serialization would otherwise reorder!
        let raw_inner = "run_cmd<arg_key>zebra</arg_key><arg_value>10</arg_value><arg_key>alpha</arg_key><arg_value>hello</arg_value>";
        let cat = ToolCatalogue::default();
        let mut asm = OutputAssembler::new(false, true, cat, None, vec![154820], vec![]);
        let deltas = asm.push_str(&format!("<tool_call>{raw_inner}</tool_call>"));
        let (call_id, call_name, call_args) = match deltas.into_iter().next().unwrap() {
            Delta::Call { id, name, arguments, .. } => (id, name, arguments),
            other => panic!("expected Call, got {other:?}"),
        };
        assert_eq!(call_name, "run_cmd");
        let canon = canonical_args_key_from_str(&call_args);
        let replayed = lookup_verbatim_tool_xml(Some(&call_id), &call_name, &canon)
            .expect("LRU should find exact raw XML");
        assert_eq!(replayed, format!("<tool_call>{raw_inner}</tool_call>"));
        // Fallback by `(name, canon_args)` even when client drops or replaces `call_id`
        let replayed_noid = lookup_verbatim_tool_xml(None, &call_name, &canon)
            .expect("LRU fallback by (name, args) should hit");
        assert_eq!(replayed_noid, format!("<tool_call>{raw_inner}</tool_call>"));
        // Modified args must NOT hit stale XML!
        assert!(lookup_verbatim_tool_xml(Some(&call_id), &call_name, "{\"alpha\":\"changed\",\"zebra\":10}").is_none());
    }

    #[test]
    fn reasoning_effort_zero_and_off_aliases_omit_max_header_and_close_think() {
        let tok_dir = [
            "/mnt/models2/GLM-5.3-Flash-VeloQ1-2.25bpw",
            "/mnt/models2/GLM-5.3-Flash-EXL3-K4-MC-MUL1",
        ]
        .into_iter()
        .map(std::path::Path::new)
        .find(|p| p.join("tokenizer.json").exists());
        let Some(tok_dir) = tok_dir else {
            return;
        };
        let tok = crate::glm53::tok::load_tokenizer(tok_dir).unwrap();
        let off_cases = [
            json!({"reasoning_effort": 0, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning_effort": 0.0, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning_effort": "0", "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning_effort": "none", "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning_effort": "off", "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning_effort": "no_think", "messages": [{"role": "user", "content": "hi"}]}),
            json!({"thinking": false, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning": {"effort": 0}, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"reasoning": {"enabled": false}, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"enable_thinking": false, "messages": [{"role": "user", "content": "hi"}]}),
        ];
        for req in off_cases {
            let r = render_chat_request(&req, Glm53Arch::NextFlash, &tok).unwrap();
            assert!(!r.enable_thinking, "expected thinking off for {req}");
            assert!(
                !r.prompt_text.contains("Reasoning Effort:"),
                "must omit Reasoning Effort header when thinking off for {req}: {}",
                r.prompt_text
            );
            assert!(
                r.prompt_text.ends_with("<|assistant|><think></think>"),
                "must prefill closed <think></think> for {req}: {}",
                r.prompt_text
            );
        }

        let r_low = render_chat_request(
            &json!({"reasoning_effort": "low", "messages": [{"role": "user", "content": "hi"}]}),
            Glm53Arch::NextFlash,
            &tok,
        )
        .unwrap();
        assert!(r_low.enable_thinking);
        assert!(r_low.prompt_text.contains("<|system|>Reasoning Effort: Low"));
        assert!(r_low.prompt_text.ends_with("<|assistant|><think>"));

        let r_med = render_chat_request(
            &json!({"reasoning_effort": "medium", "messages": [{"role": "user", "content": "hi"}]}),
            Glm53Arch::NextFlash,
            &tok,
        )
        .unwrap();
        assert!(r_med.enable_thinking);
        assert!(r_med.prompt_text.contains("<|system|>Reasoning Effort: High"));

        // Invalid effort must return 400, never silently promote to Max
        let bad = render_chat_request(
            &json!({"reasoning_effort": "bogus", "messages": [{"role": "user", "content": "hi"}]}),
            Glm53Arch::NextFlash,
            &tok,
        );
        assert!(bad.is_err());

        // Server CLI default `--reasoning-effort 0` disables thinking when request omits it
        let cli_off = crate::reasoning_opts::ServerReasoningDefaults {
            effort: Some("0".into()),
            thinking: None,
        };
        let r_cli = render_chat_request_with_defaults(
            &json!({"messages": [{"role": "user", "content": "hi"}]}),
            Glm53Arch::NextFlash,
            &tok,
            &cli_off,
        )
        .unwrap();
        assert!(!r_cli.enable_thinking);
        assert!(!r_cli.prompt_text.contains("Reasoning Effort:"));

        // preserve_thinking=false acts as inverse alias of clear_thinking=true on prior turns,
        // and non-object chat_template_kwargs / non-bool clear_thinking are rejected with 400.
        let multi = json!({
            "chat_template_kwargs": {"preserve_thinking": false},
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "reasoning_content": "old_thought", "content": "a1"},
                {"role": "user", "content": "q2"}
            ]
        });
        let r_clear = render_chat_request(&multi, Glm53Arch::NextFlash, &tok).unwrap();
        assert!(!r_clear.prompt_text.contains("old_thought"), "preserve_thinking=false must drop prior reasoning");

        let multi_keep = json!({
            "chat_template_kwargs": {"preserve_thinking": true},
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "reasoning_content": "old_thought", "content": "a1"},
                {"role": "user", "content": "q2"}
            ]
        });
        let r_keep = render_chat_request(&multi_keep, Glm53Arch::NextFlash, &tok).unwrap();
        assert!(r_keep.prompt_text.contains("old_thought"), "preserve_thinking=true must keep prior reasoning");

        assert!(render_chat_request(
            &json!({"chat_template_kwargs": 42, "messages": [{"role": "user", "content": "hi"}]}),
            Glm53Arch::NextFlash,
            &tok,
        ).is_err());
        assert!(render_chat_request(
            &json!({"chat_template_kwargs": {"preserve_thinking": "yes"}, "messages": [{"role": "user", "content": "hi"}]}),
            Glm53Arch::NextFlash,
            &tok,
        ).is_err());

        // Single-turn prompt without tools has empty prefix_ckpt_positions;
        // multi-turn tool conversation with >256 tokens emits sorted checkpoint positions `< prompt_ids.len() - 1`.
        let r_single = render_chat_request(
            &json!({"messages": [{"role": "user", "content": "hello world"}]}),
            Glm53Arch::NextFlash,
            &tok,
        )
        .unwrap();
        assert!(r_single.prefix_ckpt_positions.is_empty());

        let long_sys = "You are a systems engineer verifying kernel invariants. ".repeat(30);
        let long_tool_res = "file contents ok ".repeat(40);
        let r_mt = render_chat_request(
            &json!({
                "tools": [{"type": "function", "function": {"name": "read_file", "description": "read path", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
                "messages": [
                    {"role": "system", "content": long_sys},
                    {"role": "user", "content": "inspect src/lib.rs"},
                    {"role": "assistant", "reasoning_content": "reading...", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": long_tool_res},
                    {"role": "assistant", "content": "checked"},
                    {"role": "user", "content": "now summarize"}
                ]
            }),
            Glm53Arch::NextFlash,
            &tok,
        )
        .unwrap();
        assert!(!r_mt.prefix_ckpt_positions.is_empty(), "expected multi-turn system+tools checkpoint positions");
        assert!(r_mt.prefix_ckpt_positions.windows(2).all(|w| w[0] < w[1]));
        assert!(r_mt.prefix_ckpt_positions.iter().all(|&p| p >= 256 && p + 1 < r_mt.prompt_ids.len()));
    }
}
