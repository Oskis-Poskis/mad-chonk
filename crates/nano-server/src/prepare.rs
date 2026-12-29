//! From the chat request JSON to the rendered prompt, token ids and sampling parameters (Nano).

use crate::app::{ApiError, App};
use crate::images;
use serde_json::{Value, json};
use server::worker::{ImageInput, Sampling};
use template::Effort;

pub struct Prepared {
    pub prompt: String,
    pub ids: Vec<u32>,
    /// The request's images; their row cells are in `ids`.
    pub images: Vec<ImageInput>,
    /// The request offers tools (`[TOOL_CALLS]` markers are parsed).
    pub tools: bool,
    /// Token length of the stable system+tools prefix (`0` when not computed): a checkpoint
    /// snapshot there is reusable after compaction or in another session with the same prefix.
    pub prefix_len: usize,
}

/// Longest token prefix shared by every request with the same leading system messages, tools,
/// effort and schema (up to the first non-system message's content). Rendered with an empty first
/// user message and matched against the real token ids so tokenizer boundary effects are exact.
fn stable_prefix_len(
    app: &App,
    normalized: &Value,
    tools: Option<&Value>,
    effort: Option<Effort>,
    add_gen: bool,
    schema: Option<&Value>,
    ids: &[u32],
) -> usize {
    if app.tpl.kind() != template::Kind::Nemochonk {
        return 0;
    }
    let Some(msgs) = normalized.as_array() else {
        return 0;
    };
    let mut dummy: Vec<Value> = Vec::new();
    for m in msgs {
        if m.get("role").and_then(Value::as_str) != Some("system") {
            break;
        }
        dummy.push(m.clone());
    }
    dummy.push(json!({"role": "user", "content": ""}));
    let Ok(prefix) = app
        .tpl
        .render_with(&Value::Array(dummy), tools, effort, add_gen, schema)
    else {
        return 0;
    };
    let pids = app.tok.encode_ex(&prefix, true, false);
    ids.iter().zip(&pids).take_while(|(a, b)| a == b).count()
}

/// The request's level, as llama-server reads it: `chat_template_kwargs.enable_thinking: false` wins,
/// then `reasoning_effort`, `chat_template_kwargs.reasoning_effort` and `reasoning.effort`; "medium"
/// maps to high.
pub fn effort_from_request(req: &Value) -> Result<Option<Effort>, ApiError> {
    if req.pointer("/chat_template_kwargs/enable_thinking") == Some(&Value::Bool(false)) {
        return Ok(Some(Effort::Off));
    }
    let level = match req.get("reasoning_effort") {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Null) | None => req
            .pointer("/chat_template_kwargs/reasoning_effort")
            .or_else(|| req.pointer("/reasoning/effort"))
            .and_then(Value::as_str),
        Some(_) => return Err(ApiError::bad("\"reasoning_effort\" must be a string")),
    };
    match level {
        Some("medium") => Ok(Some(Effort::High)),
        Some(s) => Effort::parse(s).map(Some).map_err(ApiError::bad),
        None => Ok(None),
    }
}

/// Drop previous assistant reasoning from history before rendering the prompt. OpenCode (and
/// similar clients) replay `reasoning_content` on every assistant turn; the NemoChonk template
/// would put all of it back as `[THINK]...[/THINK]` blocks. That bloats the context and can make
/// the model copy its previous reasoning verbatim in a loop. Current generation still thinks;
/// only already-finished reasoning is dropped.
fn strip_history_reasoning(msgs: &[Value]) -> Value {
    let out: Vec<Value> = msgs
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if m.get("role").and_then(Value::as_str) == Some("assistant")
                && let Some(o) = m.as_object_mut()
            {
                o.remove("reasoning_content");
                if let Some(Value::Array(parts)) = o.get_mut("content") {
                    parts.retain(|p| p.get("type").and_then(Value::as_str) != Some("thinking"));
                }
            }
            m
        })
        .collect();
    Value::Array(out)
}

fn prepare_with(app: &App, req: &Value, tokenize: bool) -> Result<Prepared, ApiError> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| ApiError::bad("\"messages\" must be a non-empty array"))?;
    for m in msgs {
        let has = |k: &str| m.get(k).is_some();
        match m.get("role").and_then(Value::as_str) {
            Some("assistant") => {
                if !has("content") && !has("tool_calls") {
                    return Err(ApiError::bad(
                        "Assistant message must contain either 'content' or 'tool_calls'!",
                    ));
                }
            }
            Some(_) => {
                if !has("content") {
                    return Err(ApiError::bad(
                        "All non-assistant messages must contain 'content'",
                    ));
                }
            }
            None => return Err(ApiError::bad("message without a role")),
        }
    }
    let effort = effort_from_request(req)?;
    let choice = req.get("tool_choice");
    let tools = match choice.and_then(Value::as_str) {
        Some("none") => None,
        _ => req
            .get("tools")
            .map(template::normalize_tools)
            .filter(|t| !t.is_null()),
    };
    let tools_on = match choice.and_then(Value::as_str) {
        Some("none") => false,
        _ => tools.is_some(),
    };
    let add_gen = req
        .get("add_generation_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    // response_format.json_schema.schema or the request's json_schema (object or JSON string)
    let schema: Option<Value> = req
        .pointer("/response_format/json_schema/schema")
        .cloned()
        .or_else(|| match req.get("json_schema") {
            Some(Value::String(s)) => serde_json::from_str(s).ok(),
            Some(v) if v.is_object() => Some(v.clone()),
            _ => None,
        });
    let history = if tokenize {
        strip_history_reasoning(msgs)
    } else {
        Value::Array(msgs.to_vec())
    };
    let normalized = template::normalize_messages(&history);
    let rendered = images::render(
        app,
        &normalized,
        tools.as_ref(),
        effort,
        add_gen,
        schema.as_ref(),
        tokenize,
    )?;
    let prompt = rendered.prompt;
    // the rendered prompt already starts with the BOS token text (`<s>`): no extra BOS
    let ids = rendered.ids;
    let images = rendered.images;
    let prefix_len = if tokenize {
        stable_prefix_len(
            app,
            &normalized,
            tools.as_ref(),
            effort,
            add_gen,
            schema.as_ref(),
            &ids,
        )
    } else {
        0
    };
    Ok(Prepared {
        prompt,
        ids,
        images,
        tools: tools_on,
        prefix_len,
    })
}

/// Render the template and tokenize the prompt.
pub fn prepare(app: &App, req: &Value) -> Result<Prepared, ApiError> {
    prepare_with(app, req, true)
}

/// Render the template only (`/apply-template`).
pub fn render_prompt(app: &App, req: &Value) -> Result<String, ApiError> {
    Ok(prepare_with(app, req, false)?.prompt)
}

pub struct ChatParams {
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub seed: Option<u32>,
    pub stops: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
}

fn num(req: &Value, key: &str) -> Result<Option<f64>, ApiError> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| ApiError::bad(format!("\"{key}\" must be a number"))),
    }
}

pub fn chat_params(app: &App, req: &Value, p: &Prepared) -> Result<ChatParams, ApiError> {
    if num(req, "n")?.is_some_and(|n| n != 1.0) {
        return Err(ApiError::bad("only \"n\": 1 is supported"));
    }
    let np = p.ids.len();
    if np == 0 {
        return Err(ApiError::bad("the rendered prompt is empty"));
    }
    if np >= app.ctx as usize {
        return Err(ApiError::exceeds(format!(
            "the request ({np} tokens) exceeds the available context size ({} tokens)",
            app.ctx
        )));
    }
    let room = app.ctx as usize - np;
    let mut max_tokens = room;
    for key in ["max_completion_tokens", "max_tokens", "n_predict"] {
        if let Some(n) = num(req, key)? {
            if n.fract() != 0.0 {
                return Err(ApiError::bad(format!("{key} must be a whole number")));
            }
            if n == 0.0 {
                return Err(ApiError::bad(format!("\"{key}\" must be at least 1")));
            }
            if n > 0.0 {
                max_tokens = room.min(n as usize);
            }
            break;
        }
    }
    let d = app.defaults;
    let get = |key: &str, d: f32| {
        let v = num(req, key)?.map_or(d, |v| v as f32);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(ApiError::bad(format!("{key} is out of range")))
        }
    };
    let sampling = Sampling {
        temp: get("temperature", d.temp)?,
        top_p: get("top_p", d.top_p)?,
        top_k: num(req, "top_k")?.map_or(d.top_k, |v| v as i32),
        min_p: get("min_p", d.min_p)?,
        repeat: get("repeat_penalty", d.repeat)?,
        freq: get("frequency_penalty", d.freq)?,
        present: get("presence_penalty", d.present)?,
        last_n: match num(req, "repeat_last_n")? {
            Some(n) if (0.0..64.0).contains(&n) => n as u32,
            _ => d.last_n,
        },
    };
    let seed = num(req, "seed")?
        .filter(|s| *s >= 0.0)
        .map(|s| s as u64 as u32);
    let stops = match req.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ApiError::bad("\"stop\" must be a string or an array of strings"))?,
        Some(_) => {
            return Err(ApiError::bad(
                "\"stop\" must be a string or an array of strings",
            ));
        }
    };
    Ok(ChatParams {
        max_tokens,
        sampling,
        seed,
        stops,
        stream: req.get("stream").and_then(Value::as_bool) == Some(true),
        include_usage: req
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            == Some(true),
    })
}

/// Response pieces shared by the streaming and non-streaming chat answers.
pub fn usage(stats: &server::worker::GenStats) -> Value {
    let prompt = stats.prompt_n + stats.cache_n;
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": stats.predicted_n,
        "total_tokens": prompt + stats.predicted_n,
        "prompt_tokens_details": {"cached_tokens": stats.cache_n},
    })
}

pub fn timings(s: &server::worker::GenStats) -> Value {
    let per = |n: usize, secs: f64| {
        let (ms, n) = (secs * 1e3, n as f64);
        (
            ms,
            if n > 0.0 { ms / n } else { 0.0 },
            if secs > 0.0 { n / secs } else { 0.0 },
        )
    };
    let (pm, ppt, pps) = per(s.prompt_n, s.prompt_s);
    let (gm, gpt, gps) = per(s.predicted_n, s.predicted_s);
    json!({
        "prompt_n": s.prompt_n,
        "prompt_ms": pm,
        "prompt_per_token_ms": ppt,
        "prompt_per_second": pps,
        "predicted_n": s.predicted_n,
        "predicted_ms": gm,
        "predicted_per_token_ms": gpt,
        "predicted_per_second": gps,
        "draft_n": s.draft_n,
        "draft_n_accepted": s.draft_n_accepted,
        "load_ms": s.load_s * 1e3,
        "ttft_ms": s.first_s * 1e3,
        "total_ms": s.total_s * 1e3,
    })
}

pub fn finish_reason(stats: &server::worker::GenStats, stopped: bool, calls: bool) -> &'static str {
    match (stats.eog || stopped, calls) {
        (true, true) => "tool_calls",
        (true, false) => "stop",
        (false, _) => "length",
    }
}

pub fn call_id(id: &str, n: usize) -> String {
    format!("call_{}_{n}", id.trim_start_matches("chatcmpl-"))
}

pub fn tool_calls_json(id: &str, calls: &[server::text::ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "id": call_id(id, i),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                })
            })
            .collect(),
    )
}
