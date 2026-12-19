//! Chat template rendering for Qwen4-35B-A3B (the Jinja template embedded in the GGUF) and Mistral 5
//! Nano / NemoChonk (no chat template in the GGUF: llama.cpp's `models/templates/mistralai-NemoChonk.jinja`,
//! MIT, handled by its Ministral-3 profile).
//!
//! Request → template variables follow llama-server (`tools/server/server-common.cpp`):
//! Qwen4: `reasoning_effort` "off"/"none" → `enable_thinking = false`; "low"/"high"/"xhigh" →
//! `enable_thinking = true` plus `reasoning_effort`; no effort → `enable_thinking = true` (template
//! default effort "high"); any other effort is rejected. Output must equal llama-server's
//! `/apply-template` (tests/vs_server.rs).
//! NemoChonk: levels low/high/max (rejected: everything else incl. xhigh); "off"/"none" and no effort
//! leave `reasoning_effort` unset (the template's default is "high" — thinking cannot be turned off);
//! system/assistant messages get their `reasoning_content` as a `thinking` block and content as text
//! blocks (llama.cpp `common_chat_params_init_ministral_3`); bos `<s>`, eos `</s>`.

use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value as Json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
    Max,
}

impl Effort {
    /// Parse an OpenAI-style `reasoning_effort` value (the union of the levels the templates accept).
    pub fn parse(s: &str) -> Result<Effort, String> {
        match s {
            "off" | "none" => Ok(Effort::Off),
            "low" => Ok(Effort::Low),
            "high" => Ok(Effort::High),
            "xhigh" => Ok(Effort::XHigh),
            "max" => Ok(Effort::Max),
            o => Err(format!(
                "reasoning_effort \"{o}\" is not supported by the chat template, supported levels: low, high, xhigh, max"
            )),
        }
    }
}

/// Template family (selected from the source text, as llama.cpp's `common_chat_template_detect_params_init`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Qwen4,
    Nemochonk,
}

/// The NemoChonk (Mistral 5 Nano) template: llama.cpp `models/templates/mistralai-NemoChonk.jinja` (MIT).
const NEMOCHONK_TEMPLATE: &str = include_str!("nemochonk.jinja");

pub struct ChatTemplate {
    env: Environment<'static>,
    kind: Kind,
}

/// Python `json.dumps` style (separators ", " and ": ", non-ASCII kept), optional `indent`.
fn to_python_json(v: &Json, indent: Option<usize>, level: usize, out: &mut String) {
    let nl = |out: &mut String, lvl: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * lvl));
        }
    };
    match v {
        Json::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, val)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                nl(out, level + 1);
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                to_python_json(val, indent, level + 1, out);
            }
            nl(out, level);
            out.push('}');
        }
        Json::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, val) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                nl(out, level + 1);
                to_python_json(val, indent, level + 1, out);
            }
            nl(out, level);
            out.push(']');
        }
        o => out.push_str(&serde_json::to_string(o).unwrap()),
    }
}

fn tojson(v: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    let j: Json = serde_json::to_value(&v)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut s = String::new();
    to_python_json(&j, indent, 0, &mut s);
    Ok(Value::from_safe_string(s))
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// Replace the HF `{% generation %}` / `{% endgeneration %}` tags (not Jinja) with no-op blocks that keep
/// the same whitespace control.
fn strip_generation_tags(src: &str) -> String {
    let mut s = src.to_string();
    for (from, to) in [("generation", "if true"), ("endgeneration", "endif")] {
        for (l, r) in [("{%-", "-%}"), ("{%-", "%}"), ("{%", "-%}"), ("{%", "%}")] {
            s = s.replace(&format!("{l} {from} {r}"), &format!("{l} {to} {r}"));
        }
    }
    s
}

impl ChatTemplate {
    pub fn new(source: &str) -> Result<ChatTemplate, String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_trim_blocks(false);
        env.set_lstrip_blocks(false);
        env.set_keep_trailing_newline(false);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned("chat", strip_generation_tags(source))
            .map_err(|e| e.to_string())?;
        // the Ministral-3 profile of llama.cpp: [SYSTEM_PROMPT], [TOOL_CALLS], [ARGS], no [CALL_ID]
        let kind = if source.contains("[SYSTEM_PROMPT]")
            && source.contains("[TOOL_CALLS]")
            && source.contains("[ARGS]")
            && !source.contains("[CALL_ID]")
        {
            Kind::Nemochonk
        } else {
            Kind::Qwen4
        };
        Ok(ChatTemplate { env, kind })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The GGUF's own chat template when it has one, else the embedded NemoChonk template for the
    /// `nemochonk` architecture (Mistral 5 Nano carries none).
    pub fn from_gguf(m: &gguf::Model) -> Result<ChatTemplate, String> {
        if let Ok(src) = m.kv_str("tokenizer.chat_template") {
            return ChatTemplate::new(src);
        }
        if m.kv_str("general.architecture").ok() == Some("nemochonk") {
            return ChatTemplate::new(NEMOCHONK_TEMPLATE);
        }
        Err("model has no tokenizer.chat_template".into())
    }

    /// Render a conversation. `messages` and `tools` are OpenAI-format JSON arrays.
    pub fn render(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        effort: Option<Effort>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        self.render_with(messages, tools, effort, add_generation_prompt, None)
    }

    /// [`ChatTemplate::render`] with an optional JSON schema for constrained output (`json_schema`).
    pub fn render_with(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        effort: Option<Effort>,
        add_generation_prompt: bool,
        json_schema: Option<&Json>,
    ) -> Result<String, String> {
        match self.kind {
            Kind::Qwen4 => self.render_qwen4(messages, tools, effort, add_generation_prompt),
            Kind::Nemochonk => {
                self.render_nemochonk(messages, tools, effort, add_generation_prompt, json_schema)
            }
        }
    }

    fn render_qwen4(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        effort: Option<Effort>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let (enable_thinking, reasoning_effort) = match effort {
            None => (true, None),
            Some(Effort::Off) => (false, None),
            Some(Effort::Low) => (true, Some("low")),
            Some(Effort::High) => (true, Some("high")),
            Some(Effort::XHigh) => (true, Some("xhigh")),
            Some(Effort::Max) => (true, Some("max")),
        };
        let tools = match tools {
            Some(Json::Array(a)) if !a.is_empty() => Value::from_serialize(tools.unwrap()),
            _ => Value::from(()),
        };
        let ctx = minijinja::context! {
            messages => Value::from_serialize(messages),
            tools => tools,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            reasoning_effort => reasoning_effort,
            bos_token => "",
            eos_token => "<|im_end|>",
        };
        self.exec(ctx)
    }

    fn render_nemochonk(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        effort: Option<Effort>,
        add_generation_prompt: bool,
        json_schema: Option<&Json>,
    ) -> Result<String, String> {
        let effort = match effort {
            None | Some(Effort::Off) => None,
            Some(Effort::Low) => Some("low"),
            Some(Effort::High) => Some("high"),
            Some(Effort::Max) => Some("max"),
            Some(Effort::XHigh) => {
                return Err("reasoning_effort must be low, high or max".to_string());
            }
        };
        let tools = match tools {
            Some(Json::Array(a)) if !a.is_empty() => Value::from_serialize(tools.unwrap()),
            _ => Value::from(()),
        };
        let messages = nemochonk_messages(messages);
        let json_schema = match json_schema {
            Some(Json::Null) | None => Value::from(()),
            Some(s) => Value::from_serialize(s),
        };
        let ctx = minijinja::context! {
            messages => Value::from_serialize(&messages),
            tools => tools,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => effort.is_some(),
            reasoning_effort => effort,
            json_schema => json_schema,
            bos_token => "<s>",
            eos_token => "</s>",
        };
        self.exec(ctx)
    }

    fn exec(&self, ctx: Value) -> Result<String, String> {
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        t.render(ctx).map_err(|e| {
            let mut s = e.to_string();
            let mut src = std::error::Error::source(&e);
            while let Some(c) = src {
                s.push_str(&format!(": {c}"));
                src = c.source();
            }
            s
        })
    }
}

/// Message fix-ups of llama.cpp's Ministral-3 profile (`common_chat_params_init_ministral_3`):
/// system/assistant messages become content block arrays — `reasoning_content` as a `thinking` block,
/// a string `content` as a `text` block, an array content is kept — and `reasoning_content` is erased.
pub fn nemochonk_messages(messages: &Json) -> Json {
    let Some(arr) = messages.as_array() else {
        return messages.clone();
    };
    Json::Array(
        arr.iter()
            .map(|m| {
                let mut m = m.clone();
                let Some(o) = m.as_object_mut() else {
                    return m;
                };
                let role = o.get("role").and_then(|r| r.as_str()).unwrap_or("");
                if role != "system" && role != "assistant" {
                    return m;
                }
                let mut blocks: Vec<Json> = vec![];
                if let Some(rc) = o.get("reasoning_content").and_then(|v| v.as_str()) {
                    blocks.push(serde_json::json!({"type": "thinking", "thinking": rc}));
                }
                match o.get("content") {
                    Some(Json::String(s)) => {
                        blocks.push(serde_json::json!({"type": "text", "text": s}));
                    }
                    Some(Json::Array(a)) => blocks.extend(a.iter().cloned()),
                    _ => {}
                }
                o.insert("content".into(), Json::Array(blocks));
                o.remove("reasoning_content");
                m
            })
            .collect(),
    )
}

/// Tools in llama-server's normal form (`common_chat_tools_to_json_oaicompat`):
/// `{"type": "function", "function": {"name", "description" (default ""), "parameters"}}`.
pub fn normalize_tools(tools: &Json) -> Json {
    let Some(arr) = tools.as_array() else {
        return Json::Null;
    };
    let out: Vec<Json> = arr
        .iter()
        .map(|t| {
            let f = t.get("function").unwrap_or(t);
            let mut func = serde_json::Map::new();
            func.insert(
                "name".into(),
                f.get("name")
                    .cloned()
                    .unwrap_or(Json::String(String::new())),
            );
            func.insert(
                "description".into(),
                f.get("description")
                    .cloned()
                    .unwrap_or(Json::String(String::new())),
            );
            let params = match f.get("parameters") {
                Some(Json::String(s)) => {
                    serde_json::from_str(s).unwrap_or(Json::Object(Default::default()))
                }
                Some(p) => p.clone(),
                None => serde_json::json!({"type": "object", "properties": {}}),
            };
            func.insert("parameters".into(), params);
            serde_json::json!({"type": "function", "function": Json::Object(func)})
        })
        .collect();
    if out.is_empty() {
        Json::Null
    } else {
        Json::Array(out)
    }
}

/// Message fix-ups llama-server applies before rendering: `developer` → `system`, null content → "",
/// tool-call arguments given as a JSON string → object.
pub fn normalize_messages(messages: &Json) -> Json {
    let Some(arr) = messages.as_array() else {
        return messages.clone();
    };
    Json::Array(
        arr.iter()
            .map(|m| {
                let mut m = m.clone();
                if let Some(o) = m.as_object_mut() {
                    if o.get("role").and_then(|r| r.as_str()) == Some("developer") {
                        o.insert("role".into(), Json::String("system".into()));
                    }
                    if o.get("content").is_none_or(|c| c.is_null()) {
                        o.insert("content".into(), Json::String(String::new()));
                    }
                    if let Some(Json::Array(calls)) = o.get_mut("tool_calls") {
                        for c in calls {
                            if let Some(f) = c.get_mut("function")
                                && let Some(Json::String(s)) = f.get("arguments")
                                && let Ok(v) = serde_json::from_str::<Json>(s)
                            {
                                f["arguments"] = v;
                            }
                        }
                    }
                }
                m
            })
            .collect(),
    )
}
