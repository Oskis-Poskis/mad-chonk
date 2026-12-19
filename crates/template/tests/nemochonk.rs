//! NemoChonk (Mistral 5 Nano) template rendering: the embedded llama.cpp `mistralai-NemoChonk.jinja`
//! with the Ministral-3 message rewriting and llama-server's effort levels (low, high, max; "off" and
//! no effort leave the template default "high"; xhigh is rejected). The GGUF carries no chat template,
//! so `from_gguf` uses the embedded source for `general.architecture = nemochonk`.
use serde_json::{Value, json};
use template::{ChatTemplate, Effort, Kind, normalize_messages, normalize_tools};

fn tpl() -> ChatTemplate {
    ChatTemplate::new(include_str!("../src/nemochonk.jinja")).unwrap()
}

fn render(messages: Value, tools: Option<Value>, effort: Option<Effort>) -> Result<String, String> {
    let t = tpl();
    let tools = tools.as_ref().map(normalize_tools);
    t.render(&normalize_messages(&messages), tools.as_ref(), effort, true)
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}])
}

const TOOLS_TXT: &str = "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"read\", \"description\": \"Read a file\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}}}}][/AVAILABLE_TOOLS]";

#[test]
fn simple_and_efforts() {
    let msgs = json!([{"role": "user", "content": "Hello"}]);
    assert_eq!(
        render(msgs.clone(), None, None).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
    );
    for (e, level) in [
        (Effort::Low, "low"),
        (Effort::High, "high"),
        (Effort::Max, "max"),
        (Effort::Off, "high"),
    ] {
        let out = render(msgs.clone(), None, Some(e)).unwrap();
        let want = format!(
            "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{level}\"}}[/MODEL_SETTINGS][INST]Hello[/INST]"
        );
        assert_eq!(out, want, "{e:?}");
    }
    let err = render(msgs, None, Some(Effort::XHigh)).unwrap_err();
    assert!(
        err.contains("reasoning_effort must be low, high or max"),
        "{err}"
    );
}

#[test]
fn system_tools_and_settings() {
    let msgs = json!([{"role": "system", "content": "sys"}, {"role": "user", "content": "Hello"}]);
    let out = render(msgs, Some(tools()), None).unwrap();
    assert_eq!(
        out,
        format!(
            "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]{TOOLS_TXT}[MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]Hello[/INST]"
        )
    );
}

#[test]
fn thinking_tool_calls_and_results() {
    let msgs = json!([
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "why"},
        {"role": "user", "content": "c"}
    ]);
    assert_eq!(
        render(msgs, None, None).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST][THINK]why[/THINK]b</s>[INST]c[/INST]"
    );
    // tool call arguments given as a JSON string become an object; tool results follow call id order
    let msgs = json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.rs\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "file body"},
        {"role": "user", "content": "next"}
    ]);
    assert_eq!(
        render(msgs, None, None).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]q[/INST][TOOL_CALLS]read[ARGS]{\"path\": \"a.rs\"}</s>[TOOL_RESULTS]file body[/TOOL_RESULTS][INST]next[/INST]"
    );
}

#[test]
fn parts_prefix_and_schema() {
    let msgs = json!([{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:..."}}
    ]}]);
    assert_eq!(
        render(msgs, None, None).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]look[IMG][/INST]"
    );
    let msgs = json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ans", "prefix": true}
    ]);
    assert_eq!(
        render(msgs, None, None).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]q[/INST]ans"
    );
    let t = tpl();
    let out = t
        .render_with(
            &normalize_messages(&json!([{"role": "user", "content": "hi"}])),
            None,
            None,
            true,
            Some(&json!({"type": "object", "properties": {"a": {"type": "string"}}})),
        )
        .unwrap();
    assert_eq!(
        out,
        "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"string\"}}}, \"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]"
    );
}

#[test]
fn kind_detection() {
    assert_eq!(tpl().kind(), Kind::Nemochonk);
    // the Nano GGUF has no chat template: from_gguf falls back to the embedded NemoChonk one
    if let Some(mp) = std::env::var_os("NANO_MODEL") {
        let m = gguf::Model::open(&mp).expect("open Nano");
        let t = ChatTemplate::from_gguf(&m).expect("nano template");
        assert_eq!(t.kind(), Kind::Nemochonk);
        let out = t
            .render(
                &normalize_messages(&json!([{"role": "user", "content": "Hello"}])),
                None,
                None,
                true,
            )
            .unwrap();
        assert!(out.starts_with("<s>[MODEL_SETTINGS]") && out.ends_with("[INST]Hello[/INST]"));
    }
}
