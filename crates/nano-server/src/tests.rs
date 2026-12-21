//! CPU-side tests of the Nano server: text marker parsing and prompt rendering / tokenization.

mod text_tests {
    use crate::text::NanoTextStream;
    use server::text::{CallPart, Delta, ToolCall};

    /// Feed `text` in pieces of `step` bytes.
    fn run(
        text: &str,
        stops: &[&str],
        tools: bool,
        step: usize,
    ) -> (String, String, Vec<ToolCall>, bool) {
        let mut p = NanoTextStream::new(stops.iter().map(|s| s.to_string()).collect(), tools);
        let (mut r, mut c, mut calls) = (String::new(), String::new(), vec![]);
        for ch in text.as_bytes().chunks(step) {
            let d = p.push_bytes(ch);
            r += &d.reasoning;
            c += &d.content;
            calls.extend(d.tool_calls);
        }
        let d = p.finish();
        r += &d.reasoning;
        c += &d.content;
        calls.extend(d.tool_calls);
        (r, c, calls, p.stopped())
    }

    fn collect(d: Delta, r: &mut String, c: &mut String, calls: &mut Vec<ToolCall>) {
        r.push_str(&d.reasoning);
        c.push_str(&d.content);
        assert!(d.tool_calls.is_empty());
        for p in d.call_parts {
            match p {
                CallPart::Start(name) => calls.push(ToolCall {
                    name,
                    arguments: String::new(),
                }),
                CallPart::Args(a) => calls.last_mut().unwrap().arguments.push_str(&a),
            }
        }
    }

    #[test]
    fn incremental_tool_calls_add_up() {
        let text = "[THINK]t[/THINK][TOOL_CALLS]read[ARGS]{\"path\": \"a.rs\"}[TOOL_CALLS]run[ARGS]  {\"n\": 3}  ";
        for step in [1, 2, 5, 64] {
            let mut p = NanoTextStream::new(vec![], true).incremental(true);
            let (mut r, mut c) = (String::new(), String::new());
            let mut calls: Vec<ToolCall> = Vec::new();
            for ch in text.as_bytes().chunks(step) {
                collect(p.push_bytes(ch), &mut r, &mut c, &mut calls);
            }
            collect(p.finish(), &mut r, &mut c, &mut calls);
            assert_eq!(r, "t");
            assert_eq!(c, "");
            assert_eq!(calls.len(), 2, "step {step}");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments, "{\"path\": \"a.rs\"}");
            assert_eq!(calls[1].name, "run");
            assert_eq!(calls[1].arguments, "{\"n\": 3}");
            assert_eq!(p.tool_calls(), 2);
        }
    }

    #[test]
    fn incremental_call_streams_early() {
        let mut p = NanoTextStream::new(vec![], true).incremental(true);
        let d = p.push_bytes(b"[TOOL_CALLS]write[ARGS]{\"a\":");
        assert_eq!(p.tool_calls(), 1);
        assert_eq!(
            d.call_parts,
            [
                CallPart::Start("write".into()),
                CallPart::Args("{\"a\":".into())
            ]
        );
        let d = p.push_bytes(b" 1}");
        assert_eq!(d.call_parts, [CallPart::Args(" 1}".into())]);
        assert!(p.finish().is_empty());
    }

    #[test]
    fn incremental_call_without_args_stays_content() {
        let mut p = NanoTextStream::new(vec![], true).incremental(true);
        let d = p.push_bytes(b"hi[TOOL_CALLS]read");
        assert_eq!(d.content, "hi");
        let d = p.finish();
        assert_eq!(d.content, "[TOOL_CALLS]read");
        assert!(d.call_parts.is_empty());
        assert_eq!(p.tool_calls(), 0);
    }

    #[test]
    fn think_then_content() {
        for step in [1, 2, 3, 7, 64] {
            let (r, c, calls, stopped) = run("[THINK]why[/THINK]answer", &[], true, step);
            assert_eq!(r, "why", "step {step}");
            assert_eq!(c, "answer", "step {step}");
            assert!(calls.is_empty() && !stopped);
        }
    }

    #[test]
    fn no_think_is_content() {
        let (r, c, _, _) = run("just answer", &[], true, 2);
        assert_eq!((r.as_str(), c.as_str()), ("", "just answer"));
    }

    #[test]
    fn unclosed_think_is_reasoning() {
        let (r, c, _, _) = run("[THINK]half", &[], true, 3);
        assert_eq!((r.as_str(), c.as_str()), ("half", ""));
    }

    #[test]
    fn tool_calls() {
        let text = "[THINK]t[/THINK][TOOL_CALLS]read[ARGS]{\"path\": \"a.rs\"}[TOOL_CALLS]run[ARGS]{\"n\": 3}";
        for step in [1, 5, 64] {
            let (r, c, calls, _) = run(text, &[], true, step);
            assert_eq!(r, "t");
            assert_eq!(c, "");
            assert_eq!(calls.len(), 2, "step {step}");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments, "{\"path\": \"a.rs\"}");
            assert_eq!(calls[1].name, "run");
            assert_eq!(calls[1].arguments, "{\"n\": 3}");
        }
        // call at the very end (cut by eos)
        let (_, c, calls, _) = run(
            "[THINK]t[/THINK][TOOL_CALLS]read[ARGS]{\"x\": 1}",
            &[],
            true,
            4,
        );
        assert!(c.is_empty());
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn bad_call_stays_content() {
        let (_, c, calls, _) = run("hi[TOOL_CALLS]read[ARGS]not json", &[], true, 3);
        assert_eq!(calls.len(), 0);
        assert_eq!(c, "hi".to_string() + "[TOOL_CALLS]read[ARGS]not json");
    }

    #[test]
    fn tools_disabled_keeps_marker_text() {
        let (_, c, calls, _) = run("hi[TOOL_CALLS]read[ARGS]{\"x\": 1}", &[], false, 4);
        assert_eq!(calls.len(), 0);
        assert_eq!(c, "hi[TOOL_CALLS]read[ARGS]{\"x\": 1}");
    }

    #[test]
    fn stop_string_holds_prefix() {
        for step in [1, 3, 100] {
            let (_, c, _, stopped) = run("hello STOP world", &["STOP"], false, step);
            assert_eq!(c, "hello ");
            assert!(stopped, "step {step}");
        }
        // partial stop at the end comes out at finish
        let (_, c, _, stopped) = run("hello STO", &["STOP"], false, 1);
        assert_eq!(c, "hello STO");
        assert!(!stopped);
    }

    #[test]
    fn utf8_split() {
        let (_, c, _, _) = run("héllo 世界", &[], false, 1);
        assert_eq!(c, "héllo 世界");
    }
}

mod defaults_tests {
    use crate::app::NANO_DEFAULTS;

    #[test]
    fn nano_uses_model_card_sampling() {
        assert_eq!(NANO_DEFAULTS.temp, 1.0);
        assert_eq!(NANO_DEFAULTS.top_p, 1.0);
        assert_eq!(NANO_DEFAULTS.top_k, 0);
        assert_eq!(NANO_DEFAULTS.min_p, 0.005);
        assert_eq!(NANO_DEFAULTS.present, 0.0);
    }
}

mod prepare_tests {
    use crate::app::{ApiError, App};
    use crate::prepare::{prepare, render_prompt};
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    fn app() -> Option<App> {
        let mp = std::env::var_os("NANO_MODEL")?;
        let w = model::nano::NanoWeights::open(&mp).ok()?;
        let tok = Arc::new(tokenizer::Tokenizer::from_gguf(&w.model).ok()?);
        let tpl = template::ChatTemplate::from_gguf(&w.model).ok()?;
        let (tx, _rx) = std::sync::mpsc::channel();
        Some(App::new(
            tok,
            tpl,
            4096,
            vec![2],
            tx,
            Arc::new(AtomicBool::new(false)),
        ))
    }

    fn render(app: &App, req: Value) -> Result<String, ApiError> {
        render_prompt(app, &req)
    }

    #[test]
    fn renders_and_validates() {
        let Some(app) = app() else {
            eprintln!("skip: set NANO_MODEL");
            return;
        };
        let out = render(
            &app,
            json!({"messages": [{"role": "user", "content": "Hello"}]}),
        )
        .unwrap();
        assert_eq!(
            out,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
        );
        // reasoning_effort max / low; xhigh is refused by the template
        let out = render(
            &app,
            json!({"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "max"}),
        )
        .unwrap();
        assert!(out.contains("\"reasoning_effort\": \"max\""));
        let err = render(
            &app,
            json!({"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "xhigh"}),
        )
        .unwrap_err();
        assert!(
            err.body()["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reasoning_effort must be low, high or max")
        );
        // tools -> [AVAILABLE_TOOLS]
        let out = render(
            &app,
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
            }),
        )
        .unwrap();
        assert!(out.contains("[AVAILABLE_TOOLS][{"));
        // the stable system+tools prefix is the same token prefix for different first user turns
        let req = |msg: &str| {
            json!({
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": msg}
                ],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
                "reasoning_effort": "high"
            })
        };
        let a = prepare(&app, &req("Hello")).unwrap();
        let b = prepare(&app, &req("A different message")).unwrap();
        assert!(a.prefix_len > 0);
        assert_eq!(a.prefix_len, b.prefix_len);
        assert_eq!(a.ids[..a.prefix_len], b.ids[..b.prefix_len]);
        assert!(a.prefix_len < a.ids.len());
        // Chat history does not replay prior assistant reasoning; template rendering still can.
        let chat = json!({"messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer", "reasoning_content": "SECRET_REASONING"},
            {"role": "user", "content": "Next"}
        ]});
        let p = prepare(&app, &chat).unwrap();
        assert!(!p.prompt.contains("SECRET_REASONING"));
        assert!(!p.prompt.contains("[THINK]"));
        let rendered = render_prompt(&app, &chat).unwrap();
        assert!(rendered.contains("[THINK]SECRET_REASONING[/THINK]"));
        // validation
        assert!(render(&app, json!({"messages": []})).is_err());
        assert!(render(&app, json!({"messages": [{"role": "assistant"}]})).is_err());
        assert!(render(&app, json!({"messages": [{"role": "user"}]})).is_err());
    }

    #[test]
    fn rendered_prompt_tokenizes_like_nano_tok() {
        let Some(app) = app() else {
            eprintln!("skip: set NANO_MODEL");
            return;
        };
        let Ok(bin) = std::env::var("NANO_TOK") else {
            eprintln!("skip: set NANO_TOK");
            return;
        };
        let mp = std::env::var("NANO_MODEL").unwrap();
        let cases = [
            json!({"messages": [{"role": "user", "content": "Hello world"}]}),
            json!({"messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "What is 1+1?"},
                {"role": "assistant", "content": "2", "reasoning_content": "easy"},
                {"role": "user", "content": "And 2+2?"}
            ]}),
            json!({
                "messages": [{"role": "user", "content": "Read a file"}],
                "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
                "reasoning_effort": "low"
            }),
        ];
        for (i, req) in cases.iter().enumerate() {
            // Template parity is checked through render_prompt; prepare() strips replayed
            // assistant reasoning from chat history on purpose.
            let prompt = render_prompt(&app, req).unwrap();
            let ids = app.tok.encode_ex(&prompt, true, false);
            let out = std::process::Command::new(&bin)
                .arg(&mp)
                .arg(&prompt)
                .output()
                .unwrap();
            let s = String::from_utf8_lossy(&out.stdout);
            let line = s.lines().last().unwrap_or("");
            let want: Vec<u32> = line.split(',').map(|x| x.trim().parse().unwrap()).collect();
            // nano-tok tokenizes with add_special=true, which prepends one BOS on top of the template's
            // `<s>`; the server tokenizes the rendered prompt with add_special=false (llama-server's way)
            assert_eq!(want.first(), Some(&1), "case {i}");
            assert_eq!(ids, want[1..], "case {i}: prompt {prompt:?}");
            assert_eq!(ids[0], 1, "case {i}: template BOS");
            assert_ne!(ids.get(1), Some(&1), "case {i}: double BOS");
        }
    }
}
