//! CPU-side tests of the Nano server's image input path: request validation, base64 decoding,
//! marker flattening, and mark-aware prompt rendering against the real tokenizer when `NANO_MODEL`
//! is set (and the real Pixtral projector when `NANO_MMPROJ` or the local mmproj is available).

use crate::app::App;
use crate::images::{VisionApi, base64, collect, mark_messages, render};
use crate::prepare::render_prompt;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// A 56 × 56 solid red PNG (2 × 2 Pixtral cells → 5 rows including `[IMG_BREAK]`).
const RED_56: &str = "iVBORw0KGgoAAAANSUhEUgAAADgAAAA4CAIAAAAn5KxJAAAAa0lEQVR4nO3YUQ0AMAhDQeTgXw9i5mC/HcslCCANtA9quldUxTvQKEXNqGViT3xUMolQUIKe8rgJnCnqZrJMzmU+6lMiQvPAAUooepHAI9cyvV5mlKL5KTSjFGVPlkky8VFQIkLzzDHfQMkBY6Zb0x8vvKEAAAAASUVORK5CYII=";

fn url() -> String {
    format!("data:image/png;base64,{RED_56}")
}

fn app(vision: bool) -> Option<App> {
    let mp = std::env::var_os("NANO_MODEL")?;
    let w = model::nano::NanoWeights::open(&mp).ok()?;
    let tok = Arc::new(tokenizer::Tokenizer::from_gguf(&w.model).ok()?);
    let tpl = template::ChatTemplate::from_gguf(&w.model).ok()?;
    let (tx, _rx) = std::sync::mpsc::channel();
    let mut app = App::new(
        tok,
        tpl,
        4096,
        vec![2],
        tx,
        Arc::new(AtomicBool::new(false)),
    );
    if vision {
        let p = std::env::var_os("NANO_MMPROJ")
            .map(PathBuf::from)
            .or_else(|| {
                let p = PathBuf::from("/home/samsepi0l/models/NemoChonk-Nano-GGUF/mmproj-F16.gguf");
                p.is_file().then_some(p)
            })?;
        let m = model::gguf::Model::open(p).ok()?;
        let cfg = vision::Config::from_gguf(&m).ok()?;
        let min_tokens = cfg.default_min_tokens();
        let max_tokens = cfg.default_max_tokens();
        app.vision = Some(VisionApi {
            cfg,
            min_tokens,
            max_tokens,
            cap: max_tokens,
        });
    }
    Some(app)
}

#[test]
fn base64_decodes() {
    assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
    assert_eq!(base64("aGVs\nbG8").unwrap(), b"hello");
    assert_eq!(base64("-_8=").unwrap(), [0xfb, 0xff]);
    assert!(base64("a*b").is_none());
}

#[test]
fn image_without_mmproj_is_rejected() {
    let msgs = [json!({
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": url()}}]
    })];
    let err = collect(None, &msgs, 16_384).unwrap_err();
    let msg = err.body()["error"]["message"].as_str().unwrap().to_string();
    assert!(msg.contains("without --mmproj"), "{msg}");
    assert!(
        collect(None, &[json!({"role": "user", "content": "hi"})], 16_384)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn unknown_content_part_is_rejected() {
    let msgs = [json!({
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {}}]
    })];
    let err = collect(None, &msgs, 16_384).unwrap_err();
    let msg = err.body()["error"]["message"].as_str().unwrap().to_string();
    assert!(msg.contains("only text and image_url"), "{msg}");
}

#[test]
fn mark_messages_wraps_text_and_flattens_media() {
    let msgs = json!([
        {"role": "user", "content": "[IMG] raw"},
        {"role": "user", "content": [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": "c"},
            {"type": "text", "text": "d"}
        ]},
        {"role": "user", "content": [{"type": "text", "text": "typed"}]},
        {"role": "assistant", "content": "ans", "reasoning_content": "why"}
    ]);
    let out = mark_messages(&msgs, "<m>", "<i>", "</i>");
    assert_eq!(out[0]["content"], "<i>[IMG] raw</i>");
    assert_eq!(out[1]["content"], "<i>a\nb<m>c\nd</i>");
    assert_eq!(out[2]["content"][0]["text"], "<i>typed</i>");
    assert_eq!(out[3]["content"], "<i>ans</i>");
    assert_eq!(out[3]["reasoning_content"], "<i>why</i>");
}

#[test]
fn typed_marker_is_plain_text() {
    let Some(app) = app(false) else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let req = json!({"messages": [{"role": "user", "content": "[IMG] hi"}]});
    let normalized = template::normalize_messages(&req["messages"]);
    let out = render(&app, &normalized, None, None, true, None, true).unwrap();
    let cell = app.tok.token_id("[IMG]").unwrap();
    assert!(!out.ids.contains(&cell));
    assert!(out.prompt.contains("[IMG] hi"));
}

#[test]
fn apply_template_renders_image_marker() {
    let Some(app) = app(false) else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let req = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": url()}}
    ]}]});
    let prompt = render_prompt(&app, &req).unwrap();
    assert!(prompt.contains("[IMG]"), "{prompt:?}");
}

#[test]
fn image_part_expands_to_rows() {
    let Some(app) = app(true) else {
        eprintln!("skip: set NANO_MODEL and NANO_MMPROJ");
        return;
    };
    let req = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Look at [IMG] carefully."},
        {"type": "image_url", "image_url": {"url": url()}},
        {"type": "text", "text": "Describe it."}
    ]}]});
    let normalized = template::normalize_messages(&req["messages"]);
    let out = render(&app, &normalized, None, None, true, None, true).unwrap();
    assert_eq!(out.images.len(), 1);
    assert!(out.prompt.contains("[IMG]"));
    let im = &out.images[0];
    assert_eq!(im.px.grid.tokens(), 4);
    let rows = crate::media::image_rows(&im.px);
    assert_eq!(rows, 5);
    let cell = app.tok.token_id("[IMG]").unwrap();
    assert!(out.ids.len() > im.at + rows);
    assert!(out.ids[im.at..im.at + rows].iter().all(|&t| t == cell));
    assert_eq!(
        out.ids[im.at + rows],
        app.tok.token_id("[IMG_END]").unwrap()
    );
    assert_eq!(out.ids.iter().filter(|&&t| t == cell).count(), rows);
}

#[test]
fn multiple_images_get_distinct_cell_ranges() {
    let Some(app) = app(true) else {
        eprintln!("skip: set NANO_MODEL and NANO_MMPROJ");
        return;
    };
    let req = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url()}},
        {"type": "text", "text": "and"},
        {"type": "image_url", "image_url": {"url": url()}}
    ]}]});
    let normalized = template::normalize_messages(&req["messages"]);
    let out = render(&app, &normalized, None, None, true, None, true).unwrap();
    assert_eq!(out.images.len(), 2);
    let rows = crate::media::image_rows(&out.images[0].px);
    assert_eq!(crate::media::image_rows(&out.images[1].px), rows);
    let (a, b) = (&out.images[0], &out.images[1]);
    assert!(b.at > a.at + rows);
    let cell = app.tok.token_id("[IMG]").unwrap();
    assert!(out.ids[a.at..a.at + rows].iter().all(|&t| t == cell));
    assert!(out.ids[b.at..b.at + rows].iter().all(|&t| t == cell));
    assert_eq!(out.ids.iter().filter(|&&t| t == cell).count(), 2 * rows);
}

#[test]
fn image_budget_limits_total_embeddings() {
    let Some(app) = app(true) else {
        eprintln!("skip: set NANO_MODEL and NANO_MMPROJ");
        return;
    };
    let msgs = [json!({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url()}},
        {"type": "image_url", "image_url": {"url": url()}}
    ]})];
    // Each 56 × 56 image is 4 embeddings.
    assert_eq!(collect(app.vision.as_ref(), &msgs, 8).unwrap().len(), 2);
    let err = collect(app.vision.as_ref(), &msgs, 7).unwrap_err();
    let msg = err.body()["error"]["message"].as_str().unwrap().to_string();
    assert!(msg.contains("context budget of 7"), "{msg}");
    assert!(msg.contains("4 used, this image needs 4"), "{msg}");
}
