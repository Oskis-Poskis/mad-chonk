//! Image parts of Nano chat requests: data/base64 image decoding, Pixtral preprocessing, the
//! per-request media marker flow and mark-aware tokenization.
//!
//! llama.cpp renders image parts as its media marker inline in the message string, splits the
//! rendered prompt at the markers, tokenizes template text with special tokens parsed and user text
//! without them, and appends `[IMG_END]` after each image chunk. We do the same with per-request
//! sentinels around user strings so user-typed special tokens (including `[IMG]`) stay plain text.

use crate::app::{ApiError, App};
use image::ImageDecoder;
use serde_json::Value;
use server::worker::ImageInput;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::LazyLock;
use template::Effort;
use vision::prep;

/// The vision tower's geometry and token limits; `Some` only when the server runs with `--mmproj`.
pub struct VisionApi {
    pub cfg: vision::Config,
    pub min_tokens: u32,
    pub max_tokens: u32,
    pub cap: u32,
}

/// Largest decoded image taken, in pixels.
const MAX_PIXELS: u64 = 100_000_000;

pub(crate) fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

fn content_id(px: &prep::Pixels) -> u64 {
    static KEYS: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    let mut h = KEYS.build_hasher();
    h.write_usize(px.w);
    h.write_usize(px.h);
    for v in &px.data {
        h.write_u32(v.to_bits());
    }
    h.finish()
}

fn load(
    v: &VisionApi,
    part: &Value,
    remaining: u32,
    budget: u32,
) -> Result<(prep::Pixels, u64), ApiError> {
    let url = part
        .get("image_url")
        .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
        .ok_or_else(|| ApiError::bad("an image_url part needs \"image_url\": {\"url\": ...}"))?;
    if ["http://", "https://", "file://"]
        .iter()
        .any(|p| url.starts_with(p))
    {
        return Err(ApiError::bad(
            "image URLs are not fetched: send the image as a data: URI (base64)",
        ));
    }
    let data = match url.strip_prefix("data:") {
        Some(rest) => rest
            .split_once(";base64,")
            .map(|(_, d)| d)
            .ok_or_else(|| ApiError::bad("a data: URI must be base64 encoded"))?,
        None => url,
    };
    let bytes = base64(data).ok_or_else(|| ApiError::bad("the image is not valid base64"))?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| ApiError::bad(format!("cannot read the image: {e}")))?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_PIXELS * 4);
    reader.limits(limits);
    let decoder = reader
        .into_decoder()
        .map_err(|e| ApiError::bad(format!("cannot decode the image: {e}")))?;
    let (w, h) = decoder.dimensions();
    if w == 0
        || h == 0
        || w as u64 * h as u64 > MAX_PIXELS
        || decoder.total_bytes() > MAX_PIXELS * 4
    {
        return Err(ApiError::bad(format!(
            "an image of {w} x {h} pixels is not accepted"
        )));
    }
    let align = v.cfg.align() as u32;
    let (wo, ho) = if v.cfg.is_pixtral() {
        vision::pixtral::target_size(
            w,
            h,
            align,
            v.cfg.longest_edge as u32,
            v.min_tokens,
            v.max_tokens,
        )
    } else {
        prep::target_size(w, h, align, v.min_tokens, v.max_tokens)
    };
    let (nx, ny) = (wo / align, ho / align);
    let cells = u64::from(nx) * u64::from(ny);
    if cells > u64::from(v.cap) {
        return Err(ApiError::bad(format!(
            "the image ({w} x {h}) becomes {nx} x {ny} = {cells} embeddings, more than the {} this server takes per image",
            v.cap
        )));
    }
    if cells > u64::from(remaining) {
        return Err(ApiError::bad(format!(
            "images exceed the request context budget of {budget} embeddings ({} used, this image needs {cells})",
            budget - remaining
        )));
    }
    let rgb = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| ApiError::bad(format!("cannot decode the image: {e}")))?
        .into_rgb8();
    let px = prep::preprocess_to(&v.cfg, rgb.as_raw(), w, h, wo, ho);
    let id = content_id(&px);
    Ok((px, id))
}

fn has_image_part(content: &Value) -> bool {
    content
        .as_array()
        .into_iter()
        .flatten()
        .any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
}

/// Checks the content parts of `msgs` and decodes them in template order, keeping the total
/// image embeddings within `budget` (the request context).
pub fn collect(
    vision: Option<&VisionApi>,
    msgs: &[Value],
    budget: u32,
) -> Result<Vec<(prep::Pixels, u64)>, ApiError> {
    let mut images = Vec::new();
    let mut remaining = budget;
    for m in msgs {
        for p in m
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            match (p.get("type").and_then(Value::as_str), vision) {
                (Some("text"), _) => {}
                (Some("image_url"), Some(v)) => {
                    let image = load(v, p, remaining, budget)?;
                    remaining -= image.0.grid.tokens();
                    images.push(image);
                }
                (Some("image_url"), None) => {
                    return Err(ApiError::bad(
                        "image input is not supported: the server runs without --mmproj (got a part of type \"image_url\")",
                    ));
                }
                _ => {
                    return Err(ApiError::bad(format!(
                        "only text and image_url content is supported (got a part of type {})",
                        p.get("type").unwrap_or(&Value::Null)
                    )));
                }
            }
        }
    }
    Ok(images)
}

fn wrap(s: &str, open: &str, close: &str) -> String {
    if s.is_empty() {
        String::new()
    } else {
        format!("{open}{s}{close}")
    }
}

/// The message content with user strings wrapped in sentinels and image parts flattened to the
/// inline media marker (llama.cpp's `to_json_oaicompat` for media messages).
pub(crate) fn mark_messages(msgs: &Value, marker: &str, open: &str, close: &str) -> Value {
    let Some(arr) = msgs.as_array() else {
        return msgs.clone();
    };
    Value::Array(
        arr.iter()
            .map(|m| {
                let mut m = m.clone();
                let Some(o) = m.as_object_mut() else {
                    return m;
                };
                let has_media = o.get("content").is_some_and(has_image_part);
                if let Some(Value::String(s)) = o.get("content") {
                    let s = wrap(s, open, close);
                    o.insert("content".into(), Value::String(s));
                } else if let Some(Value::Array(parts)) = o.get("content") {
                    if has_media {
                        let mut s = String::new();
                        let mut last_media = false;
                        for p in parts {
                            match p.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    let t = p.get("text").and_then(Value::as_str).unwrap_or("");
                                    if !last_media && !s.is_empty() {
                                        s.push('\n');
                                    }
                                    s.push_str(t);
                                    last_media = false;
                                }
                                Some("image_url") => {
                                    s.push_str(marker);
                                    last_media = true;
                                }
                                _ => {}
                            }
                        }
                        o.insert("content".into(), Value::String(wrap(&s, open, close)));
                    } else {
                        let mapped: Vec<Value> = parts
                            .iter()
                            .map(|p| {
                                let mut p = p.clone();
                                match p.get("type").and_then(Value::as_str) {
                                    Some("text") => {
                                        if let Some(Value::String(t)) = p.get("text") {
                                            let t = wrap(t, open, close);
                                            p["text"] = Value::String(t);
                                        }
                                    }
                                    Some("thinking") => {
                                        if let Some(Value::String(t)) = p.get("thinking") {
                                            let t = wrap(t, open, close);
                                            p["thinking"] = Value::String(t);
                                        }
                                    }
                                    _ => {}
                                }
                                p
                            })
                            .collect();
                        o.insert("content".into(), Value::Array(mapped));
                    }
                }
                if let Some(Value::String(t)) = o.get("reasoning_content") {
                    let t = wrap(t, open, close);
                    o.insert("reasoning_content".into(), Value::String(t));
                }
                m
            })
            .collect(),
    )
}

pub struct Rendered {
    pub prompt: String,
    pub ids: Vec<u32>,
    pub images: Vec<ImageInput>,
}

/// Render the template and, when `tokenize`, produce the marked prompt token ids and image inputs.
pub fn render(
    app: &App,
    normalized: &Value,
    tools: Option<&Value>,
    effort: Option<Effort>,
    add_gen: bool,
    schema: Option<&Value>,
    tokenize: bool,
) -> Result<Rendered, ApiError> {
    if !tokenize {
        let prompt = app
            .tpl
            .render_with(normalized, tools, effort, add_gen, schema)
            .map_err(|e| ApiError::bad(format!("chat template: {e}")))?;
        return Ok(Rendered {
            prompt,
            ids: Vec::new(),
            images: Vec::new(),
        });
    }
    let msgs = normalized.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let decoded = collect(app.vision.as_ref(), msgs, app.ctx)?;
    let hay = [
        serde_json::to_string(normalized).unwrap_or_default(),
        serde_json::to_string(&tools).unwrap_or_default(),
        serde_json::to_string(&schema).unwrap_or_default(),
    ]
    .join("\n");
    let (marker, open, close) = (0u32..)
        .map(|n| {
            (
                format!("<__nano_media_{n}__>"),
                format!("<__nano_in_{n}__>"),
                format!("<__nano_out_{n}__>"),
            )
        })
        .find(|(m, o, c)| !hay.contains(m) && !hay.contains(o) && !hay.contains(c))
        .unwrap();
    let marked = mark_messages(normalized, &marker, &open, &close);
    let rendered = app
        .tpl
        .render_with(&marked, tools, effort, add_gen, schema)
        .map_err(|e| ApiError::bad(format!("chat template: {e}")))?;
    let clean = rendered.replace(&open, "").replace(&close, "");
    let prompt = if decoded.is_empty() {
        clean
    } else {
        clean.replace(&marker, "[IMG]")
    };
    let mut ids = Vec::new();
    let mut images = Vec::with_capacity(decoded.len());
    let mut decoded = decoded.into_iter();
    let (mut pos, mut start, mut in_input) = (0usize, 0usize, false);
    let push_text = |ids: &mut Vec<u32>, s: &str, parse_special: bool| {
        if !s.is_empty() {
            ids.extend(app.tok.encode_ex(s, parse_special, false));
        }
    };
    loop {
        let find = |needle: &str| rendered[pos..].find(needle).map(|i| pos + i);
        let next = [(find(&open), 0u8), (find(&close), 1), (find(&marker), 2)]
            .into_iter()
            .filter_map(|(i, k)| i.map(|i| (i, k)))
            .min_by_key(|(i, _)| *i);
        let Some((at, kind)) = next else {
            break;
        };
        if at > start {
            push_text(&mut ids, &rendered[start..at], !in_input);
        }
        match kind {
            0 => {
                in_input = true;
                pos = at + open.len();
            }
            1 => {
                in_input = false;
                pos = at + close.len();
            }
            _ => {
                let Some((px, id)) = decoded.next() else {
                    return Err(ApiError::bad("unexpected extra media marker in prompt"));
                };
                let rows = app.vision.as_ref().map_or(0, |v| v.cfg.image_rows(px.grid)) as usize;
                let cell = app.tok.token_id("[IMG]").unwrap_or(10);
                let at_ids = ids.len();
                ids.resize(at_ids + rows, cell);
                images.push(ImageInput { at: at_ids, id, px });
                ids.extend(app.tok.encode_ex("[IMG_END]", true, false));
                pos = at + marker.len();
            }
        }
        start = pos;
    }
    if start < rendered.len() {
        push_text(&mut ids, &rendered[start..], !in_input);
    }
    if decoded.next().is_some() {
        return Err(ApiError::bad(
            "the prompt does not hold a marker for every image part",
        ));
    }
    Ok(Rendered {
        prompt,
        ids,
        images,
    })
}
