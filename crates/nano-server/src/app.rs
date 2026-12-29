//! App state, router and the non-chat routes of the Nano server (`/health`, `/v1/models`,
//! `/tokenize`, `/detokenize`, `/apply-template`, `/slots`, `/metrics`).

use crate::chat;
use crate::images::VisionApi;
use crate::prepare::render_prompt;
use crate::worker::{LIVE_PREFILL_POS, LIVE_PREFILL_START};
use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use server::worker::Job;
use server::worker::{Failure, Sampling};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::time::Duration;
use template::ChatTemplate;
use tokenizer::Tokenizer;

pub const MODEL_ID: &str = "nano";

/// Mistral 5 Nano model card sampling: temp 1.0, top_p 1.0, top_k off, min_p 0.005.
/// Lower top_p (such as 0.95) increases the chance of endless generations.
pub const NANO_DEFAULTS: Sampling = Sampling {
    temp: 1.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.005,
    repeat: 1.0,
    freq: 0.0,
    present: 0.0,
    last_n: 64,
};

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub failures: AtomicU64,
    pub pending: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub predicted_tokens: AtomicU64,
    pub prompt_us: AtomicU64,
    pub predicted_us: AtomicU64,
    pub live_running: AtomicU64,
    pub live_prompt: AtomicU64,
    pub live_decoded: AtomicU64,
    pub live_task: AtomicU64,
    pub live_tokens: AtomicU64,
}

pub struct App {
    pub tok: Arc<Tokenizer>,
    pub tpl: ChatTemplate,
    pub ctx: u32,
    pub eog: Vec<u32>,
    pub model_id: String,
    /// Image input: set when the server runs with `--mmproj`.
    pub vision: Option<VisionApi>,
    /// Sampling defaults (thinking is always on for Nano; `--temp` etc. override these).
    pub defaults: Sampling,
    pub jobs: Sender<Job>,
    pub loaded: Arc<AtomicBool>,
    pub metrics: Metrics,
    pub config: Value,
    pub stream_wait: Duration,
    started: u64,
    pub(crate) next_id: AtomicU64,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl App {
    pub fn new(
        tok: Arc<Tokenizer>,
        tpl: ChatTemplate,
        ctx: u32,
        eog: Vec<u32>,
        jobs: Sender<Job>,
        loaded: Arc<AtomicBool>,
    ) -> App {
        App {
            tok,
            tpl,
            ctx,
            eog,
            model_id: MODEL_ID.into(),
            vision: None,
            defaults: NANO_DEFAULTS,
            jobs,
            loaded,
            metrics: Metrics::default(),
            config: json!({}),
            stream_wait: Duration::from_secs(3),
            started: now(),
            next_id: AtomicU64::new(0),
        }
    }

    pub fn created(&self) -> u64 {
        now()
    }

    pub fn started_at(&self) -> u64 {
        self.started
    }
}

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    msg: String,
}

impl ApiError {
    pub fn bad(msg: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            msg: msg.into(),
        }
    }

    pub fn exceeds(msg: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "exceed_context_size_error",
            msg: msg.into(),
        }
    }

    pub fn body(&self) -> Value {
        json!({"error": {"code": self.status.as_u16(), "message": self.msg, "type": self.kind}})
    }
}

impl From<Failure> for ApiError {
    fn from(f: Failure) -> ApiError {
        match f {
            Failure::Unavailable(msg) => ApiError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "unavailable_error",
                msg,
            },
            Failure::Internal(msg) => ApiError {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                kind: "server_error",
                msg,
            },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

pub fn parse(body: &Bytes) -> Result<Value, ApiError> {
    let v: Value =
        serde_json::from_slice(body).map_err(|e| ApiError::bad(format!("invalid JSON: {e}")))?;
    if !v.is_object() {
        return Err(ApiError::bad("the request body must be a JSON object"));
    }
    Ok(v)
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat::chat))
        .route("/chat/completions", post(chat::chat))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/apply-template", post(apply_template))
        .route("/slots", get(slots))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(health))
        .route("/", get(health))
        .route("/metrics", get(metrics))
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(app)
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": app.model_id,
            "object": "model",
            "created": app.started_at(),
            "owned_by": "amd-engine",
            "meta": {"n_ctx": app.ctx, "n_vocab": app.tok.tokens.len(), "engine": app.config},
        }],
    }))
}

async fn slots(State(app): State<Arc<App>>) -> Json<Value> {
    let m = &app.metrics;
    Json(json!([{
        "id": 0,
        "n_ctx": app.ctx,
        "is_processing": m.pending.load(Ordering::Relaxed) > 0,
        "id_task": m.requests.load(Ordering::Relaxed),
        "next_token": [{"n_decoded": m.live_tokens.load(Ordering::Relaxed)}],
    }]))
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"status": "ok", "loaded": app.loaded.load(Ordering::Relaxed)}))
}

async fn tokenize(State(app): State<Arc<App>>, body: Bytes) -> Result<Json<Value>, ApiError> {
    let req = parse(&body)?;
    let text = req
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad("\"content\" must be a string"))?;
    let special = req.get("parse_special").and_then(Value::as_bool) != Some(false);
    // llama-server's `/tokenize`: `add_special` defaults to false
    let add = req.get("add_special").and_then(Value::as_bool) == Some(true);
    let ids = app.tok.encode_ex(text, special, add);
    if req.get("with_pieces").and_then(Value::as_bool) == Some(true) {
        let v: Vec<Value> = ids
            .iter()
            .map(|&id| {
                let b = app.tok.token_bytes(id);
                match String::from_utf8(b) {
                    Ok(s) => json!({"id": id, "piece": s}),
                    Err(e) => json!({"id": id, "piece": e.into_bytes()}),
                }
            })
            .collect();
        return Ok(Json(json!({"tokens": v})));
    }
    Ok(Json(json!({"tokens": ids})))
}

async fn detokenize(State(app): State<Arc<App>>, body: Bytes) -> Result<Json<Value>, ApiError> {
    let req = parse(&body)?;
    let n = app.tok.tokens.len() as u64;
    let ids = req
        .get("tokens")
        .and_then(Value::as_array)
        .and_then(|a| {
            a.iter()
                .map(|t| t.as_u64().filter(|&t| t < n).map(|t| t as u32))
                .collect::<Option<Vec<u32>>>()
        })
        .ok_or_else(|| ApiError::bad("\"tokens\" must be an array of token ids"))?;
    Ok(Json(
        json!({"content": String::from_utf8_lossy(&app.tok.decode(&ids))}),
    ))
}

async fn apply_template(State(app): State<Arc<App>>, body: Bytes) -> Result<Json<Value>, ApiError> {
    let req = parse(&body)?;
    Ok(Json(json!({"prompt": render_prompt(&app, &req)?})))
}

async fn metrics(State(app): State<Arc<App>>) -> String {
    let m = &app.metrics;
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let rows: [(&str, &str, &str, f64); 15] = [
        (
            "requests_total",
            "counter",
            "Chat requests accepted.",
            g(&m.requests) as f64,
        ),
        (
            "request_failures_total",
            "counter",
            "Requests that ended in an engine error.",
            g(&m.failures) as f64,
        ),
        (
            "requests_pending",
            "gauge",
            "Requests queued or running.",
            g(&m.pending) as f64,
        ),
        (
            "prompt_tokens_total",
            "counter",
            "Prompt tokens decoded.",
            g(&m.prompt_tokens) as f64,
        ),
        (
            "prompt_tokens_cached_total",
            "counter",
            "Prompt tokens taken from kept state.",
            g(&m.cached_tokens) as f64,
        ),
        (
            "prompt_seconds_total",
            "counter",
            "Prompt processing time.",
            g(&m.prompt_us) as f64 * 1e-6,
        ),
        (
            "tokens_predicted_total",
            "counter",
            "Generated tokens.",
            g(&m.predicted_tokens) as f64,
        ),
        (
            "tokens_predicted_seconds_total",
            "counter",
            "Generation time.",
            g(&m.predicted_us) as f64 * 1e-6,
        ),
        (
            "live_running",
            "gauge",
            "1 while the worker runs a request.",
            g(&m.live_running) as f64,
        ),
        (
            "live_task",
            "counter",
            "Requests the worker has started.",
            g(&m.live_task) as f64,
        ),
        (
            "live_prompt_tokens",
            "gauge",
            "Prompt tokens of the running (or last) request.",
            g(&m.live_prompt) as f64,
        ),
        (
            "live_prefill_start",
            "gauge",
            "Prompt index the running prefill started from (kept state before it).",
            LIVE_PREFILL_START.load(Ordering::Relaxed) as f64,
        ),
        (
            "live_prefill_pos",
            "gauge",
            "Prompt index the running prefill has reached.",
            LIVE_PREFILL_POS.load(Ordering::Relaxed) as f64,
        ),
        (
            "live_decoded",
            "gauge",
            "Tokens the running (or last) request has produced.",
            g(&m.live_decoded) as f64,
        ),
        (
            "model_loaded",
            "gauge",
            "1 while the model sits in VRAM.",
            app.loaded.load(Ordering::Relaxed) as u8 as f64,
        ),
    ];
    let mut s = String::new();
    for (name, ty, help, v) in rows {
        s += &format!(
            "# HELP amd_engine_{name} {help}\n# TYPE amd_engine_{name} {ty}\namd_engine_{name} {v}\n"
        );
    }
    s
}
