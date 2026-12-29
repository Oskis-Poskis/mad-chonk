//! The chat completions endpoint of the Nano server: streaming (SSE) and non-streaming, reasoning
//! apart from content (`reasoning_content`), tool calls in the template's `[TOOL_CALLS]` format.

use crate::app::{ApiError, App, parse};
use crate::prepare::{
    call_id, chat_params, finish_reason, prepare, timings, tool_calls_json, usage,
};
use crate::text::NanoTextStream;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use futures_util::stream::{self, StreamExt};
use serde_json::{Value, json};
use server::text::Delta;
use server::worker::{Failure, GenRequest, GenStats, Job, Sink};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

#[allow(clippy::large_enum_variant)]
enum Msg {
    Delta(Delta),
    Done {
        stats: GenStats,
        stopped: bool,
        calls: bool,
    },
    Failed(Failure),
}

struct ChatSink {
    app: Arc<App>,
    text: NanoTextStream,
    tx: UnboundedSender<Msg>,
}

impl Sink for ChatSink {
    fn started(&mut self, prompt: usize) {
        let m = &self.app.metrics;
        m.live_prompt.store(prompt as u64, Ordering::Relaxed);
        m.live_decoded.store(0, Ordering::Relaxed);
        m.live_task.fetch_add(1, Ordering::Relaxed);
        m.live_running.store(1, Ordering::Relaxed);
    }

    fn tokens(&mut self, toks: &[u32]) -> bool {
        let m = &self.app.metrics;
        m.live_tokens
            .fetch_add(toks.len() as u64, Ordering::Relaxed);
        m.live_decoded
            .fetch_add(toks.len() as u64, Ordering::Relaxed);
        let toks: Vec<u32> = toks
            .iter()
            .copied()
            .filter(|t| !self.app.eog.contains(t))
            .collect();
        let d = self.text.push_tokens(&self.app.tok, toks);
        if !d.is_empty() && self.tx.send(Msg::Delta(d)).is_err() {
            return false;
        }
        !self.text.stopped() && !self.tx.is_closed()
    }

    fn finish(mut self: Box<Self>, result: Result<GenStats, Failure>) {
        let m = &self.app.metrics;
        m.live_running.store(0, Ordering::Relaxed);
        m.pending.fetch_sub(1, Ordering::Relaxed);
        match result {
            Ok(stats) => {
                m.prompt_tokens
                    .fetch_add(stats.prompt_n as u64, Ordering::Relaxed);
                m.cached_tokens
                    .fetch_add(stats.cache_n as u64, Ordering::Relaxed);
                m.predicted_tokens
                    .fetch_add(stats.predicted_n as u64, Ordering::Relaxed);
                m.prompt_us
                    .fetch_add((stats.prompt_s * 1e6) as u64, Ordering::Relaxed);
                m.predicted_us
                    .fetch_add((stats.predicted_s * 1e6) as u64, Ordering::Relaxed);
                let d = self.text.finish();
                if !d.is_empty() {
                    let _ = self.tx.send(Msg::Delta(d));
                }
                let image = if stats.image_n > 0 {
                    format!(
                        ", images {}/{} encoded in {:.2} s",
                        stats.image_encoded, stats.image_n, stats.image_s
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "nano request: prompt {} ({} cached, {} new), generated {}, ttft {:.2} s{}",
                    stats.prompt_n + stats.cache_n,
                    stats.cache_n,
                    stats.prompt_n,
                    stats.predicted_n,
                    stats.first_s,
                    image
                );
                let _ = self.tx.send(Msg::Done {
                    stats,
                    stopped: self.text.stopped(),
                    calls: self.text.tool_calls() > 0,
                });
            }
            Err(f) => {
                m.failures.fetch_add(1, Ordering::Relaxed);
                let _ = self.tx.send(Msg::Failed(f));
            }
        }
    }
}

/// Tells the worker that nobody reads the answer any more (the connection is gone).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Response {
    match chat_inner(app, body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

async fn chat_inner(app: Arc<App>, body: Bytes) -> Result<Response, ApiError> {
    let req = parse(&body)?;
    let (req, prep) = {
        let app = app.clone();
        tokio::task::spawn_blocking(move || {
            let p = prepare(&app, &req);
            (req, p)
        })
        .await
        .map_err(|e| ApiError::from(Failure::Internal(e.to_string())))?
    };
    let prep = prep?;
    let par = chat_params(&app, &req, &prep)?;
    let prompt_len = prep.ids.len();
    let text = NanoTextStream::new(par.stops, prep.tools).incremental(par.stream);
    let (tx, mut rx) = unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(cancel.clone());
    app.metrics.requests.fetch_add(1, Ordering::Relaxed);
    app.metrics.pending.fetch_add(1, Ordering::Relaxed);
    let prefix_checkpoint = prep.prefix_len;
    let job = Job {
        req: GenRequest {
            cache_prompt: false,
            prompt: prep.ids,
            images: prep.images,
            max_tokens: par.max_tokens,
            sampling: par.sampling,
            seed: par.seed,
            pin_prefix: 0,
            prefix_checkpoint,
            think_budget: None,
            loop_passes: None,
        },
        sink: Box::new(ChatSink {
            app: app.clone(),
            text,
            tx,
        }),
        cancel,
    };
    if app.jobs.send(job).is_err() {
        app.metrics.pending.fetch_sub(1, Ordering::Relaxed);
        return Err(Failure::Unavailable("the engine thread is gone".into()).into());
    }
    let gone = || ApiError::from(Failure::Internal("the engine thread is gone".into()));
    let id = format!(
        "chatcmpl-{:x}{:04x}",
        app.created(),
        app.next_id.fetch_add(1, Ordering::Relaxed) & 0xffff
    );
    let created = app.created();
    let first = if par.stream {
        match tokio::time::timeout(app.stream_wait, rx.recv()).await {
            Ok(m) => Some(m.ok_or_else(gone)?),
            Err(_) => None,
        }
    } else {
        Some(rx.recv().await.ok_or_else(gone)?)
    };
    let first = match first {
        Some(Msg::Failed(f)) => return Err(f.into()),
        m => m,
    };

    if !par.stream {
        let first = first.ok_or_else(gone)?;
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls_out = Vec::new();
        let mut msg = first;
        let (stats, stopped, calls) = loop {
            match msg {
                Msg::Delta(d) => {
                    reasoning += &d.reasoning;
                    content += &d.content;
                    calls_out.extend(d.tool_calls);
                }
                Msg::Done {
                    stats,
                    stopped,
                    calls,
                } => break (stats, stopped, calls),
                Msg::Failed(f) => return Err(f.into()),
            }
            msg = rx.recv().await.ok_or_else(gone)?;
        };
        drop(guard);
        let mut message = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        if !calls_out.is_empty() {
            if message["content"] == "" {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = tool_calls_json(&id, &calls_out);
        }
        return Ok(Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": app.model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(&stats, stopped, calls)}],
            "usage": usage(&stats),
            "timings": timings(&stats),
        }))
        .into_response());
    }

    struct St {
        rx: UnboundedReceiver<Msg>,
        first: Option<Msg>,
        started: bool,
        done: bool,
        include_usage: bool,
        n_calls: usize,
        id: String,
        created: u64,
        model: String,
        _guard: CancelOnDrop,
    }
    impl St {
        fn chunk(&self, choices: Value) -> Value {
            json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": choices,
            })
        }
        fn delta(&self, delta: Value) -> Value {
            self.chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]))
        }
        fn call_parts(&mut self, parts: Vec<server::text::CallPart>) -> Value {
            let mut frags: Vec<Value> = Vec::new();
            for p in parts {
                match p {
                    server::text::CallPart::Start(name) => {
                        frags.push(json!({
                            "index": self.n_calls,
                            "id": call_id(&self.id, self.n_calls),
                            "type": "function",
                            "function": {"name": name, "arguments": ""},
                        }));
                        self.n_calls += 1;
                    }
                    server::text::CallPart::Args(a) => match frags.last_mut() {
                        Some(f) => {
                            let s = f["function"]["arguments"].as_str().unwrap_or("");
                            f["function"]["arguments"] = Value::String(format!("{s}{a}"));
                        }
                        None => frags.push(json!({
                            "index": self.n_calls.saturating_sub(1),
                            "function": {"arguments": a},
                        })),
                    },
                }
            }
            Value::Array(frags)
        }
    }
    let st = St {
        rx,
        first,
        started: false,
        done: false,
        include_usage: par.include_usage,
        n_calls: 0,
        id,
        created,
        model: app.model_id.clone(),
        _guard: guard,
    };
    let events = stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        let msg = match st.first.take() {
            Some(m) => Some(m),
            None => st.rx.recv().await,
        };
        let mut out: Vec<String> = Vec::new();
        if !st.started {
            st.started = true;
            out.push(
                st.delta(json!({"role": "assistant", "content": null}))
                    .to_string(),
            );
        }
        match msg {
            Some(Msg::Delta(d)) => {
                if !d.reasoning.is_empty() {
                    out.push(
                        st.delta(json!({"reasoning_content": d.reasoning}))
                            .to_string(),
                    );
                }
                if !d.content.is_empty() {
                    out.push(st.delta(json!({"content": d.content})).to_string());
                }
                if !d.call_parts.is_empty() {
                    let calls = st.call_parts(d.call_parts);
                    out.push(st.delta(json!({"tool_calls": calls})).to_string());
                }
            }
            Some(Msg::Done {
                stats,
                stopped,
                calls,
            }) => {
                let mut last = st.chunk(json!([{
                    "index": 0, "delta": {}, "finish_reason": finish_reason(&stats, stopped, calls)
                }]));
                last["timings"] = timings(&stats);
                out.push(last.to_string());
                if st.include_usage {
                    let mut u = st.chunk(json!([]));
                    u["usage"] = usage(&stats);
                    out.push(u.to_string());
                }
                out.push("[DONE]".into());
                st.done = true;
            }
            Some(Msg::Failed(f)) => {
                out.push(ApiError::from(f).body().to_string());
                st.done = true;
            }
            None => {
                out.push(
                    ApiError::from(Failure::Internal("the engine thread is gone".into()))
                        .body()
                        .to_string(),
                );
                st.done = true;
            }
        }
        Some((out, st))
    })
    .flat_map(|v| {
        stream::iter(
            v.into_iter()
                .map(|s| Ok::<_, Infallible>(Event::default().data(s))),
        )
    });
    let alive = KeepAlive::new().interval(Duration::from_secs(10));
    let mut r = Sse::new(events).keep_alive(alive).into_response();
    r.headers_mut().insert("x-prompt-tokens", prompt_len.into());
    Ok(r)
}
