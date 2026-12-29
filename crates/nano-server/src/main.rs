//! mad-chonk-nano: OpenAI-compatible HTTP server for Mistral 5 Nano (NemoChonk 95B-A7B,
//! `engine::nano`): chunked prefill on f16 GEMMs, decode steps, tekken-num3 tokenizer, NemoChonk
//! chat template. A separate path from the Qwen4 server (`mad-chonk-qwen4`); the model is loaded
//! by the first chat request (or at once with `--preload`) and freed after `--idle-unload` seconds
//! without a request.

mod app;
mod call;
mod chat;
#[cfg(test)]
mod image_tests;
mod images;
mod media;
mod prefix;
mod prepare;
mod support;
#[cfg(test)]
mod tests;
mod text;
mod worker;

use app::App;
use model::nano::NanoWeights;
use server::worker::Sampling;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

const USAGE: &str = "\
mad-chonk-nano: OpenAI-compatible HTTP server for Mistral 5 Nano (NemoChonk)

  --model FILE            the Nano trunk GGUF (default: $NANO_MODEL)
  --mtp FILE              MTP-head GGUF (accepted; MTP drafting is not wired into the server yet)
  --mmproj FILE           enable Pixtral image input (mmproj GGUF); off by default
  --ctx N                 context tokens (default 524288; multiple of 4096 up to 1048576)
  --kv FMT                attention K/V cache format: q8 (default, Q8_0) or f16
  --host-expert-layers N  cap on trunk blocks whose routed experts may stay in host memory; the
                          loader keeps only the tensors needed to fit VRAM (default 13, 0 = all GPU)
  --host ADDR             listen address (default 127.0.0.1)
  --port N                listen port (default 8090)
  --alias NAME            the model name in responses (default nano)
  --preload               load the model at startup instead of on the first request
  --idle-unload S         unload the model after S seconds without a request
  --temp N | --top-p N | --top-k N | --min-p N | --presence-penalty N
                          sampling defaults (model card: 1.0 / 1.0 / 0 / 0.005 / 0)
  --chat-template-file F  use this Jinja template instead of the embedded NemoChonk one
  --device ID             GPU to use (see gpu::devices)
  --help | --version
";

fn die(msg: impl Into<String>) -> ! {
    eprintln!("mad-chonk-nano: {}", msg.into());
    std::process::exit(2)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.iter().any(|x| x == "--help" || x == "-h") {
        return print!("{USAGE}");
    }
    if a.iter().any(|x| x == "--version") {
        return println!("mad-chonk-nano {}", env!("CARGO_PKG_VERSION"));
    }
    const VALUE_FLAGS: &[&str] = &[
        "--model",
        "--mtp",
        "--mmproj",
        "--ctx",
        "--kv",
        "--host",
        "--port",
        "--alias",
        "--host-expert-layers",
        "--idle-unload",
        "--temp",
        "--top-p",
        "--top-k",
        "--min-p",
        "--presence-penalty",
        "--chat-template-file",
        "--device",
    ];
    const BOOL_FLAGS: &[&str] = &["--preload"];
    let mut vals: std::collections::HashMap<&str, String> = std::collections::HashMap::new();
    let mut i = 0usize;
    while i < a.len() {
        let k = a[i].as_str();
        if VALUE_FLAGS.contains(&k) {
            let Some(v) = a.get(i + 1) else {
                die(format!("{k} needs a value"));
            };
            vals.insert(k, v.clone());
            i += 2;
        } else if BOOL_FLAGS.contains(&k) {
            vals.insert(k, String::new());
            i += 1;
        } else {
            die(format!("unknown argument {k:?}; --help lists them"));
        }
    }
    let get = |k: &str| vals.get(k).cloned();
    let parsed = |k: &str, d: &str| get(k).unwrap_or_else(|| d.to_string());
    if let Some(d) = get("--device") {
        gpu::select_device(&d);
    }
    let host_layers: usize = parsed("--host-expert-layers", "13")
        .parse()
        .ok()
        .filter(|&n| n <= 28)
        .unwrap_or_else(|| die("--host-expert-layers: 0 to 28"));
    let ctx: u32 = match parsed("--ctx", "524288").parse::<u32>() {
        Ok(c) if (4096..=1_048_576).contains(&c) && c.is_multiple_of(4096) => c,
        _ => die("--ctx: multiple of 4096 in 4096..=1048576"),
    };
    let kv = get("--kv")
        .map(|s| engine::nano::NanoKv::parse(&s).unwrap_or_else(|| die("--kv: q8 or f16")))
        .unwrap_or_default();
    let number = |k: &str| -> Option<f32> {
        get(k).map(|v| {
            v.parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .unwrap_or_else(|| die(format!("{k} {v}: a number")))
        })
    };
    let (temp, top_p, top_k, min_p, present) = (
        number("--temp"),
        number("--top-p"),
        get("--top-k").map(|v| {
            v.parse::<i32>()
                .unwrap_or_else(|_| die(format!("--top-k {v}: a whole number")))
        }),
        number("--min-p"),
        number("--presence-penalty"),
    );
    let path = match get("--model")
        .or_else(|| std::env::var("NANO_MODEL").ok().filter(|s| !s.is_empty()))
    {
        Some(p) => std::path::PathBuf::from(p),
        None => die("no model: pass --model or set NANO_MODEL"),
    };
    if let Some(mtp) = get("--mtp") {
        eprintln!(
            "mad-chonk-nano: --mtp {mtp}: MTP drafting is not wired into the server yet; ignored"
        );
    }
    // Device headroom kept beyond the decoder, plus the vision tower's scratch when enabled.
    let mut reserve: u64 = 256 << 20;
    let mut vision_api = None;
    let mut vision_opt = None;
    let mut hot_extra = 0u64;
    if let Some(p) = get("--mmproj") {
        let m =
            model::gguf::Model::open(&p).unwrap_or_else(|e| die(format!("cannot open {p}: {e}")));
        let cfg = vision::Config::from_gguf(&m).unwrap_or_else(|e| die(e.to_string()));
        if !cfg.is_pixtral() {
            die("--mmproj: not the Nano Pixtral vision tower");
        }
        let min_tokens = cfg.default_min_tokens();
        let max_tokens = cfg.default_max_tokens();
        let work = engine::pixtral::work_bytes(&m, &cfg, max_tokens, engine::pixtral::Home::Stream);
        // Keep the tower's device scratch free after decoder load; the extra 128 MiB covers arena
        // alignment and kernel scratch while `Gpu::buffer` enforces `DEVICE_KEEP`.
        reserve = reserve.saturating_add(work).saturating_add(128 << 20);
        // The vision tower uses the decoder's prefill arena as scratch, so the memory that was
        // its private scratch buffer becomes the decode hot-expert pool.
        hot_extra = work;
        vision_opt = Some(media::VisionOptions {
            mmproj: std::path::PathBuf::from(p),
            max_tokens,
        });
        vision_api = Some(images::VisionApi {
            cfg,
            min_tokens,
            max_tokens,
            cap: max_tokens,
        });
    }
    let w = Arc::new(
        NanoWeights::open(&path)
            .unwrap_or_else(|e| die(format!("cannot open {}: {e}", path.display()))),
    );
    let tok = Arc::new(
        tokenizer::Tokenizer::from_gguf(&w.model)
            .unwrap_or_else(|e| die(format!("tokenizer: {e}"))),
    );
    let tpl = match get("--chat-template-file") {
        Some(f) => {
            let src = std::fs::read_to_string(&f)
                .unwrap_or_else(|e| die(format!("--chat-template-file {f}: {e}")));
            template::ChatTemplate::new(&src).unwrap_or_else(|e| die(format!("template: {e}")))
        }
        None => template::ChatTemplate::from_gguf(&w.model)
            .unwrap_or_else(|e| die(format!("chat template: {e}"))),
    };
    if tpl.kind() != template::Kind::Nemochonk {
        eprintln!("mad-chonk-nano: warning: the chat template is not the NemoChonk one");
    }
    let eog = vec![tok.eos];
    let addr = format!(
        "{}:{}",
        parsed("--host", "127.0.0.1"),
        parsed("--port", "8090")
    );
    let idle = get("--idle-unload").map(|s| {
        Duration::from_secs(
            s.parse()
                .unwrap_or_else(|_| die(format!("--idle-unload {s}: seconds"))),
        )
    });
    let preload = vals.contains_key("--preload");
    let opt = worker::Options {
        ctx,
        kv,
        host_layers,
        reserve,
        preload,
        idle,
        mmproj: vision_opt,
        hot_extra,
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app = App::new(tok.clone(), tpl, ctx, eog.clone(), tx, loaded.clone());
    app.vision = vision_api;
    if let Some(a) = get("--alias") {
        app.model_id = a;
    }
    app.defaults = Sampling {
        temp: temp.unwrap_or(app::NANO_DEFAULTS.temp),
        top_p: top_p.unwrap_or(app::NANO_DEFAULTS.top_p),
        top_k: top_k.unwrap_or(app::NANO_DEFAULTS.top_k),
        min_p: min_p.unwrap_or(app::NANO_DEFAULTS.min_p),
        present: present.unwrap_or(app::NANO_DEFAULTS.present),
        ..app::NANO_DEFAULTS
    };
    let exe = std::env::current_exe().ok();
    app.config = serde_json::json!({
        "nano": true,
        "mmproj": app.vision.is_some(),
        "image_tokens": app
            .vision
            .as_ref()
            .map(|v| [v.min_tokens, v.max_tokens, v.cap]),
        "ctx": ctx,
        "host_expert_layers": host_layers,
        "kv": kv.name(),
        "prefill_chunk_tokens": engine::nano::PF_CHUNK,
        "mtp": false,
        "idle_unload_s": idle.map(|d| d.as_secs()),
        "binary": exe.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy()),
    });
    let worker = std::thread::Builder::new()
        .name("nano-engine".into())
        .spawn(move || worker::run(rx, w, tok, eog, opt, loaded))
        .unwrap();
    let app = Arc::new(app);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| die(format!("cannot listen on {addr}: {e}")));
        if !listener.local_addr().is_ok_and(|a| a.ip().is_loopback()) {
            eprintln!("mad-chonk-nano: warning: non-loopback listener without authentication. Restrict access to trusted clients.");
        }
        eprintln!("mad-chonk-nano: listening on http://{addr}");
        let serve = axum::serve(listener, app::router(app));
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            r = serve => r.unwrap(),
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    });
    drop(rt);
    worker.join().unwrap();
}
