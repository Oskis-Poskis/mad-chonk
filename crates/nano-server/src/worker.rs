//! The GPU worker thread of the Nano server: loads the trunk on the first request, serves jobs one
//! at a time on one `NanoDecoder` (reset, chunked prefill, decode steps), unloads after `idle` or
//! when the job channel closes.

use crate::media::{self, Tower, VisionOptions};
use crate::prefix::PrefixCaches;
use crate::support::{failure, recv_wait, save_prompt_boundary, with_hist};
use engine::nano::{E, NanoDecoder, NanoKv, load_weights_kv};
use engine::sample::{MAX_HIST, Mt19937, SampleParams};
use gpu::Gpu;
use model::nano::NanoWeights;
use server::worker::{Failure, GenRequest, GenStats, Job, Sink};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};
use tokenizer::Tokenizer;

/// Live position of the running prompt feed, for `/metrics` (the same meaning as `engine::spec`'s
/// gauges on the Qwen server): the prompt index the prefill loop started from (the cached prefix
/// already held) and the index it has reached.
pub static LIVE_PREFILL_POS: AtomicU64 = AtomicU64::new(0);
pub static LIVE_PREFILL_START: AtomicU64 = AtomicU64::new(0);

pub struct Options {
    pub ctx: u32,
    pub kv: NanoKv,
    pub host_layers: usize,
    /// Device bytes kept free while loading the weights.
    pub reserve: u64,
    /// Load at startup, before the first request.
    pub preload: bool,
    /// Unload after this long without a request.
    pub idle: Option<Duration>,
    /// Opt-in Pixtral vision tower (`--mmproj`).
    pub mmproj: Option<VisionOptions>,
    /// Extra device bytes appended to the prefill arena for the decode hot-expert pool.
    pub hot_extra: u64,
}

/// Serves `rx` until the senders are gone. `eog` = the end-of-generation tokens; `loaded` mirrors
/// whether the model sits in VRAM.
pub fn run(
    rx: Receiver<Job>,
    w: Arc<NanoWeights>,
    tok: Arc<Tokenizer>,
    eog: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
) {
    let mut broken: Option<String> = None;
    if opt.preload {
        let r = serve(&rx, &mut None, &w, &tok, &eog, &opt, &loaded);
        loaded.store(false, Ordering::Relaxed);
        match r {
            Ok(()) => {}
            Err(Failure::Internal(m)) => {
                eprintln!("nano engine: {m}");
                broken = Some(m);
            }
            Err(e) => eprintln!("nano engine: preload: {e:?}"),
        }
    }
    while let Ok(job) = rx.recv() {
        if let Some(why) = &broken {
            job.sink.finish(Err(Failure::Unavailable(format!(
                "the engine stopped after a GPU error ({why}); check the kernel log and restart the server"
            ))));
            continue;
        }
        if job.cancel.load(Ordering::Relaxed) {
            job.sink.finish(Ok(GenStats::default()));
            continue;
        }
        let mut next = Some(job);
        let r = serve(&rx, &mut next, &w, &tok, &eog, &opt, &loaded);
        loaded.store(false, Ordering::Relaxed);
        if let Err(Failure::Internal(m)) = &r {
            broken = Some(m.clone());
        }
        if let Some(j) = next.take() {
            let f = match r {
                Err(e) => e,
                Ok(()) => Failure::Internal("engine stopped before the job ran".into()),
            };
            j.sink.finish(Err(f));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn serve(
    rx: &Receiver<Job>,
    next: &mut Option<Job>,
    w: &Arc<NanoWeights>,
    tok: &Arc<Tokenizer>,
    eog: &[u32],
    opt: &Options,
    loaded: &AtomicBool,
) -> Result<(), Failure> {
    let t_load = Instant::now();
    let g = Gpu::new().map_err(failure)?;
    let (dw, report) = load_weights_kv(
        &g,
        &w.model,
        &w.cfg,
        opt.reserve,
        opt.host_layers,
        opt.ctx,
        opt.kv,
    )
    .map_err(failure)?;
    eprintln!(
        "nano engine: loaded {:.1} GiB device, {:.1} GiB host experts, {:.1} s",
        gpu::gib(report.device_bytes),
        gpu::gib(report.host_bytes),
        report.upload_s
    );
    let hot_extra = if report.host_bytes > 0 {
        opt.hot_extra
    } else {
        0
    };
    let mut dec = NanoDecoder::new_kv_extra(&g, &dw, &w.cfg, opt.ctx, false, opt.kv, hot_extra)
        .map_err(failure)?;
    let mut tower = match &opt.mmproj {
        Some(v) => match Tower::load(&g, v) {
            Ok(t) => Some(t),
            Err(e) => {
                dec.destroy();
                dw.free(&g);
                return Err(e);
            }
        },
        None => None,
    };
    loaded.store(true, Ordering::Relaxed);
    let mut load_s = t_load.elapsed().as_secs_f64();
    let mut result = Ok(());
    // State snapshots of recent sequences: token ids plus the GDN state and KV cache prefix of
    // each, reused when a later request's prompt starts with those tokens. More than one entry
    // keeps auxiliary requests (title generation etc.) from evicting the conversation's snapshot.
    let mut prefix = PrefixCaches::new();
    loop {
        let job = match next.take() {
            Some(j) => j,
            None => match recv_wait(rx, opt.idle) {
                Some(j) => j,
                None => break,
            },
        };
        let Job {
            req,
            mut sink,
            cancel,
        } = job;
        if cancel.load(Ordering::Relaxed) {
            sink.finish(Ok(GenStats::default()));
            continue;
        }
        sink.started(req.prompt.len());
        let r = generate(
            &g,
            w,
            tok,
            &mut dec,
            tower.as_mut(),
            eog,
            &req,
            &cancel,
            sink.as_mut(),
            &mut prefix,
            load_s,
        );
        load_s = 0.0;
        match r {
            Ok(stats) => sink.finish(Ok(stats)),
            Err(e) => {
                let internal = matches!(e, Failure::Internal(_));
                sink.finish(Err(e.clone()));
                if internal {
                    result = Err(e);
                    break;
                }
            }
        }
    }
    loaded.store(false, Ordering::Relaxed);
    if let Some(t) = tower.take() {
        t.destroy(&g);
    }
    dec.destroy();
    dw.free(&g);
    result
}

#[allow(clippy::too_many_arguments)]
fn generate(
    g: &Gpu,
    w: &NanoWeights,
    _tok: &Tokenizer,
    dec: &mut NanoDecoder<'_>,
    tower: Option<&mut Tower>,
    eog: &[u32],
    req: &GenRequest,
    cancel: &AtomicBool,
    sink: &mut dyn Sink,
    prefix: &mut PrefixCaches,
    load_s: f64,
) -> Result<GenStats, Failure> {
    let t_req = Instant::now();
    let has_images = !req.images.is_empty();
    let (image_rows, image_encoded, image_s) = if has_images {
        let Some(t) = tower else {
            return Err(Failure::Unavailable(
                "the engine runs without a vision tower".into(),
            ));
        };
        let work = dec.prefill_scratch().map_err(failure)?;
        let (rows, encoded, s) = t.encode(g, &req.images, work)?;
        if encoded > 0 {
            dec.invalidate_hot();
        }
        media::validate(&req.prompt, &req.images, &rows)?;
        (rows, encoded, s)
    } else {
        (Vec::new(), 0, 0.0)
    };
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
    });
    let mut rng = Mt19937::new(seed);
    let prompt = &req.prompt;
    let t_n = prompt.len();
    assert!(t_n >= 1, "empty prompt");
    let pbase = SampleParams {
        temp: req.sampling.temp,
        top_k: req.sampling.top_k,
        top_p: req.sampling.top_p,
        min_p: req.sampling.min_p,
        repeat: req.sampling.repeat,
        freq: req.sampling.freq,
        present: req.sampling.present,
        n_hist: req.sampling.last_n.min(MAX_HIST as u32),
        ..SampleParams::bench()
    };
    let emb_of = |id: u32| -> Vec<f32> { w.token_embd.dequant_rows(&w.model, id as u64, 1) };
    let mut ctx: Vec<u32> = Vec::with_capacity(t_n + req.max_tokens);
    ctx.extend_from_slice(prompt);

    // Reuse the saved state when the new prompt starts with the cached sequence (the cached state
    // must end before the last prompt token, which the first decode step still processes).
    let pre = t_n - 1;
    let mut cache_n = 0usize;
    let mut restored = false;
    if let Some(i) = prefix.best(prompt, pre, &req.images) {
        let (tokens, snap) = prefix.entry(i);
        cache_n = tokens.len();
        dec.restore(snap).map_err(failure)?;
        restored = true;
    }
    if !restored {
        dec.reset().map_err(failure)?;
    }
    LIVE_PREFILL_START.store(cache_n as u64, Ordering::Relaxed);
    LIVE_PREFILL_POS.store(cache_n as u64, Ordering::Relaxed);

    // Prompt pass: prefill the remaining prompt tokens before the last in chunks, then one step
    // for the last prompt token (whose sample is the first generated token).
    let t_pre = Instant::now();
    let mut done = cache_n;
    let mut pos = cache_n as u32;
    let cp = req.prefix_checkpoint.min(pre);
    while done < pre {
        if cancel.load(Ordering::Relaxed) {
            return Ok(GenStats::default());
        }
        let chunk = dec.prefill_chunk().map_err(failure)? as usize;
        let n = if done < cp {
            (pre - done).min(chunk).min(cp - done)
        } else {
            (pre - done).min(chunk)
        };
        let mut embs = Vec::with_capacity(n * E as usize);
        media::embed(w, prompt, &req.images, &image_rows, done, n, &mut embs);
        dec.prefill(&embs, pos).map_err(failure)?;
        done += n;
        pos += n as u32;
        LIVE_PREFILL_POS.store(done as u64, Ordering::Relaxed);
        if cp > 0 && cp < pre && done == cp && !prefix.has(&prompt[..cp], &req.images) {
            // Checkpoint the stable system+tools prefix: after compaction (or in another
            // session with the same prefix) only the summary and kept tail are prefilled.
            let snap = dec.snapshot(done as u32).map_err(failure)?;
            prefix.insert(prompt[..cp].to_vec(), &req.images, snap);
        }
    }
    LIVE_PREFILL_POS.store(t_n as u64, Ordering::Relaxed);
    let mut prompt_s = t_pre.elapsed().as_secs_f64();
    let mut predicted_s = 0.0;
    let mut generated = 0usize;
    let mut eog_hit = false;
    let mut first_s = 0.0;
    let mut tok_cur = prompt[t_n - 1];
    loop {
        if generated >= req.max_tokens || cancel.load(Ordering::Relaxed) {
            break;
        }
        let t_step = Instant::now();
        let emb = if generated == 0 {
            let mut v = Vec::with_capacity(E as usize);
            media::embed(w, prompt, &req.images, &image_rows, t_n - 1, 1, &mut v);
            v
        } else {
            emb_of(tok_cur)
        };
        let sp = with_hist(pbase, rng.uniform(), &ctx);
        let (out, _) = dec.step(tok_cur, pos, &emb, &sp).map_err(failure)?;
        let dt = t_step.elapsed().as_secs_f64();
        if generated == 0 {
            prompt_s += dt;
        } else {
            predicted_s += dt;
        }
        let next_tok = out.token;
        generated += 1;
        ctx.push(next_tok);
        pos += 1;
        if generated == 1 {
            first_s = t_req.elapsed().as_secs_f64();
        }
        let hit_eog = eog.contains(&next_tok);
        if !hit_eog && !sink.tokens(&[next_tok]) {
            if generated == 1 && !cancel.load(Ordering::Relaxed) {
                save_prompt_boundary(dec, prefix, &ctx, pos, &req.images)?;
            }
            break;
        }
        if generated == 1 && !cancel.load(Ordering::Relaxed) {
            // Keep the state at the prompt boundary: the next request re-renders the assistant
            // answer (without replayed reasoning), so the conversation up to this prompt is the
            // reusable prefix. The end-of-generation state is not kept: it grows with the output
            // and is almost never an exact prefix of the next rendered prompt.
            save_prompt_boundary(dec, prefix, &ctx, pos, &req.images)?;
        }
        if hit_eog {
            eog_hit = true;
            break;
        }
        tok_cur = next_tok;
    }
    let total_s = t_req.elapsed().as_secs_f64();
    Ok(GenStats {
        prompt_n: t_n - cache_n,
        cache_n,
        predicted_n: generated,
        prompt_s,
        predicted_s,
        eog: eog_hit,
        load_s,
        first_s,
        total_s,
        image_n: req.images.len(),
        image_encoded,
        image_s,
        ..Default::default()
    })
}
