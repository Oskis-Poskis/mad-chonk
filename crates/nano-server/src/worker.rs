//! The GPU worker thread of the Nano server: loads the trunk on the first request, serves jobs one
//! at a time on one `NanoDecoder` (reset, chunked prefill, decode steps), unloads after `idle` or
//! when the job channel closes.

use engine::nano::{NanoDecoder, NanoKv, NanoSnapshot, load_weights_kv};
use engine::sample::{MAX_HIST, Mt19937, SampleParams};
use gpu::Gpu;
use model::nano::NanoWeights;
use server::worker::{Failure, GenRequest, GenStats, Job, Sink};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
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
}

fn failure(e: gpu::Error) -> Failure {
    match e {
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
        e => Failure::Internal(e.to_string()),
    }
}

fn recv_wait(rx: &Receiver<Job>, idle: Option<Duration>) -> Option<Job> {
    match idle {
        Some(d) => match rx.recv_timeout(d) {
            Ok(j) => Some(j),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => None,
        },
        None => rx.recv().ok(),
    }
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
    let mut dec = NanoDecoder::new_kv(&g, &dw, &w.cfg, opt.ctx, false, opt.kv).map_err(failure)?;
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
            w,
            tok,
            &mut dec,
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
    dec.destroy();
    dw.free(&g);
    result
}

struct PrefixCache {
    /// Tokens whose processing produced the state in `snap` (positions `0..tokens.len()`).
    tokens: Vec<u32>,
    snap: NanoSnapshot,
    /// Last use tick (least recently used entries are evicted first).
    used: u64,
}

const PREFIX_CACHE_MAX_ENTRIES: usize = 8;
const PREFIX_CACHE_MAX_BYTES: usize = 1 << 30;

#[derive(Default)]
struct PrefixCaches {
    entries: Vec<PrefixCache>,
    clock: u64,
}

impl PrefixCaches {
    fn new() -> PrefixCaches {
        PrefixCaches::default()
    }

    /// Longest cached token sequence that is a prefix of `prompt` and fits before its last token.
    fn best(&mut self, prompt: &[u32], pre: usize) -> Option<usize> {
        let i = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tokens.len() <= pre && prompt.starts_with(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;
        self.clock += 1;
        self.entries[i].used = self.clock;
        Some(i)
    }

    fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snap.data_len()).sum()
    }

    fn insert(&mut self, tokens: Vec<u32>, snap: NanoSnapshot) {
        if tokens.is_empty() {
            return;
        }
        self.entries.retain(|e| e.tokens != tokens);
        self.clock += 1;
        self.entries.push(PrefixCache {
            tokens,
            snap,
            used: self.clock,
        });
        while self.entries.len() > 1
            && (self.entries.len() > PREFIX_CACHE_MAX_ENTRIES
                || self.bytes() > PREFIX_CACHE_MAX_BYTES)
        {
            let i = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.used)
                .map(|(i, _)| i)
                .unwrap();
            self.entries.remove(i);
        }
    }
}

fn with_hist(mut p: SampleParams, rnd: f64, seq: &[u32]) -> SampleParams {
    p.rnd = rnd;
    let want = if p.penalties_on() {
        p.n_hist as usize
    } else {
        0
    };
    let n = want.min(seq.len());
    for (h, &t) in p.hist.iter_mut().zip(&seq[seq.len() - n..]) {
        *h = t;
    }
    p.n_hist = n as u32;
    p
}

#[allow(clippy::too_many_arguments)]
fn generate(
    w: &NanoWeights,
    _tok: &Tokenizer,
    dec: &mut NanoDecoder<'_>,
    eog: &[u32],
    req: &GenRequest,
    cancel: &AtomicBool,
    sink: &mut dyn Sink,
    prefix: &mut PrefixCaches,
    load_s: f64,
) -> Result<GenStats, Failure> {
    let t_req = Instant::now();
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
    if let Some(i) = prefix.best(prompt, pre) {
        let pc = &prefix.entries[i];
        dec.restore(&pc.snap).map_err(failure)?;
        cache_n = pc.tokens.len();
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
    while done < pre {
        if cancel.load(Ordering::Relaxed) {
            return Ok(GenStats::default());
        }
        let chunk = dec.prefill_chunk().map_err(failure)? as usize;
        let n = (pre - done).min(chunk);
        let embs: Vec<f32> = prompt[done..done + n]
            .iter()
            .flat_map(|&t| emb_of(t))
            .collect();
        dec.prefill(&embs, pos).map_err(failure)?;
        done += n;
        pos += n as u32;
        LIVE_PREFILL_POS.store(done as u64, Ordering::Relaxed);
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
        let emb = emb_of(tok_cur);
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
        if eog.contains(&next_tok) {
            eog_hit = true;
            break;
        }
        if !sink.tokens(&[next_tok]) {
            break;
        }
        tok_cur = next_tok;
    }
    // Save the sequence state (tokens processed into the decoder are ctx[..pos]) for the next
    // request's prefix reuse.
    if pos > 0 {
        let snap = dec.snapshot(pos).map_err(failure)?;
        prefix.insert(ctx[..pos as usize].to_vec(), snap);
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
        ..Default::default()
    })
}
