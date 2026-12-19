//! End to end for the Nano prefill (N3): prompt tokens go through `NanoDecoder::prefill` (f16 GEMMs,
//! grouped expert GEMMs, batched elementwise kernels, batched GDN/attention kernels) and the last
//! token's logits plus the continuation (greedy decode steps on the prefilled state) are compared
//! with the CPU oracle (`reference::nano`, Act::F32, F16 KV). Single-f16 GEMM differs from the f32
//! reference, so the gate is KL / argmax, not bit equality.
//!
//! Env: `NANO_MODEL` (the trunk GGUF; skipped when absent), `NANO_HOST_LAYERS` (16).
//!
//! `cargo test -p engine --release --test nano_prefill -- --ignored --nocapture`

use engine::nano::{NanoDecoder, PF_CHUNK};
use engine::sample::SampleParams;
use engine::weights::load_experts;
use gpu::Gpu;
use model::nano::NanoWeights;
use reference::Trace;
use reference::nano::{NanoLogits, NanoOpts, NanoReference, NanoState};
use reference::ops::Act;

const V: usize = 262144;
const CTX: u32 = 4096;
const TOL_KL: f64 = 0.05;

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}
fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| a * (a / b.max(1e-300)).ln())
        .sum()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n).sqrt()
}
fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for i in 1..v.len() {
        if v[i] > v[m] {
            m = i;
        }
    }
    m
}

fn embs(w: &NanoWeights, ids: &[u32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&t| w.token_embd.dequant_rows(&w.model, t as u64, 1))
        .collect()
}

struct Ctx {
    g: &'static Gpu,
    w: NanoWeights,
    dw: engine::weights::DeviceWeights,
    dec: NanoDecoder<'static>,
}

fn open(mp: &std::ffi::OsStr) -> Ctx {
    let w = NanoWeights::open(mp).expect("open Nano");
    let g: &'static Gpu = Box::leak(Box::new(Gpu::new().unwrap()));
    let host_layers: usize = std::env::var("NANO_HOST_LAYERS").map_or(16, |s| s.parse().unwrap());
    let (dw, report) = load_experts(g, &w.model, 256 << 20, host_layers).unwrap();
    println!(
        "weights: {:.1} GiB device, {:.1} GiB host experts, {:.1} s",
        gpu::gib(report.device_bytes),
        gpu::gib(report.host_bytes),
        report.upload_s
    );
    let dec = NanoDecoder::new(g, &dw, &w.cfg, CTX, false).unwrap();
    Ctx { g, w, dw, dec }
}

#[test]
#[ignore = "needs the GPU"]
fn prefill_vs_reference() {
    let Some(mp) = std::env::var_os("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let mut c = open(&mp);
    let tok = tokenizer::Tokenizer::from_gguf(&c.w.model).expect("tokenizer");
    let prompt = "The quick brown fox jumps over the lazy dog. 1234567 it's 2026!";
    let ids = tok.encode(prompt, true);
    let n = ids.len();
    println!("prompt: {n} tokens: {ids:?}");
    assert!(n < PF_CHUNK as usize, "test prompt must fit one chunk");

    c.dec.prefill(&embs(&c.w, &ids), 0).unwrap();
    let gl = c.dec.logits().to_vec();

    let r = NanoReference::new(
        &c.w,
        NanoOpts {
            act: Act::F32,
            kv_f16: true,
        },
    );
    let mut st = NanoState::new(&c.w);
    let out = r.forward(&mut st, &ids, NanoLogits::Last, &mut Trace::off());
    let lc = &out.logits[..V];
    let k = kl(&softmax(lc), &softmax(&gl));
    let l2 = rel_l2(&gl, lc);
    let (ct, gt) = (argmax(lc), argmax(&gl));
    println!(
        "prefill logits: GPU {gt}, oracle {ct}, argmax equal {}, KL {k:.2e}, rel-L2 {l2:.2e}",
        ct == gt
    );
    assert_eq!(ct, gt, "prefill argmax mismatch");
    assert!(k < TOL_KL, "prefill KL {k}");

    // continuation: 4 greedy decode steps on the prefilled state vs the oracle stepping along
    let mut tok_g = gt as u32;
    let mut hist = ids.clone();
    for step in 0..4 {
        let pos = (n + step) as u32;
        let emb = c.w.token_embd.dequant_rows(&c.w.model, tok_g as u64, 1);
        let (o, _) = c
            .dec
            .step(tok_g, pos, &emb, &SampleParams::greedy())
            .unwrap();
        let gl = c.dec.logits().to_vec();
        hist.push(tok_g);
        let oo = r.forward(&mut st, &[tok_g], NanoLogits::Last, &mut Trace::off());
        let lc = &oo.logits[..V];
        let k = kl(&softmax(lc), &softmax(&gl));
        let (ct, gt) = (argmax(lc), argmax(&gl));
        println!(
            "step {step}: token {tok_g} -> GPU {} oracle {} argmax equal {}, KL {k:.2e}",
            o.token,
            ct,
            ct == gt
        );
        assert_eq!(ct, gt, "continuation argmax mismatch at step {step}");
        assert!(k < TOL_KL, "continuation KL {k}");
        assert_eq!(o.token as usize, ct);
        tok_g = o.token;
    }
    let _ = hist;
    c.dw.free(c.g);
}

#[test]
#[ignore = "needs the GPU"]
fn prefill_two_chunks_vs_reference() {
    let Some(mp) = std::env::var_os("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let mut c = open(&mp);
    let tok = tokenizer::Tokenizer::from_gguf(&c.w.model).expect("tokenizer");
    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(103);
    let ids = tok.encode(&prompt, true);
    let n = ids.len();
    println!(
        "prompt: {n} tokens ({} chunks)",
        n.div_ceil(PF_CHUNK as usize)
    );
    assert!(n > PF_CHUNK as usize && n <= 2 * PF_CHUNK as usize);

    c.dec.prefill(&embs(&c.w, &ids), 0).unwrap();
    let gl = c.dec.logits().to_vec();

    let r = NanoReference::new(
        &c.w,
        NanoOpts {
            act: Act::F32,
            kv_f16: true,
        },
    );
    let out = r.forward(
        &mut NanoState::new(&c.w),
        &ids,
        NanoLogits::Last,
        &mut Trace::off(),
    );
    let lc = &out.logits[..V];
    let k = kl(&softmax(lc), &softmax(&gl));
    let l2 = rel_l2(&gl, lc);
    let (ct, gt) = (argmax(lc), argmax(&gl));
    println!(
        "two-chunk prefill: GPU {gt}, oracle {ct}, argmax equal {}, KL {k:.2e}, rel-L2 {l2:.2e}",
        ct == gt
    );
    assert_eq!(ct, gt, "two-chunk prefill argmax mismatch");
    assert!(k < TOL_KL, "two-chunk prefill KL {k}");
    c.dw.free(c.g);
}

#[test]
#[ignore = "needs the GPU"]
fn prefill_snapshot_restore() {
    let Some(mp) = std::env::var_os("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let mut c = open(&mp);
    let tok = tokenizer::Tokenizer::from_gguf(&c.w.model).expect("tokenizer");
    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(120);
    let ids = tok.encode(&prompt, true);
    let split = 600.min(ids.len() / 2);
    assert!(ids.len() > split + 200);

    c.dec.prefill(&embs(&c.w, &ids[..split]), 0).unwrap();
    let snap = c.dec.snapshot(split as u32).unwrap();
    assert_eq!(snap.len(), split as u32);

    // Reference continuation from the live state.
    c.dec
        .prefill(&embs(&c.w, &ids[split..]), split as u32)
        .unwrap();
    let want = c.dec.logits().to_vec();

    // Restore from the host snapshot and prefill the same suffix.
    c.dec.restore(&snap).unwrap();
    c.dec
        .prefill(&embs(&c.w, &ids[split..]), split as u32)
        .unwrap();
    let got = c.dec.logits().to_vec();
    let max_diff = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!(
        "snapshot restore: len {split}, {} tokens snapshot, max logit diff {max_diff:.2e}",
        snap.data_len()
    );
    assert_eq!(argmax(&want), argmax(&got), "argmax after restore");
    assert!(max_diff < 1e-3, "max logit diff {max_diff}");
    c.dw.free(c.g);
}
