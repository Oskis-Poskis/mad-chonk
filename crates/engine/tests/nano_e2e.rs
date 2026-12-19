//! End to end for Mistral 5 Nano (N3): the full GPU decode step generates greedily; the CPU oracle
//! (`reference::nano`, Act::F32, F16 KV like the GPU cache) is run teacher-forced on the same tokens and
//! every step is compared: argmax, KL(p_cpu ‖ p_gpu), logits rel-L2. The 10-token prompt keeps the
//! indexer on its full-causal path (n_kv ≤ 2048), so selection is not part of the comparison.
//!
//! Env: `NANO_MODEL` (the trunk GGUF; skipped when absent), `NANO_GEN` (generated tokens, 16),
//! `NANO_HOST_LAYERS` (MoE layers whose experts stay in host memory, 16).
//!
//! `cargo test -p engine --release --test nano_e2e -- --ignored --nocapture`

use engine::nano::{NanoDecoder, load_weights};
use engine::sample::SampleParams;
use gpu::Gpu;
use model::nano::NanoWeights;
use reference::Trace;
use reference::nano::{NanoLogits, NanoOpts, NanoReference, NanoState};
use reference::ops::Act;

const V: usize = 262144;
const CTX: u32 = 4096;
/// Largest oracle margin (logit units) at which a different greedy pick counts as a near-tie.
const TIE: f32 = 0.5;
/// The parity prompt of the N2 tests (llama.cpp's CPU dump used the same tokens).
const IDS: [u32; 10] = [1, 25415, 3223, 1044, 1413, 3351, 1327, 15327, 47938, 142486];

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

#[test]
#[ignore = "needs the GPU"]
fn greedy_vs_reference() {
    let Some(mp) = std::env::var_os("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let n_gen: usize = std::env::var("NANO_GEN").map_or(16, |s| s.parse().unwrap());
    let host_layers: usize = std::env::var("NANO_HOST_LAYERS").map_or(16, |s| s.parse().unwrap());
    let w = NanoWeights::open(&mp).expect("open Nano");
    assert_eq!(w.cfg.n_layer, 40);

    let g = Gpu::new().unwrap();
    let (dw, report) = load_weights(&g, &w.model, &w.cfg, 256 << 20, host_layers, CTX).unwrap();
    println!(
        "weights: {:.1} GiB device, {:.1} GiB host experts, {:.1} s",
        gpu::gib(report.device_bytes),
        gpu::gib(report.host_bytes),
        report.upload_s
    );
    let mut dec = NanoDecoder::new(&g, &dw, &w.cfg, CTX, false).unwrap();

    // GPU: prompt + generated tokens, one decode step each (greedy)
    let np = IDS.len();
    let mut seq: Vec<u32> = IDS.to_vec();
    let mut gl: Vec<Vec<f32>> = Vec::new();
    for t in 0..np + n_gen - 1 {
        let emb = w.token_embd.dequant_rows(&w.model, seq[t] as u64, 1);
        let (o, _) = dec
            .step(seq[t], t as u32, &emb, &SampleParams::greedy())
            .unwrap();
        if t >= np - 1 {
            gl.push(dec.logits().to_vec());
            seq.push(o.token);
        }
    }

    // oracle, teacher-forced on the GPU's tokens
    let r = NanoReference::new(
        &w,
        NanoOpts {
            act: Act::F32,
            kv_f16: true,
        },
    );
    let out = r.forward(
        &mut NanoState::new(&w),
        &seq[..np + n_gen - 1],
        NanoLogits::All,
        &mut Trace::off(),
    );

    let (mut same, mut ties, mut bad) = (0, 0, 0);
    let (mut wkl, mut wl2) = (0f64, 0f64);
    for (i, lg) in gl.iter().enumerate() {
        let row = np - 1 + i;
        let lc = &out.logits[row * V..(row + 1) * V];
        wkl = wkl.max(kl(&softmax(lc), &softmax(lg)));
        wl2 = wl2.max(rel_l2(lg, lc));
        let gt = seq[np + i] as usize;
        let ct = argmax(lc);
        if ct == gt {
            same += 1;
        } else {
            let m = lc[ct] - lc[gt];
            println!("  step {i}: GPU {gt}, oracle {ct}, oracle margin {m:.4}");
            if m <= TIE { ties += 1 } else { bad += 1 }
        }
        println!(
            "step {i:2}: token {gt} argmax equal {}, KL {:.1e}, rel-L2 {:.1e}",
            ct == gt,
            kl(&softmax(lc), &softmax(lg)),
            rel_l2(lg, lc)
        );
    }
    println!(
        "nano e2e: {np} prompt tokens, {n_gen} generated: argmax equal {same}, near-ties {ties}, wrong {bad}; \
         worst KL {wkl:.1e}, worst logits rel-L2 {wl2:.1e}"
    );
    assert!(wkl < 0.05, "worst KL {wkl}");
    assert_eq!(bad, 0, "{bad} steps with a real argmax mismatch");
    dw.free(&g);
}

/// Selection path: a prompt longer than IDX_TOP (2048) makes the indexer pick the top-2048 tokens per
/// query instead of the full causal range; the GPU radix select must agree with the reference's
/// score sort (ties by index). The oracle computes only the last row's logits (NanoLogits::Last), so
/// the comparison is on the final generated token.
///
/// Env: `NANO_MODEL`, `NANO_LONG` (prompt tokens, 2100), `NANO_GEN` (generated tokens, 4).
#[test]
#[ignore = "needs the GPU"]
fn greedy_vs_reference_long() {
    let Some(mp) = std::env::var_os("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let n_prompt: usize = std::env::var("NANO_LONG").map_or(2100, |s| s.parse().unwrap());
    let n_gen: usize = std::env::var("NANO_GEN").map_or(4, |s| s.parse().unwrap());
    let host_layers: usize = std::env::var("NANO_HOST_LAYERS").map_or(16, |s| s.parse().unwrap());
    assert!(
        n_prompt > 2048,
        "NANO_LONG must exceed IDX_TOP to exercise selection"
    );
    let w = NanoWeights::open(&mp).expect("open Nano");

    let g = Gpu::new().unwrap();
    let (dw, _) = load_weights(&g, &w.model, &w.cfg, 256 << 20, host_layers, CTX).unwrap();
    let mut dec = NanoDecoder::new(&g, &dw, &w.cfg, 4096, false).unwrap();

    // deterministic prompt tokens (LCG), away from the special-token ids
    let mut seq: Vec<u32> = Vec::with_capacity(n_prompt + n_gen);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..n_prompt {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seq.push((s >> 33) as u32 % 260_000 + 100);
    }

    let mut gl: Vec<f32> = Vec::new();
    for t in 0..n_prompt + n_gen - 1 {
        let emb = w.token_embd.dequant_rows(&w.model, seq[t] as u64, 1);
        let (o, _) = dec
            .step(seq[t], t as u32, &emb, &SampleParams::greedy())
            .unwrap();
        if t == n_prompt + n_gen - 2 {
            gl = dec.logits().to_vec();
        }
        seq.push(o.token);
    }

    // Oracle: the first 2048 tokens in one call (n_kv = 2048 <= IDX_TOP, so every query takes the
    // full-causal path — identical to the GPU's incremental decode up to here), then the rest in a
    // second call: its first query has pos = 2048, n_kv = 2049 > IDX_TOP, so it takes the selection
    // path. A single batched call over the whole prompt would be wrong: its early queries see
    // n_kv = 2050 and their -inf future-token scores tie-break into the top 2048.
    let r = NanoReference::new(
        &w,
        NanoOpts {
            act: Act::F32,
            kv_f16: true,
        },
    );
    let mut st = NanoState::new(&w);
    let t_pre = 2048;
    let t_all = n_prompt + n_gen - 1;
    assert!(t_all > t_pre);
    r.forward(&mut st, &seq[..t_pre], NanoLogits::None, &mut Trace::off());
    let out = r.forward(
        &mut st,
        &seq[t_pre..t_all],
        NanoLogits::Last,
        &mut Trace::off(),
    );
    let lc = &out.logits[..V];
    let gt = *seq.last().unwrap() as usize;
    let ct = argmax(lc);
    let k = kl(&softmax(lc), &softmax(&gl));
    let l2 = rel_l2(&gl, lc);
    println!(
        "nano e2e long: {n_prompt} prompt tokens, {n_gen} generated: last token GPU {gt}, oracle {ct}, \
         KL {k:.1e}, rel-L2 {l2:.1e}"
    );
    assert!(k < 0.05, "worst KL {k}");
    assert_eq!(ct, gt, "argmax mismatch on the selection path");
    dw.free(&g);
}
