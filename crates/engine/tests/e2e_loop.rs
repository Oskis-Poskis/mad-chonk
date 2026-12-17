//! End to end of the looped adapter (alesha-v3): the GPU decode step runs the core layers T = 3
//! times per token; the CPU oracle (`reference`, Act::F32, F16 KV like the GPU cache) runs with the
//! same adapter, teacher-forced on the GPU's tokens, and every generated step is compared: argmax,
//! KL(p_cpu ‖ p_gpu), logits rel-L2 — as in `e2e`. The prompt is fed one token at a time through
//! the same decode step.
//!
//! Plus the bypass: the looped decoder at T = 1 must equal the stock decoder bit for bit.
//!
//! `cargo test -p engine --release --test e2e_loop -- --ignored --nocapture`
//! (E2E_LOOP_N = generated tokens, 64; LOOP_ADAPTER = the adapter GGUF)

use engine::decode::Decoder;
use engine::sample::{N_VOCAB, SampleParams};
use engine::weights::load;
use gpu::Gpu;
use model::looped::LoopAdapter;
use reference::{Logits, Opts, Reference, State, Trace, ops::Act};
use std::time::Instant;

/// Largest oracle margin (logit units) at which a different greedy pick counts as a near-tie (as e2e).
const TIE: f32 = 0.5;
const CTX: u32 = 65536;
const PASSES: usize = 3;

const ORACLE: Opts = Opts {
    act: Act::F32,
    kv_f16: true,
};

fn adapter_path() -> String {
    std::env::var("LOOP_ADAPTER").unwrap_or_else(|_| {
        let home = std::env::var("HOME").expect("HOME");
        format!("{home}/models/Looped-Qwen4-35B-A3B/loop-adapter.gguf")
    })
}

fn chat(t: &template::ChatTemplate, user: &str) -> String {
    let msgs = serde_json::json!([{"role": "user", "content": user}]);
    t.render(
        &template::normalize_messages(&msgs),
        None,
        Some(template::Effort::High),
        true,
    )
    .unwrap()
}

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|e| e / s).collect()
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

/// Feeds `ids` one token at a time through the decode step, then generates `n_gen` greedy tokens;
/// returns the generated tokens and their logits. The PLE rows come from the sequence as in `e2e`.
fn generate(dec: &mut Decoder, w: &model::Weights, ids: &[u32], n_gen: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let np = ids.len();
    let mut seq = ids.to_vec();
    let mut gl: Vec<Vec<f32>> = Vec::new();
    let rows = model::ple::rows_for_sequence(&w.cfg, ids);
    let mut pos = 0usize;
    while gl.len() < n_gen {
        let cur = seq[pos];
        let row = if pos < np {
            rows[pos]
        } else {
            model::ple::rows(
                &w.cfg,
                cur,
                [Some(seq[pos - 1]), pos.checked_sub(2).map(|i| seq[i])],
            )
        };
        let ple = model::ple::embedding(w, &row);
        let (o, _) = dec.step(cur, pos as u32, &ple, &SampleParams::greedy()).unwrap();
        if pos + 1 >= np {
            gl.push(dec.logits().unwrap());
            seq.push(o.token);
        }
        pos += 1;
    }
    (seq[np..].to_vec(), gl)
}

fn setup() -> (model::Weights, tokenizer::Tokenizer, template::ChatTemplate) {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    (w, tok, tpl)
}

/// The looped decode (T = 3) against the looped oracle, as `e2e::greedy_vs_reference`.
#[test]
#[ignore = "needs the GPU"]
fn looped_vs_reference() {
    let n_gen: usize = std::env::var("E2E_LOOP_N").map_or(64, |s| s.parse().unwrap());
    let (w, tok, tpl) = setup();
    let ap = adapter_path();
    let am = gguf::Model::open(&ap).unwrap();
    let adapter = LoopAdapter::load(&am, PASSES, 40).unwrap();
    // the engine reads the adapter from the environment at decoder build time
    unsafe {
        std::env::set_var("AMD_ENGINE_LOOP", &ap);
        std::env::set_var("AMD_ENGINE_LOOP_PASSES", PASSES.to_string());
    }
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    assert_eq!(dec.loop_passes(), PASSES);
    let (nd, nb) = dec.launches();
    println!("looped decode step: {nd} dispatches, {nb} barriers");
    let r = Reference::with_loop(&w, ORACLE, adapter);
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        (
            "code",
            tok.encode(
                "use std::collections::HashMap;\n\n/// LRU cache with a fixed capacity.\npub struct Lru<K, V> {\n",
                true,
            ),
        ),
        ("reason", tok.encode(&chat(&tpl, &gguf::locate::prompt("reason.txt")), true)),
    ];
    let mut bad = 0;
    for (name, ids) in &prompts {
        let np = ids.len();
        dec.reset().unwrap();
        let t0 = Instant::now();
        let (gen_toks, gl) = generate(&mut dec, &w, ids, n_gen);
        let t_gpu = t0.elapsed().as_secs_f64();
        let text = String::from_utf8_lossy(&tok.decode(&gen_toks)).into_owned();
        // oracle, teacher-forced on the GPU's tokens
        let t1 = Instant::now();
        let mut st = State::new(&w);
        for ch in ids[..np - 1].chunks(512) {
            r.forward(&mut st, ch, Logits::None, &mut Trace::off());
        }
        let mut seq = ids.to_vec();
        seq.extend_from_slice(&gen_toks[..n_gen - 1]);
        let out = r.forward(
            &mut st,
            &seq[np - 1..np + n_gen - 1],
            Logits::All,
            &mut Trace::off(),
        );
        let t_cpu = t1.elapsed().as_secs_f64();
        let nv = N_VOCAB as usize;
        let (mut same, mut ties, mut bad_c) = (0, 0, 0);
        let (mut wkl, mut wl2) = (0f64, 0f64);
        for (i, lg) in gl.iter().enumerate() {
            let lc = &out.logits[i * nv..(i + 1) * nv];
            wkl = wkl.max(kl(&softmax(lc), &softmax(lg)));
            wl2 = wl2.max(rel_l2(lg, lc));
            let gt = seq[np + i] as usize;
            let ct = argmax(lc);
            if ct == gt {
                same += 1;
            } else {
                let m = lc[ct] - lc[gt];
                println!("  {name} step {i}: GPU {gt}, oracle {ct}, oracle margin {m:.4}");
                if m <= TIE {
                    ties += 1
                } else {
                    bad_c += 1
                }
            }
        }
        println!(
            "{name}: {np} prompt tokens, {n_gen} generated at T={PASSES}: argmax equal {same}, near-ties {ties}, \
             wrong {bad_c}; worst KL {wkl:.1e}, logits rel-L2 worst {wl2:.1e}; GPU {t_gpu:.1} s, oracle {t_cpu:.0} s"
        );
        println!("  text: {:?}", text.chars().take(300).collect::<String>());
        bad += bad_c;
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// The bypass: the looped decoder at T = 1 runs the bit-identical stock path; its logits must equal
/// the stock decoder's (no adapter) exactly, token for token.
#[test]
#[ignore = "needs the GPU"]
fn t1_bypass_equals_stock() {
    let n_gen: usize = std::env::var("E2E_LOOP_N").map_or(32, |s| s.parse().unwrap());
    let (w, tok, tpl) = setup();
    let ap = adapter_path();
    let ids = tok.encode(&chat(&tpl, &gguf::locate::prompt("copy.txt")), true);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    // stock: no adapter in the environment
    unsafe {
        std::env::remove_var("AMD_ENGINE_LOOP");
        std::env::remove_var("AMD_ENGINE_LOOP_PASSES");
    }
    let mut stock = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    assert_eq!(stock.loop_passes(), 1);
    stock.reset().unwrap();
    let (sgen, sgl) = generate(&mut stock, &w, &ids, n_gen);
    stock.destroy();
    // looped at T = 1
    unsafe {
        std::env::set_var("AMD_ENGINE_LOOP", &ap);
        std::env::set_var("AMD_ENGINE_LOOP_PASSES", PASSES.to_string());
    }
    let mut lp = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    assert_eq!(lp.loop_passes(), PASSES);
    lp.set_loop_passes(1);
    lp.reset().unwrap();
    let (lgen, lgl) = generate(&mut lp, &w, &ids, n_gen);
    lp.destroy();
    dw.free(&g);
    assert_eq!(sgen, lgen, "the generated tokens differ");
    assert_eq!(sgl.len(), lgl.len());
    let mut worst = 0f32;
    for (i, (a, b)) in sgl.iter().zip(&lgl).enumerate() {
        assert_eq!(a.len(), b.len());
        for (j, (x, y)) in a.iter().zip(b).enumerate() {
            let d = (x - y).abs();
            if d > worst {
                worst = d;
                println!("  step {i} dim {j}: stock {x}, T=1 {y}");
            }
        }
    }
    println!(
        "T=1 bypass: {} prompt tokens, {n_gen} generated: tokens equal, logits bit-identical (max |Δ| {worst:e})",
        ids.len()
    );
    assert_eq!(worst, 0.0, "the T=1 logits differ from stock");
}