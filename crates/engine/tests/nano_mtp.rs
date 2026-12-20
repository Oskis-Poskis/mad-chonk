//! End to end for the Nano MTP head (N3): `NanoMtpDecoder` (block 40 of the separate MTP GGUF) against
//! `reference::nano::forward_mtp` on the trunk's final hidden rows, catch-up pairing (token k is fed
//! the target hidden of position k-1, zeros at k=0). Logits KL / argmax and the `h_nextn` hidden rows
//! are compared per position.
//!
//! Env: `NANO_MODEL` (trunk GGUF), `NANO_MTP` (MTP GGUF), `NANO_HOST_LAYERS` (16).
//!
//! `cargo test -p engine --release --test nano_mtp -- --ignored --nocapture`

use engine::nano::{E, NanoMtpDecoder, load_mtp, load_weights};
use engine::sample::SampleParams;
use gpu::Gpu;
use model::nano::{NanoMtp, NanoWeights};
use reference::Trace;
use reference::nano::{NanoLogits, NanoMtpState, NanoOpts, NanoReference, NanoState};
use reference::ops::Act;

const V: usize = 262144;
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

#[test]
#[ignore = "needs the GPU"]
fn mtp_matches_reference() {
    let Some(mp) = std::env::var_os("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let Some(mtp_path) = std::env::var_os("NANO_MTP") else {
        eprintln!("skip: set NANO_MTP");
        return;
    };
    let w = NanoWeights::open(&mp).expect("open Nano");
    let (mmd, mcfg, mtp) = NanoMtp::open(&mtp_path).expect("open MTP");
    let ids: Vec<u32> = vec![1, 25415, 3223, 1044, 1413, 3351, 1327, 15327, 47938, 142486];

    // trunk oracle: final hidden rows (h_nextn) of the prompt
    let r = NanoReference::new(
        &w,
        NanoOpts {
            act: Act::F32,
            kv_f16: true,
        },
    );
    let out = r.forward(
        &mut NanoState::new(&w),
        &ids,
        NanoLogits::None,
        &mut Trace::off(),
    );
    let t_n = ids.len();
    let e = E as usize;
    let mut h_shift = vec![0f32; t_n * e];
    for t in 1..t_n {
        h_shift[t * e..(t + 1) * e].copy_from_slice(&out.h_nextn[(t - 1) * e..t * e]);
    }

    // MTP oracle on the same rows
    let mut mst = NanoMtpState {
        attn: Default::default(),
    };
    let mo = r.forward_mtp(
        &mtp,
        &mut mst,
        &mmd,
        &ids,
        &h_shift,
        NanoLogits::All,
        &mut Trace::off(),
    );

    // GPU MTP head
    let g = Gpu::new().unwrap();
    let host_layers: usize = std::env::var("NANO_HOST_LAYERS").map_or(16, |s| s.parse().unwrap());
    let (dw, report) = load_weights(&g, &w.model, &w.cfg, 4 << 30, host_layers, 4096).unwrap();
    println!(
        "trunk: {:.1} GiB device, {:.1} GiB host, {:.1} s",
        gpu::gib(report.device_bytes),
        gpu::gib(report.host_bytes),
        report.upload_s
    );
    let (mdw, mreport) = load_mtp(&g, &mmd, false, false, 128 << 20).expect("load MTP head");
    println!(
        "mtp: {:.1} GiB device, {:.1} GiB bar, {:.1} s",
        gpu::gib(mreport.device_bytes),
        gpu::gib(mreport.bar_bytes),
        mreport.upload_s
    );
    let mut dec = NanoMtpDecoder::new(&g, &mdw, 4096, mcfg.rms_eps).unwrap();
    let emb_view = model::View::whole(mmd.tensor("token_embd.weight").expect("mtp token_embd"));

    let (mut worst_kl, mut worst_h) = (0f64, 0f64);
    for t in 0..t_n {
        let emb = emb_view.dequant_rows(&mmd, ids[t] as u64, 1);
        let h = &h_shift[t * e..(t + 1) * e];
        let (o, _) = dec.step(&emb, h, &SampleParams::greedy()).unwrap();
        let gl = dec.logits().to_vec();
        let gh = dec.hidden().to_vec();
        let cl = &mo.logits[t * V..(t + 1) * V];
        let ch = &mo.h_nextn[t * e..(t + 1) * e];
        let k = kl(&softmax(cl), &softmax(&gl));
        let hd = rel_l2(&gh, ch);
        let (ct, gt) = (argmax(cl), argmax(&gl));
        worst_kl = worst_kl.max(k);
        worst_h = worst_h.max(hd);
        println!(
            "t {t:2}: token {:<7} GPU {gt:<7} oracle {ct:<7} argmax equal {}, KL {k:.2e}, hidden rel-L2 {hd:.2e}",
            o.token,
            ct == gt
        );
        assert_eq!(ct, gt, "MTP argmax mismatch at t {t}");
        assert!(k < TOL_KL, "MTP KL {k} at t {t}");
    }
    println!("MTP parity: worst KL {worst_kl:.2e}, worst hidden rel-L2 {worst_h:.2e}");
    mdw.free(&g);
    dw.free(&g);
}
