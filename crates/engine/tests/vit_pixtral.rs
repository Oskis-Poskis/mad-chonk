//! The Pixtral vision tower (Mistral 5 Nano) on the GPU against the fp32 reference and, when
//! `VIT_PIXTRAL_ORACLE` names a dump from llama.cpp's `llama-mtmd-debug -p encode`, against that.
//! `cargo test -p engine --release --test vit_pixtral -- --ignored --nocapture --test-threads=1`

use engine::pixtral::{Home, Pixtral};
use gpu::Gpu;
use reference::dump::diff;
use reference::ops::Act;
use reference::vit::pixtral::PixtralVit;
use std::path::PathBuf;
use std::time::Instant;
use vision::Grid;
use vision::prep::Pixels;

fn mmproj() -> Option<gguf::Model> {
    let p = std::env::var_os("NANO_MMPROJ")
        .map(PathBuf::from)
        .or_else(|| {
            let p = PathBuf::from("/home/samsepi0l/models/NemoChonk-Nano-GGUF/mmproj-F16.gguf");
            p.is_file().then_some(p)
        })?;
    gguf::Model::open(p).ok()
}

/// The `cb` input of llama-mtmd-debug's encode pass: raw f32 checkerboard [y][x][rgb], no normalization.
fn raw_cb(size: usize) -> Pixels {
    let mut data = vec![0f32; size * size * 3];
    for y in 0..size {
        for x in 0..size {
            let v = if (x + y) % 2 == 1 { 0.0 } else { 1.0 };
            let o = (y * size + x) * 3;
            data[o] = v;
            data[o + 1] = v;
            data[o + 2] = v;
        }
    }
    Pixels {
        grid: Grid {
            nx: (size / 28) as u32,
            ny: (size / 28) as u32,
        },
        w: size,
        h: size,
        data,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&p, &q)| p as f64 * q as f64)
            .sum::<f64>()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn oracle_dump(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap();
    let ntok = i32::from_le_bytes(b[0..4].try_into().unwrap());
    let nemb = i32::from_le_bytes(b[4..8].try_into().unwrap());
    let v: Vec<f32> = b[8..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(v.len(), ntok as usize * nemb as usize);
    v
}

#[test]
#[ignore = "model"]
fn reference_vs_llama_oracle() {
    let Some(m) = mmproj() else {
        return eprintln!("Pixtral mmproj absent, skipped");
    };
    let Some(path) = std::env::var_os("VIT_PIXTRAL_ORACLE") else {
        return eprintln!("VIT_PIXTRAL_ORACLE unset, skipped");
    };
    let size: usize = std::env::var("VIT_PIXTRAL_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(56);
    let px = raw_cb(size);
    let want = oracle_dump(&path.to_string_lossy());
    let got = PixtralVit::new(&m, Act::F32).unwrap().forward(&px);
    let d = diff(&got, &want);
    let cos = cosine(&got, &want);
    println!("reference vs llama.cpp: {d} cosine {cos:.7}");
    assert!(d.rel_l2 < 2e-3, "{d}");
}

#[test]
#[ignore = "GPU"]
fn gpu_vs_reference_and_oracle() {
    let Some(m) = mmproj() else {
        return eprintln!("Pixtral mmproj absent, skipped");
    };
    let gpu = Gpu::new().unwrap();
    let size: usize = std::env::var("VIT_PIXTRAL_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(56);
    let px = raw_cb(size);
    let want = PixtralVit::new(&m, Act::F32).unwrap().forward(&px);
    let mut tower = Pixtral::new(&gpu, &m, 2116, Home::Stream).unwrap();
    let (wb, sb) = tower.device_bytes();
    println!(
        "loaded: weights {:.1} MiB on card, scratch {:.1} MiB, host tiles {:.1} MiB, inexact {:?}",
        wb as f64 / 1048576.0,
        sb as f64 / 1048576.0,
        tower.weight_bytes() as f64 / 1048576.0,
        tower.inexact
    );
    let t0 = Instant::now();
    let (got, _) = tower.encode(&gpu, &px, false).unwrap();
    println!("first encode {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    assert!(got.iter().all(|v| v.is_finite()), "non-finite embeddings");
    let d = diff(&got, &want);
    let cos = cosine(&got, &want);
    println!("GPU vs fp32 reference: {d} cosine {cos:.7}");
    assert!(cos > 0.9999 && d.rel_l2 < 1e-2, "{d} cosine {cos}");
    if let Some(path) = std::env::var_os("VIT_PIXTRAL_ORACLE") {
        let want = oracle_dump(&path.to_string_lossy());
        let d = diff(&got, &want);
        let cos = cosine(&got, &want);
        println!("GPU vs llama.cpp: {d} cosine {cos:.7}");
    }
    if std::env::var_os("VIT_PROFILE").is_some() {
        let (_, t) = tower.encode(&gpu, &px, true).unwrap();
        let t = t.unwrap();
        println!("profile: {:.1} ms of GPU time", t.total_us / 1e3);
        for (label, us, count) in t.by_label() {
            println!("  {label:<16} {:>8.2} ms  {count:>4} x", us / 1e3);
        }
    }
    tower.destroy(&gpu);
}
