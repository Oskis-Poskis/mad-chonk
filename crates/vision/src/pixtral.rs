//! Pixtral (Mistral 5 Nano) preprocessing and geometry, as llama.cpp's `mtmd` does it
//! (`tools/mtmd/mtmd-image.cpp`: `mtmd_image_preprocessor_longest_edge`, `resize_bicubic_opencv`;
//! `tools/mtmd/mtmd-subcontext.cpp`: the raster patch positions; `tools/mtmd/mtmd-graph.cpp`: the
//! interleaved-frequency 2-D RoPE). All arithmetic mirrors the C++ types and order.

use crate::{Config, Grid};

/// Target size of a Pixtral image: the `longest_edge` pre-scale with Python-style half-to-even
/// `nearbyint`, then `calc_size_preserved_ratio` with `align = patch × merge`, `min_pixels` and
/// `max_pixels` from the token limits, and the logger-edge cap. Float arithmetic as in the C++.
pub fn target_size(
    w: u32,
    h: u32,
    align: u32,
    longest_edge: u32,
    min_tokens: u32,
    max_tokens: u32,
) -> (u32, u32) {
    assert!(
        w > 0 && h > 0 && align > 0 && longest_edge > 0,
        "image size"
    );
    let (mut sw, mut sh) = (w as i64, h as i64);
    let ratio = w.max(h) as f64 / longest_edge as f64;
    if ratio > 1.0 {
        let resize = |edge: i64| ((edge as f64 / ratio).round_ties_even() as i64).max(1);
        sw = resize(sw);
        sh = resize(sh);
    }
    let (width, height) = (sw as i32, sh as i32);
    let (wf, hf) = (width as f32, height as f32);
    let le = longest_edge.min(sw.max(sh) as u32) as f32;
    let scale = (le / wf).min(le / hf);
    let f = align as f32;
    let ceil_by = |x: f32| ((x / f).ceil() as i32) * align as i32;
    let floor_by = |x: f32| ((x / f).floor() as i32) * align as i32;
    let mut wb = ceil_by(wf * scale);
    let mut hb = ceil_by(hf * scale);
    let patch_area = align as i64 * align as i64;
    let min_px = min_tokens as i64 * patch_area;
    let max_px = max_tokens as i64 * patch_area;
    if max_px > 0 && hb as i64 * (wb as i64) > max_px {
        let beta = (hf * wf / max_px as f32).sqrt();
        hb = floor_by(hf / beta).max(align as i32);
        wb = floor_by(wf / beta).max(align as i32);
    } else if min_px > 0 && hb as i64 * (wb as i64) < min_px {
        let beta = (min_px as f32 / (hf * wf)).sqrt();
        hb = ceil_by(hf * beta);
        wb = ceil_by(wf * beta);
    }
    if max_px > 0 && (wb as i64) * (hb as i64) > max_px {
        let a = align as i64;
        if wb > hb {
            wb = ((max_px / hb as i64 / a) * a).max(a) as i32;
        } else {
            hb = ((max_px / wb as i64 / a) * a).max(a) as i32;
        }
    }
    (wb as u32, hb as u32)
}

/// One axis of OpenCV's float bicubic filter (`INTER_CUBIC`, `a = -0.75`): per output pixel four
/// source indices and f32 weights.
fn filter(in_n: usize, out_n: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    let scale = in_n as f64 / out_n as f64;
    (0..out_n)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let base = pos.floor() as i32;
            let x = pos - base as f32;
            let y = 1.0f32 - x;
            let mut idx = [0usize; 4];
            for (j, d) in idx.iter_mut().enumerate() {
                *d = (base + j as i32 - 1).clamp(0, in_n as i32 - 1) as usize;
            }
            let mut wt = [0f32; 4];
            wt[0] = A * x * y * y;
            wt[1] = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            wt[2] = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
            wt[3] = 1.0 - wt[0] - wt[1] - wt[2];
            (idx, wt)
        })
        .collect()
}

/// OpenCV bicubic resize and normalisation of an RGB8 image to an interleaved f32 `[y][x][c]`
/// buffer (no clipping; the accumulation order is llama.cpp's: 4×4 taps per pixel).
pub fn resize_normalize(
    cfg: &Config,
    rgb: &[u8],
    w: usize,
    h: usize,
    wo: usize,
    ho: usize,
) -> Vec<f32> {
    assert_eq!(rgb.len(), w * h * 3, "RGB8 buffer size");
    let mut out = vec![0f32; wo * ho * 3];
    if (w, h) == (wo, ho) {
        for (o, p) in out.chunks_exact_mut(3).zip(rgb.chunks_exact(3)) {
            for c in 0..3 {
                let v = p[c] as f32 / 255.0f32;
                o[c] = (v - cfg.mean[c]) / cfg.std[c];
            }
        }
        return out;
    }
    let cols = filter(w, wo);
    let rows = filter(h, ho);
    let mut at = 0usize;
    for row in &rows {
        for col in &cols {
            let mut acc = [0f32; 3];
            for j in 0..4 {
                for i in 0..4 {
                    let idx = (row.0[j] * w + col.0[i]) * 3;
                    let weight = col.1[i] * row.1[j];
                    for c in 0..3 {
                        acc[c] += rgb[idx + c] as f32 * weight;
                    }
                }
            }
            for c in 0..3 {
                let v = acc[c] / 255.0f32;
                out[at + c] = (v - cfg.mean[c]) / cfg.std[c];
            }
            at += 3;
        }
    }
    out
}

/// The Pixtral preprocessor: target size and OpenCV bicubic resize.
pub fn preprocess(
    cfg: &Config,
    rgb: &[u8],
    w: u32,
    h: u32,
    min_tokens: u32,
    max_tokens: u32,
) -> crate::prep::Pixels {
    let (wo, ho) = target_size(
        w,
        h,
        cfg.align() as u32,
        cfg.longest_edge as u32,
        min_tokens,
        max_tokens,
    );
    let data = resize_normalize(cfg, rgb, w as usize, h as usize, wo as usize, ho as usize);
    let align = cfg.align() as u32;
    crate::prep::Pixels {
        grid: Grid {
            nx: wo / align,
            ny: ho / align,
        },
        w: wo as usize,
        h: ho as usize,
        data,
    }
}

/// The two dimensional RoPE of one patch at raster position `(y, x)`: `head_dim / 2` `(cos, sin)`
/// pairs. Dims `0 .. head_dim/2` rotate adjacent pairs `(2j, 2j+1)` by `y · s^j` with `s = base^(-2 /
/// (head_dim/2))`; dims `head_dim/2 .. head_dim` rotate adjacent pairs by `x · base^(-2 / head_dim) ·
/// s^j` (ggml `build_rope_2d` with `interleave_freq = true`, `GGML_ROPE_TYPE_NORMAL`, f32 ladder).
pub fn rope_2d(y: usize, x: usize, head_dim: usize, base: f32) -> Vec<(f32, f32)> {
    assert!(head_dim.is_multiple_of(4), "head_dim {head_dim}");
    let half = head_dim / 2;
    let pairs = half / 2;
    let theta_scale = base.powf(-2.0f32 / half as f32);
    let freq_scale = base.powf(-2.0f32 / head_dim as f32);
    let mut out = Vec::with_capacity(head_dim / 2);
    let mut theta = y as f32;
    for _ in 0..pairs {
        out.push((theta.cos(), theta.sin()));
        theta *= theta_scale;
    }
    let mut theta = freq_scale * x as f32;
    for _ in 0..pairs {
        out.push((theta.cos(), theta.sin()));
        theta *= theta_scale;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config {
            arch: crate::Arch::Pixtral,
            patch: 14,
            merge: 2,
            width: 2048,
            ff: 6144,
            layers: 30,
            heads: 16,
            head_dim: 128,
            proj: 3072,
            pos_side: 0,
            eps: 1e-5,
            mean: [0.48145467, 0.4578275, 0.40821072],
            std: [0.26862955, 0.2613026, 0.2757771],
            rope_theta: 10000.0,
            longest_edge: 1540,
        }
    }

    #[test]
    fn sizes() {
        let a = 28;
        let t = |w, h| target_size(w, h, a, 1540, 0, 2116);
        assert_eq!(t(100, 100), (112, 112));
        // the effective max-pixel cap of 2116 tokens: 55 x 55 reaches 3025 > 2116
        assert_eq!(t(1540, 1540), (1288, 1288));
        assert_eq!(t(1920, 1080), (1540, 868));
        assert_eq!(t(10000, 5000), (1540, 784));
        assert_eq!(t(100, 60), (112, 84));
        assert_eq!(t(620, 1000), (644, 1008));
        assert_eq!(t(1, 1), (28, 28));
        assert_eq!(t(3000, 100), (1540, 56));
        assert_eq!(t(48, 4000), (28, 1540));
    }

    #[test]
    fn bicubic_checkerboard() {
        // 2 x 2 RGB checkerboard upscaled to 4 x 4: row 0 red values as mtmd's
        // resize_bicubic_opencv: raw v/255 before normalisation, and after normalisation.
        let rgb = [255u8, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0];
        let c = cfg();
        let out = resize_normalize(&c, &rgb, 2, 2, 4, 4);
        let raw = [1.2331849f32, 0.8311157, 0.16888428, -0.23318481];
        let norm = [2.7983902f32, 1.3016478, -1.1635741, -2.660316];
        for i in 0..4 {
            let v = out[i * 3];
            assert!((v - norm[i]).abs() < 1e-5, "{i}: {v} vs {}", norm[i]);
            let back = v * c.std[0] + c.mean[0];
            assert!((back - raw[i]).abs() < 1e-6, "{i}: {back} vs {}", raw[i]);
        }
    }

    #[test]
    fn rope() {
        let r = rope_2d(0, 0, 128, 10000.0);
        assert_eq!(r.len(), 64);
        assert!(r.iter().all(|&(c, s)| c == 1.0 && s == 0.0));
        let r = rope_2d(1, 0, 128, 10000.0);
        assert!((r[0].0 - 1f32.cos()).abs() < 1e-7);
        assert!(r[32..].iter().all(|&(c, s)| c == 1.0 && s == 0.0));
        let r = rope_2d(0, 1, 128, 10000.0);
        assert!(r[..32].iter().all(|&(c, s)| c == 1.0 && s == 0.0));
        let want = (10000f32.powf(-2.0 / 128.0)).cos();
        assert!((r[32].0 - want).abs() < 1e-7);
    }
}
