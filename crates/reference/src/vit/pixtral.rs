//! The Pixtral vision tower (Mistral 5 Nano) in plain fp32: the oracle of the GPU tower.
//!
//! Graph as llama.cpp's `tools/mtmd/models/pixtral.cpp`: raster patch embedding (F16 im2col × weights,
//! K = 3·14·14 in `[c][ky][kx]` order, no bias) → pre-RMSNorm → 30 blocks (RMSNorm gamma only, separate
//! q/k/v, interleaved-frequency 2-D RoPE on q/k, full attention, RMSNorm + gated SiLU FFN, both with
//! residuals) → merger RMSNorm × `mm.input_norm` → 2 × 2 patch merger (`channel·4 + ky·2 + kx`) →
//! `mm.patch_merger` → `mm.1` → tanh-GELU → `mm.2` → `[IMG_BREAK]` rows inserted between output rows.
//! The output is `[px·py + py - 1][proj]`.

use super::*;
use vision::pixtral::rope_2d;

pub struct PixtralVit<'m> {
    pub m: &'m Model,
    pub cfg: Config,
    pub act: Act,
}

fn gelu(x: f32) -> f32 {
    const A: f32 = 0.044715;
    const S: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (S * x * (1.0 + A * x * x)).tanh())
}

impl<'m> PixtralVit<'m> {
    pub fn new(m: &'m Model, act: Act) -> vision::Result<PixtralVit<'m>> {
        let cfg = Config::from_gguf(m)?;
        if !cfg.is_pixtral() {
            return Err(vision::Error("not a Pixtral mmproj".into()));
        }
        Ok(PixtralVit { m, cfg, act })
    }

    fn vec(&self, name: &str) -> Vec<f32> {
        let t = self
            .m
            .tensor(name)
            .unwrap_or_else(|| panic!("mmproj: missing {name}"));
        View::whole(t).dequant(self.m)
    }

    fn mm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let t = self
            .m
            .tensor(&format!("{name}.weight"))
            .unwrap_or_else(|| panic!("mmproj: missing {name}.weight"));
        ops::matmul(self.m, &View::whole(t), x, self.act)
    }

    fn rms(&self, x: &[f32], gamma: &[f32]) -> Vec<f32> {
        let d = self.cfg.width;
        let mut out = vec![0f32; x.len()];
        for (xr, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let y = ops::rms_norm(xr, Some(gamma), self.cfg.eps);
            o.copy_from_slice(&y);
        }
        out
    }

    /// Raster-order patch embedding: `[pw·ph][width]`.
    fn embed(&self, px: &Pixels) -> Vec<f32> {
        let c = &self.cfg;
        let p = c.patch;
        let (pw, ph) = (px.w / p, px.h / p);
        let n = pw * ph;
        let k = 3 * p * p;
        let t = self.m.tensor("v.patch_embd.weight").unwrap();
        let w = quant::dequantize_rows(self.m, t, 0, t.n_rows());
        // GGUF dims (14, 14, 3, 2048): memory order [out][ch][ky][kx]
        let mut out = vec![0f32; n * c.width];
        out.par_chunks_mut(c.width).enumerate().for_each(|(t, o)| {
            let (py, pxx) = (t / pw, t % pw);
            let mut patch = vec![0f32; k];
            for ch in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        let at = ((py * p + ky) * px.w + pxx * p + kx) * 3 + ch;
                        patch[(ch * p + ky) * p + kx] = px.data[at];
                    }
                }
            }
            for (i, v) in o.iter_mut().enumerate() {
                *v = ops::dot(&w[i * k..(i + 1) * k], &patch);
            }
        });
        out
    }

    fn rope(&self, q: &mut [f32], k: &mut [f32], pw: usize) {
        let (d, hd) = (self.cfg.width, self.cfg.head_dim);
        let apply = |row: &mut [f32], y: usize, x: usize| {
            let ang = rope_2d(y, x, hd, self.cfg.rope_theta);
            for head in row.chunks_exact_mut(hd) {
                for j in 0..hd / 4 {
                    let (co, si) = ang[j];
                    let (a, b) = (head[2 * j], head[2 * j + 1]);
                    head[2 * j] = a * co - b * si;
                    head[2 * j + 1] = a * si + b * co;
                    let (co, si) = ang[hd / 4 + j];
                    let (a, b) = (head[hd / 2 + 2 * j], head[hd / 2 + 2 * j + 1]);
                    head[hd / 2 + 2 * j] = a * co - b * si;
                    head[hd / 2 + 2 * j + 1] = a * si + b * co;
                }
            }
        };
        q.par_chunks_mut(d)
            .zip(k.par_chunks_mut(d))
            .enumerate()
            .for_each(|(t, (qr, kr))| {
                let (y, x) = (t / pw, t % pw);
                apply(qr, y, x);
                apply(kr, y, x);
            });
    }

    fn attend(&self, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (d, hd, nh) = (c.width, c.head_dim, c.heads);
        let n = q.len() / d;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut out = vec![0f32; n * d];
        out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
            let mut s = vec![0f64; n];
            for h in 0..nh {
                let qr = &q[t * d + h * hd..][..hd];
                let mut max = f64::NEG_INFINITY;
                for (u, s) in s.iter_mut().enumerate() {
                    let kr = &k[u * d + h * hd..][..hd];
                    *s = ops::dot(qr, kr) as f64 * scale;
                    max = max.max(*s);
                }
                let mut sum = 0.0;
                for s in s.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let mut acc = vec![0f64; hd];
                for (u, &p) in s.iter().enumerate() {
                    let vr = &v[u * d + h * hd..][..hd];
                    for (a, &x) in acc.iter_mut().zip(vr) {
                        *a += p * x as f64;
                    }
                }
                for (a, x) in o[h * hd..][..hd].iter_mut().zip(&acc) {
                    *a = (x / sum) as f32;
                }
            }
        });
        out
    }

    /// One image's embeddings `[image_rows][proj]`, including the `[IMG_BREAK]` rows.
    pub fn forward(&self, px: &Pixels) -> Vec<f32> {
        let c = &self.cfg;
        assert_eq!((px.w % c.align(), px.h % c.align()), (0, 0), "image size");
        assert_eq!(px.data.len(), px.w * px.h * 3);
        let p = c.patch;
        let (pw, ph) = (px.w / p, px.h / p);
        let mut x = self.embed(px);
        let pre = self.vec("v.pre_ln.weight");
        x = self.rms(&x, &pre);
        for il in 0..c.layers {
            let b = format!("v.blk.{il}");
            let ln1 = self.vec(&format!("{b}.ln1.weight"));
            let h = self.rms(&x, &ln1);
            let mut q = self.mm(&format!("{b}.attn_q"), &h);
            let mut k = self.mm(&format!("{b}.attn_k"), &h);
            let v = self.mm(&format!("{b}.attn_v"), &h);
            self.rope(&mut q, &mut k, pw);
            let a = self.attend(&q, &k, &v);
            let o = self.mm(&format!("{b}.attn_out"), &a);
            x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
            let ln2 = self.vec(&format!("{b}.ln2.weight"));
            let h = self.rms(&x, &ln2);
            let gate = self.mm(&format!("{b}.ffn_gate"), &h);
            let up = self.mm(&format!("{b}.ffn_up"), &h);
            let mut g = vec![0f32; gate.len()];
            for ((o, &ga), &u) in g.iter_mut().zip(&gate).zip(&up) {
                *o = ops::silu(ga) * u;
            }
            let d = self.mm(&format!("{b}.ffn_down"), &g);
            x.iter_mut().zip(&d).for_each(|(x, d)| *x += d);
        }
        // merger RMSNorm * mm.input_norm, then the 2 x 2 patch concat / projection.
        let norm = self.vec("mm.input_norm.weight");
        x = self.rms(&x, &norm);
        let nx = pw / c.merge;
        let ny = ph / c.merge;
        let nt = nx * ny;
        let w = c.width;
        let mut merged = vec![0f32; nt * 4 * w];
        for my in 0..ny {
            for mx in 0..nx {
                let n = my * nx + mx;
                let row = &mut merged[n * 4 * w..(n + 1) * 4 * w];
                for ch in 0..w {
                    for ky in 0..2 {
                        for kx in 0..2 {
                            let t = (2 * my + ky) * pw + 2 * mx + kx;
                            row[ch * 4 + ky * 2 + kx] = x[t * w + ch];
                        }
                    }
                }
            }
        }
        let mut y = self.mm("mm.patch_merger", &merged);
        let y2 = self.mm("mm.1", &y);
        y = y2;
        for v in &mut y {
            *v = match self.act {
                Act::F32 => gelu(*v),
                Act::LlamaCpu => ops::round_f16(gelu(ops::round_f16(*v))),
            };
        }
        let proj = self.mm("mm.2", &y);
        let brk = self.vec("v.token_embd.img_break");
        let mut out = Vec::with_capacity((nt + ny - 1) * c.proj);
        for my in 0..ny {
            out.extend_from_slice(&proj[my * nx * c.proj..(my + 1) * nx * c.proj]);
            if my + 1 < ny {
                out.extend_from_slice(&brk);
            }
        }
        out
    }
}
