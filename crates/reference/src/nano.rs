//! CPU reference forward pass of Mistral 5 Nano (NemoChonk 95B-A7B, GGUF arch `nemochonk`).
//!
//! One sequence, processed in chunks; the recurrent (GDN) parts walk the tokens in order. The math
//! follows llama.cpp master `src/models/nemochonk.cpp` (MIT) and `src/models/delta-net-base.cpp`;
//! every step is checked against llama.cpp graph tensors by `tests/nano_parity.rs`.
//!
//! Layouts: activations are token-major. The hyper-connection residual is `res[t][s][i]`
//! (`t * 9216 + s * 3072 + i`, three streams of 3072). The GDN state per head is a 128×128 matrix
//! stored transposed: `s[h][j * 128 + i] = S[i][j]` (row `j` of the stored matrix = column `j` of S).

use super::{Trace, ops};
use model::nano::{NanoFfn, NanoMixer, NanoMtp, NanoWeights};
use ops::{Act, matmul, rms_norm, sigmoid, silu, softplus};
use rayon::prelude::*;

const E: usize = 3072;
const HC: usize = 3;
const DW: usize = E * HC;
const GDN_H: usize = 24;
const GDN_D: usize = 128;
const GDN_V: usize = 64;
const GDN_R: usize = 3;
const GDN_CH: usize = GDN_H * (GDN_D + GDN_R * (GDN_D + GDN_V)); // 16896
const NH: usize = 16;
const HD: usize = 256;
const IH: usize = 4;
const IHD: usize = 128;
const IDX_TOP: usize = 2048;
const NE: usize = 512;
const NU: usize = 10;
const LAT: usize = 768;

#[derive(Debug, Clone, Copy)]
pub struct NanoOpts {
    pub act: Act,
    /// Round cached K, V and indexer keys to fp16 (llama.cpp's default cache type).
    pub kv_f16: bool,
}

impl Default for NanoOpts {
    fn default() -> Self {
        NanoOpts {
            act: Act::F32,
            kv_f16: false,
        }
    }
}

/// Per GDN layer: the last 3 conv inputs (pre-conv qkv, time-major oldest first) and the delta-net
/// state per head (24 × 128 × 128, transposed).
#[derive(Clone)]
pub struct NanoGdnState {
    pub conv: Vec<f32>,
    pub s: Vec<f32>,
}

/// Per attention layer: the K/V cache and the LayerNormed indexer keys, one cell per position.
#[derive(Default, Clone)]
pub struct NanoAttnState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub idx_k: Vec<f32>,
}

#[derive(Clone)]
pub struct NanoState {
    pub toks: Vec<u32>,
    pub gdn: Vec<Option<NanoGdnState>>,
    pub attn: Vec<Option<NanoAttnState>>,
}

impl NanoState {
    pub fn new(w: &NanoWeights) -> NanoState {
        let c = &w.cfg;
        NanoState {
            toks: Vec::new(),
            gdn: (0..c.n_layer)
                .map(|il| {
                    (!c.is_attn(il)).then(|| NanoGdnState {
                        conv: vec![0.0; (c.ssm_conv_kernel - 1) * GDN_CH],
                        s: vec![0.0; GDN_H * GDN_D * GDN_D],
                    })
                })
                .collect(),
            attn: (0..c.n_layer)
                .map(|il| c.is_attn(il).then(NanoAttnState::default))
                .collect(),
        }
    }
    pub fn n_past(&self) -> usize {
        self.toks.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoLogits {
    None,
    Last,
    All,
}

pub struct NanoOutput {
    /// `rows.len() × vocab`
    pub logits: Vec<f32>,
    pub rows: Vec<usize>,
    /// `T × 3072`: the final hidden state (MTP input).
    pub h_nextn: Vec<f32>,
}

pub struct NanoReference<'w> {
    pub w: &'w NanoWeights,
    pub opts: NanoOpts,
}

fn vecf(w: &NanoWeights, v: &model::View) -> Vec<f32> {
    v.dequant(&w.model)
}

/// llama.cpp's CPU `ggml_vec_dot_f16` on AVX512-FP16 for n = 256: four 16-wide f32 accumulators,
/// one FMA per 64-element step (lane offset j*16), then vector-reduce x0+x2, x1+x3, x0+x1 and a
/// horizontal f32 sum. Products of two f16 values are exact in f32; the accumulation is f32.
fn dot_f16_avx512(q: &[f32], k: &[f32]) -> f32 {
    let mut sum = [[0f32; 16]; 4];
    let np = q.len() & !63;
    let mut i = 0;
    while i < np {
        for j in 0..4 {
            for l in 0..16 {
                let off = i + j * 16 + l;
                sum[j][l] = q[off].mul_add(k[off], sum[j][l]);
            }
        }
        i += 64;
    }
    let mut r = [0f32; 16];
    for l in 0..16 {
        r[l] = (sum[0][l] + sum[2][l]) + (sum[1][l] + sum[3][l]);
    }
    let mut step = 8;
    while step > 0 {
        for l in 0..step {
            r[l] += r[l + step];
        }
        step /= 2;
    }
    r[0]
}

impl<'w> NanoReference<'w> {
    pub fn new(w: &'w NanoWeights, opts: NanoOpts) -> Self {
        NanoReference { w, opts }
    }

    fn mm(&self, v: &model::View, x: &[f32]) -> Vec<f32> {
        matmul(&self.w.model, v, x, self.opts.act)
    }

    fn eps(&self) -> f32 {
        self.w.cfg.rms_eps
    }

    fn kv_round(&self, x: &mut [f32]) {
        if self.opts.kv_f16 {
            for v in x {
                *v = ops::round_f16(*v);
            }
        }
    }

    /// Run one chunk of tokens continuing the sequence in `st`.
    pub fn forward(
        &self,
        st: &mut NanoState,
        toks: &[u32],
        want: NanoLogits,
        tr: &mut Trace,
    ) -> NanoOutput {
        let w = self.w;
        let c = &w.cfg;
        let t_n = toks.len();
        let pos0 = st.n_past();
        tr.reset_occurrences();

        // embedding, then the three identical streams
        let mut e = Vec::with_capacity(t_n * E);
        for &tok in toks {
            e.extend(w.token_embd.dequant_rows(&w.model, tok as u64, 1));
        }
        let mut res = vec![0f32; t_n * DW];
        for t in 0..t_n {
            for s in 0..HC {
                res[t * DW + s * E..t * DW + (s + 1) * E].copy_from_slice(&e[t * E..(t + 1) * E]);
            }
        }

        st.toks.extend_from_slice(toks);

        for il in 0..c.n_layer {
            let layer = &w.layers[il];
            // attention sublayer: read the streams, run the mixer, write back
            let cur = self.hc_read(&layer.hc_attn.read, &layer.attn_norm, &res, t_n);
            tr.put_l("attn_norm", il, &cur);
            // the MoE shortcut reads the streams before the attention write (llama.cpp computes it at the
            // same point as the attention read); the ffn read below uses the post-attention streams
            let shortcut = match (&layer.hc_moe_read, &layer.ffn_pre_exp_norm) {
                (Some(r), Some(n)) => Some(self.hc_read(r, n, &res, t_n)),
                _ => None,
            };
            let mixer = match &layer.mixer {
                NanoMixer::Gdn(g) => {
                    let slot = st.gdn[il].as_mut().unwrap();
                    self.gdn(slot, g, il, &cur, t_n, tr)
                }
                NanoMixer::Attn(a) => {
                    let slot = st.attn[il].as_mut().unwrap();
                    self.attn(slot, a, il, pos0, &cur, t_n, tr)
                }
            };
            self.hc_write(
                &layer.hc_attn.mix,
                &layer.hc_attn.write,
                &mut res,
                &mixer,
                t_n,
            );
            tr.put_l("l_out", il, &res);

            // FFN sublayer (if present): read, run, write back
            if let (Some(hc), Some(ffn_norm), Some(ffn)) =
                (&layer.hc_ffn, &layer.ffn_norm, &layer.ffn)
            {
                let cur = self.hc_read(&hc.read, ffn_norm, &res, t_n);
                let out = match ffn {
                    NanoFfn::Moe(m) => {
                        let shortcut = shortcut.unwrap();
                        self.moe(m, il, &cur, &shortcut, t_n, tr)
                    }
                    NanoFfn::Dense(d) => self.dense(d, il, &cur, t_n, tr),
                };
                self.hc_write(&hc.mix, &hc.write, &mut res, &out, t_n);
                tr.put_l("l_out", il, &res);
            }
        }

        // final: read the streams, norm, project to the vocabulary
        let head = self.hc_read(&w.hc_head_read, &w.output_norm, &res, t_n);
        tr.put("result_norm", &head);
        let rows: Vec<usize> = match want {
            NanoLogits::None => vec![],
            NanoLogits::Last => vec![t_n - 1],
            NanoLogits::All => (0..t_n).collect(),
        };
        let mut logits = Vec::new();
        if !rows.is_empty() {
            let sel: Vec<f32> = rows
                .iter()
                .flat_map(|&t| head[t * E..(t + 1) * E].iter().copied())
                .collect();
            logits = self.mm(&w.output, &sel);
        }
        NanoOutput {
            logits,
            rows,
            h_nextn: head,
        }
    }

    /// `x = rmsnorm(Σ_s read[s] · res[s], gamma)` per token.
    fn hc_read(&self, read: &model::View, norm: &model::View, res: &[f32], t_n: usize) -> Vec<f32> {
        let rw = vecf(self.w, read);
        let gamma = vecf(self.w, norm);
        let mut out = vec![0f32; t_n * E];
        let mut tmp = vec![0f32; E];
        for t in 0..t_n {
            for i in 0..E {
                let mut sum = 0f32;
                for s in 0..HC {
                    sum += rw[s] * res[t * DW + s * E + i];
                }
                tmp[i] = sum;
            }
            let n = rms_norm(&tmp, Some(&gamma), self.eps());
            out[t * E..(t + 1) * E].copy_from_slice(&n);
        }
        out
    }

    /// `res'[s] = Σ_r mix[r][s] · res[r] + write[s] · update`.
    fn hc_write(
        &self,
        mix: &model::View,
        write: &model::View,
        res: &mut [f32],
        update: &[f32],
        t_n: usize,
    ) {
        let mw = vecf(self.w, mix); // [3][3] ggml: mw[r + 3*s] = mix[r, s]
        let ww = vecf(self.w, write);
        for t in 0..t_n {
            for s in 0..HC {
                for i in 0..E {
                    let mut acc = ww[s] * update[t * E + i];
                    for r in 0..HC {
                        acc += mw[r + HC * s] * res[t * DW + r * E + i];
                    }
                    res[t * DW + s * E + i] = acc;
                }
            }
        }
    }

    /// Gated delta-net layer (GDN), three householder steps per token.
    fn gdn(
        &self,
        st: &mut NanoGdnState,
        g: &model::nano::NanoGdn,
        il: usize,
        x: &[f32],
        t_n: usize,
        tr: &mut Trace,
    ) -> Vec<f32> {
        let w = self.w;
        // qkv projections, concatenated per token: [q 3072 | k 9216 | v 4608] = 16896 channels
        let q = self.mm(&g.q, x); // T × 3072
        let k = self.mm(&g.k, x); // T × 9216
        let v = self.mm(&g.v, x); // T × 4608
        let mut qkv = vec![0f32; t_n * GDN_CH];
        for t in 0..t_n {
            qkv[t * GDN_CH..t * GDN_CH + E].copy_from_slice(&q[t * E..(t + 1) * E]);
            qkv[t * GDN_CH + E..t * GDN_CH + E + GDN_H * GDN_D * GDN_R]
                .copy_from_slice(&k[t * GDN_H * GDN_D * GDN_R..(t + 1) * GDN_H * GDN_D * GDN_R]);
            let vo = t * GDN_CH + E + GDN_H * GDN_D * GDN_R;
            qkv[vo..vo + GDN_H * GDN_V * GDN_R]
                .copy_from_slice(&v[t * GDN_H * GDN_V * GDN_R..(t + 1) * GDN_H * GDN_V * GDN_R]);
        }
        // causal conv, kernel 4, over [3 history | T new], then silu
        let cw = vecf(w, &g.conv1d); // [16896 rows][4 cols]: cw[ch * 4 + k]
        let mut seq = st.conv.clone();
        seq.extend_from_slice(&qkv);
        let mut mixed = vec![0f32; t_n * GDN_CH];
        for t in 0..t_n {
            for ch in 0..GDN_CH {
                let mut y = 0f32;
                for kk in 0..4 {
                    y += cw[ch * 4 + kk] * seq[(t + kk) * GDN_CH + ch];
                }
                mixed[t * GDN_CH + ch] = silu(y);
            }
        }
        st.conv = seq[seq.len() - 3 * GDN_CH..].to_vec();
        tr.put_l("conv_input", il, &qkv);

        // q, k pieces are L2-normalised per head (eps 1e-6 over 128); v is padded to 128
        let mut qn = vec![0f32; t_n * GDN_H * GDN_D];
        let mut kn = vec![0f32; t_n * GDN_R * GDN_H * GDN_D];
        let mut vn = vec![0f32; t_n * GDN_R * GDN_H * GDN_D];
        let l2 = |src: &[f32]| -> Vec<f32> {
            let ss: f64 = src.iter().map(|&u| u as f64 * u as f64).sum();
            let mean = (ss / GDN_D as f64) as f32;
            let sc = 1.0 / (mean + 1e-6 / GDN_D as f32).sqrt() / (GDN_D as f32).sqrt();
            src.iter().map(|&u| u * sc).collect()
        };
        for t in 0..t_n {
            for h in 0..GDN_H {
                let qs = &mixed[t * GDN_CH + h * GDN_D..t * GDN_CH + (h + 1) * GDN_D];
                qn[t * GDN_H * GDN_D + h * GDN_D..t * GDN_H * GDN_D + (h + 1) * GDN_D]
                    .copy_from_slice(&l2(qs));
                for r in 0..GDN_R {
                    let ko = t * GDN_CH + E + r * GDN_H * GDN_D + h * GDN_D;
                    let ks = &mixed[ko..ko + GDN_D];
                    kn[(t * GDN_R + r) * GDN_H * GDN_D + h * GDN_D
                        ..(t * GDN_R + r) * GDN_H * GDN_D + (h + 1) * GDN_D]
                        .copy_from_slice(&l2(ks));
                    let vo = t * GDN_CH + E + GDN_H * GDN_D * GDN_R + r * GDN_H * GDN_V + h * GDN_V;
                    let vs = &mixed[vo..vo + GDN_V];
                    let dst = &mut vn[(t * GDN_R + r) * GDN_H * GDN_D + h * GDN_D
                        ..(t * GDN_R + r) * GDN_H * GDN_D + (h + 1) * GDN_D];
                    dst[..GDN_V].copy_from_slice(vs);
                    dst[GDN_V..].fill(0.0);
                }
            }
        }

        // beta = sigmoid(w_beta · x), g = softplus(w_alpha · x + dt_bias) · a
        let beta_raw = self.mm(&g.beta, x); // T × 72 = [step 24 | step 24 | step 24]
        let alpha_raw = self.mm(&g.alpha, x); // T × 24
        let dtb = vecf(w, &g.dt_bias);
        let a = vecf(w, &g.a);
        let mut beta = vec![0f32; t_n * GDN_R * GDN_H];
        let mut gate = vec![0f32; t_n * GDN_H];
        for t in 0..t_n {
            for r in 0..GDN_R {
                for h in 0..GDN_H {
                    beta[(t * GDN_R + r) * GDN_H + h] =
                        sigmoid(beta_raw[t * GDN_R * GDN_H + r * GDN_H + h]);
                }
            }
            for h in 0..GDN_H {
                gate[t * GDN_H + h] = softplus(alpha_raw[t * GDN_H + h] + dtb[h]) * a[h];
            }
        }

        // delta rule: three steps per token, decay on the first, read on the last
        let scale = 1.0 / (GDN_D as f32).sqrt();
        let mut out = vec![0f32; t_n * GDN_H * GDN_V];
        let outs: Vec<Vec<f32>> =
            st.s.par_chunks_mut(GDN_D * GDN_D)
                .enumerate()
                .map(|(h, s)| {
                    let mut oj = vec![0f32; t_n * GDN_V];
                    let mut d = vec![0f32; GDN_D];
                    for t in 0..t_n {
                        for r in 0..GDN_R {
                            let step = t * GDN_R + r;
                            let decay = if r == 0 {
                                gate[t * GDN_H + h].exp()
                            } else {
                                1.0
                            };
                            s.iter_mut().for_each(|x| *x *= decay);
                            let kk = &kn[step * GDN_H * GDN_D + h * GDN_D
                                ..step * GDN_H * GDN_D + (h + 1) * GDN_D];
                            let vv = &vn[step * GDN_H * GDN_D + h * GDN_D
                                ..step * GDN_H * GDN_D + (h + 1) * GDN_D];
                            let b = beta[step * GDN_H + h];
                            for j in 0..GDN_D {
                                let mut sum = 0f32;
                                for i in 0..GDN_D {
                                    sum += s[j * GDN_D + i] * kk[i];
                                }
                                d[j] = (vv[j] - sum) * b;
                            }
                            for j in 0..GDN_D {
                                let dj = d[j];
                                for i in 0..GDN_D {
                                    s[j * GDN_D + i] += kk[i] * dj;
                                }
                            }
                            if r == GDN_R - 1 {
                                let qq = &qn[t * GDN_H * GDN_D + h * GDN_D
                                    ..t * GDN_H * GDN_D + (h + 1) * GDN_D];
                                for j in 0..GDN_V {
                                    let mut sum = 0f32;
                                    for i in 0..GDN_D {
                                        sum += s[j * GDN_D + i] * qq[i];
                                    }
                                    oj[t * GDN_V + j] = sum * scale;
                                }
                            }
                        }
                    }
                    oj
                })
                .collect();
        for (h, oj) in outs.iter().enumerate() {
            for t in 0..t_n {
                out[t * GDN_H * GDN_V + h * GDN_V..t * GDN_H * GDN_V + (h + 1) * GDN_V]
                    .copy_from_slice(&oj[t * GDN_V..(t + 1) * GDN_V]);
            }
        }
        tr.put_l("attn_output", il, &out);

        // gate, per-head RMS norm (of the gated output), ssm norm, output projection
        let wg = self.mm(&g.gate, x); // T × 1536
        let nw = vecf(w, &g.norm);
        let eps = self.eps();
        let mut y = vec![0f32; t_n * GDN_H * GDN_V];
        for t in 0..t_n {
            for h in 0..GDN_H {
                let o = &out[t * GDN_H * GDN_V + h * GDN_V..t * GDN_H * GDN_V + (h + 1) * GDN_V];
                let g = &wg[t * GDN_H * GDN_V + h * GDN_V..t * GDN_H * GDN_V + (h + 1) * GDN_V];
                let gated: Vec<f32> = o.iter().zip(g).map(|(&a, &b)| a * silu(b)).collect();
                let n = rms_norm(&gated, None, eps);
                for i in 0..GDN_V {
                    y[t * GDN_H * GDN_V + h * GDN_V + i] = n[i] * nw[h * GDN_V + i];
                }
            }
        }
        self.mm(&g.out, &y)
    }

    /// Sparse-attention layer (NoPE) with the lightning indexer.
    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        st: &mut NanoAttnState,
        a: &model::nano::NanoAttn,
        il: usize,
        pos0: usize,
        x: &[f32],
        t_n: usize,
        tr: &mut Trace,
    ) -> Vec<f32> {
        let w = self.w;
        let q = self.mm(&a.q, x); // T × 4096 = [16 heads × 256]
        let k = self.mm(&a.k, x); // T × 256 (1 kv head)
        let v = self.mm(&a.v, x); // T × 256
        let mut kc = k.clone();
        let mut vc = v.clone();
        self.kv_round(&mut kc);
        self.kv_round(&mut vc);
        st.k.extend_from_slice(&kc);
        st.v.extend_from_slice(&vc);

        // indexer keys: LayerNorm(eps 1e-6, weight + bias), cached per position
        let kraw = self.mm(&a.idx_k, x); // T × 128
        let knw = vecf(w, &a.idx_k_norm);
        let knb = vecf(w, &a.idx_k_norm_b);
        let mut idx_k = vec![0f32; t_n * IHD];
        for t in 0..t_n {
            let ln = layer_norm(&kraw[t * IHD..(t + 1) * IHD], &knw, &knb, 1e-6);
            idx_k[t * IHD..(t + 1) * IHD].copy_from_slice(&ln);
        }
        self.kv_round(&mut idx_k);
        st.idx_k.extend_from_slice(&idx_k);

        let n_kv = st.k.len() / HD;
        // selection: top-2048 tokens per query when the cache is larger than top_k
        let sel: Vec<Vec<usize>> = if n_kv <= IDX_TOP {
            (0..t_n).map(|t| (0..=pos0 + t).collect()).collect()
        } else {
            let qn = vecf(w, &a.idx_q_norm);
            let qnb = vecf(w, &a.idx_q_norm_b);
            let qproj = self.mm(&a.idx_q_b, x); // T × 512 = [4 heads × 128]
            let wproj = self.mm(&a.idx_proj, x); // T × 4
            let wscale = 1.0 / ((IHD * IH) as f32).sqrt();
            // LayerNorm the indexer queries once per token, flattened [t][h * IHD + i]
            let qnormed: Vec<Vec<f32>> = (0..t_n)
                .map(|t| {
                    (0..IH)
                        .flat_map(|h| {
                            layer_norm(
                                &qproj[t * IH * IHD + h * IHD..t * IH * IHD + (h + 1) * IHD],
                                &qn,
                                &qnb,
                                1e-6,
                            )
                            .into_iter()
                        })
                        .collect()
                })
                .collect();
            (0..t_n)
                .map(|t| {
                    let mut scores = vec![0f32; n_kv];
                    for ik in 0..n_kv {
                        let mut score = 0f32;
                        for h in 0..IH {
                            let qh = &qnormed[t][h * IHD..(h + 1) * IHD];
                            let mut qk = 0f32;
                            for i in 0..IHD {
                                qk += qh[i] * st.idx_k[ik * IHD + i];
                            }
                            score += qk.max(0.0) * wproj[t * IH + h] * wscale;
                        }
                        if ik > pos0 + t {
                            score = f32::NEG_INFINITY;
                        }
                        scores[ik] = score;
                    }
                    tr.put_l("indexer_score", il, &scores);
                    let mut idx: Vec<usize> = (0..n_kv).collect();
                    idx.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
                    idx[..IDX_TOP].to_vec()
                })
                .collect()
        };

        // attention: 16 q heads share 1 kv head, NoPE, kq_scale = 1/sqrt(256)
        let kq_scale = 1.0 / (HD as f32).sqrt();
        let mut o = vec![0f32; t_n * NH * HD];
        if self.opts.act == Act::LlamaCpu {
            // llama.cpp CPU flash_attn: q is rounded to F16, the KQ dot is F16 (accumulated in F64),
            // scale is applied after the dot, online softmax in F32, V is F16, output = VKQ * (1/S)
            for t in 0..t_n {
                for h in 0..NH {
                    let qh = &q[t * NH * HD + h * HD..t * NH * HD + (h + 1) * HD];
                    let mut m = f32::NEG_INFINITY;
                    let mut sum = 0f32;
                    let mut vkq = vec![0f32; HD];
                    for &ik in &sel[t] {
                        if ik > pos0 + t {
                            continue; // causal mask
                        }
                        let mut qf = [0f32; HD];
                        qf.copy_from_slice(qh); // llama.cpp keeps q in f32 here (f16 k, f32 q dot)
                        let dot = dot_f16_avx512(&qf, &st.k[ik * HD..ik * HD + HD]);
                        let s = dot * kq_scale;
                        let vh = &st.v[ik * HD..ik * HD + HD];
                        if s > m {
                            let ms = (m - s).exp();
                            m = s;
                            for i in 0..HD {
                                vkq[i] *= ms;
                            }
                            sum = sum.mul_add(ms, 1.0);
                            for i in 0..HD {
                                vkq[i] += vh[i];
                            }
                        } else {
                            let vs = (s - m).exp();
                            sum = sum.mul_add(1.0, vs);
                            for i in 0..HD {
                                vkq[i] = vs.mul_add(vh[i], vkq[i]);
                            }
                        }
                    }
                    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
                    for i in 0..HD {
                        o[t * NH * HD + h * HD + i] = vkq[i] * inv;
                    }
                }
            }
        } else {
            for t in 0..t_n {
                for h in 0..NH {
                    let qh = &q[t * NH * HD + h * HD..t * NH * HD + (h + 1) * HD];
                    let mut best = f32::NEG_INFINITY;
                    let mut logits = vec![0f32; sel[t].len()];
                    for (n, &ik) in sel[t].iter().enumerate() {
                        let mut s = 0f32;
                        for i in 0..HD {
                            s += qh[i] * st.k[ik * HD + i];
                        }
                        s *= kq_scale;
                        logits[n] = s;
                        if s > best {
                            best = s;
                        }
                    }
                    let mut sum = 0f64;
                    let mut exps = vec![0f32; logits.len()];
                    for (n, &s) in logits.iter().enumerate() {
                        let e = ((s - best) as f64).exp();
                        exps[n] = e as f32;
                        sum += e;
                    }
                    for (n, &ik) in sel[t].iter().enumerate() {
                        let p = (exps[n] / sum as f32) as f32;
                        let vh = &st.v[ik * HD..ik * HD + HD];
                        let dst = &mut o[t * NH * HD + h * HD..t * NH * HD + (h + 1) * HD];
                        for i in 0..HD {
                            dst[i] += p * vh[i];
                        }
                    }
                }
            }
        }
        tr.put_l("kqv_out", il, &o);
        self.mm(&a.out, &o)
    }

    /// Routed experts (latent, relu², top-10 of 512, sigmoid gating, bias in score space) + shared expert.
    fn moe(
        &self,
        m: &model::nano::NanoMoe,
        il: usize,
        x: &[f32],
        shortcut: &[f32],
        t_n: usize,
        tr: &mut Trace,
    ) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let logits = self.mm(&m.router, shortcut); // T × 512
        tr.put_l("ffn_moe_logits", il, &logits);
        let mut probs = vec![0f32; logits.len()];
        for (lr, pr) in logits.chunks_exact(NE).zip(probs.chunks_exact_mut(NE)) {
            for (p, &l) in pr.iter_mut().zip(lr) {
                *p = sigmoid(l);
            }
        }
        tr.put_l("ffn_moe_probs", il, &probs);
        let pb = vecf(w, &m.probs_b);
        // selection bias in score space
        let mut sel = vec![0usize; t_n * NU];
        let mut wts = vec![0f32; t_n * NU];
        for t in 0..t_n {
            let pr = &probs[t * NE..(t + 1) * NE];
            let mut idx: Vec<usize> = (0..NE).collect();
            idx.sort_by(|&x, &y| (pr[y] + pb[y]).total_cmp(&(pr[x] + pb[x])).then(x.cmp(&y)));
            let sum: f32 = idx[..NU].iter().map(|&e| pr[e]).sum();
            let den = sum.max(6.103_515_6e-5);
            for n in 0..NU {
                sel[t * NU + n] = idx[n];
                wts[t * NU + n] = pr[idx[n]] / den * c.expert_scale;
            }
        }
        tr.put_l(
            "ffn_moe_topk",
            il,
            &sel.iter().map(|&e| e as f32).collect::<Vec<_>>(),
        );
        tr.put_l("ffn_moe_weights", il, &wts);

        // experts on the latent: relu²(up) → down, weighted, summed
        let latent = self.mm(&m.latent_down, shortcut); // T × 768
        let mut by_e: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (k, &e) in sel.iter().enumerate() {
            by_e.entry(e).or_default().push(k);
        }
        let act = self.opts.act;
        let md = &w.model;
        let results: Vec<(Vec<usize>, Vec<f32>)> = by_e
            .into_par_iter()
            .map(|(e, ks)| {
                let xs: Vec<f32> = ks
                    .iter()
                    .flat_map(|&k| latent[(k / NU) * LAT..(k / NU + 1) * LAT].iter().copied())
                    .collect();
                let up = matmul(md, &m.up.expert(e as u64), &xs, act);
                let hn: Vec<f32> = up
                    .iter()
                    .map(|&u| {
                        let t = 16.0 * (u / 16.0).tanh();
                        (t.max(0.0)).powi(2)
                    })
                    .collect();
                (ks, matmul(md, &m.down.expert(e as u64), &hn, act))
            })
            .collect();
        let mut moe_out = vec![0f32; t_n * LAT];
        for (ks, y) in results {
            for (n, &k) in ks.iter().enumerate() {
                let wv = wts[k];
                let src = &y[n * LAT..(n + 1) * LAT];
                for i in 0..LAT {
                    moe_out[(k / NU) * LAT + i] += wv * src[i];
                }
            }
        }
        tr.put_l("ffn_moe_out", il, &moe_out);

        // routed norm, then the shared expert, then add
        let rn = vecf(w, &m.routed_norm);
        let mut lat2 = vec![0f32; t_n * LAT];
        for t in 0..t_n {
            lat2[t * LAT..(t + 1) * LAT].copy_from_slice(&rms_norm(
                &moe_out[t * LAT..(t + 1) * LAT],
                Some(&rn),
                self.eps(),
            ));
        }
        let up = self.mm(&m.shexp_up, x); // T × 4096
        let hn: Vec<f32> = up
            .iter()
            .map(|&u| {
                let t = 16.0 * (u / 16.0).tanh();
                (t.max(0.0)).powi(2)
            })
            .collect();
        let sh = self.mm(&m.shexp_down, &hn); // T × 3072
        tr.put_l("ffn_shexp", il, &sh);
        let lu = self.mm(&m.latent_up, &lat2); // T × 3072
        let out: Vec<f32> = sh.iter().zip(&lu).map(|(&a, &b)| a + b).collect();
        out
    }

    /// Dense relu² FFN.
    fn dense(
        &self,
        d: &model::nano::NanoDenseFfn,
        il: usize,
        x: &[f32],
        _t_n: usize,
        tr: &mut Trace,
    ) -> Vec<f32> {
        let up = self.mm(&d.up, x); // T × 12288
        let hn: Vec<f32> = up
            .iter()
            .map(|&u| {
                let t = 16.0 * (u / 16.0).tanh();
                (t.max(0.0)).powi(2)
            })
            .collect();
        let out = self.mm(&d.down, &hn); // T × 3072
        tr.put_l("ffn_out", il, &out);
        out
    }
}

/// LayerNorm (eps, weight + bias) over a vector.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let var: f64 = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
    let sc = 1.0 / (var as f32 + eps).sqrt();
    x.iter()
        .zip(w)
        .zip(b)
        .map(|((&v, &w), &b)| (v - mean as f32) * sc * w + b)
        .collect()
}

/// The MTP block (block 40 of the separate GGUF): attention + MoE, no hyper-connections.
pub struct NanoMtpState {
    pub attn: NanoAttnState,
}

impl NanoMtpState {
    pub fn n_past(&self) -> usize {
        self.attn.k.len() / HD
    }
}

impl NanoReference<'_> {
    /// MTP forward: tokens `toks` at the next positions, each paired with the target hidden row `h`
    /// (`T × 3072`). Returns logits and the MTP hidden rows.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mtp(
        &self,
        mtp: &NanoMtp,
        st: &mut NanoMtpState,
        m: &gguf::Model,
        toks: &[u32],
        h: &[f32],
        want: NanoLogits,
        tr: &mut Trace,
    ) -> NanoOutput {
        let t_n = toks.len();
        let pos0 = st.n_past();
        let eps = self.eps();
        // the MTP views belong to the MTP GGUF, so they dequant against `m`, not the trunk model
        let enorm = mtp.enorm.dequant(m);
        let hnorm = mtp.hnorm.dequant(m);
        // e = rmsnorm(embd(tok), enorm), h = rmsnorm(h, hnorm), x = eh_proj · [e | h]
        let mut cat = Vec::with_capacity(t_n * 2 * E);
        for (t, &tok) in toks.iter().enumerate() {
            // the MTP GGUF carries its own token_embd
            let embd = dequant_row(m, "token_embd.weight", tok);
            let en = rms_norm(&embd, Some(&enorm), eps);
            cat.extend_from_slice(&en);
            cat.extend_from_slice(&rms_norm(&h[t * E..(t + 1) * E], Some(&hnorm), eps));
        }
        let x = matmul(m, &mtp.eh_proj, &cat, self.opts.act); // T × 3072
        tr.put("mtp_eh_proj", &x);
        let an = mtp.layer.attn_norm.dequant(m);
        let cur: Vec<f32> = (0..t_n)
            .flat_map(|t| rms_norm(&x[t * E..(t + 1) * E], Some(&an), eps))
            .collect();
        tr.put("mtp_cur", &cur);
        let a = self.attn_mtp(mtp, &mut st.attn, pos0, &cur, t_n, m, tr);
        let mut residual = vec![0f32; t_n * E];
        for t in 0..t_n {
            for i in 0..E {
                residual[t * E + i] = x[t * E + i] + a[t * E + i];
            }
        }
        let fnorm = mtp.layer.ffn_norm.clone().unwrap().dequant(m);
        let cur2: Vec<f32> = (0..t_n)
            .flat_map(|t| rms_norm(&residual[t * E..(t + 1) * E], Some(&fnorm), eps))
            .collect();
        let pre = mtp.layer.ffn_pre_exp_norm.clone().unwrap().dequant(m);
        let routed: Vec<f32> = (0..t_n)
            .flat_map(|t| rms_norm(&x[t * E..(t + 1) * E], Some(&pre), eps))
            .collect();
        let NanoFfn::Moe(moe) = mtp.layer.ffn.as_ref().unwrap() else {
            unreachable!()
        };
        let moe_out = self.moe_mtp(moe, &cur2, &routed, t_n, mtp.layer.il, m, tr);
        let mut cur3 = vec![0f32; t_n * E];
        for t in 0..t_n {
            for i in 0..E {
                cur3[t * E + i] = residual[t * E + i] + moe_out[t * E + i];
            }
        }
        let shn = mtp.shared_head_norm.dequant(m);
        let mut hidden = vec![0f32; t_n * E];
        for t in 0..t_n {
            hidden[t * E..(t + 1) * E].copy_from_slice(&rms_norm(
                &cur3[t * E..(t + 1) * E],
                Some(&shn),
                eps,
            ));
        }
        tr.put("mtp_h_out", &hidden);
        let rows: Vec<usize> = match want {
            NanoLogits::None => vec![],
            NanoLogits::Last => vec![t_n - 1],
            NanoLogits::All => (0..t_n).collect(),
        };
        let mut logits = Vec::new();
        if !rows.is_empty() {
            let sel: Vec<f32> = rows
                .iter()
                .flat_map(|&t| hidden[t * E..(t + 1) * E].iter().copied())
                .collect();
            // the MTP GGUF carries its own output head
            let out = dequant_view(m, "output.weight");
            logits = matmul(m, &out, &sel, self.opts.act);
        }
        NanoOutput {
            logits,
            rows,
            h_nextn: hidden,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_mtp(
        &self,
        mtp: &NanoMtp,
        st: &mut NanoAttnState,
        pos0: usize,
        x: &[f32],
        t_n: usize,
        m: &gguf::Model,
        tr: &mut Trace,
    ) -> Vec<f32> {
        let NanoMixer::Attn(a) = &mtp.layer.mixer else {
            unreachable!()
        };
        let q = matmul(m, &a.q, x, self.opts.act);
        let k = matmul(m, &a.k, x, self.opts.act);
        let v = matmul(m, &a.v, x, self.opts.act);
        let mut kc = k.clone();
        let mut vc = v.clone();
        self.kv_round(&mut kc);
        self.kv_round(&mut vc);
        st.k.extend_from_slice(&kc);
        st.v.extend_from_slice(&vc);
        let kraw = matmul(m, &a.idx_k, x, self.opts.act);
        let knw = a.idx_k_norm.dequant(m);
        let knb = a.idx_k_norm_b.dequant(m);
        let mut idx_k = vec![0f32; t_n * IHD];
        for t in 0..t_n {
            let ln = layer_norm(&kraw[t * IHD..(t + 1) * IHD], &knw, &knb, 1e-6);
            idx_k[t * IHD..(t + 1) * IHD].copy_from_slice(&ln);
        }
        self.kv_round(&mut idx_k);
        st.idx_k.extend_from_slice(&idx_k);
        let n_kv = st.k.len() / HD;
        let sel: Vec<Vec<usize>> = if n_kv <= IDX_TOP {
            (0..t_n).map(|t| (0..=pos0 + t).collect()).collect()
        } else {
            let qn = a.idx_q_norm.dequant(m);
            let qnb = a.idx_q_norm_b.dequant(m);
            let qproj = matmul(m, &a.idx_q_b, x, self.opts.act);
            let wproj = matmul(m, &a.idx_proj, x, self.opts.act);
            let wscale = 1.0 / ((IHD * IH) as f32).sqrt();
            let qnormed: Vec<Vec<f32>> = (0..t_n)
                .map(|t| {
                    (0..IH)
                        .flat_map(|h| {
                            layer_norm(
                                &qproj[t * IH * IHD + h * IHD..t * IH * IHD + (h + 1) * IHD],
                                &qn,
                                &qnb,
                                1e-6,
                            )
                            .into_iter()
                        })
                        .collect()
                })
                .collect();
            (0..t_n)
                .map(|t| {
                    let mut scores = vec![0f32; n_kv];
                    for ik in 0..n_kv {
                        let mut score = 0f32;
                        for h in 0..IH {
                            let qh = &qnormed[t][h * IHD..(h + 1) * IHD];
                            let mut qk = 0f32;
                            for i in 0..IHD {
                                qk += qh[i] * st.idx_k[ik * IHD + i];
                            }
                            score += qk.max(0.0) * wproj[t * IH + h] * wscale;
                        }
                        if ik > pos0 + t {
                            score = f32::NEG_INFINITY;
                        }
                        scores[ik] = score;
                    }
                    let mut idx: Vec<usize> = (0..n_kv).collect();
                    idx.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
                    idx[..IDX_TOP].to_vec()
                })
                .collect()
        };
        let kq_scale = 1.0 / (HD as f32).sqrt();
        let mut o = vec![0f32; t_n * NH * HD];
        if self.opts.act == Act::LlamaCpu {
            // same flash_attn reproduction as the trunk attention (f32 q, f16 k dot, online softmax)
            for t in 0..t_n {
                for h in 0..NH {
                    let qh = &q[t * NH * HD + h * HD..t * NH * HD + (h + 1) * HD];
                    let mut m = f32::NEG_INFINITY;
                    let mut sum = 0f32;
                    let mut vkq = vec![0f32; HD];
                    for &ik in &sel[t] {
                        if ik > pos0 + t {
                            continue; // causal mask
                        }
                        let mut qf = [0f32; HD];
                        qf.copy_from_slice(qh);
                        let dot = dot_f16_avx512(&qf, &st.k[ik * HD..ik * HD + HD]);
                        let s = dot * kq_scale;
                        let vh = &st.v[ik * HD..ik * HD + HD];
                        if s > m {
                            let ms = (m - s).exp();
                            m = s;
                            for i in 0..HD {
                                vkq[i] *= ms;
                            }
                            sum = sum.mul_add(ms, 1.0);
                            for i in 0..HD {
                                vkq[i] += vh[i];
                            }
                        } else {
                            let vs = (s - m).exp();
                            sum = sum.mul_add(1.0, vs);
                            for i in 0..HD {
                                vkq[i] = vs.mul_add(vh[i], vkq[i]);
                            }
                        }
                    }
                    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
                    for i in 0..HD {
                        o[t * NH * HD + h * HD + i] = vkq[i] * inv;
                    }
                }
            }
        } else {
            for t in 0..t_n {
                for h in 0..NH {
                    let qh = &q[t * NH * HD + h * HD..t * NH * HD + (h + 1) * HD];
                    let mut best = f32::NEG_INFINITY;
                    let mut logits = vec![0f32; sel[t].len()];
                    for (n, &ik) in sel[t].iter().enumerate() {
                        let mut s = 0f32;
                        for i in 0..HD {
                            s += qh[i] * st.k[ik * HD + i];
                        }
                        s *= kq_scale;
                        logits[n] = s;
                        if s > best {
                            best = s;
                        }
                    }
                    let mut sum = 0f64;
                    let mut exps = vec![0f32; logits.len()];
                    for (n, &s) in logits.iter().enumerate() {
                        let e = ((s - best) as f64).exp();
                        exps[n] = e as f32;
                        sum += e;
                    }
                    for (n, &ik) in sel[t].iter().enumerate() {
                        let p = (exps[n] / sum as f32) as f32;
                        let vh = &st.v[ik * HD..ik * HD + HD];
                        let dst = &mut o[t * NH * HD + h * HD..t * NH * HD + (h + 1) * HD];
                        for i in 0..HD {
                            dst[i] += p * vh[i];
                        }
                    }
                }
            }
        }
        tr.put_l("kqv_out", mtp.layer.il, &o);
        matmul(m, &a.out, &o, self.opts.act)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_mtp(
        &self,
        m: &model::nano::NanoMoe,
        x: &[f32],
        shortcut: &[f32],
        t_n: usize,
        il: usize,
        md: &gguf::Model,
        tr: &mut Trace,
    ) -> Vec<f32> {
        let c = &self.w.cfg;
        let logits = matmul(md, &m.router, shortcut, self.opts.act);
        let mut probs = vec![0f32; logits.len()];
        for (lr, pr) in logits.chunks_exact(NE).zip(probs.chunks_exact_mut(NE)) {
            for (p, &l) in pr.iter_mut().zip(lr) {
                *p = sigmoid(l);
            }
        }
        tr.put_l("ffn_moe_probs", il, &probs);
        let pb = m.probs_b.dequant(md);
        let mut sel = vec![0usize; t_n * NU];
        let mut wts = vec![0f32; t_n * NU];
        for t in 0..t_n {
            let pr = &probs[t * NE..(t + 1) * NE];
            let mut idx: Vec<usize> = (0..NE).collect();
            idx.sort_by(|&x, &y| (pr[y] + pb[y]).total_cmp(&(pr[x] + pb[x])).then(x.cmp(&y)));
            let sum: f32 = idx[..NU].iter().map(|&e| pr[e]).sum();
            let den = sum.max(6.103_515_6e-5);
            for n in 0..NU {
                sel[t * NU + n] = idx[n];
                wts[t * NU + n] = pr[idx[n]] / den * c.expert_scale;
            }
        }
        tr.put_l(
            "ffn_moe_topk",
            il,
            &sel.iter().map(|&e| e as f32).collect::<Vec<_>>(),
        );
        tr.put_l("ffn_moe_weights", il, &wts);
        let latent = matmul(md, &m.latent_down, shortcut, self.opts.act);
        let act = self.opts.act;
        let mut by_e: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (k, &e) in sel.iter().enumerate() {
            by_e.entry(e).or_default().push(k);
        }
        let results: Vec<(Vec<usize>, Vec<f32>)> = by_e
            .into_par_iter()
            .map(|(e, ks)| {
                let xs: Vec<f32> = ks
                    .iter()
                    .flat_map(|&k| latent[(k / NU) * LAT..(k / NU + 1) * LAT].iter().copied())
                    .collect();
                let up = matmul(md, &m.up.expert(e as u64), &xs, act);
                let hn: Vec<f32> = up
                    .iter()
                    .map(|&u| {
                        let t = 16.0 * (u / 16.0).tanh();
                        (t.max(0.0)).powi(2)
                    })
                    .collect();
                (ks, matmul(md, &m.down.expert(e as u64), &hn, act))
            })
            .collect();
        let mut moe_out = vec![0f32; t_n * LAT];
        for (ks, y) in results {
            for (n, &k) in ks.iter().enumerate() {
                let wv = wts[k];
                let src = &y[n * LAT..(n + 1) * LAT];
                for i in 0..LAT {
                    moe_out[(k / NU) * LAT + i] += wv * src[i];
                }
            }
        }
        tr.put_l("ffn_moe_out", il, &moe_out);
        let rn = m.routed_norm.dequant(md);
        let mut lat2 = vec![0f32; t_n * LAT];
        for t in 0..t_n {
            lat2[t * LAT..(t + 1) * LAT].copy_from_slice(&rms_norm(
                &moe_out[t * LAT..(t + 1) * LAT],
                Some(&rn),
                self.eps(),
            ));
        }
        let up = matmul(md, &m.shexp_up, x, self.opts.act);
        let hn: Vec<f32> = up
            .iter()
            .map(|&u| {
                let t = 16.0 * (u / 16.0).tanh();
                (t.max(0.0)).powi(2)
            })
            .collect();
        let sh = matmul(md, &m.shexp_down, &hn, self.opts.act);
        let lu = matmul(md, &m.latent_up, &lat2, self.opts.act);
        sh.iter().zip(&lu).map(|(&a, &b)| a + b).collect()
    }
}

/// Dequantise one row of a tensor by name from `m`.
fn dequant_row(m: &gguf::Model, name: &str, row: u32) -> Vec<f32> {
    let t = m.tensor(name).expect(name);
    quant::dequantize_rows(m, t, row as u64, 1)
}

/// Whole-tensor view from `m`.
fn dequant_view(m: &gguf::Model, name: &str) -> model::View {
    let t = m.tensor(name).expect(name);
    model::View::whole(t)
}
