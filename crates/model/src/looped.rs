//! The Looped-Qwen4-35B-A3B adapter (alesha-v3 format, Titus's loopedqwen export;
//! `sliderforthewin/Looped-Qwen4-35B-A3B`, `ckpt_best_alesha_v3.safetensors`).
//!
//! The adapter loops the core layers [core_start, core_end) = [12, 28) T times per token.
//! Pass 0 runs the stock model; every extra pass p = 1..T-1:
//!
//! - the workspace entry reseeds the residual from the anchor (the residual entering layer 12)
//!   and the previous pass's core exit:
//!   `ns = gnorm(mprev, norm_s)`, `na = gnorm(anchor, norm_a)` (RMSNorm per token and stream, eps 1e-6),
//!   `d = entry_b (entry_a [ns | na])` (rank 128),
//!   `h = anchor + gs (ŝ - anchor) + gm d ds` with `ŝ = ns · rms(anchor) / rms(ns)` when
//!   `s_hat_rms` (the checkpoint's `s_hat_mode: rms_match`), `ds = rms(anchor) / rms(d)` when
//!   `delta_rms` (the checkpoint's `delta_rms_match: true`); every rms per (token, stream).
//! - the core layers that have a mixer (15, 19, 23, 27 — the full-attention boundary layers) first run
//!   `d = mix_b (mix_a (gnorm(mprev, norm)))`, `h = h + dk h + g d ds` with `ds = rms(h)/rms(d)`;
//! - each core layer then runs on `h` with its stock weights; `mprev` is the pass's core exit.
//!
//! The gates fold per pass as `tanh(base + pass[slot(p-1)] + rem[slot(T-1-p)])` with the slot
//! clamped to `T_max - 2` (`gs` always through tanh; `gm`, `g`, `dk` through tanh when `delta_rms`),
//! folded here at load time. Every `lora_b` of the checkpoint is zero (verified by
//! `tools/loop/make_loop_gguf.py`), so the adapter's LoRAs are no-ops and no LoRA hooks are needed.
//!
//! The math follows Strata's `engine/src/q4lite/q4_loop.{hpp,cu}` (`qwen4-titus-loop` branch,
//! `load_v3` / `entry3` / `mixer3`), ported from their Talus fork.

use gguf::{GgmlType, Model};

use crate::{Error, Result};

/// One cross-pass mixer of a core layer (the checkpoint's `core_steps.<i>.mixer.*`).
#[derive(Debug, Clone)]
pub struct LoopMixer {
    pub il: usize,
    pub norm: Vec<f32>,    // [hc*D]
    pub a: Vec<f32>,       // [rank, hc*D]
    pub b: Vec<f32>,       // [hc*D, rank]
    pub g: Vec<Vec<f32>>,  // [T-1][hc*D], tanh-folded gamma
    pub dk: Vec<Vec<f32>>, // [T-1][hc*D], tanh-folded delta_kappa
}

/// The loaded adapter with the per-pass gates folded.
#[derive(Debug, Clone)]
pub struct LoopAdapter {
    pub passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub mixer_layers: Vec<usize>,
    pub s_hat_rms: bool,
    pub delta_rms: bool,
    pub d: usize,
    pub hc: usize,
    pub rank_entry: usize,
    pub rank_mix: usize,
    // the workspace entry
    pub norm_s: Vec<f32>,  // [hc*D]
    pub norm_a: Vec<f32>,  // [hc*D]
    pub entry_a: Vec<f32>, // [rank_entry, 2*hc*D]
    pub entry_b: Vec<f32>, // [hc*D, rank_entry]
    pub gs: Vec<Vec<f32>>, // [T-1][hc*D], tanh-folded state gate
    pub gm: Vec<Vec<f32>>, // [T-1][hc*D], tanh-folded mix gate
    // the mixers, in ascending layer order
    pub mixers: Vec<LoopMixer>,
}

impl LoopAdapter {
    pub fn hd(&self) -> usize {
        self.hc * self.d
    }
    pub fn is_core(&self, il: usize) -> bool {
        il >= self.core_start && il < self.core_end
    }
    pub fn mixer(&self, il: usize) -> Option<&LoopMixer> {
        self.mixers.iter().find(|m| m.il == il)
    }

    /// Load `path` (the GGUF from `tools/loop/make_loop_gguf.py`) for `passes` core passes (2..=8,
    /// the checkpoint is trained for 3). `n_layer` = the trunk's layer count (40).
    pub fn load(model: &Model, passes: usize, n_layer: usize) -> Result<LoopAdapter> {
        if !(2..=8).contains(&passes) {
            return Err(Error("--loop-passes must be 2..=8 for a v3 adapter".into()));
        }
        let u =
            |k: &str| -> Result<u64> { model.kv_u64(k).map_err(|e| Error(format!("{k}: {e}"))) };
        let hc = u("loop.hc_count")? as usize;
        let d = u("loop.hidden_size")? as usize;
        let c0 = u("loop.core_start")? as usize;
        let c1 = u("loop.core_end")? as usize;
        let t_max = u("loop.t_max")? as usize;
        let rank_entry = u("loop.entry_rank")? as usize;
        let rank_mix = u("loop.mixer_rank")? as usize;
        if model.kv_str("loop.mode")? != "gated_workspace" {
            return Err(Error("loop: only mode gated_workspace is supported".into()));
        }
        if model.kv_str("loop.mixer_source")? != "core_exit" {
            return Err(Error(
                "loop: only mixer_source core_exit is supported".into(),
            ));
        }
        if model
            .kv("loop.cd_omega")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            != 0.0
        {
            return Err(Error(
                "loop: LoopCD (loop.cd_omega != 0) is not supported".into(),
            ));
        }
        let s_hat_rms = model
            .kv("loop.s_hat_rms")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let delta_rms = model
            .kv("loop.delta_rms_match")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mixer_layers: Vec<usize> = model
            .kv("loop.mixer_layers")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect())
            .unwrap_or_default();
        if hc != 4 || d != 2048 {
            return Err(Error(format!(
                "loop: adapter is for hc {hc} x D {d}, this engine runs 4 x 2048"
            )));
        }
        if c0 < 1 || c1 <= c0 || c1 > n_layer {
            return Err(Error(format!(
                "loop: core [{c0}, {c1}) does not fit {n_layer} layers"
            )));
        }
        if !mixer_layers.iter().all(|&l| l >= c0 && l < c1) {
            return Err(Error("loop: a mixer layer is outside the core".into()));
        }

        let hd = hc * d;
        // tensor reader: F32 only, shape-checked; `None` rows = take the tensor's own row count
        let read = |name: &str, want: &[Option<usize>]| -> Result<Vec<f32>> {
            let t = model
                .tensor(name)
                .ok_or_else(|| Error(format!("loop: missing tensor {name}")))?;
            if t.ty != GgmlType::F32 {
                return Err(Error(format!("loop: {name} is not F32")));
            }
            let dims: Vec<usize> = t.dims.iter().map(|&x| x as usize).collect();
            let check: Vec<Option<usize>> = want.to_vec();
            if dims.len() != check.len() {
                return Err(Error(format!(
                    "loop: {name} rank {} , expected {}",
                    dims.len(),
                    check.len()
                )));
            }
            for (i, (dd, w)) in dims.iter().zip(check.iter()).enumerate() {
                if let Some(w) = w
                    && *dd != *w
                {
                    return Err(Error(format!("loop: {name} dim {i} is {dd}, expected {w}")));
                }
            }
            let bytes = model.data(t);
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };

        // 1. the workspace entry
        let norm_s = read("workspace_entry.norm_s.weight", &[Some(hd)])?;
        let norm_a = read("workspace_entry.norm_a.weight", &[Some(hd)])?;
        let entry_a = read("workspace_entry.entry_a", &[Some(rank_entry), Some(2 * hd)])?;
        let entry_b = read("workspace_entry.entry_b", &[Some(hd), Some(rank_entry)])?;
        let g_state_base = read("workspace_entry.g_state_base", &[Some(hd)])?;
        let g_mix_base = read("workspace_entry.g_mix_base", &[Some(hd)])?;
        // the gate rows: [n, hd] with n >= T_max - 1; only the clamped slots are read
        let g_state_pass = read("workspace_entry.g_state_pass", &[None, Some(hd)])?;
        let g_state_rem = read("workspace_entry.g_state_rem", &[None, Some(hd)])?;
        let g_mix_pass = read("workspace_entry.g_mix_pass", &[None, Some(hd)])?;
        let g_mix_rem = read("workspace_entry.g_mix_rem", &[None, Some(hd)])?;

        // slot clamp: idx clamped to [0, min(n - 1, T_max - 2)] (Strata load_v3)
        let max_slot = t_max.saturating_sub(2);
        let slot = |idx: usize, n: usize| -> usize { idx.min(n.saturating_sub(1)).min(max_slot) };
        // fold(base, pass, rem) for extra pass p: tanh(base + pass[slot(p-1)] + rem[slot(T-1-p)])
        let fold = |base: &[f32], pass: &[f32], rem: &[f32], p: usize, th: bool| -> Vec<f32> {
            let pi = slot(p - 1, pass.len() / hd);
            let ri = slot(passes - 1 - p, rem.len() / hd);
            let mut out = base.to_vec();
            for j in 0..hd {
                out[j] += pass[pi * hd + j] + rem[ri * hd + j];
                if th {
                    out[j] = out[j].tanh();
                }
            }
            out
        };
        let mut gs = Vec::new();
        let mut gm = Vec::new();
        for p in 1..passes {
            gs.push(fold(&g_state_base, &g_state_pass, &g_state_rem, p, true));
            gm.push(fold(&g_mix_base, &g_mix_pass, &g_mix_rem, p, delta_rms));
        }

        // 2. the cross-pass mixers (core_steps.<i>.mixer.*, i = layer - core_start)
        let mut mixers = Vec::new();
        for l in &mixer_layers {
            let i = l - c0;
            let px = format!("core_steps.{i}.mixer.");
            let norm = read(&format!("{px}norm.weight"), &[Some(hd)])?;
            let a = read(&format!("{px}mix_a"), &[Some(rank_mix), Some(hd)])?;
            let b = read(&format!("{px}mix_b"), &[Some(hd), Some(rank_mix)])?;
            let gamma = read(&format!("{px}gamma"), &[Some(hd)])?;
            let gamma_pass = read(&format!("{px}gamma_pass"), &[None, Some(hd)])?;
            let gamma_rem = read(&format!("{px}gamma_rem"), &[None, Some(hd)])?;
            let dk = read(&format!("{px}delta_kappa"), &[Some(hd)])?;
            let dk_pass = read(&format!("{px}dkappa_pass"), &[None, Some(hd)])?;
            let dk_rem = read(&format!("{px}dkappa_rem"), &[None, Some(hd)])?;
            let mut g = Vec::new();
            let mut dkk = Vec::new();
            for p in 1..passes {
                g.push(fold(&gamma, &gamma_pass, &gamma_rem, p, delta_rms));
                dkk.push(fold(&dk, &dk_pass, &dk_rem, p, delta_rms));
            }
            mixers.push(LoopMixer {
                il: *l,
                norm,
                a,
                b,
                g,
                dk: dkk,
            });
        }

        Ok(LoopAdapter {
            passes,
            core_start: c0,
            core_end: c1,
            mixer_layers,
            s_hat_rms,
            delta_rms,
            d,
            hc,
            rank_entry,
            rank_mix,
            norm_s,
            norm_a,
            entry_a,
            entry_b,
            gs,
            gm,
            mixers,
        })
    }

    /// The workspace entry of extra pass `p` (1..passes) for one token: `h` [hc*D] from the anchor and
    /// the previous pass's core exit `mprev` [hc*D]. In place on `h`'s copy.
    pub fn entry(&self, p: usize, anchor: &[f32], mprev: &[f32], h: &mut [f32]) {
        let (d, hc) = (self.d, self.hc);
        let hd = self.hd();
        let pi = p - 1;
        let mut ns = vec![0f32; hd];
        let mut na = vec![0f32; hd];
        gnorm(mprev, &self.norm_s, &mut ns, d, hc);
        gnorm(anchor, &self.norm_a, &mut na, d, hc);
        // d = entry_b (entry_a [ns | na])
        let mut tmp = vec![0f32; self.rank_entry];
        for r in 0..self.rank_entry {
            let ar = &self.entry_a[r * 2 * hd..(r + 1) * 2 * hd];
            let mut acc = 0f32;
            for k in 0..hd {
                acc += ns[k] * ar[k] + na[k] * ar[hd + k];
            }
            tmp[r] = acc;
        }
        let mut delta = vec![0f32; hd];
        for j in 0..hd {
            let br = &self.entry_b[j * self.rank_entry..(j + 1) * self.rank_entry];
            let mut acc = 0f32;
            for r in 0..self.rank_entry {
                acc += tmp[r] * br[r];
            }
            delta[j] = acc;
        }
        // stream combine (entry): h = anchor + gs (ŝ - anchor) + gm delta ds
        for c in 0..hc {
            let off = c * d;
            let gs = &self.gs[pi][off..off + d];
            let gm = &self.gm[pi][off..off + d];
            let mut sb = 0f32;
            let mut sn = 0f32;
            let mut sd = 0f32;
            for i in 0..d {
                sb += anchor[off + i] * anchor[off + i];
                sn += ns[off + i] * ns[off + i];
                sd += delta[off + i] * delta[off + i];
            }
            let rb = (sb / d as f32 + EPS).sqrt();
            let sh = if self.s_hat_rms {
                rb / (sn / d as f32 + EPS).sqrt()
            } else {
                rb
            };
            let ds = if self.delta_rms {
                rb / (sd / d as f32 + EPS).sqrt()
            } else {
                1.0
            };
            for i in 0..d {
                let idx = off + i;
                h[idx] =
                    anchor[idx] + gs[i] * (ns[idx] * sh - anchor[idx]) + gm[i] * delta[idx] * ds;
            }
        }
    }

    /// The cross-pass mixer of core layer `il` on extra pass `p` for one token, in place on `h` [hc*D]
    /// from the previous pass's core exit `mprev`.
    pub fn mix(&self, m: &LoopMixer, p: usize, mprev: &[f32], h: &mut [f32]) {
        let (d, hc) = (self.d, self.hc);
        let hd = self.hd();
        let pi = p - 1;
        let mut ns = vec![0f32; hd];
        gnorm(mprev, &m.norm, &mut ns, d, hc);
        let mut tmp = vec![0f32; self.rank_mix];
        for r in 0..self.rank_mix {
            let ar = &m.a[r * hd..(r + 1) * hd];
            let mut acc = 0f32;
            for k in 0..hd {
                acc += ns[k] * ar[k];
            }
            tmp[r] = acc;
        }
        let mut delta = vec![0f32; hd];
        for j in 0..hd {
            let br = &m.b[j * self.rank_mix..(j + 1) * self.rank_mix];
            let mut acc = 0f32;
            for r in 0..self.rank_mix {
                acc += tmp[r] * br[r];
            }
            delta[j] = acc;
        }
        // stream combine (mixer): h = h + dk h + g delta ds
        for c in 0..hc {
            let off = c * d;
            let g = &m.g[pi][off..off + d];
            let dk = &m.dk[pi][off..off + d];
            let mut sb = 0f32;
            let mut sd = 0f32;
            for i in 0..d {
                sb += h[off + i] * h[off + i];
                sd += delta[off + i] * delta[off + i];
            }
            let rb = (sb / d as f32 + EPS).sqrt();
            let ds = if self.delta_rms {
                rb / (sd / d as f32 + EPS).sqrt()
            } else {
                1.0
            };
            for i in 0..d {
                let idx = off + i;
                h[idx] = h[idx] + dk[i] * h[idx] + g[i] * delta[idx] * ds;
            }
        }
    }
}

/// The loop ops' RMSNorm epsilon (Strata hardcodes 1e-6 in every loop kernel).
pub const EPS: f32 = 1e-6;

/// `out[c*d..] = x[c*d..] * rsqrt(mean(x²) + eps) * w[c*d..]` per stream.
fn gnorm(x: &[f32], w: &[f32], out: &mut [f32], d: usize, hc: usize) {
    for c in 0..hc {
        let off = c * d;
        let mut s = 0f32;
        for i in 0..d {
            let v = x[off + i];
            s += v * v;
        }
        let inv = 1.0 / (s / d as f32 + EPS).sqrt();
        for i in 0..d {
            out[off + i] = x[off + i] * inv * w[off + i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_clamp_matches_strata() {
        // max_slot = T_max - 2; slot(idx, n) = min(idx, min(n-1, max_slot)), floor 0
        let t_max = 3usize;
        let max_slot = t_max - 2;
        let slot = |idx: usize, n: usize| -> usize { idx.min(n - 1).min(max_slot) };
        // passes = 3: pass rows used are p-1 in {0, 1}; rem rows T-1-p in {1, 0}
        assert_eq!(slot(0, 7), 0);
        assert_eq!(slot(1, 7), 1);
        assert_eq!(slot(2, 7), 1); // clamped to max_slot = 1
        assert_eq!(slot(0, 1), 0);
    }

    #[test]
    fn fold_is_tanh_of_base_plus_slots() {
        let hd = 4usize;
        let base = vec![0.5f32; hd];
        let pass = vec![0.1f32; 2 * hd]; // rows 0, 1
        let rem = vec![0.2f32; 2 * hd];
        let fold = |p: usize, th: bool| -> Vec<f32> {
            let pi = (p - 1).min(1);
            let ri = (3 - 1 - p).min(1);
            let mut out = base.clone();
            for j in 0..hd {
                out[j] += pass[pi * hd + j] + rem[ri * hd + j];
                if th {
                    out[j] = out[j].tanh();
                }
            }
            out
        };
        // p = 1: pass row 0, rem row 1 → 0.5 + 0.1 + 0.2 = 0.8
        let v = fold(1, false);
        assert!((v[0] - 0.8).abs() < 1e-6);
        // p = 2: pass row 1, rem row 0 → same sum here
        let v = fold(2, false);
        assert!((v[0] - 0.8).abs() < 1e-6);
        let v = fold(1, true);
        assert!((v[0] - 0.8f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn gnorm_normalises_per_stream() {
        let d = 4usize;
        let x = [1f32, 2f32, 3f32, 4f32, 5f32, 5f32, 5f32, 5f32];
        let w = [1f32; 8];
        let mut out = [0f32; 8];
        gnorm(&x, &w, &mut out, d, 2);
        let m0: f32 = 30.0 / 4.0; // mean of 1, 2, 3, 4
        assert!((out[0] - 1.0 / m0.sqrt()).abs() < 1e-6);
        let m1: f32 = 25.0;
        assert!((out[4] - 5.0 / m1.sqrt()).abs() < 1e-6);
    }
}
