//! The Looped-Qwen4 adapter (alesha-v3) on the decode path: the workspace entry and the cross-pass
//! mixers as kernels ([`kernels/loop_*.comp`]), the per-pass gates folded at load time
//! ([`model::looped::LoopAdapter`]), and the per-pass state slots.
//!
//! Per token with T passes: pass 0 runs the stock layers 0..core_end; every extra pass p
//! reseeds the residual from the anchor (the residual entering the core) and the previous pass's
//! core exit, runs the core layers with their own GDN state and attention cache, and the coda runs
//! once. The orchestration lives in [`super::step`]'s recording; this module holds the weights,
//! the scratch, the state slots and the recording of the loop ops.

use super::*;
use model::looped::LoopAdapter;

/// Args of `kernels/loop_gnorm2.comp`: the entry's two per-stream RMS norms.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoopGnorm2Args {
    mprev: u64,
    norm_s: u64,
    ns: u64, // [ns | na], 16384 floats
    anchor: u64,
    norm_a: u64,
}
unsafe impl Args for LoopGnorm2Args {}

/// Args of `kernels/loop_gnorm1.comp`: the mixer's one per-stream RMS norm.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoopGnorm1Args {
    mprev: u64,
    norm: u64,
    ns: u64, // 8192 floats
}
unsafe impl Args for LoopGnorm1Args {}

/// Args of `kernels/loop_proj_a.comp`: `tmp = A x` (WIDTH a specialization constant).
#[repr(C)]
#[derive(Clone, Copy)]
struct LoopProjArgs {
    a: u64,
    x: u64,
    tmp: u64,
}
unsafe impl Args for LoopProjArgs {}

/// Args of `kernels/loop_entry.comp`: the gated stream combine into `out`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoopEntryArgs {
    anchor: u64,
    ns: u64,
    b: u64,
    tmp: u64,
    gs: u64,
    gm: u64,
    outv: u64,
}
unsafe impl Args for LoopEntryArgs {}

/// Args of `kernels/loop_mix.comp`: the in-place mixer combine on `h`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoopMixArgs {
    h: u64,
    b: u64,
    tmp: u64,
    g: u64,
    dk: u64,
}
unsafe impl Args for LoopMixArgs {}

/// One cross-pass mixer's device weights (f32), addresses into [`Looped::wbuf`].
#[derive(Clone, Copy)]
struct LoopMixW {
    norm: u64, // [8192]
    a: u64,    // [128, 8192]
    b: u64,    // [8192, 128]
    g: u64,    // [(T-1), 8192] tanh-folded gamma
    dk: u64,   // [(T-1), 8192] tanh-folded delta_kappa
}

pub struct Looped {
    pub passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    /// The host-side adapter (the golden math, the prefill path, the gate rows).
    pub adapter: LoopAdapter,
    norm_s: u64,
    norm_a: u64,
    entry_a: u64, // [128, 16384]
    entry_b: u64, // [8192, 128]
    gs: u64,      // [(T-1), 8192] folded state gates
    gm: u64,      // [(T-1), 8192] folded mix gates
    mix: Vec<LoopMixW>,
    k_gnorm2: Kernel,
    k_gnorm1: Kernel,
    k_proj_entry: Kernel,
    k_proj_mix: Kernel,
    k_entry: Kernel,
    k_mix: Kernel,
    /// The uploaded weights (one device buffer).
    wbuf: Buffer,
    /// scratch (f32): the anchor and the previous pass's core exit, the entry's [ns | na],
    /// the mixer's ns, the rank-128 projections. The decode step uses these one-token buffers;
    /// prefill dispatches the same kernels over its own token-major scratch.
    pub anchor: u64,
    pub mprev: u64,
    pub nsx: u64,
    pub nsm: u64,
    pub tmp: u64,
    /// Per core GDN layer (in ascending order), per extra pass (1..T): the state slot address.
    gdn: Vec<u64>,
    /// Per core attention layer (in ascending order), per extra pass (1..T): its own cache.
    attn: Vec<AttnCache>,
}

impl Looped {
    /// `gdn_slots`: the extra GDN state slots of the core's GDN layers (ascending, `(T-1)` each);
    /// `attn_caches`: the extra caches of the core's attention layers (ascending, `(T-1)` each);
    /// `scratch`: (anchor, mprev, nsx [16384], nsm [8192], tmp [128]) device addresses.
    pub fn new(
        gpu: &Gpu,
        adapter: LoopAdapter,
        gdn_slots: Vec<u64>,
        attn_caches: Vec<AttnCache>,
        scratch: (u64, u64, u64, u64, u64),
    ) -> Result<Looped> {
        let passes = adapter.passes;
        let hd = adapter.hd();
        let re = adapter.rank_entry;
        let rm = adapter.rank_mix;
        let np = passes - 1;
        // the flat weight layout (f32 counts): entry, then the mixers in ascending layer order
        let norm_s = 0usize;
        let norm_a = norm_s + hd;
        let entry_a = norm_a + hd;
        let entry_b = entry_a + re * 2 * hd;
        let gs = entry_b + hd * re;
        let gm = gs + np * hd;
        let mix_bytes = hd + rm * hd + hd * rm + 2 * np * hd;
        let mut mix = Vec::with_capacity(adapter.mixers.len());
        let mut base = gm + np * hd;
        for _ in adapter.mixers.iter() {
            mix.push((
                base,
                base + hd,
                base + hd + rm * hd,
                base + hd + rm * hd + hd * rm,
                base + hd + rm * hd + hd * rm + np * hd,
            ));
            base += mix_bytes;
        }
        let total = base;
        let mut data = vec![0f32; total];
        data[norm_s..norm_a].copy_from_slice(&adapter.norm_s);
        data[norm_a..entry_a].copy_from_slice(&adapter.norm_a);
        data[entry_a..entry_b].copy_from_slice(&adapter.entry_a);
        data[entry_b..gs].copy_from_slice(&adapter.entry_b);
        for (i, p) in adapter.gs.iter().enumerate() {
            let o = gs + i * hd;
            data[o..o + hd].copy_from_slice(p);
        }
        for (i, p) in adapter.gm.iter().enumerate() {
            let o = gm + i * hd;
            data[o..o + hd].copy_from_slice(p);
        }
        for (i, m) in adapter.mixers.iter().enumerate() {
            let (norm, a, b, g, dk) = mix[i];
            data[norm..a].copy_from_slice(&m.norm);
            data[a..b].copy_from_slice(&m.a);
            data[b..g].copy_from_slice(&m.b);
            for (p, row) in m.g.iter().enumerate() {
                let o = g + p * hd;
                data[o..o + hd].copy_from_slice(row);
            }
            for (p, row) in m.dk.iter().enumerate() {
                let o = dk + p * hd;
                data[o..o + hd].copy_from_slice(row);
            }
        }
        let bytes = total as u64 * 4;
        let wbuf = gpu.buffer(Heap::Device, bytes)?;
        // Kernel arguments are device addresses, not offsets into the weight buffer.
        let base = wbuf.addr;
        let byte = |f: usize| base + f as u64 * 4;
        let mix: Vec<LoopMixW> = mix
            .into_iter()
            .map(|(norm, a, b, g, dk)| LoopMixW {
                norm: byte(norm),
                a: byte(a),
                b: byte(b),
                g: byte(g),
                dk: byte(dk),
            })
            .collect();
        {
            let raw: &[u8] =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, total * 4) };
            let mut st = Staging::new(gpu, bytes)?;
            let r = st.upload(gpu, &wbuf, 0, raw).and_then(|()| st.flush(gpu));
            st.destroy(gpu);
            r?;
        }
        let k_gnorm2 = gpu.kernel("loop_gnorm2", kernels::LOOP_GNORM2, 32, &[])?;
        let k_gnorm1 = gpu.kernel("loop_gnorm1", kernels::LOOP_GNORM1, 32, &[])?;
        let k_proj_entry = gpu.kernel("loop_proj_a", kernels::LOOP_PROJ_A, 32, &[2 * hd as u32])?;
        let k_proj_mix = gpu.kernel("loop_proj_a", kernels::LOOP_PROJ_A, 32, &[hd as u32])?;
        let k_entry = gpu.kernel("loop_entry", kernels::LOOP_ENTRY, 32, &[])?;
        let k_mix = gpu.kernel("loop_mix", kernels::LOOP_MIX, 32, &[])?;
        Ok(Looped {
            passes,
            core_start: adapter.core_start,
            core_end: adapter.core_end,
            adapter,
            norm_s: byte(norm_s),
            norm_a: byte(norm_a),
            entry_a: byte(entry_a),
            entry_b: byte(entry_b),
            gs: byte(gs),
            gm: byte(gm),
            mix,
            k_gnorm2,
            k_gnorm1,
            k_proj_entry,
            k_proj_mix,
            k_entry,
            k_mix,
            wbuf,
            anchor: scratch.0,
            mprev: scratch.1,
            nsx: scratch.2,
            nsm: scratch.3,
            tmp: scratch.4,
            gdn: gdn_slots,
            attn: attn_caches,
        })
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [
            self.k_gnorm2,
            self.k_gnorm1,
            self.k_proj_entry,
            self.k_proj_mix,
            self.k_entry,
            self.k_mix,
        ] {
            gpu.destroy_kernel(k);
        }
        gpu.free(self.wbuf);
    }

    /// The number of core GDN layers (ascending) and core attention layers (ascending).
    fn core_counts(&self) -> (usize, usize) {
        let ng = (self.core_start..self.core_end)
            .filter(|&i| !is_attn(i))
            .count();
        (ng, (self.core_end - self.core_start) - ng)
    }

    /// The state slot of the core GDN layer `il` at extra pass `p` (1..T).
    pub fn gdn_addr(&self, il: usize, pass: usize) -> u64 {
        let (ng, _) = self.core_counts();
        let mut i = 0;
        for l in self.core_start..self.core_end {
            if !is_attn(l) {
                if l == il {
                    return self.gdn[i * (self.passes - 1) + pass - 1];
                }
                i += 1;
            }
        }
        debug_assert!(i < ng);
        unreachable!("layer {il} is not a core GDN layer")
    }

    /// The cache of the core attention layer `il` at extra pass `p` (1..T).
    pub fn attn_cache(&self, il: usize, pass: usize) -> &AttnCache {
        let (_, na) = self.core_counts();
        let mut i = 0;
        for l in self.core_start..self.core_end {
            if is_attn(l) {
                if l == il {
                    return &self.attn[i * (self.passes - 1) + pass - 1];
                }
                i += 1;
            }
        }
        debug_assert!(i < na);
        unreachable!("layer {il} is not a core attention layer")
    }

    fn mix_w(&self, il: usize) -> LoopMixW {
        let i = self
            .adapter
            .mixer_layers
            .iter()
            .position(|&l| l == il)
            .unwrap_or_else(|| panic!("layer {il} has no cross-pass mixer"));
        self.mix[i]
    }

    /// The workspace entry of extra pass `p` (1..T): reads the anchor and mprev snapshots
    /// (token-major `[n][8192]`), writes h to `res_out` (`[n][8192]`). `n = 1` is the decode step's
    /// one-token scratch; a prefill chunk spreads the tokens over grid y.
    #[allow(clippy::too_many_arguments)]
    pub fn record_entry(
        &self,
        r: &mut Recorder<'_>,
        p: usize,
        n: u32,
        anchor: u64,
        mprev: u64,
        nsx: u64,
        tmp: u64,
        res_out: u64,
    ) {
        let g = (p - 1) * 8192 * 4;
        r.dispatch(
            &self.k_gnorm2,
            [4, n, 1],
            &LoopGnorm2Args {
                mprev,
                norm_s: self.norm_s,
                ns: nsx,
                anchor,
                norm_a: self.norm_a,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_proj_entry,
            [self.adapter.rank_entry as u32, n, 1],
            &LoopProjArgs {
                a: self.entry_a,
                x: nsx,
                tmp,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_entry,
            [4, n, 1],
            &LoopEntryArgs {
                anchor,
                ns: nsx,
                b: self.entry_b,
                tmp,
                gs: self.gs + g as u64,
                gm: self.gm + g as u64,
                outv: res_out,
            },
        );
    }

    /// The cross-pass mixer of core layer `il` at extra pass `p` (1..T), in place on `h`
    /// (`[n][8192]`): reads the mprev snapshot (`[n][8192]`), the mixer's ns (`[n][8192]`)
    /// and the rank-128 projection (`[n][128]`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_mixer(
        &self,
        r: &mut Recorder<'_>,
        il: usize,
        p: usize,
        n: u32,
        mprev: u64,
        nsm: u64,
        tmp: u64,
        h: u64,
    ) {
        let m = self.mix_w(il);
        let g = (p - 1) * 8192 * 4;
        r.dispatch(
            &self.k_gnorm1,
            [4, n, 1],
            &LoopGnorm1Args {
                mprev,
                norm: m.norm,
                ns: nsm,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_proj_mix,
            [self.adapter.rank_mix as u32, n, 1],
            &LoopProjArgs {
                a: m.a,
                x: nsm,
                tmp,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_mix,
            [4, n, 1],
            &LoopMixArgs {
                h,
                b: m.b,
                tmp,
                g: m.g + g as u64,
                dk: m.dk + g as u64,
            },
        );
    }
}

/// The number of core passes T the looped adapter runs (0 = no adapter): `AMD_ENGINE_LOOP` is the
/// adapter GGUF's path, `AMD_ENGINE_LOOP_PASSES` the passes (default 3), as in [`super::build`].
pub(in crate::decode) fn loop_passes() -> usize {
    std::env::var("AMD_ENGINE_LOOP")
        .ok()
        .filter(|s| !s.is_empty())
        .map_or(0, |_| {
            std::env::var("AMD_ENGINE_LOOP_PASSES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3)
        })
}
