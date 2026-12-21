//! Push-constant blocks, token-major buffer addresses and row strides of the Nano prefill.

use super::super::*;
use gguf::GgmlType;

/// Worst-case padded pairs of a chunk of at most `t` tokens: each of the 512 experts' runs is
/// padded to 16 pairs.
pub(super) fn max_pairs_for(t: u32) -> u32 {
    (t * NU + NE * 15).next_multiple_of(256)
}

/// Worst-case padded pairs of a chunk of `n` tokens: at most `min(NE, n * NU)` experts are hit.
pub(super) fn pairs_bound(n: u32) -> u32 {
    let slots = n * NU;
    (slots.next_multiple_of(16) + 15 * NE.min(slots)).next_multiple_of(64)
}

/// Worst-case work items: one per expert plus one per 128 pairs of a chunk of at most `t` tokens.
pub(super) fn max_items_for(t: u32) -> u32 {
    NE + (t * NU).div_ceil(128)
}

/// Slots of a chunk of at most `t` tokens, a multiple of 16 for the sort kernel's vector loads.
pub(super) fn max_slots_for(t: u32) -> u32 {
    (t * NU).next_multiple_of(16)
}

// -- push-constant argument structs (mirror the shader blocks byte for byte) -------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct EmbedBArgs {
    pub(super) e: u64,
    pub(super) res: u64,
}
unsafe impl Args for EmbedBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HcReadBArgs {
    pub(super) res: u64,
    pub(super) read: u64,
    pub(super) gamma: u64,
    pub(super) o: u64,
    pub(super) eps: f32,
    pub(super) stride_res: u32,
    pub(super) stride_o: u32,
}
unsafe impl Args for HcReadBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HcWriteBArgs {
    pub(super) res: u64,
    pub(super) mix: u64,
    pub(super) write: u64,
    pub(super) update: u64,
    pub(super) stride_res: u32,
    pub(super) stride_upd: u32,
}
unsafe impl Args for HcWriteBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RmsnormBArgs {
    pub(super) x: u64,
    pub(super) gamma: u64,
    pub(super) y: u64,
    pub(super) n: u32,
    pub(super) eps: f32,
    pub(super) stride_x: u32,
    pub(super) stride_y: u32,
}
unsafe impl Args for RmsnormBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeRouteBArgs {
    pub(super) logits: u64,
    pub(super) probs_b: u64,
    pub(super) ids: u64,
    pub(super) wts: u64,
    pub(super) counts: u64,
    pub(super) stride_logits: u32,
}
unsafe impl Args for MoeRouteBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeCombinePfArgs {
    pub(super) ys: u64,
    pub(super) wts: u64,
    pub(super) map: u64,
    pub(super) o: u64,
    pub(super) cols: u32,
    pub(super) nu: u32,
    pub(super) stride_y: u32,
    pub(super) stride_o: u32,
}
unsafe impl Args for MoeCombinePfArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeHistArgs {
    pub(super) ids: u64,
    pub(super) counts: u64,
    pub(super) slots: u32,
    pub(super) pad: u32,
}
unsafe impl Args for MoeHistArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoePrefixArgs {
    pub(super) counts: u64,
    pub(super) slot_of_pair: u64,
    pub(super) items: u64,
    pub(super) max_pairs: u32,
    pub(super) max_items: u32,
}
unsafe impl Args for MoePrefixArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeScatterArgs {
    pub(super) ids: u64,
    pub(super) counts: u64,
    pub(super) pair_of_slot: u64,
    pub(super) slot_of_pair: u64,
    pub(super) slots: u32,
    pub(super) pad: u32,
}
unsafe impl Args for MoeScatterArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeGatherArgs {
    pub(super) x: u64,
    pub(super) slot_of_pair: u64,
    pub(super) dst: u64,
    pub(super) stride: u32,
    pub(super) pairs: u32,
    pub(super) kg: u32,
    pub(super) nu: u32,
}
unsafe impl Args for MoeGatherArgs {}

/// `inc/gemm_exp.glsl` push block.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PfExpArgs {
    pub(super) w: u64,
    pub(super) w_stride: u64,
    pub(super) items: u64,
    pub(super) b: u64,
    pub(super) c: u64,
    pub(super) row_bytes: u32,
    pub(super) k: u32,
    pub(super) c_stride: u32,
    pub(super) pad: u32,
    pub(super) b_lo: u64,
    pub(super) lut: u64,
}
unsafe impl Args for PfExpArgs {}

// -- scratch layout ----------------------------------------------------------------------------------

/// Token-major buffer addresses (rows padded to 64 for the GEMMs) and the single-token scratch.
#[derive(Clone, Copy)]
pub(super) struct Bufs {
    pub(super) res: u64,
    pub(super) cur: u64,
    pub(super) cur2: u64,
    pub(super) shortcut: u64,
    pub(super) mo: u64,
    pub(super) head: u64,
    pub(super) qkv: u64,
    pub(super) conv: u64,
    pub(super) qn: u64,
    pub(super) kn: u64,
    pub(super) vn: u64,
    pub(super) gbeta: u64,
    pub(super) galpha: u64,
    pub(super) gor: u64,
    pub(super) go: u64,
    pub(super) gy: u64,
    pub(super) aq: u64,
    pub(super) ak: u64,
    pub(super) av: u64,
    pub(super) aik: u64,
    pub(super) aiqb: u64,
    pub(super) awp: u64,
    pub(super) ao: u64,
    pub(super) mm: u64,
    pub(super) mh: u64,
    pub(super) mlogits: u64,
    pub(super) mlat: u64,
    pub(super) mlat2: u64,
    pub(super) mlu: u64,
    pub(super) mshup: u64,
    pub(super) mshh: u64,
    pub(super) msh: u64,
    pub(super) mout: u64,
    pub(super) counts: u64,
    pub(super) ids: u64,
    pub(super) pair_of_slot: u64,
    pub(super) slot_of_pair: u64,
    pub(super) items: u64,
    pub(super) wts: u64,
    pub(super) x16p: u64,
    pub(super) eh16: u64,
    pub(super) eys: u64,
    pub(super) score: u64,
    pub(super) sel: u64,
    pub(super) nsel: u64,
    pub(super) wd: u64,
    pub(super) x16: u64,
}

/// Device address of row `t` of a token-major buffer with `stride` floats per token.
#[allow(dead_code)]
pub(super) fn row(base: u64, t: u32, stride: u32) -> u64 {
    base + t as u64 * stride as u64 * 4
}

impl Bufs {
    /// Translates the offset table from [`super::layout`] to device addresses.
    pub(super) fn at(self, base: u64) -> Bufs {
        Bufs {
            res: base + self.res,
            cur: base + self.cur,
            cur2: base + self.cur2,
            shortcut: base + self.shortcut,
            mo: base + self.mo,
            head: base + self.head,
            qkv: base + self.qkv,
            conv: base + self.conv,
            qn: base + self.qn,
            kn: base + self.kn,
            vn: base + self.vn,
            gbeta: base + self.gbeta,
            galpha: base + self.galpha,
            gor: base + self.gor,
            go: base + self.go,
            gy: base + self.gy,
            aq: base + self.aq,
            ak: base + self.ak,
            av: base + self.av,
            aik: base + self.aik,
            aiqb: base + self.aiqb,
            awp: base + self.awp,
            ao: base + self.ao,
            mm: base + self.mm,
            mh: base + self.mh,
            mlogits: base + self.mlogits,
            mlat: base + self.mlat,
            mlat2: base + self.mlat2,
            mlu: base + self.mlu,
            mshup: base + self.mshup,
            mshh: base + self.mshh,
            msh: base + self.msh,
            mout: base + self.mout,
            counts: base + self.counts,
            ids: base + self.ids,
            pair_of_slot: base + self.pair_of_slot,
            slot_of_pair: base + self.slot_of_pair,
            items: base + self.items,
            wts: base + self.wts,
            x16p: base + self.x16p,
            eh16: base + self.eh16,
            eys: base + self.eys,
            score: base + self.score,
            sel: base + self.sel,
            nsel: base + self.nsel,
            wd: base + self.wd,
            x16: base + self.x16,
        }
    }
}

/// Routed-expert GEMM pipelines per GGUF expert type the trunk uses.
pub(super) type ExpKernels = (Vec<(GgmlType, Kernel)>, Vec<(GgmlType, Kernel)>);

/// Routed-expert GEMM pipelines: `up` fuses relu^2 and writes packed f16 tiles (the down input),
/// `down` writes the f32 expert outputs. One pipeline per GGUF expert type the trunk uses.
pub(super) fn exp_kernels(gpu: &Gpu) -> Result<ExpKernels> {
    let mut up = Vec::new();
    let mut down = Vec::new();
    for (ty, name, spv, r2p, r2p_spv) in [
        (
            GgmlType::IQ4_XS,
            "gemm_exp_iq4_xs",
            kernels::GEMM_EXP_IQ4_XS,
            "gemm_exp_r2p_iq4_xs",
            kernels::GEMM_EXP_R2P_IQ4_XS,
        ),
        (
            GgmlType::IQ3_S,
            "gemm_exp_iq3_s",
            kernels::GEMM_EXP_IQ3_S,
            "gemm_exp_r2p_iq3_s",
            kernels::GEMM_EXP_R2P_IQ3_S,
        ),
        (
            GgmlType::IQ3_XXS,
            "gemm_exp_iq3_xxs",
            kernels::GEMM_EXP_IQ3_XXS,
            "gemm_exp_r2p_iq3_xxs",
            kernels::GEMM_EXP_R2P_IQ3_XXS,
        ),
        (
            GgmlType::IQ2_S,
            "gemm_exp_iq2_s",
            kernels::GEMM_EXP_IQ2_S,
            "gemm_exp_r2p_iq2_s",
            kernels::GEMM_EXP_R2P_IQ2_S,
        ),
        (
            GgmlType::IQ2_XS,
            "gemm_exp_iq2_xs",
            kernels::GEMM_EXP_IQ2_XS,
            "gemm_exp_r2p_iq2_xs",
            kernels::GEMM_EXP_R2P_IQ2_XS,
        ),
        (
            GgmlType::IQ2_XXS,
            "gemm_exp_iq2_xxs",
            kernels::GEMM_EXP_IQ2_XXS,
            "gemm_exp_r2p_iq2_xxs",
            kernels::GEMM_EXP_R2P_IQ2_XXS,
        ),
        (
            GgmlType::IQ1_S,
            "gemm_exp_iq1_s",
            kernels::GEMM_EXP_IQ1_S,
            "gemm_exp_r2p_iq1_s",
            kernels::GEMM_EXP_R2P_IQ1_S,
        ),
    ] {
        up.push((ty, gpu.kernel(r2p, r2p_spv, 32, &[4])?));
        down.push((ty, gpu.kernel(name, spv, 32, &[0, 4, 0])?));
    }
    Ok((up, down))
}

impl super::NanoPrefill<'_> {
    /// Destroys the prefill pipelines and buffers ([`NanoDecoder::destroy`]).
    pub(crate) fn destroy(self, gpu: &Gpu) {
        self.gemm.destroy(gpu);
        gpu.free(self.arena.buffer);
        gpu.free(self.emb);
        gpu.free(self.pos);
        for k in [
            self.embed_b,
            self.hc_read_b,
            self.hc_write_b,
            self.hc_write_b_f32,
            self.rmsnorm_b,
            self.route_b,
            self.combine_pf,
            self.gather,
            self.gdn_conv_b,
            self.gdn_ring_b,
            self.gdn_prep_b,
            self.gdn_delta_b,
            self.gdn_norm_b,
            self.attn_score_wmma,
            self.attn_topk_b,
            self.moe_hist,
            self.moe_prefix,
            self.moe_scatter,
        ] {
            gpu.destroy_kernel(k);
        }
        for ks in [self.attn_prep_b, self.attn_wmma] {
            for k in ks {
                gpu.destroy_kernel(k);
            }
        }
        for (_, k) in self.exp_up.into_iter().chain(self.exp_down) {
            gpu.destroy_kernel(k);
        }
    }
}
