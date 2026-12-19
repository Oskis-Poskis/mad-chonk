//! Push-constant blocks, token-major buffer addresses and row strides of the Nano prefill.

use super::super::*;

/// Worst-case padded pairs of a chunk: each of the 512 experts' runs is padded to 16 pairs.
pub(super) fn max_pairs() -> u32 {
    (super::PF_CHUNK * NU + NE * 15).next_multiple_of(256)
}

/// Worst-case padded pairs of a chunk of `n` tokens: at most `min(NE, n * NU)` experts are hit.
pub(super) fn pairs_bound(n: u32) -> u32 {
    let slots = n * NU;
    (slots.next_multiple_of(16) + 15 * NE.min(slots)).next_multiple_of(64)
}

/// Worst-case work items: one per expert plus one per 128 pairs.
pub(super) fn max_items() -> u32 {
    NE + super::PF_CHUNK * NU / 128
}

/// Slots of a full chunk (`super::PF_CHUNK * NU`), a multiple of 16 for the sort kernel's vector loads.
pub(super) fn max_slots() -> u32 {
    (super::PF_CHUNK * NU).next_multiple_of(16)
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
pub(super) struct MoeSortArgs {
    pub(super) ids: u64,
    pub(super) pair_of_slot: u64,
    pub(super) slot_of_pair: u64,
    pub(super) items: u64,
    pub(super) slots: u32,
    pub(super) max_pairs: u32,
    pub(super) max_items: u32,
    pub(super) pad: u32,
}
unsafe impl Args for MoeSortArgs {}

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
    pub(super) ids: u64,
    pub(super) pair_of_slot: u64,
    pub(super) slot_of_pair: u64,
    pub(super) items: u64,
    pub(super) wts: u64,
    pub(super) x16p: u64,
    pub(super) eu: u64,
    pub(super) eh16: u64,
    pub(super) eys: u64,
    pub(super) iq: u64,
    pub(super) score: u64,
    pub(super) sel: u64,
    pub(super) nsel: u64,
    pub(super) part: u64,
    pub(super) wd: u64,
    pub(super) x16: u64,
}

/// Device address of row `t` of a token-major buffer with `stride` floats per token.
pub(super) fn row(base: u64, t: u32, stride: u32) -> u64 {
    base + t as u64 * stride as u64 * 4
}

/// Row strides (floats) of the token-major buffers, in `Bufs` declaration order.
pub(super) const STRIDES: [u32; 33] = [
    DW,
    E,
    E,
    E,
    E,
    E,
    GDN_CH,
    GDN_CH,
    E,
    GDN_H * GDN_D * GDN_R,
    GDN_H * GDN_V * GDN_R,
    128,
    64,
    GDN_H * GDN_V,
    GDN_H * GDN_V,
    GDN_H * GDN_V,
    NH * HD,
    HD,
    HD,
    IHD,
    IH * IHD,
    64,
    NH * HD,
    DFF,
    DFF,
    NE,
    LAT,
    LAT,
    E,
    SHFF,
    SHFF,
    E,
    E,
];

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
            self.rmsnorm_b,
            self.route_b,
            self.combine_pf,
            self.sort,
            self.gather,
        ] {
            gpu.destroy_kernel(k);
        }
        for (_, k) in self.exp {
            gpu.destroy_kernel(k);
        }
    }
}
