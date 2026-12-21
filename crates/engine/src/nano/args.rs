//! Push-constant blocks of the Nano decode / MTP kernels (mirror the shader blocks byte for byte).

use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct EmbedArgs {
    pub(super) e: u64,
    pub(super) res: u64,
}
unsafe impl Args for EmbedArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HcReadArgs {
    pub(super) res: u64,
    pub(super) read: u64,
    pub(super) gamma: u64,
    pub(super) out: u64,
    pub(super) eps: f32,
}
unsafe impl Args for HcReadArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HcRead2Args {
    pub(super) res: u64,
    pub(super) read0: u64,
    pub(super) gamma0: u64,
    pub(super) out0: u64,
    pub(super) read1: u64,
    pub(super) gamma1: u64,
    pub(super) out1: u64,
    pub(super) eps: f32,
}
unsafe impl Args for HcRead2Args {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HcUpdateReadArgs {
    pub(super) res: u64,
    pub(super) mix: u64,
    pub(super) write: u64,
    pub(super) upd0: u64,
    pub(super) upd1: u64,
    pub(super) read0: u64,
    pub(super) gamma0: u64,
    pub(super) out0: u64,
    pub(super) read1: u64,
    pub(super) gamma1: u64,
    pub(super) out1: u64,
    pub(super) eps: f32,
}
unsafe impl Args for HcUpdateReadArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnConvPrepArgs {
    pub(super) step: u64,
    pub(super) qkv: u64,
    pub(super) cw: u64,
    pub(super) ring: u64,
    pub(super) qn: u64,
    pub(super) kn: u64,
    pub(super) vn: u64,
}
unsafe impl Args for GdnConvPrepArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnDeltaArgs {
    pub(super) s: u64,
    pub(super) qn: u64,
    pub(super) kn: u64,
    pub(super) vn: u64,
    pub(super) beta: u64,
    pub(super) alpha: u64,
    pub(super) dtb: u64,
    pub(super) a: u64,
    pub(super) o: u64,
}
unsafe impl Args for GdnDeltaArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Q8MultiArgs {
    pub(super) x: u64,
    pub(super) w0: u64,
    pub(super) w1: u64,
    pub(super) w2: u64,
    pub(super) y0: u64,
    pub(super) y1: u64,
    pub(super) y2: u64,
    pub(super) b1: u32,
    pub(super) b2: u32,
}
unsafe impl Args for Q8MultiArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnNormArgs {
    pub(super) o: u64,
    pub(super) wg: u64,
    pub(super) nw: u64,
    pub(super) y: u64,
    pub(super) eps: f32,
}
unsafe impl Args for GdnNormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeRouteArgs {
    pub(super) logits: u64,
    pub(super) probs_b: u64,
    pub(super) ids: u64,
    pub(super) wts: u64,
    pub(super) ids_bar: u64,
}
unsafe impl Args for MoeRouteArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HotCopyArgs {
    pub(super) jobs: u64,
    pub(super) max_jobs: u32,
    pub(super) pad: u32,
}
unsafe impl Args for HotCopyArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Relu2Args {
    pub(super) u: u64,
    pub(super) h: u64,
    pub(super) n: u32,
    pub(super) pad: u32,
}
unsafe impl Args for Relu2Args {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Q8LatentCombineArgs {
    pub(super) w: u64,
    pub(super) y: u64,
    pub(super) ys: u64,
    pub(super) wts: u64,
    pub(super) gamma: u64,
    pub(super) eps: f32,
    pub(super) rows: u32,
    pub(super) row_bytes: u32,
}
unsafe impl Args for Q8LatentCombineArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeCombineRmsnormArgs {
    pub(super) ys: u64,
    pub(super) wts: u64,
    pub(super) gamma: u64,
    pub(super) y: u64,
    pub(super) eps: f32,
}
unsafe impl Args for MoeCombineRmsnormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MoeCombineArgs {
    pub(super) ys: u64,
    pub(super) wts: u64,
    pub(super) out: u64,
}
unsafe impl Args for MoeCombineArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RmsnormArgs {
    pub(super) x: u64,
    pub(super) gamma: u64,
    pub(super) y: u64,
    pub(super) n: u32,
    pub(super) eps: f32,
}
unsafe impl Args for RmsnormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AddArgs {
    pub(super) a: u64,
    pub(super) b: u64,
    pub(super) out: u64,
    pub(super) n: u32,
    pub(super) pad: u32,
}
unsafe impl Args for AddArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnPrepArgs {
    pub(super) step: u64,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) kraw: u64,
    pub(super) iqf: u64,
    pub(super) knw: u64,
    pub(super) knb: u64,
    pub(super) qnw: u64,
    pub(super) qnb: u64,
    pub(super) iq: u64,
    pub(super) kc: u64,
    pub(super) vc: u64,
    pub(super) ikc: u64,
}
unsafe impl Args for AttnPrepArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnScoreArgs {
    pub(super) step: u64,
    pub(super) iq: u64,
    pub(super) wproj: u64,
    pub(super) ikc: u64,
    pub(super) score: u64,
    pub(super) scale: f32,
    pub(super) nkv: u32,
}
unsafe impl Args for AttnScoreArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnSparseArgs {
    pub(super) sel: u64,
    pub(super) nsel: u64,
    pub(super) q: u64,
    pub(super) kc: u64,
    pub(super) vc: u64,
    pub(super) part: u64,
    pub(super) scale: f32,
    pub(super) nch: u32,
}
unsafe impl Args for AttnSparseArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnCombineArgs {
    pub(super) part: u64,
    pub(super) o: u64,
    pub(super) nch: u32,
}
unsafe impl Args for AttnCombineArgs {}
