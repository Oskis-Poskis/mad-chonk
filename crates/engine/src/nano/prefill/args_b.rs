//! Push-constant blocks for the batched / persistent Nano prefill kernels (GDN + attention).

use super::super::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnConvBArgs {
    pub(super) qkv: u64,
    pub(super) cw: u64,
    pub(super) ring: u64,
    pub(super) o: u64,
    pub(super) pos0: u32,
    pub(super) n: u32,
}
unsafe impl Args for GdnConvBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnRingBArgs {
    pub(super) qkv: u64,
    pub(super) ring: u64,
    pub(super) pos0: u32,
    pub(super) n: u32,
}
unsafe impl Args for GdnRingBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnPrepBArgs {
    pub(super) conv: u64,
    pub(super) vn: u64,
}
unsafe impl Args for GdnPrepBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnDeltaBArgs {
    pub(super) s: u64,
    pub(super) qn: u64,
    pub(super) kn: u64,
    pub(super) vn: u64,
    pub(super) beta: u64,
    pub(super) alpha: u64,
    pub(super) dtb: u64,
    pub(super) a: u64,
    pub(super) o: u64,
    pub(super) n: u32,
    pub(super) q_stride: u32,
    pub(super) k_stride: u32,
}
unsafe impl Args for GdnDeltaBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GdnNormBArgs {
    pub(super) o: u64,
    pub(super) wg: u64,
    pub(super) nw: u64,
    pub(super) y: u64,
    pub(super) eps: f32,
}
unsafe impl Args for GdnNormBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnPrepBArgs {
    pub(super) step: u64,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) kraw: u64,
    pub(super) iqf: u64,
    pub(super) knw: u64,
    pub(super) knb: u64,
    pub(super) qnw: u64,
    pub(super) qnb: u64,
    pub(super) kc: u64,
    pub(super) vc: u64,
    pub(super) ikc: u64,
}
unsafe impl Args for AttnPrepBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnScoreBArgs {
    pub(super) step: u64,
    pub(super) iq: u64,
    pub(super) wproj: u64,
    pub(super) ikc: u64,
    pub(super) score: u64,
    pub(super) scale: f32,
    pub(super) nkv: u32,
    pub(super) n: u32,
}
unsafe impl Args for AttnScoreBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnTopkBArgs {
    pub(super) step: u64,
    pub(super) score: u64,
    pub(super) sel: u64,
    pub(super) nsel: u64,
    pub(super) k: u32,
    pub(super) stride: u32,
}
unsafe impl Args for AttnTopkBArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnSparseBArgs {
    pub(super) sel: u64,
    pub(super) nsel: u64,
    pub(super) q: u64,
    pub(super) kc: u64,
    pub(super) vc: u64,
    pub(super) o: u64,
    pub(super) scale: f32,
    pub(super) nch: u32,
    pub(super) score: u64,
}
unsafe impl Args for AttnSparseBArgs {}
