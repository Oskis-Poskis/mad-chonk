//! GPU decode engine for Mistral 5 Nano (NemoChonk 95B-A7B, GGUF arch `nemochonk`) on the RX 7900 XTX.
//!
//! One decode step: embed -> 40 layers (HC read -> GDN or sparse attention -> HC write; then FFN read ->
//! MoE / dense -> HC write) -> HC head read -> LM head -> sampler. The MTP block is a separate GGUF and
//! is not part of this path.
//!
//! Shapes: n_embd 3072, HC 3 streams (residual [3][3072]), 16 q heads / 1 kv head / head_dim 256 (NoPE),
//! indexer 4 x 128 top-2048, GDN 24 groups / state 128 / householder 3 / v 64 / conv 4, MoE 512 top-10
//! latent 768 expert FF 4096, shared FF 4096, dense FF 12288, vocab 262144.

use crate::matvec::{Batch, MatVec, MvArgs};
use crate::sample::{SampleOut, SampleParams, Sampler, cand_bytes};
use crate::weights::{DeviceTensor, DeviceWeights};
use gguf::GgmlType;
use gpu::{Arena, Args, Buffer, Gpu, Heap, Kernel, Recorder, Result, Staging, kernels};

mod load;
mod mtp;
mod prefill;
mod snapshot;
mod topk;
pub use load::{load_mtp, load_weights};
pub use mtp::{NanoMtpDecoder, NanoMtpW};
pub use prefill::PF_CHUNK;
pub use snapshot::NanoSnapshot;

pub const E: u32 = 3072;
pub const HC: u32 = 3;
pub const DW: u32 = 9216; // 3 * 3072
pub const NH: u32 = 16;
pub const HD: u32 = 256;
pub const IH: u32 = 4;
pub const IHD: u32 = 128;
pub const IDX_TOP: u32 = 2048;
pub const NE: u32 = 512;
pub const NU: u32 = 10;
pub const LAT: u32 = 768;
pub const SHFF: u32 = 4096;
pub const DFF: u32 = 12288;
pub const GDN_H: u32 = 24;
pub const GDN_D: u32 = 128;
pub const GDN_R: u32 = 3;
pub const GDN_V: u32 = 64;
pub const GDN_CH: u32 = 16896; // q 3072 | k 9216 | v 4608
pub const N_LAYER: usize = 40;
pub const NANO_VOCAB: u32 = 262_144;
pub const N_ATTN_CHUNKS: u32 = IDX_TOP / 64; // 32

/// Static Nano MTP draft-head shortlist (`data/nano_draft_vocab.u32`, built by the
/// `nano_draft_vocab` example): control/special tokens, single-byte tokens, then corpus frequency
/// ranking. Only draft quality depends on it; the trunk verifies with the full head.
static NANO_DRAFT_VOCAB: &[u8] = include_bytes!("../../../data/nano_draft_vocab.u32");

/// The embedded static Nano draft shortlist, most useful tokens first.
pub fn nano_draft_vocab() -> Vec<u32> {
    NANO_DRAFT_VOCAB
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// A weight on the GPU: type, address, and (for expert stacks) the per-expert byte stride.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub addr: u64,
    pub stride: u64,
}

impl Mat {
    fn of(t: &DeviceTensor) -> Mat {
        Mat {
            ty: t.ty,
            addr: t.addr,
            stride: 0,
        }
    }
    fn experts(t: &DeviceTensor, n: u64) -> Mat {
        Mat {
            ty: t.ty,
            addr: t.addr,
            stride: t.bytes / n,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NanoHcW {
    pub read: u64,
    pub write: u64,
    pub mix: u64, // f16 or f32 [3][3]
    pub mix_f32: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct NanoGdnW {
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub gate: Mat,
    pub out: Mat,
    pub conv1d: Mat,
    pub alpha: Mat,
    pub beta: Mat,
    pub a: u64,
    pub dt_bias: u64,
    pub norm: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct NanoAttnW {
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub out: Mat,
    pub idx_k: Mat,
    pub idx_q_b: Mat,
    pub idx_proj: Mat,
    pub idx_k_norm: u64,
    pub idx_k_norm_b: u64,
    pub idx_q_norm: u64,
    pub idx_q_norm_b: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct NanoMoeW {
    pub router: Mat,
    pub probs_b: u64,
    pub up: Mat,
    pub down: Mat,
    pub latent_down: Mat,
    pub latent_up: Mat,
    pub routed_norm: u64,
    pub shexp_up: Mat,
    pub shexp_down: Mat,
}

#[derive(Clone, Copy, Debug)]
pub struct NanoDenseW {
    pub up: Mat,
    pub down: Mat,
}

#[derive(Clone, Copy, Debug)]
pub enum NanoMixerW {
    Gdn(NanoGdnW),
    Attn(NanoAttnW),
}

#[derive(Clone, Copy, Debug)]
pub enum NanoFfnW {
    Moe(NanoMoeW),
    Dense(NanoDenseW),
}

#[derive(Clone, Copy, Debug)]
pub struct NanoLayerW {
    pub attn_norm: u64,
    pub hc_attn: NanoHcW,
    pub mixer: NanoMixerW,
    pub hc_ffn: Option<NanoHcW>,
    pub ffn_norm: Option<u64>,
    pub ffn_pre_exp_norm: Option<u64>,
    pub hc_moe_read: Option<u64>,
    pub ffn: Option<NanoFfnW>,
}

pub struct NanoWeightsW {
    pub output: Mat,
    pub output_norm: u64,
    pub hc_head_read: u64,
    pub layers: Vec<NanoLayerW>,
}

fn t<'a>(w: &'a DeviceWeights, name: &str) -> &'a DeviceTensor {
    w.get(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
}
fn addr(w: &DeviceWeights, name: &str) -> u64 {
    t(w, name).addr
}

impl NanoWeightsW {
    pub fn from_weights(w: &DeviceWeights, cfg: &model::nano::NanoConfig) -> NanoWeightsW {
        let layers = (0..cfg.n_layer)
            .map(|il| {
                let p = format!("blk.{il}.");
                let hc = |which: &str| {
                    let mix = t(w, &format!("{p}hc_{which}_mix.weight"));
                    NanoHcW {
                        read: addr(w, &format!("{p}hc_{which}_read.weight")),
                        write: addr(w, &format!("{p}hc_{which}_write.weight")),
                        mix: mix.addr,
                        mix_f32: mix.ty == GgmlType::F32,
                    }
                };
                let mixer = if cfg.attn[il] {
                    NanoMixerW::Attn(NanoAttnW {
                        q: Mat::of(t(w, &format!("{p}attn_q.weight"))),
                        k: Mat::of(t(w, &format!("{p}attn_k.weight"))),
                        v: Mat::of(t(w, &format!("{p}attn_v.weight"))),
                        out: Mat::of(t(w, &format!("{p}attn_output.weight"))),
                        idx_k: Mat::of(t(w, &format!("{p}indexer.attn_k.weight"))),
                        idx_q_b: Mat::of(t(w, &format!("{p}indexer.attn_q_b.weight"))),
                        idx_proj: Mat::of(t(w, &format!("{p}indexer.proj.weight"))),
                        idx_k_norm: addr(w, &format!("{p}indexer.k_norm.weight")),
                        idx_k_norm_b: addr(w, &format!("{p}indexer.k_norm.bias")),
                        idx_q_norm: addr(w, &format!("{p}indexer.q_norm.weight")),
                        idx_q_norm_b: addr(w, &format!("{p}indexer.q_norm.bias")),
                    })
                } else {
                    NanoMixerW::Gdn(NanoGdnW {
                        q: Mat::of(t(w, &format!("{p}attn_q.weight"))),
                        k: Mat::of(t(w, &format!("{p}attn_k.weight"))),
                        v: Mat::of(t(w, &format!("{p}attn_v.weight"))),
                        gate: Mat::of(t(w, &format!("{p}attn_gate.weight"))),
                        out: Mat::of(t(w, &format!("{p}attn_output.weight"))),
                        conv1d: Mat::of(t(w, &format!("{p}ssm_conv1d.weight"))),
                        alpha: Mat::of(t(w, &format!("{p}ssm_alpha.weight"))),
                        beta: Mat::of(t(w, &format!("{p}ssm_beta.weight"))),
                        a: addr(w, &format!("{p}ssm_a.weight")),
                        dt_bias: addr(w, &format!("{p}ssm_dt.bias")),
                        norm: addr(w, &format!("{p}ssm_norm.weight")),
                    })
                };
                let has_ffn = cfg.moe[il] || cfg.dense_ffn[il];
                let ffn = if !has_ffn {
                    None
                } else if cfg.moe[il] {
                    Some(NanoFfnW::Moe(NanoMoeW {
                        router: Mat::of(t(w, &format!("{p}ffn_gate_inp.weight"))),
                        probs_b: addr(w, &format!("{p}exp_probs_b.bias")),
                        up: Mat::experts(
                            t(w, &format!("{p}ffn_up_exps.weight")),
                            cfg.n_expert as u64,
                        ),
                        down: Mat::experts(
                            t(w, &format!("{p}ffn_down_exps.weight")),
                            cfg.n_expert as u64,
                        ),
                        latent_down: Mat::of(t(w, &format!("{p}ffn_latent_down.weight"))),
                        latent_up: Mat::of(t(w, &format!("{p}ffn_latent_up.weight"))),
                        routed_norm: addr(w, &format!("{p}ffn_routed_norm.weight")),
                        shexp_up: Mat::of(t(w, &format!("{p}ffn_up_shexp.weight"))),
                        shexp_down: Mat::of(t(w, &format!("{p}ffn_down_shexp.weight"))),
                    }))
                } else {
                    Some(NanoFfnW::Dense(NanoDenseW {
                        up: Mat::of(t(w, &format!("{p}ffn_up.weight"))),
                        down: Mat::of(t(w, &format!("{p}ffn_down.weight"))),
                    }))
                };
                NanoLayerW {
                    attn_norm: addr(w, &format!("{p}attn_norm.weight")),
                    hc_attn: hc("attn"),
                    mixer,
                    hc_ffn: if has_ffn { Some(hc("ffn")) } else { None },
                    ffn_norm: if has_ffn {
                        Some(addr(w, &format!("{p}ffn_norm.weight")))
                    } else {
                        None
                    },
                    ffn_pre_exp_norm: if cfg.moe[il] {
                        Some(addr(w, &format!("{p}ffn_pre_exp_norm.weight")))
                    } else {
                        None
                    },
                    hc_moe_read: if cfg.moe[il] {
                        Some(addr(w, &format!("{p}hc_moe_read.weight")))
                    } else {
                        None
                    },
                    ffn,
                }
            })
            .collect();
        NanoWeightsW {
            output: Mat::of(t(w, "output.weight")),
            output_norm: addr(w, "output_norm.weight"),
            hc_head_read: addr(w, "hc_head_read.weight"),
            layers,
        }
    }
}

// -- kernels -----------------------------------------------------------------------------------------

pub struct NanoKernels {
    pub mv: MatVec,
    pub smp: Sampler,
    pub gather: Kernel,
    pub embed: Kernel,
    pub hc_read: Kernel,
    pub hc_read2: Kernel,
    /// `nano_hc_update_read` variants: index `mix_f32 * 4 + add * 2 + two`.
    pub hc_update_read: Vec<Kernel>,
    pub gdn_conv_prep: Kernel,
    pub q8_multi: Kernel,
    pub gdn_delta: Kernel,
    pub gdn_norm: Kernel,
    pub moe_route: Kernel,
    pub hot_copy: Kernel,
    pub relu2: Kernel,
    pub moe_combine_rmsnorm: Kernel,
    pub moe_combine: Kernel,
    pub rmsnorm: Kernel,
    pub add: Kernel,
    pub attn_prep: Kernel,
    pub attn_score: Kernel,
    pub attn_score_w: Kernel,
    pub attn_topk: Kernel,
    pub attn_sparse: Kernel,
    pub attn_sparse_h4: Kernel,
    pub attn_combine: Kernel,
    pub q8_3072: Kernel,
    pub q8_768: Kernel,
}

impl NanoKernels {
    /// Destroys every pipeline ([`NanoDecoder::destroy`]).
    pub fn destroy(self, gpu: &Gpu) {
        self.mv.destroy(gpu);
        self.smp.destroy(gpu);
        for k in [
            self.gather,
            self.embed,
            self.hc_read,
            self.hc_read2,
            self.gdn_conv_prep,
            self.q8_multi,
            self.gdn_delta,
            self.gdn_norm,
            self.moe_route,
            self.hot_copy,
            self.relu2,
            self.moe_combine_rmsnorm,
            self.moe_combine,
            self.rmsnorm,
            self.add,
            self.attn_prep,
            self.attn_score,
            self.attn_score_w,
            self.attn_topk,
            self.attn_sparse,
            self.attn_sparse_h4,
            self.attn_combine,
            self.q8_3072,
            self.q8_768,
        ] {
            gpu.destroy_kernel(k);
        }
        for k in self.hc_update_read {
            gpu.destroy_kernel(k);
        }
    }

    pub fn new(gpu: &Gpu) -> Result<NanoKernels> {
        let mut mv = MatVec::new(gpu)?;
        // The shared expert down projection (Q5_K, K = 4096, 3072 rows) measured faster on the
        // rows-walking kernel for Nano; keep the env var as an override (`=0` falls back).
        if std::env::var_os("AMD_ENGINE_MVD_Q5_K_4096").is_none() {
            mv.shapes.mvd_q5_k_4096 = true;
        }
        Ok(NanoKernels {
            mv,
            smp: Sampler::new(gpu)?,
            gather: gpu.kernel("gather_rows", kernels::GATHER_ROWS, 32, &[])?,
            embed: gpu.kernel("nano_embed", kernels::NANO_EMBED, 32, &[])?,
            hc_read: gpu.kernel("nano_hc_read", kernels::NANO_HC_READ, 32, &[])?,
            hc_read2: gpu.kernel("nano_hc_read2", kernels::NANO_HC_READ2, 32, &[])?,
            hc_update_read: (0..8)
                .map(|v: u32| {
                    gpu.kernel(
                        "nano_hc_update_read",
                        kernels::NANO_HC_UPDATE_READ,
                        32,
                        &[v >> 2, (v >> 1) & 1, v & 1],
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            gdn_conv_prep: gpu.kernel(
                "nano_gdn_conv_prep",
                kernels::NANO_GDN_CONV_PREP,
                32,
                &[],
            )?,
            q8_multi: gpu.kernel("nano_q8_multi", kernels::NANO_Q8_MULTI, 32, &[])?,
            gdn_delta: gpu.kernel("nano_gdn_delta", kernels::NANO_GDN_DELTA, 32, &[])?,
            gdn_norm: gpu.kernel("nano_gdn_norm", kernels::NANO_GDN_NORM, 32, &[])?,
            moe_route: gpu.kernel("nano_moe_route", kernels::NANO_MOE_ROUTE, 32, &[])?,
            hot_copy: gpu.kernel("nano_hot_copy", kernels::NANO_HOT_COPY, 32, &[])?,
            relu2: gpu.kernel("nano_relu2", kernels::NANO_RELU2, 32, &[])?,
            moe_combine_rmsnorm: gpu.kernel(
                "nano_moe_combine_rmsnorm",
                kernels::NANO_MOE_COMBINE_RMSNORM,
                32,
                &[],
            )?,
            moe_combine: gpu.kernel("nano_moe_combine", kernels::NANO_MOE_COMBINE, 32, &[])?,
            rmsnorm: gpu.kernel("nano_rmsnorm", kernels::NANO_RMSNORM, 32, &[])?,
            add: gpu.kernel("nano_add", kernels::NANO_ADD, 32, &[])?,
            attn_prep: gpu.kernel("nano_attn_prep", kernels::NANO_ATTN_PREP, 32, &[])?,
            attn_score: gpu.kernel("nano_attn_score", kernels::NANO_ATTN_SCORE, 32, &[])?,
            attn_score_w: gpu.kernel("nano_attn_score_w", kernels::NANO_ATTN_SCORE_W, 32, &[])?,
            attn_topk: gpu.kernel("nano_attn_topk", kernels::NANO_ATTN_TOPK, 32, &[])?,
            attn_sparse: gpu.kernel("nano_attn_sparse", kernels::NANO_ATTN_SPARSE, 32, &[])?,
            attn_sparse_h4: gpu.kernel(
                "nano_attn_sparse_h4",
                kernels::NANO_ATTN_SPARSE_H4,
                32,
                &[],
            )?,
            attn_combine: gpu.kernel("nano_attn_combine", kernels::NANO_ATTN_COMBINE, 32, &[])?,
            q8_3072: gpu.kernel("nano_mv_q8_3072", kernels::NANO_MV_Q8_3072, 32, &[])?,
            q8_768: gpu.kernel("nano_mv_q8_768", kernels::NANO_MV_Q8_768, 32, &[])?,
        })
    }
}

// -- push-constant argument structs (mirror the shader blocks byte for byte) -------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedArgs {
    e: u64,
    res: u64,
}
unsafe impl Args for EmbedArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcReadArgs {
    res: u64,
    read: u64,
    gamma: u64,
    out: u64,
    eps: f32,
}
unsafe impl Args for HcReadArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcRead2Args {
    res: u64,
    read0: u64,
    gamma0: u64,
    out0: u64,
    read1: u64,
    gamma1: u64,
    out1: u64,
    eps: f32,
}
unsafe impl Args for HcRead2Args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcUpdateReadArgs {
    res: u64,
    mix: u64,
    write: u64,
    upd0: u64,
    upd1: u64,
    read0: u64,
    gamma0: u64,
    out0: u64,
    read1: u64,
    gamma1: u64,
    out1: u64,
    eps: f32,
}
unsafe impl Args for HcUpdateReadArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnConvPrepArgs {
    step: u64,
    qkv: u64,
    cw: u64,
    ring: u64,
    qn: u64,
    kn: u64,
    vn: u64,
}
unsafe impl Args for GdnConvPrepArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnDeltaArgs {
    s: u64,
    qn: u64,
    kn: u64,
    vn: u64,
    beta: u64,
    alpha: u64,
    dtb: u64,
    a: u64,
    o: u64,
}
unsafe impl Args for GdnDeltaArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q8MultiArgs {
    x: u64,
    w0: u64,
    w1: u64,
    w2: u64,
    y0: u64,
    y1: u64,
    y2: u64,
    b1: u32,
    b2: u32,
}
unsafe impl Args for Q8MultiArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnNormArgs {
    o: u64,
    wg: u64,
    nw: u64,
    y: u64,
    eps: f32,
}
unsafe impl Args for GdnNormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRouteArgs {
    logits: u64,
    probs_b: u64,
    ids: u64,
    wts: u64,
    ids_bar: u64,
}
unsafe impl Args for MoeRouteArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct HotCopyArgs {
    jobs: u64,
    max_jobs: u32,
    pad: u32,
}
unsafe impl Args for HotCopyArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Relu2Args {
    u: u64,
    h: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for Relu2Args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeCombineRmsnormArgs {
    ys: u64,
    wts: u64,
    gamma: u64,
    y: u64,
    eps: f32,
}
unsafe impl Args for MoeCombineRmsnormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeCombineArgs {
    ys: u64,
    wts: u64,
    out: u64,
}
unsafe impl Args for MoeCombineArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsnormArgs {
    x: u64,
    gamma: u64,
    y: u64,
    n: u32,
    eps: f32,
}
unsafe impl Args for RmsnormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddArgs {
    a: u64,
    b: u64,
    out: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for AddArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPrepArgs {
    step: u64,
    kf: u64,
    vf: u64,
    kraw: u64,
    iqf: u64,
    knw: u64,
    knb: u64,
    qnw: u64,
    qnb: u64,
    iq: u64,
    kc: u64,
    vc: u64,
    ikc: u64,
}
unsafe impl Args for AttnPrepArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnScoreArgs {
    step: u64,
    iq: u64,
    wproj: u64,
    ikc: u64,
    score: u64,
    scale: f32,
    nkv: u32,
}
unsafe impl Args for AttnScoreArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnSparseArgs {
    sel: u64,
    nsel: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    nch: u32,
}
unsafe impl Args for AttnSparseArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnCombineArgs {
    part: u64,
    o: u64,
    nch: u32,
}
unsafe impl Args for AttnCombineArgs {}

// -- step buffer layout (BAR) -----------------------------------------------------------------------

const STEP_BYTES: u64 = 256 << 10;
const STEP_EMBED: u64 = 64; // f32[3072] token embedding (after pos/tok)
const STEP_PARAMS: u64 = STEP_EMBED + E as u64 * 4;
const STEP_OUT: u64 = STEP_PARAMS + std::mem::size_of::<SampleParams>() as u64;

// -- per-layer scratch ------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct GdnScratch {
    pub qkv: u64,
    pub qn: u64,
    pub kn: u64,
    pub vn: u64,
    pub o: u64,
    pub wg: u64,
    pub y: u64,
    pub beta: u64,
    pub alpha: u64,
}

#[derive(Clone, Copy)]
pub struct AttnScratch {
    pub q: u64,
    pub kf: u64,
    pub vf: u64,
    pub kraw: u64,
    pub iqf: u64,
    pub wproj: u64,
    pub iq: u64,
    pub score: u64,
    pub sel: u64,
    pub nsel: u64,
    pub part: u64,
    pub o: u64,
}

#[derive(Clone, Copy)]
pub struct MoeScratch {
    pub logits: u64,
    pub ids: u64,
    pub wts: u64,
    pub latent: u64,
    pub up: u64,
    pub h: u64,
    pub ys: u64,
    pub lat2: u64,
    pub sh_up: u64,
    pub sh_h: u64,
    pub sh: u64,
    pub lu: u64,
}

#[derive(Clone, Copy)]
pub struct DenseScratch {
    pub up: u64,
    pub h: u64,
    pub out: u64,
}

#[derive(Clone, Copy)]
struct LayerScratch {
    gdn: Option<GdnScratch>,
    attn: Option<AttnScratch>,
    moe: Option<MoeScratch>,
    dense: Option<DenseScratch>,
}

#[derive(Clone, Copy)]
struct GdnStateBuf {
    s: u64,
    ring: u64,
}

#[derive(Clone, Copy)]
struct AttnCacheBuf {
    kc: u64,
    vc: u64,
    ikc: u64,
}

const HOT_COPY_GROUPS_X: u32 = 32;
const HOT_STEP_JOBS: u32 = 16;
const HOT_K: usize = 2;
const HOT_MARGIN: u32 = 1;
const HOT_STEP_BYTES: u64 = 16 << 20;

struct HotTensor {
    src: u64,
    stride: u64,
    dst: u64,
    tab_off: usize,
}

struct HotLayer {
    layer: usize,
    tensors: Vec<HotTensor>,
    counts: Vec<u32>,
    slot_of: Vec<i32>,
    slots: Vec<Option<u32>>,
    expert_bytes: u64,
}

struct HotCache {
    /// Kept alive for the lifetime of the table addresses.
    tables: Buffer,
    /// Per layer: (up table address, down table address), 0 when that tensor is not cached.
    tabs: Vec<(u64, u64)>,
    /// BAR job list for `nano_hot_copy` (count + u64[4] records).
    jobs: Buffer,
    layers: Vec<HotLayer>,
    cursor: usize,
}

impl HotCache {
    fn write_jobs(&mut self, jobs: &[(u64, u64, u64)]) {
        assert!(
            jobs.len() <= HOT_STEP_JOBS as usize,
            "too many hot jobs {}",
            jobs.len()
        );
        let b = unsafe { self.jobs.bytes_mut() };
        b[0..8].copy_from_slice(&(jobs.len() as u64).to_le_bytes());
        for (j, &(src, dst, bytes)) in jobs.iter().enumerate() {
            let o = (2 + 4 * j) * 8;
            b[o..o + 8].copy_from_slice(&src.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&dst.to_le_bytes());
            b[o + 16..o + 24].copy_from_slice(&bytes.to_le_bytes());
            b[o + 24..o + 32].copy_from_slice(&0u64.to_le_bytes());
        }
    }

    fn clear_jobs(&mut self) {
        let b = unsafe { self.jobs.bytes_mut() };
        b[0..8].copy_from_slice(&0u64.to_le_bytes());
    }

    fn invalidate(&mut self) {
        for hl in &mut self.layers {
            hl.counts.fill(0);
            hl.slot_of.fill(-1);
            hl.slots.fill(None);
        }
        let b = unsafe { self.tables.bytes_mut() };
        for hl in &self.layers {
            for t in &hl.tensors {
                for e in 0..NE as usize {
                    let a = t.src + e as u64 * t.stride;
                    let off = t.tab_off + e * 8;
                    b[off..off + 8].copy_from_slice(&a.to_le_bytes());
                }
            }
        }
        self.clear_jobs();
    }

    /// Read one step's routing ids and update the cache (tables + pending copy jobs).
    fn observe(&mut self, ids_raw: &[u8]) {
        let ids: Vec<u32> = ids_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for hl in &mut self.layers {
            let o = hl.layer * NU as usize;
            for n in 0..NU as usize {
                let e = ids[o + n] as usize;
                if e < NE as usize {
                    hl.counts[e] += 1;
                }
            }
        }
        let mut jobs: Vec<(u64, u64, u64)> = Vec::new();
        let mut used_bytes = 0u64;
        let n_layers = self.layers.len();
        let start = self.cursor % n_layers.max(1);
        for step in 0..n_layers {
            let idx = (start + step) % n_layers;
            let hl = &mut self.layers[idx];
            let mut cand: Vec<usize> = (0..NE as usize)
                .filter(|&e| hl.slot_of[e] < 0 && hl.counts[e] > 0)
                .collect();
            cand.sort_by(|&a, &b| hl.counts[b].cmp(&hl.counts[a]).then(a.cmp(&b)));
            cand.truncate(HOT_K);
            let mut applied = 0usize;
            for e in cand {
                if applied >= HOT_K {
                    break;
                }
                let (slot, victim) = if let Some(s) = hl.slots.iter().position(|v| v.is_none()) {
                    (s, None)
                } else {
                    let victim = hl
                        .slots
                        .iter()
                        .filter_map(|v| *v)
                        .min_by(|&a, &b| {
                            hl.counts[a as usize]
                                .cmp(&hl.counts[b as usize])
                                .then(a.cmp(&b))
                        })
                        .unwrap();
                    if hl.counts[e] <= hl.counts[victim as usize] + HOT_MARGIN {
                        continue;
                    }
                    (hl.slot_of[victim as usize] as usize, Some(victim))
                };
                let n_tensors = hl.tensors.len();
                if jobs.len() + n_tensors > HOT_STEP_JOBS as usize
                    || used_bytes + hl.expert_bytes > HOT_STEP_BYTES
                {
                    break;
                }
                if let Some(v) = victim {
                    hl.slots[slot] = None;
                    hl.slot_of[v as usize] = -1;
                }
                hl.slots[slot] = Some(e as u32);
                hl.slot_of[e] = slot as i32;
                let tb = unsafe { self.tables.bytes_mut() };
                for t in &hl.tensors {
                    if let Some(v) = victim {
                        let a = t.src + v as u64 * t.stride;
                        let off = t.tab_off + v as usize * 8;
                        tb[off..off + 8].copy_from_slice(&a.to_le_bytes());
                    }
                    let dst = t.dst + slot as u64 * t.stride;
                    let off = t.tab_off + e * 8;
                    tb[off..off + 8].copy_from_slice(&dst.to_le_bytes());
                    jobs.push((t.src + e as u64 * t.stride, dst, t.stride));
                }
                used_bytes += hl.expert_bytes;
                applied += 1;
            }
        }
        if n_layers > 0 {
            self.cursor = (start + 1) % n_layers;
        }
        self.write_jobs(&jobs);
    }
}

pub struct NanoDecoder<'g> {
    gpu: &'g Gpu,
    w: NanoWeightsW,
    k: NanoKernels,
    ctx: u32,
    eps: f32,
    // owned for their Buffer lifetimes (the arenas and the attention caches stay alive)
    #[allow(dead_code)]
    scratch: Arena,
    #[allow(dead_code)]
    states: Arena,
    #[allow(dead_code)]
    caches: Vec<Buffer>,
    layer_scratch: Vec<LayerScratch>,
    gdn_state: Vec<Option<GdnStateBuf>>,
    attn_cache: Vec<Option<AttnCacheBuf>>,
    cur: u64,
    shortcut: u64,
    cur2: u64,
    head: u64,
    res: u64,
    logits: u64,
    logits_buf: Buffer,
    mo: u64,
    cand: u64,
    step: Buffer,
    cmd: Option<gpu::Commands<'g>>,
    timed: bool,
    pre: Option<Box<prefill::NanoPrefill<'g>>>,
    /// Grid x of the decode `attn_score` kernel for the recorded command (re-recorded as pos grows).
    step_score_groups: u32,
    /// Number of 64-token sparse-attention chunks for the recorded command (≤ [`N_ATTN_CHUNKS`]);
    /// also the partial stride used by `attn_sparse` and `attn_combine`.
    step_sparse_chunks: u32,
    /// Whether the recorded command uses the parallel long-context decode top-k.
    step_topk_long: bool,
    topk: topk::TopkState,
    hot_ids: Buffer,
    hot: Option<HotCache>,
}

fn f32_buf(a: &mut Arena, n: u32) -> Result<u64> {
    Ok(a.alloc(n as u64 * 4)?.addr)
}

/// Bytes of one layer's scratch block (mixer + FFN, 256-byte alignment), as the decoder lays it out.
fn layer_scratch_bytes(cfg: &model::nano::NanoConfig, il: usize, ctx: u32) -> u64 {
    fn need(total: &mut u64, n: u64) {
        *total += n.next_multiple_of(256);
    }
    let mut t = 0u64;
    if !cfg.attn[il] {
        for n in [
            GDN_CH as u64 * 4,
            E as u64 * 4,
            GDN_H as u64 * GDN_D as u64 * GDN_R as u64 * 4,
            GDN_H as u64 * GDN_D as u64 * GDN_R as u64 * 4,
            (GDN_H * GDN_V) as u64 * 4,
            (GDN_H * GDN_V) as u64 * 4,
            (GDN_H * GDN_V) as u64 * 4,
            GDN_R as u64 * GDN_H as u64 * 4,
            GDN_H as u64 * 4,
        ] {
            need(&mut t, n);
        }
    } else {
        for n in [
            (NH * HD) as u64 * 4,
            HD as u64 * 4,
            HD as u64 * 4,
            IHD as u64 * 4,
            (IH * IHD) as u64 * 4,
            IH as u64 * 4,
            (IH * IHD) as u64 * 4,
            ctx as u64 * 4,
            IDX_TOP as u64 * 4,
            4,
            NH as u64 * N_ATTN_CHUNKS as u64 * 258 * 4,
            (NH * HD) as u64 * 4,
        ] {
            need(&mut t, n);
        }
    }
    if cfg.moe[il] {
        for n in [
            NE as u64 * 4,
            NU as u64 * 4,
            NU as u64 * 4,
            LAT as u64 * 4,
            NU as u64 * SHFF as u64 * 4,
            NU as u64 * SHFF as u64 * 4,
            NU as u64 * LAT as u64 * 4,
            LAT as u64 * 4,
            SHFF as u64 * 4,
            SHFF as u64 * 4,
            E as u64 * 4,
            E as u64 * 4,
        ] {
            need(&mut t, n);
        }
    } else if cfg.dense_ffn[il] {
        for n in [DFF as u64 * 4, DFF as u64 * 4, E as u64 * 4] {
            need(&mut t, n);
        }
    }
    t
}

fn bump_layer(cur: &mut u64, bytes: u64) -> u64 {
    *cur = cur.next_multiple_of(256);
    let a = *cur;
    *cur += bytes;
    a
}

/// Bytes of the decode scratch arena: per-token buffers plus the largest per-layer block (all
/// layers reuse one block).
fn scratch_bytes(cfg: &model::nano::NanoConfig, ctx: u32) -> u64 {
    const ALIGN: u64 = 256;
    fn need(total: &mut u64, n: u64) {
        *total += n.next_multiple_of(ALIGN);
    }
    let mut total: u64 = 0;
    for n in [
        DW as u64 * 4, // res
        E as u64 * 4,  // cur
        E as u64 * 4,  // shortcut
        E as u64 * 4,  // cur2
        E as u64 * 4,  // head
        E as u64 * 4,  // mo
        cand_bytes(NANO_VOCAB),
    ] {
        need(&mut total, n);
    }
    let max_layer = (0..cfg.n_layer)
        .map(|il| layer_scratch_bytes(cfg, il, ctx))
        .max()
        .unwrap_or(0);
    need(&mut total, max_layer.max(ALIGN));
    total
}

/// Bytes of the GDN state arena: per GDN layer the delta state and its conv ring.
fn state_bytes(cfg: &model::nano::NanoConfig) -> u64 {
    let n_gdn = cfg.attn.iter().filter(|&&a| !a).count() as u64;
    ((GDN_H as u64 * GDN_V as u64 * GDN_D as u64 * 4 + 4 * GDN_CH as u64 * 4) * n_gdn)
        .next_multiple_of(256)
}

/// Device bytes [`NanoDecoder::new`] allocates on top of the weights: scratch and state arenas,
/// the attention caches, the mat-vec grid buffer, and (when the BAR heap shares the device heap)
/// the logits and step buffers.
pub(crate) fn decoder_fixed_bytes(
    cfg: &model::nano::NanoConfig,
    ctx: u32,
    bar_shared: bool,
) -> u64 {
    let n_attn = cfg.attn.iter().filter(|&&a| a).count() as u64;
    let caches = n_attn * ctx as u64 * (HD + HD + IHD) as u64 * 2;
    let mut n = scratch_bytes(cfg, ctx)
        + state_bytes(cfg)
        + caches
        + quant::iq_tables::vk_iq_grids_bytes().len() as u64;
    if bar_shared {
        n += NANO_VOCAB as u64 * 4 + STEP_BYTES;
    }
    n
}

impl<'g> NanoDecoder<'g> {
    pub fn new(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        cfg: &model::nano::NanoConfig,
        ctx: u32,
        timed: bool,
    ) -> Result<NanoDecoder<'g>> {
        let weights = NanoWeightsW::from_weights(w, cfg);
        let k = NanoKernels::new(gpu)?;
        let eps = cfg.rms_eps;

        // scratch arena: per-token buffers + one shared per-layer scratch block. Every
        // sub-allocation starts at a 256-byte boundary. All layers reuse the same block: the
        // decode step and prefill run one layer at a time with barriers between layers.
        let scratch_bytes = scratch_bytes(cfg, ctx);
        let max_layer = (0..cfg.n_layer)
            .map(|il| layer_scratch_bytes(cfg, il, ctx))
            .max()
            .unwrap_or(0);
        let mut scratch = gpu.arena(Heap::Device, scratch_bytes)?;

        let res = f32_buf(&mut scratch, DW)?;
        let cur = f32_buf(&mut scratch, E)?;
        let shortcut = f32_buf(&mut scratch, E)?;
        let cur2 = f32_buf(&mut scratch, E)?;
        let head = f32_buf(&mut scratch, E)?;
        let mo = f32_buf(&mut scratch, E)?;
        let cand = scratch.alloc(cand_bytes(NANO_VOCAB))?.addr;
        let layer_base = scratch.alloc(max_layer)?.addr;

        let mut layer_scratch = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mut c = layer_base;
            let mut ls = LayerScratch {
                gdn: None,
                attn: None,
                moe: None,
                dense: None,
            };
            if !cfg.attn[il] {
                let qkv = bump_layer(&mut c, GDN_CH as u64 * 4);
                let qn = bump_layer(&mut c, E as u64 * 4);
                let kn = bump_layer(&mut c, GDN_H as u64 * GDN_D as u64 * GDN_R as u64 * 4);
                let vn = bump_layer(&mut c, GDN_H as u64 * GDN_D as u64 * GDN_R as u64 * 4);
                let o = bump_layer(&mut c, (GDN_H * GDN_V) as u64 * 4);
                let wg = bump_layer(&mut c, (GDN_H * GDN_V) as u64 * 4);
                let y = bump_layer(&mut c, (GDN_H * GDN_V) as u64 * 4);
                let beta = bump_layer(&mut c, GDN_R as u64 * GDN_H as u64 * 4);
                let alpha = bump_layer(&mut c, GDN_H as u64 * 4);
                ls.gdn = Some(GdnScratch {
                    qkv,
                    qn,
                    kn,
                    vn,
                    o,
                    wg,
                    y,
                    beta,
                    alpha,
                });
            } else {
                let q = bump_layer(&mut c, (NH * HD) as u64 * 4);
                let kf = bump_layer(&mut c, HD as u64 * 4);
                let vf = bump_layer(&mut c, HD as u64 * 4);
                let kraw = bump_layer(&mut c, IHD as u64 * 4);
                let iqf = bump_layer(&mut c, (IH * IHD) as u64 * 4);
                let wproj = bump_layer(&mut c, IH as u64 * 4);
                let iq = bump_layer(&mut c, (IH * IHD) as u64 * 4);
                let score = bump_layer(&mut c, ctx as u64 * 4);
                let sel = bump_layer(&mut c, IDX_TOP as u64 * 4);
                let nsel = bump_layer(&mut c, 4);
                let part = bump_layer(&mut c, NH as u64 * N_ATTN_CHUNKS as u64 * 258 * 4);
                let o = bump_layer(&mut c, (NH * HD) as u64 * 4);
                ls.attn = Some(AttnScratch {
                    q,
                    kf,
                    vf,
                    kraw,
                    iqf,
                    wproj,
                    iq,
                    score,
                    sel,
                    nsel,
                    part,
                    o,
                });
            }
            if cfg.moe[il] {
                let logits = bump_layer(&mut c, NE as u64 * 4);
                let ids = bump_layer(&mut c, NU as u64 * 4);
                let wts = bump_layer(&mut c, NU as u64 * 4);
                let latent = bump_layer(&mut c, LAT as u64 * 4);
                let up = bump_layer(&mut c, NU as u64 * SHFF as u64 * 4);
                let h = bump_layer(&mut c, NU as u64 * SHFF as u64 * 4);
                let ys = bump_layer(&mut c, NU as u64 * LAT as u64 * 4);
                let lat2 = bump_layer(&mut c, LAT as u64 * 4);
                let sh_up = bump_layer(&mut c, SHFF as u64 * 4);
                let sh_h = bump_layer(&mut c, SHFF as u64 * 4);
                let sh = bump_layer(&mut c, E as u64 * 4);
                let lu = bump_layer(&mut c, E as u64 * 4);
                ls.moe = Some(MoeScratch {
                    logits,
                    ids,
                    wts,
                    latent,
                    up,
                    h,
                    ys,
                    lat2,
                    sh_up,
                    sh_h,
                    sh,
                    lu,
                });
            } else if cfg.dense_ffn[il] {
                let up = bump_layer(&mut c, DFF as u64 * 4);
                let h = bump_layer(&mut c, DFF as u64 * 4);
                let out = bump_layer(&mut c, E as u64 * 4);
                ls.dense = Some(DenseScratch { up, h, out });
            }
            layer_scratch.push(ls);
        }

        // states arena: GDN state + conv ring (zeroed)
        let mut states = gpu.arena(Heap::Device, state_bytes(cfg))?;
        let mut gdn_state: Vec<Option<GdnStateBuf>> = vec![None; cfg.n_layer];
        {
            let mut st = Staging::new(gpu, 64 << 20)?;
            let layer_zero = vec![
                0u8;
                (GDN_H as u64 * GDN_V as u64 * GDN_D as u64 * 4 + 4 * GDN_CH as u64 * 4)
                    as usize
            ];
            let zero = layer_zero;
            let result = (|| {
                for il in 0..cfg.n_layer {
                    if cfg.attn[il] {
                        continue;
                    }
                    let s = states.alloc(GDN_H as u64 * GDN_V as u64 * GDN_D as u64 * 4)?;
                    let ring = states.alloc(4 * GDN_CH as u64 * 4)?;
                    st.upload(gpu, &states.buffer, s.offset, &zero)?;
                    gdn_state[il] = Some(GdnStateBuf {
                        s: s.addr,
                        ring: ring.addr,
                    });
                }
                st.flush(gpu)?;
                Ok(())
            })();
            st.destroy(gpu);
            result?;
        }

        // attn caches: one device buffer per attn layer (k, v, idx_k planes, f16)
        let cell = (HD + HD + IHD) as u64 * 2; // bytes per token
        let mut caches = Vec::new();
        let mut attn_cache: Vec<Option<AttnCacheBuf>> = vec![None; cfg.n_layer];
        for il in 0..cfg.n_layer {
            if !cfg.attn[il] {
                continue;
            }
            let buf = gpu.buffer(Heap::Device, ctx as u64 * cell)?;
            let kplane = ctx as u64 * HD as u64 * 2;
            attn_cache[il] = Some(AttnCacheBuf {
                kc: buf.addr,
                vc: buf.addr + kplane,
                ikc: buf.addr + 2 * kplane,
            });
            caches.push(buf);
        }

        let logits_buf = gpu.buffer(Heap::Bar, NANO_VOCAB as u64 * 4)?;
        let step = gpu.buffer(Heap::Bar, STEP_BYTES)?;
        let topk = topk::TopkState::new(gpu)?;
        let has_host = (0..cfg.n_layer).any(|il| {
            cfg.moe[il]
                && ["up", "down"].iter().any(|which| {
                    let name = format!("blk.{il}.ffn_{which}_exps.weight");
                    w.get(&name).is_some_and(|t| t.heap == Heap::Host)
                })
        });
        let pre = if has_host {
            let chunk = prefill::fit_chunk(gpu, ctx)?;
            Some(Box::new(prefill::NanoPrefill::new(gpu, ctx, chunk)?))
        } else {
            None
        };
        let hot_ids = gpu.buffer(Heap::Bar, N_LAYER as u64 * NU as u64 * 4)?;
        let hot = Self::build_hot_cache(gpu, w, cfg, pre.as_deref())?;
        let mut dec = NanoDecoder {
            gpu,
            w: weights,
            k,
            ctx,
            eps,
            scratch,
            states,
            caches,
            layer_scratch,
            gdn_state,
            attn_cache,
            cur,
            shortcut,
            cur2,
            head,
            res,
            logits: logits_buf.addr,
            logits_buf,
            mo,
            cand,
            step,
            cmd: None,
            timed,
            pre,
            step_score_groups: ctx.div_ceil(256).max(1) * 8,
            step_sparse_chunks: N_ATTN_CHUNKS,
            step_topk_long: false,
            topk,
            hot_ids,
            hot,
        };
        dec.rerecord()?;
        Ok(dec)
    }

    fn build_hot_cache(
        gpu: &Gpu,
        dw: &DeviceWeights,
        cfg: &model::nano::NanoConfig,
        pre: Option<&prefill::NanoPrefill>,
    ) -> Result<Option<HotCache>> {
        struct TS {
            src: u64,
            stride: u64,
            up: bool,
        }
        struct LS {
            layer: usize,
            tensors: Vec<TS>,
        }
        let mut specs: Vec<LS> = Vec::new();
        for il in 0..cfg.n_layer {
            if !cfg.moe[il] {
                continue;
            }
            let mut tensors = Vec::new();
            for up in [true, false] {
                let name = format!(
                    "blk.{il}.ffn_{}_exps.weight",
                    if up { "up" } else { "down" }
                );
                let Some(t) = dw.get(&name) else { continue };
                if t.heap != Heap::Host {
                    continue;
                }
                let stride = t.bytes / NE as u64;
                assert_eq!(stride * NE as u64, t.bytes, "expert stride {name}");
                assert_eq!(stride % 256, 0, "expert stride alignment {name}: {stride}");
                tensors.push(TS {
                    src: t.addr,
                    stride,
                    up,
                });
            }
            if !tensors.is_empty() {
                specs.push(LS { layer: il, tensors });
            }
        }
        if specs.is_empty() {
            return Ok(None);
        }
        let total_stride: u64 = specs
            .iter()
            .flat_map(|l| l.tensors.iter())
            .map(|t| t.stride)
            .sum();
        let n_tensors: usize = specs.iter().map(|l| l.tensors.len()).sum();
        let Some(p) = pre else {
            return Ok(None);
        };
        let (pool_addr, pool_size) = (p.arena_buf().addr, p.arena_size());
        let cap = ((pool_size / total_stride) as usize).min(NE as usize);
        if cap == 0 {
            eprintln!("hot cache disabled: pool {pool_size} B < expert group {total_stride} B");
            return Ok(None);
        }
        let mut tables = gpu.buffer(Heap::Bar, n_tensors as u64 * NE as u64 * 8)?;
        let mut tab_bytes = vec![0u8; n_tensors * NE as usize * 8];
        let mut tabs = vec![(0u64, 0u64); N_LAYER];
        let mut layers: Vec<HotLayer> = Vec::new();
        let mut tab_idx = 0usize;
        let mut pool_off = 0u64;
        for ls in &specs {
            let mut tensors = Vec::new();
            let mut expert_bytes = 0u64;
            for t in &ls.tensors {
                let tab_off = tab_idx * NE as usize * 8;
                for e in 0..NE as usize {
                    let a = t.src + e as u64 * t.stride;
                    let off = tab_off + e * 8;
                    tab_bytes[off..off + 8].copy_from_slice(&a.to_le_bytes());
                }
                let dst = pool_addr + pool_off;
                pool_off += cap as u64 * t.stride;
                let tab_addr = tables.addr + tab_off as u64;
                if t.up {
                    tabs[ls.layer].0 = tab_addr;
                } else {
                    tabs[ls.layer].1 = tab_addr;
                }
                tensors.push(HotTensor {
                    src: t.src,
                    stride: t.stride,
                    dst,
                    tab_off,
                });
                expert_bytes += t.stride;
                tab_idx += 1;
            }
            layers.push(HotLayer {
                layer: ls.layer,
                tensors,
                counts: vec![0u32; NE as usize],
                slot_of: vec![-1i32; NE as usize],
                slots: vec![None; cap],
                expert_bytes,
            });
        }
        assert!(
            pool_off <= pool_size,
            "hot cache {pool_off} B > pool {pool_size} B"
        );
        {
            let b = unsafe { tables.bytes_mut() };
            b[..tab_bytes.len()].copy_from_slice(&tab_bytes);
        }
        let jobs = gpu.buffer(Heap::Bar, ((2 + 4 * HOT_STEP_JOBS) * 8) as u64)?;
        let mut hot = HotCache {
            tables,
            tabs,
            jobs,
            layers,
            cursor: 0,
        };
        hot.clear_jobs();
        eprintln!(
            "hot cache: {} layers, {} tensors, {cap} slots/layer, {:.1} MiB",
            hot.layers.len(),
            n_tensors,
            (pool_off as f64) / 1048576.0
        );
        Ok(Some(hot))
    }

    fn hot_invalidate(&mut self) {
        if let Some(h) = self.hot.as_mut() {
            h.invalidate();
        }
    }

    fn hot_observe(&mut self) {
        if self.hot.is_none() {
            return;
        }
        let raw = unsafe { self.hot_ids.bytes_mut() }.to_vec();
        self.hot.as_mut().unwrap().observe(&raw);
    }

    pub fn ctx(&self) -> u32 {
        self.ctx
    }

    /// Reads the final hidden row (`self.head`, f32[E]) of the last decode step. Call between steps.
    pub fn read_hidden(&self) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; E as usize * 4];
        let off = self.head - self.scratch.buffer.addr;
        self.gpu.download(&self.scratch.buffer, off, &mut raw)?;
        let mut out = vec![0f32; E as usize];
        for (i, c) in raw.chunks_exact(4).enumerate() {
            out[i] = f32::from_le_bytes(c.try_into().unwrap());
        }
        Ok(out)
    }

    /// The last step's logits (f32, 262,144): the BAR buffer the sampler reads. Call between steps.
    pub fn logits(&mut self) -> &[f32] {
        // SAFETY: the GPU is idle between steps; the BAR buffer is mapped and coherent.
        let b = unsafe { self.logits_buf.bytes_mut() };
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, NANO_VOCAB as usize) }
    }

    pub fn rerecord(&mut self) -> Result<()> {
        self.cmd = None;
        let mut r = self.gpu.record(self.timed)?;
        self.record_step(&mut r);
        self.cmd = Some(r.finish()?);
        Ok(())
    }

    fn hc_read(&self, r: &mut Recorder<'_>, res: u64, read: u64, gamma: u64, out: u64) {
        r.dispatch(
            &self.k.hc_read,
            [1, 1, 1],
            &HcReadArgs {
                res,
                read,
                gamma,
                out,
                eps: self.eps,
            },
        );
    }

    /// Residual update (`hc`: mixer or FFN mix/write) fused with the following HC read (one norm
    /// or, with `second`, two). `add` reads `upd0 + upd1` (shared expert + latent up), else `upd0`.
    #[allow(clippy::too_many_arguments)]
    fn hc_update_read(
        &self,
        r: &mut Recorder<'_>,
        hc: NanoHcW,
        add: bool,
        upd0: u64,
        upd1: u64,
        read0: u64,
        gamma0: u64,
        out0: u64,
        second: Option<(u64, u64, u64)>,
    ) {
        let two = second.is_some();
        let (read1, gamma1, out1) = second.unwrap_or((0, 0, 0));
        let idx = ((hc.mix_f32 as usize) << 2) | ((add as usize) << 1) | (two as usize);
        r.dispatch(
            &self.k.hc_update_read[idx],
            [1, 1, 1],
            &HcUpdateReadArgs {
                res: self.res,
                mix: hc.mix,
                write: hc.write,
                upd0,
                upd1,
                read0,
                gamma0,
                out0,
                read1,
                gamma1,
                out1,
                eps: self.eps,
            },
        );
    }

    fn gdn_beta_alpha(&self, r: &mut Recorder<'_>, g: NanoGdnW, gs: GdnScratch) {
        if g.beta.ty == GgmlType::Q8_0 && g.alpha.ty == GgmlType::Q8_0 {
            r.dispatch(
                &self.k.q8_multi,
                [48, 1, 1],
                &Q8MultiArgs {
                    x: self.cur,
                    w0: g.beta.addr,
                    w1: g.alpha.addr,
                    w2: 0,
                    y0: gs.beta,
                    y1: gs.alpha,
                    y2: 0,
                    b1: GDN_R * GDN_H,
                    b2: GDN_R * GDN_H + GDN_H,
                },
            );
        } else {
            self.k.mv.record(
                r,
                g.beta.ty,
                g.beta.addr,
                E as u64,
                GDN_R * GDN_H,
                self.cur,
                gs.beta,
            );
            self.k.mv.record(
                r,
                g.alpha.ty,
                g.alpha.addr,
                E as u64,
                GDN_H,
                self.cur,
                gs.alpha,
            );
        }
    }

    fn moe_pre_route(&self, r: &mut Recorder<'_>, m: NanoMoeW, ms: MoeScratch) {
        self.k.mv.record(
            r,
            m.router.ty,
            m.router.addr,
            E as u64,
            NE,
            self.shortcut,
            ms.logits,
        );
        self.q8_latent(
            r,
            m.latent_down.ty,
            m.latent_down.addr,
            E,
            LAT,
            self.shortcut,
            ms.latent,
        );
    }

    fn moe_route(&self, r: &mut Recorder<'_>, m: NanoMoeW, ms: MoeScratch, il: usize) {
        r.dispatch(
            &self.k.moe_route,
            [1, 1, 1],
            &MoeRouteArgs {
                logits: ms.logits,
                probs_b: m.probs_b,
                ids: ms.ids,
                wts: ms.wts,
                ids_bar: self.hot_ids.addr + il as u64 * NU as u64 * 4,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn q8_latent(
        &self,
        r: &mut Recorder<'_>,
        ty: GgmlType,
        w: u64,
        k: u32,
        rows: u32,
        x: u64,
        y: u64,
    ) {
        if ty == GgmlType::Q8_0 {
            let (kernel, rpg) = if k == 3072 {
                (&self.k.q8_3072, 4u32)
            } else {
                (&self.k.q8_768, 16u32)
            };
            r.dispatch(
                kernel,
                [rows.div_ceil(rpg), 1, 1],
                &MvArgs {
                    w,
                    x,
                    y,
                    row_bytes: ty.row_bytes(k as u64) as u32,
                    units: k / 64,
                    rows,
                    x_div: 1,
                    ids: 0,
                    w_stride: 0,
                    x_stride: 0,
                    y_stride: 0,
                    x_col: 0,
                    y_col: 0,
                    lut: 0,
                    addr_tab: 0,
                },
            );
        } else {
            self.k.mv.record(r, ty, w, k as u64, rows, x, y);
        }
    }

    fn record_step(&self, r: &mut Recorder<'_>) {
        if let Some(hot) = &self.hot {
            r.dispatch(
                &self.k.hot_copy,
                [HOT_COPY_GROUPS_X, HOT_STEP_JOBS, 1],
                &HotCopyArgs {
                    jobs: hot.jobs.addr,
                    max_jobs: HOT_STEP_JOBS,
                    pad: 0,
                },
            );
            r.barrier();
        }
        // embed: e (step buffer) -> res[3][3072]
        r.dispatch(
            &self.k.embed,
            [DW / 256, 1, 1],
            &EmbedArgs {
                e: self.step.addr + STEP_EMBED,
                res: self.res,
            },
        );
        r.barrier();
        let step = self.step.addr;
        // Layer 0's input read; every later layer's read is fused into the previous residual update.
        {
            let lw = self.w.layers[0];
            if let Some(moe_read) = lw.hc_moe_read {
                r.dispatch(
                    &self.k.hc_read2,
                    [1, 1, 1],
                    &HcRead2Args {
                        res: self.res,
                        read0: lw.hc_attn.read,
                        gamma0: lw.attn_norm,
                        out0: self.cur,
                        read1: moe_read,
                        gamma1: lw.ffn_pre_exp_norm.unwrap(),
                        out1: self.shortcut,
                        eps: self.eps,
                    },
                );
            } else {
                self.hc_read(r, self.res, lw.hc_attn.read, lw.attn_norm, self.cur);
            }
        }
        r.barrier();
        for il in 0..N_LAYER {
            let lw = self.w.layers[il];
            let ls = self.layer_scratch[il];
            match lw.mixer {
                NanoMixerW::Gdn(g) => {
                    let gs = ls.gdn.unwrap();
                    let st = self.gdn_state[il].unwrap();
                    // qkv projections into one buffer
                    self.k
                        .mv
                        .record(r, g.q.ty, g.q.addr, E as u64, E, self.cur, gs.qkv);
                    self.k.mv.record(
                        r,
                        g.k.ty,
                        g.k.addr,
                        E as u64,
                        GDN_H * GDN_D * GDN_R,
                        self.cur,
                        gs.qkv + E as u64 * 4,
                    );
                    self.k.mv.record(
                        r,
                        g.v.ty,
                        g.v.addr,
                        E as u64,
                        GDN_H * GDN_V * GDN_R,
                        self.cur,
                        gs.qkv + (E + GDN_H * GDN_D * GDN_R) as u64 * 4,
                    );
                    if let (Some(NanoFfnW::Moe(m)), Some(ms)) = (lw.ffn, ls.moe) {
                        self.moe_pre_route(r, m, ms);
                    }
                    self.gdn_beta_alpha(r, g, gs);
                    r.barrier();
                    r.dispatch(
                        &self.k.gdn_conv_prep,
                        [GDN_H, 7, 1],
                        &GdnConvPrepArgs {
                            step,
                            qkv: gs.qkv,
                            cw: g.conv1d.addr,
                            ring: st.ring,
                            qn: gs.qn,
                            kn: gs.kn,
                            vn: gs.vn,
                        },
                    );
                    if let (Some(NanoFfnW::Moe(m)), Some(ms)) = (lw.ffn, ls.moe) {
                        self.moe_route(r, m, ms, il);
                    }
                    r.barrier();
                    r.dispatch(
                        &self.k.gdn_delta,
                        [16, GDN_H, 1],
                        &GdnDeltaArgs {
                            s: st.s,
                            qn: gs.qn,
                            kn: gs.kn,
                            vn: gs.vn,
                            beta: gs.beta,
                            alpha: gs.alpha,
                            dtb: g.dt_bias,
                            a: g.a,
                            o: gs.o,
                        },
                    );
                    self.k.mv.record(
                        r,
                        g.gate.ty,
                        g.gate.addr,
                        E as u64,
                        GDN_H * GDN_V,
                        self.cur,
                        gs.wg,
                    );
                    r.barrier();
                    r.dispatch(
                        &self.k.gdn_norm,
                        [GDN_H, 1, 1],
                        &GdnNormArgs {
                            o: gs.o,
                            wg: gs.wg,
                            nw: g.norm,
                            y: gs.y,
                            eps: self.eps,
                        },
                    );
                    r.barrier();
                    self.k.mv.record(
                        r,
                        g.out.ty,
                        g.out.addr,
                        (GDN_H * GDN_V) as u64,
                        E,
                        gs.y,
                        self.mo,
                    );
                }
                NanoMixerW::Attn(a) => {
                    let as_ = ls.attn.unwrap();
                    let cache = self.attn_cache[il].unwrap();
                    self.k
                        .mv
                        .record(r, a.q.ty, a.q.addr, E as u64, NH * HD, self.cur, as_.q);
                    let q8_attn = a.k.ty == GgmlType::Q8_0
                        && a.v.ty == GgmlType::Q8_0
                        && a.idx_k.ty == GgmlType::Q8_0;
                    if q8_attn {
                        r.dispatch(
                            &self.k.q8_multi,
                            [(2 * HD + IHD) / 2, 1, 1],
                            &Q8MultiArgs {
                                x: self.cur,
                                w0: a.k.addr,
                                w1: a.v.addr,
                                w2: a.idx_k.addr,
                                y0: as_.kf,
                                y1: as_.vf,
                                y2: as_.kraw,
                                b1: HD,
                                b2: 2 * HD,
                            },
                        );
                    } else {
                        self.k
                            .mv
                            .record(r, a.k.ty, a.k.addr, E as u64, HD, self.cur, as_.kf);
                        self.k
                            .mv
                            .record(r, a.v.ty, a.v.addr, E as u64, HD, self.cur, as_.vf);
                        self.k.mv.record(
                            r,
                            a.idx_k.ty,
                            a.idx_k.addr,
                            E as u64,
                            IHD,
                            self.cur,
                            as_.kraw,
                        );
                    }
                    self.k.mv.record(
                        r,
                        a.idx_q_b.ty,
                        a.idx_q_b.addr,
                        E as u64,
                        IH * IHD,
                        self.cur,
                        as_.iqf,
                    );
                    self.k.mv.record(
                        r,
                        a.idx_proj.ty,
                        a.idx_proj.addr,
                        E as u64,
                        IH,
                        self.cur,
                        as_.wproj,
                    );
                    if let (Some(NanoFfnW::Moe(m)), Some(ms)) = (lw.ffn, ls.moe) {
                        self.moe_pre_route(r, m, ms);
                    }
                    r.barrier();
                    if let (Some(NanoFfnW::Moe(m)), Some(ms)) = (lw.ffn, ls.moe) {
                        self.moe_route(r, m, ms, il);
                    }
                    r.dispatch(
                        &self.k.attn_prep,
                        [7, 1, 1],
                        &AttnPrepArgs {
                            step,
                            kf: as_.kf,
                            vf: as_.vf,
                            kraw: as_.kraw,
                            iqf: as_.iqf,
                            knw: a.idx_k_norm,
                            knb: a.idx_k_norm_b,
                            qnw: a.idx_q_norm,
                            qnb: a.idx_q_norm_b,
                            iq: as_.iq,
                            kc: cache.kc,
                            vc: cache.vc,
                            ikc: cache.ikc,
                        },
                    );
                    r.barrier();
                    let scale = 1.0 / (IH as f32 * IHD as f32).sqrt();
                    r.dispatch(
                        &self.k.attn_score_w,
                        [self.step_score_groups, 1, 1],
                        &AttnScoreArgs {
                            step,
                            iq: as_.iq,
                            wproj: as_.wproj,
                            ikc: cache.ikc,
                            score: as_.score,
                            scale,
                            nkv: self.ctx,
                        },
                    );
                    r.barrier();
                    self.topk.record_decode(
                        r,
                        step,
                        as_.score,
                        as_.sel,
                        as_.nsel,
                        IDX_TOP,
                        self.step_topk_long,
                        &self.k.attn_topk,
                    );
                    r.barrier();
                    let kq = 1.0 / (HD as f32).sqrt();
                    let sparse_kernel = if self.step_sparse_chunks >= 16 {
                        &self.k.attn_sparse_h4
                    } else {
                        &self.k.attn_sparse
                    };
                    let sparse_heads = if self.step_sparse_chunks >= 16 {
                        NH / 4
                    } else {
                        NH
                    };
                    r.dispatch(
                        sparse_kernel,
                        [self.step_sparse_chunks, sparse_heads, 1],
                        &AttnSparseArgs {
                            sel: as_.sel,
                            nsel: as_.nsel,
                            q: as_.q,
                            kc: cache.kc,
                            vc: cache.vc,
                            part: as_.part,
                            scale: kq,
                            nch: self.step_sparse_chunks,
                        },
                    );
                    r.barrier();
                    r.dispatch(
                        &self.k.attn_combine,
                        [NH, 1, 1],
                        &AttnCombineArgs {
                            part: as_.part,
                            o: as_.o,
                            nch: self.step_sparse_chunks,
                        },
                    );
                    r.barrier();
                    self.k
                        .mv
                        .record(r, a.out.ty, a.out.addr, (NH * HD) as u64, E, as_.o, self.mo);
                }
            }
            r.barrier();
            // The read after this residual update: the FFN input for layers with an FFN, else the
            // next layer's mixer input (and MoE shortcut), else the head read.
            let next = self.w.layers.get(il + 1).copied();
            let next_read = if let Some(nl) = next {
                if let Some(moe_read) = nl.hc_moe_read {
                    (
                        nl.hc_attn.read,
                        nl.attn_norm,
                        self.cur,
                        Some((moe_read, nl.ffn_pre_exp_norm.unwrap(), self.shortcut)),
                    )
                } else {
                    (nl.hc_attn.read, nl.attn_norm, self.cur, None)
                }
            } else {
                (self.w.hc_head_read, self.w.output_norm, self.head, None)
            };
            // FFN sublayer: the routed up kernel writes relu^2 directly into `h`.
            if let (Some(hc), Some(ffn_norm), Some(ffn)) = (lw.hc_ffn, lw.ffn_norm, lw.ffn) {
                // Mixer residual update + FFN input norm (`cur2`), fused.
                self.hc_update_read(
                    r, lw.hc_attn, false, self.mo, 0, hc.read, ffn_norm, self.cur2, None,
                );
                r.barrier();
                match ffn {
                    NanoFfnW::Moe(m) => {
                        let ms = ls.moe.unwrap();
                        let (up_tab, dn_tab) = self.hot.as_ref().map_or((0, 0), |h| h.tabs[il]);
                        let up_b = Batch {
                            slots: NU,
                            expert_cols: 1,
                            ids: ms.ids,
                            w_stride: m.up.stride,
                            x_stride: 0,
                            y_stride: SHFF,
                            x_div: NU,
                            cols: 1,
                            x_col: 0,
                            y_col: 0,

                            addr_tab: up_tab,
                        };
                        self.k.mv.record_batch(
                            r, m.up.ty, m.up.addr, LAT as u64, SHFF, ms.latent, ms.h, &up_b,
                        );
                        r.barrier();
                        let dn_b = Batch {
                            slots: NU,
                            expert_cols: 1,
                            ids: ms.ids,
                            w_stride: m.down.stride,
                            x_stride: SHFF,
                            y_stride: LAT,
                            x_div: 1,
                            cols: 1,
                            x_col: 0,
                            y_col: 0,

                            addr_tab: dn_tab,
                        };
                        self.k.mv.record_batch(
                            r,
                            m.down.ty,
                            m.down.addr,
                            SHFF as u64,
                            LAT,
                            ms.h,
                            ms.ys,
                            &dn_b,
                        );
                        self.k.mv.record(
                            r,
                            m.shexp_up.ty,
                            m.shexp_up.addr,
                            E as u64,
                            SHFF,
                            self.cur2,
                            ms.sh_up,
                        );
                        r.barrier();
                        r.dispatch(
                            &self.k.moe_combine_rmsnorm,
                            [1, 1, 1],
                            &MoeCombineRmsnormArgs {
                                ys: ms.ys,
                                wts: ms.wts,
                                gamma: m.routed_norm,
                                y: ms.lat2,
                                eps: self.eps,
                            },
                        );
                        r.dispatch(
                            &self.k.relu2,
                            [SHFF / 256, 1, 1],
                            &Relu2Args {
                                u: ms.sh_up,
                                h: ms.sh_h,
                                n: SHFF,
                                pad: 0,
                            },
                        );
                        r.barrier();
                        self.q8_latent(r, m.latent_up.ty, m.latent_up.addr, LAT, E, ms.lat2, ms.lu);
                        self.k.mv.record(
                            r,
                            m.shexp_down.ty,
                            m.shexp_down.addr,
                            SHFF as u64,
                            E,
                            ms.sh_h,
                            ms.sh,
                        );
                        r.barrier();
                        let (r0, g0, o0, second) = next_read;
                        self.hc_update_read(r, hc, true, ms.sh, ms.lu, r0, g0, o0, second);
                        r.barrier();
                    }
                    NanoFfnW::Dense(d) => {
                        let ds = ls.dense.unwrap();
                        self.k
                            .mv
                            .record(r, d.up.ty, d.up.addr, E as u64, DFF, self.cur2, ds.up);
                        r.barrier();
                        r.dispatch(
                            &self.k.relu2,
                            [DFF / 256, 1, 1],
                            &Relu2Args {
                                u: ds.up,
                                h: ds.h,
                                n: DFF,
                                pad: 0,
                            },
                        );
                        r.barrier();
                        self.k
                            .mv
                            .record(r, d.down.ty, d.down.addr, DFF as u64, E, ds.h, ds.out);
                        r.barrier();
                        let (r0, g0, o0, second) = next_read;
                        self.hc_update_read(r, hc, false, ds.out, 0, r0, g0, o0, second);
                        r.barrier();
                    }
                }
            } else {
                let (r0, g0, o0, second) = next_read;
                self.hc_update_read(r, lw.hc_attn, false, self.mo, 0, r0, g0, o0, second);
                r.barrier();
            }
        }
        // head: the head read was fused into the last residual update; LM head -> sampler
        self.k.mv.record(
            r,
            self.w.output.ty,
            self.w.output.addr,
            E as u64,
            NANO_VOCAB,
            self.head,
            self.logits,
        );
        r.barrier();
        self.k.smp.record(
            r,
            self.logits,
            NANO_VOCAB,
            self.cand,
            self.step.addr + STEP_PARAMS,
            self.step.addr + STEP_OUT,
            true,
        );
    }

    /// Zeroes the GDN state and conv rings (a fresh sequence starts at position 0; the attention
    /// caches are overwritten as the new sequence is written).
    pub fn reset(&mut self) -> Result<()> {
        let mut r = self.gpu.record(false)?;
        r.fill(&self.states.buffer, 0, self.states.buffer.size, 0);
        r.barrier();
        let cmd = r.finish()?;
        self.gpu.run(&cmd)?;
        if self.cmd.is_none() {
            self.rerecord()?;
        }
        Ok(())
    }

    /// Frees the Nano buffers and kernels; the weights are freed separately (`DeviceWeights::free`).
    pub fn destroy(mut self) {
        let g = self.gpu;
        self.cmd = None;
        if let Some(p) = self.pre.take() {
            p.destroy(g);
        }
        self.k.destroy(g);
        self.topk.destroy(g);
        g.free(self.scratch.buffer);
        g.free(self.states.buffer);
        for b in self.caches.drain(..) {
            g.free(b);
        }
        g.free(self.logits_buf);
        g.free(self.step);
        g.free(self.hot_ids);
        if let Some(h) = self.hot.take() {
            g.free(h.tables);
            g.free(h.jobs);
        }
    }

    /// The prefill chunk size in tokens (multiple of 64, at most [`PF_CHUNK`]): the largest that
    /// fits the device heap when the prefill state is first allocated.
    pub fn prefill_chunk(&mut self) -> Result<u32> {
        self.ensure_prefill()
    }

    fn ensure_prefill(&mut self) -> Result<u32> {
        if self.pre.is_none() {
            let chunk = prefill::fit_chunk(self.gpu, self.ctx)?;
            self.pre = Some(Box::new(prefill::NanoPrefill::new(
                self.gpu, self.ctx, chunk,
            )?));
        }
        Ok(self.pre.as_ref().unwrap().chunk)
    }

    /// Chunked prefill of `embs` (`n * 3072` f32 row-major token embeddings) at positions
    /// `pos0 .. pos0 + n`, advancing the GDN state and attention caches exactly as `step` would; the
    /// BAR logits buffer holds the last token's logits afterwards. Chunks are at most
    /// [`PF_CHUNK`] tokens (`prefill_chunk()` reports the fitting size).
    pub fn prefill(&mut self, embs: &[f32], pos0: u32) -> Result<()> {
        assert_eq!(
            embs.len() % E as usize,
            0,
            "prefill embeddings must be n * {E}"
        );
        let total = embs.len() / E as usize;
        if total == 0 {
            return Ok(());
        }
        assert!(
            pos0 as usize + total <= self.ctx as usize,
            "prefill beyond ctx {}",
            self.ctx
        );
        self.hot_invalidate();
        let chunk = self.ensure_prefill()? as usize;
        let Self {
            w,
            k,
            attn_cache,
            gdn_state,
            logits_buf,
            eps,
            pre,
            ..
        } = self;
        let pre = pre.as_mut().unwrap();
        let mut done = 0usize;
        while done < total {
            let n = (total - done).min(chunk);
            let chunk = &embs[done * E as usize..(done + n) * E as usize];
            pre.record_chunk(
                w,
                k,
                attn_cache,
                gdn_state,
                logits_buf.addr,
                chunk,
                pos0 + done as u32,
                *eps,
            )?;
            done += n;
        }
        Ok(())
    }

    /// One decode step: write pos / token / embedding / sampler params to the step buffer, run, read back.
    pub fn step(
        &mut self,
        tok: u32,
        pos: u32,
        emb: &[f32],
        p: &SampleParams,
    ) -> Result<(SampleOut, Option<gpu::Timings>)> {
        assert!(pos < self.ctx, "position {pos} beyond ctx {}", self.ctx);
        assert_eq!(emb.len() as u64, E as u64);
        // Grids of the attention scan are bounded by the current position: the causal score kernel
        // only needs groups up to pos, and topk selects at most min(pos + 1, IDX_TOP) tokens.
        let groups = (pos / 256 + 1).min(self.ctx.div_ceil(256).max(1)) * 8;
        let chunks =
            ((pos + 1).min(IDX_TOP).div_ceil(64) as usize).clamp(1, N_ATTN_CHUNKS as usize) as u32;
        let topk_long = pos >= IDX_TOP;
        if groups != self.step_score_groups
            || chunks != self.step_sparse_chunks
            || topk_long != self.step_topk_long
        {
            self.step_score_groups = groups;
            self.step_sparse_chunks = chunks;
            self.step_topk_long = topk_long;
            self.rerecord()?;
        }
        // SAFETY: the GPU is idle between steps.
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_EMBED as usize;
        for (i, v) in emb.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = STEP_PARAMS as usize;
        b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        let t = self.gpu.run(self.cmd.as_ref().unwrap())?;
        let o = STEP_OUT as usize;
        let out = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        self.hot_observe();
        Ok((out, t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `nano_attn_topk` against a CPU sort on synthetic scores: nkv <= k (full causal path) and
    /// nkv > k (radix select, incl. negative scores and ties). No model file is read.
    /// `cargo test -p engine --release --lib nano::tests::topk_select -- --ignored --nocapture`
    #[test]
    #[ignore = "needs the GPU"]
    fn topk_select() {
        let g = Gpu::new().unwrap();
        let k = NanoKernels::new(&g).unwrap();
        let nkv_max = 40000usize;
        let mut ar = g.arena(Heap::Device, 1 << 20).unwrap();
        let step = ar.alloc(256).unwrap().addr;
        let score = ar.alloc(nkv_max as u64 * 4).unwrap().addr;
        let sel = ar.alloc((IDX_TOP as usize * 4 + 256) as u64).unwrap().addr;
        let nsel = ar.alloc(256).unwrap().addr;
        let base = ar.buffer.addr;
        let mut st = Staging::new(&g, 1 << 20).unwrap();

        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut cases: Vec<(String, Vec<f32>)> = vec![];
        for &n in &[2048usize, 2049, 2050, 2051, 4096, 8192, 12000, 32768, 40000] {
            cases.push((
                format!("random-{n}"),
                (0..n).map(|_| (rnd() - 0.5) * 2.0).collect(),
            ));
        }
        cases.push((
            "all-equal-5000".into(),
            (0..5000).map(|_| 0.25f32).collect(),
        ));
        cases.push((
            "all-equal-12000".into(),
            (0..12000).map(|_| 0.25f32).collect(),
        ));
        cases.push((
            "ties-12000".into(),
            (0..12000)
                .map(|i| if i % 7 == 0 { -0.5 } else { rnd() - 0.5 })
                .collect(),
        ));
        cases.push((
            "ties-3000".into(),
            (0..3000)
                .map(|i| if i % 7 == 0 { -0.5 } else { rnd() - 0.5 })
                .collect(),
        ));
        cases.push((
            "bimodal-6000".into(),
            (0..6000)
                .map(|i| {
                    if i % 1000 == 0 {
                        5.0
                    } else {
                        -1.0 - (i % 13) as f32
                    }
                })
                .collect(),
        ));

        for (name, sc) in &cases {
            let n = sc.len();
            assert!(n <= nkv_max);
            let bytes: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
            st.upload(&g, &ar.buffer, score - base, &bytes).unwrap();
            st.upload(&g, &ar.buffer, step - base, &((n as u32 - 1).to_le_bytes()))
                .unwrap();
            st.flush(&g).unwrap();
            let mut r = g.record(false).unwrap();
            r.dispatch(
                &k.attn_topk,
                [1, 1, 1],
                &crate::nano::topk::AttnTopkArgs {
                    step,
                    score,
                    sel,
                    nsel,
                    k: IDX_TOP,
                },
            );
            let cmd = r.finish().unwrap();
            g.run(&cmd).unwrap();

            let mut ns = [0u8; 4];
            g.download(&ar.buffer, nsel - base, &mut ns).unwrap();
            let got_n = u32::from_le_bytes(ns) as usize;
            let mut sb = vec![0u8; got_n.max(1) * 4];
            g.download(&ar.buffer, sel - base, &mut sb).unwrap();
            let got: Vec<u32> = sb
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let want_n = n.min(IDX_TOP as usize);
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
            let mut want: Vec<u32> = idx[..want_n].iter().map(|&i| i as u32).collect();
            want.sort_unstable();
            assert_eq!(got_n, want_n, "{name}: nsel");
            assert_eq!(&got[..want_n], &want[..], "{name}: selection");
            println!("topk {name}: nkv {n} ok ({want_n} selected)");
        }
    }
}
