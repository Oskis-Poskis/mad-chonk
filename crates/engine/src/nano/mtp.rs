//! GPU decode of the Nano MTP head (block 40, separate GGUF: dense weights BF16/Q8_0, experts MXFP4):
//! one draft step per call on its own attention cache (`NanoMtpState` in the reference), reusing the
//! trunk's attention / MoE / norm kernels and the generic mat-vec (which now covers MXFP4).
//!
//! x = eh_proj · [rmsnorm(emb, enorm) | rmsnorm(h, hnorm)]; a = attn(rmsnorm(x, attn_norm));
//! res = x + a; out = moe(rmsnorm(res, ffn_norm), rmsnorm(x, ffn_pre_exp_norm));
//! hidden = rmsnorm(res + out, shared_head_norm); logits = output · hidden.
//! `h` is the target hidden row of the pairing position; `hidden` chains into the next draft step.

use super::*;

#[derive(Clone, Copy)]
pub struct NanoMtpW {
    /// Device copy of `output.weight`; `None` when the MTP head was loaded with
    /// [`load_mtp`](crate::nano::load_mtp)` (skip_output = true)` and a host-row shortlist supplies
    /// the draft head rows instead.
    pub output: Option<Mat>,
    pub eh_proj: Mat,
    pub enorm: u64,
    pub hnorm: u64,
    pub shared_head_norm: u64,
    pub attn_norm: u64,
    pub ffn_norm: u64,
    pub ffn_pre_exp_norm: u64,
    pub attn: NanoAttnW,
    pub moe: NanoMoeW,
}

impl NanoMtpW {
    /// Views the block-40 tensors of the MTP GGUF in `w` (loaded with `engine::weights::load`).
    pub fn from_weights(w: &DeviceWeights) -> NanoMtpW {
        let a = |name: &str| {
            let t = w
                .get(name)
                .unwrap_or_else(|| panic!("missing MTP tensor {name}"));
            Mat {
                ty: t.ty,
                addr: t.addr,
                stride: 0,
            }
        };
        let experts = |name: &str| {
            let t = w
                .get(name)
                .unwrap_or_else(|| panic!("missing MTP tensor {name}"));
            Mat {
                ty: t.ty,
                addr: t.addr,
                stride: t.bytes / NE as u64,
            }
        };
        let p = |s: &str| format!("blk.{N_LAYER}.{s}");
        NanoMtpW {
            output: w.get("output.weight").map(|t| Mat {
                ty: t.ty,
                addr: t.addr,
                stride: 0,
            }),
            eh_proj: a(&p("nextn.eh_proj.weight")),
            enorm: a(&p("nextn.enorm.weight")).addr,
            hnorm: a(&p("nextn.hnorm.weight")).addr,
            shared_head_norm: a(&p("nextn.shared_head_norm.weight")).addr,
            attn_norm: a(&p("attn_norm.weight")).addr,
            ffn_norm: a(&p("ffn_norm.weight")).addr,
            ffn_pre_exp_norm: a(&p("ffn_pre_exp_norm.weight")).addr,
            attn: NanoAttnW {
                q: a(&p("attn_q.weight")),
                k: a(&p("attn_k.weight")),
                v: a(&p("attn_v.weight")),
                out: a(&p("attn_output.weight")),
                idx_k: a(&p("indexer.attn_k.weight")),
                idx_q_b: a(&p("indexer.attn_q_b.weight")),
                idx_proj: a(&p("indexer.proj.weight")),
                idx_k_norm: a(&p("indexer.k_norm.weight")).addr,
                idx_k_norm_b: a(&p("indexer.k_norm.bias")).addr,
                idx_q_norm: a(&p("indexer.q_norm.weight")).addr,
                idx_q_norm_b: a(&p("indexer.q_norm.bias")).addr,
            },
            moe: NanoMoeW {
                router: a(&p("ffn_gate_inp.weight")),
                probs_b: a(&p("exp_probs_b.bias")).addr,
                up: experts(&p("ffn_up_exps.weight")),
                down: experts(&p("ffn_down_exps.weight")),
                latent_down: a(&p("ffn_latent_down.weight")),
                latent_up: a(&p("ffn_latent_up.weight")),
                routed_norm: a(&p("ffn_routed_norm.weight")).addr,
                shexp_up: a(&p("ffn_up_shexp.weight")),
                shexp_down: a(&p("ffn_down_shexp.weight")),
            },
        }
    }
}

/// Step-buffer layout of the MTP decoder (BAR): position, embedding, target hidden, sampler params, out.
const MTP_EMB: u64 = 64;
const MTP_H: u64 = MTP_EMB + E as u64 * 4;
const MTP_PARAMS: u64 = MTP_H + E as u64 * 4;
const MTP_OUT: u64 = MTP_PARAMS + std::mem::size_of::<SampleParams>() as u64;
const MTP_STEP_BYTES: u64 = 256 << 10;

#[derive(Clone, Copy)]
struct MtpScratch {
    cat: u64,
    x: u64,
    cur: u64,
    q: u64,
    kf: u64,
    vf: u64,
    kraw: u64,
    iqf: u64,
    wproj: u64,
    iq: u64,
    score: u64,
    sel: u64,
    nsel: u64,
    part: u64,
    ao: u64,
    aout: u64,
    res: u64,
    cur2: u64,
    routed: u64,
    logits: u64,
    ids: u64,
    wts: u64,
    latent: u64,
    up: u64,
    h: u64,
    ys: u64,
    moe_out: u64,
    lat2: u64,
    sh_up: u64,
    sh_h: u64,
    sh: u64,
    lu: u64,
    out: u64,
    cand: u64,
}

/// Draft-head shortlist for the MTP head: the LM-head rows of the tokens drafts may propose,
/// gathered into a compact head. Slots `< n_static` are fixed; the rest is a ring of recent
/// context tokens. The trunk still verifies every token with the full head.
struct NanoShortlist {
    /// Quantised rows, `cap` × the head's row bytes.
    head: Buffer,
    /// u32[cap] slot → token id (host-mapped).
    map: Buffer,
    cap: u32,
    n_static: u32,
    /// Bytes per head row (quantised `output.weight` row).
    row_bytes: u64,
    /// Host file source of the LM-head rows; `None` when rows are gathered from the device copy.
    host: Option<shortlist::HostRows>,
    /// Next ring position (counts up; slot = n_static + next % ring size).
    next: u32,
    /// token id → slot, or `u32::MAX`.
    slot_of: Vec<u32>,
    /// Slots whose rows still have to be gathered.
    dirty: Vec<u32>,
}

pub struct NanoMtpDecoder<'g> {
    gpu: &'g Gpu,
    w: NanoMtpW,
    k: NanoKernels,
    ctx: u32,
    eps: f32,
    n_past: usize,
    s: MtpScratch,
    cache: AttnCacheBuf,
    #[allow(dead_code)]
    scratch: Arena,
    #[allow(dead_code)]
    caches: Buffer,
    /// BAR: hidden [3072] of the last step (`h_nextn`, the next draft step's pairing hidden).
    hidden_bar: Buffer,
    logits_buf: Buffer,
    step: Buffer,
    short: Option<NanoShortlist>,
    /// Quantised type of `output.weight`; taken from the device copy when loaded, else from the
    /// model when the host-row shortlist is set.
    output_ty: Option<GgmlType>,
    /// Host-heap staging buffer for uploading shortlist rows from the host file.
    sl_stage: Option<Buffer>,
    timed: bool,
}

impl<'g> NanoMtpDecoder<'g> {
    pub fn new(gpu: &'g Gpu, dw: &DeviceWeights, ctx: u32, eps: f32) -> Result<NanoMtpDecoder<'g>> {
        Self::new_kv(gpu, dw, ctx, eps, NanoKv::default())
    }

    pub fn new_kv(
        gpu: &'g Gpu,
        dw: &DeviceWeights,
        ctx: u32,
        eps: f32,
        kv: NanoKv,
    ) -> Result<NanoMtpDecoder<'g>> {
        let w = NanoMtpW::from_weights(dw);
        let k = NanoKernels::new(gpu)?;
        let cache_buf = gpu.buffer(Heap::Device, kv.cache_bytes(ctx))?;
        let kplane = ctx as u64 * kv.row_bytes();
        let cache = AttnCacheBuf {
            kc: cache_buf.addr,
            vc: cache_buf.addr + kplane,
            ikc: cache_buf.addr + 2 * kplane,
            kv,
        };
        const ALIGN: u64 = 256;
        let sizes: [u64; 33] = [
            2 * E as u64 * 4,
            E as u64 * 4,
            E as u64 * 4,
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
            (NH * HD) as u64 * 4,
            E as u64 * 4,
            E as u64 * 4,
            E as u64 * 4,
            NE as u64 * 4,
            NU as u64 * 4,
            NU as u64 * 4,
            LAT as u64 * 4,
            NU as u64 * SHFF as u64 * 4,
            NU as u64 * SHFF as u64 * 4,
            NU as u64 * LAT as u64 * 4,
            LAT as u64 * 4,
            LAT as u64 * 4,
            SHFF as u64 * 4,
            SHFF as u64 * 4,
            E as u64 * 4,
            E as u64 * 4,
            E as u64 * 4,
        ];
        let cand_sz = cand_bytes(NANO_VOCAB);
        let mut total = cand_sz;
        for s in sizes {
            total += s.next_multiple_of(ALIGN);
        }
        let arena = gpu.arena(Heap::Device, total.next_multiple_of(ALIGN))?;
        let base = arena.buffer.addr;
        let mut cur = 0u64;
        let mut take = |n: u64| {
            cur = cur.next_multiple_of(ALIGN);
            let a = base + cur;
            cur += n;
            a
        };
        let s = MtpScratch {
            cat: take(sizes[0]),
            x: take(sizes[1]),
            cur: take(sizes[2]),
            q: take(sizes[3]),
            kf: take(sizes[4]),
            vf: take(sizes[5]),
            kraw: take(sizes[6]),
            iqf: take(sizes[7]),
            wproj: take(sizes[8]),
            iq: take(sizes[9]),
            score: take(sizes[10]),
            sel: take(sizes[11]),
            nsel: take(sizes[12]),
            part: take(sizes[13]),
            ao: take(sizes[14]),
            aout: take(sizes[15]),
            res: take(sizes[16]),
            cur2: take(sizes[17]),
            routed: take(sizes[18]),
            logits: take(sizes[19]),
            ids: take(sizes[20]),
            wts: take(sizes[21]),
            latent: take(sizes[22]),
            up: take(sizes[23]),
            h: take(sizes[24]),
            ys: take(sizes[25]),
            moe_out: take(sizes[26]),
            lat2: take(sizes[27]),
            sh_up: take(sizes[28]),
            sh_h: take(sizes[29]),
            sh: take(sizes[30]),
            lu: take(sizes[31]),
            out: take(sizes[32]),
            cand: take(cand_sz),
        };
        let hidden_bar = gpu.buffer(Heap::Bar, E as u64 * 4)?;
        let logits_buf = gpu.buffer(Heap::Bar, NANO_VOCAB as u64 * 4)?;
        let step = gpu.buffer(Heap::Bar, MTP_STEP_BYTES)?;
        Ok(NanoMtpDecoder {
            gpu,
            w,
            k,
            ctx,
            eps,
            n_past: 0,
            s,
            cache,
            scratch: arena,
            caches: cache_buf,
            hidden_bar,
            logits_buf,
            step,
            output_ty: w.output.map(|m| m.ty),
            short: None,
            sl_stage: None,
            timed: false,
        })
    }

    pub fn n_past(&self) -> usize {
        self.n_past
    }

    pub fn reset(&mut self) {
        self.n_past = 0;
    }

    /// Logits of the last draft step (f32, 262,144), from the BAR buffer the sampler reads.
    pub fn logits(&mut self) -> &[f32] {
        // SAFETY: the GPU is idle between steps; the BAR buffer is mapped and coherent.
        let b = unsafe { self.logits_buf.bytes_mut() };
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, NANO_VOCAB as usize) }
    }

    /// Hidden row (`h_nextn`, 3072 f32) of the last draft step.
    pub fn hidden(&mut self) -> &[f32] {
        let b = unsafe { self.hidden_bar.bytes_mut() };
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, E as usize) }
    }
}

mod attn;
mod moe;
mod shortlist;
mod step;
