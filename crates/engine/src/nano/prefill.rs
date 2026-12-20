//! Nano chunked prefill (N3): run a batch of prompt tokens through the trunk layer by layer on the
//! decode state (attention caches, GDN state), like the decode step but with the dense products as
//! f16 WMMA GEMMs ([`crate::gemm`], single f16) and the routed experts as grouped expert GEMMs
//! (`gemm_exp_*`). Elementwise / norm ops and the GDN / attention sublayers are batched kernels
//! (`nano_*_b`): a persistent delta kernel keeps the GDN state in registers over the chunk and the
//! sparse attention kernel fuses sparse attention with online-softmax combine. Each token's position
//! comes from its own slot of the BAR position array.
//!
//! f16 GEMM differs from the decode path (f32 mat-vecs), so a prefill + decode continuation is gated
//! against the CPU reference (`--test nano_prefill`), not assumed equal to token-by-token decoding.
//! Chunks are [`PF_CHUNK`] tokens; a chunk is always part of the sequence.

use super::*;
use crate::gemm::Gemm;

/// Tokens per prefill chunk (multiple of 64, the GEMM tile).
pub const PF_CHUNK: u32 = 1024;

/// Tokens per attention sub-batch inside a chunk: the indexer score buffer holds at most this many
/// token rows, and score / top-k / sparse attention run one sub-batch at a time so the scratch is
/// `PF_ATTN_BATCH * ctx` floats instead of `PF_CHUNK * ctx` (192 MiB vs 512 MiB at 128K).
pub const PF_ATTN_BATCH: u32 = 384;

mod args;
use args::*;
mod args_b;
use args_b::*;
mod layout;

pub(super) struct NanoPrefill<'g> {
    gpu: &'g Gpu,
    gemm: Gemm,
    b: Bufs,
    ctx: u32,
    /// Maximum tokens in one prefill chunk (a multiple of 64, at most [`PF_CHUNK`]).
    pub(super) chunk: u32,
    /// BAR: f32[chunk][E] embeddings of the chunk, written by the host before the run.
    emb: Buffer,
    /// BAR: u32[chunk] positions of the chunk, one slot per token.
    pos: Buffer,
    embed_b: Kernel,
    hc_read_b: Kernel,
    hc_write_b: Kernel,
    hc_write_b_f32: Kernel,
    rmsnorm_b: Kernel,
    route_b: Kernel,
    combine_pf: Kernel,
    moe_hist: Kernel,
    moe_prefix: Kernel,
    moe_scatter: Kernel,
    gather: Kernel,
    gdn_conv_b: Kernel,
    gdn_ring_b: Kernel,
    gdn_prep_b: Kernel,
    gdn_delta_b: Kernel,
    gdn_norm_b: Kernel,
    attn_prep_b: Kernel,
    attn_score_wmma: Kernel,
    attn_topk_b: Kernel,
    attn_wmma: Kernel,
    exp_up: Vec<(GgmlType, Kernel)>,
    exp_down: Vec<(GgmlType, Kernel)>,
    #[allow(dead_code)]
    arena: Arena,
}

/// Device bytes the prefill allocates on top of the weights for a chunk of `chunk` tokens:
/// the arena, the GEMM grid buffer, and (when the BAR heap shares the device heap) the BAR
/// embedding and position buffers.
pub(super) fn fixed_bytes(ctx: u32, chunk: u32, bar_shared: bool) -> u64 {
    let mut n =
        layout::arena_bytes(chunk, ctx) + quant::iq_tables::vk_iq_grids_bytes().len() as u64;
    if bar_shared {
        n += chunk as u64 * E as u64 * 4 + chunk as u64 * 4;
    }
    n
}

/// The largest chunk size (multiple of 64, at most [`PF_CHUNK`]) whose prefill allocations fit in
/// the device heap right now, keeping [`gpu::DEVICE_KEEP`] free.
pub(super) fn fit_chunk(gpu: &Gpu, ctx: u32) -> Result<u32> {
    let bar_shared = gpu.heap_index(Heap::Bar)? == gpu.heap_index(Heap::Device)?;
    let mut chunk = PF_CHUNK;
    loop {
        match gpu.check_budget(
            Heap::Device,
            fixed_bytes(ctx, chunk, bar_shared),
            gpu::DEVICE_KEEP,
        ) {
            Ok(()) => return Ok(chunk),
            Err(gpu::Error::OutOfBudget { .. }) if chunk > 64 => chunk -= 64,
            Err(e) => return Err(e),
        }
    }
}

impl<'g> NanoPrefill<'g> {
    pub(super) fn new(gpu: &'g Gpu, ctx: u32, chunk: u32) -> Result<NanoPrefill<'g>> {
        assert!(
            (1..=PF_CHUNK).contains(&chunk) && chunk.is_multiple_of(64),
            "prefill chunk {chunk}"
        );
        let gemm = Gemm::new(gpu, false)?;
        gemm.form.set(crate::gemm::Form {
            ahead: 4,
            ..Default::default()
        });
        let t = chunk as u64;
        let (offs, total) = layout::layout(
            &gemm,
            chunk,
            ctx,
            max_slots_for(chunk),
            max_pairs_for(chunk),
            max_items_for(chunk),
        );
        let arena = gpu.arena(Heap::Device, total.next_multiple_of(256))?;
        let b = offs.at(arena.buffer.addr);
        let emb = gpu.buffer(Heap::Bar, t * E as u64 * 4)?;
        let pos = gpu.buffer(Heap::Bar, t * 4)?;
        let (exp_up, exp_down) = exp_kernels(gpu)?;
        Ok(NanoPrefill {
            gpu,
            gemm,
            b,
            ctx,
            chunk,
            emb,
            pos,
            embed_b: gpu.kernel("nano_embed_b", kernels::NANO_EMBED_B, 32, &[])?,
            hc_read_b: gpu.kernel("nano_hc_read_b", kernels::NANO_HC_READ_B, 32, &[])?,
            hc_write_b: gpu.kernel("nano_hc_write_b", kernels::NANO_HC_WRITE_B, 32, &[])?,
            hc_write_b_f32: gpu.kernel("nano_hc_write_b", kernels::NANO_HC_WRITE_B, 32, &[1])?,
            rmsnorm_b: gpu.kernel("nano_rmsnorm_b", kernels::NANO_RMSNORM_B, 32, &[])?,
            route_b: gpu.kernel("nano_moe_route_b", kernels::NANO_MOE_ROUTE_B, 32, &[])?,
            combine_pf: gpu.kernel("nano_moe_combine_pf", kernels::NANO_MOE_COMBINE_PF, 32, &[])?,
            moe_hist: gpu.kernel("nano_moe_hist", kernels::NANO_MOE_HIST, 32, &[])?,
            moe_prefix: gpu.kernel("nano_moe_prefix", kernels::NANO_MOE_PREFIX, 32, &[])?,
            moe_scatter: gpu.kernel("nano_moe_scatter", kernels::NANO_MOE_SCATTER, 32, &[])?,
            gather: gpu.kernel("nano_moe_gather", kernels::NANO_MOE_GATHER, 32, &[])?,
            gdn_conv_b: gpu.kernel("nano_gdn_conv_b", kernels::NANO_GDN_CONV_B, 32, &[])?,
            gdn_ring_b: gpu.kernel("nano_gdn_ring_b", kernels::NANO_GDN_RING_B, 32, &[])?,
            gdn_prep_b: gpu.kernel("nano_gdn_prep_b", kernels::NANO_GDN_PREP_B, 32, &[])?,
            gdn_delta_b: gpu.kernel("nano_gdn_delta_b", kernels::NANO_GDN_DELTA_B, 32, &[16])?,
            gdn_norm_b: gpu.kernel("nano_gdn_norm_b", kernels::NANO_GDN_NORM_B, 32, &[])?,
            attn_prep_b: gpu.kernel("nano_attn_prep_b", kernels::NANO_ATTN_PREP_B, 32, &[])?,
            attn_score_wmma: gpu.kernel(
                "nano_attn_score_wmma",
                kernels::NANO_ATTN_SCORE_WMMA,
                32,
                &[],
            )?,
            attn_topk_b: gpu.kernel("nano_attn_topk_b", kernels::NANO_ATTN_TOPK_B, 32, &[])?,
            attn_wmma: gpu.kernel("nano_attn_wmma", kernels::NANO_ATTN_WMMA, 32, &[])?,
            exp_up,
            exp_down,
            arena,
        })
    }

    /// Device buffer backing the prefill arena (unused between chunks; decode may reuse it).
    pub(super) fn arena_buf(&self) -> &Buffer {
        &self.arena.buffer
    }

    pub(super) fn arena_size(&self) -> u64 {
        self.arena.buffer.size
    }

    fn exp_up_kernel(&self, ty: GgmlType) -> &Kernel {
        &self
            .exp_up
            .iter()
            .find(|e| e.0 == ty)
            .unwrap_or_else(|| panic!("nano prefill: no expert up GEMM for {ty:?}"))
            .1
    }

    fn exp_down_kernel(&self, ty: GgmlType) -> &Kernel {
        &self
            .exp_down
            .iter()
            .find(|e| e.0 == ty)
            .unwrap_or_else(|| panic!("nano prefill: no expert down GEMM for {ty:?}"))
            .1
    }

    /// One dense product of the chunk: `c[t][0 .. rows] = W · x[t]` for `t < n`, f16 operands.
    #[allow(clippy::too_many_arguments)]
    fn dense(
        &self,
        r: &mut Recorder<'_>,
        m: &Mat,
        k: u32,
        rows: u32,
        x: u64,
        x_stride: u32,
        n: u32,
        c: u64,
        c_stride: u32,
    ) {
        self.gemm.record_decode(r, m.ty, m.addr, k, rows, self.b.wd);
        self.gemm.record_pack(r, x, x_stride, k, n, self.b.x16, 0);
        r.barrier();
        self.gemm
            .record_mul(r, self.b.wd, rows, k, self.b.x16, 0, n, c, c_stride);
        r.barrier();
    }

    /// Packs the activation rows shared by a group of dense products into the f16 tiles once
    /// (a following [`NanoPrefill::dense_packed`] decodes each weight matrix and multiplies them).
    fn pack_act(&self, r: &mut Recorder<'_>, x: u64, x_stride: u32, k: u32, n: u32) {
        self.gemm.record_pack(r, x, x_stride, k, n, self.b.x16, 0);
    }

    /// Dense product using the already packed activation tiles (same `k`), without repacking.
    #[allow(clippy::too_many_arguments)]
    fn dense_packed(
        &self,
        r: &mut Recorder<'_>,
        m: &Mat,
        k: u32,
        rows: u32,
        n: u32,
        c: u64,
        c_stride: u32,
    ) {
        self.gemm.record_decode(r, m.ty, m.addr, k, rows, self.b.wd);
        r.barrier();
        self.gemm
            .record_mul(r, self.b.wd, rows, k, self.b.x16, 0, n, c, c_stride);
        r.barrier();
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_b(
        &self,
        r: &mut Recorder<'_>,
        res: u64,
        read: u64,
        gamma: u64,
        o: u64,
        n: u32,
        s_res: u32,
        s_o: u32,
        eps: f32,
    ) {
        r.dispatch(
            &self.hc_read_b,
            [n, 1, 1],
            &HcReadBArgs {
                res,
                read,
                gamma,
                o,
                eps,
                stride_res: s_res,
                stride_o: s_o,
            },
        );
    }

    fn hc_write_b(&self, r: &mut Recorder<'_>, hc: NanoHcW, update: u64, n: u32, s_upd: u32) {
        let kernel = if hc.mix_f32 {
            &self.hc_write_b_f32
        } else {
            &self.hc_write_b
        };
        r.dispatch(
            kernel,
            [HC, n * 12, 1],
            &HcWriteBArgs {
                res: self.b.res,
                mix: hc.mix,
                write: hc.write,
                update,
                stride_res: DW,
                stride_upd: s_upd,
            },
        );
    }

    /// Hidden states, logits and state advance for a chunk of `n` tokens starting at `pos0`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_chunk(
        &mut self,
        w: &NanoWeightsW,
        k: &NanoKernels,
        attn_cache: &[Option<AttnCacheBuf>],
        gdn_state: &[Option<GdnStateBuf>],
        logits: u64,
        embs: &[f32],
        pos0: u32,
        eps: f32,
    ) -> Result<()> {
        let n = (embs.len() / E as usize) as u32;
        assert!((1..=self.chunk).contains(&n));
        assert_eq!(embs.len(), n as usize * E as usize);
        // SAFETY: the GPU is idle between calls; the BAR buffers are mapped and coherent.
        unsafe {
            let e = self.emb.bytes_mut();
            let src = std::slice::from_raw_parts(embs.as_ptr() as *const u8, embs.len() * 4);
            e[..src.len()].copy_from_slice(src);
            let p = self.pos.bytes_mut();
            for t in 0..n as usize {
                p[4 * t..4 * t + 4].copy_from_slice(&(pos0 + t as u32).to_le_bytes());
            }
        }
        let mut r = self.gpu.record(false)?;
        r.dispatch(
            &self.embed_b,
            [DW / 256, n, 1],
            &EmbedBArgs {
                e: self.emb.addr,
                res: self.b.res,
            },
        );
        r.barrier();
        for il in 0..w.layers.len() {
            let lw = w.layers[il];
            self.hc_read_b(
                &mut r,
                self.b.res,
                lw.hc_attn.read,
                lw.attn_norm,
                self.b.cur,
                n,
                DW,
                E,
                eps,
            );
            if let (Some(hc), Some(norm)) = (lw.hc_moe_read, lw.ffn_pre_exp_norm) {
                self.hc_read_b(&mut r, self.b.res, hc, norm, self.b.shortcut, n, DW, E, eps);
            }
            r.barrier();
            match lw.mixer {
                NanoMixerW::Gdn(m) => {
                    let st = gdn_state[il].unwrap();
                    self.gdn(&mut r, m, lw.hc_attn, st, n, pos0, eps);
                }
                NanoMixerW::Attn(m) => {
                    let cache = attn_cache[il].unwrap();
                    self.attn(&mut r, m, lw.hc_attn, cache, n, pos0);
                }
            }
            r.barrier();
            if let (Some(hc), Some(norm), Some(ffn)) = (lw.hc_ffn, lw.ffn_norm, lw.ffn) {
                self.hc_read_b(
                    &mut r,
                    self.b.res,
                    hc.read,
                    norm,
                    self.b.cur2,
                    n,
                    DW,
                    E,
                    eps,
                );
                r.barrier();
                match ffn {
                    NanoFfnW::Moe(m) => self.moe(&mut r, k, m, hc, n, eps),
                    NanoFfnW::Dense(d) => self.dense_ffn(&mut r, k, d, hc, n),
                }
                r.barrier();
            }
        }
        // head: hidden rows [n][E] in b.head, last row's logits
        self.hc_read_b(
            &mut r,
            self.b.res,
            w.hc_head_read,
            w.output_norm,
            self.b.head,
            n,
            DW,
            E,
            eps,
        );
        r.barrier();
        let last = row(self.b.head, n - 1, E);
        k.mv.record(
            &mut r,
            w.output.ty,
            w.output.addr,
            E as u64,
            NANO_VOCAB,
            last,
            logits,
        );
        r.barrier();
        let cmd = r.finish()?;
        self.gpu.run(&cmd)?;
        Ok(())
    }
}

mod attn;
mod ffn;
mod gdn;
