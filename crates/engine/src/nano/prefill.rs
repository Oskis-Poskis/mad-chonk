//! Nano chunked prefill (N3): run a batch of prompt tokens through the trunk layer by layer on the
//! decode state (attention caches, GDN state), like the decode step but with the dense products as
//! f16 WMMA GEMMs ([`crate::gemm`], single f16) and the routed experts as grouped expert GEMMs
//! (`gemm_exp_*`). Elementwise / norm ops are batched kernels (`nano_*_b`); the sequential per-token
//! kernels of the decode step (GDN, attention prep/score/topk/sparse/combine) run token by token on
//! token-major buffers, each token's position coming from its own slot of the BAR position array.
//!
//! f16 GEMM differs from the decode path (f32 mat-vecs), so a prefill + decode continuation is gated
//! against the CPU reference (`--test nano_prefill`), not assumed equal to token-by-token decoding.
//! Chunks are [`PF_CHUNK`] tokens; a chunk is always part of the sequence.

use super::*;
use crate::gemm::{self, Gemm};

/// Tokens per prefill chunk (multiple of 64, the GEMM tile).
pub const PF_CHUNK: u32 = 256;

mod args;
use args::*;

pub(super) struct NanoPrefill<'g> {
    gpu: &'g Gpu,
    gemm: Gemm,
    b: Bufs,
    ctx: u32,
    /// BAR: f32[PF_CHUNK][E] embeddings of the chunk, written by the host before the run.
    emb: Buffer,
    /// BAR: u32[PF_CHUNK] positions of the chunk, one slot per token.
    pos: Buffer,
    embed_b: Kernel,
    hc_read_b: Kernel,
    hc_write_b: Kernel,
    rmsnorm_b: Kernel,
    route_b: Kernel,
    combine_pf: Kernel,
    sort: Kernel,
    gather: Kernel,
    exp: Vec<(GgmlType, Kernel)>,
    #[allow(dead_code)]
    arena: Arena,
}

impl<'g> NanoPrefill<'g> {
    pub(super) fn new(gpu: &'g Gpu, ctx: u32) -> Result<NanoPrefill<'g>> {
        let gemm = Gemm::new(gpu, false)?;
        let t = PF_CHUNK as u64;
        let slots = max_slots();
        let pairs = max_pairs();
        let items = max_items();
        // largest decoded weight: dense up (12288 rows x 3072) or down (3072 x 12288); largest packed
        // activation: dense down (PF_CHUNK tokens x 12288)
        let wd = gemm
            .w_scratch(DFF, E)
            .max(gemm.w_scratch(E, DFF))
            .max(gemm.w_scratch(GDN_H * GDN_D * GDN_R, E))
            .max(gemm.w_scratch(NH * HD, E));
        let x16 = gemm::x_bytes(PF_CHUNK, DFF);
        let mut total: u64 = 0;
        let mut bump = |n: u64| {
            let off = total.next_multiple_of(256);
            total = off + n;
            off
        };
        let tok_off = bump(t * STRIDES.iter().map(|&s| s as u64).sum::<u64>() * 4);
        let ids_off = bump(slots as u64 * 4);
        let pos_off = bump(slots as u64 * 4);
        let sop_off = bump(pairs as u64 * 4);
        let items_off = bump(items as u64 * 16);
        let wts_off = bump(t * NU as u64 * 4);
        let x16p_off = bump(gemm::x_bytes(pairs, LAT));
        let eu_off = bump(pairs as u64 * SHFF as u64 * 4);
        let eh16_off = bump(gemm::x_bytes(pairs, SHFF));
        let eys_off = bump(pairs as u64 * LAT as u64 * 4);
        let iq_off = bump(IH as u64 * IHD as u64 * 4);
        let score_off = bump(ctx as u64 * 4);
        let sel_off = bump(IDX_TOP as u64 * 4);
        let nsel_off = bump(256);
        let part_off = bump(NH as u64 * N_ATTN_CHUNKS as u64 * 258 * 4);
        let wd_off = bump(wd);
        let x16_off = bump(x16);
        let arena = gpu.arena(Heap::Device, total.next_multiple_of(256))?;
        let base = arena.buffer.addr;
        // token-major rows: each buffer at its cumulative offset (t rows of STRIDES[i] floats each)
        let mut fo: u64 = 0;
        let mut nxt = |i: usize| {
            let a = base + tok_off + fo * 4;
            fo += t * STRIDES[i] as u64;
            a
        };
        let b = Bufs {
            res: nxt(0),
            cur: nxt(1),
            cur2: nxt(2),
            shortcut: nxt(3),
            mo: nxt(4),
            head: nxt(5),
            qkv: nxt(6),
            conv: nxt(7),
            qn: nxt(8),
            kn: nxt(9),
            vn: nxt(10),
            gbeta: nxt(11),
            galpha: nxt(12),
            gor: nxt(13),
            go: nxt(14),
            gy: nxt(15),
            aq: nxt(16),
            ak: nxt(17),
            av: nxt(18),
            aik: nxt(19),
            aiqb: nxt(20),
            awp: nxt(21),
            ao: nxt(22),
            mm: nxt(23),
            mh: nxt(24),
            mlogits: nxt(25),
            mlat: nxt(26),
            mlat2: nxt(27),
            mlu: nxt(28),
            mshup: nxt(29),
            mshh: nxt(30),
            msh: nxt(31),
            mout: nxt(32),
            ids: base + ids_off,
            pair_of_slot: base + pos_off,
            slot_of_pair: base + sop_off,
            items: base + items_off,
            wts: base + wts_off,
            x16p: base + x16p_off,
            eu: base + eu_off,
            eh16: base + eh16_off,
            eys: base + eys_off,
            iq: base + iq_off,
            score: base + score_off,
            sel: base + sel_off,
            nsel: base + nsel_off,
            part: base + part_off,
            wd: base + wd_off,
            x16: base + x16_off,
        };
        let emb = gpu.buffer(Heap::Bar, t * E as u64 * 4)?;
        let pos = gpu.buffer(Heap::Bar, t * 4)?;
        let mut exp = Vec::new();
        for (ty, name, spv) in [
            (
                GgmlType::IQ4_XS,
                "gemm_exp_iq4_xs",
                kernels::GEMM_EXP_IQ4_XS,
            ),
            (GgmlType::IQ3_S, "gemm_exp_iq3_s", kernels::GEMM_EXP_IQ3_S),
            (
                GgmlType::IQ3_XXS,
                "gemm_exp_iq3_xxs",
                kernels::GEMM_EXP_IQ3_XXS,
            ),
            (GgmlType::IQ2_S, "gemm_exp_iq2_s", kernels::GEMM_EXP_IQ2_S),
            (
                GgmlType::IQ2_XS,
                "gemm_exp_iq2_xs",
                kernels::GEMM_EXP_IQ2_XS,
            ),
            (
                GgmlType::IQ2_XXS,
                "gemm_exp_iq2_xxs",
                kernels::GEMM_EXP_IQ2_XXS,
            ),
        ] {
            exp.push((ty, gpu.kernel(name, spv, 32, &[0, 1, 0])?));
        }
        Ok(NanoPrefill {
            gpu,
            gemm,
            b,
            ctx,
            emb,
            pos,
            embed_b: gpu.kernel("nano_embed_b", kernels::NANO_EMBED_B, 32, &[])?,
            hc_read_b: gpu.kernel("nano_hc_read_b", kernels::NANO_HC_READ_B, 32, &[])?,
            hc_write_b: gpu.kernel("nano_hc_write_b", kernels::NANO_HC_WRITE_B, 32, &[])?,
            rmsnorm_b: gpu.kernel("nano_rmsnorm_b", kernels::NANO_RMSNORM_B, 32, &[])?,
            route_b: gpu.kernel("nano_moe_route_b", kernels::NANO_MOE_ROUTE_B, 32, &[])?,
            combine_pf: gpu.kernel("nano_moe_combine_pf", kernels::NANO_MOE_COMBINE_PF, 32, &[])?,
            sort: gpu.kernel("nano_moe_sort", kernels::NANO_MOE_SORT, 32, &[])?,
            gather: gpu.kernel("nano_moe_gather", kernels::NANO_MOE_GATHER, 32, &[])?,
            exp,
            arena,
        })
    }

    fn exp_kernel(&self, ty: GgmlType) -> &Kernel {
        &self
            .exp
            .iter()
            .find(|e| e.0 == ty)
            .unwrap_or_else(|| panic!("nano prefill: no expert GEMM for {ty:?}"))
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
        r.dispatch(
            &self.hc_write_b,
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
        assert!((1..=PF_CHUNK).contains(&n));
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
                    self.gdn(&mut r, k, m, lw.hc_attn, st, n, eps);
                }
                NanoMixerW::Attn(m) => {
                    let cache = attn_cache[il].unwrap();
                    self.attn(&mut r, k, m, lw.hc_attn, cache, n, pos0);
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
