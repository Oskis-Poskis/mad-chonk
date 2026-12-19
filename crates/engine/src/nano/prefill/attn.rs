//! Nano prefill, attention sublayer: batched f16 GEMMs for q/k/v/indexer projections and the output
//! projection; batched prep / score / topk and a fused sparse+combine kernel over the shared cache.

use super::*;

impl NanoPrefill<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn(
        &self,
        r: &mut Recorder<'_>,
        a: NanoAttnW,
        hc: NanoHcW,
        cache: AttnCacheBuf,
        n: u32,
        pos0: u32,
    ) {
        let b = self.b;
        self.pack_act(r, b.cur, E, E, n);
        self.dense_packed(r, &a.q, E, NH * HD, n, b.aq, NH * HD);
        self.dense_packed(r, &a.k, E, HD, n, b.ak, HD);
        self.dense_packed(r, &a.v, E, HD, n, b.av, HD);
        self.dense_packed(r, &a.idx_k, E, IHD, n, b.aik, IHD);
        self.dense_packed(r, &a.idx_q_b, E, IH * IHD, n, b.aiqb, IH * IHD);
        // indexer.proj has 4 rows; its GEMM pads to 64 rows (row stride 64, first 4 used)
        self.dense_packed(r, &a.idx_proj, E, IH, n, b.awp, 64);
        r.barrier();
        let scale = 1.0 / (IH as f32 * IHD as f32).sqrt();
        let kq = 1.0 / (HD as f32).sqrt();
        // prep: LN indexer q (in place into aiqb), write k / v / indexer k to the cache
        r.dispatch(
            &self.attn_prep_b,
            [7, n, 1],
            &AttnPrepBArgs {
                step: self.pos.addr,
                kf: b.ak,
                vf: b.av,
                kraw: b.aik,
                iqf: b.aiqb,
                knw: a.idx_k_norm,
                knb: a.idx_k_norm_b,
                qnw: a.idx_q_norm,
                qnb: a.idx_q_norm_b,
                kc: cache.kc,
                vc: cache.vc,
                ikc: cache.ikc,
            },
        );
        r.barrier();
        // indexer scores over the whole cache, token-major (row stride ctx)
        r.dispatch(
            &self.attn_score_b,
            [(pos0 + n).div_ceil(256), n, 1],
            &AttnScoreBArgs {
                step: self.pos.addr,
                iq: b.aiqb,
                wproj: b.awp,
                ikc: cache.ikc,
                score: b.score,
                scale,
                nkv: self.ctx,
            },
        );
        r.barrier();
        // top-k selection per token
        r.dispatch(
            &self.attn_topk_b,
            [n, 1, 1],
            &AttnTopkBArgs {
                step: self.pos.addr,
                score: b.score,
                sel: b.sel,
                nsel: b.nsel,
                k: IDX_TOP,
                stride: self.ctx,
            },
        );
        r.barrier();
        // fused sparse attention + online-softmax combine, 8 q heads per workgroup
        r.dispatch(
            &self.attn_sparse_b,
            [NH / 8, n, 1],
            &AttnSparseBArgs {
                sel: b.sel,
                nsel: b.nsel,
                q: b.aq,
                kc: cache.kc,
                vc: cache.vc,
                o: b.ao,
                scale: kq,
                nch: N_ATTN_CHUNKS,
            },
        );
        r.barrier();
        // output projection wo: 4096 -> 3072 into mo
        self.dense(r, &a.out, NH * HD, E, b.ao, NH * HD, n, b.mo, E);
        r.barrier();
        self.hc_write_b(r, hc, b.mo, n, E);
    }
}
