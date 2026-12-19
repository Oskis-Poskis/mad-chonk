//! Nano prefill, attention sublayer: batched f16 GEMMs for q/k/v/indexer projections and the output
//! projection; the per-token decode kernels (prep, score, topk, sparse, combine) over the shared cache.

use super::*;

impl NanoPrefill<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn(
        &self,
        r: &mut Recorder<'_>,
        k: &NanoKernels,
        a: NanoAttnW,
        hc: NanoHcW,
        cache: AttnCacheBuf,
        n: u32,
        pos0: u32,
    ) {
        let b = self.b;
        self.dense(r, &a.q, E, NH * HD, b.cur, E, n, b.aq, NH * HD);
        self.dense(r, &a.k, E, HD, b.cur, E, n, b.ak, HD);
        self.dense(r, &a.v, E, HD, b.cur, E, n, b.av, HD);
        self.dense(r, &a.idx_k, E, IHD, b.cur, E, n, b.aik, IHD);
        self.dense(r, &a.idx_q_b, E, IH * IHD, b.cur, E, n, b.aiqb, IH * IHD);
        // indexer.proj has 4 rows; its GEMM pads to 64 rows (row stride 64, first 4 used)
        self.dense(r, &a.idx_proj, E, IH, b.cur, E, n, b.awp, 64);
        r.barrier();
        let scale = 1.0 / (IH as f32 * IHD as f32).sqrt();
        let kq = 1.0 / (HD as f32).sqrt();
        for t in 0..n {
            let pos = pos0 + t;
            let pos_ptr = self.pos.addr + 4 * t as u64;
            r.dispatch(
                &k.attn_prep,
                [7, 1, 1],
                &AttnPrepArgs {
                    step: pos_ptr,
                    kf: row(b.ak, t, HD),
                    vf: row(b.av, t, HD),
                    kraw: row(b.aik, t, IHD),
                    iqf: row(b.aiqb, t, IH * IHD),
                    knw: a.idx_k_norm,
                    knb: a.idx_k_norm_b,
                    qnw: a.idx_q_norm,
                    qnb: a.idx_q_norm_b,
                    iq: b.iq,
                    kc: cache.kc,
                    vc: cache.vc,
                    ikc: cache.ikc,
                },
            );
            r.barrier();
            r.dispatch(
                &k.attn_score,
                [(pos + 1).div_ceil(256), 1, 1],
                &AttnScoreArgs {
                    step: pos_ptr,
                    iq: b.iq,
                    wproj: row(b.awp, t, 64),
                    ikc: cache.ikc,
                    score: b.score,
                    scale,
                    nkv: self.ctx,
                },
            );
            r.barrier();
            r.dispatch(
                &k.attn_topk,
                [1, 1, 1],
                &AttnTopkArgs {
                    step: pos_ptr,
                    score: b.score,
                    sel: b.sel,
                    nsel: b.nsel,
                    k: IDX_TOP,
                },
            );
            r.barrier();
            r.dispatch(
                &k.attn_sparse,
                [N_ATTN_CHUNKS, NH, 1],
                &AttnSparseArgs {
                    sel: b.sel,
                    nsel: b.nsel,
                    q: row(b.aq, t, NH * HD),
                    kc: cache.kc,
                    vc: cache.vc,
                    part: b.part,
                    scale: kq,
                    nch: N_ATTN_CHUNKS,
                },
            );
            r.barrier();
            r.dispatch(
                &k.attn_combine,
                [NH, 1, 1],
                &AttnCombineArgs {
                    part: b.part,
                    o: row(b.ao, t, NH * HD),
                    nch: N_ATTN_CHUNKS,
                },
            );
            r.barrier();
        }
        // output projection wo: 4096 -> 3072 into mo
        self.dense(r, &a.out, NH * HD, E, b.ao, NH * HD, n, b.mo, E);
        r.barrier();
        self.hc_write_b(r, hc, b.mo, n, E);
    }
}
