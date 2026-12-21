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
            &self.attn_prep_b[cache.kv.idx()],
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
        // score / top-k / sparse attention run in sub-batches that fit the score buffer (at most
        // PF_ATTN_BATCH token rows). Per-token kernel pointers are shifted by the sub-batch offset.
        let sb_max = self.chunk.min(PF_ATTN_BATCH);
        let score_rows = sb_max as u64;
        let mut t0 = 0u32;
        while t0 < n {
            let m = sb_max.min(n - t0);
            let t64 = t0 as u64;
            let end_pos = pos0 + t0 + m;
            r.dispatch(
                &self.attn_score_wmma,
                [end_pos.div_ceil(128), m.div_ceil(4), 1],
                &AttnScoreBArgs {
                    step: self.pos.addr + t64 * 4,
                    iq: b.aiqb + t64 * (IH * IHD) as u64 * 4,
                    wproj: b.awp + t64 * 64 * 4,
                    ikc: cache.ikc,
                    score: b.score,
                    scale,
                    nkv: self.ctx,
                    n: m,
                },
            );
            r.barrier();
            r.dispatch(
                &self.attn_topk_b,
                [m, 1, 1],
                &AttnTopkBArgs {
                    step: self.pos.addr + t64 * 4,
                    score: b.score,
                    sel: b.sel + t64 * IDX_TOP as u64 * 4,
                    nsel: b.nsel + t64 * 4,
                    k: IDX_TOP,
                    stride: self.ctx,
                },
            );
            r.barrier();
            // WMMA sparse attention: per token 16 heads x nsel scores use 32768 floats of scratch;
            // split further only when a sub-batch's rows cannot hold that scratch.
            let batch = ((score_rows * self.ctx as u64) / 32768).clamp(1, m as u64) as u32;
            let mut s0 = 0u32;
            while s0 < m {
                let bm = batch.min(m - s0);
                let off = t64 + s0 as u64;
                r.dispatch(
                    &self.attn_wmma[cache.kv.idx()],
                    [bm, 1, 1],
                    &AttnSparseBArgs {
                        sel: b.sel + off * IDX_TOP as u64 * 4,
                        nsel: b.nsel + off * 4,
                        q: b.aq + off * (NH * HD) as u64 * 4,
                        kc: cache.kc,
                        vc: cache.vc,
                        o: b.ao + off * (NH * HD) as u64 * 4,
                        scale: kq,
                        nch: N_ATTN_CHUNKS,
                        score: b.score,
                    },
                );
                r.barrier();
                s0 += bm;
            }
            t0 += m;
        }
        r.barrier();
        // output projection wo: 4096 -> 3072 into mo
        self.dense(r, &a.out, NH * HD, E, b.ao, NH * HD, n, b.mo, E);
        r.barrier();
        self.hc_write_b(r, hc, b.mo, n, E);
    }
}
