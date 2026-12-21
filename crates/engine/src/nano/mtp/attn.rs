//! MTP attention block: q/k/v + indexer projections, sparse attention on the MTP cache, output projection.

use super::*;
use crate::nano::topk::AttnTopkArgs;

impl NanoMtpDecoder<'_> {
    /// `cur` (b.rmsnorm(x, attn_norm)) -> `ao` (sparse attention out) -> `aout` (wo). Ends with a barrier.
    pub(super) fn attn_block(&self, r: &mut Recorder<'_>, step: u64, pos: u32) {
        let s = self.s;
        let a = self.w.attn;
        let cache = self.cache;
        self.k
            .mv
            .record(r, a.q.ty, a.q.addr, E as u64, NH * HD, s.cur, s.q);
        self.k
            .mv
            .record(r, a.k.ty, a.k.addr, E as u64, HD, s.cur, s.kf);
        self.k
            .mv
            .record(r, a.v.ty, a.v.addr, E as u64, HD, s.cur, s.vf);
        self.k
            .mv
            .record(r, a.idx_k.ty, a.idx_k.addr, E as u64, IHD, s.cur, s.kraw);
        self.k.mv.record(
            r,
            a.idx_q_b.ty,
            a.idx_q_b.addr,
            E as u64,
            IH * IHD,
            s.cur,
            s.iqf,
        );
        self.k.mv.record(
            r,
            a.idx_proj.ty,
            a.idx_proj.addr,
            E as u64,
            IH,
            s.cur,
            s.wproj,
        );
        r.barrier();
        r.dispatch(
            &self.k.attn_prep[cache.kv.idx()],
            [7, 1, 1],
            &AttnPrepArgs {
                step,
                kf: s.kf,
                vf: s.vf,
                kraw: s.kraw,
                iqf: s.iqf,
                knw: a.idx_k_norm,
                knb: a.idx_k_norm_b,
                qnw: a.idx_q_norm,
                qnb: a.idx_q_norm_b,
                iq: s.iq,
                kc: cache.kc,
                vc: cache.vc,
                ikc: cache.ikc,
            },
        );
        r.barrier();
        let scale = 1.0 / (IH as f32 * IHD as f32).sqrt();
        r.dispatch(
            &self.k.attn_score,
            [(pos + 1).div_ceil(256), 1, 1],
            &AttnScoreArgs {
                step,
                iq: s.iq,
                wproj: s.wproj,
                ikc: cache.ikc,
                score: s.score,
                scale,
                nkv: self.ctx,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k.attn_topk,
            [1, 1, 1],
            &AttnTopkArgs {
                step,
                score: s.score,
                sel: s.sel,
                nsel: s.nsel,
                k: IDX_TOP,
            },
        );
        r.barrier();
        let kq = 1.0 / (HD as f32).sqrt();
        r.dispatch(
            &self.k.attn_sparse[cache.kv.idx()],
            [N_ATTN_CHUNKS, NH, 1],
            &AttnSparseArgs {
                sel: s.sel,
                nsel: s.nsel,
                q: s.q,
                kc: cache.kc,
                vc: cache.vc,
                part: s.part,
                scale: kq,
                nch: N_ATTN_CHUNKS,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k.attn_combine,
            [NH, 1, 1],
            &AttnCombineArgs {
                part: s.part,
                o: s.ao,
                nch: N_ATTN_CHUNKS,
            },
        );
        r.barrier();
        self.k
            .mv
            .record(r, a.out.ty, a.out.addr, (NH * HD) as u64, E, s.ao, s.aout);
        r.barrier();
    }
}
