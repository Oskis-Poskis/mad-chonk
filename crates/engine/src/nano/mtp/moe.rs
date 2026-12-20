//! MTP MoE block: router, latent, 10 experts of 512 (MXFP4), shared expert, latent up -> `out`.

use super::*;

impl NanoMtpDecoder<'_> {
    /// `routed` / `cur2` -> `out` (shared expert + latent up · routed norm). Ends with a barrier.
    pub(super) fn moe_block(&self, r: &mut Recorder<'_>, eps: f32) {
        let s = self.s;
        let m = self.w.moe;
        self.k.mv.record(
            r,
            m.router.ty,
            m.router.addr,
            E as u64,
            NE,
            s.routed,
            s.logits,
        );
        self.k.mv.record(
            r,
            m.latent_down.ty,
            m.latent_down.addr,
            E as u64,
            LAT,
            s.routed,
            s.latent,
        );
        r.barrier();
        r.dispatch(
            &self.k.moe_route,
            [1, 1, 1],
            &MoeRouteArgs {
                logits: s.logits,
                probs_b: m.probs_b,
                ids: s.ids,
                wts: s.wts,
                ids_bar: 0,
            },
        );
        r.barrier();
        let up_b = Batch {
            slots: NU,
            expert_cols: 1,
            ids: s.ids,
            w_stride: m.up.stride,
            x_stride: 0,
            y_stride: SHFF,
            x_div: NU,
            cols: 1,
            x_col: 0,
            y_col: 0,

            addr_tab: 0,
        };
        self.k.mv.record_batch(
            r, m.up.ty, m.up.addr, LAT as u64, SHFF, s.latent, s.up, &up_b,
        );
        r.barrier();
        r.dispatch(
            &self.k.relu2,
            [NU * SHFF / 256, 1, 1],
            &Relu2Args {
                u: s.up,
                h: s.h,
                n: NU * SHFF,
                pad: 0,
            },
        );
        r.barrier();
        let dn_b = Batch {
            slots: NU,
            expert_cols: 1,
            ids: s.ids,
            w_stride: m.down.stride,
            x_stride: SHFF,
            y_stride: LAT,
            x_div: 1,
            cols: 1,
            x_col: 0,
            y_col: 0,

            addr_tab: 0,
        };
        self.k.mv.record_batch(
            r,
            m.down.ty,
            m.down.addr,
            SHFF as u64,
            LAT,
            s.h,
            s.ys,
            &dn_b,
        );
        r.barrier();
        r.dispatch(
            &self.k.moe_combine,
            [LAT / 256, 1, 1],
            &MoeCombineArgs {
                ys: s.ys,
                wts: s.wts,
                out: s.moe_out,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: s.moe_out,
                gamma: m.routed_norm,
                y: s.lat2,
                n: LAT,
                eps,
            },
        );
        r.barrier();
        self.k.mv.record(
            r,
            m.latent_up.ty,
            m.latent_up.addr,
            LAT as u64,
            E,
            s.lat2,
            s.lu,
        );
        self.k.mv.record(
            r,
            m.shexp_up.ty,
            m.shexp_up.addr,
            E as u64,
            SHFF,
            s.cur2,
            s.sh_up,
        );
        r.barrier();
        r.dispatch(
            &self.k.relu2,
            [SHFF / 256, 1, 1],
            &Relu2Args {
                u: s.sh_up,
                h: s.sh_h,
                n: SHFF,
                pad: 0,
            },
        );
        r.barrier();
        self.k.mv.record(
            r,
            m.shexp_down.ty,
            m.shexp_down.addr,
            SHFF as u64,
            E,
            s.sh_h,
            s.sh,
        );
        r.barrier();
        r.dispatch(
            &self.k.add,
            [E / 256, 1, 1],
            &AddArgs {
                a: s.sh,
                b: s.lu,
                out: s.out,
                n: E,
                pad: 0,
            },
        );
        r.barrier();
    }
}
