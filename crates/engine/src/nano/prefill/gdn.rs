//! Nano prefill, GDN sublayer: batched f16 GEMMs for q/k/v/gate/beta/alpha and the output projection,
//! then batched conv / prep / norm and a persistent delta kernel (state in registers, one dispatch per
//! chunk) over token-major rows.

use super::*;

impl NanoPrefill<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn(
        &self,
        r: &mut Recorder<'_>,
        g: NanoGdnW,
        hc: NanoHcW,
        st: GdnStateBuf,
        n: u32,
        pos0: u32,
        eps: f32,
    ) {
        let b = self.b;
        let nk = GDN_H * GDN_D * GDN_R;
        let nv = GDN_H * GDN_V;
        // q | k | v projections into one token-major qkv buffer (row stride GDN_CH floats); all use
        // the same packed activation row of cur
        self.pack_act(r, b.cur, E, E, n);
        self.dense_packed(r, &g.q, E, E, n, b.qkv, GDN_CH);
        self.dense_packed(r, &g.k, E, nk, n, b.qkv + E as u64 * 4, GDN_CH);
        self.dense_packed(
            r,
            &g.v,
            E,
            GDN_H * GDN_V * GDN_R,
            n,
            b.qkv + (E + nk) as u64 * 4,
            GDN_CH,
        );
        self.dense_packed(r, &g.beta, E, GDN_R * GDN_H, n, b.gbeta, 128);
        self.dense_packed(r, &g.alpha, E, GDN_H, n, b.galpha, 64);
        self.dense_packed(r, &g.gate, E, nv, n, b.gor, nv);
        r.barrier();
        // causal conv + silu over the chunk, then refresh the ring with the last min(n, 4) tokens
        r.dispatch(
            &self.gdn_conv_b,
            [GDN_CH / 256, n, 1],
            &GdnConvBArgs {
                qkv: b.qkv,
                cw: g.conv1d.addr,
                ring: st.ring,
                o: b.conv,
                pos0,
                n,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn_ring_b,
            [GDN_CH / 256, n.min(4), 1],
            &GdnRingBArgs {
                qkv: b.qkv,
                ring: st.ring,
                pos0,
                n,
            },
        );
        r.barrier();
        // L2-norm q / k, pad v (batched over the chunk)
        r.dispatch(
            &self.gdn_prep_b,
            [GDN_H, 4, n],
            &GdnPrepBArgs {
                conv: b.conv,
                vn: b.vn,
            },
        );
        r.barrier();
        // delta rule, persistent over the chunk (state in registers, one dispatch)
        r.dispatch(
            &self.gdn_delta_b,
            [16, GDN_H, 1],
            &GdnDeltaBArgs {
                s: st.s,
                qn: b.qn,
                kn: b.kn,
                vn: b.vn,
                beta: b.gbeta,
                alpha: b.galpha,
                dtb: g.dt_bias,
                a: g.a,
                o: b.go,
                n,
                q_stride: GDN_CH / 4,
                k_stride: GDN_CH / 4,
            },
        );
        r.barrier();
        // gated RMSNorm (batched over the chunk)
        r.dispatch(
            &self.gdn_norm_b,
            [GDN_H, n, 1],
            &GdnNormBArgs {
                o: b.go,
                wg: b.gor,
                nw: g.norm,
                y: b.gy,
                eps,
            },
        );
        r.barrier();
        // output projection wo: 1536 -> 3072 into mo
        self.dense(r, &g.out, nv, E, b.gy, nv, n, b.mo, E);
        r.barrier();
        self.hc_write_b(r, hc, b.mo, n, E);
    }
}
