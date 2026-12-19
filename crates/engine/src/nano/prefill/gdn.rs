//! Nano prefill, GDN sublayer: batched f16 GEMMs for q/k/v/gate/beta/alpha and the output projection,
//! the sequential per-token decode kernels (conv, L2 prep, delta rule, norm) on token-major rows.

use super::*;

impl NanoPrefill<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn(
        &self,
        r: &mut Recorder<'_>,
        k: &NanoKernels,
        g: NanoGdnW,
        hc: NanoHcW,
        st: GdnStateBuf,
        n: u32,
        eps: f32,
    ) {
        let b = self.b;
        let nk = GDN_H * GDN_D * GDN_R;
        let nv = GDN_H * GDN_V;
        // q | k | v projections into one token-major qkv buffer (row stride GDN_CH floats)
        self.dense(r, &g.q, E, E, b.cur, E, n, b.qkv, GDN_CH);
        self.dense(r, &g.k, E, nk, b.cur, E, n, b.qkv + E as u64 * 4, GDN_CH);
        self.dense(
            r,
            &g.v,
            E,
            GDN_H * GDN_V * GDN_R,
            b.cur,
            E,
            n,
            b.qkv + (E + nk) as u64 * 4,
            GDN_CH,
        );
        self.dense(r, &g.beta, E, GDN_R * GDN_H, b.cur, E, n, b.gbeta, 128);
        self.dense(r, &g.alpha, E, GDN_H, b.cur, E, n, b.galpha, 64);
        self.dense(r, &g.gate, E, nv, b.cur, E, n, b.gor, nv);
        r.barrier();
        for t in 0..n {
            let pos_ptr = self.pos.addr + 4 * t as u64;
            r.dispatch(
                &k.gdn_conv,
                [GDN_CH / 256, 1, 1],
                &GdnConvArgs {
                    step: pos_ptr,
                    qkv: row(b.qkv, t, GDN_CH),
                    cw: g.conv1d.addr,
                    ring: st.ring,
                    out: row(b.conv, t, GDN_CH),
                },
            );
            r.barrier();
            r.dispatch(
                &k.gdn_prep,
                [GDN_H, 4, 1],
                &GdnPrepArgs {
                    conv: row(b.conv, t, GDN_CH),
                    qn: row(b.qn, t, E),
                    kn: row(b.kn, t, nk),
                    vn: row(b.vn, t, GDN_H * GDN_V * GDN_R),
                },
            );
            r.barrier();
            r.dispatch(
                &k.gdn_delta,
                [4, GDN_H, 1],
                &GdnDeltaArgs {
                    s: st.s,
                    qn: row(b.qn, t, E),
                    kn: row(b.kn, t, nk),
                    vn: row(b.vn, t, GDN_H * GDN_V * GDN_R),
                    beta: row(b.gbeta, t, 128),
                    alpha: row(b.galpha, t, 64),
                    dtb: g.dt_bias,
                    a: g.a,
                    o: row(b.go, t, nv),
                },
            );
            r.barrier();
            r.dispatch(
                &k.gdn_norm,
                [GDN_H, 1, 1],
                &GdnNormArgs {
                    o: row(b.go, t, nv),
                    wg: row(b.gor, t, nv),
                    nw: g.norm,
                    y: row(b.gy, t, nv),
                    eps,
                },
            );
            r.barrier();
        }
        // output projection wo: 1536 -> 3072 into mo
        self.dense(r, &g.out, nv, E, b.gy, nv, n, b.mo, E);
        r.barrier();
        self.hc_write_b(r, hc, b.mo, n, E);
    }
}
