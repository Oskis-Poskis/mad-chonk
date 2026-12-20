//! Nano prefill, FFN sublayers: dense relu² FFN and MoE (router, latent, grouped top-10 experts,
//! shared expert, latent up).

use super::*;

impl NanoPrefill<'_> {
    pub(super) fn dense_ffn(
        &self,
        r: &mut Recorder<'_>,
        k: &NanoKernels,
        d: NanoDenseW,
        hc: NanoHcW,
        n: u32,
    ) {
        let b = self.b;
        self.dense(r, &d.up, E, DFF, b.cur2, E, n, b.mm, DFF);
        r.barrier();
        let cnt = n * DFF;
        r.dispatch(
            &k.relu2,
            [cnt / 256, 1, 1],
            &Relu2Args {
                u: b.mm,
                h: b.mh,
                n: cnt,
                pad: 0,
            },
        );
        r.barrier();
        self.dense(r, &d.down, DFF, E, b.mh, DFF, n, b.mout, E);
        r.barrier();
        self.hc_write_b(r, hc, b.mout, n, E);
    }

    pub(super) fn moe(
        &self,
        r: &mut Recorder<'_>,
        k: &NanoKernels,
        m: NanoMoeW,
        hc: NanoHcW,
        n: u32,
        eps: f32,
    ) {
        let b = self.b;
        let slots = n * NU;
        let slots_pad = slots.next_multiple_of(16);
        let pairs = pairs_bound(n);
        let items = max_items_for(self.chunk);
        // router logits and latent (both from the ffn-pre-exp shortcut)
        self.pack_act(r, b.shortcut, E, E, n);
        self.dense_packed(r, &m.router, E, NE, n, b.mlogits, NE);
        self.dense_packed(r, &m.latent_down, E, LAT, n, b.mlat, LAT);
        r.barrier();
        r.dispatch(
            &self.route_b,
            [n, 1, 1],
            &MoeRouteBArgs {
                logits: b.mlogits,
                probs_b: m.probs_b,
                ids: b.ids,
                wts: b.wts,
                counts: b.counts,
                stride_logits: NE,
            },
        );
        if slots_pad > slots {
            let off = b.ids - self.arena.buffer.addr + slots as u64 * 4;
            r.fill(
                &self.arena.buffer,
                off,
                (slots_pad - slots) as u64 * 4,
                0xFFFF_FFFF,
            );
        }
        r.barrier();
        let nwg = slots_pad.div_ceil(256);
        r.dispatch(
            &self.moe_hist,
            [nwg, 1, 1],
            &MoeHistArgs {
                ids: b.ids,
                counts: b.counts,
                slots: slots_pad,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.moe_prefix,
            [1, 1, 1],
            &MoePrefixArgs {
                counts: b.counts,
                slot_of_pair: b.slot_of_pair,
                items: b.items,
                max_pairs: pairs,
                max_items: items,
            },
        );
        r.barrier();
        r.dispatch(
            &self.moe_scatter,
            [nwg, 1, 1],
            &MoeScatterArgs {
                ids: b.ids,
                counts: b.counts,
                pair_of_slot: b.pair_of_slot,
                slot_of_pair: b.slot_of_pair,
                slots: slots_pad,
                pad: 0,
            },
        );
        r.barrier();
        // experts' inputs in expert order as f16 tiles of the latent
        let kg = LAT / 16;
        r.dispatch(
            &self.gather,
            [pairs * kg / 256, 1, 1],
            &MoeGatherArgs {
                x: b.mlat,
                slot_of_pair: b.slot_of_pair,
                dst: b.x16p,
                stride: LAT,
                pairs,
                kg,
                nu: NU,
            },
        );
        r.barrier();
        // up: LAT -> SHFF per expert, relu² and f16 packing in the GEMM epilogue
        r.dispatch(
            self.exp_up_kernel(m.up.ty),
            [items, SHFF / 64, 1],
            &PfExpArgs {
                w: m.up.addr,
                w_stride: m.up.stride,
                items: b.items,
                b: b.x16p,
                c: b.eh16,
                row_bytes: m.up.ty.row_bytes(LAT as u64) as u32,
                k: LAT,
                c_stride: SHFF,
                pad: 0,
                b_lo: 0,
                lut: self.gemm.iq_lut_addr(),
            },
        );
        r.barrier();
        // down: SHFF -> LAT per expert
        r.dispatch(
            self.exp_down_kernel(m.down.ty),
            [items, LAT / 64, 1],
            &PfExpArgs {
                w: m.down.addr,
                w_stride: m.down.stride,
                items: b.items,
                b: b.eh16,
                c: b.eys,
                row_bytes: m.down.ty.row_bytes(SHFF as u64) as u32,
                k: SHFF,
                c_stride: LAT,
                pad: 0,
                b_lo: 0,
                lut: self.gemm.iq_lut_addr(),
            },
        );
        r.barrier();
        // combine the top-10 expert outputs per token into b.mlat (the latent input is consumed)
        r.dispatch(
            &self.combine_pf,
            [LAT / 256, n, 1],
            &MoeCombinePfArgs {
                ys: b.eys,
                wts: b.wts,
                map: b.pair_of_slot,
                o: b.mlat,
                cols: LAT,
                nu: NU,
                stride_y: LAT,
                stride_o: LAT,
            },
        );
        r.barrier();
        // routed RMSNorm over LAT per token -> b.mlat2
        r.dispatch(
            &self.rmsnorm_b,
            [n, 1, 1],
            &RmsnormBArgs {
                x: b.mlat,
                gamma: m.routed_norm,
                y: b.mlat2,
                n: LAT,
                eps,
                stride_x: LAT,
                stride_y: LAT,
            },
        );
        // shared expert on cur2 -> msh, latent up -> mlu, out = msh + mlu
        self.dense(r, &m.shexp_up, E, SHFF, b.cur2, E, n, b.mshup, SHFF);
        r.barrier();
        let cnt = n * SHFF;
        r.dispatch(
            &k.relu2,
            [cnt / 256, 1, 1],
            &Relu2Args {
                u: b.mshup,
                h: b.mshh,
                n: cnt,
                pad: 0,
            },
        );
        r.barrier();
        self.dense(r, &m.shexp_down, SHFF, E, b.mshh, SHFF, n, b.msh, E);
        self.dense(r, &m.latent_up, LAT, E, b.mlat2, LAT, n, b.mlu, E);
        let cnt = n * E;
        r.dispatch(
            &k.add,
            [cnt / 256, 1, 1],
            &AddArgs {
                a: b.msh,
                b: b.mlu,
                out: b.mout,
                n: cnt,
                pad: 0,
            },
        );
        r.barrier();
        self.hc_write_b(r, hc, b.mout, n, E);
    }
}
