//! The Pixtral tower as a list of dispatches.

use super::*;
use crate::gemm::pad;
use gpu::{Args, Recorder};

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($f: $t),* }
        unsafe impl Args for $name {}
    };
}
args!(PatchArgs {
    px: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    pw: u32,
    w: u32
});
args!(RmsArgs {
    x: u64,
    c: u64,
    gamma: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    c_stride: u32,
    flags: u32,
    eps: f32
});
args!(QkvArgs {
    c: u64,
    rope: u64,
    dst: u64,
    n: u32,
    n_pad: u32
});
args!(AttnArgs {
    qkv: u64,
    o: u64,
    n: u32,
    n_pad: u32,
    head0: u32,
    pad: u32
});
args!(GatedArgs {
    c: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    kg: u32,
    c_stride: u32,
    up_off: u32,
    pad: u32
});
args!(GeluArgs {
    c: u64,
    dst: u64,
    n: u32,
    n_pad: u32,
    kg: u32,
    c_stride: u32
});
args!(MergeArgs {
    x: u64,
    dst: u64,
    nt: u32,
    nt_pad: u32,
    pw: u32,
    nx: u32
});
args!(EmitArgs {
    c: u64,
    brk: u64,
    dst: u64,
    nx: u32,
    ny: u32,
    rows: u32,
    pad: u32
});

fn threads(units: u64) -> u32 {
    units.div_ceil(256) as u32
}

impl Pixtral {
    fn mul_to(
        &self,
        r: &mut Recorder<'_>,
        work: &Buffer,
        mi: usize,
        n: u32,
        c_addr: u64,
        c_stride: u32,
    ) {
        let m = self.tiles.mats[mi];
        let a = match (self.home, &self.card, self.card_off[mi]) {
            (Home::Device, ..) => self.weight_addr(m.off),
            (Home::Stream, Some(card), Some(at)) => card.addr + at,
            (Home::Stream, ..) => {
                self.copy_weight(r, m.off, work, self.lay.wt, m.bytes());
                self.wa + self.lay.wt
            }
        };
        r.barrier();
        self.gemm.record_mul(
            r,
            a,
            m.rows,
            m.k,
            self.wa + self.lay.t,
            0,
            n,
            c_addr,
            c_stride,
        );
        r.barrier();
    }

    fn rms(&self, r: &mut Recorder<'_>, n: u32, c_addr: u64, gamma: u32, flags: u32) {
        let np = pad(n);
        r.dispatch(
            &self.k.rms,
            [np, 1, 1],
            &RmsArgs {
                x: self.wa + self.lay.x,
                c: c_addr,
                gamma: self.pbuf.addr + gamma as u64 * 4,
                dst: self.wa + self.lay.t,
                n,
                n_pad: np,
                c_stride: W,
                flags,
                eps: self.cfg.eps,
            },
        );
        r.barrier();
    }

    /// Appends the whole tower for `n` raster patches on a `pw`-wide grid whose merged grid is `nx × ny`.
    pub(super) fn record(
        &self,
        r: &mut Recorder<'_>,
        n: u32,
        pw: u32,
        nx: u32,
        ny: u32,
        work: &Buffer,
    ) {
        let (wa, pa, ia) = (self.wa, self.pbuf.addr, self.io.addr);
        let l = &self.lay;
        let nt = n / 4;
        assert_eq!(nt, nx * ny, "merged grid");
        let (np, ntp) = (pad(n), pad(nt));
        let p = |off: u32| pa + off as u64 * 4;
        let c = wa + l.c;
        let x = wa + l.x;
        let t = wa + l.t;

        // patch embedding -> x, then pre_ln in place
        r.dispatch(
            &self.k.patch,
            [threads(np as u64 * 37), 1, 1],
            &PatchArgs {
                px: ia + l.px,
                dst: t,
                n,
                n_pad: np,
                pw,
                w: pw * PATCH,
            },
        );
        r.barrier();
        self.mul_to(r, work, 0, n, x, W);
        self.rms(r, n, 0, self.par.pre, 1);

        let merger = 1 + 7 * self.cfg.layers;
        for il in 0..self.cfg.layers {
            let base = 1 + 7 * il;
            let [ln1, ln2] = self.par.blk[il];
            self.rms(r, n, if il == 0 { 0 } else { c }, ln1, 0);
            self.mul_to(r, work, base, n, c, 3 * W);
            self.mul_to(r, work, base + 1, n, c + W as u64 * 4, 3 * W);
            self.mul_to(r, work, base + 2, n, c + 2 * W as u64 * 4, 3 * W);
            r.dispatch(
                &self.k.qkv,
                [np, 1, 1],
                &QkvArgs {
                    c,
                    rope: ia + l.rope,
                    dst: t,
                    n,
                    n_pad: np,
                },
            );
            r.barrier();
            r.dispatch(
                &self.k.attn,
                [np / 32, HEADS, 1],
                &AttnArgs {
                    qkv: t,
                    o: c,
                    n,
                    n_pad: np,
                    head0: 0,
                    pad: 0,
                },
            );
            r.barrier();
            self.gemm.record_pack(r, c, W, W, n, t, 0);
            r.barrier();
            self.mul_to(r, work, base + 3, n, c, W);
            self.rms(r, n, c, ln2, 0);
            self.mul_to(r, work, base + 4, n, c, 2 * FF);
            self.mul_to(r, work, base + 5, n, c + FF as u64 * 4, 2 * FF);
            r.dispatch(
                &self.k.gated,
                [threads(np as u64 * (FF / 16) as u64), 1, 1],
                &GatedArgs {
                    c,
                    dst: t,
                    n,
                    n_pad: np,
                    kg: FF / 16,
                    c_stride: 2 * FF,
                    up_off: FF,
                    pad: 0,
                },
            );
            r.barrier();
            self.mul_to(r, work, base + 6, n, c, W);
        }

        // merger: final residual + RMSNorm * mm.input_norm in place, unfold + pack, project
        self.rms(r, n, c, self.par.mm_in, 1);
        r.dispatch(
            &self.k.merge,
            [threads(ntp as u64 * 512), 1, 1],
            &MergeArgs {
                x,
                dst: t,
                nt,
                nt_pad: ntp,
                pw,
                nx,
            },
        );
        r.barrier();
        self.mul_to(r, work, merger, nt, c, W);
        self.gemm.record_pack(r, c, W, W, nt, t, 0);
        r.barrier();
        self.mul_to(r, work, merger + 1, nt, c, PROJ);
        r.dispatch(
            &self.k.gelu,
            [threads(ntp as u64 * (PROJ / 16) as u64), 1, 1],
            &GeluArgs {
                c,
                dst: t,
                n: nt,
                n_pad: ntp,
                kg: PROJ / 16,
                c_stride: PROJ,
            },
        );
        r.barrier();
        self.mul_to(r, work, merger + 2, nt, c, PROJ);
        let rows = nt + ny - 1;
        r.dispatch(
            &self.k.emit,
            [threads(rows as u64 * PROJ as u64), 1, 1],
            &EmitArgs {
                c,
                brk: p(self.par.brk),
                dst: ia + l.emb,
                nx,
                ny,
                rows,
                pad: 0,
            },
        );
        r.barrier_host();
    }
}
