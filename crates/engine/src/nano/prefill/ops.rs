//! Small helpers of the chunked prefill: dense f16 GEMM products and HC read/write dispatches.

use super::*;

impl<'g> NanoPrefill<'g> {
    /// One dense product of the chunk: `c[t][0 .. rows] = W · x[t]` for `t < n`, f16 operands.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense(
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

    /// Packs the activation rows shared by a group of dense products into the f16 tiles once
    /// (a following [`NanoPrefill::dense_packed`] decodes each weight matrix and multiplies them).
    pub(super) fn pack_act(&self, r: &mut Recorder<'_>, x: u64, x_stride: u32, k: u32, n: u32) {
        self.gemm.record_pack(r, x, x_stride, k, n, self.b.x16, 0);
    }

    /// Dense product using the already packed activation tiles (same `k`), without repacking.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense_packed(
        &self,
        r: &mut Recorder<'_>,
        m: &Mat,
        k: u32,
        rows: u32,
        n: u32,
        c: u64,
        c_stride: u32,
    ) {
        self.gemm.record_decode(r, m.ty, m.addr, k, rows, self.b.wd);
        r.barrier();
        self.gemm
            .record_mul(r, self.b.wd, rows, k, self.b.x16, 0, n, c, c_stride);
        r.barrier();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_read_b(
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

    pub(super) fn hc_write_b(
        &self,
        r: &mut Recorder<'_>,
        hc: NanoHcW,
        update: u64,
        n: u32,
        s_upd: u32,
    ) {
        let kernel = if hc.mix_f32 {
            &self.hc_write_b_f32
        } else {
            &self.hc_write_b
        };
        r.dispatch(
            kernel,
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
}
