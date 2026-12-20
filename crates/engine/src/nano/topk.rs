//! Parallel long-context decode top-k for the Nano indexer (nkv > IDX_TOP).
//!
//! One recorded command runs per attention layer when the position is past the first 2048 tokens:
//! three radix histogram/find passes over a grid of workgroups, then per-round selection counts,
//! a 1-workgroup offset scan, and a warp-per-round emit. The small nkv <= IDX_TOP path stays on
//! the original single-workgroup `nano_attn_topk` kernel.

use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnTopkArgs {
    pub(super) step: u64,
    pub(super) score: u64,
    pub(super) sel: u64,
    pub(super) nsel: u64,
    pub(super) k: u32,
}
unsafe impl Args for AttnTopkArgs {}

const HIST_ELEMS: u64 = 2048;
const COUNTS_ELEMS: u64 = 2048;
const HIST_OFF: u64 = 0;
const COUNTS_OFF: u64 = HIST_ELEMS * 4;
const STATE_OFF: u64 = COUNTS_OFF + COUNTS_ELEMS * 4;
const AUX_BYTES: u64 = STATE_OFF + 16;
const HIST_GRID: u32 = 192;
const COUNT_GRID: u32 = 128;
const WRITE_GRID: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy)]
struct HistArgs {
    step: u64,
    score: u64,
    hist: u64,
    state: u64,
    shift: u32,
    mask: u32,
    nb: u32,
}
unsafe impl Args for HistArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct FindArgs {
    hist: u64,
    state: u64,
    shift: u32,
    nb: u32,
    first: u32,
    k: u32,
}
unsafe impl Args for FindArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct CountArgs {
    step: u64,
    score: u64,
    counts: u64,
    state: u64,
}
unsafe impl Args for CountArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScanArgs {
    step: u64,
    counts: u64,
    state: u64,
}
unsafe impl Args for ScanArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct WriteArgs {
    step: u64,
    score: u64,
    sel: u64,
    nsel: u64,
    counts: u64,
    state: u64,
    k: u32,
}
unsafe impl Args for WriteArgs {}

pub(super) struct TopkState {
    hist: Kernel,
    find: Kernel,
    count: Kernel,
    scan: Kernel,
    write: Kernel,
    aux: Buffer,
    hist_addr: u64,
    counts_addr: u64,
    state_addr: u64,
}

impl TopkState {
    pub(super) fn new(gpu: &Gpu) -> Result<Self> {
        let hist = gpu.kernel("nano_attn_topk_hist", kernels::NANO_ATTN_TOPK_HIST, 32, &[])?;
        let find = gpu.kernel("nano_attn_topk_find", kernels::NANO_ATTN_TOPK_FIND, 32, &[])?;
        let count = gpu.kernel(
            "nano_attn_topk_count",
            kernels::NANO_ATTN_TOPK_COUNT,
            32,
            &[],
        )?;
        let scan = gpu.kernel("nano_attn_topk_scan", kernels::NANO_ATTN_TOPK_SCAN, 32, &[])?;
        let write = gpu.kernel(
            "nano_attn_topk_write",
            kernels::NANO_ATTN_TOPK_WRITE,
            32,
            &[],
        )?;
        let aux = gpu.buffer(Heap::Device, AUX_BYTES)?;
        gpu.once(|r| r.fill(&aux, 0, AUX_BYTES, 0))?;
        let hist_addr = aux.addr + HIST_OFF;
        let counts_addr = aux.addr + COUNTS_OFF;
        let state_addr = aux.addr + STATE_OFF;
        Ok(TopkState {
            hist,
            find,
            count,
            scan,
            write,
            aux,
            hist_addr,
            counts_addr,
            state_addr,
        })
    }

    pub(super) fn destroy(self, gpu: &Gpu) {
        for k in [self.hist, self.find, self.count, self.scan, self.write] {
            gpu.destroy_kernel(k);
        }
        gpu.free(self.aux);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_decode(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        k: u32,
        long: bool,
        short_kernel: &Kernel,
    ) {
        if !long {
            r.dispatch(
                short_kernel,
                [1, 1, 1],
                &AttnTopkArgs {
                    step,
                    score,
                    sel,
                    nsel,
                    k,
                },
            );
            return;
        }
        self.record_long(r, step, score, sel, nsel, k);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_long(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        k: u32,
    ) {
        for (pass, shift, mask, nb) in [
            (0u32, 21u32, 0u32, 2048u32),
            (1, 10, 0x7ffu32 << 21, 2048),
            (2, 0, 0xffff_fc00u32, 1024),
        ] {
            r.dispatch(
                &self.hist,
                [HIST_GRID, 1, 1],
                &HistArgs {
                    step,
                    score,
                    hist: self.hist_addr,
                    state: self.state_addr,
                    shift,
                    mask,
                    nb,
                },
            );
            r.barrier();
            r.dispatch(
                &self.find,
                [1, 1, 1],
                &FindArgs {
                    hist: self.hist_addr,
                    state: self.state_addr,
                    shift,
                    nb,
                    first: u32::from(pass == 0),
                    k,
                },
            );
            r.barrier();
        }
        r.dispatch(
            &self.count,
            [COUNT_GRID, 1, 1],
            &CountArgs {
                step,
                score,
                counts: self.counts_addr,
                state: self.state_addr,
            },
        );
        r.barrier();
        r.dispatch(
            &self.scan,
            [1, 1, 1],
            &ScanArgs {
                step,
                counts: self.counts_addr,
                state: self.state_addr,
            },
        );
        r.barrier();
        r.dispatch(
            &self.write,
            [WRITE_GRID, 1, 1],
            &WriteArgs {
                step,
                score,
                sel,
                nsel,
                counts: self.counts_addr,
                state: self.state_addr,
                k,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the GPU"]
    fn parallel_long_topk_matches_cpu() {
        let g = Gpu::new().unwrap();
        let topk = TopkState::new(&g).unwrap();
        let nkv_max = 131072usize;
        let mut ar = g.arena(Heap::Device, 4 << 20).unwrap();
        let step = ar.alloc(256).unwrap().addr;
        let score = ar.alloc(nkv_max as u64 * 4).unwrap().addr;
        let sel = ar.alloc((IDX_TOP as usize * 4 + 256) as u64).unwrap().addr;
        let nsel = ar.alloc(256).unwrap().addr;
        let base = ar.buffer.addr;
        let mut st = Staging::new(&g, 1 << 20).unwrap();

        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut cases: Vec<(String, Vec<f32>)> = vec![];
        for &n in &[2049usize, 2050, 2051, 4096, 8192, 32768, 65536, 131072] {
            cases.push((
                format!("random-{n}"),
                (0..n).map(|_| (rnd() - 0.5) * 2.0).collect(),
            ));
        }
        cases.push((
            "all-equal-12000".into(),
            (0..12000).map(|_| 0.25f32).collect(),
        ));
        cases.push((
            "ties-120000".into(),
            (0..120000)
                .map(|i| if i % 7 == 0 { -0.5 } else { rnd() - 0.5 })
                .collect(),
        ));
        cases.push((
            "bimodal-131072".into(),
            (0..131072)
                .map(|i| {
                    if i % 1000 == 0 {
                        5.0
                    } else {
                        -1.0 - (i % 13) as f32
                    }
                })
                .collect(),
        ));

        for (name, sc) in &cases {
            let n = sc.len();
            let bytes: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
            st.upload(&g, &ar.buffer, score - base, &bytes).unwrap();
            st.upload(&g, &ar.buffer, step - base, &((n as u32 - 1).to_le_bytes()))
                .unwrap();
            st.flush(&g).unwrap();
            let mut r = g.record(false).unwrap();
            topk.record_long(&mut r, step, score, sel, nsel, IDX_TOP);
            let cmd = r.finish().unwrap();
            g.run(&cmd).unwrap();

            let mut ns = [0u8; 4];
            g.download(&ar.buffer, nsel - base, &mut ns).unwrap();
            let got_n = u32::from_le_bytes(ns) as usize;
            let mut sb = vec![0u8; got_n.max(1) * 4];
            g.download(&ar.buffer, sel - base, &mut sb).unwrap();
            let got: Vec<u32> = sb
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let want_n = n.min(IDX_TOP as usize);
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
            let mut want: Vec<u32> = idx[..want_n].iter().map(|&i| i as u32).collect();
            want.sort_unstable();
            assert_eq!(got_n, want_n, "{name}: nsel");
            assert_eq!(&got[..want_n], &want[..], "{name}: selection");
            println!("parallel topk {name}: nkv {n} ok ({want_n} selected)");
        }
        topk.destroy(&g);
    }
}
