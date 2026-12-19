//! `mv_mxfp4` (MXFP4 mat-vec, used by the MTP head experts) against `quant::deq_mxfp4` on real weights.
//! Env: `NANO_MTP` (MTP GGUF). `cargo test -p engine --release --test nano_mxfp4 -- --ignored --nocapture`

use engine::matvec::MatVec;
use gguf::Model;
use gpu::{Gpu, Heap, Staging};

#[test]
#[ignore = "needs the GPU"]
fn mv_mxfp4_vs_cpu() {
    let p = std::env::var_os("NANO_MTP").unwrap();
    let m = Model::open(&p).unwrap();
    let t = m.tensor("blk.40.ffn_up_exps.weight").unwrap();
    let e = 111usize;
    let rows = t.dims[1] as usize; // 4096
    let k = t.dims[0] as usize; // 768
    let rb = t.ty.row_bytes(k as u64) as usize;
    println!("{} ty {:?} dims {:?} rb {rb}", t.name, t.ty, t.dims);
    // one expert (e) copied to a 16-aligned buffer
    let data = m.rows(t, e as u64 * rows as u64, rows as u64);
    let g = Gpu::new().unwrap();
    let wb = g
        .buffer(Heap::Device, data.len().next_multiple_of(256) as u64)
        .unwrap();
    let mut st = Staging::new(&g, 8 << 20).unwrap();
    st.upload(&g, &wb, 0, data).unwrap();
    let mut seed = 12345u32;
    let x: Vec<f32> = (0..k)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 9) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let xb = g.buffer(Heap::Device, k as u64 * 4).unwrap();
    let yb = g.buffer(Heap::Device, rows as u64 * 4).unwrap();
    st.upload(&g, &xb, 0, unsafe {
        std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4)
    })
    .unwrap();
    st.flush(&g).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut r = g.record(false).unwrap();
    mv.record(
        &mut r,
        t.ty,
        wb.addr,
        k as u64,
        rows as u32,
        xb.addr,
        yb.addr,
    );
    let c = r.finish().unwrap();
    g.run(&c).unwrap();
    let mut y = vec![0f32; rows];
    g.download(&yb, 0, unsafe {
        std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, rows * 4)
    })
    .unwrap();
    // CPU
    let nblk = k / 32;
    let mut want = vec![0f32; rows];
    let mut deq = vec![0f32; k];
    for row in 0..rows {
        let bytes = &data[row * rb..(row + 1) * rb];
        assert_eq!(bytes.len(), nblk * 17);
        quant::deq_mxfp4(bytes, &mut deq);
        want[row] = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
    }
    let (mut d, mut n, mut mx) = (0f64, 0f64, 0f64);
    for i in 0..rows {
        let e = (y[i] as f64 - want[i] as f64).abs();
        d += e * e;
        n += (want[i] as f64).powi(2);
        mx = mx.max(e);
    }
    println!("rows {rows}: rel {:.3e} max {:.3e}", (d / n).sqrt(), mx);
    println!("y[0..4] {:?} want {:?}", &y[..4], &want[..4]);
    assert!((d / n).sqrt() < 2e-6);
}
