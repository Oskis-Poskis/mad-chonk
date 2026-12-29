//! Staging an image for the Pixtral tower and running it.

use super::*;
use gpu::Timings;
use rayon::prelude::*;
use vision::pixtral::rope_2d;
use vision::prep::Pixels;

fn floats(b: &mut Buffer, off: u64, n: usize) -> &mut [f32] {
    assert!(off + n as u64 * 4 <= b.size && off.is_multiple_of(4));
    let p = b.mapped().expect("mapped buffer");
    unsafe { std::slice::from_raw_parts_mut(p.add(off as usize) as *mut f32, n) }
}

impl Pixtral {
    /// Copies normalized pixels and the per-patch RoPE table into the host block.
    fn stage(&mut self, px: &Pixels) -> (u32, u32, u32, u32) {
        let c = &self.cfg;
        assert_eq!((px.w % c.align(), px.h % c.align()), (0, 0), "image size");
        assert_eq!(px.data.len(), px.w * px.h * 3, "pixel buffer");
        let (pw, ph) = (px.w / c.patch, px.h / c.patch);
        assert_eq!(
            (pw / c.merge, ph / c.merge),
            (px.grid.nx as usize, px.grid.ny as usize)
        );
        let (nx, ny) = (pw / c.merge, ph / c.merge);
        let n = pw * ph;
        assert!(
            px.data.len() as u64 * 4 <= self.lay.rope - self.lay.px,
            "image too large"
        );
        floats(&mut self.io, self.lay.px, px.data.len()).copy_from_slice(&px.data);
        let pairs = c.head_dim / 2;
        floats(&mut self.io, self.lay.rope, n * 2 * pairs)
            .par_chunks_mut(2 * pairs)
            .enumerate()
            .for_each(|(t, row)| {
                let (y, x) = (t / pw, t % pw);
                let cs = rope_2d(y, x, c.head_dim, c.rope_theta);
                for (o, (co, si)) in row.chunks_exact_mut(2).zip(cs) {
                    o.copy_from_slice(&[co, si]);
                }
            });
        (n as u32, pw as u32, nx as u32, ny as u32)
    }

    /// Encodes one preprocessed image: `[nx·ny + ny − 1][proj]` embeddings, with `[IMG_BREAK]` rows.
    pub fn encode(
        &mut self,
        gpu: &Gpu,
        px: &Pixels,
        timed: bool,
    ) -> Result<(Vec<f32>, Option<Timings>)> {
        let work = self
            .work
            .take()
            .expect("tower built without scratch: use encode_in");
        let r = self.encode_in(gpu, px, timed, &work);
        self.work = Some(work);
        r
    }

    /// [`Pixtral::encode`] in the caller's device scratch `work`.
    pub fn encode_in(
        &mut self,
        gpu: &Gpu,
        px: &Pixels,
        timed: bool,
        work: &Buffer,
    ) -> Result<(Vec<f32>, Option<Timings>)> {
        assert!(
            px.grid.tokens() <= self.max_tokens,
            "image of {} tokens, tower built for {}",
            px.grid.tokens(),
            self.max_tokens
        );
        assert!(
            work.size >= self.lay.work && work.heap == Heap::Device,
            "scratch too small"
        );
        let (n, pw, nx, ny) = self.stage(px);
        self.wa = work.addr;
        let mut r = gpu.record(timed)?;
        self.record(&mut r, n, pw, nx, ny, work);
        let cmds = r.finish()?;
        let t = gpu.run(&cmds)?;
        let rows = px.grid.tokens() + ny - 1;
        let len = rows as usize * self.cfg.proj;
        Ok((floats(&mut self.io, self.lay.emb, len).to_vec(), t))
    }
}
