//! One draft step of the Nano MTP head (`NanoMtpDecoder::step`).

use super::*;

impl<'g> NanoMtpDecoder<'g> {
    /// Draft step at position `n_past`: `emb` = embedding of the input token (MTP GGUF's token_embd),
    /// `h` = target hidden row of the pairing position. Returns the sample (greedy / top-k / …) over
    /// the step's logits; `hidden()` holds `h_nextn` for chaining.
    pub fn step(
        &mut self,
        emb: &[f32],
        h: &[f32],
        p: &SampleParams,
    ) -> Result<(SampleOut, Option<gpu::Timings>)> {
        assert_eq!(emb.len(), E as usize);
        assert_eq!(h.len(), E as usize);
        let pos = self.n_past as u32;
        assert!(pos < self.ctx, "MTP position {pos} beyond ctx {}", self.ctx);
        // SAFETY: the GPU is idle between steps.
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        let o = MTP_EMB as usize;
        for (i, v) in emb.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = MTP_H as usize;
        for (i, v) in h.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = MTP_PARAMS as usize;
        b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        let step = self.step.addr;
        let s = self.s;
        let eps = self.eps;
        let mut r = self.gpu.record(self.timed)?;
        // cat = [rmsnorm(emb, enorm) | rmsnorm(h, hnorm)], x = eh_proj · cat
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: step + MTP_EMB,
                gamma: self.w.enorm,
                y: s.cat,
                n: E,
                eps,
            },
        );
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: step + MTP_H,
                gamma: self.w.hnorm,
                y: s.cat + E as u64 * 4,
                n: E,
                eps,
            },
        );
        r.barrier();
        self.k.mv.record(
            &mut r,
            self.w.eh_proj.ty,
            self.w.eh_proj.addr,
            2 * E as u64,
            E,
            s.cat,
            s.x,
        );
        r.barrier();
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: s.x,
                gamma: self.w.attn_norm,
                y: s.cur,
                n: E,
                eps,
            },
        );
        r.barrier();
        self.attn_block(&mut r, step, pos);
        // res = x + a
        r.dispatch(
            &self.k.add,
            [E / 256, 1, 1],
            &AddArgs {
                a: s.x,
                b: s.aout,
                out: s.res,
                n: E,
                pad: 0,
            },
        );
        r.barrier();
        // cur2 = rmsnorm(res, ffn_norm); routed = rmsnorm(x, ffn_pre_exp_norm)
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: s.res,
                gamma: self.w.ffn_norm,
                y: s.cur2,
                n: E,
                eps,
            },
        );
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: s.x,
                gamma: self.w.ffn_pre_exp_norm,
                y: s.routed,
                n: E,
                eps,
            },
        );
        r.barrier();
        self.moe_block(&mut r, eps);
        // cur3 = res + out (in the dead cat buffer)
        r.dispatch(
            &self.k.add,
            [E / 256, 1, 1],
            &AddArgs {
                a: s.res,
                b: s.out,
                out: s.cat,
                n: E,
                pad: 0,
            },
        );
        r.barrier();
        // hidden = rmsnorm(cur3, shared_head_norm); logits = output · hidden
        r.dispatch(
            &self.k.rmsnorm,
            [1, 1, 1],
            &RmsnormArgs {
                x: s.cat,
                gamma: self.w.shared_head_norm,
                y: self.hidden_bar.addr,
                n: E,
                eps,
            },
        );
        r.barrier();
        self.k.mv.record(
            &mut r,
            self.w.output.ty,
            self.w.output.addr,
            E as u64,
            NANO_VOCAB,
            self.hidden_bar.addr,
            self.logits_buf.addr,
        );
        r.barrier();
        self.k.smp.record(
            &mut r,
            self.logits_buf.addr,
            NANO_VOCAB,
            s.cand,
            step + MTP_PARAMS,
            step + MTP_OUT,
            true,
        );
        let cmd = r.finish()?;
        let t = self.gpu.run(&cmd)?;
        self.n_past += 1;
        let b = unsafe { self.step.bytes_mut() };
        let o = MTP_OUT as usize;
        let out = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        Ok((out, t))
    }
}

