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
        self.shortlist_sync()?;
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
        let (head, rows, map, ty) = match &self.short {
            Some(sl) => (
                sl.head.addr,
                sl.cap,
                sl.map.addr,
                self.output_ty.expect("MTP output type"),
            ),
            None => {
                let out = self.w.output.expect(
                    "MTP output.weight is not loaded on the device and no draft shortlist is set",
                );
                (out.addr, NANO_VOCAB, 0, out.ty)
            }
        };
        self.k.mv.record(
            &mut r,
            ty,
            head,
            E as u64,
            rows,
            self.hidden_bar.addr,
            self.logits_buf.addr,
        );
        r.barrier();
        let greedy = p.temp <= 0.0;
        if map != 0 && greedy {
            self.k.smp.record_argmax(
                &mut r,
                self.logits_buf.addr,
                rows,
                s.cand,
                step + MTP_OUT,
                map,
            );
        } else {
            // Shortlist slots are not token ids, so full-vocab penalties cannot run on the compact
            // head; the trunk's verification and sampling still use the full head.
            self.k.smp.record(
                &mut r,
                self.logits_buf.addr,
                rows,
                s.cand,
                step + MTP_PARAMS,
                step + MTP_OUT,
                map == 0,
            );
        }
        let cmd = r.finish()?;
        let t = self.gpu.run(&cmd)?;
        self.n_past += 1;
        let mut out = {
            let b = unsafe { self.step.bytes_mut() };
            let o = MTP_OUT as usize;
            SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
        };
        if map != 0
            && !greedy
            && let Some(sl) = self.short.as_mut()
        {
            // SAFETY: the GPU is idle between submissions; the map is host-mapped.
            let b = unsafe { sl.map.bytes_mut() };
            let map_id = |slot: u32| -> u32 {
                let o = 4 * slot as usize;
                if o + 4 <= b.len() {
                    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
                } else {
                    slot
                }
            };
            out.token = map_id(out.token);
            for i in 0..(out.n as usize).min(crate::sample::KEEP as usize) {
                out.ids[i] = map_id(out.ids[i]);
            }
        }
        Ok((out, t))
    }
}
