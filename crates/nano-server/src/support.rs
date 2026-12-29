//! Small worker helpers shared by the Nano server worker.

use crate::prefix::PrefixCaches;
use engine::nano::NanoDecoder;
use engine::sample::SampleParams;
use server::worker::{Failure, ImageInput};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

pub fn failure(e: gpu::Error) -> Failure {
    match e {
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
        e => Failure::Internal(e.to_string()),
    }
}

pub fn recv_wait(
    rx: &Receiver<server::worker::Job>,
    idle: Option<Duration>,
) -> Option<server::worker::Job> {
    match idle {
        Some(d) => match rx.recv_timeout(d) {
            Ok(j) => Some(j),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => None,
        },
        None => rx.recv().ok(),
    }
}

pub fn save_prompt_boundary(
    dec: &NanoDecoder<'_>,
    prefix: &mut PrefixCaches,
    ctx: &[u32],
    pos: u32,
    images: &[ImageInput],
) -> Result<(), Failure> {
    let snap = dec.snapshot(pos).map_err(failure)?;
    prefix.insert(ctx[..pos as usize].to_vec(), images, snap);
    Ok(())
}

pub fn with_hist(mut p: SampleParams, rnd: f64, seq: &[u32]) -> SampleParams {
    p.rnd = rnd;
    let want = if p.penalties_on() {
        p.n_hist as usize
    } else {
        0
    };
    let n = want.min(seq.len());
    for (h, &t) in p.hist.iter_mut().zip(&seq[seq.len() - n..]) {
        *h = t;
    }
    p.n_hist = n as u32;
    p
}
