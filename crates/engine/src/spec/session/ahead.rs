//! Checkpoints inside the expert batch that is decoded next.
use super::*;

/// The checkpoint that makes room for one at `len` when the slots are full.
pub(super) fn replaced(
    dec: &Decoder,
    len: usize,
    keep: &[usize],
    pin_prefix: usize,
) -> Option<u32> {
    let l = dec.checkpoints();
    if l.len() < CKPT_SLOTS || l.contains(&(len as u32)) {
        return None;
    }
    pick_ckpt_victim(&l, keep, pin_prefix).map(|i| l[i])
}

/// [`checkpoint`] for a position inside the expert batch that is decoded next
/// ([`Decoder::checkpoint_ahead`]): the slot is reserved now and filled while the batch runs.
pub(in crate::spec) fn checkpoint_ahead(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp: bool,
    keep: &[usize],
    pin_prefix: usize,
) -> Result<()> {
    let t = Instant::now();
    if let Some(l) = replaced(dec, len, keep, pin_prefix) {
        dec.checkpoint_drop(l);
    }
    match dec.checkpoint_ahead(len as u32, mtp) {
        Ok(()) => st.ckpts += 1,
        Err(gpu::Error::OutOfBudget { .. }) => {}
        Err(e) => return Err(e),
    }
    st.ckpt_s += t.elapsed().as_secs_f64();
    Ok(())
}
