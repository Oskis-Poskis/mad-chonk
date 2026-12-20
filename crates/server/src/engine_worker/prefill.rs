//! Draft shortlist setup and recording of the serving prefill layout.

use super::{DraftVocab, Failure, Options, failure};
use engine::decode::Decoder;
use engine::spec;
use std::sync::atomic::Ordering;

/// Sets the draft shortlist once the decoder is resident.
pub(super) fn shortlist(dec: &mut Decoder, opt: &Options, special: &[u32]) -> Result<(), Failure> {
    if opt.depth.drafts() > 0 && opt.shortlist > special.len() {
        let ids = match &opt.draft_vocab {
            None => spec::draft_vocab(special, opt.shortlist - special.len()),
            Some(DraftVocab::Q4xPl) => spec::draft_vocab_q4x_pl(special, opt.shortlist),
            Some(DraftVocab::BpeCode) => spec::draft_vocab_bpe_code(special, opt.shortlist),
            Some(DraftVocab::Custom { ids, .. }) => {
                spec::draft_vocab_from_ids(special, ids, opt.shortlist)
            }
        };
        dec.set_shortlist(&ids, 8192).map_err(failure)?;
    }
    Ok(())
}

/// Records the selected prefill chunk and expert batch for `/v1/models`.
pub(super) fn record(opt: &Options) {
    let chunk = engine::decode::pf_max();
    let batch = engine::decode::pf_batch();
    eprintln!("engine: prefill chunk {chunk}, expert batch {batch}");
    opt.chunk.store(chunk, Ordering::Relaxed);
    opt.batch.store(batch, Ordering::Relaxed);
}
