//! Shared left context of the last suffix-index occurrence (`CopyPolicy`, upstream 92fec1e).

use super::{KMIN, SuffixIndex, hash};

impl SuffixIndex {
    /// Left context shared with the last occurrence used by `propose_until`.
    /// The caller has already checked that the k-gram exists and matches.
    pub(crate) fn matched_left(&self, k: usize, limit: usize) -> Option<usize> {
        let n = self.len();
        let gram = self.toks.get(n.checked_sub(k)?..)?;
        let end = *self.maps.get(k.checked_sub(KMIN)?)?.get(&hash(gram))? as usize + 1;
        let shared = self.toks[..end]
            .iter()
            .rev()
            .zip(self.toks.iter().rev())
            .take(limit)
            .take_while(|(a, b)| a == b)
            .count();
        (shared >= k).then_some(shared)
    }
}
