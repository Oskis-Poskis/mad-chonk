//! Host snapshots of recent Nano sequences for prefix reuse across requests.
//!
//! Each entry holds the token ids and the decoder state (GDN state + attention caches) after
//! those tokens. A later request reuses the longest entry that is an exact token prefix of its
//! prompt. Entries are least-recently-used and the budget is capped so the snapshot cache cannot
//! grow to tens of GiB on long conversations: one 256K Q8 snapshot is ~1.6 GiB.

use engine::nano::NanoSnapshot;

struct PrefixCache {
    /// Tokens whose processing produced the state in `snap` (positions `0..tokens.len()`).
    tokens: Vec<u32>,
    snap: NanoSnapshot,
    /// Last use tick (least recently used entries are evicted first).
    used: u64,
}

const PREFIX_CACHE_MAX_ENTRIES: usize = 16;
/// 4 GiB: enough for the active conversation's prompt-boundary snapshot, a couple of recent
/// entries, and small auxiliary requests (title generation, compaction) without ballooning host
/// RAM. One 256K Q8 snapshot is ~1.6 GiB.
const PREFIX_CACHE_MAX_BYTES: usize = 4 << 30;

#[derive(Default)]
pub struct PrefixCaches {
    entries: Vec<PrefixCache>,
    clock: u64,
}

impl PrefixCaches {
    pub fn new() -> PrefixCaches {
        PrefixCaches::default()
    }

    /// Longest cached token sequence that is a prefix of `prompt` and fits before its last token.
    pub fn best(&mut self, prompt: &[u32], pre: usize) -> Option<usize> {
        let i = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tokens.len() <= pre && prompt.starts_with(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;
        self.clock += 1;
        self.entries[i].used = self.clock;
        Some(i)
    }

    pub fn entry(&self, i: usize) -> (&[u32], &NanoSnapshot) {
        let e = &self.entries[i];
        (&e.tokens, &e.snap)
    }

    /// Whether the exact token sequence is already cached (no need to snapshot it again).
    pub fn has(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snap.data_len()).sum()
    }

    pub fn insert(&mut self, tokens: Vec<u32>, snap: NanoSnapshot) {
        if tokens.is_empty() {
            return;
        }
        self.entries.retain(|e| e.tokens != tokens);
        let new_bytes = snap.data_len();
        while !self.entries.is_empty()
            && (self.entries.len() >= PREFIX_CACHE_MAX_ENTRIES
                || self.bytes() + new_bytes > PREFIX_CACHE_MAX_BYTES)
        {
            let i = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.used)
                .map(|(i, _)| i)
                .unwrap();
            self.entries.remove(i);
        }
        self.clock += 1;
        self.entries.push(PrefixCache {
            tokens,
            snap,
            used: self.clock,
        });
    }
}
