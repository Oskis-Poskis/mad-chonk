//! Host snapshots of recent Nano sequences for prefix reuse across requests.
//!
//! Each entry holds the token ids, the images inside them, and the decoder state (GDN state +
//! attention caches) after those tokens. A later request reuses the longest entry that is an
//! exact token prefix of its prompt with the same image content at the same rows. Entries are
//! least-recently-used and the budget is capped so the snapshot cache cannot grow to tens of GiB
//! on long conversations: one 256K Q8 snapshot is ~1.6 GiB.

use crate::media::image_rows;
use engine::nano::NanoSnapshot;
use server::worker::ImageInput;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTag {
    at: usize,
    len: usize,
    id: u64,
}

/// Image content covered by the first `before` prompt positions, in prompt order.
fn tags_for(images: &[ImageInput], before: usize) -> Vec<ImageTag> {
    let mut v: Vec<ImageTag> = images
        .iter()
        .filter(|im| im.at < before)
        .map(|im| ImageTag {
            at: im.at,
            len: image_rows(&im.px),
            id: im.id,
        })
        .collect();
    v.sort_by_key(|t| t.at);
    v
}

fn compatible(tokens: &[u32], tags: &[ImageTag], prompt: &[u32], images: &[ImageInput]) -> bool {
    prompt.starts_with(tokens) && tags == tags_for(images, tokens.len())
}

struct PrefixCache {
    /// Tokens whose processing produced the state in `snap` (positions `0..tokens.len()`).
    tokens: Vec<u32>,
    images: Vec<ImageTag>,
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
    pub fn best(&mut self, prompt: &[u32], pre: usize, images: &[ImageInput]) -> Option<usize> {
        let i = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.tokens.len() <= pre && compatible(&e.tokens, &e.images, prompt, images)
            })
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
    pub fn has(&self, tokens: &[u32], images: &[ImageInput]) -> bool {
        self.entries
            .iter()
            .any(|e| e.tokens.as_slice() == tokens && e.images == tags_for(images, tokens.len()))
    }

    fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snap.data_len()).sum()
    }

    pub fn insert(&mut self, tokens: Vec<u32>, images: &[ImageInput], snap: NanoSnapshot) {
        if tokens.is_empty() {
            return;
        }
        let tags = tags_for(images, tokens.len());
        self.entries
            .retain(|e| e.tokens != tokens || e.images != tags);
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
            images: tags,
            snap,
            used: self.clock,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision::prep::Pixels;

    fn image(at: usize, id: u64, cells: u32) -> ImageInput {
        ImageInput {
            at,
            id,
            px: Pixels {
                w: cells as usize * 28,
                h: 28,
                grid: vision::Grid { nx: cells, ny: 1 },
                data: Vec::new(),
            },
        }
    }

    #[test]
    fn images_must_match_within_the_cached_prefix() {
        let a = [image(1, 7, 2)];
        let b = [image(1, 8, 2)];
        let tokens = vec![1, 2, 3, 4];
        let tags = tags_for(&a, tokens.len());
        let prompt = [1, 2, 3, 4, 5];
        assert!(compatible(&tokens, &tags, &prompt, &a));
        assert!(!compatible(&tokens, &tags, &prompt, &b));
        // An image starting after the cached boundary does not affect the cached prefix.
        let later = [image(1, 7, 2), image(10, 9, 1)];
        assert!(compatible(&tokens, &tags, &prompt, &later));
        // A new image inside the cached prefix does not match a text-only entry.
        assert!(!compatible(&tokens, &[], &prompt, &[image(2, 7, 2)]));
    }
}
