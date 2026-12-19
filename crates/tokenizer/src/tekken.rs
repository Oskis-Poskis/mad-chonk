//! Pre-tokenizer for `tokenizer.ggml.pre = tekken-num3` (Mistral 5 Nano / NemoChonk): the pattern of
//! llama.cpp's `llama_vocab_get_bpe_pre(TEKKEN_NUM3)` (src/llama-vocab.cpp) run through the Thompson
//! compiler and PikeVM matcher of src/llama-vocab-regex.cpp (MIT). One regex, applied once:
//!
//! ```text
//! tekken_words                       [^\r\n\p{L}\p{N}]? (upper-ascii | lower-ascii words, case split)
//! | num3_right                       \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))  digits grouped from the right
//! | rep(N, 1, 2)                     \p{N}{1,2}
//! | (opt(' ') + plus(none_of({space, L, N}))) + star(crlf_slash)
//! | spaces                           \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! `upper_ascii = (L|M) - [a-z]`, `lower_ascii = (L|M) - [A-Z]` (only ASCII letters carry case here).
//! The matcher keeps llama.cpp's leftmost-first semantics: threads in program order, the first MATCH
//! thread at a position wins, greedy repeats extend the match while the winning thread family lives.

use super::{ACCENT_MARK, LETTER, NUMBER, WHITESPACE, cpt_flags};

pub(super) const CAT_N: u32 = 1 << 0;
pub(super) const CAT_LU: u32 = 1 << 1;
pub(super) const CAT_LL: u32 = 1 << 2;
pub(super) const CAT_LO: u32 = 1 << 3;
pub(super) const CAT_M: u32 = 1 << 4;
pub(super) const CAT_SPACE: u32 = 1 << 7;

use crate::tekken_build::tekken_num3_program;
use crate::tekken_matcher::Matcher;

/// Category bits of a codepoint, as `llama_vocab_regex_dsl::cats_from_cpt` computes them. Only the
/// classes the tekken-num3 pattern uses are mapped; letters go into CAT_LL (L matches LU|LL|LO).
pub(super) fn cats_of(c: u32) -> u32 {
    let f = cpt_flags(c);
    let mut r = 0;
    if f & NUMBER != 0 {
        r |= CAT_N;
    }
    if f & LETTER != 0 {
        r |= CAT_LL;
    }
    if f & ACCENT_MARK != 0 {
        r |= CAT_M;
    }
    if f & WHITESPACE != 0 {
        r |= CAT_SPACE;
    }
    r
}

#[derive(Clone, Debug)]
pub(super) struct CSet {
    pub(super) ranges: Vec<(u32, u32)>,
    pub(super) cats: u32,
    pub(super) ex_ranges: Vec<(u32, u32)>,
    pub(super) negated: bool,
}

pub(super) fn contains(ranges: &[(u32, u32)], cpt: u32) -> bool {
    let i = ranges.partition_point(|r| r.0 <= cpt);
    i > 0 && cpt <= ranges[i - 1].1
}

impl CSet {
    pub(super) fn cats(c: u32) -> CSet {
        CSet {
            ranges: vec![],
            cats: c,
            ex_ranges: vec![],
            negated: false,
        }
    }

    pub(super) fn ranges(rs: &[(u32, u32)]) -> CSet {
        CSet {
            ranges: rs.to_vec(),
            cats: 0,
            ex_ranges: vec![],
            negated: false,
        }
    }

    /// `a | b` for plain sets (union of ranges and cats).
    pub(super) fn union(&self, b: &CSet) -> CSet {
        let mut ranges = self.ranges.clone();
        ranges.extend_from_slice(&b.ranges);
        ranges.sort();
        CSet {
            ranges,
            cats: self.cats | b.cats,
            ex_ranges: vec![],
            negated: false,
        }
    }

    pub(super) fn matches(&self, cpt: u32, cats: u32) -> bool {
        let mut res = (cats & self.cats) != 0 || contains(&self.ranges, cpt);
        if res && contains(&self.ex_ranges, cpt) {
            res = false;
        }
        res != self.negated
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Inst {
    Set(usize),
    Match,
    Jmp(usize),
    /// x = preferred target, y = other (add_thread pushes y then x so x is explored first).
    Split(usize, usize),
    Look(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Look {
    pub(super) pc: usize,
    pub(super) end: usize,
    /// body is a single set, checked directly instead of by the sweep
    pub(super) single: Option<usize>,
    pub(super) negated: bool,
}

pub fn split_tekken_num3(cpts: &[u32]) -> Vec<(usize, usize)> {
    let cats: Vec<u32> = cpts.iter().map(|&c| cats_of(c)).collect();
    let prog = tekken_num3_program();
    let mut m = Matcher::new(&prog, cpts, &cats);
    let end = cpts.len();
    let mut res: Vec<(usize, usize)> = vec![];
    let mut prev = 0usize;
    let mut pos = 0usize;
    let mut no_empty_at = usize::MAX;
    while pos <= end {
        let Some((ms, me)) = m.search(pos, no_empty_at) else {
            break;
        };
        if ms > prev {
            res.push((prev, ms));
        }
        if me > ms {
            res.push((ms, me));
        }
        prev = me;
        pos = me;
        no_empty_at = if me == ms { me } else { usize::MAX };
    }
    if end > prev {
        res.push((prev, end));
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<String> {
        let cpts: Vec<u32> = text.chars().map(|c| c as u32).collect();
        split_tekken_num3(&cpts)
            .into_iter()
            .map(|(a, b)| {
                cpts[a..b]
                    .iter()
                    .map(|&c| char::from_u32(c).unwrap())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn oracle_pieces() {
        // the splits of the llama.cpp master engine (probe against src/llama-vocab-regex.cpp)
        assert_eq!(pieces("  spaces  "), [" ", " spaces", "  "]);
        assert_eq!(pieces("hello   world"), ["hello", "  ", " world"]);
        assert_eq!(pieces("ABc ABcD ABC"), ["ABc", " ABc", "D", " ABC"]);
        assert_eq!(pieces("1234567"), ["1", "234", "567"]);
        assert_eq!(
            pieces("1234567890123456"),
            ["1", "234", "567", "890", "123", "456"]
        );
        assert_eq!(pieces("It's 2026!"), ["It", "'s", " ", "2", "026", "!"]);
        assert_eq!(pieces("foo-bar_baz"), ["foo", "-bar", "_baz"]);
        assert_eq!(pieces("line1\nline2"), ["line", "1", "\n", "line", "2"]);
        assert_eq!(pieces("a/b"), ["a", "/b"]);
        assert_eq!(pieces("héllo wörld"), ["héllo", " wörld"]);
        assert_eq!(
            pieces("don't can't I'll"),
            ["don", "'t", " can", "'t", " I", "'ll"]
        );
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("test123abc"), ["test", "123", "abc"]);
    }
}
