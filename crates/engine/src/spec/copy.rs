//! Prompt-anchored copy extension for Answer-region suffix rounds (upstream 92fec1e).
//!
//! A suffix proposal from a short recent gram can be replaced by a longer verbatim prompt
//! match when the last committed output tokens contain a unique 12-token prompt anchor with
//! more shared left context (up to 64 tokens). Drafts are target-verified, so this is lossless.

use super::suffix::{Proposal, Region, SuffixIndex, SuffixPolicy};
use std::collections::HashMap;

const ANCHOR: usize = 12;
const LOOKBACK: usize = 64;

#[derive(Default)]
pub(crate) struct CopyPolicy {
    enabled: bool,
    index: Option<HashMap<[u32; ANCHOR], Option<usize>>>,
}

impl CopyPolicy {
    /// Enabled by default; `AMD_ENGINE_COPY_POLICY=0` disables it.
    pub(crate) fn new() -> Self {
        Self {
            enabled: !matches!(
                std::env::var("AMD_ENGINE_COPY_POLICY").as_deref(),
                Ok("0" | "off" | "false")
            ),
            index: None,
        }
    }

    fn locate(&mut self, prompt: &[u32], tail: &[u32]) -> Option<usize> {
        let key: &[u32; ANCHOR] = tail.last_chunk()?;
        let map = self.index.get_or_insert_with(|| {
            let mut m = HashMap::new();
            for (i, w) in prompt.windows(ANCHOR).enumerate() {
                let key: [u32; ANCHOR] = w.try_into().unwrap();
                m.entry(key)
                    .and_modify(|v| *v = None)
                    .or_insert(Some(i + ANCHOR));
            }
            m
        });
        *map.get(key)?
    }

    // A later short match may refer to a different function. Require stronger
    // left context than that match AND a unique anchor in the prompt. Any
    // earlier anchor must extend verbatim up to the last committed token.
    fn longer(
        &mut self,
        prompt: &[u32],
        output: &[u32],
        old: usize,
        count: usize,
    ) -> Option<Proposal> {
        let n = output.len();
        for k in (old + 1).max(ANCHOR)..=n.min(LOOKBACK) {
            let tail = &output[n - k..];
            let Some(after) = self.locate(prompt, &tail[..ANCHOR]) else {
                continue;
            };
            let start = after - ANCHOR;
            let end = start + k;
            // A unique anchor that disagrees further right also rules out all
            // longer matches that would contain that same anchor.
            if prompt.get(start..end)? != tail {
                return None;
            }
            return Some(Proposal {
                k,
                tokens: prompt.get(end..end + count)?.to_vec(),
            });
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn improve(
        &mut self,
        pol: &SuffixPolicy,
        region: Region,
        prompt: &[u32],
        output: &[u32],
        index: &SuffixIndex,
        eog: &[u32],
        proposal: &mut Proposal,
    ) {
        if !self.enabled
            || region != Region::Answer
            || pol.min_k[region as usize] != Some(8)
            || proposal.tokens.len() < 3
        {
            return;
        }
        let Some(marks) = pol.marks else {
            return;
        };
        let special = |id: &u32| marks.contains(id) || eog.contains(id);
        if output.len() < ANCHOR || output.iter().rev().take(ANCHOR).any(special) {
            return;
        }
        let Some(shared) = index.matched_left(proposal.k, LOOKBACK) else {
            return;
        };
        if shared < LOOKBACK
            && let Some(long) = self.longer(prompt, output, shared, proposal.tokens.len())
            && long.tokens != proposal.tokens
            && !output[output.len() - long.k..].iter().any(special)
            && !long.tokens.iter().any(special)
        {
            *proposal = long;
        }
    }
}

/// Proposes a suffix draft for the round, applying the copy extension when its gates hold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn propose(
    pol: &SuffixPolicy,
    copy: &mut CopyPolicy,
    region: &mut Region,
    seq: &[u32],
    np: usize,
    index: &mut SuffixIndex,
    cap: usize,
    cooldown: u8,
    eog: &[u32],
    tamper: bool,
) -> Option<Proposal> {
    *region = pol.track(*region, &seq[index.len()..]);
    index.feed(&seq[index.len()..]);
    let kmin = pol.min_k[*region as usize]?;
    if cooldown != 0 {
        return None;
    }
    let mut p = index.propose_until(cap, kmin)?;
    if !pol.accept_proposal(*region, &p, cap, cooldown) {
        return None;
    }
    if !tamper {
        copy.improve(pol, *region, &seq[..np], &seq[np..], index, eog, &mut p);
    }
    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longer_requires_unique_context() {
        let seq: Vec<u32> = (0..92).collect();
        let mut c = CopyPolicy::default();
        for k in 8..64 {
            let hit = c.longer(&seq, &seq[..70], k, 11).unwrap();
            assert!(hit.k > k);
            assert_eq!(hit.tokens, seq[70..81]);
        }
        assert!(c.longer(&seq, &seq[..70], 64, 11).is_none());
        assert!(c.longer(&seq, &seq[..11], 8, 11).is_none());
        assert!(c.longer(&seq, &seq[..90], 8, 11).is_none());
        let twice = [seq.clone(), seq.clone()].concat();
        assert!(
            CopyPolicy::default()
                .longer(&twice, &seq[..50], 8, 11)
                .is_none()
        );
        let mut changed = seq.clone();
        changed[68] = 888;
        assert!(c.longer(&seq, &changed[..70], 18, 11).is_none());
    }

    #[test]
    fn shared_left_context_is_bounded() {
        let mut idx = SuffixIndex::default();
        let mut seq: Vec<u32> = (0..70).collect();
        seq.push(99);
        seq.extend(0..70);
        idx.feed(&seq);
        let hit = idx.propose(11).unwrap();
        assert_eq!(idx.matched_left(hit.k, LOOKBACK), Some(64));
        assert_eq!(idx.matched_left(hit.k, 100), Some(70));
        assert_eq!(idx.matched_left(0, 100), None);
    }

    #[test]
    fn anchor_must_be_unique() {
        let p: Vec<u32> = (0..35).collect();
        let twice = [p.clone(), p.clone()].concat();
        assert_eq!(CopyPolicy::default().locate(&p, &p[..17]), Some(17));
        assert_eq!(CopyPolicy::default().locate(&twice, &p[..17]), None);
        assert_eq!(CopyPolicy::default().locate(&p, &p[..11]), None);
    }

    #[test]
    fn propose_rewrites_accepted_answer_proposal() {
        let prompt: Vec<u32> = (0..100).collect();
        let mut output: Vec<u32> = (20..40).collect();
        output.push(999);
        output.extend(0..40);
        let mut seq = prompt.clone();
        seq.extend(&output);
        let mut idx = SuffixIndex::default();
        idx.feed(&prompt);
        idx.feed(&output);
        let pol = SuffixPolicy::auto([900, 901, 902, 903]);
        let mut region = Region::Answer;
        let mut copy = CopyPolicy {
            enabled: true,
            index: None,
        };
        let p = propose(
            &pol,
            &mut copy,
            &mut region,
            &seq,
            prompt.len(),
            &mut idx,
            11,
            0,
            &[904],
            false,
        )
        .unwrap();
        assert!(p.k > 20);
        assert_eq!(p.tokens, prompt[40..51]);
        // Tamper mode keeps the unextended suffix proposal.
        let mut idx = SuffixIndex::default();
        idx.feed(&prompt);
        idx.feed(&output);
        let mut region = Region::Answer;
        let mut copy = CopyPolicy {
            enabled: true,
            index: None,
        };
        let p = propose(
            &pol,
            &mut copy,
            &mut region,
            &seq,
            prompt.len(),
            &mut idx,
            11,
            0,
            &[904],
            true,
        )
        .unwrap();
        assert_eq!(p.tokens[0], 999);
    }

    #[test]
    fn prefer_prompt_only_for_a_strictly_longer_context() {
        let prompt: Vec<u32> = (0..100).collect();
        let mut output: Vec<u32> = (20..40).collect();
        output.push(999);
        output.extend(0..40);
        let mut idx = SuffixIndex::default();
        idx.feed(&prompt);
        idx.feed(&output);
        let recent = idx.propose(11).unwrap();
        assert_eq!(recent.tokens[0], 999);
        let shared = idx.matched_left(recent.k, LOOKBACK).unwrap();
        assert_eq!(shared, 20);
        let mut policy = CopyPolicy::default();
        let better = policy.longer(&prompt, &output, shared, 11).unwrap();
        assert!(better.k > shared);
        assert_eq!(better.tokens, prompt[40..51]);
        assert!(policy.longer(&prompt, &output, 40, 11).is_none());
        assert_eq!(idx.propose(11).unwrap(), recent);
    }

    #[test]
    fn a_repeated_anchor_can_use_unique_left_context() {
        let mut prompt: Vec<u32> = (0..60).collect();
        prompt.extend(10..22);
        let mut policy = CopyPolicy::default();
        assert!(policy.locate(&prompt, &prompt[..22]).is_none());
        let p = policy.longer(&prompt, &prompt[..22], 8, 3).unwrap();
        assert_eq!(p.k, 13);
        assert_eq!(p.tokens, vec![22, 23, 24]);
        assert!(CopyPolicy::default().index.is_none());
    }

    #[test]
    fn improve_rewrites_only_answer_suffix_proposals() {
        let prompt: Vec<u32> = (0..100).collect();
        let mut output: Vec<u32> = (20..40).collect();
        output.push(999);
        output.extend(0..40);
        let mut idx = SuffixIndex::default();
        idx.feed(&prompt);
        idx.feed(&output);
        let mut pol = SuffixPolicy::auto([900, 901, 902, 903]);
        let mut proposal = idx.propose_until(11, 8).unwrap();
        assert_eq!(proposal.tokens[0], 999);
        let mut copy = CopyPolicy {
            enabled: true,
            index: None,
        };
        let region = Region::Answer;
        copy.improve(&pol, region, &prompt, &output, &idx, &[904], &mut proposal);
        assert!(proposal.k > 20);
        assert_eq!(proposal.tokens, prompt[40..51]);
        // Thinking and disabled policies keep the suffix proposal.
        let mut other = idx.propose_until(11, 8).unwrap();
        let mut copy2 = CopyPolicy {
            enabled: true,
            index: None,
        };
        copy2.improve(
            &pol,
            Region::Think,
            &prompt,
            &output,
            &idx,
            &[904],
            &mut other,
        );
        assert_eq!(other.tokens[0], 999);
        let mut disabled = CopyPolicy::default();
        let mut third = idx.propose_until(11, 8).unwrap();
        disabled.improve(&pol, region, &prompt, &output, &idx, &[904], &mut third);
        assert_eq!(third.tokens[0], 999);
        // Special tokens in the output tail or the extension block the rewrite.
        let mut with_special = output.clone();
        let last = with_special.len() - 1;
        with_special[last] = 900;
        let mut fourth = idx.propose_until(11, 8).unwrap();
        copy.improve(
            &pol,
            region,
            &prompt,
            &with_special,
            &idx,
            &[904],
            &mut fourth,
        );
        assert_eq!(fourth.tokens[0], 999);
        pol.min_k[Region::Answer as usize] = Some(12);
        let mut fifth = idx.propose_until(11, 8).unwrap();
        copy.improve(&pol, region, &prompt, &output, &idx, &[904], &mut fifth);
        assert_eq!(fifth.tokens[0], 999);
    }
}
