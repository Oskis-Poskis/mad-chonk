use super::*;

#[test]
fn regions() {
    let p = SuffixPolicy::auto([10, 11, 12, 13]);
    let r = |toks: &[u32]| p.track(Region::Answer, toks);
    // a thinking prompt ends inside <think>; thinking off renders an empty block
    assert_eq!(r(&[1, 10, 2]), Region::Think);
    assert_eq!(r(&[1, 10, 11, 2]), Region::Answer);
    assert_eq!(r(&[10, 11, 5, 12, 6, 6]), Region::Call);
    assert_eq!(r(&[10, 11, 12, 6, 13, 7]), Region::Answer);
    // earlier turns do not count, the last marker does
    assert_eq!(r(&[12, 13, 10]), Region::Think);
    assert_eq!(p.min_k[Region::Think as usize], None);
    assert_eq!(p.min_k[Region::Call as usize], Some(6));
    let u = SuffixPolicy::uniform(5);
    assert_eq!(u.track(Region::Answer, &[10, 12]), Region::Answer);
    assert_eq!(u.min_k, [Some(5); 3]);
}

#[test]
fn longest_most_recent_match() {
    let mut s = SuffixIndex::default();
    // "1 2 3 4 9" then "5 2 3 4 7", then "2 3 4": the 3-gram 2 3 4 last continued with 7
    s.feed(&[1, 2, 3, 4, 9, 5, 2, 3, 4, 7, 6, 2, 3, 4]);
    assert_eq!(
        s.propose(3),
        Some(Proposal {
            k: 3,
            tokens: vec![7, 6, 2]
        })
    );
    // a longer suffix wins over a more recent short one: "1 2 3 4" only occurs at the start
    let mut s = SuffixIndex::default();
    s.feed(&[1, 2, 3, 4, 9, 8, 5, 2, 3, 4, 7, 0, 1, 2, 3, 4]);
    assert_eq!(
        s.propose(2),
        Some(Proposal {
            k: 4,
            tokens: vec![9, 8]
        })
    );
}

#[test]
fn no_self_match_and_bounds() {
    let mut s = SuffixIndex::default();
    s.feed(&[1, 2, 3]);
    assert_eq!(s.propose(4), None);
    s.feed(&[4]);
    assert_eq!(
        s.propose(4),
        None,
        "the suffix itself is not an earlier occurrence"
    );
    // a repeated token: 5 5 5 5 → the gram 5 5 5 ending at position 2 continues with one 5
    let mut s = SuffixIndex::default();
    s.feed(&[5, 5, 5, 5]);
    assert_eq!(
        s.propose(8),
        Some(Proposal {
            k: 3,
            tokens: vec![5]
        })
    );
    assert_eq!(s.propose(0), None);
}

/// Cost at the serving context: 131,072 tokens of a repetitive stream fed one by one with a
/// proposal after each (`--release -- --ignored --nocapture`).
#[test]
#[ignore = "timing"]
fn cost_at_full_context() {
    let n = 131_072usize;
    let toks: Vec<u32> = (0..n as u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 4000)
        .collect();
    let mut s = SuffixIndex::default();
    let t = std::time::Instant::now();
    let mut hits = 0;
    for &x in &toks {
        s.feed(&[x]);
        hits += s.propose(8).is_some() as usize;
    }
    let per = t.elapsed().as_secs_f64() / n as f64;
    for m in [12_557, n] {
        let t = std::time::Instant::now();
        let ix = SuffixIndex::over(toks[..m].to_vec());
        let ms = 1e3 * t.elapsed().as_secs_f64();
        println!("index over {} tokens: {ms:.2} ms", ix.len());
    }
    let t = std::time::Instant::now();
    s.truncate(n / 2);
    s.propose(8);
    println!(
        "{:.2} µs per token (feed + propose), {hits} hits; rebuild of {} tokens after a cut {:.1} ms",
        1e6 * per,
        n / 2,
        1e3 * t.elapsed().as_secs_f64()
    );
}

#[test]
fn over_equals_feed() {
    let toks: Vec<u32> = (0..3000u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 12)
        .collect();
    for cut in [0, 1, 3, 4, 9, 1500, 2999] {
        let (mut a, mut b) = (
            SuffixIndex::over(toks[..cut].to_vec()),
            SuffixIndex::default(),
        );
        b.feed(&toks[..cut]);
        let mut hits = 0;
        for &t in &toks[cut..] {
            let (pa, pb) = (a.propose(3), b.propose(3));
            assert_eq!(pa, pb, "cut {cut}, length {}", a.len());
            hits += pa.is_some() as usize;
            a.feed(&[t]);
            b.feed(&[t]);
        }
        assert!(cut > 2000 || hits > 1000, "cut {cut}: {hits} proposals");
    }
}

#[test]
fn feed_after_propose_and_truncate() {
    let mut s = SuffixIndex::default();
    s.feed(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(s.propose(2), None);
    s.feed(&[1, 2, 3]);
    assert_eq!(
        s.propose(2),
        Some(Proposal {
            k: 3,
            tokens: vec![4, 5]
        })
    );
    s.feed(&[4]);
    assert_eq!(
        s.propose(9),
        Some(Proposal {
            k: 4,
            tokens: vec![5, 6, 1, 2, 3, 4]
        })
    );
    // back to before the repeat: nothing to match, and the old grams are gone
    s.truncate(6);
    assert_eq!(s.propose(2), None);
    s.feed(&[9, 1, 2, 3]);
    assert_eq!(
        s.propose(1),
        Some(Proposal {
            k: 3,
            tokens: vec![4]
        })
    );
}

/// TODO DC11: an index marked over a prompt, fed and asked as a generation does, then rolled back,
/// is the index over the prompt — maps, tokens and the next proposals; extended, it is the index over
/// the longer prompt.
#[test]
fn rollback_is_the_prompt_index() {
    let toks: Vec<u32> = (0..4000u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 12)
        .collect();
    let (prompt, produced, next) = (&toks[..2500], &toks[2500..3100], &toks[3100..]);
    let mut a = SuffixIndex::over(prompt.to_vec());
    a.mark();
    for &t in produced {
        a.propose(4);
        a.feed(&[t]);
    }
    a.rollback();
    let b = SuffixIndex::over(prompt.to_vec());
    assert_eq!((&a.toks, a.done), (&b.toks, b.done));
    assert!(a.maps == b.maps, "the maps differ after the rollback");
    a.extend(next);
    let c = SuffixIndex::over([prompt, next].concat());
    assert_eq!((&a.toks, a.done), (&c.toks, c.done));
    assert!(a.maps == c.maps, "the extended maps differ");
}

/// Two marks: the previous prompt and this one; rolled back twice, the index is the previous prompt's.
#[test]
fn rollback_two_marks() {
    let toks: Vec<u32> = (0..3000u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 9)
        .collect();
    let mut a = SuffixIndex::over(toks[..1000].to_vec());
    a.mark();
    a.extend(&toks[1000..2000]);
    a.mark();
    for &t in &toks[2000..2400] {
        a.propose(4);
        a.feed(&[t]);
    }
    a.rollback();
    assert!(a.maps == SuffixIndex::over(toks[..2000].to_vec()).maps);
    assert_eq!(a.marked(), Some(1000));
    a.rollback();
    let b = SuffixIndex::over(toks[..1000].to_vec());
    assert_eq!((a.len(), a.done, a.marked()), (b.len(), b.done, None));
    assert!(a.maps == b.maps);
}

    #[test]
    fn long_match_extends_past_kmax_and_hybrid_gating() {
        let mut s = SuffixIndex::default();
        // Prompt: 20-token file prefix + unique edit marker + tail
        let file_a: Vec<u32> = (100..120).collect();
        let mut seq = file_a.clone();
        seq.extend([999, 998, 997]);
        // Model starts rewriting the same file: first 12 tokens match
        seq.extend(&file_a[..12]);
        s.feed(&seq);
        let p = s.propose_until(3, 12).expect("should match 12-token suffix");
        assert_eq!(s.propose_until(3, 10).unwrap().k, 10);
        assert_eq!(s.propose(3).unwrap().k, KMAX);
        assert_eq!(p.k, 12, "match length must extend past KMAX=8");
        assert_eq!(p.tokens, vec![112, 113, 114]);

        let pol = SuffixPolicy::hybrid([10, 11, 12, 13], 10);
        assert!(pol.accept_proposal(Region::Answer, &p, 3, 0));
        assert!(!pol.accept_proposal(Region::Answer, &p, 3, 1), "cooldown blocks suffix");
        assert!(!pol.accept_proposal(Region::Think, &p, 3, 0), "think never uses suffix");

        // Short 8-token match rejected by hybrid(10), accepted by auto(8)
        let short_p = Proposal { k: 8, tokens: vec![1, 2, 3] };
        assert!(!pol.accept_proposal(Region::Answer, &short_p, 3, 0));
        let auto_pol = SuffixPolicy::auto([10, 11, 12, 13]);
        assert!(auto_pol.accept_proposal(Region::Answer, &short_p, 3, 0));

        // 1-token tail rejected by hybrid(min_draft=3) when cap=3, accepted by stock auto
        let tail_p = Proposal { k: 12, tokens: vec![42] };
        assert!(!pol.accept_proposal(Region::Answer, &tail_p, 3, 0));
        assert!(auto_pol.accept_proposal(Region::Answer, &tail_p, 3, 0));
    }

    #[test]
    fn suffix_spec_parsing() {
        assert_eq!(SuffixSpec::parse("off").unwrap(), SuffixSpec::Off);
        assert_eq!(SuffixSpec::parse("0").unwrap(), SuffixSpec::Off);
        assert_eq!(SuffixSpec::parse("auto").unwrap(), SuffixSpec::Auto);
        assert_eq!(SuffixSpec::parse("12").unwrap(), SuffixSpec::Uniform(12));
        assert_eq!(SuffixSpec::parse("hybrid").unwrap(), SuffixSpec::Hybrid(10));
        assert_eq!(SuffixSpec::parse("hybrid:14").unwrap(), SuffixSpec::Hybrid(14));
        assert!(SuffixSpec::parse("2").is_err());
        assert!(SuffixSpec::parse("hybrid:2").is_err());
        assert!(SuffixSpec::parse("bad").is_err());
    }

#[test]
fn bridged_contiguous_and_no_mutation() {
    let mut s = SuffixIndex::default();
    // Original passage: 100..120, followed by separator, then first 5 tokens committed
    let passage: Vec<u32> = (100..120).collect();
    let mut seq = passage.clone();
    seq.extend([999, 998, 997]);
    seq.extend(&passage[..5]); // only 5 tokens committed -> below AUTO k=8
    s.feed(&seq);
    let len_before = s.len();
    assert_eq!(s.propose_until(8, 8).unwrap().k, 5);

    // MTP predicts the next 3 tokens [105, 106, 107]: contiguous match reaches k=8 and extends!
    let p = s
        .propose_bridged(&[105, 106, 107], 8, 8, false, s.len())
        .expect("contiguous bridge across committed+draft boundary");
    assert_eq!(p.k, 8);
    assert_eq!(p.tokens, vec![108, 109, 110, 111, 112, 113, 114, 115]);
    // Index must NOT have been mutated with unverified draft tokens
    assert_eq!(s.len(), len_before);
    assert_eq!(s.tokens(), seq.as_slice());

    // Match extending beyond KMAX=8 up to threshold=10
    let mut s2 = SuffixIndex::default();
    let mut seq2 = passage.clone();
    seq2.extend([999, 998, 997]);
    seq2.extend(&passage[..7]);
    s2.feed(&seq2);
    let p2 = s2
        .propose_bridged(&[107, 108, 109], 5, 10, false, s2.len())
        .expect("bridge past KMAX");
    assert_eq!(p2.k, 10);
    assert_eq!(p2.tokens, vec![110, 111, 112, 113, 114]);
}

#[test]
fn bridged_post_edit_gap_and_no_self_alignment() {
    let mut s = SuffixIndex::default();
    // Original code (prompt len = 14): [10, 11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, 900, 901]
    // Output replaces 50 -> 77 (1-token rename) and MTP predicts [20, 21, 22]
    s.feed(&[
        10, 11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, // original (indices 0..12)
        900, 901, // separator (prompt ends at 14)
        10, 11, 12, 13, 77, // edited prefix committed
    ]);
    // Without gap, only the 3-gram [20, 21, 22] matches -> k=3
    let p_nogap = s
        .propose_bridged(&[20, 21, 22], 4, 7, false, 14)
        .expect("3-gram match");
    assert_eq!(p_nogap.k, 3);
    // With gap enabled (anchored inside prompt 0..14), pre-edit [10, 11, 12, 13] adds pre_k=4 -> eff_k=7!
    let p_gap = s
        .propose_bridged(&[20, 21, 22], 4, 7, true, 14)
        .expect("gapped post-edit bridge");
    assert_eq!(p_gap.k, 7);
    assert_eq!(p_gap.tokens, vec![23, 24, 25, 26]);
    // When the earlier occurrence is outside the prompt (e >= gap_max_e), gapped match stays disabled!
    let p_gen_only = s
        .propose_bridged(&[20, 21, 22], 4, 7, true, 5)
        .expect("3-gram outside prompt gap bound");
    assert_eq!(p_gen_only.k, 3, "gapped match must only anchor inside prompt (e < gap_max_e)");

    // Only 3 pre-edit tokens before gap must NOT trigger (requires GAP_MIN_PRE = 4)
    let mut s_short_pre = SuffixIndex::default();
    s_short_pre.feed(&[
        11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, // only 3 pre-edit tokens
        900, 901,
        11, 12, 13, 77,
    ]);
    let p_short = s_short_pre
        .propose_bridged(&[20, 21, 22], 4, 7, true, 13)
        .expect("bare 3-gram without 4-token pre-edit anchor");
    assert_eq!(p_short.k, 3);

    // Unrelated 3-gram without pre-edit anchor must NOT get boosted
    let mut s_noise = SuffixIndex::default();
    s_noise.feed(&[
        10, 11, 12, 13, 50, 20, 21, 22, 23, 24, 25, 26, // original
        900, 901, 902, 903, 904, 905, // unrelated context
    ]);
    let p_noise = s_noise
        .propose_bridged(&[20, 21, 22], 4, 7, true, 14)
        .expect("bare 3-gram");
    assert_eq!(p_noise.k, 3, "no pre-edit anchor must stay k=3");

    // Guard against indel self-alignment when e is right next to the tail
    let mut s_self = SuffixIndex::default();
    s_self.feed(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(s_self.propose_bridged(&[9], 4, 7, true, 9), None);
    // Repeated short tail at end: [5, 5, 5, 5] + [5] -> only 1 committed token after e=2
    let mut s_rep = SuffixIndex::default();
    s_rep.feed(&[1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 99]);
    // Only one occurrence of [20, 21, 22], at e=9 (end=10 -> token [99]);
    // gv=1 would align pv with pe if pe < pv guard were missing!
    let p_self = s_rep.propose_bridged(&[20, 21, 22], 4, 7, true, 11);
    assert!(
        p_self.as_ref().is_none_or(|p| p.k == 3),
        "must never self-align pre-gap tokens: got {p_self:?}"
    );
}
