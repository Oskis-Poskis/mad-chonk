//! Builds the static Nano MTP draft-head shortlist: special/control tokens, all single-byte tokens,
//! then (up to `--prior` ids) a BPE merge-rank prior and the most frequent tokens in a local
//! text/code corpus. The committed `data/nano_draft_vocab.u32` is the frequency variant (`--prior`
//! equals the mandatory special + byte count, 1,256).
//! CPU only.
//!
//! Usage:
//!   NANO_MODEL=/path/to/nano.gguf cargo run -p engine --release --example nano_draft_vocab -- \
//!       [--size 40960] [--prior 1256] [--cap-mb 256] OUT.u32 DIR [DIR ...]
//!
//! Every 10th 8 KiB chunk is held out (90/10 deterministic split); coverage is printed for several
//! candidate list sizes. A draft miss only rejects a speculative draft; the trunk always verifies
//! with the full head.
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const EXT: &[&str] = &[
    "rs", "c", "cc", "cpp", "h", "hpp", "py", "md", "txt", "toml", "json", "yaml", "yml", "sh",
    "js", "ts", "tsx", "html", "css", "go", "java", "cmake", "glsl", "comp", "rst", "tex", "lua",
    "zig",
];
const FILE_CAP: u64 = 4 << 20;
const CHUNK_BYTES: usize = 8192;

fn walk(dir: &Path, out: &mut Vec<PathBuf>, left: &mut u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut es: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    es.sort();
    for p in es {
        if *left == 0 {
            return;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let Ok(md) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if md.is_dir() {
            if !name.starts_with('.')
                && !matches!(name, "target" | "build" | "node_modules" | ".git")
            {
                walk(&p, out, left);
            }
        } else if md.is_file()
            && md.len() > 0
            && md.len() <= FILE_CAP
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| EXT.contains(&e))
        {
            *left = left.saturating_sub(md.len());
            out.push(p);
        }
    }
}

fn split_chunks(s: &str, max_bytes: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < s.len() {
        let mut end = (start + max_bytes).min(s.len());
        while end < s.len() && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            let ch_len = s[start..].chars().next().map_or(1, |c| c.len_utf8());
            end = (start + ch_len).min(s.len());
        }
        out.push(&s[start..end]);
        start = end;
    }
    out
}

fn coverage(set: &HashSet<u32>, counts: &[u64]) -> (u64, u64) {
    let total: u64 = counts.iter().sum();
    let hit: u64 = set
        .iter()
        .map(|&t| counts.get(t as usize).copied().unwrap_or(0))
        .sum();
    (hit, total)
}

fn pct(hit: u64, total: u64) -> f64 {
    if total == 0 {
        100.0
    } else {
        100.0 * hit as f64 / total as f64
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut size: usize = 40_960;
    let mut prior: usize = 1_256;
    let mut cap_mb: u64 = 256;
    let mut model_path: Option<String> = None;
    let mut pos = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                size = args[i + 1].parse().expect("--size");
                i += 2;
            }
            "--prior" => {
                prior = args[i + 1].parse().expect("--prior");
                i += 2;
            }
            "--cap-mb" => {
                cap_mb = args[i + 1].parse().expect("--cap-mb");
                i += 2;
            }
            "--model" => {
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                pos.push(other.to_string());
                i += 1;
            }
        }
    }
    let out_path = pos.first().expect("OUT.u32 missing").clone();
    let dirs = &pos[1..];
    assert!(!dirs.is_empty(), "at least one corpus directory required");
    let model_path = model_path
        .or_else(|| std::env::var("NANO_MODEL").ok())
        .expect("set NANO_MODEL or pass --model");
    let w = model::nano::NanoWeights::open(&model_path).expect("open Nano GGUF");
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).expect("tokenizer");
    let nv = w.cfg.vocab;
    let bpe_ranks = tok
        .bpe_ranks(&w.model)
        .unwrap_or_else(|_| vec![u32::MAX; nv]);
    let byte_ids = tok.byte_token_ids();
    let special_ids = tok.special_ids();
    let bpe_count = bpe_ranks.iter().filter(|&&r| r != u32::MAX).count();
    println!(
        "Nano vocab {nv}, pre {:?}, specials {}, bytes {}, bpe-ranked {}",
        tok.pre,
        special_ids.len(),
        byte_ids.len(),
        bpe_count
    );

    let root_cap = cap_mb << 20;
    let mut root_files: Vec<(String, Vec<PathBuf>)> = Vec::new();
    for d in dirs {
        let mut files = Vec::new();
        let mut left = root_cap;
        walk(Path::new(d), &mut files, &mut left);
        println!(
            "{d}: {} files, {:.2} MB",
            files.len(),
            (root_cap - left) as f64 / 1e6
        );
        root_files.push((d.clone(), files));
    }

    let t0 = std::time::Instant::now();
    let mut total_train = vec![0u64; nv];
    let mut total_held = vec![0u64; nv];
    let mut per_root_held: Vec<(String, Vec<u64>)> = Vec::new();
    let mut total_chunks = 0usize;
    for (label, files) in &root_files {
        let mut chunks: Vec<(usize, String)> = Vec::new();
        let mut idx = 0usize;
        for p in files {
            if let Ok(bytes) = std::fs::read(p)
                && let Ok(s) = String::from_utf8(bytes)
            {
                for c in split_chunks(&s, CHUNK_BYTES) {
                    chunks.push((idx, c.to_string()));
                    idx += 1;
                }
            }
        }
        total_chunks += chunks.len();
        let tokenized: Vec<(Vec<u32>, bool)> = chunks
            .par_iter()
            .map(|(ci, text)| (tok.encode(text, false), ci % 10 == 9))
            .collect();
        let mut r_train = vec![0u64; nv];
        let mut r_held = vec![0u64; nv];
        for (ids, is_held) in &tokenized {
            let dst = if *is_held { &mut r_held } else { &mut r_train };
            for &t in ids {
                if (t as usize) < nv {
                    dst[t as usize] += 1;
                }
            }
        }
        let nt: u64 = r_train.iter().sum();
        let nh: u64 = r_held.iter().sum();
        println!(
            "  root {label}: {} chunks, {nt} train tok, {nh} held-out tok",
            chunks.len()
        );
        for id in 0..nv {
            total_train[id] += r_train[id];
            total_held[id] += r_held[id];
        }
        per_root_held.push((label.clone(), r_held));
    }
    let nt: u64 = total_train.iter().sum();
    let nh: u64 = total_held.iter().sum();
    println!(
        "Tokenised {total_chunks} chunks in {:.1} s: {nt} train tokens, {nh} held-out tokens",
        t0.elapsed().as_secs_f64()
    );

    let mut bpe_order: Vec<u32> = (0..nv as u32)
        .filter(|&id| bpe_ranks[id as usize] != u32::MAX)
        .collect();
    bpe_order.sort_by_key(|&id| (bpe_ranks[id as usize], id));

    let mut seen = vec![false; nv];
    let mut list: Vec<u32> = Vec::with_capacity(size);
    let push_id = |id: u32, seen: &mut [bool], list: &mut Vec<u32>| {
        let u = id as usize;
        if u < seen.len() && !seen[u] && list.len() < size {
            seen[u] = true;
            list.push(id);
        }
    };
    for &id in &special_ids {
        push_id(id, &mut seen, &mut list);
    }
    let n_special = list.len();
    for &id in &byte_ids {
        push_id(id, &mut seen, &mut list);
    }
    let n_mandatory = list.len();
    for &id in &bpe_order {
        if list.len() >= prior.min(size) {
            break;
        }
        push_id(id, &mut seen, &mut list);
    }
    let n_after_prior = list.len();
    let mut rest: Vec<u32> = (0..nv as u32).filter(|&id| !seen[id as usize]).collect();
    rest.sort_by_key(|&id| {
        (
            std::cmp::Reverse(total_train[id as usize]),
            bpe_ranks[id as usize],
            id,
        )
    });
    for id in rest {
        if list.len() >= size {
            break;
        }
        push_id(id, &mut seen, &mut list);
    }
    println!(
        "Built Nano shortlist: {} ids (special={n_special}, bytes+misc={}, bpe_prior_fill={}, corpus_fill={})",
        list.len(),
        n_mandatory - n_special,
        n_after_prior - n_mandatory,
        list.len() - n_after_prior
    );
    assert_eq!(list.len(), size, "could not fill shortlist size");

    // Held-out coverage for the final list and pure corpus-frequency prefix sizes.
    let final_set: HashSet<u32> = list.iter().copied().collect();
    let mut freq_order: Vec<u32> = (0..nv as u32)
        .filter(|&t| total_train[t as usize] > 0)
        .collect();
    freq_order.sort_by_key(|&t| (std::cmp::Reverse(total_train[t as usize]), t));
    println!("\n=== Held-out coverage ===");
    for (label, h) in &per_root_held {
        let (hit, tot) = coverage(&final_set, h);
        println!("{:<44} {:>9.3}% ({tot} tok)", label, pct(hit, tot));
    }
    let (hit, tot) = coverage(&final_set, &total_held);
    println!(
        "{:<44} {:>9.3}% ({tot} tok)",
        "OVERALL HELD-OUT (shortlist)",
        pct(hit, tot)
    );
    for n in [4096usize, 8192, 16384, 24576, 32768, 40960, 49152, 65536] {
        let n = n.min(freq_order.len());
        let set: HashSet<u32> = freq_order[..n].iter().copied().collect();
        let (h, _) = coverage(&set, &total_held);
        println!(
            "  pure frequency top {n:>6}: {:.3}% of held-out",
            pct(h, tot)
        );
    }

    let bytes: Vec<u8> = list.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(&out_path, bytes).unwrap();
    println!(
        "\nwrote {out_path} ({} ids, {} bytes)",
        list.len(),
        list.len() * 4
    );
}
