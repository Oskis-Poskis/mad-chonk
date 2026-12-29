//! Host-placement selection for the Nano trunk (routed-expert tensors under the block cap).

use crate::weights::{self, expert_block};
use gguf::Model;
use std::collections::{HashMap, HashSet};

struct Candidate {
    tensor: usize,
    bytes: u64,
}

/// Tensors selectable for host placement: routed expert matrices in the trunk.
fn candidates(ts: &[gguf::TensorInfo], skip: &HashSet<usize>) -> Vec<Candidate> {
    ts.iter()
        .enumerate()
        .filter(|(i, t)| {
            t.shard == 0
                && !skip.contains(i)
                && !weights::HOST_ONLY.contains(&t.name.as_str())
                && expert_block(&t.name).is_some()
        })
        .map(|(i, t)| Candidate {
            tensor: i,
            bytes: t.n_bytes(),
        })
        .collect()
}

/// Expected decode hot-cache hit rate of a block's routed experts, estimated from its router
/// weights. Blocks whose router rows are more spread out in direction (`pair_std` high) and whose
/// permissions bias concentrates on fewer experts (`bias_tope` high) route to a smaller hot set, so
/// their hosted bytes are read less often on the PCIe path. The linear coefficients were fitted to
/// the static top-44 hit fraction across seven probe workloads; the depth term captures the residual
/// trend along the trunk.
fn router_prior(model: &Model, block: usize, depth: f64) -> Option<i64> {
    let gate = model.tensor(&format!("blk.{block}.ffn_gate_inp.weight"))?;
    let bias = model.tensor(&format!("blk.{block}.exp_probs_b.bias"))?;
    if gate.ty != gguf::GgmlType::F32
        || bias.ty != gguf::GgmlType::F32
        || gate.dims.len() != 2
        || bias.dims.len() != 1
    {
        return None;
    }
    let (ne, nexp) = (gate.dims[0] as usize, gate.dims[1] as usize);
    if ne == 0 || nexp < 2 || bias.dims[0] as usize != nexp {
        return None;
    }
    let raw = model.data(gate);
    let braw = model.data(bias);
    if raw.len() != ne * nexp * 4 || braw.len() != nexp * 4 {
        return None;
    }
    let w: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let bv: Vec<f32> = braw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut norms = Vec::with_capacity(nexp);
    for r in 0..nexp {
        let row = &w[r * ne..(r + 1) * ne];
        let ss: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
        norms.push(ss.sqrt());
    }
    let mut x = 123456789u32;
    let (mut sum, mut sum2, mut pairs) = (0f64, 0f64, 0usize);
    while pairs < 8192 {
        x = x.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
        let i = x as usize % nexp;
        x = x.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
        let j = x as usize % nexp;
        if i == j {
            continue;
        }
        let (ri, rj) = (&w[i * ne..(i + 1) * ne], &w[j * ne..(j + 1) * ne]);
        let mut dot = 0f64;
        for k in 0..ne {
            dot += (ri[k] as f64) * (rj[k] as f64);
        }
        let denom = norms[i] * norms[j];
        let cos = if denom > 0.0 { dot / denom } else { 0.0 };
        sum += cos;
        sum2 += cos * cos;
        pairs += 1;
    }
    let mean = sum / pairs as f64;
    let pair_std = (sum2 / pairs as f64 - mean * mean).max(0.0).sqrt();
    let mut sorted = bv.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let k = 45.min(nexp);
    let mean_b = bv.iter().map(|&v| v as f64).sum::<f64>() / nexp as f64;
    let top_b = sorted[..k].iter().map(|&v| v as f64).sum::<f64>() / k as f64;
    let bias_tope = top_b - mean_b;
    let score = 0.20412467 + 0.14172093 * depth + 6.2962174 * pair_std - 0.42922571 * bias_tope;
    Some((score * 1e6).round() as i64)
}

/// Smallest total host bytes >= `need` using tensors from at most `max_blocks` distinct trunk
/// blocks; among equal-byte placements, prefer tensors in the upper-middle trunk blocks (expert
/// routing there is more specialised, which both improves the decode hot-expert cache hit rate and
/// cuts the unique host experts a prefill chunk has to read). Exact subset sum on the common byte
/// unit (the candidate sizes share a large GCD), with dynamic programming over blocks and unit
/// sums and a tie-break score per tensor.
pub(super) fn select_host(
    ts: &[gguf::TensorInfo],
    skip: &HashSet<usize>,
    need: u64,
    max_blocks: usize,
    n_layer: usize,
    attn: &[bool],
    model: Option<&Model>,
) -> Option<HashSet<usize>> {
    if need == 0 {
        return Some(HashSet::new());
    }
    let cands = candidates(ts, skip);
    let mut block_of: HashMap<usize, Vec<Candidate>> = HashMap::new();
    for c in cands {
        let b = expert_block(&ts[c.tensor].name)?;
        block_of.entry(b).or_default().push(c);
    }
    let mut blocks: Vec<(usize, Vec<Candidate>)> = block_of.into_iter().collect();
    blocks.sort_by_key(|(_, v)| v.first().map(|c| c.tensor).unwrap_or(0));
    if max_blocks == 0 || blocks.is_empty() {
        return None;
    }
    let max_blocks = max_blocks.min(blocks.len());
    let mut g = 0u64;
    for (_, blk) in &blocks {
        for c in blk {
            g = gcd(g, c.bytes);
        }
    }
    if g == 0 {
        return None;
    }
    let peak = (3 * n_layer) as i64 / 4;
    let fallback = |block: usize| -> i64 {
        let d = block as i64 - peak;
        let bonus = if attn.get(block).copied().unwrap_or(false) {
            5
        } else {
            0
        };
        (-(d * d) + bonus) * 1000
    };
    let nblk = blocks.len();
    let feats: Option<Vec<i64>> = model.and_then(|m| {
        let mut out = Vec::with_capacity(nblk);
        for (rank, (b, _)) in blocks.iter().enumerate() {
            let depth = if nblk > 1 {
                rank as f64 / (nblk - 1) as f64
            } else {
                0.0
            };
            out.push(router_prior(m, *b, depth)?);
        }
        Some(out)
    });
    let options: Vec<Vec<(u64, Vec<usize>)>> = blocks
        .iter()
        .map(|(_, blk)| {
            let n = blk.len().min(4);
            let mut out = Vec::new();
            for mask in 1u32..(1 << n) {
                let mut bytes = 0u64;
                let mut tensors = Vec::new();
                for (j, c) in blk.iter().take(n).enumerate() {
                    if mask & (1 << j) != 0 {
                        bytes += c.bytes;
                        tensors.push(c.tensor);
                    }
                }
                out.push((bytes / g, tensors));
            }
            out
        })
        .collect();
    let priors: Vec<i64> = match &feats {
        Some(f) => f.clone(),
        None => blocks.iter().map(|(b, _)| fallback(*b)).collect(),
    };
    let total_units: usize = options
        .iter()
        .map(|o| o.iter().map(|(u, _)| *u).max().unwrap_or(0))
        .sum::<u64>() as usize;
    let target = need.div_ceil(g) as usize;
    if target > total_units {
        return None;
    }
    let nblk = options.len();
    let neg = i64::MIN / 4;
    let mut dp: Vec<Vec<i64>> = vec![vec![neg; total_units + 1]; max_blocks + 1];
    dp[0][0] = 0;
    let mut hist: Vec<Vec<Vec<i64>>> = Vec::with_capacity(nblk + 1);
    hist.push(dp.clone());
    for (i, opts) in options.iter().enumerate() {
        let mut next = dp.clone(); // option 0 = keep this block on device
        let pr = priors[i];
        for l in 0..max_blocks {
            for u in 0..=total_units {
                let cur = dp[l][u];
                if cur == neg {
                    continue;
                }
                for (du, _) in opts {
                    let nu = u + *du as usize;
                    if nu <= total_units {
                        let cand = cur + *du as i64 * pr;
                        if cand > next[l + 1][nu] {
                            next[l + 1][nu] = cand;
                        }
                    }
                }
            }
        }
        dp = next;
        hist.push(dp.clone());
    }
    let units = (target..=total_units).find(|&u| (1..=max_blocks).any(|l| dp[l][u] != neg))?;
    let l = (1..=max_blocks)
        .filter(|&l| dp[l][units] != neg)
        .max_by_key(|&l| dp[l][units])?;
    let mut chosen = HashSet::new();
    let (mut u, mut l, mut score) = (units, l, dp[l][units]);
    for i in (0..nblk).rev() {
        // Keep the block on device if that already reaches (l, u) with the same score.
        if hist[i][l][u] == score {
            continue;
        }
        let pr = priors[i];
        let mut found = false;
        for (du, tensors) in &options[i] {
            let du = *du as usize;
            if l > 0
                && u >= du
                && hist[i][l - 1][u - du] != neg
                && hist[i][l - 1][u - du] + du as i64 * pr == score
            {
                for &t in tensors {
                    chosen.insert(t);
                }
                u -= du;
                l -= 1;
                score -= du as i64 * pr;
                found = true;
                break;
            }
        }
        if !found {
            return None;
        }
    }
    Some(chosen)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
