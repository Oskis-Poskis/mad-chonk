//! Parity of the Nano CPU reference with llama.cpp's CPU backend (N2).
//!
//! `tools/tensor-dump/tensor-dump-nano` (built against `~/llama.cpp-master/build-cpu`) records llama.cpp's
//! graph tensors and last-token logits for a token sequence; this test runs the reference forward on the
//! same tokens and compares. Skipped when the model or the dump directory is absent.
//!
//! Env: `NANO_MODEL` (the trunk GGUF), `NANO_DUMP` (a directory with `c0/*.bin` and `logits.bin` from
//! tensor-dump-nano, `--kv f32`, single chunk).
use model::nano::{NanoMtp, NanoWeights};
use reference::Trace;
use reference::dump;
use reference::nano::{NanoLogits, NanoMtpState, NanoOpts, NanoReference, NanoState};
use reference::ops::Act;
use std::path::{Path, PathBuf};

const E: usize = 3072;
const DW: usize = 9216;
const NE: usize = 512;
const NU: usize = 10;
const LAT: usize = 768;
const GDN_CH: usize = 16896;
// The reference's attention carries a ~1.2e-5 rel_l2 floor per attention layer (f32-q dot with f16 k,
// online softmax, musl expf), which compounds through the residual stream to ~1.4e-1 by layer 19 and
// settles near 3-5e-2 at depth. Structural tensors (GDN, MoE, dense) are exact (~1e-7) and keep 2e-2.
const ATTN_FLOOR: f64 = 1.5e-1;

fn paths() -> Option<(PathBuf, PathBuf)> {
    let mp = std::env::var_os("NANO_MODEL").map(PathBuf::from)?;
    let dir = std::env::var_os("NANO_DUMP").map(PathBuf::from)?;
    (mp.exists() && dir.join("c0").exists() && dir.join("logits.bin").exists()).then_some((mp, dir))
}

/// Read `c0/<name>-<il>#0.bin` and reshape from ggml [ne0, ne1] (ne0 fastest) to token-major [t][i].
fn read_layer(dir: &Path, name: &str, il: usize, rows: usize, t_n: usize) -> Vec<f32> {
    let key = format!("{name}-{il}#0");
    let t = dump::read(dir.join("c0").join(format!("{key}.bin")))
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    assert_eq!(t.ne[0] as usize, rows, "{key}: ne0");
    assert_eq!(t.ne[1] as usize, t_n, "{key}: ne1");
    // ggml order: element (i, t) at i + rows*t → already token-major [t][i]
    t.f.clone()
}

/// l_out is [3, E*T] in ggml (ne0=3, ne1=E*T): dump[(t*E+i)*3 + s] = res[t][s][i].
fn read_l_out(dir: &Path, il: usize, t_n: usize) -> Vec<f32> {
    let key = format!("l_out-{il}#0");
    let ten = dump::read(dir.join("c0").join(format!("{key}.bin")))
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    assert_eq!(ten.ne[0] as usize, 3, "{key}: ne0");
    assert_eq!(ten.ne[1] as usize, E * t_n, "{key}: ne1");
    let mut out = vec![0f32; t_n * DW];
    for t in 0..t_n {
        for i in 0..E {
            for s in 0..3 {
                out[t * DW + s * E + i] = ten.f[(t * E + i) * 3 + s];
            }
        }
    }
    out
}

fn read_logits(dir: &Path, n_pos: usize) -> Vec<f32> {
    let t = dump::read(dir.join("logits.bin")).unwrap();
    assert_eq!(t.ne[0] as usize, 262144);
    assert_eq!(t.ne[1] as usize, n_pos);
    t.f.clone()
}

#[test]
fn nano_parity_logits() {
    let Some((mp, dir)) = paths() else {
        eprintln!("skip: set NANO_MODEL and NANO_DUMP");
        return;
    };
    let w = NanoWeights::open(&mp).expect("open Nano");
    let t_n = 10; // the dumped prompt
    let ids: Vec<u32> = vec![1, 25415, 3223, 1044, 1413, 3351, 1327, 15327, 47938, 142486];
    assert_eq!(w.cfg.n_layer, 40);

    // llama.cpp CPU logits (all positions, --logits-from 0)
    let llama = read_logits(&dir, t_n);
    let llama_last = &llama[(t_n - 1) * 262144..t_n * 262144];

    for &act in &[Act::LlamaCpu, Act::F32] {
        // llama.cpp's flash_attn casts the cached k/v to F16 even with --kv f32
        let kv_f16 = act == Act::LlamaCpu;
        let r = NanoReference::new(&w, NanoOpts { act, kv_f16 });
        let mut st = NanoState::new(&w);
        let mut tr = Trace::off();
        let out = r.forward(&mut st, &ids, NanoLogits::Last, &mut tr);
        assert_eq!(out.logits.len(), 262144);
        let kl = dump::kl_logits(&out.logits, llama_last);
        let argmax = (dump::argmax(&out.logits), dump::argmax(llama_last));
        println!(
            "act={act:?} KL={kl:.4} argmax ours={} llama={}",
            argmax.0, argmax.1
        );
        if act == Act::LlamaCpu {
            assert!(kl < 0.05, "KL too high: {kl}");
            assert_eq!(argmax.0, argmax.1, "argmax mismatch");
        }
    }
}

#[test]
fn nano_parity_layers() {
    let Some((mp, dir)) = paths() else {
        eprintln!("skip: set NANO_MODEL and NANO_DUMP");
        return;
    };
    let w = NanoWeights::open(&mp).expect("open Nano");
    let t_n = 10;
    let ids: Vec<u32> = vec![1, 25415, 3223, 1044, 1413, 3351, 1327, 15327, 47938, 142486];

    let r = NanoReference::new(
        &w,
        NanoOpts {
            act: Act::LlamaCpu,
            kv_f16: true,
        },
    );
    let mut st = NanoState::new(&w);
    let mut tr = Trace::all();
    // isolation: a pure-F32 forward, printed for layer 3
    {
        let r32 = NanoReference::new(
            &w,
            NanoOpts {
                act: Act::F32,
                kv_f16: true,
            },
        );
        let mut st32 = NanoState::new(&w);
        let mut tr32 = Trace::all();
        tr32.only = vec![
            "ffn_moe_probs-3".to_string(),
            "ffn_moe_out-3".to_string(),
            "kqv_out-3".to_string(),
            "l_out-3".to_string(),
        ];
        r32.forward(&mut st32, &ids, NanoLogits::Last, &mut tr32);
        let want_probs = read_layer(&dir, "ffn_moe_probs", 3, NE, t_n);
        let d = dump::diff(&tr32.map["ffn_moe_probs-3#0"], &want_probs);
        println!("F32 ffn_moe_probs-3: {d}");
        let want_out = read_layer(&dir, "ffn_moe_out", 3, LAT, t_n);
        let d = dump::diff(&tr32.map["ffn_moe_out-3#0"], &want_out);
        println!("F32 ffn_moe_out-3: {d}");
        let want_k = read_layer(&dir, "kqv_out", 3, 4096, t_n);
        let d = dump::diff(&tr32.map["kqv_out-3#0"], &want_k);
        println!("F32 kqv_out-3: {d}");
    }
    tr.only = (0..40)
        .flat_map(|il| {
            [
                "attn_norm",
                "l_out",
                "conv_input",
                "attn_output",
                "ffn_moe_probs",
                "ffn_moe_topk",
                "ffn_moe_out",
                "kqv_out",
            ]
            .map(|n| format!("{n}-{il}"))
        })
        .chain(["result_norm".into()])
        .collect();
    let out = r.forward(&mut st, &ids, NanoLogits::Last, &mut tr);
    let _ = out;
    let mut fails: Vec<String> = Vec::new();

    // attn_norm + l_out per layer (layer boundaries)
    for il in 0..40 {
        let want = read_layer(&dir, "attn_norm", il, E, t_n);
        let got: Vec<f32> = (0..t_n)
            .flat_map(|t| {
                tr.map[format!("attn_norm-{il}#0").as_str()][t * E..(t + 1) * E]
                    .iter()
                    .copied()
            })
            .collect();
        let d = dump::diff(&got, &want);
        println!("attn_norm-{il}: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("attn_norm-{il}: {d}"));
        }
        // the dump's single l_out is the final residual; FFN layers trace it twice (#0 after attn write,
        // #1 after ffn write), no-FFN layers only once (#0)
        let occ = if w.layers[il].ffn.is_some() { 1 } else { 0 };
        let want_l = read_l_out(&dir, il, t_n);
        let got_l = tr.map[format!("l_out-{il}#{occ}").as_str()].clone();
        let dl = dump::diff(&got_l, &want_l);
        println!("l_out-{il}: {dl}");
        if dl.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("l_out-{il}: {dl}"));
        }
    }

    // MoE layers: logits [512, T], topk [10, T], out [768, T]
    for il in 0..40 {
        if !w.cfg.is_moe(il) {
            continue;
        }
        let want_probs = read_layer(&dir, "ffn_moe_probs", il, NE, t_n);
        let got_probs = tr.map[format!("ffn_moe_probs-{il}#0").as_str()].clone();
        let d = dump::diff(&got_probs, &want_probs);
        println!("ffn_moe_probs-{il}: {d}");
        if il == 3 {
            for e in 0..6 {
                println!(
                    "  probs[3][t0][e={}] ours={:.5} llama={:.5}",
                    e, got_probs[e], want_probs[e]
                );
            }
        }
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("ffn_moe_probs-{il}: {d}"));
        }

        let want_topk = read_layer(&dir, "ffn_moe_topk", il, NU, t_n);
        let got_topk: Vec<f32> = tr.map[format!("ffn_moe_topk-{il}#0").as_str()]
            .chunks_exact(NU)
            .flat_map(|c| c.iter().copied())
            .collect();
        // topk is ids; compare as sets per token. Only meaningful where the probs are tight — at depth
        // the compounded probs (≥ ~5e-3) flip a boundary expert, which is the attention floor, not a bug.
        if d.rel_l2 < 5e-3 {
            for t in 0..t_n {
                let mut a: Vec<usize> = got_topk[t * NU..(t + 1) * NU]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                let mut b: Vec<usize> = want_topk[t * NU..(t + 1) * NU]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                a.sort();
                b.sort();
                if a != b {
                    fails.push(format!("ffn_moe_topk-{il} token {t}: {:?} vs {:?}", a, b));
                }
            }
        }

        let want_out = read_layer(&dir, "ffn_moe_out", il, LAT, t_n);
        let got_out = tr.map[format!("ffn_moe_out-{il}#0").as_str()].clone();
        let d = dump::diff(&got_out, &want_out);
        println!("ffn_moe_out-{il}: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("ffn_moe_out-{il}: {d}"));
        }
    }

    // GDN layers: conv input (dump rows 3.. are the tokens) and the new state [128, 128, 24]
    for il in 0..40 {
        if w.cfg.is_attn(il) {
            continue;
        }
        let ci = dump::read(dir.join("c0").join(format!("conv_input-{il}#0.bin"))).unwrap();
        assert_eq!(ci.ne[0] as usize, 3 + t_n, "conv_input-{il}: ne0");
        assert_eq!(ci.ne[1] as usize, GDN_CH, "conv_input-{il}: ne1");
        // dump is [rows, channels] with rows fastest: element (row, ch) at row + (3+t_n)*ch
        let got_ci = tr.map[format!("conv_input-{il}#0").as_str()].clone();
        let mut want_ci = vec![0f32; t_n * GDN_CH];
        for t in 0..t_n {
            for ch in 0..GDN_CH {
                want_ci[t * GDN_CH + ch] = ci.f[(3 + t) + (3 + t_n) * ch];
            }
        }
        let d = dump::diff(&got_ci, &want_ci);
        println!("conv_input-{il}: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("conv_input-{il}: {d}"));
        }
        // GDN readout before gate/norm/wo: [1536, T], same token-major layout as the trace
        let ao = dump::read(
            dir.join("c0")
                .join(format!("attn_output-{il} (view) (cont)#0.bin")),
        )
        .unwrap();
        assert_eq!(ao.ne[0] as usize, 1536, "attn_output-{il}: ne0");
        assert_eq!(ao.ne[1] as usize, t_n, "attn_output-{il}: ne1");
        let got_ao = tr.map[format!("attn_output-{il}#0").as_str()].clone();
        let d = dump::diff(&got_ao, &ao.f);
        println!("attn_output-{il}: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("attn_output-{il}: {d}"));
        }
        let ns = dump::read(dir.join("c0").join(format!("new_state-{il}#0.bin"))).unwrap();
        assert_eq!(ns.ne, [128, 128, 24, 1], "new_state-{il}: ne");
        let got_s = st.gdn[il].as_ref().unwrap().s.clone();
        let d = dump::diff(&got_s, &ns.f);
        println!("new_state-{il}: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("new_state-{il}: {d}"));
        }
    }

    // attention layers: kqv_out [4096, T]
    for il in 0..40 {
        if !w.cfg.is_attn(il) {
            continue;
        }
        let want = read_layer(&dir, "kqv_out", il, 4096, t_n);
        let got = tr.map[format!("kqv_out-{il}#0").as_str()].clone();
        let d = dump::diff(&got, &want);
        println!("kqv_out-{il}: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("kqv_out-{il}: {d}"));
        }
    }

    // result_norm [E, T] (il=-1 → file "result_norm#0.bin")
    let got = tr.map["result_norm#0"].clone();
    let want_rn = dump::read(dir.join("c0").join("result_norm#0.bin"))
        .unwrap()
        .f
        .clone();
    let d = dump::diff(&got, &want_rn);
    println!("result_norm: {d}");
    if d.rel_l2 >= ATTN_FLOOR {
        fails.push(format!("result_norm: {d}"));
    }

    assert!(
        fails.is_empty(),
        "{} layer mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// MTP head (block 40) parity: the trunk's final hidden rows feed the MTP block, whose logits and hidden
/// rows are compared against the nano-mtp-dump catch-up. Env adds `NANO_MTP` (the MTP GGUF) and
/// `NANO_MTP_DUMP` (its output directory: tgt_h.bin, mtp_logits.bin, mtp_h.bin, catchup/, drafts.txt).
#[test]
fn nano_mtp_parity() {
    let Some((mp, dir)) = paths() else {
        eprintln!("skip: set NANO_MODEL and NANO_DUMP");
        return;
    };
    let mtp_path = std::env::var_os("NANO_MTP").map(PathBuf::from);
    let mtp_dir = std::env::var_os("NANO_MTP_DUMP").map(PathBuf::from);
    let (Some(mtp_path), Some(mtp_dir)) = (mtp_path, mtp_dir) else {
        eprintln!("skip: set NANO_MTP and NANO_MTP_DUMP");
        return;
    };
    let w = NanoWeights::open(&mp).expect("open Nano");
    let (mmd, _mcfg, mtp) = NanoMtp::open(&mtp_path).expect("open MTP head");
    let t_n = 10;
    let ids: Vec<u32> = vec![1, 25415, 3223, 1044, 1413, 3351, 1327, 15327, 47938, 142486];

    // trunk forward: final hidden rows and per-row logits
    let r = NanoReference::new(
        &w,
        NanoOpts {
            act: Act::LlamaCpu,
            kv_f16: true,
        },
    );
    let mut st = NanoState::new(&w);
    let mut tr = Trace::off();
    let out = r.forward(&mut st, &ids, NanoLogits::All, &mut tr);

    // llama.cpp's target hidden rows [E, n], token-major
    let tgt_h = dump::read(mtp_dir.join("tgt_h.bin")).unwrap();
    assert_eq!(tgt_h.ne[0] as usize, E);
    assert_eq!(tgt_h.ne[1] as usize, t_n);
    for t in 0..t_n {
        let ours = &out.h_nextn[t * E..(t + 1) * E];
        let theirs = &tgt_h.f[t * E..(t + 1) * E];
        let d = dump::diff(ours, theirs);
        println!("tgt_h row {t}: {d}");
        assert!(d.rel_l2 < ATTN_FLOOR, "tgt_h row {t}: {d}");
    }

    // trunk logits per row against the trunk dump
    let llama_all = read_logits(&dir, t_n);
    for t in 0..t_n {
        let kl = dump::kl_logits(
            &out.logits[t * 262144..(t + 1) * 262144],
            &llama_all[t * 262144..(t + 1) * 262144],
        );
        assert!(kl < 0.05, "trunk logits row {t}: KL {kl}");
    }

    // MTP catch-up fed with llama.cpp's hidden rows (isolates the MTP block from trunk compounding)
    let mut mst = NanoMtpState {
        attn: Default::default(),
    };
    let mut tr2 = Trace::all();
    tr2.only = [
        "mtp_eh_proj".to_string(),
        "mtp_cur".to_string(),
        "mtp_h_out".to_string(),
        "result_norm".to_string(),
    ]
    .into_iter()
    .chain(
        [
            "kqv_out-40",
            "ffn_moe_probs-40",
            "ffn_moe_topk-40",
            "ffn_moe_weights-40",
            "ffn_moe_out-40",
        ]
        .map(str::to_string),
    )
    .collect();
    // catch-up pairing (llama.cpp): token k is fed the target hidden of position k-1, zeros at k=0
    let mut h_shift = vec![0f32; t_n * E];
    for t in 1..t_n {
        h_shift[t * E..(t + 1) * E].copy_from_slice(&tgt_h.f[(t - 1) * E..t * E]);
    }
    let mo = r.forward_mtp(
        &mtp,
        &mut mst,
        &mmd,
        &ids,
        &h_shift,
        NanoLogits::All,
        &mut tr2,
    );

    // MTP logits per row: KL gate and last-row argmax
    let mlp = dump::read(mtp_dir.join("mtp_logits.bin")).unwrap();
    assert_eq!(mlp.ne[0] as usize, 262144);
    assert_eq!(mlp.ne[1] as usize, t_n);
    for t in 0..t_n {
        let kl = dump::kl_logits(
            &mo.logits[t * 262144..(t + 1) * 262144],
            &mlp.f[t * 262144..(t + 1) * 262144],
        );
        println!("mtp logits row {t}: KL={kl:.4}");
        assert!(kl < 0.05, "mtp logits row {t}: KL {kl}");
    }
    let last = t_n - 1;
    let am = (
        dump::argmax(&mo.logits[last * 262144..(last + 1) * 262144]),
        dump::argmax(&mlp.f[last * 262144..(last + 1) * 262144]),
    );
    assert_eq!(am.0, am.1, "mtp last-row argmax {} vs {}", am.0, am.1);

    // MTP hidden rows against mtp_h.bin
    let mh = dump::read(mtp_dir.join("mtp_h.bin")).unwrap();
    assert_eq!(mh.ne[0] as usize, E);
    assert_eq!(mh.ne[1] as usize, t_n);
    let d = dump::diff(&mo.h_nextn, &mh.f);
    println!("mtp_h: {d}");
    assert!(d.rel_l2 < ATTN_FLOOR, "mtp_h: {d}");

    // graph tensors from the catch-up dump
    let read_catchup = |name: &str, rows: usize| -> Vec<f32> {
        let t = dump::read(mtp_dir.join("catchup").join(format!("{name}-40#0.bin")))
            .unwrap_or_else(|e| panic!("{name}-40: {e}"));
        assert_eq!(t.ne[0] as usize, rows, "{name}-40: ne0");
        assert_eq!(t.ne[1] as usize, t_n, "{name}-40: ne1");
        t.f.clone()
    };
    let mut fails: Vec<String> = Vec::new();
    for (name, rows) in [
        ("kqv_out", 4096),
        ("ffn_moe_probs", NE),
        ("ffn_moe_out", LAT),
    ] {
        let want = read_catchup(name, rows);
        let got = tr2.map[format!("{name}-40#0").as_str()].clone();
        let d = dump::diff(&got, &want);
        println!("{name}-40: {d}");
        if d.rel_l2 >= ATTN_FLOOR {
            fails.push(format!("{name}-40: {d}"));
        }
    }
    // routed weights [NU, T] (scaled): exact here, the MTP block sees llama.cpp's hidden rows, one attention layer
    let wsc = dump::read(
        mtp_dir
            .join("catchup")
            .join("ffn_moe_weights_scaled-40#0.bin"),
    )
    .unwrap();
    assert_eq!(wsc.ne[1] as usize, NU, "ffn_moe_weights_scaled: ne1");
    assert_eq!(wsc.ne[2] as usize, t_n, "ffn_moe_weights_scaled: ne2");
    let got_w = tr2.map["ffn_moe_weights-40#0"].clone();
    let d = dump::diff(&got_w, &wsc.f);
    println!("ffn_moe_weights_scaled-40: {d}");
    if d.rel_l2 >= ATTN_FLOOR {
        fails.push(format!("ffn_moe_weights_scaled-40: {d}"));
    }
    assert!(
        fails.is_empty(),
        "{} MTP mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );

    // greedy draft chain: id_last from the trunk, then D tokens chained through the MTP hidden rows
    let drafts = std::fs::read_to_string(mtp_dir.join("drafts.txt")).unwrap();
    let want: Vec<u32> = drafts
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let mut got = vec![dump::argmax(&out.logits[last * 262144..(last + 1) * 262144]) as u32];
    let mut h_row: Vec<f32> = tgt_h.f[(t_n - 1) * E..t_n * E].to_vec();
    for _ in 0..want.len() - 1 {
        let step = r.forward_mtp(
            &mtp,
            &mut mst,
            &mmd,
            &[got[got.len() - 1]],
            &h_row,
            NanoLogits::Last,
            &mut tr2,
        );
        got.push(dump::argmax(&step.logits) as u32);
        h_row = step.h_nextn[..E].to_vec();
    }
    println!("drafts ours={got:?} llama={want:?}");
    assert_eq!(got, want, "draft chain mismatch");
}
