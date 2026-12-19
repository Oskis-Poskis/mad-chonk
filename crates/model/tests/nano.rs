//! NemoChonk (Mistral 5 Nano) model layer tests. The model files are looked up through
//! `NANO_MODEL` / `NANO_MTP`; skipped when the file is absent.

use model::nano::{NanoConfig, NanoFfn, NanoMixer, NanoMtp, NanoWeights};
use std::path::PathBuf;

/// Set `NANO_MODEL` / `NANO_MTP` to the GGUF files to run these tests; they are skipped otherwise.
fn nano_path() -> Option<PathBuf> {
    let p = std::env::var_os("NANO_MODEL").map(PathBuf::from)?;
    p.exists().then_some(p)
}

fn mtp_path() -> Option<PathBuf> {
    let p = std::env::var_os("NANO_MTP").map(PathBuf::from)?;
    p.exists().then_some(p)
}

#[test]
fn nano_weights_open() {
    let Some(path) = nano_path() else {
        eprintln!("skip: no NANO_MODEL");
        return;
    };
    let w = NanoWeights::open(&path).expect("open Nano model");
    let c = &w.cfg;
    assert_eq!(c.n_embd, 3072);
    assert_eq!(c.n_layer, 40);
    assert_eq!(c.n_expert, 512);
    assert_eq!(c.n_expert_used, 10);
    assert_eq!(c.vocab, 262144);
    assert_eq!(c.hc, 3);
    assert_eq!(c.gdn_conv_channels(), 16896);
    assert_eq!(w.layers.len(), 40);
    // classification from the GGUF arrays
    let attn: Vec<usize> = (0..40).filter(|&i| c.is_attn(i)).collect();
    assert_eq!(attn, vec![3, 7, 12, 17, 22, 27, 32, 36]);
    let no_ffn: Vec<usize> = w
        .layers
        .iter()
        .filter(|l| l.ffn.is_none())
        .map(|l| l.il)
        .collect();
    assert_eq!(no_ffn, vec![2, 6, 11, 16, 21, 26, 31, 35]);
    let dense: Vec<usize> = w
        .layers
        .iter()
        .filter(|l| matches!(l.ffn, Some(NanoFfn::Dense(_))))
        .map(|l| l.il)
        .collect();
    assert_eq!(dense, vec![0, 1, 38, 39]);
    assert_eq!(
        w.layers
            .iter()
            .filter(|l| matches!(l.ffn, Some(NanoFfn::Moe(_))))
            .count(),
        28
    );
    // every tensor referenced by the views exists and every file tensor is referenced
    let referenced = w.referenced_tensors();
    let file: std::collections::BTreeSet<String> =
        w.model.tensors().iter().map(|t| t.name.clone()).collect();
    let missing: Vec<_> = referenced.difference(&file).cloned().collect();
    assert!(missing.is_empty(), "referenced but absent: {missing:?}");
    let unused: Vec<_> = file.difference(&referenced).cloned().collect();
    assert!(unused.is_empty(), "in file but unused: {unused:?}");
    // spot-check the GDN/attention/MoE view shapes
    match &w.layers[3].mixer {
        NanoMixer::Attn(a) => {
            assert_eq!((a.q.rows, a.q.cols()), (4096, 3072));
            assert_eq!((a.k.rows, a.k.cols()), (256, 3072));
            assert_eq!((a.idx_proj.rows, a.idx_proj.cols()), (4, 3072));
        }
        _ => panic!("layer 3 is attention"),
    }
    match &w.layers[0].mixer {
        NanoMixer::Gdn(g) => {
            assert_eq!((g.q.rows, g.q.cols()), (3072, 3072));
            assert_eq!((g.k.rows, g.k.cols()), (9216, 3072));
            assert_eq!((g.v.rows, g.v.cols()), (4608, 3072));
        }
        _ => panic!("layer 0 is GDN"),
    }
    match &w.layers[4].ffn {
        Some(NanoFfn::Moe(m)) => {
            assert_eq!(m.up.n_expert, 512);
            assert_eq!(m.up.rows_per_expert, 4096);
            assert_eq!(m.down.rows_per_expert, 768);
        }
        _ => panic!("layer 4 is MoE"),
    }
}

#[test]
fn nano_mtp_open() {
    let Some(path) = mtp_path() else {
        eprintln!("skip: no NANO_MTP");
        return;
    };
    let (model, cfg, mtp) = NanoMtp::open(&path).expect("open MTP head");
    assert_eq!(cfg.n_layer, 40);
    assert_eq!(mtp.layer.il, 40);
    assert!(matches!(mtp.layer.mixer, NanoMixer::Attn(_)));
    assert!(matches!(mtp.layer.ffn, Some(NanoFfn::Moe(_))));
    assert_eq!((mtp.eh_proj.rows, mtp.eh_proj.cols()), (3072, 6144));
    assert!(model.tensor("blk.40.attn_q.weight").is_some());
    // the MTP file carries its own embedding and head
    assert!(model.tensor("token_embd.weight").is_some());
    assert!(model.tensor("output.weight").is_some());
    let _ = NanoConfig::from_gguf(&model).unwrap();
}
