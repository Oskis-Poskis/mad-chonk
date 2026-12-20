//! The looped adapter (alesha-v3, T=3) on the CPU oracle: batch = token by token = chunked,
//! the loop changes the output against stock, and the run is deterministic. Skipped when the
//! model or the adapter GGUF (`LOOP_ADAPTER_GGUF`, else `~/models/Looped-Qwen4-35B-A3B/`) is absent.
use model::looped::LoopAdapter;
use reference::{Logits, Opts, Reference, State, Trace, dump};

#[test]
fn looped_batch_equals_incremental_and_chunked() {
    let mp = gguf::locate::model_path();
    if !mp.exists() {
        return eprintln!("model absent, skipped");
    }
    let ap = std::env::var("LOOP_ADAPTER_GGUF").unwrap_or_else(|_| {
        format!(
            "{}/models/Looped-Qwen4-35B-A3B/loop-adapter.gguf",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    if !std::path::Path::new(&ap).exists() {
        return eprintln!("adapter GGUF absent at {ap}, skipped");
    }
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    // contains an EOS (PLE window reset) in the middle
    let ids = tok.encode(
        "Rust ownership: every value has one owner. When the owner goes out of scope, the \
         value is dropped; borrowing lets code use a value without taking it.",
        true,
    );
    assert!(ids.len() >= 32, "{} tokens", ids.len());
    let v = w.cfg.vocab;
    let am = gguf::Model::open(&ap).unwrap();
    let la = LoopAdapter::load(&am, 3, w.cfg.n_layer).unwrap();
    let r = Reference::with_loop(&w, Opts::default(), la);
    let r0 = Reference::new(&w, Opts::default());
    let run = |r: &Reference<'_>, chunk: usize| -> (Vec<f32>, Vec<f32>) {
        let mut st = State::new(&w);
        let mut logits = Vec::new();
        let mut h = Vec::new();
        for c in ids.chunks(chunk) {
            let o = r.forward(&mut st, c, Logits::All, &mut Trace::off());
            logits.extend(o.logits);
            h.extend(o.h_nextn);
        }
        (logits, h)
    };
    let (base, base_h) = run(&r, ids.len());
    assert_eq!(base.len(), ids.len() * v);
    for chunk in [1, 3, 16] {
        let (l, h) = run(&r, chunk);
        let dh = dump::diff(&h, &base_h);
        eprintln!("looped chunk {chunk:2}: h_nextn rel_l2 {:.1e}", dh.rel_l2);
        assert!(l == base && h == base_h, "chunk {chunk} not bit-identical");
    }
    // the loop must actually change the output
    let (stock, stock_h) = run(&r0, ids.len());
    assert!(stock_h != base_h, "T=3 did not change the residual");
    let dl = dump::kl_logits(&stock[..v], &base[..v]);
    eprintln!("stock vs T=3 first-token KL {dl:.3}");
    // deterministic
    let (again, again_h) = run(&r, ids.len());
    assert!(again == base && again_h == base_h, "not deterministic");
}
