//! Nano (tekken-num3) token ids must equal the nano-tok oracle (llama.cpp master, CPU build) on a
//! hard corpus. Skipped unless `NANO_MODEL` (the trunk GGUF) and `NANO_TOK` (the nano-tok binary)
//! are set; nano-tok calls `llama_tokenize(vocab, text, add_special=true, parse_special=true)`, so
//! the comparison uses `encode(text, true)` (BOS prepended, specials parsed).
use std::process::Command;

fn oracle(bin: &str, model: &str, text: &str) -> Vec<u32> {
    let out = Command::new(bin)
        .arg(model)
        .arg(text)
        .output()
        .unwrap_or_else(|e| panic!("run {bin}: {e}"));
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().last().unwrap_or("");
    if line.trim().is_empty() {
        panic!("no ids for {text:?}: {s}");
    }
    line.split(',').map(|x| x.trim().parse().unwrap()).collect()
}

fn corpus() -> Vec<String> {
    vec![
        "Hello world".into(),
        "Hello, world!".into(),
        "  spaces  ".into(),
        "1234567".into(),
        "12 123 1234 12345 123456".into(),
        "don't can't I'll".into(),
        "héllo wörld".into(),
        "ABc ABcD ABC".into(),
        "a/b".into(),
        "foo-bar_baz".into(),
        "line1\nline2".into(),
        "It's 2026!".into(),
        "hello   world".into(),
        "test123abc".into(),
        "1234567890123456".into(),
        // more edge cases
        "".into(),
        " ".into(),
        "  ".into(),
        "\t\ttabs\t\t".into(),
        "\r\n".into(),
        "a\n\nb".into(),
        "!!!...".into(),
        "1234567890".into(),
        "1 2 3 4 5 6 7 8 9 0".into(),
        "x".into(),
        "The quick brown fox jumps over the lazy dog".into(),
        "Möchten Sie einen Kaffee?".into(),
        "日本語のテキストです".into(),
        "Ünïcödé tést".into(),
        "_123".into(),
        "a-b-c".into(),
        "123.456.789".into(),
        "foo/bar baz".into(),
        "end...".into(),
        "e".repeat(50),
        "1".repeat(31),
        "aBcDeF gHiJkL".into(),
        "   leading and trailing   ".into(),
        "multi\nline\ntext 123".into(),
        "¿Qué? ¡Sí!".into(),
        "α β γ δ".into(),
        "Ω@mega".into(),
        "C++ Rust".into(),
        "x_y z".into(),
        "3.14159".into(),
        "a\tb".into(),
    ]
}

#[test]
fn ids_match_nano_tok() {
    let Ok(model) = std::env::var("NANO_MODEL") else {
        eprintln!("skip: set NANO_MODEL");
        return;
    };
    let Ok(bin) = std::env::var("NANO_TOK") else {
        eprintln!("skip: set NANO_TOK");
        return;
    };
    let m = gguf::Model::open(&model).expect("open Nano GGUF");
    let tok = tokenizer::Tokenizer::from_gguf(&m).expect("tokenizer");
    assert_eq!(tok.pre, tokenizer::Pre::TekkenNum3);
    assert_eq!(tok.bos, Some(1));
    let mut bad = 0;
    for text in corpus() {
        let want = oracle(&bin, &model, &text);
        let got = tok.encode(&text, true);
        if got != want {
            bad += 1;
            eprintln!("MISMATCH {text:?}\n  oracle {want:?}\n  ours   {got:?}");
        }
    }
    assert_eq!(bad, 0, "{bad} mismatches");
}
