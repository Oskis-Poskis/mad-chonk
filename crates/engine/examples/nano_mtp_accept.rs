//! Diagnostic: greedy trunk generation on the five Nano prompts, then teacher-forced MTP draft
//! acceptance, confidence/margin bins and per-step timing against the full head or the draft-head
//! shortlist.
//!
//! Env: `NANO_MODEL`, `NANO_MTP`, `NANO_GEN` (96), `NANO_HL` (16), `NANO_CTX` (4096),
//! `NANO_RESERVE_GIB` (4.0), `NANO_ONLY` (prompt name), `NANO_SHORTLIST` (set = use the embedded
//! `nano_draft_vocab` list), `NANO_RING` (8192), `NANO_SKIP_HEAD` (set = `load_mtp(skip_output)`
//! and `set_shortlist_host`), `NANO_MTP_HOST_EXPERTS` (set = host block-40 routed experts),
//! `NANO_SKIP_HIDDEN`, `NANO_SKIP_MTP`.

use engine::nano::{E, NANO_VOCAB, NanoDecoder, NanoMtpDecoder, load_mtp, load_weights};
use engine::sample::SampleParams;
use gpu::Gpu;
use model::nano::{NanoMtp, NanoWeights};

fn argmax(v: &[f32]) -> (usize, f32) {
    let mut m = 0usize;
    let mut mv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > mv {
            mv = x;
            m = i;
        }
    }
    (m, mv)
}

fn top1_prob(logits: &[f32], max: f32) -> f32 {
    let mut s = 0f64;
    for &v in logits {
        s += ((v - max) as f64).exp();
    }
    (1.0 / s) as f32
}

fn main() {
    let mp = std::env::var_os("NANO_MODEL").expect("NANO_MODEL");
    let mtp_path = std::env::var_os("NANO_MTP").expect("NANO_MTP");
    let n_gen: usize = std::env::var("NANO_GEN").map_or(128, |s| s.parse().unwrap());
    let w = NanoWeights::open(&mp).expect("open Nano");
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).expect("tokenizer");
    let tpl = template::ChatTemplate::from_gguf(&w.model).expect("template");
    let (mmd, mcfg, _mtp) = NanoMtp::open(&mtp_path).expect("open MTP");
    let prompts: Vec<(String, String)> = vec![
        ("sea".into(), "Write a short paragraph about the sea.".into()),
        ("count".into(), "Count from 1 to 50, separated by commas:".into()),
        ("copy".into(), "Repeat the following sentence exactly three times: The rain in Spain falls mainly on the plain.".into()),
        ("code".into(), "Write a Python function fib(n) that returns the nth Fibonacci number:\n```python\n".into()),
        ("facts".into(), "Explain in three concise sentences why the sky is blue.".into()),
    ];
    let g = Gpu::new().unwrap();
    let reserve: u64 = (std::env::var("NANO_RESERVE_GIB")
        .map_or(4.0, |s| s.parse::<f64>().unwrap())
        * (1u64 << 30) as f64) as u64;
    let hl: usize = std::env::var("NANO_HL").map_or(16, |s| s.parse().unwrap());
    let ctx: u32 = std::env::var("NANO_CTX").map_or(4096, |s| s.parse().unwrap());
    eprintln!(
        "[stage] loading trunk hl={hl} reserve={:.2}GiB ctx={ctx}",
        reserve as f64 / (1u64 << 30) as f64
    );
    let (dw, report) = load_weights(&g, &w.model, &w.cfg, reserve, hl, ctx).unwrap();
    eprintln!("[stage] trunk loaded");
    println!(
        "trunk: {:.2} GiB device, {:.2} GiB host, {:.1} s",
        gpu::gib(report.device_bytes),
        gpu::gib(report.host_bytes),
        report.upload_s
    );
    let skip_head = std::env::var_os("NANO_SKIP_HEAD").is_some();
    let mtp_host = std::env::var_os("NANO_MTP_HOST_EXPERTS").is_some();
    let (mdw, mreport) = load_mtp(&g, &mmd, skip_head, mtp_host, 128 << 20).expect("load MTP");
    eprintln!("[stage] mtp loaded");
    println!(
        "mtp: {:.2} GiB device, {:.2} GiB bar, {:.1} s",
        gpu::gib(mreport.device_bytes),
        gpu::gib(mreport.bar_bytes),
        mreport.upload_s
    );
    let mut dec = NanoDecoder::new(&g, &dw, &w.cfg, ctx, false).unwrap();
    eprintln!("[stage] decoders created");
    let mut mdec = NanoMtpDecoder::new(&g, &mdw, ctx, mcfg.rms_eps).unwrap();
    let shortlist_on = std::env::var_os("NANO_SHORTLIST").is_some();
    if shortlist_on {
        let ids = engine::nano::nano_draft_vocab();
        let ring: u32 = std::env::var("NANO_RING").map_or(8192, |s| s.parse().unwrap());
        if skip_head {
            mdec.set_shortlist_host(&mmd, &ids, ring).unwrap();
        } else {
            mdec.set_shortlist(&ids, ring).unwrap();
        }
        let (cap, n_static) = mdec.shortlist().unwrap();
        println!("shortlist: cap={cap}, static={n_static}, ring={ring}");
    }
    if let Ok(b) = g.budget(gpu::Heap::Device) {
        eprintln!(
            "[mem] device free {:.3} GiB budget {:.3} GiB usage {:.3} GiB",
            gpu::gib(b.free()),
            gpu::gib(b.budget),
            gpu::gib(b.usage)
        );
    }
    let emb_view = model::View::whole(mmd.tensor("token_embd.weight").expect("mtp token_embd"));
    let emb = |t: u32| w.token_embd.dequant_rows(&w.model, t as u64, 1);

    let mut all: Vec<(f32, bool, f32, String)> = Vec::new();
    let only = std::env::var("NANO_ONLY").ok();
    for (name, text) in &prompts {
        if let Some(o) = &only
            && o != name
        {
            continue;
        }
        let msgs = serde_json::json!([{"role": "user", "content": text}]);
        let prompt = tpl
            .render_with(&template::normalize_messages(&msgs), None, None, true, None)
            .unwrap();
        let ids = tok.encode_ex(&prompt, true, false);
        let np = ids.len();
        if name == "sea" {
            println!("PROMPT[{}]: {}", np, prompt.replace('\n', "\\n"));
            println!("IDS: {:?}", &ids[..np.min(30)]);
            println!(
                "DECODED: {}",
                String::from_utf8_lossy(&tok.decode(&ids)).replace('\n', "\\n")
            );
        }
        dec.reset().unwrap();
        mdec.reset();
        if shortlist_on {
            mdec.shortlist_clear_ring();
        }
        // Trunk greedy generation token by token, collecting the hidden row after each position.
        let mut seq = ids.clone();
        let mut hidden: Vec<Vec<f32>> = Vec::new();
        eprintln!("[stage] prompt {name} np={np} seq_len={}", seq.len());
        for t in 0..np + n_gen - 1 {
            if t % 8 == 0 {
                eprintln!("[trunk] t={t}");
            }
            let e = emb(seq[t]);
            let (o, _) = dec
                .step(seq[t], t as u32, &e, &SampleParams::greedy())
                .unwrap();
            let hrow = if std::env::var_os("NANO_SKIP_HIDDEN").is_some() {
                vec![0f32; E as usize]
            } else {
                dec.read_hidden().unwrap()
            };
            hidden.push(hrow);
            if t >= np - 1 && seq.len() < np + n_gen {
                seq.push(o.token);
            }
            if t + 1 >= np + n_gen - 1 {
                break;
            }
        }
        if std::env::var_os("NANO_SKIP_MTP").is_some() {
            let decoded = tok.decode(&seq[np..seq.len().min(np + 48)]);
            println!(
                "{name}: sample(no mtp): {}",
                String::from_utf8_lossy(&decoded).replace('\n', "\\n")
            );
            continue;
        }
        eprintln!("[stage] trunk done, mtp start");
        // MTP teacher-forced over the sequence: mdec at position t predicts token t+1 from
        // emb(seq[t]) and hidden[t-1].
        let mut same = 0usize;
        let mut n_gen_pos = 0usize;
        let mut p_acc = [0usize; 5]; // <0.3, .3-.5, .5-.7, .7-.9, >=.9
        let mut p_tot = [0usize; 5];
        let mut margin_acc = [0usize; 4]; // <1, 1-3, 3-6, >=6
        let mut margin_tot = [0usize; 4];
        let mut shortlist_miss = 0usize;
        let mtp_t0 = std::time::Instant::now();
        let mut mtp_steps = 0usize;
        let mut step_s = 0.0f64;
        for t in 0..seq.len() - 1 {
            let e = emb_view.dequant_rows(&mmd, seq[t] as u64, 1);
            let h = if t == 0 {
                vec![0f32; E as usize]
            } else {
                hidden[t - 1].clone()
            };
            if t % 8 == 0 {
                eprintln!("[mtp] t={t}");
            }
            if shortlist_on {
                mdec.shortlist_add(seq[t]);
                if t + 1 >= np && mdec.in_shortlist(seq[t + 1]) == Some(false) {
                    shortlist_miss += 1;
                }
            }
            let s0 = std::time::Instant::now();
            let (sample, _) = mdec.step(&e, &h, &SampleParams::greedy()).unwrap();
            step_s += s0.elapsed().as_secs_f64();
            mtp_steps += 1;
            let rows = mdec.shortlist().map_or(NANO_VOCAB, |(cap, _)| cap);
            let logits = mdec.logits()[..rows as usize].to_vec();
            let (slot, max) = argmax(&logits);
            let p = top1_prob(&logits, max);
            let pred = sample.token as usize;
            let target = seq[t + 1] as usize;
            // top-2 margin
            let mut second = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if i != slot && v > second {
                    second = v;
                }
            }
            let margin = max - second;
            let ok = pred == target;
            if t + 1 >= np {
                n_gen_pos += 1;
                if ok {
                    same += 1;
                }
                let pb = if p < 0.3 {
                    0
                } else if p < 0.5 {
                    1
                } else if p < 0.7 {
                    2
                } else if p < 0.9 {
                    3
                } else {
                    4
                };
                p_tot[pb] += 1;
                if ok {
                    p_acc[pb] += 1;
                }
                let mb = if margin < 1.0 {
                    0
                } else if margin < 3.0 {
                    1
                } else if margin < 6.0 {
                    2
                } else {
                    3
                };
                margin_tot[mb] += 1;
                if ok {
                    margin_acc[mb] += 1;
                }
                all.push((p, ok, margin, name.clone()));
            } else if t == 0 {
                // skip t=0 prediction (needs h[-1]); mdec cache now has position 0
            }
        }
        let mtp_ms = mtp_t0.elapsed().as_secs_f64() * 1000.0 / mtp_steps.max(1) as f64;
        let step_ms = step_s * 1000.0 / mtp_steps.max(1) as f64;
        println!(
            "{name}: prompt {} tok, gen {} tok, top1 match {}/{} = {:.1}%, step {:.2} ms, loop {:.2} ms, shortlist misses {}",
            np,
            n_gen,
            same,
            n_gen_pos,
            100.0 * same as f64 / n_gen_pos as f64,
            step_ms,
            mtp_ms,
            shortlist_miss
        );
        println!(
            "  p bins: <0.3 {}/{}, 0.3-0.5 {}/{}, 0.5-0.7 {}/{}, 0.7-0.9 {}/{}, >=0.9 {}/{}",
            p_acc[0],
            p_tot[0],
            p_acc[1],
            p_tot[1],
            p_acc[2],
            p_tot[2],
            p_acc[3],
            p_tot[3],
            p_acc[4],
            p_tot[4]
        );
        println!(
            "  margin bins: <1 {}/{}, 1-3 {}/{}, 3-6 {}/{}, >=6 {}/{}",
            margin_acc[0],
            margin_tot[0],
            margin_acc[1],
            margin_tot[1],
            margin_acc[2],
            margin_tot[2],
            margin_acc[3],
            margin_tot[3]
        );
        let decoded = tok.decode(&seq[np..seq.len().min(np + 48)]);
        println!(
            "  sample: {}",
            String::from_utf8_lossy(&decoded).replace('\n', "\\n")
        );
    }
    println!("overall pairs {}", all.len());
    for thr in [0.3f32, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95] {
        let sel: Vec<_> = all.iter().filter(|x| x.0 >= thr).collect();
        let acc = sel.iter().filter(|x| x.1).count();
        println!(
            "p>={thr:.2}: n={} frac={:.2} acc={:.1}%",
            sel.len(),
            sel.len() as f64 / all.len() as f64,
            100.0 * acc as f64 / sel.len().max(1) as f64
        );
    }
    mdw.free(&g);
    dw.free(&g);
}
