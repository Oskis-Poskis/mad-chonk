//! The alesha-v3 loop math against the numpy golden (`tools/loop/golden_entry.py`):
//! entry(p) for p = 1, 2 and the mixers of layers 15 and 19, on the synthetic inputs
//! anchor[i] = sin(i), mprev[i] = cos(2i) over hc*D = 8192.
//!
//! The golden was computed in f64 from the real checkpoint weights; the Rust path is f32,
//! so the comparison tolerance is 1e-3. Skipped when the adapter GGUF is not present.

use model::looped::LoopAdapter;

const GOLDEN: &[(&str, [f64; 8])] = &[
    (
        "entry_p1",
        [
            0.021887, 0.873625, 0.935503, 0.126533, -0.767531, -0.957939, -0.302149, 0.654739,
        ],
    ),
    (
        "entry_p2",
        [
            0.023171, 0.874132, 0.935807, 0.126390, -0.767957, -0.955743, -0.302938, 0.654718,
        ],
    ),
    (
        "mix_L15_p1",
        [
            0.000113, 0.843715, 0.910066, 0.140933, -0.758838, -0.959003, -0.279492, 0.658786,
        ],
    ),
    (
        "mix_L15_p2",
        [
            -0.000096, 0.844622, 0.911093, 0.140845, -0.758994, -0.960190, -0.279361, 0.660800,
        ],
    ),
    (
        "mix_L19_p1",
        [
            -0.000021, 0.841175, 0.912057, 0.141243, -0.757525, -0.958926, -0.278456, 0.658494,
        ],
    ),
    (
        "mix_L19_p2",
        [
            -0.000076, 0.840991, 0.912994, 0.141510, -0.757348, -0.959839, -0.279557, 0.658742,
        ],
    ),
];

fn adapter() -> Option<LoopAdapter> {
    let path = std::env::var("LOOP_ADAPTER_GGUF").unwrap_or_else(|_| {
        format!(
            "{}/models/Looped-Qwen4-35B-A3B/loop-adapter.gguf",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping: no adapter GGUF at {path}");
        return None;
    }
    let m = gguf::Model::open(&path).expect("open the adapter GGUF");
    Some(LoopAdapter::load(&m, 3, 40).expect("load the adapter"))
}

#[test]
fn entry_and_mixers_match_the_golden() {
    let Some(a) = adapter() else {
        return;
    };
    assert_eq!(a.passes, 3);
    assert_eq!((a.core_start, a.core_end), (12, 28));
    assert_eq!(a.mixer_layers, vec![15, 19, 23, 27]);
    assert!(a.s_hat_rms && a.delta_rms);

    let hd = a.hd();
    let anchor: Vec<f32> = (0..hd).map(|i| (i as f64).sin() as f32).collect();
    let mprev: Vec<f32> = (0..hd).map(|i| (2.0 * i as f64).cos() as f32).collect();

    let mut h = anchor.clone();
    let mut got: Vec<(&str, [f64; 8])> = Vec::new();
    for p in 1..3 {
        a.entry(p, &anchor, &mprev, &mut h);
        got.push((
            match p {
                1 => "entry_p1",
                _ => "entry_p2",
            },
            h[..8]
                .iter()
                .map(|&v| v as f64)
                .collect::<Vec<f64>>()
                .try_into()
                .unwrap(),
        ));
    }
    for l in [15usize, 19] {
        let m = a.mixer(l).expect("mixer present");
        for p in 1..3 {
            h.copy_from_slice(&anchor);
            a.mix(m, p, &mprev, &mut h);
            got.push((
                match (l, p) {
                    (15, 1) => "mix_L15_p1",
                    (15, 2) => "mix_L15_p2",
                    (19, 1) => "mix_L19_p1",
                    _ => "mix_L19_p2",
                },
                h[..8]
                    .iter()
                    .map(|&v| v as f64)
                    .collect::<Vec<f64>>()
                    .try_into()
                    .unwrap(),
            ));
        }
    }

    for (name, expected) in GOLDEN {
        let (_, g) = got.iter().find(|(n, _)| n == name).expect("computed");
        for i in 0..8 {
            let diff = (g[i] - expected[i]).abs();
            assert!(
                diff < 1e-3,
                "{name} at {i}: got {} golden {} (diff {diff})",
                g[i],
                expected[i]
            );
        }
    }
}
