//! Automatic RX 7900 XTX tuning preset.
//!
//! The optimized decode kernels and prefill prefetching are opt-in in the engine. For this
//! RX 7900 XTX engine the server turns the production suite on by default: an explicitly set
//! variable always keeps its value, and `AMD_ENGINE_XTX_PRESET=0` disables the whole preset.

/// Unset tuning variables the RX 7900 XTX preset sets.
const PRESET: [(&str, &str); 35] = [
    // Prefill prefetching; chunk and expert batch size are selected automatically at load.
    ("PF_EXP_AHEAD", "2"),
    ("PF_EXP_WAHEAD", "1"),
    ("PF_GEMM_AHEAD", "2"),
    // Serving and speculative decoding.
    ("AMD_ENGINE_SSE_FIRST_FLUSH", "1"),
    ("AMD_ENGINE_ADAPT_MTP", "1"),
    ("AMD_ENGINE_PLE_POPULATE", "1"),
    // Routed-expert IQ3/IQ2/Q4_K decode (SC117 fast rows kernels).
    ("AMD_ENGINE_MVR_IQ_FAST", "1"),
    ("AMD_ENGINE_MVR_IQ_FUSED_GU", "1"),
    ("AMD_ENGINE_MVR_IQ_DEDUP", "1"),
    ("AMD_ENGINE_MVR_IQ_OVERLAP_GU", "2"),
    ("AMD_ENGINE_MVR_Q4K_GU", "1"),
    ("MVR_IQ_RPG_2048", "16"),
    ("MVR_IQ_RPG_512", "64"),
    ("ATTN_SPARSE_AHEAD", "2"),
    // Dense mat-vec and narrow skeleton shapes.
    ("AMD_ENGINE_DENSE_VLPR", "1"),
    ("AMD_ENGINE_MV_DECODE_ONCE", "1"),
    ("AMD_ENGINE_MVD_Q6_K", "1"),
    ("MVD6_RPG", "64"),
    ("MVD6_RPG_1", "16"),
    ("AMD_ENGINE_MVD_Q4_K", "1"),
    ("AMD_ENGINE_MVD_IQ4_XS", "1"),
    ("AMD_ENGINE_MVD_Q5_K_4096", "1"),
    ("AMD_ENGINE_MVD_Q8_GU", "1"),
    ("MVD_Q8_GU_RPG", "8"),
    ("AMD_ENGINE_MVD_Q8_512", "1"),
    ("AMD_ENGINE_MVD_BF16", "1"),
    // GDN, MTP, and MoE kernels.
    ("AMD_ENGINE_GDN_FAST", "1"),
    ("AMD_ENGINE_MTP_EH_COLS", "1"),
    ("AMD_ENGINE_MOE_ROUTE_FAST", "1"),
    ("AMD_ENGINE_MOE_ROUTE_SG", "1"),
    ("AMD_ENGINE_MOE_COMBINE_FAST", "1"),
    // Hyper-connection fused kernels.
    ("AMD_ENGINE_HC_UP_Q8_FAST", "1"),
    ("HC_UP_PASSES", "2"),
    ("AMD_ENGINE_HC_DOWN_FAST", "1"),
    ("HC_DOWN_RPG", "4"),
];

fn enabled(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("1") | Some("on") => Ok(true),
        Some("0") | Some("off") => Ok(false),
        Some(v) => Err(format!(
            "AMD_ENGINE_XTX_PRESET = {v}: 0 (off), 1 (on) or unset (on)"
        )),
    }
}

/// Applies the RX 7900 XTX tuning preset for unset variables before the engine thread starts.
pub fn apply() -> Result<(), String> {
    let var = std::env::var("AMD_ENGINE_XTX_PRESET").ok();
    if !enabled(var.as_deref())? {
        return Ok(());
    }
    for (key, value) in PRESET {
        if std::env::var_os(key).is_none() {
            // SAFETY: called in main before spawning the engine worker or async runtime threads.
            unsafe { std::env::set_var(key, value) };
        }
    }
    eprintln!("mad-chonk-qwen4: RX 7900 XTX tuning preset active");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_switch() {
        assert_eq!(enabled(None), Ok(true));
        assert_eq!(enabled(Some("")), Ok(true));
        assert_eq!(enabled(Some("1")), Ok(true));
        assert_eq!(enabled(Some("0")), Ok(false));
        assert_eq!(enabled(Some("off")), Ok(false));
        assert!(enabled(Some("yes")).is_err());
    }

    #[test]
    fn preset_is_unique() {
        for (i, (key, _)) in PRESET.iter().enumerate() {
            assert!(PRESET[..i].iter().all(|(k, _)| k != key), "duplicate {key}");
        }
    }
}
