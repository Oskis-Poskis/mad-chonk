//! Rows-walking dense kernel selection for the Nano/Gemma matrix shapes (`Shapes::dense_rows_kernel`).

use super::{DenseRows, Shapes};
use gguf::GgmlType;
use gpu::kernels;

impl Shapes {
    /// The rows-walking kernel for a dense shape with 1..=4 real columns (TODO K2): the GDN projection
    /// `attn_qkv_gate`, the only Q5_K matrix with K = 2048 that is multiplied, and the Q8_0 matrices with
    /// K = 4096, `ssm_out` and `attn_output`.
    pub fn dense_rows_kernel(&self, ty: GgmlType, k: u64, rows: u32) -> Option<DenseRows> {
        match (ty, k) {
            (GgmlType::Q5_K, 2048) if rows >= 64 && self.mvd_q5_k => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q5_k",
                spv: kernels::MVD_Q5_K,
                rpg: self.mvd_rpg,
                wg: 0,
                wave: self.mvd_wave[0].unwrap_or(self.wave),
            }),
            (GgmlType::Q5_K, 4096) if rows >= 64 && self.mvd_q5_k_4096 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q5_k",
                spv: kernels::MVD_Q5_K,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::Q5_K, 3072) if rows >= 64 && self.mvd_q5_k_3072 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q5_k_96",
                spv: kernels::MVD_Q5_K_96,
                rpg: 4,
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::Q8_0, 4096) if rows >= 64 && self.mvd_q8_0 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q8_0",
                spv: kernels::MVD_Q8_0,
                rpg: self.mvd8.0,
                wg: self.mvd8.1,
                wave: self.mvd_wave[1].unwrap_or(self.wave),
            }),
            (GgmlType::Q8_0, 512) if rows >= 64 && self.mvd_q8_512 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q8_0_512",
                spv: kernels::MVD_Q8_0_512,
                rpg: 26, // 79 WGs + 4 moe_route WGs = 83 <= 84 CUs (1 wave!)
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 3072) if rows >= 64 && self.mvd_q4_k_3072 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q4_k_96",
                spv: kernels::MVD_Q4_K_96,
                rpg: 8,
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::Q6_K, 2048) if rows >= 64 && self.mvd_q6_k.0 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q6_k",
                spv: kernels::MVD_Q6_K,
                rpg: self
                    .mvd6_rpg
                    .min(rows.div_ceil(84).next_multiple_of(4).max(4)),
                wg: 64,
                wave: self.wave,
            }),
            (GgmlType::Q6_K, 4096) if rows >= 64 && self.mvd_q6_k.1 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q6_k",
                spv: kernels::MVD_Q6_K,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::Q6_K, 6144) if rows >= 64 && self.mvd_q6_k.1 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q6_k_wide",
                spv: kernels::MVD_Q6_K_WIDE,
                rpg: 16,
                wg: 192,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 2048) if rows >= 64 && self.mvd_q4_k.0 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q4_k",
                spv: kernels::MVD_Q4_K,
                rpg: if rows == 6144 {
                    // 6144 / 76 = 81 WGs <= 84 CUs: fits gate + up in 2.0 exact waves (zero tail wave).
                    76
                } else {
                    (if rows <= 8192 {
                        self.mvd_d2048_8k_rpg.unwrap_or(self.mvd_d2048_rpg)
                    } else {
                        self.mvd_d2048_rpg
                    })
                    .min(rows.div_ceil(84).next_multiple_of(4).max(4))
                },
                wg: 64,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 4096) if rows >= 64 && self.mvd_q4_k.1 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q4_k",
                spv: kernels::MVD_Q4_K,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 6144) if rows >= 64 && self.mvd_q4_k.1 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q4_k_wide",
                spv: kernels::MVD_Q4_K_WIDE,
                rpg: 16,
                wg: 192,
                wave: self.wave,
            }),
            (GgmlType::Q4_K, 10240) if rows >= 64 && self.mvd_q4_k.1 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_q4_k_wide",
                spv: kernels::MVD_Q4_K_WIDE,
                rpg: 16,
                wg: 320,
                wave: self.wave,
            }),
            (GgmlType::IQ4_XS, 2048) if rows >= 64 && self.mvd_iq4_xs.0 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_iq4_xs",
                spv: kernels::MVD_IQ4_XS,
                rpg: if rows <= 8192 {
                    self.mvd_d2048_8k_rpg.unwrap_or(self.mvd_d2048_rpg)
                } else {
                    self.mvd_d2048_rpg
                },
                wg: 64,
                wave: self.wave,
            }),
            (GgmlType::IQ4_XS, 3072) if rows >= 64 && self.mvd_iq4_xs_3072 => Some(DenseRows {
                name: "mvd_iq4_xs_96",
                spv: kernels::MVD_IQ4_XS_96,
                rpg: self.mvd_iq4_rpg_3072.min(64),
                wg: 0,
                wave: self.wave,
                max_cols: 1,
            }),
            (GgmlType::IQ3_S, 3072) if rows >= 64 && self.mvd_iq_fast_3072 => Some(DenseRows {
                max_cols: 1,
                name: "mvd_iq3_s_3072_fast",
                spv: kernels::MVD_IQ3_S_3072_FAST,
                rpg: self.mvd_iq_rpg_3072.min(64),
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::IQ3_XXS, 3072) if rows >= 64 && self.mvd_iq_fast_3072 => Some(DenseRows {
                max_cols: 1,
                name: "mvd_iq3_xxs_3072_fast",
                spv: kernels::MVD_IQ3_XXS_3072_FAST,
                rpg: self.mvd_iq_rpg_3072.min(64),
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::IQ2_S, 3072) if rows >= 64 && self.mvd_iq_fast_3072 => Some(DenseRows {
                max_cols: 1,
                name: "mvd_iq2_s_3072_fast",
                spv: kernels::MVD_IQ2_S_3072_FAST,
                rpg: self.mvd_iq_rpg_3072.min(64),
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::IQ2_XS, 3072) if rows >= 64 && self.mvd_iq_fast_3072 => Some(DenseRows {
                max_cols: 1,
                name: "mvd_iq2_xs_3072_fast",
                spv: kernels::MVD_IQ2_XS_3072_FAST,
                rpg: self.mvd_iq_rpg_3072.min(64),
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::IQ2_XXS, 3072) if rows >= 64 && self.mvd_iq_fast_3072 => Some(DenseRows {
                max_cols: 1,
                name: "mvd_iq2_xxs_3072_fast",
                spv: kernels::MVD_IQ2_XXS_3072_FAST,
                rpg: self.mvd_iq_rpg_3072.min(64),
                wg: 0,
                wave: self.wave,
            }),
            (GgmlType::IQ4_XS, 4096) if rows >= 64 && self.mvd_iq4_xs.1 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_iq4_xs",
                spv: kernels::MVD_IQ4_XS,
                rpg: self.mvd_d4096_rpg.min(64),
                wg: 128,
                wave: self.wave,
            }),
            (GgmlType::BF16, 2048) if rows >= 64 && self.mvd_bf16 => Some(DenseRows {
                max_cols: 12,
                name: "mvd_bf16",
                spv: kernels::MVD_BF16,
                rpg: if rows <= 256 { 4 } else { 8 },
                wg: 0,
                wave: self.wave,
            }),
            _ => None,
        }
    }
}
