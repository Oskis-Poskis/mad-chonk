//! Hyperparameters of the mmproj file. Like `model::Config` this refuses anything but the expected tower.

use super::*;
use gguf::Model;

/// Which vision tower an mmproj carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Qwen3-VL (Qwen4-35B-A3B).
    Qwen3Vl,
    /// Pixtral (Mistral 5 Nano): RMSNorm, separate q/k/v, gated SiLU, patch merger, `[IMG_BREAK]` rows.
    Pixtral,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub arch: Arch,
    pub patch: usize,    // 16 (Qwen) / 14 (Pixtral)
    pub merge: usize,    // 2: 2 × 2 patches per embedding
    pub width: usize,    // 1152 / 2048
    pub ff: usize,       // 4304 / 6144
    pub layers: usize,   // 27 / 30
    pub heads: usize,    // 16 / 16
    pub head_dim: usize, // 72 / 128
    pub proj: usize,     // 2048 (Qwen) / 3072 (Pixtral) = n_embd of the language model
    pub pos_side: usize, // 48: the learned position table is 48 × 48 (0: none)
    pub eps: f32,        // 1e-6 / 1e-5
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// RoPE base for the Pixtral 2-D tower (10000).
    pub rope_theta: f32,
    /// Longest resized image edge for the Pixtral preprocessor (1540); 0 for Qwen.
    pub longest_edge: usize,
}

/// Limits of the token count per image (llama.cpp `set_limit_image_tokens(8, 4096)`).
pub const MIN_TOKENS: u32 = 8;
pub const MAX_TOKENS: u32 = 4096;

/// Pixtral limits: `set_limit_image_tokens(0, 55²)` capped by `set_default_max_patches()` to
/// 46·46·4 / 4 = 2116 merged embeddings (1,658,944 pixels).
pub const PIXTRAL_MIN_TOKENS: u32 = 0;
pub const PIXTRAL_MAX_TOKENS: u32 = 2116;
pub const PIXTRAL_MAX_PIXELS: u64 = PIXTRAL_MAX_TOKENS as u64 * 28 * 28;

fn floats3(m: &Model, k: &str) -> Result<[f32; 3]> {
    let a = m
        .kv(k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("missing array {k}")))?;
    let v: Vec<f32> = a
        .iter()
        .filter_map(|v| v.as_f64())
        .map(|v| v as f32)
        .collect();
    v.try_into()
        .map_err(|_| Error(format!("{k}: expected 3 floats")))
}

impl Config {
    pub fn from_gguf(m: &Model) -> Result<Config> {
        let arch = m.kv_str("general.architecture")?;
        let proj_ty = m.kv_str("clip.projector_type")?;
        if arch != "clip" {
            return Err(Error(format!("unsupported mmproj: architecture {arch}")));
        }
        match proj_ty {
            "qwen3vl_merger" => Self::qwen_from_gguf(m),
            "pixtral" => Self::pixtral_from_gguf(m),
            _ => Err(Error(format!(
                "unsupported mmproj: architecture {arch}, projector {proj_ty}"
            ))),
        }
    }

    fn qwen_from_gguf(m: &Model) -> Result<Config> {
        let u = |k: &str| -> Result<usize> { Ok(m.kv_u64(k)? as usize) };
        let width = u("clip.vision.embedding_length")?;
        let heads = u("clip.vision.attention.head_count")?;
        let pos = m
            .tensor("v.position_embd.weight")
            .ok_or_else(|| Error("missing v.position_embd.weight".into()))?;
        let c = Config {
            arch: Arch::Qwen3Vl,
            patch: u("clip.vision.patch_size")?,
            merge: u("clip.vision.spatial_merge_size")?,
            width,
            ff: u("clip.vision.feed_forward_length")?,
            layers: u("clip.vision.block_count")?,
            heads,
            head_dim: width / heads,
            proj: u("clip.vision.projection_dim")?,
            pos_side: (pos.n_rows() as f64).sqrt() as usize,
            eps: m.kv_f64("clip.vision.attention.layer_norm_epsilon")? as f32,
            mean: floats3(m, "clip.vision.image_mean")?,
            std: floats3(m, "clip.vision.image_std")?,
            rope_theta: 0.0,
            longest_edge: 0,
        };
        let gelu = m.kv("clip.use_gelu").and_then(|v| v.as_bool()) == Some(true);
        let deepstack = m
            .kv("clip.vision.is_deepstack_layers")
            .and_then(|v| v.as_array())
            .is_some_and(|a| a.iter().any(|v| v.as_bool() == Some(true)));
        let extra = ["v.pre_ln.weight", "v.class_embd", "v.blk.0.attn_q.weight"]
            .iter()
            .any(|n| m.tensor(n).is_some());
        let shape = (
            c.patch, c.merge, c.width, c.ff, c.layers, c.heads, c.proj, c.pos_side,
        );
        if shape != (16, 2, 1152, 4304, 27, 16, 2048, 48) || !gelu || deepstack || extra {
            return Err(Error(format!(
                "not the Qwen4-35B-A3B vision tower: {c:?}, gelu {gelu}, deepstack {deepstack}"
            )));
        }
        Ok(c)
    }

    fn pixtral_from_gguf(m: &Model) -> Result<Config> {
        let u = |k: &str| -> Result<usize> { Ok(m.kv_u64(k)? as usize) };
        let width = u("clip.vision.embedding_length")?;
        let heads = u("clip.vision.attention.head_count")?;
        let longest_edge = m
            .kv("clip.vision.preproc_image_size")
            .and_then(|v| v.as_u64())
            .or_else(|| m.kv("clip.vision.image_size").and_then(|v| v.as_u64()))
            .ok_or_else(|| Error("missing clip.vision.preproc_image_size".into()))?
            as usize;
        let c = Config {
            arch: Arch::Pixtral,
            patch: u("clip.vision.patch_size")?,
            merge: u("clip.vision.spatial_merge_size")?,
            width,
            ff: u("clip.vision.feed_forward_length")?,
            layers: u("clip.vision.block_count")?,
            heads,
            head_dim: width / heads,
            proj: u("clip.vision.projection_dim")?,
            pos_side: 0,
            eps: m.kv_f64("clip.vision.attention.layer_norm_epsilon")? as f32,
            mean: floats3(m, "clip.vision.image_mean")?,
            std: floats3(m, "clip.vision.image_std")?,
            rope_theta: m
                .kv("clip.rope.freq_base")
                .and_then(|v| v.as_f64())
                .unwrap_or(10000.0) as f32,
            longest_edge,
        };
        let shape = (c.patch, c.merge, c.width, c.ff, c.layers, c.heads, c.proj);
        let silu = m.kv("clip.use_silu").and_then(|v| v.as_bool()) == Some(true);
        let required = [
            "v.patch_embd.weight",
            "v.pre_ln.weight",
            "mm.input_norm.weight",
            "mm.patch_merger.weight",
            "mm.1.weight",
            "mm.2.weight",
            "v.token_embd.img_break",
        ];
        let missing = required.iter().any(|n| m.tensor(n).is_none());
        let extra = [
            "v.position_embd.weight",
            "v.post_ln.weight",
            "v.patch_embd.bias",
        ]
        .iter()
        .any(|n| m.tensor(n).is_some());
        if shape != (14, 2, 2048, 6144, 30, 16, 3072)
            || !silu
            || longest_edge != 1540
            || missing
            || extra
        {
            return Err(Error(format!(
                "not the Nano Pixtral vision tower: {c:?}, silu {silu}, missing {missing}, extra {extra}"
            )));
        }
        Ok(c)
    }

    /// Pixels per embedding side: 32 (Qwen) / 28 (Pixtral).
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    /// Whether this tower is Pixtral (patch merger, `[IMG_BREAK]` rows, sequential positions).
    pub fn is_pixtral(&self) -> bool {
        self.arch == Arch::Pixtral
    }

    /// Embedding rows one image contributes (including the `[IMG_BREAK]` rows of Pixtral).
    pub fn image_rows(&self, g: Grid) -> u32 {
        if self.is_pixtral() {
            g.tokens() + g.ny - 1
        } else {
            g.tokens()
        }
    }

    pub fn default_min_tokens(&self) -> u32 {
        if self.is_pixtral() {
            PIXTRAL_MIN_TOKENS
        } else {
            MIN_TOKENS
        }
    }

    pub fn default_max_tokens(&self) -> u32 {
        if self.is_pixtral() {
            PIXTRAL_MAX_TOKENS
        } else {
            MAX_TOKENS
        }
    }
}
