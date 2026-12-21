//! Nano attention KV-cache format and on-device layout. The indexer key cache is always f16; only
//! the K and V planes switch between f16 (512 B per 256-wide row) and Q8_0 (272 B: 8 f16 block
//! scales followed by 256 signed bytes).

use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NanoKv {
    F16,
    #[default]
    Q8,
}

impl NanoKv {
    pub const fn idx(self) -> usize {
        match self {
            NanoKv::F16 => 0,
            NanoKv::Q8 => 1,
        }
    }

    pub const fn q8(self) -> bool {
        matches!(self, NanoKv::Q8)
    }

    /// Bytes of one K or V row (256 dims).
    pub const fn row_bytes(self) -> u64 {
        if self.q8() { 272 } else { HD as u64 * 2 }
    }

    /// Bytes of one sparse layer's state per token (K row + V row + f16 indexer key row).
    pub const fn cell_bytes(self) -> u64 {
        2 * self.row_bytes() + IHD as u64 * 2
    }

    /// Bytes of one sparse layer's cache buffer for `ctx` tokens.
    pub const fn cache_bytes(self, ctx: u32) -> u64 {
        ctx as u64 * self.cell_bytes()
    }

    pub fn parse(s: &str) -> Option<NanoKv> {
        match s {
            "f16" => Some(NanoKv::F16),
            "q8" | "q8_0" => Some(NanoKv::Q8),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            NanoKv::F16 => "f16",
            NanoKv::Q8 => "q8",
        }
    }
}

/// Builds the f16 (specialization 0) and Q8_0 (specialization 1) pipelines of an attention
/// cache kernel.
pub(super) fn kv_kernels(
    gpu: &Gpu,
    f16: &'static str,
    q8: &'static str,
    spv: &[u8],
) -> Result<[Kernel; 2]> {
    Ok([
        gpu.kernel(f16, spv, 32, &[0])?,
        gpu.kernel(q8, spv, 32, &[1])?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_parse() {
        assert_eq!(NanoKv::default(), NanoKv::Q8);
        assert_eq!(NanoKv::parse("q8"), Some(NanoKv::Q8));
        assert_eq!(NanoKv::parse("q8_0"), Some(NanoKv::Q8));
        assert_eq!(NanoKv::parse("f16"), Some(NanoKv::F16));
        assert_eq!(NanoKv::parse("f32"), None);
        assert_eq!(NanoKv::F16.row_bytes(), 512);
        assert_eq!(NanoKv::Q8.row_bytes(), 272);
        assert_eq!(NanoKv::F16.cell_bytes(), 1280);
        assert_eq!(NanoKv::Q8.cell_bytes(), 800);
        assert_eq!(NanoKv::Q8.cache_bytes(131072), 131072 * 800);
        assert_eq!(NanoKv::F16.name(), "f16");
        assert_eq!(NanoKv::Q8.name(), "q8");
    }
}
