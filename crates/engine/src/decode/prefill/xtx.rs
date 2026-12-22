//! Fused GDN prefill kernels for the RX 7900 XTX single-f16 path (`PF_XTX_PREFILL=0` disables).

use super::*;

fn eligible(gpu: &Gpu) -> bool {
    let model = gpu
        .name
        .split_once(" (")
        .map_or(gpu.name.as_str(), |(m, _)| m);
    model.ends_with("RX 7900 XTX")
        && pf_max() == 2048
        && pf_batch() == BATCH_MAX
        && prefill_format() == PrefillFormat::F16
        && matches!(
            std::env::var("PF_XTX_PREFILL").as_deref(),
            Err(std::env::VarError::NotPresent) | Ok("1")
        )
        && [
            "PF_EXACT",
            "PF_GDN_PREP",
            "PF_GDN_WG",
            "PF_HC_FUSE",
            "PF_HC_FUSE_ABL",
            "PF_SINGLE",
            "PF_EXP_GU",
            "PF_MOE_MV",
            "PF_LAYERS",
        ]
        .iter()
        .all(|key| std::env::var_os(key).is_none())
}

pub(super) struct Fused {
    pub(super) conv_gate: Kernel,
    pub(super) norm_pack: Kernel,
    pub(super) pair: Kernel,
}

impl Fused {
    pub(super) fn new(gpu: &Gpu, split: bool) -> Result<Option<Self>> {
        if split || !eligible(gpu) {
            return Ok(None);
        }
        Ok(Some(Self {
            conv_gate: gpu.kernel(
                "pf_xtx_gdn_conv_gate",
                kernels::PF_XTX_GDN_CONV_GATE,
                32,
                &[4, 1],
            )?,
            norm_pack: gpu.kernel(
                "pf_xtx_gdn_norm_pack",
                kernels::PF_XTX_GDN_NORM_PACK,
                32,
                &[],
            )?,
            pair: gpu.kernel(
                "pf_xtx_gdn_pair",
                kernels::PF_XTX_GDN_PAIR,
                32,
                &[256, 2, 3, 0],
            )?,
        }))
    }

    pub(super) fn kernels(self) -> impl Iterator<Item = Kernel> {
        [self.conv_gate, self.norm_pack, self.pair].into_iter()
    }
}

pub(super) fn upmix(gpu: &Gpu) -> Result<(Kernel, [u32; 4])> {
    Ok((
        gpu.kernel(
            "pf_xtx_hc_register",
            kernels::PF_XTX_HC_REGISTER,
            32,
            &[64, 1, 1, 2],
        )?,
        [2, 2, 1, 1],
    ))
}
