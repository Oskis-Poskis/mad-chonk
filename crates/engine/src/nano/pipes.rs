//! Nano decode / MTP kernel pipelines.

use super::kv::kv_kernels;
use super::*;

pub struct NanoKernels {
    pub mv: MatVec,
    pub smp: Sampler,
    pub gather: Kernel,
    pub embed: Kernel,
    pub hc_read: Kernel,
    pub hc_read2: Kernel,
    /// `nano_hc_update_read` variants: index `mix_f32 * 4 + add * 2 + two`.
    pub hc_update_read: Vec<Kernel>,
    pub gdn_conv_prep: Kernel,
    pub q8_multi: Kernel,
    pub gdn_delta: Kernel,
    pub gdn_norm: Kernel,
    pub moe_route: Kernel,
    pub hot_copy: Kernel,
    pub relu2: Kernel,
    pub moe_combine_rmsnorm: Kernel,
    pub moe_combine: Kernel,
    pub rmsnorm: Kernel,
    pub add: Kernel,
    pub attn_prep: [Kernel; 2],
    pub attn_score: Kernel,
    pub attn_score_w: Kernel,
    pub attn_topk: Kernel,
    pub attn_sparse: [Kernel; 2],
    pub attn_sparse_h4: [Kernel; 2],
    pub attn_combine: Kernel,
    pub q8_3072: Kernel,
    pub q8_768: Kernel,
    pub q8_768_combine: Kernel,
    pub q5k_relu2: Kernel,
}

impl NanoKernels {
    /// Destroys every pipeline ([`NanoDecoder::destroy`]).
    pub fn destroy(self, gpu: &Gpu) {
        self.mv.destroy(gpu);
        self.smp.destroy(gpu);
        for k in [
            self.gather,
            self.embed,
            self.hc_read,
            self.hc_read2,
            self.gdn_conv_prep,
            self.q8_multi,
            self.gdn_delta,
            self.gdn_norm,
            self.moe_route,
            self.hot_copy,
            self.relu2,
            self.moe_combine_rmsnorm,
            self.moe_combine,
            self.rmsnorm,
            self.add,
            self.attn_score,
            self.attn_score_w,
            self.attn_topk,
            self.attn_combine,
            self.q8_3072,
            self.q8_768,
            self.q8_768_combine,
            self.q5k_relu2,
        ] {
            gpu.destroy_kernel(k);
        }
        for k in self.hc_update_read {
            gpu.destroy_kernel(k);
        }
        for ks in [self.attn_prep, self.attn_sparse, self.attn_sparse_h4] {
            for k in ks {
                gpu.destroy_kernel(k);
            }
        }
    }

    pub fn new(gpu: &Gpu) -> Result<NanoKernels> {
        let mut mv = MatVec::new(gpu)?;
        // The shared expert down projection (Q5_K, K = 4096, 3072 rows) measured faster on the
        // rows-walking kernel for Nano; keep the env var as an override (`=0` falls back).
        if std::env::var_os("AMD_ENGINE_MVD_Q5_K_4096").is_none() {
            mv.shapes.mvd_q5_k_4096 = true;
        }
        Ok(NanoKernels {
            mv,
            smp: Sampler::new(gpu)?,
            gather: gpu.kernel("gather_rows", kernels::GATHER_ROWS, 32, &[])?,
            embed: gpu.kernel("nano_embed", kernels::NANO_EMBED, 32, &[])?,
            hc_read: gpu.kernel("nano_hc_read", kernels::NANO_HC_READ, 32, &[])?,
            hc_read2: gpu.kernel("nano_hc_read2", kernels::NANO_HC_READ2, 32, &[])?,
            hc_update_read: (0..8)
                .map(|v: u32| {
                    gpu.kernel(
                        "nano_hc_update_read",
                        kernels::NANO_HC_UPDATE_READ,
                        32,
                        &[v >> 2, (v >> 1) & 1, v & 1],
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            gdn_conv_prep: gpu.kernel(
                "nano_gdn_conv_prep",
                kernels::NANO_GDN_CONV_PREP,
                32,
                &[],
            )?,
            q8_multi: gpu.kernel("nano_q8_multi", kernels::NANO_Q8_MULTI, 32, &[])?,
            gdn_delta: gpu.kernel("nano_gdn_delta", kernels::NANO_GDN_DELTA, 32, &[])?,
            gdn_norm: gpu.kernel("nano_gdn_norm", kernels::NANO_GDN_NORM, 32, &[])?,
            moe_route: gpu.kernel("nano_moe_route", kernels::NANO_MOE_ROUTE, 32, &[])?,
            hot_copy: gpu.kernel("nano_hot_copy", kernels::NANO_HOT_COPY, 32, &[])?,
            relu2: gpu.kernel("nano_relu2", kernels::NANO_RELU2, 32, &[])?,
            moe_combine_rmsnorm: gpu.kernel(
                "nano_moe_combine_rmsnorm",
                kernels::NANO_MOE_COMBINE_RMSNORM,
                32,
                &[],
            )?,
            moe_combine: gpu.kernel("nano_moe_combine", kernels::NANO_MOE_COMBINE, 32, &[])?,
            rmsnorm: gpu.kernel("nano_rmsnorm", kernels::NANO_RMSNORM, 32, &[])?,
            add: gpu.kernel("nano_add", kernels::NANO_ADD, 32, &[])?,
            attn_prep: kv_kernels(
                gpu,
                "nano_attn_prep",
                "nano_attn_prep_q8",
                kernels::NANO_ATTN_PREP,
            )?,
            attn_score: gpu.kernel("nano_attn_score", kernels::NANO_ATTN_SCORE, 32, &[])?,
            attn_score_w: gpu.kernel("nano_attn_score_w", kernels::NANO_ATTN_SCORE_W, 32, &[])?,
            attn_topk: gpu.kernel("nano_attn_topk", kernels::NANO_ATTN_TOPK, 32, &[])?,
            attn_sparse: kv_kernels(
                gpu,
                "nano_attn_sparse",
                "nano_attn_sparse_q8",
                kernels::NANO_ATTN_SPARSE,
            )?,
            attn_sparse_h4: kv_kernels(
                gpu,
                "nano_attn_sparse_h4",
                "nano_attn_sparse_h4_q8",
                kernels::NANO_ATTN_SPARSE_H4,
            )?,
            attn_combine: gpu.kernel("nano_attn_combine", kernels::NANO_ATTN_COMBINE, 32, &[])?,
            q8_3072: gpu.kernel("nano_mv_q8_3072", kernels::NANO_MV_Q8_3072, 32, &[])?,
            q8_768: gpu.kernel("nano_mv_q8_768", kernels::NANO_MV_Q8_768, 32, &[])?,
            q8_768_combine: gpu.kernel(
                "nano_mv_q8_768_combine",
                kernels::NANO_MV_Q8_768_COMBINE,
                32,
                &[],
            )?,
            q5k_relu2: gpu.kernel(
                "nano_mv_q5k_3072_relu2",
                kernels::NANO_MV_Q5K_3072_RELU2,
                32,
                &[],
            )?,
        })
    }
}
