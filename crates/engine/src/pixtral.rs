//! The Pixtral vision tower of Mistral 5 Nano on the GPU.
//!
//! Graph and order of operations as `reference::vit::pixtral`: raster patch embedding (K = 588 padded to
//! 592 and run on the prefill GEMM), gamma-only RMSNorm pre_ln, 30 blocks of separate q/k/v GEMMs with
//! interleaved-frequency 2-D RoPE (head_dim 128), full attention, then gamma-only RMSNorm + gated-SiLU FFN
//! with separate gate/up/down GEMMs, and a 2 × 2 patch merger (`mm.input_norm`, channel-major unfold,
//! `mm.patch_merger`, GELU `mm.1`, `mm.2`) with `[IMG_BREAK]` rows inserted between output rows.
//!
//! Number format matches the Qwen tower: every matrix product and attention on the f16 prefill GEMM /
//! cooperative-matrix path (f16 operands, f32 accumulation), norms, activations, RoPE and residuals f32.
//! The `ffn_down` weights are pre-scaled by a power of two and the gated-SiLU output divided by it so
//! late-block products stay inside the f16 range. Weights live as f16 tiles either on the card
//! ([`Home::Device`], 3.2 GiB) or streamed from host memory ([`Home::Stream`], a single matrix scratch
//! on the card).

mod encode;
mod layout;
mod record;
mod weights;

use crate::gemm::Gemm;
pub use crate::vit::Home;
use gguf::Model;
use gpu::{Buffer, Gpu, Heap, Kernel, Result, Staging, kernels};
use layout::PxLayout;
use vision::Config;
use weights::{Params, Tiles};

/// Fixed dimensions of the Nano Pixtral tower (validated by `vision::Config`).
pub(super) const PATCH: u32 = 14;
pub(super) const W: u32 = 2048;
pub(super) const FF: u32 = 6144;
pub(super) const HEADS: u32 = 16;
pub(super) const HD: u32 = 128;
pub(super) const PROJ: u32 = 3072;

struct Kernels {
    patch: Kernel,
    rms: Kernel,
    qkv: Kernel,
    attn: Kernel,
    gated: Kernel,
    gelu: Kernel,
    merge: Kernel,
    emit: Kernel,
}

pub struct Pixtral {
    pub cfg: Config,
    pub home: Home,
    /// Maximum number of merged embeddings (grid cells, without `[IMG_BREAK]` rows).
    pub max_tokens: u32,
    /// Values of the weights that are not exact in f16 (subnormal range, overflow).
    pub inexact: (u64, u64),
    gemm: Gemm,
    k: Kernels,
    tiles: Tiles,
    par: Params,
    wbuf: Vec<(u64, Buffer)>,
    card: Option<Buffer>,
    card_off: Vec<Option<u64>>,
    pbuf: Buffer,
    work: Option<Buffer>,
    wa: u64,
    io: Buffer,
    lay: PxLayout,
}

/// Largest host/device weight chunk (below the 2 GiB single-allocation limit).
const CHUNK_LIMIT: u64 = 1 << 30;

fn max_mat_bytes(plan: &Tiles) -> u64 {
    plan.mats.iter().map(|m| m.bytes()).max().unwrap()
}

/// Device bytes of the scratch for images of up to `max_tokens` merged embeddings (without weights).
pub fn work_bytes(m: &Model, cfg: &Config, max_tokens: u32, home: Home) -> u64 {
    let plan = Tiles::plan(m, cfg.layers);
    let wt = if home == Home::Stream {
        max_mat_bytes(&plan)
    } else {
        0
    };
    PxLayout::new(cfg, max_tokens, wt).work
}

fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

impl Pixtral {
    pub fn new(gpu: &Gpu, m: &Model, max_tokens: u32, home: Home) -> Result<Pixtral> {
        Self::with_scratch(gpu, m, max_tokens, home, true)
    }

    /// [`Pixtral::new`]; without `own_scratch` the caller lends a device buffer of at least
    /// [`Pixtral::scratch_bytes`] to [`Pixtral::encode_in`].
    pub fn with_scratch(
        gpu: &Gpu,
        m: &Model,
        max_tokens: u32,
        home: Home,
        own_scratch: bool,
    ) -> Result<Pixtral> {
        let cfg = Config::from_gguf(m).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            cfg.is_pixtral()
                && (
                    cfg.patch as u32,
                    cfg.width as u32,
                    cfg.ff as u32,
                    cfg.heads as u32,
                    cfg.head_dim as u32,
                    cfg.proj as u32
                ) == (PATCH, W, FF, HEADS, HD, PROJ),
            "not the Nano Pixtral vision tower: {cfg:?}"
        );
        let plan = Tiles::plan(m, cfg.layers);
        let wt = if home == Home::Stream {
            max_mat_bytes(&plan)
        } else {
            0
        };
        let lay = PxLayout::new(&cfg, max_tokens, wt);
        let mut st = Staging::new(gpu, 64 << 20)?;
        let ranges = weights::chunk_ranges(&plan, CHUNK_LIMIT);
        let mut tiles = plan;
        let mut wbuf = Vec::with_capacity(ranges.len());
        for (base, size) in ranges {
            let b = match home {
                Home::Stream => {
                    let mut b = gpu.buffer(Heap::Host, size)?;
                    let (sub, over) =
                        weights::build_chunk(m, cfg.layers, &tiles, base, unsafe { b.bytes_mut() });
                    tiles.inexact.0 += sub;
                    tiles.inexact.1 += over;
                    b
                }
                Home::Device => {
                    let mut host = vec![0u8; size as usize];
                    let (sub, over) = weights::build_chunk(m, cfg.layers, &tiles, base, &mut host);
                    tiles.inexact.0 += sub;
                    tiles.inexact.1 += over;
                    let b = gpu.buffer(Heap::Device, size)?;
                    gpu.upload(&mut st, &b, 0, &host)?;
                    b
                }
            };
            wbuf.push((base, b));
        }
        let par = Params::build(m, cfg.layers);
        let pbuf = gpu.buffer(Heap::Device, par.data.len() as u64 * 4)?;
        gpu.upload(&mut st, &pbuf, 0, as_bytes(&par.data))?;
        st.flush(gpu)?;
        st.destroy(gpu);
        let k = Kernels {
            patch: gpu.kernel("px_patch", kernels::PX_PATCH, 32, &[])?,
            rms: gpu.kernel("px_rms", kernels::PX_RMS, 32, &[])?,
            qkv: gpu.kernel("px_qkv", kernels::PX_QKV, 32, &[])?,
            attn: gpu.kernel("px_attn", kernels::PX_ATTN, 32, &[])?,
            gated: gpu.kernel("px_gated_silu", kernels::PX_GATED_SILU, 32, &[])?,
            gelu: gpu.kernel("px_gelu", kernels::PX_GELU, 32, &[])?,
            merge: gpu.kernel("px_merge_pack", kernels::PX_MERGE_PACK, 32, &[])?,
            emit: gpu.kernel("px_emit", kernels::PX_EMIT, 32, &[])?,
        };
        Ok(Pixtral {
            home,
            max_tokens,
            inexact: tiles.inexact,
            card: None,
            card_off: vec![None; tiles.mats.len()],
            gemm: Gemm::new(gpu, false)?,
            k,
            tiles,
            par,
            wbuf,
            pbuf,
            work: if own_scratch {
                Some(gpu.buffer(Heap::Device, lay.work)?)
            } else {
                None
            },
            wa: 0,
            io: gpu.buffer(Heap::Host, lay.io)?,
            lay,
            cfg,
        })
    }

    /// Device bytes held: (weights and parameters, scratch).
    pub fn device_bytes(&self) -> (u64, u64) {
        let w = if self.home == Home::Device {
            self.wbuf.iter().map(|(_, b)| b.size).sum()
        } else {
            self.card.as_ref().map_or(0, |b| b.size)
        };
        (w + self.pbuf.size, self.work.as_ref().map_or(0, |b| b.size))
    }

    fn weight_addr(&self, off: u64) -> u64 {
        for (base, b) in &self.wbuf {
            if off >= *base && off < base + b.size {
                return b.addr + (off - base);
            }
        }
        panic!("weight offset {off} outside the tile block");
    }

    fn copy_weight(
        &self,
        r: &mut gpu::Recorder<'_>,
        src_off: u64,
        dst: &Buffer,
        dst_off: u64,
        size: u64,
    ) {
        let mut left = size;
        let mut src = src_off;
        let mut d = dst_off;
        for (base, b) in &self.wbuf {
            let end = *base + b.size;
            if src >= end || src + left <= *base {
                continue;
            }
            assert!(src >= *base, "weight matrix spans chunks");
            let local = src - base;
            let n = left.min(b.size - local);
            r.copy(b, local, dst, d, n);
            src += n;
            d += n;
            left -= n;
            if left == 0 {
                break;
            }
        }
        assert_eq!(left, 0, "weight copy beyond tile block");
    }

    /// Streamed tower: keep as many weight matrices on the card as fit into `budget` bytes.
    pub fn keep_on_card(&mut self, gpu: &Gpu, budget: u64) -> Result<u64> {
        assert!(self.home == Home::Stream && self.card.is_none());
        let budget = budget.min(gpu::ARENA_MAX);
        let mut off = 0u64;
        let picks: Vec<Option<u64>> = self
            .tiles
            .mats
            .iter()
            .map(|m| {
                let bytes = m.bytes().next_multiple_of(gpu::ALIGN);
                (off + bytes <= budget).then(|| {
                    off += bytes;
                    off - bytes
                })
            })
            .collect();
        if off == 0 {
            return Ok(0);
        }
        let card = gpu.buffer(Heap::Device, off)?;
        let copied = gpu.once(|r| {
            for (m, at) in self.tiles.mats.iter().zip(&picks) {
                if let Some(at) = *at {
                    self.copy_weight(r, m.off, &card, at, m.bytes());
                }
            }
            r.barrier();
        });
        if let Err(e) = copied {
            gpu.free(card);
            return Err(e);
        }
        self.card = Some(card);
        self.card_off = picks;
        Ok(off)
    }

    pub fn weight_bytes(&self) -> u64 {
        self.tiles.bytes
    }

    /// Device bytes of scratch an image needs ([`Pixtral::encode_in`]).
    pub fn scratch_bytes(&self) -> u64 {
        self.lay.work
    }

    pub fn destroy(self, gpu: &Gpu) {
        let k = self.k;
        for k in [
            k.patch, k.rms, k.qkv, k.attn, k.gated, k.gelu, k.merge, k.emit,
        ] {
            gpu.destroy_kernel(k);
        }
        self.gemm.destroy(gpu);
        for (_, b) in self.wbuf {
            gpu.free(b);
        }
        for b in [self.pbuf, self.io]
            .into_iter()
            .chain(self.work)
            .chain(self.card)
        {
            gpu.free(b);
        }
    }
}
