//! Pixtral weight tiles (f16, GEMM layout) and its small f32 parameter block.

use crate::gemm::w_bytes;
use crate::vit::weights::f32_to_f16;
use gguf::{GgmlType, Model, TensorInfo};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub(super) struct Mat {
    pub off: u64,
    pub rows: u32,
    pub k: u32,
}

/// Power-of-two scale applied to the gated-SiLU activations (divided) and the `ffn_down`
/// weights (multiplied): the late Pixtral blocks can produce SiLU products far above the f16 range,
/// while f16 weights times this scale stay exact. The product is unchanged.
pub(super) const G_SCALE: f32 = 64.0;

impl Mat {
    pub fn bytes(&self) -> u64 {
        w_bytes(self.rows, self.k)
    }
}

pub(super) struct Tiles {
    pub mats: Vec<Mat>,
    pub bytes: u64,
    pub inexact: (u64, u64),
}

fn names(layers: usize) -> Vec<String> {
    let mut v = vec!["v.patch_embd.weight".to_string()];
    for il in 0..layers {
        for n in [
            "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down",
        ] {
            v.push(format!("v.blk.{il}.{n}.weight"));
        }
    }
    v.extend([
        "mm.patch_merger.weight".to_string(),
        "mm.1.weight".to_string(),
        "mm.2.weight".to_string(),
    ]);
    v
}

fn rows_f32(m: &Model, t: &TensorInfo, r0: usize, n: usize) -> Vec<f32> {
    quant::dequantize_rows(m, t, r0 as u64, n as u64)
}

fn fill(
    out: &mut [u8],
    rows: usize,
    k: usize,
    row: impl Fn(usize, usize) -> Vec<f32> + Sync,
) -> (u64, u64) {
    let tile = crate::gemm::TILE as usize;
    out.par_chunks_mut(tile * k * 2)
        .enumerate()
        .map(|(g, o)| {
            let (mut sub, mut over) = (0u64, 0u64);
            let n = tile.min(rows.saturating_sub(g * tile));
            let w = row(g * tile, n);
            o.fill(0);
            for r in 0..n {
                for kb in 0..k / 16 {
                    for i in 0..16 {
                        let v = w[r * k + kb * 16 + i];
                        let h = f32_to_f16(v);
                        sub += (v != 0.0 && h & 0x7c00 == 0) as u64;
                        over += (v.is_finite() && h & 0x7fff == 0x7c00) as u64;
                        o[((kb * tile + r) * 16 + i) * 2..][..2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            (sub, over)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

impl Tiles {
    pub fn plan(m: &Model, layers: usize) -> Tiles {
        let mut mats = Vec::new();
        let mut off = 0u64;
        for name in names(layers) {
            let t = m
                .tensor(&name)
                .unwrap_or_else(|| panic!("mmproj: missing {name}"));
            let (rows, raw_k) = if name == "v.patch_embd.weight" && t.dims.len() == 4 {
                (t.dims[3] as u32, (t.dims[0] * t.dims[1] * t.dims[2]) as u32)
            } else {
                (t.n_rows() as u32, t.row_len() as u32)
            };
            let k = raw_k.next_multiple_of(16);
            let mat = Mat { off, rows, k };
            off += mat.bytes().next_multiple_of(gpu::ALIGN);
            mats.push(mat);
        }
        Tiles {
            mats,
            bytes: off,
            inexact: (0, 0),
        }
    }
}

/// Contiguous ranges of whole matrices, each at most `limit` bytes, so every matrix lies in one buffer.
pub(super) fn chunk_ranges(tiles: &Tiles, limit: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tiles.mats.len() {
        let base = tiles.mats[i].off;
        let mut j = i;
        let mut end = base;
        while j < tiles.mats.len() {
            let m = tiles.mats[j];
            let m_end = m.off + m.bytes();
            if j > i && m_end - base > limit {
                break;
            }
            assert!(m_end - base <= limit, "matrix larger than chunk limit");
            end = m_end;
            j += 1;
        }
        out.push((base, end - base));
        i = j;
    }
    out
}

/// Fills the bytes `[base, base + out.len())` of the tile block; returns its inexact f16 counts.
pub(super) fn build_chunk(
    m: &Model,
    layers: usize,
    tiles: &Tiles,
    base: u64,
    out: &mut [u8],
) -> (u64, u64) {
    let mut inexact = (0u64, 0u64);
    let end = base + out.len() as u64;
    for (name, mat) in names(layers).iter().zip(&tiles.mats) {
        let m_end = mat.off + mat.bytes();
        if mat.off < base || m_end > end {
            continue;
        }
        let ti = m.tensor(name).unwrap();
        assert!(
            matches!(ti.ty, GgmlType::F16 | GgmlType::BF16 | GgmlType::F32),
            "{name}: {}",
            ti.ty
        );
        let scale = if name.ends_with(".ffn_down.weight") {
            G_SCALE
        } else {
            1.0
        };
        let (rows, k) = (mat.rows as usize, mat.k as usize);
        let local = (mat.off - base) as usize;
        let dst = &mut out[local..local + mat.bytes() as usize];
        let (sub, over) = if name == "v.patch_embd.weight" {
            let (raw_rows, raw_k) = if ti.dims.len() == 4 {
                (
                    ti.dims[3] as usize,
                    (ti.dims[0] * ti.dims[1] * ti.dims[2]) as usize,
                )
            } else {
                (ti.n_rows() as usize, ti.row_len() as usize)
            };
            assert_eq!(raw_rows, rows, "{name}: rows");
            assert!(raw_k <= k && k - raw_k < 16, "{name}: K");
            let stride = ti.row_len() as usize;
            assert_eq!(raw_k % stride, 0, "{name}: flat row");
            let per = raw_k / stride;
            fill(dst, rows, k, |r0, n| {
                let a = rows_f32(m, ti, r0 * per, n * per);
                let mut w = vec![0f32; n * k];
                for r in 0..n {
                    w[r * k..r * k + raw_k].copy_from_slice(&a[r * raw_k..(r + 1) * raw_k]);
                }
                w
            })
        } else {
            assert_eq!(ti.row_len() as usize, k, "{name}: row length");
            assert_eq!(ti.n_rows() as usize, rows, "{name}: rows");
            fill(dst, rows, k, |r0, n| {
                let mut w = rows_f32(m, ti, r0, n);
                if scale != 1.0 {
                    w.iter_mut().for_each(|v| *v *= scale);
                }
                w
            })
        };
        inexact.0 += sub;
        inexact.1 += over;
    }
    inexact
}

/// Small f32 vectors: pre_ln, each block's ln1/ln2 gamma, the merger input norm and `[IMG_BREAK]`.
pub(super) struct Params {
    pub data: Vec<f32>,
    pub pre: u32,
    pub blk: Vec<[u32; 2]>,
    pub mm_in: u32,
    pub brk: u32,
}

impl Params {
    pub fn build(m: &Model, layers: usize) -> Params {
        let mut data = Vec::new();
        let mut put = |name: &str| -> u32 {
            let t = m
                .tensor(name)
                .unwrap_or_else(|| panic!("mmproj: missing {name}"));
            let off = data.len() as u32;
            data.extend(rows_f32(m, t, 0, t.n_rows() as usize));
            data.resize(data.len().next_multiple_of(16), 0.0);
            off
        };
        let pre = put("v.pre_ln.weight");
        let blk = (0..layers)
            .map(|il| {
                let b = format!("v.blk.{il}");
                [
                    put(&format!("{b}.ln1.weight")),
                    put(&format!("{b}.ln2.weight")),
                ]
            })
            .collect();
        let mm_in = put("mm.input_norm.weight");
        let brk = put("v.token_embd.img_break");
        Params {
            data,
            pre,
            blk,
            mm_in,
            brk,
        }
    }
}
