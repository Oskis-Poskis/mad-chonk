//! Scratch and host-block byte offsets of the Pixtral tower.

use super::*;
use crate::gemm::pad;

#[derive(Debug, Clone, Copy)]
pub(super) struct PxLayout {
    pub x: u64,
    pub c: u64,
    pub t: u64,
    pub wt: u64,
    pub work: u64,
    pub px: u64,
    pub rope: u64,
    pub emb: u64,
    pub io: u64,
}

impl PxLayout {
    pub fn new(cfg: &Config, max_tokens: u32, wt: u64) -> PxLayout {
        let np = pad(4 * max_tokens) as u64;
        let nm = pad(max_tokens) as u64;
        let mut off = 0u64;
        let mut take = |bytes: u64| {
            let at = off;
            off += bytes.next_multiple_of(gpu::ALIGN);
            at
        };
        let x = take(np * W as u64 * 4);
        let c = take(np * 2 * FF as u64 * 4);
        let t = take(
            (np * FF as u64 * 2)
                .max(3 * np * W as u64 * 2)
                .max(nm * 8192 * 2),
        );
        let wt = take(wt);
        let work = off;
        off = 0;
        let mut take = |bytes: u64| {
            let at = off;
            off += bytes.next_multiple_of(gpu::ALIGN);
            at
        };
        let max_pixels = 4 * max_tokens as u64 * cfg.patch as u64 * cfg.patch as u64;
        let px = take(max_pixels * 3 * 4);
        let rope = take(np * (cfg.head_dim / 2) as u64 * 2 * 4);
        let max_edge = (cfg.longest_edge / cfg.align()) as u64;
        let emb = take((max_tokens as u64 + max_edge) * cfg.proj as u64 * 4);
        PxLayout {
            x,
            c,
            t,
            wt,
            work,
            px,
            rope,
            emb,
            io: off,
        }
    }
}
