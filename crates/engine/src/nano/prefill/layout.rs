//! Scratch layout of the Nano prefill arena: persistent GEMM tiles, then a region shared by the
//! per-layer mixer scratch and the FFN scratch (they run one after the other, separated by a barrier).
//! GDN and attention scratch overlay each other in the mixer part; inside the FFN part the
//! routed-expert tiles and the dense / output buffers are overlaid where their lifetimes do not
//! overlap. Cur / mo / head are also inside the mixer part (dead during FFN).
//!
//! All addresses returned in [`Bufs`] are offsets from the arena base; add the base after allocating.

use super::super::*;
use super::Bufs;
use crate::gemm::{self, Gemm};

struct Region {
    cur: u64,
}

impl Region {
    fn new() -> Region {
        Region { cur: 0 }
    }
    fn alloc(&mut self, bytes: u64) -> u64 {
        let off = self.cur.next_multiple_of(256);
        self.cur = off + bytes;
        off
    }
}

/// Offsets (relative to the arena base) and total arena bytes.
pub(super) fn layout(
    gemm: &Gemm,
    t: u32,
    ctx: u32,
    slots: u32,
    pairs: u32,
    items: u32,
) -> (Bufs, u64) {
    let tb = |stride: u32| t as u64 * stride as u64 * 4;
    // largest decoded weight: dense up (12288 rows x 3072) or down (3072 x 12288); largest packed
    // activation: dense down (PF_CHUNK tokens x 12288)
    let wd = gemm
        .w_scratch(DFF, E)
        .max(gemm.w_scratch(E, DFF))
        .max(gemm.w_scratch(GDN_H * GDN_D * GDN_R, E))
        .max(gemm.w_scratch(NH * HD, E));
    let x16 = gemm::x_bytes(t, DFF);

    // persistent: residual streams and GEMM tiles (cur2 / shortcut live across the mixer)
    let mut p = Region::new();
    let res = p.alloc(tb(DW));
    let cur2 = p.alloc(tb(E));
    let shortcut = p.alloc(tb(E));
    let wd_o = p.alloc(wd);
    let x16_o = p.alloc(x16);
    let pers = p.cur;

    // mixer scratch: cur / mo are common to GDN and attention; the rest overlays inside
    let mut m = Region::new();
    let cur = m.alloc(tb(E));
    let mo = m.alloc(tb(E));
    let head = cur; // read after the layer loop
    let prefix = m.cur;

    // GDN rows
    let mut g = Region::new();
    let qkv = g.alloc(tb(GDN_CH));
    let conv = g.alloc(tb(GDN_CH));
    let qn = g.alloc(tb(E));
    let kn = g.alloc(tb(GDN_H * GDN_D * GDN_R));
    let vn = g.alloc(tb(GDN_H * GDN_D * GDN_R));
    let gbeta = g.alloc(tb(128));
    let galpha = g.alloc(tb(64));
    let gor = g.alloc(tb(GDN_H * GDN_V));
    let go = g.alloc(tb(GDN_H * GDN_V));
    let gy = g.alloc(tb(GDN_H * GDN_V));

    // attention rows (overlay the GDN block)
    let mut a = Region::new();
    let aq = a.alloc(tb(NH * HD));
    let ak = a.alloc(tb(HD));
    let av = a.alloc(tb(HD));
    let aik = a.alloc(tb(IHD));
    let aiqb = a.alloc(tb(IH * IHD));
    let awp = a.alloc(tb(64));
    let ao = a.alloc(tb(NH * HD));
    let score = a.alloc(tb(ctx));
    let sel = a.alloc(tb(IDX_TOP));
    let nsel = a.alloc(tb(1));
    let mixer_bytes = (prefix + g.cur).max(prefix + a.cur);

    // FFN scratch: rows that overlap routed-expert work, then grouped-expert metadata and tiles
    let mut f = Region::new();
    let mlogits = f.alloc(tb(NE));
    let mlat = f.alloc(tb(LAT));
    let mlat2 = f.alloc(tb(LAT));
    let mlu = f.alloc(tb(E));
    let mshup = f.alloc(tb(SHFF));
    let mshh = f.alloc(tb(SHFF));
    let msh = f.alloc(tb(E));
    let ids = f.alloc(slots as u64 * 4);
    let pair_of_slot = f.alloc(slots as u64 * 4);
    let slot_of_pair = f.alloc(pairs as u64 * 4);
    let items_o = f.alloc(items as u64 * 16);
    let wts = f.alloc(t as u64 * NU as u64 * 4);
    let x16p = f.alloc(gemm::x_bytes(pairs, LAT));
    let eu_o = f.alloc(pairs as u64 * SHFF as u64 * 4);
    let eu_bytes = f.cur - eu_o;
    let eh16 = f.alloc(gemm::x_bytes(pairs, SHFF));
    // eys (written after eu is dead) and the dense buffers (unused by MoE layers) overlay eu
    let eys = eu_o;
    let mm = eu_o;
    let mh = mm + tb(DFF);
    let mout = mh + tb(DFF);
    assert!(eys + pairs as u64 * LAT as u64 * 4 <= eu_o + eu_bytes);
    assert!(mout + tb(E) <= eu_o + eu_bytes);
    let ffn_bytes = f.cur;

    let shared = pers.next_multiple_of(256);
    let total = shared + mixer_bytes.max(ffn_bytes);
    let mix = |o: u64| shared + o;
    let offs = Bufs {
        res,
        cur: mix(cur),
        cur2,
        shortcut,
        mo: mix(mo),
        head: mix(head),
        qkv: mix(prefix + qkv),
        conv: mix(prefix + conv),
        qn: mix(prefix + qn),
        kn: mix(prefix + kn),
        vn: mix(prefix + vn),
        gbeta: mix(prefix + gbeta),
        galpha: mix(prefix + galpha),
        gor: mix(prefix + gor),
        go: mix(prefix + go),
        gy: mix(prefix + gy),
        aq: mix(prefix + aq),
        ak: mix(prefix + ak),
        av: mix(prefix + av),
        aik: mix(prefix + aik),
        aiqb: mix(prefix + aiqb),
        awp: mix(prefix + awp),
        ao: mix(prefix + ao),
        mm: mix(mm),
        mh: mix(mh),
        mlogits: mix(mlogits),
        mlat: mix(mlat),
        mlat2: mix(mlat2),
        mlu: mix(mlu),
        mshup: mix(mshup),
        mshh: mix(mshh),
        msh: mix(msh),
        mout: mix(mout),
        ids: mix(ids),
        pair_of_slot: mix(pair_of_slot),
        slot_of_pair: mix(slot_of_pair),
        items: mix(items_o),
        wts: mix(wts),
        x16p: mix(x16p),
        eu: mix(eu_o),
        eh16: mix(eh16),
        eys: mix(eys),
        score: mix(prefix + score),
        sel: mix(prefix + sel),
        nsel: mix(prefix + nsel),
        wd: wd_o,
        x16: x16_o,
    };
    (offs, total)
}
