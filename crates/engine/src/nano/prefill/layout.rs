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

/// Total arena bytes for a chunk of `t` tokens, without constructing a GEMM.
pub(super) fn arena_bytes(t: u32, ctx: u32) -> u64 {
    layout_sizes(
        false,
        t,
        ctx,
        super::args::max_slots_for(t),
        super::args::max_pairs_for(t),
        super::args::max_items_for(t),
    )
    .1
    .next_multiple_of(256)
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
    layout_sizes(gemm.split, t, ctx, slots, pairs, items)
}

fn layout_sizes(split: bool, t: u32, ctx: u32, slots: u32, pairs: u32, items: u32) -> (Bufs, u64) {
    let tb = |stride: u32| t as u64 * stride as u64 * 4;
    let w_scratch = |rows: u32, k: u32| gemm::w_bytes(rows, k) * if split { 2 } else { 1 };
    // largest decoded weight: dense up (12288 rows x 3072) or down (3072 x 12288); largest packed
    // activation: dense down (PF_CHUNK tokens x 12288)
    let wd = w_scratch(DFF, E)
        .max(w_scratch(E, DFF))
        .max(w_scratch(GDN_H * GDN_D * GDN_R, E))
        .max(w_scratch(NH * HD, E));
    let x16 = gemm::x_bytes(t, DFF);

    // persistent: residual streams and GEMM tiles (cur2 / shortcut live across the mixer)
    let mut p = Region::new();
    let res = p.alloc(tb(DW));
    let cur2 = p.alloc(tb(E));
    let shortcut = p.alloc(tb(E));
    let wd_o = p.alloc(wd);
    let x16_o = p.alloc(x16);
    let pers = p.cur;

    // mixer scratch: cur is dead after the mixer projections and mo is written by the output
    // projection, so both share one slot; the rest overlays inside GDN / attention
    let mut m = Region::new();
    let cur = m.alloc(tb(E));
    let mo = cur;
    let head = cur; // read after the layer loop
    let prefix = m.cur;

    // GDN rows: qn and kn are normalized in place inside conv ([q | k | v]); gy overwrites go
    let mut g = Region::new();
    let qkv = g.alloc(tb(GDN_CH));
    let conv = g.alloc(tb(GDN_CH));
    let vn = qkv; // prep writes vn after the conv/ring kernels have finished reading qkv
    let gbeta = g.alloc(tb(128));
    let galpha = g.alloc(tb(64));
    let gor = g.alloc(tb(GDN_H * GDN_V));
    let go = g.alloc(tb(GDN_H * GDN_V));
    let qn = conv;
    let kn = conv + E as u64 * 4;
    let gy = go;

    // attention rows (overlay the GDN block)
    let mut a = Region::new();
    let aq = a.alloc(tb(NH * HD));
    let ak = a.alloc(tb(HD));
    let av = a.alloc(tb(HD));
    let aik = a.alloc(tb(IHD));
    let aiqb = a.alloc(tb(IH * IHD));
    let awp = a.alloc(tb(64));
    let ao = a.alloc(tb(NH * HD));
    let score = a.alloc((t.min(super::PF_ATTN_BATCH) as u64) * ctx as u64 * 4);
    let sel = a.alloc(tb(IDX_TOP));
    let nsel = a.alloc(tb(1));
    let mixer_bytes = (prefix + g.cur).max(prefix + a.cur);

    // FFN scratch: early rows, then two overlay regions:
    //   A: eh16 (packed f16 relu^2 expert activations, MoE down input) overlays the dense FFN
    //      up/relu buffers (mm, mh), which are unused in MoE layers;
    //   B: x16p (MoE up input, dead after the up GEMM) overlays eys (down output) and the late
    //      MoE outputs (rmsnorm / shared expert / add), written only after eys is consumed.
    let mut f = Region::new();
    let counts = f.alloc(NE as u64 * 4);
    let ids = f.alloc(slots as u64 * 4);
    let pair_of_slot = f.alloc(slots as u64 * 4);
    let slot_of_pair = f.alloc(pairs as u64 * 4);
    let items_o = f.alloc(items as u64 * 16);
    let wts = f.alloc(t as u64 * NU as u64 * 4);
    let a_off = f.cur.next_multiple_of(256);
    let eh16_s = gemm::x_bytes(pairs, SHFF);
    let mm_s = tb(DFF);
    let mh_s = tb(DFF);
    let a_size = eh16_s.max(mm_s + mh_s);
    let b_off = (a_off + a_size).next_multiple_of(256);
    let x16p_s = gemm::x_bytes(pairs, LAT);
    let eys_s = pairs as u64 * LAT as u64 * 4;
    // B: slots alias buffers with disjoint lifetimes: mlat2/mlu, mshup/mout, mshh/msh
    let s_a = tb(LAT).max(tb(E));
    let s_b = tb(SHFF).max(tb(E));
    let s_c = s_b;
    let late_s = (s_a + s_b + s_c).next_multiple_of(256);
    let b_size = late_s.max(eys_s).max(x16p_s);
    let ffn_bytes = (b_off + b_size).next_multiple_of(256);
    // router logits / latent input live before expert eh16 is written, inside the A region
    let mlogits = a_off;
    let mlat = mlogits + tb(NE);
    let eh16 = a_off;
    let mm = a_off;
    let mh = mm + mm_s;
    let x16p = b_off;
    let eys = b_off;
    let mlat2 = b_off;
    let mlu = mlat2;
    let mshup = mlat2 + s_a;
    let mout = mshup;
    let mshh = mshup + s_b;
    let msh = mshh;
    assert!(late_s <= b_size);
    assert!(mlat2 + tb(LAT) <= b_off + b_size && mlu + tb(E) <= b_off + b_size);
    assert!(mshup + tb(SHFF) <= b_off + b_size && mout + tb(E) <= b_off + b_size);
    assert!(mshh + tb(SHFF) <= b_off + b_size && msh + tb(E) <= b_off + b_size);
    assert!(eys_s <= b_size && x16p_s <= b_size);
    assert!(mh + mh_s <= a_off + a_size && eh16_s <= a_size);
    assert!(mlat + tb(LAT) <= a_off + a_size);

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
        counts: mix(counts),
        ids: mix(ids),
        pair_of_slot: mix(pair_of_slot),
        slot_of_pair: mix(slot_of_pair),
        items: mix(items_o),
        wts: mix(wts),
        x16p: mix(x16p),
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
