// Shared helpers for fast wide-load + branchless-sign + AHEAD=2 routed IQ kernels (AMD_ENGINE_MVR_IQ_FAST=1).
// Uses align-2 64-bit (U32V2A2) and 32-bit (U32A2) loads to cut IQ memory instructions by 44-60% bit-identically.
#ifndef MVR_IQ_FAST_COMMON_GLSL
#define MVR_IQ_FAST_COMMON_GLSL

layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer U32A2 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer U32V2A2 { uvec2 v[]; };

// Pre-unpacked f16x4 lattice LUT (uvec2) + packed f16x4 sign-mask table (128 B).
// Integer lattice values 0..255 are exact in IEEE-754 binary16; XORing sign bits before
// unpackHalf2x16 lets RDNA 3 emit fused v_fma_mix_f32 (eliminating all v_cvt_f32_ubyte and >600 VALUs).
#if IQ_KIND == 6
// IQ1_S: 2-bit packed grid entries (4 KB) + 256-entry table of four f16 values per 8-bit
// chunk (2 KB), instead of the 32 KB unpacked f16 table. The small tables lift the shared
// memory occupancy limit from 2 to 4+ workgroups per CU and make the per-workgroup copy 16x
// cheaper.
shared uvec2 iq_lds[256];
shared uint iq_pack[1024];
#elif IQ_KIND >= 3
// IQ2 grid entries are 8 f16 values, stored as two 8-byte (uvec2) tables so each
// lookup reads an 8-byte-aligned entry: 16 bank pairs instead of the 8 bank groups
// a 16-byte-strided entry would hit (halves LDS bank conflicts for random indices).
shared uvec2 iq_lds_lo[IQ_LUT_WORDS / 2u];
shared uvec2 iq_lds_hi[IQ_LUT_WORDS / 2u];
#else
shared uvec2 iq_lds[IQ_LUT_WORDS];
#endif
shared uvec2 iq_sign16_lds[16];

#if IQ_KIND == 1
#define IQ_F16_TABLE F16_IQ3S_GRID_OFFSET
#elif IQ_KIND == 2
#define IQ_F16_TABLE F16_IQ3XXS_GRID_OFFSET
#elif IQ_KIND == 3
#define IQ_F16_TABLE F16_IQ2S_GRID_OFFSET
#elif IQ_KIND == 4
#define IQ_F16_TABLE F16_IQ2XS_GRID_OFFSET
#elif IQ_KIND == 5
#define IQ_F16_TABLE F16_IQ2XXS_GRID_OFFSET
#else
#define IQ_F16_TABLE F16_IQ1S_GRID_OFFSET
#endif

void iq_init_lds(uint64_t lut, uint t) {
#if IQ_KIND == 6
    // 4 KB packed grid + 2 KB four-f16 value table. Every thread builds one value-table entry
    // from the 2-bit code to f16 map (0 -> 0, 1 -> 1, 2 -> -0, 3 -> -1).
    W32 pk = W32(lut + IQ1S_GRID_OFFSET);
    for (uint i = t; i < 1024u; i += gl_WorkGroupSize.x) iq_pack[i] = pk.v[i];
    if (t < 256u) {
        uint h0 = (((t & 3u) & 2u) << 14) | (((t & 3u) & 1u) * 0x3C00u);
        uint c1 = (t >> 2u) & 3u;
        uint h1 = ((c1 & 2u) << 14) | ((c1 & 1u) * 0x3C00u);
        uint c2 = (t >> 4u) & 3u;
        uint h2 = ((c2 & 2u) << 14) | ((c2 & 1u) * 0x3C00u);
        uint c3 = (t >> 6u) & 3u;
        uint h3 = ((c3 & 2u) << 14) | ((c3 & 1u) * 0x3C00u);
        iq_lds[t] = uvec2(h0 | (h1 << 16), h2 | (h3 << 16));
    }
#else
    // Copy the pre-unpacked f16 grid table into shared memory with 128-bit loads.
    W128 fsrc = W128(lut + IQ_F16_TABLE);
#if IQ_KIND >= 3
    for (uint i = t; i < IQ_LUT_WORDS / 2u; i += gl_WorkGroupSize.x) {
        uvec4 v = fsrc.v[i];
        iq_lds_lo[i] = v.xy;
        iq_lds_hi[i] = v.zw;
    }
#else
    for (uint i = t; i < IQ_LUT_WORDS / 2u; i += gl_WorkGroupSize.x) {
        uvec4 v = fsrc.v[i];
        iq_lds[2u * i] = v.xy;
        iq_lds[2u * i + 1u] = v.zw;
    }
#endif
    if (t < 16u) {
        iq_sign16_lds[t] = uvec2(
            ((t & 1u) << 15) | ((t & 2u) << 30),
            ((t & 4u) << 13) | ((t & 8u) << 28)
        );
    }
#endif
}

// Slot -> input window index without a runtime integer divide for the common x_div == 1
// (one input per slot) and x_div >= slots (all slots share x[0]) cases.
uint iq_xslot(uint bslot, uint x_div) {
    uint xd = max(x_div, 1u);
    if (xd <= bslot) return xd == 1u ? bslot : bslot / xd;
    return 0u;
}

// IQ1_S adds delta * sum(x) to every row dot; the activation sum is row-invariant, so callers
// compute it once per workgroup instead of per row.
float iq_xsum(vec4 xr[8]) {
#if IQ_KIND == 6
    float sx = 0.0;
    [[unroll]] for (uint m = 0u; m < 8u; m++) sx += xr[m].x + xr[m].y + xr[m].z + xr[m].w;
    return sx;
#else
    return 0.0;
#endif
}

vec4 iq_unpack_signed4_fast(uvec2 u, uint s4) {
    uvec2 m = u ^ iq_sign16_lds[s4];
    return vec4(unpackHalf2x16(m.x), unpackHalf2x16(m.y));
}

#if IQ_KIND == 1 // IQ3_S (110 B = 55 u16): 5 loads instead of 9
struct IqRaw { uint d; uvec2 q; uint qh; uint s32; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    r.q   = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    r.qh  = uint(w.v[33u + (is >> 1)]);
    r.s32 = U32A2(addr + uint64_t(74u + 4u * is)).v[0];
    r.sc  = uint(w.v[53u + (is >> 2)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8], float sx) {
    float d = unpackHalf2x16(r.d).x;
    uint sc = (r.sc >> (4u * (is & 3u))) & 15u;
    float db = d * float(1u + 2u * sc);
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint s32 = r.s32;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint l0 = 2u * j, l1 = l0 + 1u;
        uint g0 = (qw[j] & 255u) | ((qh << (8u - l0)) & 256u);
        uint g1 = (qw[j] >> 8)   | ((qh << (8u - l1)) & 256u);
        sm += dot(iq_unpack_signed4_fast(iq_lds[g0], (s32 >> (4u * l0)) & 15u), xr[l0]);
        sm += dot(iq_unpack_signed4_fast(iq_lds[g1], (s32 >> (4u * l1)) & 15u), xr[l1]);
    }
    return db * sm;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], float sx0, float sx1, out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint sc = (r.sc >> (4u * (is & 3u))) & 15u;
    float db = d * float(1u + 2u * sc);
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint s32 = r.s32;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint l0 = 2u * j, l1 = l0 + 1u;
        uint g0 = (qw[j] & 255u) | ((qh << (8u - l0)) & 256u);
        uint g1 = (qw[j] >> 8)   | ((qh << (8u - l1)) & 256u);
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[g0], (s32 >> (4u * l0)) & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[g1], (s32 >> (4u * l1)) & 15u);
        sm0 += dot(w0, x0[l0]);
        sm0 += dot(w1, x0[l1]);
        sm1 += dot(w0, x1[l0]);
        sm1 += dot(w1, x1[l1]);
    }
    v0 = db * sm0;
    v1 = db * sm1;
}
#elif IQ_KIND == 2 // IQ3_XXS (98 B = 49 u16): 3 loads instead of 7
struct IqRaw { uint d; uvec2 q; uint ss; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    IqRaw r;
    r.d  = uint(W16(addr).v[0]);
    r.q  = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    r.ss = U32A2(addr + uint64_t(66u + 4u * is)).v[0];
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8], float sx) {
    float d = unpackHalf2x16(r.d).x;
    uint ss = r.ss;
    float db = d * (0.5 + float(ss >> 28)) * 0.5;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs0 = qw[l] & 255u;
        uint qs1 = qw[l] >> 8;
        sm += dot(iq_unpack_signed4_fast(iq_lds[qs0], sign8 & 15u), xr[2u * l])
            + dot(iq_unpack_signed4_fast(iq_lds[qs1], sign8 >> 4), xr[2u * l + 1u]);
    }
    return db * sm;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], float sx0, float sx1, out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint ss = r.ss;
    float db = d * (0.5 + float(ss >> 28)) * 0.5;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs0 = qw[l] & 255u;
        uint qs1 = qw[l] >> 8;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds[qs0], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds[qs1], sign8 >> 4);
        sm0 += dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        sm1 += dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
    }
    v0 = db * sm0;
    v1 = db * sm1;
}
#elif IQ_KIND == 3 // IQ2_S (82 B = 41 u16): 5 loads instead of 7
struct IqRaw { uint d; uint q32; uint s32; uint qh; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    r.q32 = U32A2(addr + uint64_t(2u + 4u * is)).v[0];
    r.s32 = U32A2(addr + uint64_t(34u + 4u * is)).v[0];
    r.qh  = uint(w.v[33u + (is >> 1)]);
    r.sc  = uint(w.v[37u + (is >> 1)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8], float sx) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint q32 = r.q32;
    uint s32 = r.s32;
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint gidx = ((q32 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = (s32 >> (8u * l)) & 255u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds_lo[gidx], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds_hi[gidx], sign8 >> 4);
        float dd = dot(w0, xr[2u * l]) + dot(w1, xr[2u * l + 1u]);
        if (l < 2u) sm0 += dd; else sm1 += dd;
    }
    return db0 * sm0 + db1 * sm1;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], float sx0, float sx1, out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qh = (r.qh >> (8u * (is & 1u))) & 255u;
    uint q32 = r.q32;
    uint s32 = r.s32;
    float sm0a = 0.0, sm1a = 0.0, sm0b = 0.0, sm1b = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint gidx = ((q32 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = (s32 >> (8u * l)) & 255u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds_lo[gidx], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds_hi[gidx], sign8 >> 4);
        float d0 = dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        float d1 = dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
        if (l < 2u) { sm0a += d0; sm0b += d1; } else { sm1a += d0; sm1b += d1; }
    }
    v0 = db0 * sm0a + db1 * sm1a;
    v1 = db0 * sm0b + db1 * sm1b;
}
#elif IQ_KIND == 4 // IQ2_XS (74 B = 37 u16): 3 loads instead of 6
struct IqRaw { uint d; uvec2 q; uint sc; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d  = uint(w.v[0]);
    r.q  = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    r.sc = uint(w.v[33u + (is >> 1)]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8], float sx) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint q = qw[l];
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint gidx = q & 511u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds_lo[gidx], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds_hi[gidx], sign8 >> 4);
        float dd = dot(w0, xr[2u * l]) + dot(w1, xr[2u * l + 1u]);
        if (l < 2u) sm0 += dd; else sm1 += dd;
    }
    return db0 * sm0 + db1 * sm1;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], float sx0, float sx1, out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint scb = (r.sc >> (8u * (is & 1u))) & 255u;
    float db0 = d * (0.5 + float(scb & 15u)) * 0.25;
    float db1 = d * (0.5 + float(scb >> 4)) * 0.25;
    uint qw[4] = uint[4](r.q.x & 0xFFFFu, r.q.x >> 16, r.q.y & 0xFFFFu, r.q.y >> 16);
    float sm0a = 0.0, sm1a = 0.0, sm0b = 0.0, sm1b = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint q = qw[l];
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint gidx = q & 511u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds_lo[gidx], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds_hi[gidx], sign8 >> 4);
        float d0 = dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        float d1 = dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
        if (l < 2u) { sm0a += d0; sm0b += d1; } else { sm1a += d0; sm1b += d1; }
    }
    v0 = db0 * sm0a + db1 * sm1a;
    v1 = db0 * sm0b + db1 * sm1b;
}
#elif IQ_KIND == 5 // IQ2_XXS (66 B = 33 u16): ONLY 2 loads instead of 5!
struct IqRaw { uint d; uvec2 qs; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    IqRaw r;
    r.d  = uint(W16(addr).v[0]);
    r.qs = U32V2A2(addr + uint64_t(2u + 8u * is)).v[0];
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8], float sx) {
    float d = unpackHalf2x16(r.d).x;
    uint q32 = r.qs.x;
    uint ss  = r.qs.y;
    float db = d * (0.5 + float(ss >> 28)) * 0.25;
    float sm = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = (q32 >> (8u * l)) & 255u;
        sm += dot(iq_unpack_signed4_fast(iq_lds_lo[qs], sign8 & 15u), xr[2u * l])
            + dot(iq_unpack_signed4_fast(iq_lds_hi[qs], sign8 >> 4), xr[2u * l + 1u]);
    }
    return db * sm;
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], float sx0, float sx1, out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint q32 = r.qs.x;
    uint ss  = r.qs.y;
    float db = d * (0.5 + float(ss >> 28)) * 0.25;
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sign7 = bitfieldExtract(ss, 7 * int(l), 7);
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uint qs = (q32 >> (8u * l)) & 255u;
        vec4 w0 = iq_unpack_signed4_fast(iq_lds_lo[qs], sign8 & 15u);
        vec4 w1 = iq_unpack_signed4_fast(iq_lds_hi[qs], sign8 >> 4);
        sm0 += dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        sm1 += dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
    }
    v0 = db * sm0;
    v1 = db * sm1;
}
#elif IQ_KIND == 6 // IQ1_S (50 B = 25 u16): f16 scale + qs/qh loads, 2-bit packed grid LUT
struct IqRaw { uint d; uint q32; uint qh; };
IqRaw iq_load_sub32(uint64_t addr, uint is) {
    W16 w = W16(addr);
    IqRaw r;
    r.d   = uint(w.v[0]);
    r.q32 = U32A2(addr + uint64_t(2u + 4u * is)).v[0];
    r.qh  = uint(w.v[17u + is]);
    return r;
}
float iq_eval_sub32(IqRaw r, uint is, vec4 xr[8], float sx) {
    float d = unpackHalf2x16(r.d).x;
    uint qh = r.qh;
    float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    uint q32 = r.q32;
    float sm = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint gidx = ((q32 >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8);
        uint pk = iq_pack[gidx >> 1u];
        uint entry = (gidx & 1u) != 0u ? (pk >> 16) : (pk & 0xffffu);
        uvec2 lo = iq_lds[entry & 255u];
        uvec2 hi = iq_lds[entry >> 8u];
        vec4 w0 = vec4(unpackHalf2x16(lo.x), unpackHalf2x16(lo.y));
        vec4 w1 = vec4(unpackHalf2x16(hi.x), unpackHalf2x16(hi.y));
        sm += dot(w0, xr[2u * l]) + dot(w1, xr[2u * l + 1u]);
    }
    return dl * (sm + delta * sx);
}
void iq_eval_sub32_2(IqRaw r, uint is, vec4 x0[8], vec4 x1[8], float sx0, float sx1, out float v0, out float v1) {
    float d = unpackHalf2x16(r.d).x;
    uint qh = r.qh;
    float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    uint q32 = r.q32;
    float sm0 = 0.0, sm1 = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint gidx = ((q32 >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8);
        uint pk = iq_pack[gidx >> 1u];
        uint entry = (gidx & 1u) != 0u ? (pk >> 16) : (pk & 0xffffu);
        uvec2 lo = iq_lds[entry & 255u];
        uvec2 hi = iq_lds[entry >> 8u];
        vec4 w0 = vec4(unpackHalf2x16(lo.x), unpackHalf2x16(lo.y));
        vec4 w1 = vec4(unpackHalf2x16(hi.x), unpackHalf2x16(hi.y));
        sm0 += dot(w0, x0[2u * l]) + dot(w1, x0[2u * l + 1u]);
        sm1 += dot(w0, x1[2u * l]) + dot(w1, x1[2u * l + 1u]);
    }
    v0 = dl * (sm0 + delta * sx0);
    v1 = dl * (sm1 + delta * sx1);
}
#endif
#endif
