// IQ1_M (56 B / 256): u8 qs[32], u8 qh[16], u16 scales[4].
#include "iq_lut.glsl"
#ifdef W16_RAW
// Prefetch the words needed for 4 consecutive groups g0 .. g0 + 3 (g0 multiple of 4: same
// super-block, same 8-byte scale field, 8 bytes of qs and 4 bytes of qh).
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, gl = g0 & 15u;
    uint64_t base = ra + uint64_t(56u * sb);
    uvec2 sc = W64A2(base + 48ul).v[0];
    r[0] = sc.x;
    r[1] = sc.y;
    uvec2 qs = W64A2(base + uint64_t(2u * gl)).v[0];
    r[2] = qs.x;
    r[3] = qs.y;
    r[4] = W32A2(base + uint64_t(32u + gl)).v[0];
}
void w16_from(uint r[W16_RAW], uint g) {
    uint ib64 = (g & 15u) >> 2, q = g & 3u;
    uint dbits = ((r[0] >> 12) & 15u) | (((r[0] >> 28) & 15u) << 4)
               | (((r[1] >> 12) & 15u) << 8) | (((r[1] >> 28) & 15u) << 12);
    float d = unpackHalf2x16(dbits).x;
    uint sw = ib64 < 2u ? r[0] : r[1];
    uint scw = (sw >> (16u * (ib64 & 1u))) & 0xffffu;
    precise float dl = d * float(2u * bitfieldExtract(scw, 3 * int(q), 3) + 1u);
    uint qhb = (r[4] >> (8u * q)) & 255u;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint qn = (qhb >> (4u * k)) & 15u;
        float delta = (qn & 8u) != 0u ? -0.125 : 0.125;
        uint j = 2u * q + k;
        uint qb = (r[2u + (j >> 2)] >> (8u * (j & 3u))) & 255u;
        uint gidx = qb | ((qn & 7u) << 8);
        uint pk = iq_lut_u32(p.lut, IQ1S_GRID_OFFSET, gidx >> 1);
        int g16 = int((pk >> (16u * (gidx & 1u))) & 0xffffu);
        [[unroll]] for (uint i = 0u; i < 8u; i++) {
            wq[8u * k + i] = dl * (float(bitfieldExtract(g16, 2 * int(i), 2)) + delta);
        }
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib16 = g & 15u, ib64 = ib16 >> 2;
    U8Buf b = U8Buf(ra + uint64_t(56u * sb));
    uint s0 = iq_u16(b, 48u), s1 = iq_u16(b, 50u), s2 = iq_u16(b, 52u), s3 = iq_u16(b, 54u);
    uint dbits = ((s0 >> 12) & 15u) | (((s1 >> 12) & 15u) << 4)
               | (((s2 >> 12) & 15u) << 8) | (((s3 >> 12) & 15u) << 12);
    float d = unpackHalf2x16(dbits).x;
    uint scw = iq_u16(b, 48u + 2u * ib64);
    precise float dl = d * float(2u * bitfieldExtract(scw, 3 * int(ib16 & 3u), 3) + 1u);
    uint qhb = uint(b.v[32u + ib16]);
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint qn = (qhb >> (4u * k)) & 15u;
        float delta = (qn & 8u) != 0u ? -0.125 : 0.125;
        uint gidx = uint(b.v[2u * ib16 + k]) | ((qn & 7u) << 8);
        uint pk = iq_lut_u32(p.lut, IQ1S_GRID_OFFSET, gidx >> 1);
        int g16 = int((pk >> (16u * (gidx & 1u))) & 0xffffu);
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            wq[8u * k + j] = dl * (float(bitfieldExtract(g16, 2 * int(j), 2)) + delta);
        }
    }
}
