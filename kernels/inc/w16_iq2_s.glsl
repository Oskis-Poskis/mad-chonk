// IQ2_S (82 B / 256): f16 d, u8 qs[32], u8 signs[32], u8 qh[8], u8 scales[8].
#include "iq_lut.glsl"
#ifdef W16_RAW
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, is0 = (g0 & 15u) >> 1;
    uint64_t base = ra + uint64_t(82u * sb);
    uint d16 = uint(W16(base).v[0]);
    uint qh01 = uint(W16(base + uint64_t(66u + is0)).v[0]);
    r[0] = d16 | (qh01 << 16);
    uvec2 q2 = W64A2(base + uint64_t(2u + 4u * is0)).v[0];
    r[1] = q2.x; r[2] = q2.y;
    uvec2 s2 = W64A2(base + uint64_t(34u + 4u * is0)).v[0];
    r[3] = s2.x; r[4] = s2.y;
    r[5] = uint(W16(base + uint64_t(74u + is0)).v[0]);
}
void w16_from(uint r[W16_RAW], uint g) {
    uint sub = g & 3u, is_odd = sub >> 1, half_ = sub & 1u;
    float d = unpackHalf2x16(r[0] & 0xFFFFu).x;
    uint qh = (r[0] >> (16u + 8u * is_odd)) & 255u;
    uint scb = (r[5] >> (8u * is_odd)) & 255u;
    uint sc = half_ == 0u ? (scb & 15u) : (scb >> 4);
    precise float db = d * (0.5 + float(sc)) * 0.25;
    uint qw = is_odd == 0u ? r[1] : r[2];
    uint sw = is_odd == 0u ? r[3] : r[4];
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint gidx = bitfieldExtract(qw, 8 * int(l), 8) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = bitfieldExtract(sw, 8 * int(l), 8);
        uvec4 gr = iq_lut_f16x8(p.lut, F16_IQ2S_GRID_OFFSET, gidx) ^ iq_sign_mask(p.lut, sign8);
        wq[8u * k + 0u] = db * unpackHalf2x16(gr.x).x; wq[8u * k + 1u] = db * unpackHalf2x16(gr.x).y;
        wq[8u * k + 2u] = db * unpackHalf2x16(gr.y).x; wq[8u * k + 3u] = db * unpackHalf2x16(gr.y).y;
        wq[8u * k + 4u] = db * unpackHalf2x16(gr.z).x; wq[8u * k + 5u] = db * unpackHalf2x16(gr.z).y;
        wq[8u * k + 6u] = db * unpackHalf2x16(gr.w).x; wq[8u * k + 7u] = db * unpackHalf2x16(gr.w).y;
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    uint64_t base = ra + uint64_t(82u * sb);
    U8Buf b = U8Buf(base);
    float d = unpackHalf2x16(uint(W16(base).v[0])).x;
    uint scb = uint(b.v[74u + is]);
    uint sc = half_ == 0u ? (scb & 15u) : (scb >> 4);
    precise float db = d * (0.5 + float(sc)) * 0.25;
    uint qh = uint(b.v[66u + is]);
    uint qw = W32A2(base + uint64_t(2u + 4u * is)).v[0];
    uint sw = W32A2(base + uint64_t(34u + 4u * is)).v[0];
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = half_ * 2u + k;
        uint gidx = bitfieldExtract(qw, 8 * int(l), 8) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sign8 = bitfieldExtract(sw, 8 * int(l), 8);
        uvec4 gr = iq_lut_f16x8(p.lut, F16_IQ2S_GRID_OFFSET, gidx) ^ iq_sign_mask(p.lut, sign8);
        wq[8u * k + 0u] = db * unpackHalf2x16(gr.x).x; wq[8u * k + 1u] = db * unpackHalf2x16(gr.x).y;
        wq[8u * k + 2u] = db * unpackHalf2x16(gr.y).x; wq[8u * k + 3u] = db * unpackHalf2x16(gr.y).y;
        wq[8u * k + 4u] = db * unpackHalf2x16(gr.z).x; wq[8u * k + 5u] = db * unpackHalf2x16(gr.z).y;
        wq[8u * k + 6u] = db * unpackHalf2x16(gr.w).x; wq[8u * k + 7u] = db * unpackHalf2x16(gr.w).y;
    }
}
