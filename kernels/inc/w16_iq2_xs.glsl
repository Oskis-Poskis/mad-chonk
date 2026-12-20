// IQ2_XS (74 B / 256): f16 d, u16 qs[32] (9 grid bits + 7 sign bits), u8 scales[8].
#include "iq_lut.glsl"
#ifdef W16_RAW
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, is0 = (g0 & 15u) >> 1;
    uint64_t base = ra + uint64_t(74u * sb);
    uint d16 = uint(W16(base).v[0]);
    uint sc01 = uint(W16(base + uint64_t(66u + is0)).v[0]);
    r[0] = d16 | (sc01 << 16);
    uvec4 q4 = W128A2(base + uint64_t(2u + 8u * is0)).v[0];
    r[1] = q4.x; r[2] = q4.y; r[3] = q4.z; r[4] = q4.w;
}
void w16_from(uint r[W16_RAW], uint g) {
    uint sub = g & 3u, is_odd = sub >> 1, half_ = sub & 1u;
    float d = unpackHalf2x16(r[0] & 0xFFFFu).x;
    uint scb = (r[0] >> (16u + 8u * is_odd)) & 255u;
    uint sc = half_ == 0u ? (scb & 15u) : (scb >> 4);
    precise float db = d * (0.5 + float(sc)) * 0.25;
    uint qw = r[1u + sub];
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint q = bitfieldExtract(qw, 16 * int(k), 16);
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uvec4 gr = iq_lut_f16x8(p.lut, F16_IQ2XS_GRID_OFFSET, q & 511u) ^ iq_sign_mask(p.lut, sign8);
        wq[8u * k + 0u] = db * unpackHalf2x16(gr.x).x; wq[8u * k + 1u] = db * unpackHalf2x16(gr.x).y;
        wq[8u * k + 2u] = db * unpackHalf2x16(gr.y).x; wq[8u * k + 3u] = db * unpackHalf2x16(gr.y).y;
        wq[8u * k + 4u] = db * unpackHalf2x16(gr.z).x; wq[8u * k + 5u] = db * unpackHalf2x16(gr.z).y;
        wq[8u * k + 6u] = db * unpackHalf2x16(gr.w).x; wq[8u * k + 7u] = db * unpackHalf2x16(gr.w).y;
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, is = gg >> 1, half_ = gg & 1u;
    uint64_t base = ra + uint64_t(74u * sb);
    float d = unpackHalf2x16(uint(W16(base).v[0])).x;
    uint scb = uint(U8Buf(base).v[66u + is]);
    uint sc = half_ == 0u ? (scb & 15u) : (scb >> 4);
    precise float db = d * (0.5 + float(sc)) * 0.25;
    uint qw = W32A2(base + uint64_t(2u + 8u * is + 4u * half_)).v[0];
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint q = bitfieldExtract(qw, 16 * int(k), 16);
        uint sign7 = q >> 9;
        uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7);
        uvec4 gr = iq_lut_f16x8(p.lut, F16_IQ2XS_GRID_OFFSET, q & 511u) ^ iq_sign_mask(p.lut, sign8);
        wq[8u * k + 0u] = db * unpackHalf2x16(gr.x).x; wq[8u * k + 1u] = db * unpackHalf2x16(gr.x).y;
        wq[8u * k + 2u] = db * unpackHalf2x16(gr.y).x; wq[8u * k + 3u] = db * unpackHalf2x16(gr.y).y;
        wq[8u * k + 4u] = db * unpackHalf2x16(gr.z).x; wq[8u * k + 5u] = db * unpackHalf2x16(gr.z).y;
        wq[8u * k + 6u] = db * unpackHalf2x16(gr.w).x; wq[8u * k + 7u] = db * unpackHalf2x16(gr.w).y;
    }
}
