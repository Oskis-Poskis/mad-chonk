// IQ1_S (50 B / 256): f16 d, u8 qs[32], u16 qh[8]. Pre-unpacked signed f16 grid.
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, half_ = gg & 1u;
    U8Buf b = U8Buf(ra + uint64_t(50u * sb));
    float d = unpackHalf2x16(uint(W16(ra + uint64_t(50u * sb)).v[0])).x;
    uint qh = iq_u16(b, 34u + 2u * ib);
    precise float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    vec4 dv = vec4(delta);
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * half_ + k;
        uint gidx = uint(b.v[2u + 4u * ib + l]) | (((qh >> (3u * l)) & 7u) << 8);
        uvec4 gr = iq_lut_f16x8(p.lut, F16_IQ1S_GRID_OFFSET, gidx);
        vec4 v0 = vec4(unpackHalf2x16(gr.x), unpackHalf2x16(gr.y)) + dv;
        vec4 v1 = vec4(unpackHalf2x16(gr.z), unpackHalf2x16(gr.w)) + dv;
        wq[8u * k + 0u] = dl * v0.x; wq[8u * k + 1u] = dl * v0.y;
        wq[8u * k + 2u] = dl * v0.z; wq[8u * k + 3u] = dl * v0.w;
        wq[8u * k + 4u] = dl * v1.x; wq[8u * k + 5u] = dl * v1.y;
        wq[8u * k + 6u] = dl * v1.z; wq[8u * k + 7u] = dl * v1.w;
    }
}
