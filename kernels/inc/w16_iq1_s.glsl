// IQ1_S (50 B / 256): f16 d, u8 qs[32], u16 qh[8].
#include "iq_lut.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, half_ = gg & 1u;
    U8Buf b = U8Buf(ra + uint64_t(50u * sb));
    float d = unpackHalf2x16(uint(W16(ra + uint64_t(50u * sb)).v[0])).x;
    uint qh = iq_u16(b, 34u + 2u * ib);
    precise float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * half_ + k;
        uint gidx = uint(b.v[2u + 4u * ib + l]) | (((qh >> (3u * l)) & 7u) << 8);
        uint pk = iq_lut_u32(p.lut, IQ1S_GRID_OFFSET, gidx >> 1);
        int g16 = int((pk >> (16u * (gidx & 1u))) & 0xffffu);
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            wq[8u * k + j] = dl * (float(bitfieldExtract(g16, 2 * int(j), 2)) + delta);
        }
    }
}
