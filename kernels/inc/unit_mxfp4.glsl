// MXFP4 {u8 e; u8 qs[16]} = 17 B per 32 weights. Unit = 4 blocks = 128 weights = 68 B = 17 aligned u32
// (rows of K ≥ 128 are a multiple of 68 B, so every unit is 4-byte aligned).
// Elements 0..15 are the low nibbles of the 16 bytes, 16..31 the high nibbles; the E8M0 scale byte e gives
// 2^(e-128) (denormal range for e < 2), E2M1 codes via the table (code 8 = 0, as quant::deq_mxfp4).
// Unit decoder: weights are decoded once, then dotted with every column (`x4c(c, i)`, results in `ud[c]`).
#include "wbuf.glsl"
const float KV[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
void unit_dots(uint64_t ra, uint u) {
    W32 w = W32(ra + uint64_t(68u * u));
    uint q[17];
    [[unroll]] for (uint i = 0u; i < 17u; i++) q[i] = w.v[i];
    float r[NCOL];
    [[unroll]] for (uint c = 0u; c < NCOL; c++) r[c] = 0.0;
    [[unroll]] for (uint b = 0u; b < 4u; b++) {
        uint base = 17u * b; // byte offset of the block
        uint e = (q[base >> 2] >> (8u * (base & 3u))) & 0xFFu;
        float d = e < 2u ? uintBitsToFloat(0x00200000u << e) : uintBitsToFloat((e - 1u) << 23);
        float s[NCOL];
        [[unroll]] for (uint c = 0u; c < NCOL; c++) s[c] = 0.0;
        [[unroll]] for (uint g = 0u; g < 4u; g++) {
            vec4 lo, hi;
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                uint byte = base + 1u + 4u * g + j;
                uint v = (q[byte >> 2] >> (8u * (byte & 3u))) & 0xFFu;
                lo[j] = KV[v & 15u];
                hi[j] = KV[v >> 4];
            }
            [[unroll]] for (uint c = 0u; c < NCOL; c++)
                s[c] += dot(lo, x4c(c, 32u * u + 8u * b + g)) + dot(hi, x4c(c, 32u * u + 8u * b + 4u + g));
        }
        [[unroll]] for (uint c = 0u; c < NCOL; c++) r[c] += d * s[c];
    }
    [[unroll]] for (uint c = 0u; c < NCOL; c++) ud[c] = r[c];
}
