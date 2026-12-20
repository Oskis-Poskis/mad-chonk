// Helpers for IQ1/IQ2/IQ3 lattice grid LUT (29,696-byte vk_iq_grids buffer, quant::iq_tables).
#ifndef IQ_LUT_GLSL
#define IQ_LUT_GLSL
#include "wbuf.glsl"

#define IQ1S_GRID_OFFSET   0ul
#define IQ1S_GRID_GPU_OFFSET 4096ul
#define IQ2XXS_GRID_OFFSET 12288ul
#define IQ2XS_GRID_OFFSET  14336ul
#define IQ2S_GRID_OFFSET   18432ul
#define IQ3XXS_GRID_OFFSET 26624ul
#define IQ3S_GRID_OFFSET   27648ul
#define F16_IQ3S_GRID_OFFSET 29696ul
#define F16_IQ3XXS_GRID_OFFSET 33792ul
#define F16_IQ2XXS_GRID_OFFSET 35840ul
#define F16_IQ2XS_GRID_OFFSET 39936ul
#define F16_IQ2S_GRID_OFFSET 48128ul
#define F16_IQ1S_GRID_OFFSET 64512ul
#define F16_SIGN_MASK_OFFSET 97280ul

uint iq_lut_u32(uint64_t lut, uint64_t byte_off, uint idx) {
    return W32(lut + byte_off).v[idx];
}

uvec2 iq_lut_u64(uint64_t lut, uint64_t byte_off, uint idx) {
    W32 t = W32(lut + byte_off);
    return uvec2(t.v[2u * idx], t.v[2u * idx + 1u]);
}

// 4 or 8 positive f16 grid values (F16_* offsets) and the sign mask of 8 weights.
uvec2 iq_lut_f16x4(uint64_t lut, uint64_t byte_off, uint idx) {
    return W64(lut + byte_off).v[idx];
}
uvec4 iq_lut_f16x8(uint64_t lut, uint64_t byte_off, uint idx) {
    return W128(lut + byte_off).v[idx];
}
uvec4 iq_sign_mask(uint64_t lut, uint sign8) {
    return W128(lut + F16_SIGN_MASK_OFFSET).v[sign8];
}

uint iq_u16(U8Buf b, uint off) {
    return uint(b.v[off]) | (uint(b.v[off + 1u]) << 8);
}

uint iq_u32(U8Buf b, uint off) {
    return uint(b.v[off]) | (uint(b.v[off + 1u]) << 8)
         | (uint(b.v[off + 2u]) << 16) | (uint(b.v[off + 3u]) << 24);
}

vec4 iq_unpack_signed4(uint grid_u32, uint sign4) {
    return vec4(
        float(grid_u32 & 255u) * ((sign4 & 1u) != 0u ? -1.0 : 1.0),
        float((grid_u32 >> 8) & 255u) * ((sign4 & 2u) != 0u ? -1.0 : 1.0),
        float((grid_u32 >> 16) & 255u) * ((sign4 & 4u) != 0u ? -1.0 : 1.0),
        float((grid_u32 >> 24) & 255u) * ((sign4 & 8u) != 0u ? -1.0 : 1.0)
    );
}
#endif
