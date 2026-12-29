#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
// Fast rows-walking dense mat-vec for K = 3072 (12 blocks of 256 = 96 sub-blocks of 32):
// 96 lanes (3 waves) per row and 2 row streams per 192-thread workgroup, AHEAD = 2 rows.
// Each lane keeps its 32 activations in registers while walking down the rows; the IQ LUT
// (and sign-mask table) is unpacked into shared memory once per workgroup.
#define ITER_MAX 32u
layout(constant_id = 0) const uint NCOL = 1u;
layout(local_size_x = 192) in;
layout(push_constant, scalar) uniform P {
    uint64_t w;
    uint64_t x;
    uint64_t y;
    uint row_bytes;
    uint units;
    uint rows;
    uint x_div;
    uint64_t ids;
    uint64_t w_stride;
    uint x_stride;
    uint y_stride;
    uint x_col;
    uint y_col;
    uint64_t lut;
    uint64_t addr_tab;
} p;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer XV4 { vec4 v[]; };
shared float pw[ITER_MAX * 8u];
#include "mvr_iq_fast_common.glsl"

void main() {
    if (NCOL != 1u) return;
    uint t = gl_LocalInvocationIndex;
    iq_init_lds(p.lut, t);
    uint sbk = t % 96u, stream = t / 96u, wave = t >> 5u;
    vec4 xr[8];
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(p.x).v[8u * sbk + g];
    float xs = iq_xsum(xr);
    barrier();

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 1u) / 2u;
    uint sb = sbk >> 3u, is = sbk & 7u;
    uint64_t wa = p.w + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i0 = 0u; i0 < iters; i0 += 2u) {
        uint row0 = r0 + stream + 2u * i0;
        uint row1 = row0 + 2u;
        uint rc0 = min(row0, p.rows - 1u);
        uint rc1 = min(row1, p.rows - 1u);
        IqRaw raw0 = iq_load_sub32(wa + uint64_t(rc0) * uint64_t(p.row_bytes), is);
        IqRaw raw1 = iq_load_sub32(wa + uint64_t(rc1) * uint64_t(p.row_bytes), is);
        float v0 = row0 < rend ? iq_eval_sub32(raw0, is, xr, xs) : 0.0;
        for (uint o = 16u; o > 0u; o >>= 1u) v0 += subgroupShuffleXor(v0, o);
        if ((t & 31u) == 0u) pw[i0 * 8u + wave] = v0;
        if (i0 + 1u < iters) {
            float v1 = row1 < rend ? iq_eval_sub32(raw1, is, xr, xs) : 0.0;
            for (uint o = 16u; o > 0u; o >>= 1u) v1 += subgroupShuffleXor(v1, o);
            if ((t & 31u) == 0u) pw[(i0 + 1u) * 8u + wave] = v1;
        }
    }
    barrier();
    uint row = r0 + t;
    if (t < rpg && row < rend) {
        uint off = (t >> 1u) * 8u + 3u * (t & 1u);
        F32Buf(p.y).v[row] = pw[off] + pw[off + 1u] + pw[off + 2u];
    }
}
