#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
// Fast rows-walking routed expert kernel for K = 768 with W16 loads, branchless sign-XOR, AHEAD=2.
// K = 768 = 3 blocks of 256 = 24 sub-blocks of 32: one warp (32 lanes) per row, lanes 0..23 own a
// sub-block and lanes 24..31 are masked. 256 threads = 8 row streams.
layout(constant_id = 0) const uint NCOL = 1u;
layout(constant_id = 1) const uint FORM = 0u;
layout(constant_id = 2) const uint AHEAD = 2u;
layout(local_size_x = 256) in;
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
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer U64Buf { uint64_t v[]; };
#include "mvr_iq_fast_common.glsl"

float relu2_epilogue(float v) {
    float t = 16.0 * tanh(v / 16.0);
    t = max(t, 0.0);
    return t * t;
}

void main() {
    uint t = gl_LocalInvocationIndex;
    iq_init_lds(p.lut, t);

    uint bslot = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[bslot] : bslot;
    uint lane = t & 31u, stream = t >> 5;
    bool live = lane < 24u;
    uint j = min(lane, 23u);
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (bslot / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * j + g];
    float xs = iq_xsum(xr);

    barrier();

    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + 7u) / 8u;
    uint sb = j >> 3, is = j & 7u;
    uint64_t wbase = p.addr_tab != 0ul ? U64Buf(p.addr_tab).v[e] : p.w + uint64_t(e) * p.w_stride;
    uint64_t wa = wbase + uint64_t(IQ_BLK_BYTES * sb);

    for (uint i0 = 0u; i0 < iters; i0 += 2u) {
        uint row0 = r0 + stream + 8u * i0;
        uint row1 = row0 + 8u;
        uint rc0 = min(row0, p.rows - 1u);
        uint rc1 = min(row1, p.rows - 1u);
        IqRaw raw0 = iq_load_sub32(wa + uint64_t(rc0) * uint64_t(p.row_bytes), is);
        IqRaw raw1 = iq_load_sub32(wa + uint64_t(rc1) * uint64_t(p.row_bytes), is);

        float v0 = live && row0 < rend ? iq_eval_sub32(raw0, is, xr, xs) : 0.0;
        for (uint o = 16u; o > 0u; o >>= 1u) v0 += subgroupShuffleXor(v0, o);
        if (lane == 0u && row0 < rend) F32Buf(p.y).v[bslot * p.y_stride + row0] = relu2_epilogue(v0);

        if (i0 + 1u < iters) {
            float v1 = live && row1 < rend ? iq_eval_sub32(raw1, is, xr, xs) : 0.0;
            for (uint o = 16u; o > 0u; o >>= 1u) v1 += subgroupShuffleXor(v1, o);
            if (lane == 0u && row1 < rend) F32Buf(p.y).v[bslot * p.y_stride + row1] = relu2_epilogue(v1);
        }
    }
}
