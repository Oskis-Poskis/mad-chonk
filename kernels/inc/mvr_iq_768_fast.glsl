#include "common.glsl"
#include "iq_lut.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
// Fast rows-walking routed expert kernel for K = 768 (3 blocks of 256 = 24 sub-blocks).
// A warp handles 4 rows at once: 4 row groups of 8 lanes, each lane owns one sub-block per
// 256-block and walks the 3 blocks, so all 32 lanes are active (the old 1-row-per-warp form
// left 8 of 32 lanes masked). 8 warps = 32 rows per round. Lane 0 of each 8-lane group
// writes one row, so the epilogue runs once per 4 rows.
layout(constant_id = 0) const uint NCOL = 1u;
layout(constant_id = 1) const uint FORM = 0u;
layout(constant_id = 2) const uint AHEAD = 2u;
layout(constant_id = 3) const uint RPG = 32u;
layout(constant_id = 4) const uint X_DIV = 1u;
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
    uint rowgrp = lane >> 3, sl = lane & 7u;

    uint64_t xa = p.x + uint64_t(4u * iq_xslot(bslot, X_DIV) * p.x_stride);
    uint r0 = gl_WorkGroupID.x * RPG, rend = min(p.rows, r0 + RPG);
    uint64_t wbase = p.addr_tab != 0ul ? U64Buf(p.addr_tab).v[e] : p.w + uint64_t(e) * p.w_stride;

    barrier();

    for (uint base = r0 + 4u * stream; base < rend; base += 32u) {
        uint row = base + rowgrp;
        uint rc = min(row, p.rows - 1u);
        uint64_t wrow = wbase + uint64_t(rc) * uint64_t(p.row_bytes);
        float acc = 0.0;
        [[unroll]] for (uint b = 0u; b < 3u; b++) {
            vec4 xr[8];
            [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[64u * b + 8u * sl + g];
            IqRaw raw = iq_load_sub32(wrow + uint64_t(IQ_BLK_BYTES * b), sl);
            acc += iq_eval_sub32(raw, sl, xr, 0.0);
        }
        acc += subgroupShuffleXor(acc, 1u);
        acc += subgroupShuffleXor(acc, 2u);
        acc += subgroupShuffleXor(acc, 4u);
        if (sl == 0u && row < rend) {
            F32Buf(p.y).v[bslot * p.y_stride + row] = relu2_epilogue(acc);
        }
    }
}
