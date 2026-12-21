// Rows-walking Q5_K mat-vec for K = 3072 with 96 lanes per row (three waves of 32 lanes, one
// 32-weight sub-block each) and two row streams per 192-thread workgroup. Each lane keeps its 32
// activations and their sum in registers across the rows of its stream; one 128-bit block header,
// the 128-bit high-bit row and two 128-bit nibble words per sub-block, reduced across the three
// waves through shared memory. `ROWS_RELU2` applies the soft-capped relu^2 epilogue on the store.
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#include "wbuf.glsl"
#include "kquant.glsl"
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
} p;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer XV4 { vec4 v[]; };
shared float pw[32u * 8u];
void main() {
    const uint LPR = 96u;
    const uint STREAMS = 2u;
    uint t = gl_LocalInvocationIndex;
    uint lane = t % LPR;
    uint stream = t / LPR;
    uint wave = t >> 5u;
    uint sbk = lane;
    vec4 xr[8];
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(p.x).v[8u * sbk + g];
    float xs = dot(vec4(1.0), xr[0]) + dot(vec4(1.0), xr[1]) + dot(vec4(1.0), xr[2])
             + dot(vec4(1.0), xr[3]) + dot(vec4(1.0), xr[4]) + dot(vec4(1.0), xr[5])
             + dot(vec4(1.0), xr[6]) + dot(vec4(1.0), xr[7]);
    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + STREAMS - 1u) / STREAMS;
    uint sb = sbk >> 3u, j = sbk & 7u, P = j >> 1u, sh = 4u * (j & 1u);
    uint64_t wa = p.w + uint64_t(176u * sb);
    for (uint i = 0u; i < iters; i++) {
        uint row = r0 + stream + STREAMS * i;
        float a = 0.0;
        if (row < rend) {
            W128 w = W128(wa + uint64_t(row) * uint64_t(p.row_bytes));
            uvec4 h = w.v[0], h0 = w.v[1], h1 = w.v[2], q0 = w.v[3u + 2u * P], q1 = w.v[4u + 2u * P];
            vec2 dm = unpackHalf2x16(h.x);
            uint sc[3] = uint[3](h.y, h.z, h.w);
            uvec2 sm = scale_min_k4(j, sc);
            uint qd[8] = uint[8](q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
            uint hd[8] = uint[8](h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w);
            float s = 0.0;
            [[unroll]] for (uint g = 0u; g < 8u; g++) {
                uint q = ((qd[g] >> sh) & 0x0F0F0F0Fu) | (((hd[g] >> j) & 0x01010101u) << 4);
                vec4 wv = vec4(q & 255u, (q >> 8) & 255u, (q >> 16) & 255u, q >> 24);
                s += dot(wv, xr[g]);
            }
            a = dm.x * float(sm.x) * s - dm.y * float(sm.y) * xs;
        }
        for (uint o = 16u; o > 0u; o >>= 1u) a += subgroupShuffleXor(a, o);
        if ((t & 31u) == 0u) pw[i * 8u + wave] = a;
    }
    barrier();
    uint row = r0 + t;
    if (row < rend) {
        uint off = (t / STREAMS) * 8u + 3u * (t % STREAMS);
        float v = pw[off] + pw[off + 1u] + pw[off + 2u];
#ifdef ROWS_RELU2
        float t2 = 16.0 * tanh(v / 16.0);
        t2 = max(t2, 0.0);
        v = t2 * t2;
#endif
        F32Buf(p.y).v[row] = v;
    }
}
