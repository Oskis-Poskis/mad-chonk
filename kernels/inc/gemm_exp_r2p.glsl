// Nano routed-expert up GEMM with fused relu^2 epilogue: C[pair][m] = r2(Σ_k W_e[m][k] · B[pair][k])
// written as f16 tiles (the layout pack16 writes, read by the down GEMM), instead of a f32 matrix that
// a separate relu^2 kernel and pack16 would convert. Single f16 (SPLIT 0); the products are the same
// ones as inc/gemm_exp.glsl at SPLIT 0 / AHEAD / WAHEAD 0. The shared memory that held the decoded
// weight tile is reused after the k loop for the f32 accumulators (one tile per wave at a time).
// Workgroup (item, row tile of 64 rows) = 8 waves; wave w owns 16 rows and up to 4 pair tiles.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "wbuf.glsl"
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint AHEAD = 4u;
layout(push_constant, scalar) uniform P {
    uint64_t w;
    uint64_t w_stride;
    U32Buf items;
    uint64_t b;
    uint64_t c;
    uint row_bytes;
    uint K;
    uint c_stride;
    uint pad;
    uint64_t b_lo;
    uint64_t lut;
} p;
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer A16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer D128 { uvec4 v[]; };
const uint KS = 16u;
// 16 k-steps x 64 rows x 16 columns of f16 = 32 KB, packed as pairs (8 u32 per row-slice).
shared uint lds[KS * 64u * 8u];
#include "f16split.glsl"
float wq[16];
void w16(uint64_t ra, uint g);

#define DECODE_BLOCK(kb) \
        [[unroll]] for (uint j = 0u; j < 4u; j++) { \
            uint ks = (L % 4u) * 4u + j; \
            w16(ra, kb * KS + ks); \
            uint o = (ks * 64u + L / 4u) * 8u; \
            [[unroll]] for (uint i = 0u; i < 8u; i++) \
                lds[o + i] = h2(vec2(wq[2u * i], wq[2u * i + 1u])); \
        }

vec4 relu2(vec4 x) {
    vec4 t = 16.0 * tanh(x / 16.0);
    t = max(t, vec4(0.0));
    return t * t;
}

#define RUN_AHEAD(N) { \
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[N]; \
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> q[4][N]; \
    [[unroll]] for (uint i = 0u; i < N; i++) acc[i] = \
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0); \
    [[unroll]] for (uint j = 0u; j < 4u; j++) { \
        if (j < AHEAD) { \
            [[unroll]] for (uint i = 0u; i < N; i++) \
                coopMatLoad(q[j][i], B.v, bo[i] + j * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
        } \
    } \
    for (uint kb = 0u; kb < kg / KS; kb++) { \
        DECODE_BLOCK(kb) \
        barrier(); \
        for (uint k0 = 0u; k0 < KS; k0 += AHEAD) { \
            [[unroll]] for (uint j = 0u; j < 4u; j++) { \
                if (j < AHEAD) { \
                    uint ks = k0 + j; \
                    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am; \
                    coopMatLoad(am, lds, (ks * 64u + 16u * it) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor); \
                    uint nx = min(kb * KS + ks + AHEAD, kg - 1u); \
                    [[unroll]] for (uint i = 0u; i < N; i++) { \
                        acc[i] = coopMatMulAdd(am, q[j][i], acc[i]); \
                        coopMatLoad(q[j][i], B.v, bo[i] + nx * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
                    } \
                } \
            } \
        } \
        barrier(); \
    } \
    uint wbase = wave * 1024u, c = (L % 32u) / 2u, hf = L % 2u; \
    uint row_tiles = p.c_stride / 16u; \
    [[unroll]] for (uint i = 0u; i < N; i++) { \
        uint base = wbase + i * 256u; \
        coopMatStore(acc[i], lds, base, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
        subgroupBarrier(); /* the lanes read back words stored by other lanes of the wave */ \
        uint o = base + c * 16u + 8u * hf; \
        vec4 a0 = uintBitsToFloat(uvec4(lds[o], lds[o + 1u], lds[o + 2u], lds[o + 3u])); \
        vec4 a1 = uintBitsToFloat(uvec4(lds[o + 4u], lds[o + 5u], lds[o + 6u], lds[o + 7u])); \
        vec4 y0 = relu2(a0), y1 = relu2(a1); \
        uint qn = pq[i] + c; \
        uint e = ((qn >> 6) * row_tiles + (mt * 4u + it)) * 64u + (qn & 63u); \
        D128(p.c).v[2u * e + hf] = uvec4(h2(y0.xy), h2(y0.zw), h2(y1.xy), h2(y1.zw)); \
    } \
    return; \
}

void main() {
    uint item = gl_WorkGroupID.x, mt = gl_WorkGroupID.y;
    uint e = p.items.v[4u * item], first = p.items.v[4u * item + 1u];
    uint cnt = p.items.v[4u * item + 2u];
    if (cnt == 0u) return;
    uint L = gl_LocalInvocationIndex, wave = L / 32u;
    uint it = wave & 3u, pb = wave >> 2, npt = cnt / 16u;
    uint nacc = npt > pb ? (npt - pb + 1u) / 2u : 0u;
    uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(mt * 64u + L / 4u) * uint64_t(p.row_bytes);
    A16 B = A16(p.b);
    uint kg = p.K / 16u;
    uint pq[4], bo[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        pq[i] = first + 16u * (pb + 2u * i);
        bo[i] = (pq[i] / 64u) * kg * 1024u + ((pq[i] % 64u) / 16u) * 256u;
    }
    if (nacc == 1u) RUN_AHEAD(1u)
    if (nacc == 2u) RUN_AHEAD(2u)
    if (nacc == 3u) RUN_AHEAD(3u)
    if (nacc == 4u) RUN_AHEAD(4u)
    // waves without pair tiles must still decode their share of the weight block and join the
    // workgroup barriers inside the k loop
    for (uint kb = 0u; kb < kg / KS; kb++) {
        DECODE_BLOCK(kb)
        barrier();
        barrier();
    }
}
