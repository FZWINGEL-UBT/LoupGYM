#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace am {

constexpr int KNOTS = 4; // 4 pair-specific knots per neighbor species
constexpr int MAX_S = 3; // 3 species (Sr, Ti, O) -> 12 total channels (8 active via mask/weights)
constexpr int C_TOT = MAX_S * KNOTS; // 12

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}

__device__ __forceinline__ void hmma_m16n8k16_f32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// 1-term FP16 16x8x16 HMMA from shared memory FP32 tiles
__device__ __forceinline__ void warp_hmma_16x8x16_1term(
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc,
    bool accumulate, int lane) {
    int group = lane >> 2, tid = lane & 3;
    int r0 = group, r1 = group + 8;
    int k0 = 2 * tid, k1 = 2 * tid + 8;

    uint32_t a0 = pack_h2(__float2half(A[r0 * lda + k0]), __float2half(A[r0 * lda + k0 + 1]));
    uint32_t a1 = pack_h2(__float2half(A[r1 * lda + k0]), __float2half(A[r1 * lda + k0 + 1]));
    uint32_t a2 = pack_h2(__float2half(A[r0 * lda + k1]), __float2half(A[r0 * lda + k1 + 1]));
    uint32_t a3 = pack_h2(__float2half(A[r1 * lda + k1]), __float2half(A[r1 * lda + k1 + 1]));

    uint32_t b0 = pack_h2(__float2half(B[k0 * ldb + group]), __float2half(B[(k0 + 1) * ldb + group]));
    uint32_t b1 = pack_h2(__float2half(B[k1 * ldb + group]), __float2half(B[(k1 + 1) * ldb + group]));

    float c0 = accumulate ? C[r0 * ldc + 2 * tid] : 0.0f;
    float c1 = accumulate ? C[r0 * ldc + 2 * tid + 1] : 0.0f;
    float c2 = accumulate ? C[r1 * ldc + 2 * tid] : 0.0f;
    float c3 = accumulate ? C[r1 * ldc + 2 * tid + 1] : 0.0f;

    hmma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);

    C[r0 * ldc + 2 * tid]     = c0;
    C[r0 * ldc + 2 * tid + 1] = c1;
    C[r1 * ldc + 2 * tid]     = c2;
    C[r1 * ldc + 2 * tid + 1] = c3;
}

// 3-term compensated FP16 16x8x16 HMMA (shift = 6)
__device__ __forceinline__ void warp_hmma_16x8x16_3term(
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc,
    bool accumulate, int lane) {
    int group = lane >> 2, tid = lane & 3;
    int r0 = group, r1 = group + 8;
    int k0 = 2 * tid, k1 = 2 * tid + 8;

    float fa[8] = {
        A[r0 * lda + k0], A[r0 * lda + k0 + 1],
        A[r1 * lda + k0], A[r1 * lda + k0 + 1],
        A[r0 * lda + k1], A[r0 * lda + k1 + 1],
        A[r1 * lda + k1], A[r1 * lda + k1 + 1]
    };
    float fb[4] = {
        B[k0 * ldb + group], B[(k0 + 1) * ldb + group],
        B[k1 * ldb + group], B[(k1 + 1) * ldb + group]
    };

    __half ah[8], al[8], ah_dn[8], bh[4], bl[4], bh_dn[4];
    constexpr float UP = 64.0f, DN = 0.015625f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ah[i] = __float2half(fa[i]);
        al[i] = __float2half((fa[i] - __half2float(ah[i])) * UP);
        ah_dn[i] = __float2half(fa[i] * DN);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bh[i] = __float2half(fb[i]);
        bl[i] = __float2half((fb[i] - __half2float(bh[i])) * UP);
        bh_dn[i] = __float2half(fb[i] * DN);
    }

    float c0 = accumulate ? C[r0 * ldc + 2 * tid] : 0.0f;
    float c1 = accumulate ? C[r0 * ldc + 2 * tid + 1] : 0.0f;
    float c2 = accumulate ? C[r1 * ldc + 2 * tid] : 0.0f;
    float c3 = accumulate ? C[r1 * ldc + 2 * tid + 1] : 0.0f;

    hmma_m16n8k16_f32(c0, c1, c2, c3,
        pack_h2(ah[0], ah[1]), pack_h2(ah[2], ah[3]), pack_h2(ah[4], ah[5]), pack_h2(ah[6], ah[7]),
        pack_h2(bh[0], bh[1]), pack_h2(bh[2], bh[3]), c0, c1, c2, c3);
    hmma_m16n8k16_f32(c0, c1, c2, c3,
        pack_h2(al[0], al[1]), pack_h2(al[2], al[3]), pack_h2(al[4], al[5]), pack_h2(al[6], al[7]),
        pack_h2(bh_dn[0], bh_dn[1]), pack_h2(bh_dn[2], bh_dn[3]), c0, c1, c2, c3);
    hmma_m16n8k16_f32(c0, c1, c2, c3,
        pack_h2(ah_dn[0], ah_dn[1]), pack_h2(ah_dn[2], ah_dn[3]), pack_h2(ah_dn[4], ah_dn[5]), pack_h2(ah_dn[6], ah_dn[7]),
        pack_h2(bl[0], bl[1]), pack_h2(bl[2], bl[3]), c0, c1, c2, c3);

    C[r0 * ldc + 2 * tid]     = c0;
    C[r0 * ldc + 2 * tid + 1] = c1;
    C[r1 * ldc + 2 * tid]     = c2;
    C[r1 * ldc + 2 * tid + 1] = c3;
}

struct GraphCSR {
    int N, S, E;
    const int *src;          // [E]
    const int *dst;          // [E]
    const int *dst_sp;       // [E]
    const int *shift;        // [E * 3]
    const int *dst_packed;   // [E]: (sp << 28) | dst
    const int *shift_packed; // [E]: 3x int8 packed into int32
    const int *atom_sp_off;  // [N * S + 1]
    const int *in_off;       // [N + 1]
    const int *in_edge_idx;  // [E]
};

struct ModelParams {
    int S;
    double L_scale;          // 4.0 A
    double inv_L;            // 0.25 A^-1
    // Pair-specific knots & scales: [S, S, 4] and offsets o_cz: [S, S]
    const float *o_f32;      // [S, S]
    const float *b_f32;      // [S, S, 4]  (b_a = alpha_a - o_cz)
    const float *d_f32;      // [S, S, 4]  (d_a = 2^round(-3 log2 alpha_a))
    // Linear + quadratic weights per center species: [S, 12] and [S, 12, 12]
    const float *c_f32;      // [S, 12]
    const float *K0_f32;     // [S, 12, 12] (symmetric)
    const float *K1_f32;     // [S, 12, 12] (symmetric)
    const float *K2_f32;     // [S, 12, 12] (symmetric)

    const double *o_f64;
    const double *b_f64;
    const double *d_f64;
    const double *c_f64;
    const double *K0_f64;
    const double *K1_f64;
    const double *K2_f64;
};

struct Workspace {
    float *x_t_all_f32;      // [E * 4] (x0, x1, x2, t)
    float *D_all_f32;        // [N * 12 * 16]
    float *g_all_f32;        // [E * 3]
    float *F_out_f32;        // [N * 3]
    float *totals_f32;       // [N * 10]
    float *E_out_f32;        // [1]
    float *virial_out_f32;   // [9]

    double *g_all_f64;
    double *F_out_f64;
    double *totals_f64;
    double *E_out_f64;
    double *virial_out_f64;
};

void launch_am_tc_1term(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

void launch_am_tc_3term(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

void launch_am_fast(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

void launch_am_ultra(
    const ModelParams &params, const GraphCSR &graph,
    const float *r_f32, const float *H_f32, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

void launch_am_ref64(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

} // namespace am
