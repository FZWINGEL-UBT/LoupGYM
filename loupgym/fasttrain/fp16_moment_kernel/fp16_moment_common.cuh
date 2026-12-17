#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace fp16m {

// J matrix: d(u^3 q)/ds = u^2 J q
__device__ __constant__ float c_J_F32[16] = {
    -1.0f, -2.0f,  2.0f, -2.0f,
     3.0f, -6.0f,  0.0f,  0.0f,
     0.0f,  0.0f, -5.0f,  0.0f,
     0.0f,  0.0f,  0.0f, -6.0f
};

__device__ __constant__ double c_J_F64[16] = {
    -1.0, -2.0,  2.0, -2.0,
     3.0, -6.0,  0.0,  0.0,
     0.0,  0.0, -5.0,  0.0,
     0.0,  0.0,  0.0, -6.0
};

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}

// Warp-level FP16->FP32 m16n8k16 HMMA primitive.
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

// Compensated 3-term Split-FP16 16x8x16 GEMM from shared memory FP32 tiles:
// C[16, 8] += A[16, 16] * B[16, 8] (row-major A with stride lda, row-major B with stride ldb)
// Uses shift = 6 (64.0f / 0.015625f) matching FP16MomentKit/robust.py (SplitWeights).
__device__ __forceinline__ void warp_hmma_16x8x16_split_smem(
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc,
    bool accumulate, int lane) {

    int group = lane >> 2;
    int tid = lane & 3;
    int r0 = group;
    int r1 = group + 8;
    int k0 = 2 * tid;
    int k1 = 2 * tid + 8;

    // Load A values (8 floats per lane) and split into hi + lo
    float fa[8] = {
        A[r0 * lda + k0],     A[r0 * lda + k0 + 1],
        A[r1 * lda + k0],     A[r1 * lda + k0 + 1],
        A[r0 * lda + k1],     A[r0 * lda + k1 + 1],
        A[r1 * lda + k1],     A[r1 * lda + k1 + 1]
    };
    float fb[4] = {
        B[k0 * ldb + group],     B[(k0 + 1) * ldb + group],
        B[k1 * ldb + group],     B[(k1 + 1) * ldb + group]
    };

    __half ah[8], al[8], ah_dn[8];
    __half bh[4], bl[4], bh_dn[4];

    constexpr float UP = 64.0f;
    constexpr float DN = 0.015625f; // 2^-6

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ah[i] = __float2half(fa[i]);
        float rem = fa[i] - __half2float(ah[i]);
        al[i] = __float2half(rem * UP);
        ah_dn[i] = __float2half(fa[i] * DN);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bh[i] = __float2half(fb[i]);
        float rem = fb[i] - __half2float(bh[i]);
        bl[i] = __float2half(rem * UP);
        bh_dn[i] = __float2half(fb[i] * DN);
    }

    float c0 = accumulate ? C[r0 * ldc + 2 * tid] : 0.0f;
    float c1 = accumulate ? C[r0 * ldc + 2 * tid + 1] : 0.0f;
    float c2 = accumulate ? C[r1 * ldc + 2 * tid] : 0.0f;
    float c3 = accumulate ? C[r1 * ldc + 2 * tid + 1] : 0.0f;

    // 1. A_H * B_H
    hmma_m16n8k16_f32(
        c0, c1, c2, c3,
        pack_h2(ah[0], ah[1]), pack_h2(ah[2], ah[3]),
        pack_h2(ah[4], ah[5]), pack_h2(ah[6], ah[7]),
        pack_h2(bh[0], bh[1]), pack_h2(bh[2], bh[3]),
        c0, c1, c2, c3);

    // 2. (2^6 A_L) * (2^-6 B_H)
    hmma_m16n8k16_f32(
        c0, c1, c2, c3,
        pack_h2(al[0], al[1]), pack_h2(al[2], al[3]),
        pack_h2(al[4], al[5]), pack_h2(al[6], al[7]),
        pack_h2(bh_dn[0], bh_dn[1]), pack_h2(bh_dn[2], bh_dn[3]),
        c0, c1, c2, c3);

    // 3. (2^-6 A_H) * (2^6 B_L)
    hmma_m16n8k16_f32(
        c0, c1, c2, c3,
        pack_h2(ah_dn[0], ah_dn[1]), pack_h2(ah_dn[2], ah_dn[3]),
        pack_h2(ah_dn[4], ah_dn[5]), pack_h2(ah_dn[6], ah_dn[7]),
        pack_h2(bl[0], bl[1]), pack_h2(bl[2], bl[3]),
        c0, c1, c2, c3);

    C[r0 * ldc + 2 * tid]     = c0;
    C[r0 * ldc + 2 * tid + 1] = c1;
    C[r1 * ldc + 2 * tid]     = c2;
    C[r1 * ldc + 2 * tid + 1] = c3;
}

// 16x16x16 compensated Split-FP16 GEMM (2 calls to 16x8x16)
__device__ __forceinline__ void warp_hmma_16x16x16_split_smem(
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc,
    bool accumulate, int lane) {
    warp_hmma_16x8x16_split_smem(A, lda, B, ldb, C, ldc, accumulate, lane);
    warp_hmma_16x8x16_split_smem(A, lda, B + 8, ldb, C + 8, ldc, accumulate, lane);
}

struct GraphCSR {
    int N;
    int S;
    int E;
    const int *dst;          // [E]
    const int *shift;        // [E * 3]
    const int *atom_sp_off;  // [N * S + 1]
    const int *in_off;       // [N + 1]
    const int *in_edge_idx;  // [E]
};

struct ModelParams {
    int S;
    const double *W_f64;     // [S, 16, 16]
    const double *b_f64;     // [S, 16, 16]
    const float *W_f32;      // [S, 16, 16]
    const float *b_f32;      // [S, 16, 16]
    double rc;
    double inv_rc;
};

struct Workspace {
    float *g_all_f32;        // [E * 3]
    float *F_out_f32;        // [N * 3]
    float *totals_f32;       // [N * 10]
    float *E_out_f32;        // [1]
    float *virial_out_f32;   // [9]

    double *g_all_f64;       // [E * 3]
    double *F_out_f64;       // [N * 3]
    double *totals_f64;      // [N * 10]
    double *E_out_f64;       // [1]
    double *virial_out_f64;  // [9]
};

void launch_fp16m_tc(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,
    const double *H,
    const int *z,
    Workspace &ws,
    cudaStream_t stream = 0);

void launch_fp16m_ref64(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,
    const double *H,
    const int *z,
    Workspace &ws,
    cudaStream_t stream = 0);

} // namespace fp16m
