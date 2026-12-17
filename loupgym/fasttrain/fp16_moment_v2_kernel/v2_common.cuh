#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace v2m {

constexpr int L3_DIM = 16; // 1 (l=0) + 3 (l=1) + 5 (l=2) + 7 (l=3) = 16
constexpr int RAD_K = 4;   // 4 warped Chebyshev radial channels per species
constexpr int PAIR_BINS = 16;

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}

// 1-term warp-level FP16->FP32 m16n8k16 HMMA primitive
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

// 1-term FP16 16x16x16 GEMM (only 2 HMMA.16816.F32 instructions!)
__device__ __forceinline__ void warp_hmma_16x16x16_1term(
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc,
    bool accumulate, int lane) {
    int group = lane >> 2;
    int tid = lane & 3;
    int r0 = group, r1 = group + 8;
    int k0 = 2 * tid, k1 = 2 * tid + 8;

    uint32_t a0 = pack_h2(__float2half(A[r0 * lda + k0]), __float2half(A[r0 * lda + k0 + 1]));
    uint32_t a1 = pack_h2(__float2half(A[r1 * lda + k0]), __float2half(A[r1 * lda + k0 + 1]));
    uint32_t a2 = pack_h2(__float2half(A[r0 * lda + k1]), __float2half(A[r0 * lda + k1 + 1]));
    uint32_t a3 = pack_h2(__float2half(A[r1 * lda + k1]), __float2half(A[r1 * lda + k1 + 1]));

    #pragma unroll
    for (int col_off = 0; col_off < 16; col_off += 8) {
        uint32_t b0 = pack_h2(__float2half(B[k0 * ldb + col_off + group]),
                              __float2half(B[(k0 + 1) * ldb + col_off + group]));
        uint32_t b1 = pack_h2(__float2half(B[k1 * ldb + col_off + group]),
                              __float2half(B[(k1 + 1) * ldb + col_off + group]));
        float c0 = accumulate ? C[r0 * ldc + col_off + 2 * tid] : 0.0f;
        float c1 = accumulate ? C[r0 * ldc + col_off + 2 * tid + 1] : 0.0f;
        float c2 = accumulate ? C[r1 * ldc + col_off + 2 * tid] : 0.0f;
        float c3 = accumulate ? C[r1 * ldc + col_off + 2 * tid + 1] : 0.0f;
        hmma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        C[r0 * ldc + col_off + 2 * tid]     = c0;
        C[r0 * ldc + col_off + 2 * tid + 1] = c1;
        C[r1 * ldc + col_off + 2 * tid]     = c2;
        C[r1 * ldc + col_off + 2 * tid + 1] = c3;
    }
}

// Warped radial coordinate w(r) in [0, 1] with high resolution at short range:
// w(r) = (1/(r + a) - 1/(rc + a)) / (1/a - 1/(rc + a)), a = 1.0 A
// Smooth C^2 cutoff envelope: fc(r) = (1 - (r/rc)^2)^3
template <typename T>
__device__ __forceinline__ void eval_warped_radial(
    T r, T rc, T inv_rc,
    T &w, T &dw_dr,
    T R[4], T dR_dr[4]) {
    const T a = T(1.0);
    T inv_ra = T(1.0) / (r + a);
    T inv_rca = T(1.0) / (rc + a);
    T inv_span = T(1.0) / (T(1.0) / a - inv_rca);
    w = (inv_ra - inv_rca) * inv_span;
    dw_dr = -(inv_ra * inv_ra) * inv_span;

    T s = (r * inv_rc) * (r * inv_rc);
    T u = T(1.0) - s;
    T fc = u * u * u;
    T dfc_dr = T(-6.0) * u * u * r * (inv_rc * inv_rc);

    // 4 Chebyshev polynomials T_0..T_3(z) where z = 2*w - 1 in [-1, 1]
    T z = T(2.0) * w - T(1.0);
    T dz_dr = T(2.0) * dw_dr;
    T T0 = T(1.0);
    T T1 = z;
    T T2 = T(2.0) * z * z - T(1.0);
    T T3 = (T(4.0) * z * z - T(3.0)) * z;

    T dT0 = T(0.0);
    T dT1 = dz_dr;
    T dT2 = T(4.0) * z * dz_dr;
    T dT3 = (T(12.0) * z * z - T(3.0)) * dz_dr;

    R[0] = fc * T0; R[1] = fc * T1; R[2] = fc * T2; R[3] = fc * T3;
    dR_dr[0] = dfc_dr * T0 + fc * dT0;
    dR_dr[1] = dfc_dr * T1 + fc * dT1;
    dR_dr[2] = dfc_dr * T2 + fc * dT2;
    dR_dr[3] = dfc_dr * T3 + fc * dT3;
}

// 16-component l <= 3 real spherical harmonics on unit vector (x, y, z)
// and their partial derivatives wrt (x, y, z) on the unit sphere (chain rule applied by caller)
template <typename T>
__device__ __forceinline__ void eval_Y_l3(T x, T y, T z, T Y[16]) {
    T x2 = x * x, y2 = y * y, z2 = z * z;
    // l = 0 (1)
    Y[0] = T(1.0);
    // l = 1 (3)
    Y[1] = x;
    Y[2] = y;
    Y[3] = z;
    // l = 2 (5)
    Y[4] = x * y;
    Y[5] = y * z;
    Y[6] = T(3.0) * z2 - T(1.0);
    Y[7] = x * z;
    Y[8] = x2 - y2;
    // l = 3 (7)
    Y[9]  = y * (T(3.0) * x2 - y2);
    Y[10] = x * y * z;
    Y[11] = y * (T(5.0) * z2 - T(1.0));
    Y[12] = z * (T(5.0) * z2 - T(3.0));
    Y[13] = x * (T(5.0) * z2 - T(1.0));
    Y[14] = z * (x2 - y2);
    Y[15] = x * (x2 - T(3.0) * y2);
}

// Contract dY/d(x,y,z) with weights a[16]: returns (gx, gy, gz) = sum_m a[m] * dY_m/d(x,y,z)
template <typename T>
__device__ __forceinline__ void grad_Y_l3_contract(
    T x, T y, T z, const T a[16], T &gx, T &gy, T &gz) {
    T x2 = x * x, y2 = y * y, z2 = z * z;
    gx = a[1]
       + a[4] * y + a[7] * z + a[8] * (T(2.0) * x)
       + a[9] * (T(6.0) * x * y) + a[10] * (y * z)
       + a[13] * (T(5.0) * z2 - T(1.0)) + a[14] * (T(2.0) * x * z)
       + a[15] * (T(3.0) * x2 - T(3.0) * y2);

    gy = a[2]
       + a[4] * x + a[5] * z + a[8] * (T(-2.0) * y)
       + a[9] * (T(3.0) * x2 - T(3.0) * y2) + a[10] * (x * z)
       + a[11] * (T(5.0) * z2 - T(1.0)) + a[14] * (T(-2.0) * y * z)
       + a[15] * (T(-6.0) * x * y);

    gz = a[3]
       + a[5] * y + a[6] * (T(6.0) * z) + a[7] * x
       + a[10] * (x * y) + a[11] * (T(10.0) * y * z)
       + a[12] * (T(15.0) * z2 - T(3.0)) + a[13] * (T(10.0) * x * z)
       + a[14] * (x2 - y2);
}

struct GraphCSR {
    int N, S, E;
    const int *src;          // [E]
    const int *dst;          // [E]
    const int *dst_sp;       // [E]
    const int *shift;        // [E * 3]
    const int *atom_sp_off;  // [N * S + 1]
    const int *in_off;       // [N + 1]
    const int *in_edge_idx;  // [E]
};

struct ModelParams {
    int S;
    const float *W_f32;      // [S, 16, 16]
    const float *b_f32;      // [S, 16, 16]
    const float *pair_f32;   // [S, S, 4] warped Chebyshev pair weights
    const double *W_f64;     // [S, 16, 16]
    const double *b_f64;     // [S, 16, 16]
    const double *pair_f64;  // [S, S, 4]
    double rc;
    double inv_rc;
};

struct Workspace {
    float *d_all_f32;        // [E * 4] (dx, dy, dz, r)
    float *D_all_f32;        // [N * 256]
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

void launch_v2_tc(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

void launch_v2_ref64(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream = 0);

} // namespace v2m
