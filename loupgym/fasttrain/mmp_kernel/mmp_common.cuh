#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace mmp {

constexpr int J_BINS = 16;

// Precomputed spline coefficients: rows = [1, t, t^2, t^3], cols 0..3 = B, cols 4..7 = dB/ds
__device__ __constant__ double c_SPLINE_COEFF[4 * 8] = {
     1.0 / 6.0,   4.0 / 6.0,   1.0 / 6.0, 0.0,       -3.0 * J_BINS / 6.0,    0.0,                 3.0 * J_BINS / 6.0, 0.0,
    -3.0 / 6.0,   0.0,         3.0 / 6.0, 0.0,        6.0 * J_BINS / 6.0,  -12.0 * J_BINS / 6.0,  6.0 * J_BINS / 6.0, 0.0,
     3.0 / 6.0,  -6.0 / 6.0,   3.0 / 6.0, 0.0,       -3.0 * J_BINS / 6.0,    9.0 * J_BINS / 6.0, -9.0 * J_BINS / 6.0, 3.0 * J_BINS / 6.0,
    -1.0 / 6.0,   3.0 / 6.0,  -3.0 / 6.0, 1.0 / 6.0,  0.0,                   0.0,                 0.0,                0.0
};

__device__ __constant__ double c_K_VALS[J_BINS] = {
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0
};

// _T[4, 8] for t = J*s - k
__device__ __constant__ double c_T_MAT[4 * 8] = {
    16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
};

// Strict bit-level bin computation from tiles.py: zero FP instructions.
__device__ __forceinline__ void bin_from_s_bits(double s, bool &active, int &k) {
    uint64_t bits = static_cast<uint64_t>(__double_as_longlong(s));
    active = (bits < 0x3ff0000000000000ULL);
    bits = active ? bits : 0ULL;
    uint64_t exponent = bits >> 52;
    uint64_t mantissa = (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52);
    uint64_t diff = 1071ULL - exponent;
    uint64_t shift = (diff < 53ULL) ? diff : 53ULL;
    k = static_cast<int>(mantissa >> shift);
}

// Warp-level FP64 m8n8k4 DMMA primitive.
// PTX mapping:
//   lane = 0..31, group = lane >> 2 (0..7), tid = lane & 3 (0..3)
//   a = A[group, tid]
//   b = B[tid, group]
//   c0 = C[group, 2*tid], c1 = C[group, 2*tid + 1]
__device__ __forceinline__ void dmma_m8n8k4(
    double &d0, double &d1, double a, double b, double c0, double c1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=d"(d0), "=d"(d1)
        : "d"(a), "d"(b), "d"(c0), "d"(c1));
}

// Execute D = A * B + C for 8x8 tile in shared memory (row-major).
// A: [8, 4] with stride lda; B: [4, 8] with stride ldb; C/D: [8, 8] with stride ldc.
__device__ __forceinline__ void warp_dmma_8x8x4_smem(
    const double *A, int lda,
    const double *B, int ldb,
    double *C, int ldc,
    bool accumulate, int lane) {
    int group = lane >> 2;
    int tid = lane & 3;
    double a = A[group * lda + tid];
    double b = B[tid * ldb + group];
    double c0 = accumulate ? C[group * ldc + 2 * tid] : 0.0;
    double c1 = accumulate ? C[group * ldc + 2 * tid + 1] : 0.0;
    double d0, d1;
    dmma_m8n8k4(d0, d1, a, b, c0, c1);
    C[group * ldc + 2 * tid] = d0;
    C[group * ldc + 2 * tid + 1] = d1;
}

// General warp-level DMMA GEMM: C[m, n] = A[m, k] * B[k, n] (+ C if accumulate)
// m % 8 == 0, n % 8 == 0, k % 4 == 0.
__device__ __forceinline__ void warp_dmma_gemm(
    int m, int n, int k,
    const double *A, int lda,
    const double *B, int ldb,
    double *C, int ldc,
    bool accumulate, int lane) {
    int group = lane >> 2;
    int tid = lane & 3;
    for (int i = 0; i < m; i += 8) {
        for (int j = 0; j < n; j += 8) {
            double c0 = accumulate ? C[(i + group) * ldc + (j + 2 * tid)] : 0.0;
            double c1 = accumulate ? C[(i + group) * ldc + (j + 2 * tid + 1)] : 0.0;
            for (int h = 0; h < k; h += 4) {
                double a = A[(i + group) * lda + (h + tid)];
                double b = B[(h + tid) * ldb + (j + group)];
                dmma_m8n8k4(c0, c1, a, b, c0, c1);
            }
            C[(i + group) * ldc + (j + 2 * tid)] = c0;
            C[(i + group) * ldc + (j + 2 * tid + 1)] = c1;
        }
    }
}

struct GraphCSR {
    int N;
    int S;
    int E;
    int num_strips;
    // Outgoing edges grouped by (atom, neighbor_species)
    const int *dst;          // [E]
    const int *shift;        // [E * 3]
    const int *atom_sp_off;  // [N * S + 1]
    // Strip metadata for reverse pass (1 warp per strip)
    const int *strip_atom;   // [num_strips]
    const int *strip_sp;     // [num_strips]
    const int *strip_start;  // [num_strips]
    const int *strip_len;    // [num_strips] (1..8)
    // Incoming edges grouped by dst atom (for atomic-free force assembly)
    const int *in_off;       // [N + 1]
    const int *in_edge_idx;  // [E]
};

struct ModelParams {
    int S;
    const double *W;     // [S, 48, S*16]
    const double *c;     // [S, S*16]
    const double *base;  // [S]
    double inv_rc;
};

struct Workspace {
    double *d_all;       // [E * 3]
    double *x_all;       // [E * 3]
    double *g_all;       // [E * 3]
    double *M_all;       // [N * S * 16 * 16]
    double *D_all;       // [N * S * 16 * 16]
    double *totals;      // [N * 10] (col 0 = E_atom, cols 1..9 = virial_atom)
    double *F_out;       // [N * 3]
    double *E_out;       // [1]
    double *virial_out;  // [9]
};

// Launchers
void launch_mmp_strict(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,     // [N * 3]
    const double *H,     // [9] row-major 3x3 (cell vectors as columns)
    const int *z,        // [N]
    Workspace &ws,
    cudaStream_t stream = 0);

void launch_mmp_hybrid(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,     // [N * 3]
    const double *H,     // [9]
    const int *z,        // [N]
    Workspace &ws,
    cudaStream_t stream = 0);

} // namespace mmp
