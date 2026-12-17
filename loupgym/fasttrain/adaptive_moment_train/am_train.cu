// Pure C++/CUDA Adaptive Cartesian Moment Potential trainer (closed-form ridge regression).
// Implements exact energy, force, virial, and linear design matrix X for:
//   - C radial-species channels M_a = sum_e f_a(s_e) p_e p_e^T (f_a = d_a (alpha_a - s)_+^3)
//   - Linear + quadratic invariants (m_a, m_a m_b, v_a.v_b, Q_a:Q_b)
//   - Optional +4 scalar coupling channels (m_a u_k, u_k)
//   - Optional atom-only cubic invariants (v_a^T Q_a v_a, tr(Q_a^3), v_a^T Q_b v_a)
// Exact FP64, zero PyTorch dependencies.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

namespace {

// Kernel 1: Compute per-atom moments M[n_atoms, C, 16] (4x4 symmetric) and optional
// extra scalar channels U[n_atoms, C_u] (if C_u > 0).
// Channel a in [0, C) has neighbor species ch_sp[a], alpha ch_alpha[a], scale ch_d[a].
// Launch: grid = n_atoms, block = 128.
__global__ void am_moments_kernel(
    int n_atoms, int C, int C_u, double inv_L,
    const int *__restrict__ edge_ptr,
    const int *__restrict__ edge_dst,
    const double *__restrict__ edge_d,
    const int *__restrict__ z_atom,
    const int *__restrict__ ch_sp,       // [S, C]
    const double *__restrict__ ch_alpha, // [S, C]
    const double *__restrict__ ch_d,     // [S, C]
    const int *__restrict__ u_sp,        // [S, C_u]
    const double *__restrict__ u_alpha,  // [S, C_u]
    const double *__restrict__ u_d,      // [S, C_u]
    double *__restrict__ M_out,          // [n_atoms, C, 16]
    double *__restrict__ U_out)          // [n_atoms, C_u]
{
    extern __shared__ double sh[];
    int atom = blockIdx.x;
    if (atom >= n_atoms) return;
    int C16 = C * 16;
    double *M_sh = sh;
    double *U_sh = sh + C16;

    for (int idx = threadIdx.x; idx < C16; idx += blockDim.x) M_sh[idx] = 0.0;
    for (int idx = threadIdx.x; idx < C_u; idx += blockDim.x) U_sh[idx] = 0.0;
    __syncthreads();

    int zi = z_atom[atom];
    const int *csp = ch_sp + zi * C;
    const double *calp = ch_alpha + zi * C;
    const double *cd = ch_d + zi * C;

    int e_start = edge_ptr[atom], e_end = edge_ptr[atom + 1];
    for (int e = e_start + threadIdx.x; e < e_end; e += blockDim.x) {
        double x0 = edge_d[3 * e + 0] * inv_L;
        double x1 = edge_d[3 * e + 1] * inv_L;
        double x2 = edge_d[3 * e + 2] * inv_L;
        double s = x0 * x0 + x1 * x1 + x2 * x2;
        int zj = z_atom[edge_dst[e]];

        double p[4] = {1.0, x0, x1, x2};
        double P[16];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                P[4 * r + c] = p[r] * p[c];

        for (int a = 0; a < C; ++a) {
            if (csp[a] != zj) continue;
            double diff = calp[a] - s;
            if (diff <= 0.0) continue;
            double fa = cd[a] * diff * diff * diff;
            double *row = M_sh + a * 16;
            for (int q = 0; q < 16; ++q) atomicAdd(&row[q], fa * P[q]);
        }

        if (C_u > 0) {
            const int *usp = u_sp + zi * C_u;
            const double *ualp = u_alpha + zi * C_u;
            const double *ud = u_d + zi * C_u;
            for (int u = 0; u < C_u; ++u) {
                if (usp[u] != zj) continue;
                double diff = ualp[u] - s;
                if (diff <= 0.0) continue;
                atomicAdd(&U_sh[u], ud[u] * diff * diff * diff);
            }
        }
    }
    __syncthreads();

    double *M_g = M_out + (size_t)atom * C16;
    for (int idx = threadIdx.x; idx < C16; idx += blockDim.x) M_g[idx] = M_sh[idx];
    if (C_u > 0) {
        double *U_g = U_out + (size_t)atom * C_u;
        for (int idx = threadIdx.x; idx < C_u; idx += blockDim.x) U_g[idx] = U_sh[idx];
    }
}

// Kernel 2: Given per-atom symmetric adjoints D[n_atoms, C, 16] and dU[n_atoms, C_u],
// compute edge forces and virial:
//   g_e = (2/L) * [ f_a(s) (D_a p)_{1:4} + f_a'(s) (p^T D_a p) x ] + (2/L) * f_u'(s) dU_u x
// Launch: 1 thread per edge.
__global__ void am_edge_forces_kernel(
    int n_edges, int C, int C_u, double inv_L,
    const int *__restrict__ edge_src,
    const int *__restrict__ edge_dst,
    const double *__restrict__ edge_d,
    const int *__restrict__ z_atom,
    const int *__restrict__ ch_sp,
    const double *__restrict__ ch_alpha,
    const double *__restrict__ ch_d,
    const int *__restrict__ u_sp,
    const double *__restrict__ u_alpha,
    const double *__restrict__ u_d,
    const double *__restrict__ D_adj,    // [n_atoms, C, 16]
    const double *__restrict__ dU_adj,   // [n_atoms, C_u]
    double *__restrict__ forces,         // [n_atoms, 3]
    double *__restrict__ virial)         // [9]
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;

    double d0 = edge_d[3 * e + 0], d1 = edge_d[3 * e + 1], d2 = edge_d[3 * e + 2];
    double x0 = d0 * inv_L, x1 = d1 * inv_L, x2 = d2 * inv_L;
    double s = x0 * x0 + x1 * x1 + x2 * x2;
    double p[4] = {1.0, x0, x1, x2};

    int i = edge_src[e], j = edge_dst[e];
    int zi = z_atom[i], zj = z_atom[j];

    const int *csp = ch_sp + zi * C;
    const double *calp = ch_alpha + zi * C;
    const double *cd = ch_d + zi * C;
    const double *D_i = D_adj + (size_t)i * C * 16;

    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (int a = 0; a < C; ++a) {
        if (csp[a] != zj) continue;
        double diff = calp[a] - s;
        if (diff <= 0.0) continue;
        double fa = cd[a] * diff * diff * diff;
        double dfa = -3.0 * cd[a] * diff * diff;
        const double *Da = D_i + a * 16;

        double Dp[4];
        for (int r = 0; r < 4; ++r) {
            Dp[r] = Da[4*r+0]*p[0] + Da[4*r+1]*p[1] + Da[4*r+2]*p[2] + Da[4*r+3]*p[3];
        }
        double pDp = p[0]*Dp[0] + p[1]*Dp[1] + p[2]*Dp[2] + p[3]*Dp[3];
        g0 += 2.0 * inv_L * (fa * Dp[1] + dfa * pDp * x0);
        g1 += 2.0 * inv_L * (fa * Dp[2] + dfa * pDp * x1);
        g2 += 2.0 * inv_L * (fa * Dp[3] + dfa * pDp * x2);
    }

    if (C_u > 0) {
        const int *usp = u_sp + zi * C_u;
        const double *ualp = u_alpha + zi * C_u;
        const double *ud = u_d + zi * C_u;
        const double *dU_i = dU_adj + (size_t)i * C_u;
        double rad = 0.0;
        for (int u = 0; u < C_u; ++u) {
            if (usp[u] != zj) continue;
            double diff = ualp[u] - s;
            if (diff <= 0.0) continue;
            double dfu = -3.0 * ud[u] * diff * diff;
            rad += 2.0 * inv_L * dfu * dU_i[u];
        }
        g0 += rad * x0;
        g1 += rad * x1;
        g2 += rad * x2;
    }

    atomicAdd(&forces[3 * i + 0], g0);
    atomicAdd(&forces[3 * i + 1], g1);
    atomicAdd(&forces[3 * i + 2], g2);
    atomicAdd(&forces[3 * j + 0], -g0);
    atomicAdd(&forces[3 * j + 1], -g1);
    atomicAdd(&forces[3 * j + 2], -g2);

    atomicAdd(&virial[0], -g0 * d0); atomicAdd(&virial[1], -g0 * d1); atomicAdd(&virial[2], -g0 * d2);
    atomicAdd(&virial[3], -g1 * d0); atomicAdd(&virial[4], -g1 * d1); atomicAdd(&virial[5], -g1 * d2);
    atomicAdd(&virial[6], -g2 * d0); atomicAdd(&virial[7], -g2 * d1); atomicAdd(&virial[8], -g2 * d2);
}

} // namespace

extern "C" {

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return -1; \
    } \
} while (0)

int am_compute_moments(
    int n_atoms, int n_edges, int S, int C, int C_u, double L,
    const int *edge_ptr, const int *edge_dst, const double *edge_d, const int *z_atom,
    const int *ch_sp, const double *ch_alpha, const double *ch_d,
    const int *u_sp, const double *u_alpha, const double *u_d,
    double *M_out, double *U_out)
{
    int *d_ep, *d_edst, *d_z, *d_csp, *d_usp = nullptr;
    double *d_ed, *d_calp, *d_cd, *d_ualp = nullptr, *d_ud = nullptr, *d_M, *d_U = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ep, (n_atoms + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_edst, (size_t)n_edges * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ed, (size_t)n_edges * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_z, (size_t)n_atoms * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_csp, (size_t)S * C * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_calp, (size_t)S * C * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cd, (size_t)S * C * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_M, (size_t)n_atoms * C * 16 * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_ep, edge_ptr, (n_atoms + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (n_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_edst, edge_dst, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ed, edge_d, (size_t)n_edges * 3 * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_z, z_atom, (size_t)n_atoms * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csp, ch_sp, (size_t)S * C * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_calp, ch_alpha, (size_t)S * C * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cd, ch_d, (size_t)S * C * sizeof(double), cudaMemcpyHostToDevice));

    if (C_u > 0) {
        CUDA_CHECK(cudaMalloc(&d_usp, (size_t)S * C_u * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ualp, (size_t)S * C_u * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_ud, (size_t)S * C_u * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_U, (size_t)n_atoms * C_u * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_usp, u_sp, (size_t)S * C_u * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ualp, u_alpha, (size_t)S * C_u * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ud, u_d, (size_t)S * C_u * sizeof(double), cudaMemcpyHostToDevice));
    }

    size_t sh = (size_t)(C * 16 + C_u) * sizeof(double);
    if (n_atoms > 0) {
        am_moments_kernel<<<n_atoms, 128, sh>>>(
            n_atoms, C, C_u, 1.0 / L, d_ep, d_edst, d_ed, d_z,
            d_csp, d_calp, d_cd, d_usp, d_ualp, d_ud, d_M, d_U);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(M_out, d_M, (size_t)n_atoms * C * 16 * sizeof(double), cudaMemcpyDeviceToHost));
    if (C_u > 0) {
        CUDA_CHECK(cudaMemcpy(U_out, d_U, (size_t)n_atoms * C_u * sizeof(double), cudaMemcpyDeviceToHost));
    }

    cudaFree(d_ep); cudaFree(d_edst); cudaFree(d_ed); cudaFree(d_z);
    cudaFree(d_csp); cudaFree(d_calp); cudaFree(d_cd); cudaFree(d_M);
    if (C_u > 0) { cudaFree(d_usp); cudaFree(d_ualp); cudaFree(d_ud); cudaFree(d_U); }
    return 0;
}

int am_compute_forces(
    int n_atoms, int n_edges, int S, int C, int C_u, double L,
    const int *edge_src, const int *edge_dst, const double *edge_d, const int *z_atom,
    const int *ch_sp, const double *ch_alpha, const double *ch_d,
    const int *u_sp, const double *u_alpha, const double *u_d,
    const double *D_adj, const double *dU_adj,
    double *F_out, double *vir_out)
{
    int *d_esrc, *d_edst, *d_z, *d_csp, *d_usp = nullptr;
    double *d_ed, *d_calp, *d_cd, *d_ualp = nullptr, *d_ud = nullptr, *d_D, *d_dU = nullptr, *d_F, *d_V;

    CUDA_CHECK(cudaMalloc(&d_esrc, (size_t)n_edges * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_edst, (size_t)n_edges * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ed, (size_t)n_edges * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_z, (size_t)n_atoms * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_csp, (size_t)S * C * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_calp, (size_t)S * C * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cd, (size_t)S * C * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_D, (size_t)n_atoms * C * 16 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_F, (size_t)n_atoms * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_V, 9 * sizeof(double)));

    if (n_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_esrc, edge_src, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edst, edge_dst, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ed, edge_d, (size_t)n_edges * 3 * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_z, z_atom, (size_t)n_atoms * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csp, ch_sp, (size_t)S * C * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_calp, ch_alpha, (size_t)S * C * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cd, ch_d, (size_t)S * C * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_D, D_adj, (size_t)n_atoms * C * 16 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_F, 0, (size_t)n_atoms * 3 * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_V, 0, 9 * sizeof(double)));

    if (C_u > 0) {
        CUDA_CHECK(cudaMalloc(&d_usp, (size_t)S * C_u * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ualp, (size_t)S * C_u * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_ud, (size_t)S * C_u * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_dU, (size_t)n_atoms * C_u * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_usp, u_sp, (size_t)S * C_u * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ualp, u_alpha, (size_t)S * C_u * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ud, u_d, (size_t)S * C_u * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dU, dU_adj, (size_t)n_atoms * C_u * sizeof(double), cudaMemcpyHostToDevice));
    }

    if (n_edges > 0) {
        int blocks = (n_edges + 255) / 256;
        am_edge_forces_kernel<<<blocks, 256>>>(
            n_edges, C, C_u, 1.0 / L, d_esrc, d_edst, d_ed, d_z,
            d_csp, d_calp, d_cd, d_usp, d_ualp, d_ud, d_D, d_dU, d_F, d_V);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(F_out, d_F, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vir_out, d_V, 9 * sizeof(double), cudaMemcpyDeviceToHost));

    cudaFree(d_esrc); cudaFree(d_edst); cudaFree(d_ed); cudaFree(d_z);
    cudaFree(d_csp); cudaFree(d_calp); cudaFree(d_cd); cudaFree(d_D); cudaFree(d_F); cudaFree(d_V);
    if (C_u > 0) { cudaFree(d_usp); cudaFree(d_ualp); cudaFree(d_ud); cudaFree(d_dU); }
    return 0;
}

} // extern "C"
