// Pure C++/CUDA trainer kernels for the Matrix Moment Potential (MMP).
// Implements exact analytic energy, force, virial, and seeded parameter
// gradients matching MatrixMomentKit/model.py (FP64).
// Reference: MatrixMomentPlan.md §§04-07; Shapeev MTP (arXiv:1512.06054);
// Simeon & De Fabritiis TensorNet (arXiv:2306.06482).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

namespace {

__device__ __forceinline__ void cubic_spline(double s, int J, int &k_out,
                                             double val[4], double dval[4]) {
    double u = (double)J * s;
    int k = (int)floor(u);
    double t = u - (double)k;
    double omt = 1.0 - t;
    double t2 = t * t;
    double t3 = t2 * t;
    k_out = k;
    val[0] = (omt * omt * omt) / 6.0;
    val[1] = (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0;
    val[2] = (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0;
    val[3] = t3 / 6.0;
    double J6 = (double)J / 6.0;
    dval[0] = J6 * (-3.0 * omt * omt);
    dval[1] = J6 * (-12.0 * t + 9.0 * t2);
    dval[2] = J6 * (3.0 + 6.0 * t - 9.0 * t2);
    dval[3] = J6 * (3.0 * t2);
}

// Kernel 1: Compute per-atom radial moment matrices M[n_atoms, K, 16].
// Launch: grid = n_atoms, block = 128, shared = K * 16 * sizeof(double).
__global__ void mmp_forward_moments_kernel(
    int n_atoms, int S, int J, double rc,
    const int *__restrict__ edge_ptr,
    const int *__restrict__ edge_dst,
    const double *__restrict__ edge_d,
    const int *__restrict__ z_atom,
    double *__restrict__ M_out)
{
    extern __shared__ double M_sh[];
    int atom = blockIdx.x;
    if (atom >= n_atoms) return;
    int K = S * J;
    int K16 = K * 16;

    for (int idx = threadIdx.x; idx < K16; idx += blockDim.x) {
        M_sh[idx] = 0.0;
    }
    __syncthreads();

    double inv_rc = 1.0 / rc;
    int e_start = edge_ptr[atom];
    int e_end = edge_ptr[atom + 1];

    for (int e = e_start + threadIdx.x; e < e_end; e += blockDim.x) {
        double dx = edge_d[3 * e + 0] * inv_rc;
        double dy = edge_d[3 * e + 1] * inv_rc;
        double dz = edge_d[3 * e + 2] * inv_rc;
        double s = dx * dx + dy * dy + dz * dz;
        if (s >= 1.0) continue;

        int k;
        double val[4], dval[4];
        cubic_spline(s, J, k, val, dval);

        double p[4] = {1.0, dx, dy, dz};
        double P[16];
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                P[4 * a + b] = p[a] * p[b];
            }
        }

        int zj = z_atom[edge_dst[e]];
        for (int m = 0; m < 4; ++m) {
            int km = k + m;
            if (km >= 0 && km < J) {
                int col = zj * J + km;
                double vm = val[m];
                double *dst_row = M_sh + col * 16;
                for (int q = 0; q < 16; ++q) {
                    atomicAdd(&dst_row[q], vm * P[q]);
                }
            }
        }
    }
    __syncthreads();

    double *M_g = M_out + (size_t)atom * K16;
    for (int idx = threadIdx.x; idx < K16; idx += blockDim.x) {
        M_g[idx] = M_sh[idx];
    }
}

// Kernel 2: Per-atom energy head forward + reverse to symmetrized Y (sym_out).
// Launch: grid = n_atoms, block = 256, shared = (3*256 + 256 + 256 + 48*16) * sizeof(double)
// Actually: A(256) + D(256) + C(256) + V(256) + lam(768) = 1792 doubles = 14336 bytes.
// Plus we accumulate Y[K, 16] directly in global memory (sym_out) to support arbitrary K.
__global__ void mmp_head_forward_kernel(
    int n_atoms, int S, int J, int n_heads,
    const int *__restrict__ z_atom,
    const int *__restrict__ struct_id,
    const double *__restrict__ M,       // [n_atoms, K, 16]
    const double *__restrict__ W,       // [n_heads, S, 48, K]
    const double *__restrict__ c_lin,   // [S, K]
    const double *__restrict__ e_base,  // [S]
    double *__restrict__ E_struct,      // [n_structs] (accumulated via atomicAdd)
    double *__restrict__ sym_out)       // [n_atoms, K, 16]
{
    __shared__ double A[256];
    __shared__ double D[256];
    __shared__ double C[256];
    __shared__ double V[256];
    __shared__ double lam[48 * 16];

    int atom = blockIdx.x;
    if (atom >= n_atoms) return;
    int K = S * J;
    int K16 = K * 16;
    int center = z_atom[atom];
    int sid = struct_id[atom];
    int tid = threadIdx.x;

    const double *M_i = M + (size_t)atom * K16;
    const double *c_z = c_lin + (size_t)center * K;
    double *Y_i = sym_out + (size_t)atom * K16;

    // Initialize Y_i[:, 0] = c_z[:], others 0
    for (int idx = tid; idx < K16; idx += blockDim.x) {
        int k = idx >> 4;
        int q = idx & 15;
        Y_i[idx] = (q == 0) ? c_z[k] : 0.0;
    }

    // Linear energy contribution: base[center] + dot(c_z, M_i[:, 0])
    double e_local = 0.0;
    if (tid == 0) {
        e_local = e_base[center];
        for (int k = 0; k < K; ++k) {
            e_local += c_z[k] * M_i[k * 16];
        }
    }
    __syncthreads();

    for (int h = 0; h < n_heads; ++h) {
        const double *W_hz = W + (((size_t)h * S + center) * 48 * K);

        // Compute Z = W_hz @ M_i (48 x 16) and block-permute into A, D, C (each 16 x 16).
        // Each of the 256 threads computes 3 elements (m = 0, 1, 2) for one (row, col) of 16x16.
        {
            int row = tid >> 4;   // 4*a + alpha
            int col = tid & 15;   // 4*b + beta
            int a = row >> 2, alpha = row & 3;
            int b = col >> 2, beta = col & 3;
            int z_col = 4 * alpha + beta;
            int ab = 4 * a + b;

            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            const double *w0 = W_hz + (size_t)(0 * 16 + ab) * K;
            const double *w1 = W_hz + (size_t)(1 * 16 + ab) * K;
            const double *w2 = W_hz + (size_t)(2 * 16 + ab) * K;
            for (int k = 0; k < K; ++k) {
                double mk = M_i[k * 16 + z_col];
                s0 += w0[k] * mk;
                s1 += w1[k] * mk;
                s2 += w2[k] * mk;
            }
            A[tid] = s0;
            D[tid] = s1;
            C[tid] = s2;
        }
        __syncthreads();

        // V = A @ D + C (16 x 16), 1 thread per entry
        {
            int row = tid >> 4;
            int col = tid & 15;
            double acc = C[tid];
            for (int p = 0; p < 16; ++p) {
                acc += A[row * 16 + p] * D[p * 16 + col];
            }
            V[tid] = acc;
        }
        __syncthreads();

        // Energy += 0.5 * tr(V @ V) = 0.5 * sum_{r,c} V[r,c] * V[c,r]
        {
            int row = tid >> 4;
            int col = tid & 15;
            e_local += 0.5 * V[row * 16 + col] * V[col * 16 + row];
        }

        // G = V^T; barA = G @ D^T; barD = A^T @ G; barC = G
        // Unblock (barA, barD, barC) into lam[48, 16]
        {
            int row = tid >> 4;   // 4*a + alpha
            int col = tid & 15;   // 4*b + beta
            int a = row >> 2, alpha = row & 3;
            int b = col >> 2, beta = col & 3;
            int z_col = 4 * alpha + beta;
            int ab = 4 * a + b;

            double ba = 0.0, bd = 0.0;
            for (int p = 0; p < 16; ++p) {
                // G[row, p] = V[p, row]; D^T[p, col] = D[col, p]
                ba += V[p * 16 + row] * D[col * 16 + p];
                // A^T[row, p] = A[p, row]; G[p, col] = V[col, p]
                bd += A[p * 16 + row] * V[col * 16 + p];
            }
            double bc = V[col * 16 + row]; // G[row, col]

            lam[(0 * 16 + ab) * 16 + z_col] = ba;
            lam[(1 * 16 + ab) * 16 + z_col] = bd;
            lam[(2 * 16 + ab) * 16 + z_col] = bc;
        }
        __syncthreads();

        // Y_i += W_hz^T @ lam  (K x 16)
        for (int idx = tid; idx < K16; idx += blockDim.x) {
            int k = idx >> 4;
            int q = idx & 15;
            double acc = 0.0;
            for (int r = 0; r < 48; ++r) {
                acc += W_hz[(size_t)r * K + k] * lam[r * 16 + q];
            }
            Y_i[idx] += acc;
        }
        __syncthreads();
    }

    // Reduce e_local across block (256 threads)
    A[tid] = e_local;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) A[tid] += A[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&E_struct[sid], A[0]);
    }

    // Symmetrize Y_i in place: sym[k, 4*a+b] = Y[k, 4*a+b] + Y[k, 4*b+a]
    for (int k = tid; k < K; k += blockDim.x) {
        double *yk = Y_i + k * 16;
        double tmp[16];
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                tmp[4 * a + b] = yk[4 * a + b] + yk[4 * b + a];
            }
        }
        for (int q = 0; q < 16; ++q) yk[q] = tmp[q];
    }
}

// Kernel 3: Edge forces and virial from symmetrized Y.
// Launch: 1 thread per edge.
__global__ void mmp_edge_forces_kernel(
    int n_edges, int S, int J, double rc,
    const int *__restrict__ edge_src,
    const int *__restrict__ edge_dst,
    const double *__restrict__ edge_d,
    const int *__restrict__ z_atom,
    const int *__restrict__ struct_id,
    const double *__restrict__ sym,     // [n_atoms, K, 16]
    double *__restrict__ forces,        // [n_atoms, 3]
    double *__restrict__ virial)        // [n_structs, 9]
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;

    double d0 = edge_d[3 * e + 0];
    double d1 = edge_d[3 * e + 1];
    double d2 = edge_d[3 * e + 2];
    double inv_rc = 1.0 / rc;
    double x0 = d0 * inv_rc;
    double x1 = d1 * inv_rc;
    double x2 = d2 * inv_rc;
    double s = x0 * x0 + x1 * x1 + x2 * x2;
    if (s >= 1.0) return;

    int k;
    double val[4], dval[4];
    cubic_spline(s, J, k, val, dval);

    int i = edge_src[e];
    int j = edge_dst[e];
    int zj = z_atom[j];
    int K = S * J;
    const double *sym_i = sym + (size_t)i * K * 16;

    double H[16] = {0.0};
    double Hp[16] = {0.0};
    for (int m = 0; m < 4; ++m) {
        int km = k + m;
        if (km >= 0 && km < J) {
            const double *row = sym_i + (size_t)(zj * J + km) * 16;
            double vm = val[m];
            double dvm = dval[m];
            for (int q = 0; q < 16; ++q) {
                H[q] += vm * row[q];
                Hp[q] += dvm * row[q];
            }
        }
    }

    double p[4] = {1.0, x0, x1, x2};
    double v[4] = {0.0}, w[4] = {0.0};
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            v[a] += H[4 * a + b] * p[b];
            w[a] += Hp[4 * a + b] * p[b];
        }
    }
    double pw = p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3];
    double g0 = (v[1] + x0 * pw) * inv_rc;
    double g1 = (v[2] + x1 * pw) * inv_rc;
    double g2 = (v[3] + x2 * pw) * inv_rc;

    atomicAdd(&forces[3 * i + 0], g0);
    atomicAdd(&forces[3 * i + 1], g1);
    atomicAdd(&forces[3 * i + 2], g2);
    atomicAdd(&forces[3 * j + 0], -g0);
    atomicAdd(&forces[3 * j + 1], -g1);
    atomicAdd(&forces[3 * j + 2], -g2);

    int sid = struct_id[i];
    double *vir = virial + (size_t)sid * 9;
    atomicAdd(&vir[0], -g0 * d0);
    atomicAdd(&vir[1], -g0 * d1);
    atomicAdd(&vir[2], -g0 * d2);
    atomicAdd(&vir[3], -g1 * d0);
    atomicAdd(&vir[4], -g1 * d1);
    atomicAdd(&vir[5], -g1 * d2);
    atomicAdd(&vir[6], -g2 * d0);
    atomicAdd(&vir[7], -g2 * d1);
    atomicAdd(&vir[8], -g2 * d2);
}

// Kernel 4: Compute tangent moments dM[n_atoms, K, 16] from force/virial seeds (a, L).
// Launch: grid = n_atoms, block = 128, shared = K * 16 * sizeof(double).
__global__ void mmp_backward_dM_kernel(
    int n_atoms, int S, int J, double rc,
    const int *__restrict__ edge_ptr,
    const int *__restrict__ edge_dst,
    const double *__restrict__ edge_d,
    const int *__restrict__ z_atom,
    const int *__restrict__ struct_id,
    const double *__restrict__ a_seed,  // [n_atoms, 3]
    const double *__restrict__ L_seed,  // [n_structs, 9]
    double *__restrict__ dM_out)        // [n_atoms, K, 16]
{
    extern __shared__ double dM_sh[];
    int atom = blockIdx.x;
    if (atom >= n_atoms) return;
    int K = S * J;
    int K16 = K * 16;

    for (int idx = threadIdx.x; idx < K16; idx += blockDim.x) {
        dM_sh[idx] = 0.0;
    }
    __syncthreads();

    double inv_rc = 1.0 / rc;
    int e_start = edge_ptr[atom];
    int e_end = edge_ptr[atom + 1];
    int sid = struct_id[atom];
    const double *L = L_seed + (size_t)sid * 9;
    double ai0 = a_seed[3 * atom + 0];
    double ai1 = a_seed[3 * atom + 1];
    double ai2 = a_seed[3 * atom + 2];

    for (int e = e_start + threadIdx.x; e < e_end; e += blockDim.x) {
        double d0 = edge_d[3 * e + 0];
        double d1 = edge_d[3 * e + 1];
        double d2 = edge_d[3 * e + 2];
        double x0 = d0 * inv_rc;
        double x1 = d1 * inv_rc;
        double x2 = d2 * inv_rc;
        double s = x0 * x0 + x1 * x1 + x2 * x2;
        if (s >= 1.0) continue;

        int k;
        double val[4], dval[4];
        cubic_spline(s, J, k, val, dval);

        int j = edge_dst[e];
        double q0 = ai0 - a_seed[3 * j + 0] - (L[0] * d0 + L[1] * d1 + L[2] * d2);
        double q1 = ai1 - a_seed[3 * j + 1] - (L[3] * d0 + L[4] * d1 + L[5] * d2);
        double q2 = ai2 - a_seed[3 * j + 2] - (L[6] * d0 + L[7] * d1 + L[8] * d2);
        double dx0 = q0 * inv_rc;
        double dx1 = q1 * inv_rc;
        double dx2 = q2 * inv_rc;
        double ds = 2.0 * (x0 * dx0 + x1 * dx1 + x2 * dx2);

        double p[4] = {1.0, x0, x1, x2};
        double dp[4] = {0.0, dx0, dx1, dx2};
        double P[16], dP[16];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                P[4 * r + c] = p[r] * p[c];
                dP[4 * r + c] = dp[r] * p[c] + p[r] * dp[c];
            }
        }

        int zj = z_atom[j];
        for (int m = 0; m < 4; ++m) {
            int km = k + m;
            if (km >= 0 && km < J) {
                int col = zj * J + km;
                double vm = val[m];
                double dvm_ds = dval[m] * ds;
                double *dst_row = dM_sh + col * 16;
                for (int q = 0; q < 16; ++q) {
                    atomicAdd(&dst_row[q], dvm_ds * P[q] + vm * dP[q]);
                }
            }
        }
    }
    __syncthreads();

    double *dM_g = dM_out + (size_t)atom * K16;
    for (int idx = threadIdx.x; idx < K16; idx += blockDim.x) {
        dM_g[idx] = dM_sh[idx];
    }
}

// Kernel 5: Accumulate parameter gradients dW, dc, de from M, dM, and u_seed.
// Launch: grid = n_atoms, block = 256.
__global__ void mmp_backward_params_kernel(
    int n_atoms, int S, int J, int n_heads,
    const int *__restrict__ z_atom,
    const int *__restrict__ struct_id,
    const double *__restrict__ M,       // [n_atoms, K, 16]
    const double *__restrict__ dM,      // [n_atoms, K, 16]
    const double *__restrict__ W,       // [n_heads, S, 48, K]
    const double *__restrict__ u_seed,  // [n_structs]
    double *__restrict__ dW,            // [n_heads, S, 48, K]
    double *__restrict__ dc,            // [S, K]
    double *__restrict__ de)            // [S]
{
    __shared__ double A[256];
    __shared__ double D[256];
    __shared__ double C[256];
    __shared__ double G[256];
    __shared__ double dA[256];
    __shared__ double dD[256];
    __shared__ double dC[256];
    __shared__ double dG[256];
    __shared__ double lam[48 * 16];
    __shared__ double dlam[48 * 16];

    int atom = blockIdx.x;
    if (atom >= n_atoms) return;
    int K = S * J;
    int K16 = K * 16;
    int center = z_atom[atom];
    int sid = struct_id[atom];
    double u_i = u_seed[sid];
    int tid = threadIdx.x;

    const double *M_i = M + (size_t)atom * K16;
    const double *dM_i = dM + (size_t)atom * K16;

    if (tid == 0) {
        atomicAdd(&de[center], u_i);
    }
    for (int k = tid; k < K; k += blockDim.x) {
        atomicAdd(&dc[(size_t)center * K + k], u_i * M_i[k * 16] + dM_i[k * 16]);
    }

    for (int h = 0; h < n_heads; ++h) {
        const double *W_hz = W + (((size_t)h * S + center) * 48 * K);
        double *dW_hz = dW + (((size_t)h * S + center) * 48 * K);

        // Compute A, D, C and dA, dD, dC
        {
            int row = tid >> 4;
            int col = tid & 15;
            int a = row >> 2, alpha = row & 3;
            int b = col >> 2, beta = col & 3;
            int z_col = 4 * alpha + beta;
            int ab = 4 * a + b;

            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            double ds0 = 0.0, ds1 = 0.0, ds2 = 0.0;
            const double *w0 = W_hz + (size_t)(0 * 16 + ab) * K;
            const double *w1 = W_hz + (size_t)(1 * 16 + ab) * K;
            const double *w2 = W_hz + (size_t)(2 * 16 + ab) * K;
            for (int k = 0; k < K; ++k) {
                double mk = M_i[k * 16 + z_col];
                double dmk = dM_i[k * 16 + z_col];
                double wk0 = w0[k], wk1 = w1[k], wk2 = w2[k];
                s0 += wk0 * mk;   ds0 += wk0 * dmk;
                s1 += wk1 * mk;   ds1 += wk1 * dmk;
                s2 += wk2 * mk;   ds2 += wk2 * dmk;
            }
            A[tid] = s0;  D[tid] = s1;  C[tid] = s2;
            dA[tid] = ds0; dD[tid] = ds1; dC[tid] = ds2;
        }
        __syncthreads();

        // G = (A @ D + C)^T; dG = (dA @ D + A @ dD + dC)^T
        {
            int row = tid >> 4;
            int col = tid & 15;
            double v = C[col * 16 + row];
            double dv = dC[col * 16 + row];
            for (int p = 0; p < 16; ++p) {
                v += A[col * 16 + p] * D[p * 16 + row];
                dv += dA[col * 16 + p] * D[p * 16 + row] + A[col * 16 + p] * dD[p * 16 + row];
            }
            G[tid] = v;
            dG[tid] = dv;
        }
        __syncthreads();

        // Unblock lam and dlam
        {
            int row = tid >> 4;
            int col = tid & 15;
            int a = row >> 2, alpha = row & 3;
            int b = col >> 2, beta = col & 3;
            int z_col = 4 * alpha + beta;
            int ab = 4 * a + b;

            double ba = 0.0, bd = 0.0;
            double dba = 0.0, dbd = 0.0;
            for (int p = 0; p < 16; ++p) {
                double g_rp = G[row * 16 + p];
                double dg_rp = dG[row * 16 + p];
                double d_cp = D[col * 16 + p];
                double dd_cp = dD[col * 16 + p];
                ba += g_rp * d_cp;
                dba += dg_rp * d_cp + g_rp * dd_cp;

                double a_pr = A[p * 16 + row];
                double da_pr = dA[p * 16 + row];
                double g_pc = G[p * 16 + col];
                double dg_pc = dG[p * 16 + col];
                bd += a_pr * g_pc;
                dbd += da_pr * g_pc + a_pr * dg_pc;
            }
            double bc = G[tid];
            double dbc = dG[tid];

            lam[(0 * 16 + ab) * 16 + z_col] = ba;
            lam[(1 * 16 + ab) * 16 + z_col] = bd;
            lam[(2 * 16 + ab) * 16 + z_col] = bc;

            dlam[(0 * 16 + ab) * 16 + z_col] = dba;
            dlam[(1 * 16 + ab) * 16 + z_col] = dbd;
            dlam[(2 * 16 + ab) * 16 + z_col] = dbc;
        }
        __syncthreads();

        // dW_hz[r, k] += sum_q ((u_i * lam[r, q] + dlam[r, q]) * M_i[k, q] + lam[r, q] * dM_i[k, q])
        int total_w = 48 * K;
        for (int idx = tid; idx < total_w; idx += blockDim.x) {
            int r = idx / K;
            int k = idx - r * K;
            double acc = 0.0;
            const double *lam_r = lam + r * 16;
            const double *dlam_r = dlam + r * 16;
            const double *mk = M_i + k * 16;
            const double *dmk = dM_i + k * 16;
            for (int q = 0; q < 16; ++q) {
                acc += (u_i * lam_r[q] + dlam_r[q]) * mk[q] + lam_r[q] * dmk[q];
            }
            atomicAdd(&dW_hz[idx], acc);
        }
        __syncthreads();
    }
}

} // namespace

extern "C" {

// Persistent GPU workspace for fast batch evaluation & training.
struct MMPWorkspace {
    int max_atoms;
    int max_edges;
    int max_structs;
    int S, J, K, n_heads;

    int *d_edge_ptr;
    int *d_edge_src;
    int *d_edge_dst;
    double *d_edge_d;
    int *d_z_atom;
    int *d_struct_id;

    double *d_W;
    double *d_c;
    double *d_e;

    double *d_M;
    double *d_sym;
    double *d_E;
    double *d_F;
    double *d_vir;

    double *d_u_seed;
    double *d_a_seed;
    double *d_L_seed;
    double *d_dM;
    double *d_dW;
    double *d_dc;
    double *d_de;
};

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return -1; \
    } \
} while (0)

void *mmp_create(int max_atoms, int max_edges, int max_structs, int S, int J, int n_heads) {
    MMPWorkspace *ws = new MMPWorkspace();
    ws->max_atoms = max_atoms;
    ws->max_edges = max_edges;
    ws->max_structs = max_structs;
    ws->S = S;
    ws->J = J;
    ws->K = S * J;
    ws->n_heads = n_heads;
    int K = ws->K;
    int nh = n_heads > 0 ? n_heads : 1;

    cudaMalloc(&ws->d_edge_ptr, (size_t)(max_atoms + 1) * sizeof(int));
    cudaMalloc(&ws->d_edge_src, (size_t)max_edges * sizeof(int));
    cudaMalloc(&ws->d_edge_dst, (size_t)max_edges * sizeof(int));
    cudaMalloc(&ws->d_edge_d, (size_t)max_edges * 3 * sizeof(double));
    cudaMalloc(&ws->d_z_atom, (size_t)max_atoms * sizeof(int));
    cudaMalloc(&ws->d_struct_id, (size_t)max_atoms * sizeof(int));

    cudaMalloc(&ws->d_W, (size_t)nh * S * 48 * K * sizeof(double));
    cudaMalloc(&ws->d_c, (size_t)S * K * sizeof(double));
    cudaMalloc(&ws->d_e, (size_t)S * sizeof(double));

    cudaMalloc(&ws->d_M, (size_t)max_atoms * K * 16 * sizeof(double));
    cudaMalloc(&ws->d_sym, (size_t)max_atoms * K * 16 * sizeof(double));
    cudaMalloc(&ws->d_E, (size_t)max_structs * sizeof(double));
    cudaMalloc(&ws->d_F, (size_t)max_atoms * 3 * sizeof(double));
    cudaMalloc(&ws->d_vir, (size_t)max_structs * 9 * sizeof(double));

    cudaMalloc(&ws->d_u_seed, (size_t)max_structs * sizeof(double));
    cudaMalloc(&ws->d_a_seed, (size_t)max_atoms * 3 * sizeof(double));
    cudaMalloc(&ws->d_L_seed, (size_t)max_structs * 9 * sizeof(double));
    cudaMalloc(&ws->d_dM, (size_t)max_atoms * K * 16 * sizeof(double));
    cudaMalloc(&ws->d_dW, (size_t)nh * S * 48 * K * sizeof(double));
    cudaMalloc(&ws->d_dc, (size_t)S * K * sizeof(double));
    cudaMalloc(&ws->d_de, (size_t)S * sizeof(double));

    return (void *)ws;
}

void mmp_destroy(void *handle) {
    if (!handle) return;
    MMPWorkspace *ws = (MMPWorkspace *)handle;
    cudaFree(ws->d_edge_ptr);
    cudaFree(ws->d_edge_src);
    cudaFree(ws->d_edge_dst);
    cudaFree(ws->d_edge_d);
    cudaFree(ws->d_z_atom);
    cudaFree(ws->d_struct_id);
    cudaFree(ws->d_W);
    cudaFree(ws->d_c);
    cudaFree(ws->d_e);
    cudaFree(ws->d_M);
    cudaFree(ws->d_sym);
    cudaFree(ws->d_E);
    cudaFree(ws->d_F);
    cudaFree(ws->d_vir);
    cudaFree(ws->d_u_seed);
    cudaFree(ws->d_a_seed);
    cudaFree(ws->d_L_seed);
    cudaFree(ws->d_dM);
    cudaFree(ws->d_dW);
    cudaFree(ws->d_dc);
    cudaFree(ws->d_de);
    delete ws;
}

int mmp_forward(
    void *handle,
    int n_atoms, int n_edges, int n_structs, double rc,
    const int *edge_ptr, const int *edge_src, const int *edge_dst,
    const double *edge_d, const int *z_atom, const int *struct_id,
    const double *W, const double *c_lin, const double *e_base,
    double *E_out, double *F_out, double *vir_out)
{
    MMPWorkspace *ws = (MMPWorkspace *)handle;
    int S = ws->S, J = ws->J, K = ws->K, nh = ws->n_heads;

    CUDA_CHECK(cudaMemcpy(ws->d_edge_ptr, edge_ptr, (size_t)(n_atoms + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (n_edges > 0) {
        CUDA_CHECK(cudaMemcpy(ws->d_edge_src, edge_src, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws->d_edge_dst, edge_dst, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws->d_edge_d, edge_d, (size_t)n_edges * 3 * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(ws->d_z_atom, z_atom, (size_t)n_atoms * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws->d_struct_id, struct_id, (size_t)n_atoms * sizeof(int), cudaMemcpyHostToDevice));

    if (nh > 0) {
        CUDA_CHECK(cudaMemcpy(ws->d_W, W, (size_t)nh * S * 48 * K * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(ws->d_c, c_lin, (size_t)S * K * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws->d_e, e_base, (size_t)S * sizeof(double), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(ws->d_E, 0, (size_t)n_structs * sizeof(double)));
    CUDA_CHECK(cudaMemset(ws->d_F, 0, (size_t)n_atoms * 3 * sizeof(double)));
    CUDA_CHECK(cudaMemset(ws->d_vir, 0, (size_t)n_structs * 9 * sizeof(double)));

    size_t sh_M = (size_t)K * 16 * sizeof(double);
    if (n_atoms > 0) {
        mmp_forward_moments_kernel<<<n_atoms, 128, sh_M>>>(
            n_atoms, S, J, rc, ws->d_edge_ptr, ws->d_edge_dst, ws->d_edge_d, ws->d_z_atom, ws->d_M);
        mmp_head_forward_kernel<<<n_atoms, 256>>>(
            n_atoms, S, J, nh, ws->d_z_atom, ws->d_struct_id, ws->d_M, ws->d_W, ws->d_c, ws->d_e,
            ws->d_E, ws->d_sym);
    }
    if (n_edges > 0) {
        int blocks = (n_edges + 255) / 256;
        mmp_edge_forces_kernel<<<blocks, 256>>>(
            n_edges, S, J, rc, ws->d_edge_src, ws->d_edge_dst, ws->d_edge_d, ws->d_z_atom,
            ws->d_struct_id, ws->d_sym, ws->d_F, ws->d_vir);
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(E_out, ws->d_E, (size_t)n_structs * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_out, ws->d_F, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vir_out, ws->d_vir, (size_t)n_structs * 9 * sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

// Must be called immediately after mmp_forward on the same batch (reuses d_edge_*, d_z_atom, d_M, d_W).
int mmp_backward(
    void *handle,
    int n_atoms, int n_structs, double rc,
    const double *u_seed, const double *a_seed, const double *L_seed,
    double *dW_out, double *dc_out, double *de_out)
{
    MMPWorkspace *ws = (MMPWorkspace *)handle;
    int S = ws->S, J = ws->J, K = ws->K, nh = ws->n_heads;

    CUDA_CHECK(cudaMemcpy(ws->d_u_seed, u_seed, (size_t)n_structs * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws->d_a_seed, a_seed, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws->d_L_seed, L_seed, (size_t)n_structs * 9 * sizeof(double), cudaMemcpyHostToDevice));

    if (nh > 0) {
        CUDA_CHECK(cudaMemset(ws->d_dW, 0, (size_t)nh * S * 48 * K * sizeof(double)));
    }
    CUDA_CHECK(cudaMemset(ws->d_dc, 0, (size_t)S * K * sizeof(double)));
    CUDA_CHECK(cudaMemset(ws->d_de, 0, (size_t)S * sizeof(double)));

    size_t sh_M = (size_t)K * 16 * sizeof(double);
    if (n_atoms > 0) {
        mmp_backward_dM_kernel<<<n_atoms, 128, sh_M>>>(
            n_atoms, S, J, rc, ws->d_edge_ptr, ws->d_edge_dst, ws->d_edge_d, ws->d_z_atom,
            ws->d_struct_id, ws->d_a_seed, ws->d_L_seed, ws->d_dM);
        mmp_backward_params_kernel<<<n_atoms, 256>>>(
            n_atoms, S, J, nh, ws->d_z_atom, ws->d_struct_id, ws->d_M, ws->d_dM, ws->d_W,
            ws->d_u_seed, ws->d_dW, ws->d_dc, ws->d_de);
    }
    CUDA_CHECK(cudaGetLastError());

    if (nh > 0) {
        CUDA_CHECK(cudaMemcpy(dW_out, ws->d_dW, (size_t)nh * S * 48 * K * sizeof(double), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaMemcpy(dc_out, ws->d_dc, (size_t)S * K * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(de_out, ws->d_de, (size_t)S * sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

} // extern "C"
