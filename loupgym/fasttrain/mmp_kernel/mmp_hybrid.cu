#include "mmp_common.cuh"

namespace mmp {

// ============================================================================
// Hybrid Control: Matched FP64 ordinary arithmetic (no DMMA padding overhead)
// Same exact model weights, candidate graph, conservative physics & virial.
// ============================================================================

__global__ void k1_hybrid_forward_atom(
    int N, int S, double inv_rc,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    double *__restrict__ d_all,
    double *__restrict__ x_all,
    double *__restrict__ M_all) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;

    double ri0 = r[atom * 3 + 0];
    double ri1 = r[atom * 3 + 1];
    double ri2 = r[atom * 3 + 2];

    // H has cell vectors as columns: d = r_j - r_i + H * n
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];

    int K = S * 16;
    double *M_atom = M_all + static_cast<size_t>(atom) * K * 16;
    for (int i = 0; i < K * 16; ++i) M_atom[i] = 0.0;

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        double *M_sp = M_atom + sp * 256;

        for (int e = e_begin; e < e_end; ++e) {
            int j = dst[e];
            double n0 = static_cast<double>(shift[e * 3 + 0]);
            double n1 = static_cast<double>(shift[e * 3 + 1]);
            double n2 = static_cast<double>(shift[e * 3 + 2]);

            double d0 = r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2;
            double d1 = r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2;
            double d2 = r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2;

            d_all[e * 3 + 0] = d0;
            d_all[e * 3 + 1] = d1;
            d_all[e * 3 + 2] = d2;

            double x0 = d0 * inv_rc;
            double x1 = d1 * inv_rc;
            double x2 = d2 * inv_rc;

            x_all[e * 3 + 0] = x0;
            x_all[e * 3 + 1] = x1;
            x_all[e * 3 + 2] = x2;

            double s = x0 * x0 + x1 * x1 + x2 * x2;
            if (s >= 1.0) continue;

            double u = 16.0 * s;
            int k = static_cast<int>(u);
            if (k >= 16) k = 15;
            double t = u - static_cast<double>(k);
            double t2 = t * t;
            double t3 = t2 * t;
            double omt = 1.0 - t;

            double B[4];
            B[0] = (omt * omt * omt) * (1.0 / 6.0);
            B[1] = (4.0 - 6.0 * t2 + 3.0 * t3) * (1.0 / 6.0);
            B[2] = (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) * (1.0 / 6.0);
            B[3] = t3 * (1.0 / 6.0);

            double p[4] = {1.0, x0, x1, x2};
            double P[16];
            #pragma unroll
            for (int a = 0; a < 4; ++a)
                #pragma unroll
                for (int b = 0; b < 4; ++b)
                    P[a * 4 + b] = p[a] * p[b];

            int hmax = (16 - k < 4) ? (16 - k) : 4;
            for (int h = 0; h < hmax; ++h) {
                double bh = B[h];
                double *dst_row = M_sp + (k + h) * 16;
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    dst_row[m] += bh * P[m];
                }
            }
        }
    }
}

__global__ void k2_hybrid_head(
    int N, int S,
    const int *__restrict__ z,
    const double *__restrict__ W,
    const double *__restrict__ c,
    const double *__restrict__ base,
    const double *__restrict__ M_all,
    double *__restrict__ D_all,
    double *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 2;
    __shared__ double s_M[WARPS_PER_BLOCK][64 * 16];
    __shared__ double s_Z[WARPS_PER_BLOCK][48 * 16];
    __shared__ double s_A[WARPS_PER_BLOCK][16 * 16];
    __shared__ double s_B[WARPS_PER_BLOCK][16 * 16];
    __shared__ double s_V[WARPS_PER_BLOCK][16 * 16];
    __shared__ double s_G[WARPS_PER_BLOCK][16 * 16];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    int K = S * 16;
    int center = z[atom];
    const double *Wz = W + static_cast<size_t>(center) * 48 * K;
    const double *cz = c + static_cast<size_t>(center) * K;
    double base_z = base[center];

    double *M = s_M[warp_id];
    double *Z = s_Z[warp_id];
    double *A = s_A[warp_id];
    double *B = s_B[warp_id];
    double *V = s_V[warp_id];
    double *G = s_G[warp_id];

    const double *M_in = M_all + static_cast<size_t>(atom) * K * 16;
    for (int idx = lane; idx < K * 16; idx += 32) M[idx] = M_in[idx];
    __syncwarp();

    // Z[48, 16] = Wz[48, K] * M[K, 16]
    for (int idx = lane; idx < 48 * 16; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        double sum = 0.0;
        const double *wrow = Wz + r * K;
        for (int k = 0; k < K; ++k) {
            sum += wrow[k] * M[k * 16 + col];
        }
        Z[idx] = sum;
    }
    __syncwarp();

    // Block permutation into A, B, C (C stored in V)
    for (int idx = lane; idx < 256; idx += 32) {
        int row = idx >> 4;
        int col = idx & 15;
        int a = row >> 2, alpha = row & 3;
        int b = col >> 2, beta = col & 3;
        int z_col = (alpha << 2) + beta;
        A[idx] = Z[(0 + (a << 2) + b) * 16 + z_col];
        B[idx] = Z[(16 + (a << 2) + b) * 16 + z_col];
        V[idx] = Z[(32 + (a << 2) + b) * 16 + z_col];
    }
    __syncwarp();

    // V = A * B + C
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        double sum = V[idx];
        for (int k = 0; k < 16; ++k) {
            sum += A[r * 16 + k] * B[k * 16 + col];
        }
        G[idx] = sum; // temp hold V in G
    }
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        V[idx] = G[idx];
    }
    __syncwarp();

    // Energy: base_z + c^T M[:,0] + 0.5 * tr(V^2)
    double tr_part = 0.0;
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        tr_part += V[r * 16 + col] * V[col * 16 + r];
    }
    double pair_part = 0.0;
    for (int k = lane; k < K; k += 32) {
        pair_part += cz[k] * M[k * 16 + 0];
    }
    double e_lane = 0.5 * tr_part + pair_part;
    for (int off = 16; off > 0; off >>= 1) {
        e_lane += __shfl_down_sync(0xffffffff, e_lane, off);
    }
    if (lane == 0) {
        totals[atom * 10 + 0] = base_z + e_lane;
    }

    // G = V^T
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        G[col * 16 + r] = V[idx];
    }
    __syncwarp();

    // bar_A = G * B^T, bar_B = A^T * G, bar_C = G -> unblock into Z[48, 16]
    for (int idx = lane; idx < 256; idx += 32) {
        int row = idx >> 4;
        int col = idx & 15;
        double sA = 0.0, sB = 0.0;
        for (int k = 0; k < 16; ++k) {
            sA += G[row * 16 + k] * B[col * 16 + k];
            sB += A[k * 16 + row] * G[k * 16 + col];
        }
        int a = row >> 2, alpha = row & 3;
        int b = col >> 2, beta = col & 3;
        int z_col = (alpha << 2) + beta;
        Z[(0 + (a << 2) + b) * 16 + z_col] = sA;
        Z[(16 + (a << 2) + b) * 16 + z_col] = sB;
        Z[(32 + (a << 2) + b) * 16 + z_col] = G[idx];
    }
    __syncwarp();

    // Y[K, 16] = Wz^T * Z + c e_00^T, then symmetrize D = Y + Y^T
    for (int idx = lane; idx < K * 16; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        double sum = (col == 0) ? cz[r] : 0.0;
        for (int h = 0; h < 48; ++h) {
            sum += Wz[h * K + r] * Z[h * 16 + col];
        }
        M[idx] = sum;
    }
    __syncwarp();

    double *D_out = D_all + static_cast<size_t>(atom) * K * 16;
    for (int idx = lane; idx < K * 16; idx += 32) {
        int mat = idx >> 4;
        int elem = idx & 15;
        int r4 = elem >> 2;
        int c4 = elem & 3;
        D_out[idx] = M[mat * 16 + r4 * 4 + c4] + M[mat * 16 + c4 * 4 + r4];
    }
}

__global__ void k3_hybrid_reverse_edge(
    int N, int S, double inv_rc,
    const int *__restrict__ atom_sp_off,
    const double *__restrict__ x_all,
    const double *__restrict__ D_all,
    double *__restrict__ g_all) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;

    int K = S * 16;
    const double *D_atom = D_all + static_cast<size_t>(atom) * K * 16;

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        const double *D_sp = D_atom + sp * 256;

        for (int e = e_begin; e < e_end; ++e) {
            double x0 = x_all[e * 3 + 0];
            double x1 = x_all[e * 3 + 1];
            double x2 = x_all[e * 3 + 2];
            double s = x0 * x0 + x1 * x1 + x2 * x2;
            if (s >= 1.0) {
                g_all[e * 3 + 0] = 0.0;
                g_all[e * 3 + 1] = 0.0;
                g_all[e * 3 + 2] = 0.0;
                continue;
            }
            double u = 16.0 * s;
            int k = static_cast<int>(u);
            if (k >= 16) k = 15;
            double t = u - static_cast<double>(k);
            double t2 = t * t;
            double t3 = t2 * t;
            double omt = 1.0 - t;

            double B[4], Bp[4];
            B[0] = (omt * omt * omt) * (1.0 / 6.0);
            B[1] = (4.0 - 6.0 * t2 + 3.0 * t3) * (1.0 / 6.0);
            B[2] = (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) * (1.0 / 6.0);
            B[3] = t3 * (1.0 / 6.0);

            Bp[0] = 16.0 * (-3.0 * omt * omt) * (1.0 / 6.0);
            Bp[1] = 16.0 * (-12.0 * t + 9.0 * t2) * (1.0 / 6.0);
            Bp[2] = 16.0 * (3.0 + 6.0 * t - 9.0 * t2) * (1.0 / 6.0);
            Bp[3] = 16.0 * (3.0 * t2) * (1.0 / 6.0);

            double p[4] = {1.0, x0, x1, x2};
            double v[4] = {0.0, 0.0, 0.0, 0.0};
            double w[4] = {0.0, 0.0, 0.0, 0.0};

            int hmax = (16 - k < 4) ? (16 - k) : 4;
            for (int h = 0; h < hmax; ++h) {
                double bh = B[h];
                double bph = Bp[h];
                const double *Dm = D_sp + (k + h) * 16;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    double dp = Dm[r * 4 + 0] * p[0] + Dm[r * 4 + 1] * p[1] +
                                Dm[r * 4 + 2] * p[2] + Dm[r * 4 + 3] * p[3];
                    v[r] += bh * dp;
                    w[r] += bph * dp;
                }
            }
            double pw = p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3];
            g_all[e * 3 + 0] = (v[1] + x0 * pw) * inv_rc;
            g_all[e * 3 + 1] = (v[2] + x1 * pw) * inv_rc;
            g_all[e * 3 + 2] = (v[3] + x2 * pw) * inv_rc;
        }
    }
}

__global__ void k4_hybrid_incidence(
    int N, int S,
    const int *__restrict__ atom_sp_off,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const double *__restrict__ d_all,
    const double *__restrict__ g_all,
    double *__restrict__ F_out,
    double *__restrict__ totals) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;

    int out_begin = atom_sp_off[atom * S];
    int out_end = atom_sp_off[(atom + 1) * S];
    int in_begin = in_off[atom];
    int in_end = in_off[atom + 1];

    double fx = 0.0, fy = 0.0, fz = 0.0;
    double v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int e = out_begin; e < out_end; ++e) {
        double gx = g_all[e * 3 + 0];
        double gy = g_all[e * 3 + 1];
        double gz = g_all[e * 3 + 2];
        double dx = d_all[e * 3 + 0];
        double dy = d_all[e * 3 + 1];
        double dz = d_all[e * 3 + 2];
        fx += gx; fy += gy; fz += gz;
        // virial = -sum g * d^T -> accumulate +g * d^T here, negate in reduce
        v[0] += gx * dx; v[1] += gx * dy; v[2] += gx * dz;
        v[3] += gy * dx; v[4] += gy * dy; v[5] += gy * dz;
        v[6] += gz * dx; v[7] += gz * dy; v[8] += gz * dz;
    }
    for (int idx = in_begin; idx < in_end; ++idx) {
        int e = in_edge_idx[idx];
        fx -= g_all[e * 3 + 0];
        fy -= g_all[e * 3 + 1];
        fz -= g_all[e * 3 + 2];
    }

    F_out[atom * 3 + 0] = fx;
    F_out[atom * 3 + 1] = fy;
    F_out[atom * 3 + 2] = fz;
    for (int m = 0; m < 9; ++m) {
        totals[atom * 10 + 1 + m] = v[m];
    }
}

__global__ void k5_hybrid_reduce(
    int N,
    const double *__restrict__ totals,
    double *__restrict__ E_out,
    double *__restrict__ virial_out) {

    int tid = threadIdx.x;
    __shared__ double s_acc[10][256];
    double acc[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < N; i += blockDim.x) {
        for (int m = 0; m < 10; ++m) acc[m] += totals[i * 10 + m];
    }
    for (int m = 0; m < 10; ++m) s_acc[m][tid] = acc[m];
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int m = 0; m < 10; ++m) s_acc[m][tid] += s_acc[m][tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *E_out = s_acc[0][0];
        for (int m = 0; m < 9; ++m) virial_out[m] = -s_acc[1 + m][0];
    }
}

void launch_mmp_hybrid(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,
    const double *H,
    const int *z,
    Workspace &ws,
    cudaStream_t stream) {

    int N = graph.N;
    int S = graph.S;
    int threads = 128;
    int blocks = (N + threads - 1) / threads;

    k1_hybrid_forward_atom<<<blocks, threads, 0, stream>>>(
        N, S, params.inv_rc, r, H, graph.dst, graph.shift,
        graph.atom_sp_off, ws.d_all, ws.x_all, ws.M_all);

    {
        int h_threads = 2 * 32;
        int h_blocks = (N + 1) / 2;
        k2_hybrid_head<<<h_blocks, h_threads, 0, stream>>>(
            N, S, z, params.W, params.c, params.base,
            ws.M_all, ws.D_all, ws.totals);
    }

    k3_hybrid_reverse_edge<<<blocks, threads, 0, stream>>>(
        N, S, params.inv_rc, graph.atom_sp_off, ws.x_all, ws.D_all, ws.g_all);

    k4_hybrid_incidence<<<blocks, threads, 0, stream>>>(
        N, S, graph.atom_sp_off, graph.in_off, graph.in_edge_idx,
        ws.d_all, ws.g_all, ws.F_out, ws.totals);

    k5_hybrid_reduce<<<1, 256, 0, stream>>>(
        N, ws.totals, ws.E_out, ws.virial_out);
}

} // namespace mmp
