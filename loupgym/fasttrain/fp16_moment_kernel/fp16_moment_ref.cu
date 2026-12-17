#include "fp16_moment_common.cuh"

namespace fp16m {

// ============================================================================
// Matched FP64 Reference / Hybrid Control (1 warp per atom, ordinary FP64)
// ============================================================================
struct WarpSmemRef64 {
    double M[16 * 16];
    double V[16 * 16];
    double V2[16 * 16];
    double tmp[16 * 16];
};

__global__ void k1_fp16m_ref64_center(
    int N, int S, double inv_rc,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ z,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    const double *__restrict__ W_all,
    const double *__restrict__ b_all,
    double *__restrict__ g_all,
    double *__restrict__ F_out,
    double *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 2;
    __shared__ WarpSmemRef64 s_mem[WARPS_PER_BLOCK];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    WarpSmemRef64 &sm = s_mem[warp_id];
    double ri0 = r[atom * 3 + 0];
    double ri1 = r[atom * 3 + 1];
    double ri2 = r[atom * 3 + 2];
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];

    // Zero M_flat[16, 16]: row = 4m + sp, col = 4a + b
    for (int idx = lane; idx < 256; idx += 32) sm.M[idx] = 0.0;
    __syncwarp();

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        for (int e = e_begin; e < e_end; ++e) {
            int j = dst[e];
            double n0 = static_cast<double>(shift[e * 3 + 0]);
            double n1 = static_cast<double>(shift[e * 3 + 1]);
            double n2 = static_cast<double>(shift[e * 3 + 2]);
            double x0 = (r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_rc;
            double x1 = (r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_rc;
            double x2 = (r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_rc;
            double s = x0 * x0 + x1 * x1 + x2 * x2;
            if (s >= 1.0) continue;
            double u = 1.0 - s;
            double u2 = u * u, u3 = u2 * u;
            double q[4] = {s * s, s * s * s, u2, u3};
            double p[4] = {1.0, x0, x1, x2};
            // Accumulate into M_flat[4m+sp, 4a+b] (64 entries = 2 per lane)
            for (int idx = lane; idx < 64; idx += 32) {
                int m = idx >> 4;
                int ab = idx & 15;
                int a = ab >> 2, b = ab & 3;
                sm.M[(m * 4 + sp) * 16 + ab] += u3 * q[m] * p[a] * p[b];
            }
        }
    }
    __syncwarp();

    int center = z[atom];
    const double *Wc = W_all + center * 256;
    const double *bc = b_all + center * 256;

    // sm.tmp = Wc * M + bc
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        double sum = bc[idx];
        for (int k = 0; k < 16; ++k) sum += Wc[r16 * 16 + k] * sm.M[k * 16 + c16];
        sm.tmp[idx] = sum;
    }
    __syncwarp();

    // V = block(tmp)
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        int m = r16 >> 2, a = r16 & 3, z_sp = c16 >> 2, b = c16 & 3;
        sm.V[idx] = sm.tmp[(m * 4 + z_sp) * 16 + (a * 4 + b)];
    }
    __syncwarp();

    // V2 = V * V
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        double sum = 0.0;
        for (int k = 0; k < 16; ++k) sum += sm.V[r16 * 16 + k] * sm.V[k * 16 + c16];
        sm.V2[idx] = sum;
    }
    __syncwarp();

    // V3 = V2 * V -> sm.tmp
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        double sum = 0.0;
        for (int k = 0; k < 16; ++k) sum += sm.V2[r16 * 16 + k] * sm.V[k * 16 + c16];
        sm.tmp[idx] = sum;
    }
    __syncwarp();

    // E = 0.25 * tr(V2 * V2)
    double e_part = 0.0;
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        e_part += sm.V2[r16 * 16 + c16] * sm.V2[c16 * 16 + r16];
    }
    for (int off = 16; off > 0; off >>= 1) e_part += __shfl_down_sync(0xffffffff, e_part, off);
    if (lane == 0) totals[atom * 10 + 0] = 0.25 * e_part;

    // Lambda = block(V3^T) -> sm.V
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        int m = r16 >> 2, z_sp = r16 & 3, a = c16 >> 2, b = c16 & 3;
        sm.V[idx] = sm.tmp[(z_sp * 4 + b) * 16 + (m * 4 + a)];
    }
    __syncwarp();

    // Y = Wc^T * Lambda -> sm.tmp
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        double sum = 0.0;
        for (int k = 0; k < 16; ++k) sum += Wc[k * 16 + r16] * sm.V[k * 16 + c16];
        sm.tmp[idx] = sum;
    }
    __syncwarp();

    // D = Y + subT(Y) -> sm.M
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        int a = c16 >> 2, b = c16 & 3;
        sm.M[idx] = sm.tmp[idx] + sm.tmp[r16 * 16 + b * 4 + a];
    }
    __syncwarp();

    // D' -> sm.V2
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        int m = r16 >> 2, z_sp = r16 & 3;
        double sum = 0.0;
        for (int n = 0; n < 4; ++n) sum += c_J_F64[n * 4 + m] * sm.M[(n * 4 + z_sp) * 16 + c16];
        sm.V2[idx] = sum;
    }
    __syncwarp();

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    double vir_acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        for (int e = e_begin + lane; e < e_end; e += 32) {
            int j = dst[e];
            double n0 = static_cast<double>(shift[e * 3 + 0]);
            double n1 = static_cast<double>(shift[e * 3 + 1]);
            double n2 = static_cast<double>(shift[e * 3 + 2]);
            double x0 = (r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_rc;
            double x1 = (r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_rc;
            double x2 = (r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_rc;
            double s = x0 * x0 + x1 * x1 + x2 * x2;
            if (s >= 1.0) {
                g_all[e * 3 + 0] = 0.0;
                g_all[e * 3 + 1] = 0.0;
                g_all[e * 3 + 2] = 0.0;
                continue;
            }
            double u = 1.0 - s;
            double u2 = u * u, u3 = u2 * u;
            double q[4] = {s * s, s * s * s, u2, u3};
            double p[4] = {1.0, x0, x1, x2};
            double v[3] = {0, 0, 0}, w[4] = {0, 0, 0, 0};
            for (int m = 0; m < 4; ++m) {
                double qm = q[m];
                const double *Dm = sm.M + (m * 4 + sp) * 16;
                const double *Dpm = sm.V2 + (m * 4 + sp) * 16;
                for (int a = 0; a < 4; ++a) {
                    double qa = qm * p[a];
                    v[0] += qa * Dm[a * 4 + 1];
                    v[1] += qa * Dm[a * 4 + 2];
                    v[2] += qa * Dm[a * 4 + 3];
                    w[0] += qa * Dpm[a * 4 + 0];
                    w[1] += qa * Dpm[a * 4 + 1];
                    w[2] += qa * Dpm[a * 4 + 2];
                    w[3] += qa * Dpm[a * 4 + 3];
                }
            }
            double lam = u2 * (p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3]);
            double g0 = u3 * v[0] + lam * x0;
            double g1 = u3 * v[1] + lam * x1;
            double g2 = u3 * v[2] + lam * x2;
            g_all[e * 3 + 0] = g0;
            g_all[e * 3 + 1] = g1;
            g_all[e * 3 + 2] = g2;
            fx_acc += g0; fy_acc += g1; fz_acc += g2;
            vir_acc[0] -= g0 * x0; vir_acc[1] -= g0 * x1; vir_acc[2] -= g0 * x2;
            vir_acc[3] -= g1 * x0; vir_acc[4] -= g1 * x1; vir_acc[5] -= g1 * x2;
            vir_acc[6] -= g2 * x0; vir_acc[7] -= g2 * x1; vir_acc[8] -= g2 * x2;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        fx_acc += __shfl_down_sync(0xffffffff, fx_acc, off);
        fy_acc += __shfl_down_sync(0xffffffff, fy_acc, off);
        fz_acc += __shfl_down_sync(0xffffffff, fz_acc, off);
        for (int m = 0; m < 9; ++m) vir_acc[m] += __shfl_down_sync(0xffffffff, vir_acc[m], off);
    }
    if (lane == 0) {
        F_out[atom * 3 + 0] = fx_acc * inv_rc;
        F_out[atom * 3 + 1] = fy_acc * inv_rc;
        F_out[atom * 3 + 2] = fz_acc * inv_rc;
        for (int m = 0; m < 9; ++m) totals[atom * 10 + 1 + m] = vir_acc[m];
    }
}

__global__ void k2_fp16m_ref64_incoming(
    int N, double inv_rc,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const double *__restrict__ g_all,
    double *__restrict__ F_out) {
    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;
    int b = in_off[atom], e_end = in_off[atom + 1];
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int idx = b; idx < e_end; ++idx) {
        int e = in_edge_idx[idx];
        fx -= g_all[e * 3 + 0];
        fy -= g_all[e * 3 + 1];
        fz -= g_all[e * 3 + 2];
    }
    F_out[atom * 3 + 0] += fx * inv_rc;
    F_out[atom * 3 + 1] += fy * inv_rc;
    F_out[atom * 3 + 2] += fz * inv_rc;
}

__global__ void k3_fp16m_ref64_reduce(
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
        for (int m = 0; m < 9; ++m) virial_out[m] = s_acc[1 + m][0];
    }
}

void launch_fp16m_ref64(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,
    const double *H,
    const int *z,
    Workspace &ws,
    cudaStream_t stream) {
    int N = graph.N;
    {
        int threads = 2 * 32;
        int blocks = (N + 1) / 2;
        k1_fp16m_ref64_center<<<blocks, threads, 0, stream>>>(
            N, graph.S, params.inv_rc, r, H, z,
            graph.dst, graph.shift, graph.atom_sp_off,
            params.W_f64, params.b_f64,
            ws.g_all_f64, ws.F_out_f64, ws.totals_f64);
    }
    {
        int threads = 128;
        int blocks = (N + threads - 1) / threads;
        k2_fp16m_ref64_incoming<<<blocks, threads, 0, stream>>>(
            N, params.inv_rc, graph.in_off, graph.in_edge_idx, ws.g_all_f64, ws.F_out_f64);
    }
    {
        k3_fp16m_ref64_reduce<<<1, 256, 0, stream>>>(
            N, ws.totals_f64, ws.E_out_f64, ws.virial_out_f64);
    }
}

} // namespace fp16m
