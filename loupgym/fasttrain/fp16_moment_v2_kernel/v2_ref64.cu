#include "v2_common.cuh"

namespace v2m {

struct WarpSmemV2Ref64 {
    double M[16 * 16];
    double V[16 * 16];
    double V2[16 * 16];
    double tmp[16 * 16];
};

__global__ void k1_v2_ref64_center(
    int N, int S, double rc, double inv_rc,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ z,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    const double *__restrict__ W_all,
    const double *__restrict__ b_all,
    const double *__restrict__ pair_all,
    double *__restrict__ g_all,
    double *__restrict__ F_out,
    double *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 2;
    __shared__ WarpSmemV2Ref64 s_mem[WARPS_PER_BLOCK];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    WarpSmemV2Ref64 &sm = s_mem[warp_id];
    int center = z[atom];

    double ri0 = r[atom * 3 + 0], ri1 = r[atom * 3 + 1], ri2 = r[atom * 3 + 2];
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];

    for (int idx = lane; idx < 256; idx += 32) sm.M[idx] = 0.0;
    __syncwarp();

    double e_pair_acc = 0.0;

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        const double *pw = pair_all + (center * S + sp) * 4;

        for (int e = e_begin; e < e_end; ++e) {
            int j = dst[e];
            double n0 = static_cast<double>(shift[e * 3 + 0]);
            double n1 = static_cast<double>(shift[e * 3 + 1]);
            double n2 = static_cast<double>(shift[e * 3 + 2]);
            double d0 = r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2;
            double d1 = r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2;
            double d2 = r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2;
            double r2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (r2 >= rc * rc || r2 <= 1e-18) continue;

            double dist = sqrt(r2);
            double inv_r = 1.0 / dist;
            double w, dw_dr, R[4], dR[4];
            eval_warped_radial(dist, rc, inv_rc, w, dw_dr, R, dR);

            if (lane == 0) {
                e_pair_acc += pw[0] * R[0] + pw[1] * R[1] + pw[2] * R[2] + pw[3] * R[3];
            }

            double Y[16];
            eval_Y_l3(d0 * inv_r, d1 * inv_r, d2 * inv_r, Y);
            for (int idx = lane; idx < 64; idx += 32) {
                int m = idx >> 2, k = idx & 3;
                sm.M[m * 16 + sp * 4 + k] += Y[m] * R[k];
            }
        }
    }
    __syncwarp();

    const double *Wc = W_all + center * 256;
    const double *bc = b_all + center * 256;

    // V = Wc * M + bc
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        double sum = bc[idx];
        for (int k = 0; k < 16; ++k) sum += Wc[r16 * 16 + k] * sm.M[k * 16 + c16];
        sm.V[idx] = sum;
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

    // E = e_pair + 0.25 * tr(V2 * V2)
    double e_part = 0.0;
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        e_part += sm.V2[r16 * 16 + c16] * sm.V2[c16 * 16 + r16];
    }
    for (int off = 16; off > 0; off >>= 1) e_part += __shfl_down_sync(0xffffffff, e_part, off);
    if (lane == 0) totals[atom * 10 + 0] = e_pair_acc + 0.25 * e_part;

    // D = Wc^T * V3^T -> sm.M
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        double sum = 0.0;
        for (int k = 0; k < 16; ++k) sum += Wc[k * 16 + r16] * sm.tmp[c16 * 16 + k];
        sm.M[idx] = sum;
    }
    __syncwarp();

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    double vir_acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        const double *pw = pair_all + (center * S + sp) * 4;

        for (int e = e_begin + lane; e < e_end; e += 32) {
            int j = dst[e];
            double n0 = static_cast<double>(shift[e * 3 + 0]);
            double n1 = static_cast<double>(shift[e * 3 + 1]);
            double n2 = static_cast<double>(shift[e * 3 + 2]);
            double d0 = r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2;
            double d1 = r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2;
            double d2 = r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2;
            double r2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (r2 >= rc * rc || r2 <= 1e-18) {
                g_all[e * 3 + 0] = 0.0;
                g_all[e * 3 + 1] = 0.0;
                g_all[e * 3 + 2] = 0.0;
                continue;
            }
            double dist = sqrt(r2);
            double inv_r = 1.0 / dist;
            double ux = d0 * inv_r, uy = d1 * inv_r, uz = d2 * inv_r;

            double w, dw_dr, R[4], dR[4];
            eval_warped_radial(dist, rc, inv_rc, w, dw_dr, R, dR);

            double Y[16];
            eval_Y_l3(ux, uy, uz, Y);

            double dE_dr = pw[0] * dR[0] + pw[1] * dR[1] + pw[2] * dR[2] + pw[3] * dR[3];
            double a_ang[16];
            for (int m = 0; m < 16; ++m) {
                const double *Dm = sm.M + m * 16 + sp * 4;
                a_ang[m] = Dm[0] * R[0] + Dm[1] * R[1] + Dm[2] * R[2] + Dm[3] * R[3];
                dE_dr += Y[m] * (Dm[0] * dR[0] + Dm[1] * dR[1] + Dm[2] * dR[2] + Dm[3] * dR[3]);
            }

            double gx_u, gy_u, gz_u;
            grad_Y_l3_contract(ux, uy, uz, a_ang, gx_u, gy_u, gz_u);
            double dot_gu = gx_u * ux + gy_u * uy + gz_u * uz;
            double g0 = dE_dr * ux + (gx_u - dot_gu * ux) * inv_r;
            double g1 = dE_dr * uy + (gy_u - dot_gu * uy) * inv_r;
            double g2 = dE_dr * uz + (gz_u - dot_gu * uz) * inv_r;

            g_all[e * 3 + 0] = g0;
            g_all[e * 3 + 1] = g1;
            g_all[e * 3 + 2] = g2;

            fx_acc += g0; fy_acc += g1; fz_acc += g2;
            vir_acc[0] -= g0 * d0; vir_acc[1] -= g0 * d1; vir_acc[2] -= g0 * d2;
            vir_acc[3] -= g1 * d0; vir_acc[4] -= g1 * d1; vir_acc[5] -= g1 * d2;
            vir_acc[6] -= g2 * d0; vir_acc[7] -= g2 * d1; vir_acc[8] -= g2 * d2;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        fx_acc += __shfl_down_sync(0xffffffff, fx_acc, off);
        fy_acc += __shfl_down_sync(0xffffffff, fy_acc, off);
        fz_acc += __shfl_down_sync(0xffffffff, fz_acc, off);
        for (int m = 0; m < 9; ++m) vir_acc[m] += __shfl_down_sync(0xffffffff, vir_acc[m], off);
    }
    if (lane == 0) {
        F_out[atom * 3 + 0] = fx_acc;
        F_out[atom * 3 + 1] = fy_acc;
        F_out[atom * 3 + 2] = fz_acc;
        for (int m = 0; m < 9; ++m) totals[atom * 10 + 1 + m] = vir_acc[m];
    }
}

__global__ void k2_v2_ref64_incoming(
    int N,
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
    F_out[atom * 3 + 0] += fx;
    F_out[atom * 3 + 1] += fy;
    F_out[atom * 3 + 2] += fz;
}

__global__ void k3_v2_ref64_reduce(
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

void launch_v2_ref64(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream) {
    int N = graph.N;
    k1_v2_ref64_center<<<(N + 1) / 2, 64, 0, stream>>>(
        N, graph.S, params.rc, params.inv_rc, r, H, z,
        graph.dst, graph.shift, graph.atom_sp_off,
        params.W_f64, params.b_f64, params.pair_f64,
        ws.g_all_f64, ws.F_out_f64, ws.totals_f64);
    k2_v2_ref64_incoming<<<(N + 127) / 128, 128, 0, stream>>>(
        N, graph.in_off, graph.in_edge_idx, ws.g_all_f64, ws.F_out_f64);
    k3_v2_ref64_reduce<<<1, 256, 0, stream>>>(
        N, ws.totals_f64, ws.E_out_f64, ws.virial_out_f64);
}

} // namespace v2m
