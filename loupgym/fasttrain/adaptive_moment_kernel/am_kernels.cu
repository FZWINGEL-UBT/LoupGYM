#include "am_common.cuh"

namespace am {

// ============================================================================
// Adaptive Cartesian Moment TC kernel (templated on COMPENSATED = false/true)
// 1 warp per atom, 4 warps/block.
// Retains U_e (up to 32 edges = 2 KiB) in shared memory when deg <= 32!
// ============================================================================
struct WarpSmemAM {
    float M[12 * 16];      // 12 symmetric 4x4 moment matrices (768 B)
    float U[32 * 16];      // Retained U_e for up to 32 edges (2048 B)
    float x_t[32 * 4];     // Retained (x0, x1, x2, t) for up to 32 edges (512 B)
    float UT[16 * 16];     // Scratch for U^T[16, 16] (1024 B)
    float rhs[16 * 8];     // Scratch for [p, tp] or Pz[16, 8] (512 B)
    float out[16 * 8];     // Scratch for HMMA output (512 B)
}; // Total = 5,376 B/warp -> 4 warps/block = 21,504 B/block

template <bool COMPENSATED>
__global__ void __launch_bounds__(128, 4) k1_am_tc_center(
    int N, int S, double inv_L_d,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ z,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    const float *__restrict__ o_all,
    const float *__restrict__ b_all,
    const float *__restrict__ d_all,
    const float *__restrict__ c_all,
    const float *__restrict__ K0_all,
    const float *__restrict__ K1_all,
    const float *__restrict__ K2_all,
    float *__restrict__ g_all,
    float *__restrict__ F_out,
    float *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ WarpSmemAM s_mem[WARPS_PER_BLOCK];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    WarpSmemAM &sm = s_mem[warp_id];
    int center = z[atom];

    double ri0 = r[atom * 3 + 0], ri1 = r[atom * 3 + 1], ri2 = r[atom * 3 + 2];
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];

    for (int idx = lane; idx < 12 * 16; idx += 32) sm.M[idx] = 0.0f;
    __syncwarp();

    int e_atom_begin = atom_sp_off[atom * S];
    int e_atom_end = atom_sp_off[(atom + 1) * S];
    bool retain_ok = ((e_atom_end - e_atom_begin) <= 32);

    // 1. Forward pass: pool M_a = b_a A_a - B_a via 16x8x16 HMMA (U^T * [p, tp])
    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        if (e_begin == e_end) continue;

        float o_cz = o_all[center * S + sp];
        float ba[4], da[4];
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            ba[a] = b_all[(center * S + sp) * 4 + a];
            da[a] = d_all[(center * S + sp) * 4 + a];
        }

        for (int start = e_begin; start < e_end; start += 16) {
            int ne = e_end - start;
            if (ne > 16) ne = 16;

            // Zero UT[16, 16] and rhs[16, 8]
            for (int idx = lane; idx < 256; idx += 32) sm.UT[idx] = 0.0f;
            for (int idx = lane; idx < 128; idx += 32) sm.rhs[idx] = 0.0f;
            __syncwarp();

            if (lane < ne) {
                int e = start + lane;
                int j = dst[e];
                double n0 = static_cast<double>(shift[e * 3 + 0]);
                double n1 = static_cast<double>(shift[e * 3 + 1]);
                double n2 = static_cast<double>(shift[e * 3 + 2]);
                float x0 = static_cast<float>((r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_L_d);
                float x1 = static_cast<float>((r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_L_d);
                float x2 = static_cast<float>((r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_L_d);
                float s = x0 * x0 + x1 * x1 + x2 * x2;
                float t = s - o_cz;

                float p[4] = {1.0f, x0, x1, x2};
                float rho[4];
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    float diff = ba[a] - t;
                    rho[a] = (diff > 0.0f) ? (da[a] * diff * diff) : 0.0f;
                }

                // Write U^T[4*a+m, lane] = rho[a] * p[m] and rhs[lane, 0..3] = p, rhs[lane, 4..7] = t*p
                int local_idx = e - e_atom_begin;
                if (retain_ok) {
                    sm.x_t[local_idx * 4 + 0] = x0;
                    sm.x_t[local_idx * 4 + 1] = x1;
                    sm.x_t[local_idx * 4 + 2] = x2;
                    sm.x_t[local_idx * 4 + 3] = t;
                }
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        float uval = rho[a] * p[m];
                        sm.UT[(a * 4 + m) * 16 + lane] = uval;
                        if (retain_ok) sm.U[local_idx * 16 + a * 4 + m] = uval;
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    sm.rhs[lane * 8 + m] = p[m];
                    sm.rhs[lane * 8 + 4 + m] = t * p[m];
                }
            }
            __syncwarp();

            // out[16, 8] = UT[16, 16] * rhs[16, 8] -> cols 0..3 = A_a, cols 4..7 = B_a
            if constexpr (COMPENSATED) {
                warp_hmma_16x8x16_3term(sm.UT, 16, sm.rhs, 8, sm.out, 8, false, lane);
            } else {
                warp_hmma_16x8x16_1term(sm.UT, 16, sm.rhs, 8, sm.out, 8, false, lane);
            }
            __syncwarp();

            // Accumulate M[sp*4 + a, m*4 + col] += b_a * A - B
            for (int idx = lane; idx < 64; idx += 32) {
                int r16 = idx >> 2; // 4*a + m
                int col = idx & 3;
                int a = r16 >> 2, m = r16 & 3;
                float Aval = sm.out[r16 * 8 + col];
                float Bval = sm.out[r16 * 8 + 4 + col];
                sm.M[(sp * 4 + a) * 16 + m * 4 + col] += ba[a] * Aval - Bval;
            }
            __syncwarp();
        }
    }

    // 2. Energy & moment adjoints D_a (12 channels -> 12 symmetric 4x4 matrices)
    // Store D_a in sm.UT[0..191] (12 * 16 = 192 floats!)
    const float *cz = c_all + center * 12;
    const float *K0 = K0_all + center * 144;
    const float *K1 = K1_all + center * 144;
    const float *K2 = K2_all + center * 144;

    float e_lane = 0.0f;
    for (int idx = lane; idx < 12 * 16; idx += 32) {
        int a = idx >> 4;
        int elem = idx & 15;
        int r4 = elem >> 2, c4 = elem & 3;
        float dval = 0.0f;
        if (r4 == 0 && c4 == 0) {
            float km = 0.0f;
            #pragma unroll
            for (int b = 0; b < 12; ++b) km += K0[a * 12 + b] * sm.M[b * 16 + 0];
            dval = cz[a] + km;
            e_lane += cz[a] * sm.M[a * 16 + 0] + 0.5f * km * sm.M[a * 16 + 0];
        } else if (r4 == 0 || c4 == 0) {
            float kv = 0.0f;
            #pragma unroll
            for (int b = 0; b < 12; ++b) kv += K1[a * 12 + b] * sm.M[b * 16 + elem];
            dval = 0.5f * kv;
            if (r4 == 0) e_lane += 0.5f * kv * sm.M[a * 16 + elem];
        } else {
            float kq = 0.0f;
            #pragma unroll
            for (int b = 0; b < 12; ++b) kq += K2[a * 12 + b] * sm.M[b * 16 + elem];
            dval = kq;
            e_lane += 0.5f * kq * sm.M[a * 16 + elem];
        }
        sm.UT[idx] = dval;
    }
    for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffff, e_lane, off);
    if (lane == 0) totals[atom * 10 + 0] = e_lane;
    __syncwarp();

    // 3. Reverse 7-output contraction: [V^T, W^T, 0] = U * P_z via 16x8x16 HMMA!
    float fx_acc = 0.0f, fy_acc = 0.0f, fz_acc = 0.0f;
    float vir_acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        if (e_begin == e_end) continue;

        float o_cz = o_all[center * S + sp];
        float ba[4], da[4];
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            ba[a] = b_all[(center * S + sp) * 4 + a];
            da[a] = d_all[(center * S + sp) * 4 + a];
        }

        // Pack P_z[16, 8] in sm.rhs: row (a, m) -> [2*b_a*D_a[m, 1..3], -2*D_a[m, 0..3], 0]
        for (int idx = lane; idx < 128; idx += 32) {
            int r16 = idx >> 3, c8 = idx & 7;
            int a = r16 >> 2, m = r16 & 3;
            const float *Da = sm.UT + (sp * 4 + a) * 16;
            float val = 0.0f;
            if (c8 < 3) val = 2.0f * ba[a] * Da[m * 4 + (c8 + 1)];
            else if (c8 < 7) val = -2.0f * Da[m * 4 + (c8 - 3)];
            sm.rhs[idx] = val;
        }
        __syncwarp();

        for (int start = e_begin; start < e_end; start += 16) {
            int ne = e_end - start;
            if (ne > 16) ne = 16;

            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, t = 0.0f;
            const float *U_ptr = nullptr;

            if (retain_ok) {
                int local_start = start - e_atom_begin;
                // Copy U[local_start .. local_start+ne-1] into sm.M[0..255] if partial, or pass directly if aligned!
                // Using sm.M[0..255] as clean 16x16 padded U buffer (M is no longer needed!)
                for (int idx = lane; idx < 256; idx += 32) {
                    int r16 = idx >> 4, c16 = idx & 15;
                    sm.M[idx] = (r16 < ne) ? sm.U[(local_start + r16) * 16 + c16] : 0.0f;
                }
                if (lane < ne) {
                    x0 = sm.x_t[(local_start + lane) * 4 + 0];
                    x1 = sm.x_t[(local_start + lane) * 4 + 1];
                    x2 = sm.x_t[(local_start + lane) * 4 + 2];
                    t  = sm.x_t[(local_start + lane) * 4 + 3];
                }
                U_ptr = sm.M;
            } else {
                for (int idx = lane; idx < 256; idx += 32) sm.M[idx] = 0.0f;
                __syncwarp();
                if (lane < ne) {
                    int e = start + lane;
                    int j = dst[e];
                    double n0 = static_cast<double>(shift[e * 3 + 0]);
                    double n1 = static_cast<double>(shift[e * 3 + 1]);
                    double n2 = static_cast<double>(shift[e * 3 + 2]);
                    x0 = static_cast<float>((r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_L_d);
                    x1 = static_cast<float>((r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_L_d);
                    x2 = static_cast<float>((r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_L_d);
                    float s = x0 * x0 + x1 * x1 + x2 * x2;
                    t = s - o_cz;
                    float p[4] = {1.0f, x0, x1, x2};
                    #pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        float diff = ba[a] - t;
                        float rho = (diff > 0.0f) ? (da[a] * diff * diff) : 0.0f;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) sm.M[lane * 16 + a * 4 + m] = rho * p[m];
                    }
                }
                U_ptr = sm.M;
            }
            __syncwarp();

            if constexpr (COMPENSATED) {
                warp_hmma_16x8x16_3term(U_ptr, 16, sm.rhs, 8, sm.out, 8, false, lane);
            } else {
                warp_hmma_16x8x16_1term(U_ptr, 16, sm.rhs, 8, sm.out, 8, false, lane);
            }
            __syncwarp();

            if (lane < ne) {
                int e = start + lane;
                float V0 = sm.out[lane * 8 + 0], V1 = sm.out[lane * 8 + 1], V2 = sm.out[lane * 8 + 2];
                float W0 = sm.out[lane * 8 + 3], W1 = sm.out[lane * 8 + 4], W2 = sm.out[lane * 8 + 5], W3 = sm.out[lane * 8 + 6];
                float pW = W0 + x0 * W1 + x1 * W2 + x2 * W3;
                float g0 = V0 + t * W1 + 3.0f * x0 * pW;
                float g1 = V1 + t * W2 + 3.0f * x1 * pW;
                float g2 = V2 + t * W3 + 3.0f * x2 * pW;

                g_all[e * 3 + 0] = g0;
                g_all[e * 3 + 1] = g1;
                g_all[e * 3 + 2] = g2;

                fx_acc += g0; fy_acc += g1; fz_acc += g2;
                vir_acc[0] -= g0 * x0; vir_acc[1] -= g0 * x1; vir_acc[2] -= g0 * x2;
                vir_acc[3] -= g1 * x0; vir_acc[4] -= g1 * x1; vir_acc[5] -= g1 * x2;
                vir_acc[6] -= g2 * x0; vir_acc[7] -= g2 * x1; vir_acc[8] -= g2 * x2;
            }
            __syncwarp();
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        fx_acc += __shfl_down_sync(0xffffffff, fx_acc, off);
        fy_acc += __shfl_down_sync(0xffffffff, fy_acc, off);
        fz_acc += __shfl_down_sync(0xffffffff, fz_acc, off);
        #pragma unroll
        for (int m = 0; m < 9; ++m) vir_acc[m] += __shfl_down_sync(0xffffffff, vir_acc[m], off);
    }
    if (lane == 0) {
        float inv_L_f = static_cast<float>(inv_L_d);
        F_out[atom * 3 + 0] = fx_acc * inv_L_f;
        F_out[atom * 3 + 1] = fy_acc * inv_L_f;
        F_out[atom * 3 + 2] = fz_acc * inv_L_f;
        #pragma unroll
        for (int m = 0; m < 9; ++m) totals[atom * 10 + 1 + m] = vir_acc[m];
    }
}

__global__ void k2_am_tc_incoming(
    int N, float inv_L,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const float *__restrict__ g_all,
    float *__restrict__ F_out) {
    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;
    int b = in_off[atom], e_end = in_off[atom + 1];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int idx = b; idx < e_end; ++idx) {
        int e = in_edge_idx[idx];
        fx -= g_all[e * 3 + 0];
        fy -= g_all[e * 3 + 1];
        fz -= g_all[e * 3 + 2];
    }
    F_out[atom * 3 + 0] += fx * inv_L;
    F_out[atom * 3 + 1] += fy * inv_L;
    F_out[atom * 3 + 2] += fz * inv_L;
}

__global__ void k3_am_tc_reduce(
    int N,
    const float *__restrict__ totals,
    float *__restrict__ E_out,
    float *__restrict__ virial_out) {
    int tid = threadIdx.x;
    __shared__ float s_acc[10][256];
    float acc[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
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

// ============================================================================
// Matched FP64 Reference / Hybrid Control
// ============================================================================
__global__ void k1_am_ref64_center(
    int N, int S, double inv_L,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ z,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    const double *__restrict__ o_all,
    const double *__restrict__ b_all,
    const double *__restrict__ d_all,
    const double *__restrict__ c_all,
    const double *__restrict__ K0_all,
    const double *__restrict__ K1_all,
    const double *__restrict__ K2_all,
    double *__restrict__ g_all,
    double *__restrict__ F_out,
    double *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 2;
    __shared__ double s_M[WARPS_PER_BLOCK][12 * 16];
    __shared__ double s_D[WARPS_PER_BLOCK][12 * 16];

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    double *M = s_M[warp_id], *D = s_D[warp_id];
    int center = z[atom];
    double ri0 = r[atom * 3 + 0], ri1 = r[atom * 3 + 1], ri2 = r[atom * 3 + 2];
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];

    for (int idx = lane; idx < 12 * 16; idx += 32) M[idx] = 0.0;
    __syncwarp();

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp], e_end = atom_sp_off[atom * S + sp + 1];
        double o_cz = o_all[center * S + sp];
        double ba[4], da[4];
        for (int a = 0; a < 4; ++a) {
            ba[a] = b_all[(center * S + sp) * 4 + a];
            da[a] = d_all[(center * S + sp) * 4 + a];
        }
        for (int e = e_begin; e < e_end; ++e) {
            int j = dst[e];
            double n0 = shift[e * 3 + 0], n1 = shift[e * 3 + 1], n2 = shift[e * 3 + 2];
            double x0 = (r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_L;
            double x1 = (r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_L;
            double x2 = (r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_L;
            double t = x0 * x0 + x1 * x1 + x2 * x2 - o_cz;
            double p[4] = {1.0, x0, x1, x2};
            for (int idx = lane; idx < 64; idx += 32) {
                int a = idx >> 4, elem = idx & 15;
                int r4 = elem >> 2, c4 = elem & 3;
                double diff = ba[a] - t;
                if (diff > 0.0) {
                    double fa = da[a] * diff * diff * diff;
                    M[(sp * 4 + a) * 16 + elem] += fa * p[r4] * p[c4];
                }
            }
        }
    }
    __syncwarp();

    const double *cz = c_all + center * 12;
    const double *K0 = K0_all + center * 144, *K1 = K1_all + center * 144, *K2 = K2_all + center * 144;
    double e_lane = 0.0;
    for (int idx = lane; idx < 12 * 16; idx += 32) {
        int a = idx >> 4, elem = idx & 15, r4 = elem >> 2, c4 = elem & 3;
        double dval = 0.0;
        if (r4 == 0 && c4 == 0) {
            double km = 0.0;
            for (int b = 0; b < 12; ++b) km += K0[a * 12 + b] * M[b * 16 + 0];
            dval = cz[a] + km;
            e_lane += cz[a] * M[a * 16 + 0] + 0.5 * km * M[a * 16 + 0];
        } else if (r4 == 0 || c4 == 0) {
            double kv = 0.0;
            for (int b = 0; b < 12; ++b) kv += K1[a * 12 + b] * M[b * 16 + elem];
            dval = 0.5 * kv;
            if (r4 == 0) e_lane += 0.5 * kv * M[a * 16 + elem];
        } else {
            double kq = 0.0;
            for (int b = 0; b < 12; ++b) kq += K2[a * 12 + b] * M[b * 16 + elem];
            dval = kq;
            e_lane += 0.5 * kq * M[a * 16 + elem];
        }
        D[idx] = dval;
    }
    for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffff, e_lane, off);
    if (lane == 0) totals[atom * 10 + 0] = e_lane;
    __syncwarp();

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    double vir_acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp], e_end = atom_sp_off[atom * S + sp + 1];
        double o_cz = o_all[center * S + sp];
        double ba[4], da[4];
        for (int a = 0; a < 4; ++a) {
            ba[a] = b_all[(center * S + sp) * 4 + a];
            da[a] = d_all[(center * S + sp) * 4 + a];
        }
        for (int e = e_begin + lane; e < e_end; e += 32) {
            int j = dst[e];
            double n0 = shift[e * 3 + 0], n1 = shift[e * 3 + 1], n2 = shift[e * 3 + 2];
            double x0 = (r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_L;
            double x1 = (r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_L;
            double x2 = (r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_L;
            double t = x0 * x0 + x1 * x1 + x2 * x2 - o_cz;
            double p[4] = {1.0, x0, x1, x2};
            double V[3] = {0, 0, 0}, W[4] = {0, 0, 0, 0};
            for (int a = 0; a < 4; ++a) {
                double diff = ba[a] - t;
                if (diff <= 0.0) continue;
                double rho = da[a] * diff * diff;
                const double *Da = D + (sp * 4 + a) * 16;
                for (int m = 0; m < 4; ++m) {
                    double u = rho * p[m];
                    V[0] += u * (2.0 * ba[a] * Da[m * 4 + 1]);
                    V[1] += u * (2.0 * ba[a] * Da[m * 4 + 2]);
                    V[2] += u * (2.0 * ba[a] * Da[m * 4 + 3]);
                    W[0] += u * (-2.0 * Da[m * 4 + 0]);
                    W[1] += u * (-2.0 * Da[m * 4 + 1]);
                    W[2] += u * (-2.0 * Da[m * 4 + 2]);
                    W[3] += u * (-2.0 * Da[m * 4 + 3]);
                }
            }
            double pW = W[0] + x0 * W[1] + x1 * W[2] + x2 * W[3];
            double g0 = V[0] + t * W[1] + 3.0 * x0 * pW;
            double g1 = V[1] + t * W[2] + 3.0 * x1 * pW;
            double g2 = V[2] + t * W[3] + 3.0 * x2 * pW;
            g_all[e * 3 + 0] = g0; g_all[e * 3 + 1] = g1; g_all[e * 3 + 2] = g2;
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
        F_out[atom * 3 + 0] = fx_acc * inv_L;
        F_out[atom * 3 + 1] = fy_acc * inv_L;
        F_out[atom * 3 + 2] = fz_acc * inv_L;
        for (int m = 0; m < 9; ++m) totals[atom * 10 + 1 + m] = vir_acc[m];
    }
}

__global__ void k2_am_ref64_incoming(
    int N, double inv_L,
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
        fx -= g_all[e * 3 + 0]; fy -= g_all[e * 3 + 1]; fz -= g_all[e * 3 + 2];
    }
    F_out[atom * 3 + 0] += fx * inv_L;
    F_out[atom * 3 + 1] += fy * inv_L;
    F_out[atom * 3 + 2] += fz * inv_L;
}

__global__ void k3_am_ref64_reduce(
    int N, const double *__restrict__ totals,
    double *__restrict__ E_out, double *__restrict__ virial_out) {
    int tid = threadIdx.x;
    __shared__ double s_acc[10][256];
    double acc[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < N; i += blockDim.x)
        for (int m = 0; m < 10; ++m) acc[m] += totals[i * 10 + m];
    for (int m = 0; m < 10; ++m) s_acc[m][tid] = acc[m];
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) for (int m = 0; m < 10; ++m) s_acc[m][tid] += s_acc[m][tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        *E_out = s_acc[0][0];
        for (int m = 0; m < 9; ++m) virial_out[m] = s_acc[1 + m][0];
    }
}

void launch_am_tc_1term(const ModelParams &p, const GraphCSR &g, const double *r, const double *H, const int *z, Workspace &ws, cudaStream_t stream) {
    int N = g.N;
    k1_am_tc_center<false><<<(N + 3) / 4, 128, 0, stream>>>(
        N, g.S, p.inv_L, r, H, z, g.dst, g.shift, g.atom_sp_off,
        p.o_f32, p.b_f32, p.d_f32, p.c_f32, p.K0_f32, p.K1_f32, p.K2_f32,
        ws.g_all_f32, ws.F_out_f32, ws.totals_f32);
    k2_am_tc_incoming<<<(N + 127) / 128, 128, 0, stream>>>(N, static_cast<float>(p.inv_L), g.in_off, g.in_edge_idx, ws.g_all_f32, ws.F_out_f32);
    k3_am_tc_reduce<<<1, 256, 0, stream>>>(N, ws.totals_f32, ws.E_out_f32, ws.virial_out_f32);
}

void launch_am_tc_3term(const ModelParams &p, const GraphCSR &g, const double *r, const double *H, const int *z, Workspace &ws, cudaStream_t stream) {
    int N = g.N;
    k1_am_tc_center<true><<<(N + 3) / 4, 128, 0, stream>>>(
        N, g.S, p.inv_L, r, H, z, g.dst, g.shift, g.atom_sp_off,
        p.o_f32, p.b_f32, p.d_f32, p.c_f32, p.K0_f32, p.K1_f32, p.K2_f32,
        ws.g_all_f32, ws.F_out_f32, ws.totals_f32);
    k2_am_tc_incoming<<<(N + 127) / 128, 128, 0, stream>>>(N, static_cast<float>(p.inv_L), g.in_off, g.in_edge_idx, ws.g_all_f32, ws.F_out_f32);
    k3_am_tc_reduce<<<1, 256, 0, stream>>>(N, ws.totals_f32, ws.E_out_f32, ws.virial_out_f32);
}

void launch_am_ref64(const ModelParams &p, const GraphCSR &g, const double *r, const double *H, const int *z, Workspace &ws, cudaStream_t stream) {
    int N = g.N;
    k1_am_ref64_center<<<(N + 1) / 2, 64, 0, stream>>>(
        N, g.S, p.inv_L, r, H, z, g.dst, g.shift, g.atom_sp_off,
        p.o_f64, p.b_f64, p.d_f64, p.c_f64, p.K0_f64, p.K1_f64, p.K2_f64,
        ws.g_all_f64, ws.F_out_f64, ws.totals_f64);
    k2_am_ref64_incoming<<<(N + 127) / 128, 128, 0, stream>>>(N, p.inv_L, g.in_off, g.in_edge_idx, ws.g_all_f64, ws.F_out_f64);
    k3_am_ref64_reduce<<<1, 256, 0, stream>>>(N, ws.totals_f64, ws.E_out_f64, ws.virial_out_f64);
}

} // namespace am
