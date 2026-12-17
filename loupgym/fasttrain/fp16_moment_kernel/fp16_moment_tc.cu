#include "fp16_moment_common.cuh"

namespace fp16m {

// ============================================================================
// Fused 1-warp-per-atom FP16 Tensor Core (HMMA.16816.F32) SplitWeights kernel
// ============================================================================
struct WarpSmemTC {
    float M[16 * 16];
    float V[16 * 16];
    float V2[16 * 16];
    float tmp[16 * 16];
    float U[16 * 16];     // 16-edge strip of U_e = q (x) p
    float U_T[16 * 16];   // transposed U for pooling M_z += U^T * U[:, 12:16]
    float Pz[16 * 8];     // reverse field coefficients [D_1:3, D'_0:4, 0]
    float Tz[16 * 8];     // U * Pz = [v_1:3, w_0:4, 0]
    float x_strip[16 * 3];
};

__global__ void k1_fp16m_tc_center(
    int N, int S, double inv_rc_d,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ z,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    const float *__restrict__ W_all,
    const float *__restrict__ b_all,
    float *__restrict__ g_all,
    float *__restrict__ F_out,
    float *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ WarpSmemTC s_mem[WARPS_PER_BLOCK];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    WarpSmemTC &sm = s_mem[warp_id];

    // Load center position & cell in FP64 to avoid catastrophic cancellation
    double ri0 = r[atom * 3 + 0];
    double ri1 = r[atom * 3 + 1];
    double ri2 = r[atom * 3 + 2];
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];

    // Zero M[16, 16] (block layout initially: rows 4m+alpha, cols 4z+beta)
    for (int idx = lane; idx < 256; idx += 32) sm.M[idx] = 0.0f;
    __syncwarp();

    // 1. Forward pass: pool M across species in 16-edge strips
    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        for (int start = e_begin; start < e_end; start += 16) {
            int ne = e_end - start;
            if (ne > 16) ne = 16;

            // Compute U[16, 16] for 16 edges (1 thread per edge for lane < 16)
            if (lane < 16) {
                if (lane < ne) {
                    int e = start + lane;
                    int j = dst[e];
                    double n0 = static_cast<double>(shift[e * 3 + 0]);
                    double n1 = static_cast<double>(shift[e * 3 + 1]);
                    double n2 = static_cast<double>(shift[e * 3 + 2]);
                    float x0 = static_cast<float>((r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_rc_d);
                    float x1 = static_cast<float>((r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_rc_d);
                    float x2 = static_cast<float>((r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_rc_d);
                    float s = x0 * x0 + x1 * x1 + x2 * x2;
                    float u = (s < 1.0f) ? (1.0f - s) : 0.0f;
                    float q0 = s * s;
                    float q1 = q0 * s;
                    float q2 = u * u;
                    float q3 = q2 * u;
                    if (u == 0.0f) { q0 = 0.0f; q1 = 0.0f; }
                    float p[4] = {1.0f, x0, x1, x2};
                    float q[4] = {q0, q1, q2, q3};
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            sm.U[lane * 16 + m * 4 + a] = q[m] * p[a];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) sm.U[lane * 16 + c] = 0.0f;
                }
            }
            __syncwarp();

            // Transpose U -> U_T[16, 16] and pack B_pad[16, 8] = [U[:, 12:16], 0] into sm.Pz
            for (int idx = lane; idx < 256; idx += 32) {
                int r16 = idx >> 4;
                int c16 = idx & 15;
                sm.U_T[c16 * 16 + r16] = sm.U[idx];
            }
            for (int idx = lane; idx < 128; idx += 32) {
                int r16 = idx >> 3;
                int c8 = idx & 7;
                sm.Pz[idx] = (c8 < 4) ? sm.U[r16 * 16 + 12 + c8] : 0.0f;
            }
            __syncwarp();

            // Accumulate into sm.Tz[16, 8] = U_T[16, 16] * Pz[16, 8] via Split-FP16 HMMA
            warp_hmma_16x8x16_split_smem(sm.U_T, 16, sm.Pz, 8, sm.Tz, 8, false, lane);
            __syncwarp();

            // Add Tz[:, 0:4] into M[:, 4*sp : 4*sp+4]
            for (int idx = lane; idx < 64; idx += 32) {
                int r16 = idx >> 2;
                int c4 = idx & 3;
                sm.M[r16 * 16 + sp * 4 + c4] += sm.Tz[r16 * 8 + c4];
            }
            __syncwarp();
        }
    }

    // Axis swap R(M): flat(4m+z, 4a+b) = block(4m+a, 4z+b) -> store into sm.tmp
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        int m = r16 >> 2, z_sp = r16 & 3;
        int a = c16 >> 2, b = c16 & 3;
        sm.tmp[idx] = sm.M[(m * 4 + a) * 16 + (z_sp * 4 + b)];
    }
    __syncwarp();

    // 2. Quartic energy head (all 16x16x16 Split-FP16 HMMA)
    int center = z[atom];
    const float *Wc = W_all + center * 256;
    const float *bc = b_all + center * 256;

    // Load Wc into sm.U, bc into sm.V
    for (int idx = lane; idx < 256; idx += 32) {
        sm.U[idx] = Wc[idx];
        sm.V[idx] = bc[idx];
    }
    __syncwarp();

    // sm.V = Wc * M_flat + bc
    warp_hmma_16x16x16_split_smem(sm.U, 16, sm.tmp, 16, sm.V, 16, true, lane);
    __syncwarp();

    // V_block = R(sm.V) -> store into sm.M
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        int m = r16 >> 2, a = r16 & 3;
        int z_sp = c16 >> 2, b = c16 & 3;
        sm.M[idx] = sm.V[(m * 4 + z_sp) * 16 + (a * 4 + b)];
    }
    __syncwarp();

    // V2 = V_block * V_block
    warp_hmma_16x16x16_split_smem(sm.M, 16, sm.M, 16, sm.V2, 16, false, lane);
    __syncwarp();

    // V3 = V2 * V_block -> store in sm.V
    warp_hmma_16x16x16_split_smem(sm.V2, 16, sm.M, 16, sm.V, 16, false, lane);
    __syncwarp();

    // E_atom = 0.25 * tr(V2 * V2)
    float e_part = 0.0f;
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        e_part += sm.V2[r16 * 16 + c16] * sm.V2[c16 * 16 + r16];
    }
    for (int off = 16; off > 0; off >>= 1) {
        e_part += __shfl_down_sync(0xffffffff, e_part, off);
    }
    if (lane == 0) {
        totals[atom * 10 + 0] = 0.25f * e_part;
    }

    // Lambda = R((V3)^T) -> store in sm.tmp
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        int m = r16 >> 2, z_sp = r16 & 3;
        int a = c16 >> 2, b = c16 & 3;
        // (V3)^T[4m+a, 4z+b] = V3[4z+b, 4m+a]
        sm.tmp[idx] = sm.V[(z_sp * 4 + b) * 16 + (m * 4 + a)];
    }
    // Transpose Wc -> sm.U_T
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        sm.U_T[c16 * 16 + r16] = sm.U[idx];
    }
    __syncwarp();

    // Y = Wc^T * Lambda -> store in sm.V
    warp_hmma_16x16x16_split_smem(sm.U_T, 16, sm.tmp, 16, sm.V, 16, false, lane);
    __syncwarp();

    // D = Y + subT(Y) -> store in sm.M (flat [16, 16]: row = 4m+z, col = 4a+b)
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        int a = c16 >> 2, b = c16 & 3;
        sm.M[idx] = sm.V[idx] + sm.V[r16 * 16 + b * 4 + a];
    }
    __syncwarp();

    // D'_mz = sum_n J_{nm} D_{nz} -> store in sm.V2
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4;
        int c16 = idx & 15;
        int m = r16 >> 2, z_sp = r16 & 3;
        float sum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            sum += c_J_F32[n * 4 + m] * sm.M[(n * 4 + z_sp) * 16 + c16];
        }
        sm.V2[idx] = sum;
    }
    __syncwarp();

    // 3. Reverse pass: evaluate fields U_z * P_z via Split-FP16 HMMA & accumulate outgoing F, virial
    float fx_acc = 0.0f, fy_acc = 0.0f, fz_acc = 0.0f;
    float vir_acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int sp = 0; sp < S; ++sp) {
        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];
        if (e_begin == e_end) continue;

        // Pack Pz[16, 8] for species sp: row (m, a) -> [D_{m,sp,a,1..3}, D'_{m,sp,a,0..3}, 0]
        for (int idx = lane; idx < 128; idx += 32) {
            int r16 = idx >> 3;
            int c8 = idx & 7;
            int m = r16 >> 2, a = r16 & 3;
            int flat_row = m * 4 + sp;
            float val = 0.0f;
            if (c8 < 3) {
                val = sm.M[flat_row * 16 + a * 4 + (c8 + 1)];
            } else if (c8 < 7) {
                val = sm.V2[flat_row * 16 + a * 4 + (c8 - 3)];
            }
            sm.Pz[idx] = val;
        }
        __syncwarp();

        for (int start = e_begin; start < e_end; start += 16) {
            int ne = e_end - start;
            if (ne > 16) ne = 16;

            if (lane < 16) {
                if (lane < ne) {
                    int e = start + lane;
                    int j = dst[e];
                    double n0 = static_cast<double>(shift[e * 3 + 0]);
                    double n1 = static_cast<double>(shift[e * 3 + 1]);
                    double n2 = static_cast<double>(shift[e * 3 + 2]);
                    float x0 = static_cast<float>((r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2) * inv_rc_d);
                    float x1 = static_cast<float>((r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2) * inv_rc_d);
                    float x2 = static_cast<float>((r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2) * inv_rc_d);
                    sm.x_strip[lane * 3 + 0] = x0;
                    sm.x_strip[lane * 3 + 1] = x1;
                    sm.x_strip[lane * 3 + 2] = x2;
                    float s = x0 * x0 + x1 * x1 + x2 * x2;
                    float u = (s < 1.0f) ? (1.0f - s) : 0.0f;
                    float q0 = s * s;
                    float q1 = q0 * s;
                    float q2 = u * u;
                    float q3 = q2 * u;
                    if (u == 0.0f) { q0 = 0.0f; q1 = 0.0f; }
                    float p[4] = {1.0f, x0, x1, x2};
                    float q[4] = {q0, q1, q2, q3};
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        #pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            sm.U[lane * 16 + m * 4 + a] = q[m] * p[a];
                        }
                    }
                } else {
                    sm.x_strip[lane * 3 + 0] = 0.0f;
                    sm.x_strip[lane * 3 + 1] = 0.0f;
                    sm.x_strip[lane * 3 + 2] = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) sm.U[lane * 16 + c] = 0.0f;
                }
            }
            __syncwarp();

            // Tz[16, 8] = U[16, 16] * Pz[16, 8] via Split-FP16 HMMA
            warp_hmma_16x8x16_split_smem(sm.U, 16, sm.Pz, 8, sm.Tz, 8, false, lane);
            __syncwarp();

            if (lane < ne) {
                int e = start + lane;
                float u3 = sm.U[lane * 16 + 12];
                float lam = sm.U[lane * 16 + 8]  * sm.Tz[lane * 8 + 3]
                          + sm.U[lane * 16 + 9]  * sm.Tz[lane * 8 + 4]
                          + sm.U[lane * 16 + 10] * sm.Tz[lane * 8 + 5]
                          + sm.U[lane * 16 + 11] * sm.Tz[lane * 8 + 6];
                float x0 = sm.x_strip[lane * 3 + 0];
                float x1 = sm.x_strip[lane * 3 + 1];
                float x2 = sm.x_strip[lane * 3 + 2];
                float g0 = u3 * sm.Tz[lane * 8 + 0] + lam * x0;
                float g1 = u3 * sm.Tz[lane * 8 + 1] + lam * x1;
                float g2 = u3 * sm.Tz[lane * 8 + 2] + lam * x2;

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

    // Warp-reduce outgoing F and virial
    for (int off = 16; off > 0; off >>= 1) {
        fx_acc += __shfl_down_sync(0xffffffff, fx_acc, off);
        fy_acc += __shfl_down_sync(0xffffffff, fy_acc, off);
        fz_acc += __shfl_down_sync(0xffffffff, fz_acc, off);
        #pragma unroll
        for (int m = 0; m < 9; ++m) {
            vir_acc[m] += __shfl_down_sync(0xffffffff, vir_acc[m], off);
        }
    }
    if (lane == 0) {
        float inv_rc_f = static_cast<float>(inv_rc_d);
        F_out[atom * 3 + 0] = fx_acc * inv_rc_f;
        F_out[atom * 3 + 1] = fy_acc * inv_rc_f;
        F_out[atom * 3 + 2] = fz_acc * inv_rc_f;
        #pragma unroll
        for (int m = 0; m < 9; ++m) {
            totals[atom * 10 + 1 + m] = vir_acc[m];
        }
    }
}

__global__ void k2_fp16m_tc_incoming(
    int N, float inv_rc,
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
    F_out[atom * 3 + 0] += fx * inv_rc;
    F_out[atom * 3 + 1] += fy * inv_rc;
    F_out[atom * 3 + 2] += fz * inv_rc;
}

__global__ void k3_fp16m_tc_reduce(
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

void launch_fp16m_tc(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,
    const double *H,
    const int *z,
    Workspace &ws,
    cudaStream_t stream) {
    int N = graph.N;
    {
        int threads = 4 * 32;
        int blocks = (N + 3) / 4;
        k1_fp16m_tc_center<<<blocks, threads, 0, stream>>>(
            N, graph.S, params.inv_rc, r, H, z,
            graph.dst, graph.shift, graph.atom_sp_off,
            params.W_f32, params.b_f32,
            ws.g_all_f32, ws.F_out_f32, ws.totals_f32);
    }
    {
        int threads = 128;
        int blocks = (N + threads - 1) / threads;
        k2_fp16m_tc_incoming<<<blocks, threads, 0, stream>>>(
            N, static_cast<float>(params.inv_rc),
            graph.in_off, graph.in_edge_idx, ws.g_all_f32, ws.F_out_f32);
    }
    {
        k3_fp16m_tc_reduce<<<1, 256, 0, stream>>>(
            N, ws.totals_f32, ws.E_out_f32, ws.virial_out_f32);
    }
}

} // namespace fp16m
