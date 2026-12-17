#include "mmp_common.cuh"

namespace mmp {

// ============================================================================
// Helper: strict DMMA strip basis evaluation (s, k, t, t2, t3, B[8,16], Bp[8,16])
// Zero scalar FP instructions.
// ============================================================================
struct StripSmem {
    double a[8 * 4];
    double b[4 * 8];
    double c[8 * 8];
    double x[8 * 3];
    double p[8 * 4];
    double B[8 * 16];
    double Bp[8 * 16];
    double P[8 * 16]; // or H[8*16] in reverse
    double Hp[8 * 16];
};

__device__ __forceinline__ void strict_eval_basis(
    StripSmem &sm, int ne, int lane) {
    // p[e, 0] = 1.0, p[e, 1..3] = x[e, 0..2]
    if (lane < 32) {
        int e = lane >> 2;
        int col = lane & 3;
        double val = (col == 0) ? 1.0 : sm.x[e * 3 + (col - 1)];
        sm.p[e * 4 + col] = val;
        // r = p with col 0 zeroed, stored in sm.a[8,4] and sm.b[4,8] (r^T)
        double rval = (col == 0) ? 0.0 : val;
        sm.a[e * 4 + col] = rval;
        sm.b[col * 8 + e] = rval;
    }
    __syncwarp();

    // s = diag(r * r^T)
    warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.c, 8, false, lane);
    __syncwarp();

    // Bit-level bin and active flag for each of the 8 lanes
    int k_local = 0;
    bool active_local = false;
    double s_local = 0.0;
    if (lane < 8) {
        s_local = sm.c[lane * 8 + lane];
        bin_from_s_bits(s_local, active_local, k_local);
        // Prepare a[8, 4] for t = J*s - k
        sm.a[lane * 4 + 0] = active_local ? s_local : 0.0;
        sm.a[lane * 4 + 1] = c_K_VALS[k_local];
        sm.a[lane * 4 + 2] = 0.0;
        sm.a[lane * 4 + 3] = 0.0;
    }
    __syncwarp();

    // t = (a * c_T_MAT)[:, 0]
    warp_dmma_8x8x4_smem(sm.a, 4, c_T_MAT, 8, sm.c, 8, false, lane);
    __syncwarp();

    // u = column(t) -> sm.a[8,4], u^T -> sm.b[4,8]
    if (lane < 32) {
        int r = lane >> 2;
        int c = lane & 3;
        double tval = sm.c[r * 8 + 0];
        sm.a[r * 4 + c] = (c == 0) ? tval : 0.0;
        sm.b[c * 8 + r] = (c == 0) ? tval : 0.0;
    }
    __syncwarp();

    // t2 = diag(u * u^T)
    warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.c, 8, false, lane);
    __syncwarp();

    // Save t in sm.b[1, r] temporarily? No, sm.b[0, r] already has t!
    // Put t2 in sm.a[:, 0] for t3 = diag(col(t2) * u^T)
    double t_reg = (lane < 8) ? sm.b[0 * 8 + lane] : 0.0;
    double t2_reg = (lane < 8) ? sm.c[lane * 8 + lane] : 0.0;
    if (lane < 8) {
        sm.a[lane * 4 + 0] = t2_reg;
    }
    __syncwarp();

    // t3 = diag(col(t2) * u^T)
    warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.c, 8, false, lane);
    __syncwarp();

    double t3_reg = (lane < 8) ? sm.c[lane * 8 + lane] : 0.0;

    // powers = [1, t, t2, t3] in sm.a[8, 4]
    if (lane < 8) {
        sm.a[lane * 4 + 0] = 1.0;
        sm.a[lane * 4 + 1] = t_reg;
        sm.a[lane * 4 + 2] = t2_reg;
        sm.a[lane * 4 + 3] = t3_reg;
    }
    __syncwarp();

    // local[8, 8] = powers[8, 4] * c_SPLINE_COEFF[4, 8]
    warp_dmma_8x8x4_smem(sm.a, 4, c_SPLINE_COEFF, 8, sm.c, 8, false, lane);
    __syncwarp();

    // Zero B[8, 16] and Bp[8, 16]
    for (int idx = lane; idx < 128; idx += 32) {
        sm.B[idx] = 0.0;
        sm.Bp[idx] = 0.0;
    }
    __syncwarp();

    // Scatter local[e, 0..3] and local[e, 4..7] into B[e, k+h] and Bp[e, k+h]
    if (lane < 8) {
        if (active_local && (lane < ne)) {
            for (int h = 0; h < 4; ++h) {
                int col = k_local + h;
                if (col < J_BINS) {
                    sm.B[lane * 16 + col] = sm.c[lane * 8 + h];
                    sm.Bp[lane * 16 + col] = sm.c[lane * 8 + h + 4];
                }
            }
        }
    }
    __syncwarp();
}

// ============================================================================
// Kernel 1: Strict Forward Strips (1 warp per atom)
// ============================================================================
__global__ void k1_strict_forward_strips(
    int N, int S, double inv_rc,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ dst,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    double *__restrict__ d_all,
    double *__restrict__ x_all,
    double *__restrict__ M_all) {

    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ StripSmem s_mem[WARPS_PER_BLOCK];
    __shared__ double s_Msp[WARPS_PER_BLOCK][16 * 16];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    StripSmem &sm = s_mem[warp_id];
    double *Msp = s_Msp[warp_id];

    // Load r[atom]
    double ri0 = r[atom * 3 + 0];
    double ri1 = r[atom * 3 + 1];
    double ri2 = r[atom * 3 + 2];

    for (int sp = 0; sp < S; ++sp) {
        // Zero Msp[16, 16]
        for (int idx = lane; idx < 256; idx += 32) {
            Msp[idx] = 0.0;
        }
        __syncwarp();

        int e_begin = atom_sp_off[atom * S + sp];
        int e_end = atom_sp_off[atom * S + sp + 1];

        for (int start = e_begin; start < e_end; start += 8) {
            int ne = e_end - start;
            if (ne > 8) ne = 8;

            // 1. Periodic geometry: d = [n^T, -1] * [H^T; r_i^T] + r_j^T
            for (int idx = lane; idx < 32; idx += 32) {
                sm.a[idx] = 0.0;
                sm.b[idx] = 0.0;
            }
            for (int idx = lane; idx < 64; idx += 32) {
                sm.c[idx] = 0.0;
            }
            __syncwarp();

            if (lane < ne) {
                int e = start + lane;
                sm.a[lane * 4 + 0] = static_cast<double>(shift[e * 3 + 0]);
                sm.a[lane * 4 + 1] = static_cast<double>(shift[e * 3 + 1]);
                sm.a[lane * 4 + 2] = static_cast<double>(shift[e * 3 + 2]);
                sm.a[lane * 4 + 3] = -1.0;
                int j = dst[e];
                sm.c[lane * 8 + 0] = r[j * 3 + 0];
                sm.c[lane * 8 + 1] = r[j * 3 + 1];
                sm.c[lane * 8 + 2] = r[j * 3 + 2];
            }
            if (lane < 9) {
                int row = lane / 3;
                int col = lane % 3;
                // b[0..2, 0..2] = H^T (H has cell vectors as columns, so H^T[row, col] = H[col, row])
                sm.b[row * 8 + col] = H[col * 3 + row];
            }
            if (lane == 0) {
                sm.b[3 * 8 + 0] = ri0;
                sm.b[3 * 8 + 1] = ri1;
                sm.b[3 * 8 + 2] = ri2;
            }
            __syncwarp();

            warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.c, 8, true, lane);
            __syncwarp();

            // Write d_all and copy d[:, 0..3] to sm.a[8, 4] for scale_x
            if (lane < ne) {
                int e = start + lane;
                d_all[e * 3 + 0] = sm.c[lane * 8 + 0];
                d_all[e * 3 + 1] = sm.c[lane * 8 + 1];
                d_all[e * 3 + 2] = sm.c[lane * 8 + 2];
            }
            if (lane < 32) {
                int row = lane >> 2;
                int col = lane & 3;
                sm.a[row * 4 + col] = sm.c[row * 8 + col];
                sm.b[lane] = 0.0;
            }
            __syncwarp();
            if (lane < 3) {
                sm.b[lane * 8 + lane] = inv_rc;
            }
            __syncwarp();

            // x = d * diag(inv_rc)
            warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.c, 8, false, lane);
            __syncwarp();

            if (lane < 8) {
                sm.x[lane * 3 + 0] = sm.c[lane * 8 + 0];
                sm.x[lane * 3 + 1] = sm.c[lane * 8 + 1];
                sm.x[lane * 3 + 2] = sm.c[lane * 8 + 2];
                if (lane < ne) {
                    int e = start + lane;
                    x_all[e * 3 + 0] = sm.c[lane * 8 + 0];
                    x_all[e * 3 + 1] = sm.c[lane * 8 + 1];
                    x_all[e * 3 + 2] = sm.c[lane * 8 + 2];
                }
            }
            __syncwarp();

            // 2. Evaluate cubic spline basis B[8, 16]
            strict_eval_basis(sm, ne, lane);

            // 3. Outer products P[8, 16] in 2 DMMAs (4 quadrants each)
            for (int base = 0; base < 8; base += 4) {
                for (int idx = lane; idx < 32; idx += 32) {
                    sm.a[idx] = 0.0;
                    sm.b[idx] = 0.0;
                }
                __syncwarp();
                if (lane < 16) {
                    int l = lane >> 2; // 0..3
                    int comp = lane & 3;
                    int qa = l >> 1;
                    int qb = l & 1;
                    double pv = sm.p[(base + l) * 4 + comp];
                    sm.a[(4 * qa + comp) * 4 + l] = pv;
                    sm.b[l * 8 + (4 * qb + comp)] = pv;
                }
                __syncwarp();
                warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.c, 8, false, lane);
                __syncwarp();

                // Unpack 4 quadrants into sm.P[base..base+3, 16]
                for (int idx = lane; idx < 64; idx += 32) {
                    int l = idx >> 4;
                    int elem = idx & 15;
                    int qa = l >> 1;
                    int qb = l & 1;
                    int r4 = elem >> 2;
                    int c4 = elem & 3;
                    sm.P[(base + l) * 16 + elem] = sm.c[(4 * qa + r4) * 8 + (4 * qb + c4)];
                }
                __syncwarp();
            }

            // 4. Pool moments: Msp[16, 16] += B^T[16, 8] * P[8, 16]
            // Store B^T into sm.Bp (16 x 8) since Bp is unused in forward pass
            for (int idx = lane; idx < 128; idx += 32) {
                int r8 = idx >> 4;
                int c16 = idx & 15;
                sm.Bp[c16 * 8 + r8] = sm.B[r8 * 16 + c16];
            }
            __syncwarp();

            warp_dmma_gemm(16, 16, 8, sm.Bp, 8, sm.P, 16, Msp, 16, true, lane);
            __syncwarp();
        }

        // Write Msp[16, 16] to M_all[atom, sp]
        double *M_out = M_all + (static_cast<size_t>(atom) * S + sp) * 256;
        for (int idx = lane; idx < 256; idx += 32) {
            M_out[idx] = Msp[idx];
        }
    }
}

// ============================================================================
// Kernel 2: Strict Head (1 warp per atom)
// ============================================================================
__global__ void k2_strict_head(
    int N, int S,
    const int *__restrict__ z,
    const double *__restrict__ W,    // [S, 48, K]
    const double *__restrict__ c,    // [S, K]
    const double *__restrict__ base, // [S]
    const double *__restrict__ M_all,
    double *__restrict__ D_all,
    double *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 2;
    // Max S=4 -> K=64. For S=3, K=48. Allocate for K_max = 64?
    // 2 warps * (64*16 + 48*16 + 4*256) * 8 = 2 * (1024 + 768 + 1024) * 8 = 45,056 bytes < 48 KiB!
    __shared__ double s_M[WARPS_PER_BLOCK][64 * 16];
    __shared__ double s_Z[WARPS_PER_BLOCK][48 * 16];
    __shared__ double s_A[WARPS_PER_BLOCK][16 * 16];
    __shared__ double s_B[WARPS_PER_BLOCK][16 * 16];
    __shared__ double s_V[WARPS_PER_BLOCK][16 * 16];
    __shared__ double s_tmp[WARPS_PER_BLOCK][16 * 16];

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
    double *tmp = s_tmp[warp_id];

    // Load M[K, 16]
    const double *M_in = M_all + static_cast<size_t>(atom) * K * 16;
    for (int idx = lane; idx < K * 16; idx += 32) {
        M[idx] = M_in[idx];
    }
    __syncwarp();

    // 1. Z[48, 16] = Wz[48, K] * M[K, 16]
    warp_dmma_gemm(48, 16, K, Wz, K, M, 16, Z, 16, false, lane);
    __syncwarp();

    // 2. Block permutation: (A, B, C) = block(Z)
    // (X_h)[4a+alpha, 4b+beta] = Z[16h + 4a + b, 4*alpha + beta]
    // Put A in s_A, B in s_B, C in s_V (accumulator for V = A*B + C)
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

    // 3. V = A * B + C
    warp_dmma_gemm(16, 16, 16, A, 16, B, 16, V, 16, true, lane);
    __syncwarp();

    // 4. Energy: tr8 = diag([V[:8], V[8:]] * [V[:,:8]; V[:,8:]])
    // Let's compute tr8 using s_tmp:
    // Left [8, 32] = [V[0..7, 0..15], V[8..15, 0..15]]
    // Right [32, 8] = [V[0..15, 0..7]; V[0..15, 8..15]]
    // Actually we can do it directly in registers/s_tmp with 8 DMMAs!
    double tr8_val = 0.0;
    {
        // Build left[8, 16] = V[0..7, 0..15] (already contiguous at V), right[16, 8] = V[0..15, 0..7] (stride 16)
        // Wait: warp_dmma_gemm takes stride!
        // Part 1: V[0..7, 0..15] * V[0..15, 0..7] -> tmp[0..7, 0..7]
        warp_dmma_gemm(8, 8, 16, V, 16, V, 16, tmp, 8, false, lane);
        // Part 2: V[8..15, 0..15] * V[0..15, 8..15] -> accumulate into tmp[0..7, 0..7]
        warp_dmma_gemm(8, 8, 16, V + 8 * 16, 16, V + 8, 16, tmp, 8, true, lane);
        __syncwarp();
        if (lane < 8) {
            tr8_val = tmp[lane * 8 + lane];
        }
    }

    // Pair energy: low[8, cols] * high^T[cols, 8]
    int cols = ((K + 31) / 32) * 4; // 8 for K=48 or K=64
    double pair_val = 0.0;
    {
        // Use tmp[0..63] for low[8, cols], tmp[64..127] for high^T[cols, 8], tmp[128..191] for out[8, 8]
        double *low = tmp;
        double *highT = tmp + 64;
        double *out8 = tmp + 128;
        int col_shift = (cols <= 4) ? 2 : 3;
        int col_mask = cols - 1;
        for (int idx = lane; idx < 8 * cols; idx += 32) {
            int r = idx >> col_shift;
            int col = idx & col_mask;
            low[r * cols + col] = (idx < K) ? cz[idx] : 0.0;
            highT[col * 8 + r] = (idx < K) ? M[idx * 16 + 0] : 0.0;
        }
        __syncwarp();
        warp_dmma_gemm(8, 8, cols, low, cols, highT, 8, out8, 8, false, lane);
        __syncwarp();
        if (lane < 8) {
            pair_val = out8[lane * 8 + lane];
        }
    }

    // Final energy sum: a[8, 16] * b[16, 8] + acc[8, 8]
    {
        double *ea = tmp;        // [8, 16] = 128
        double *eb = tmp + 128;  // [16, 8] = 128
        for (int idx = lane; idx < 128; idx += 32) {
            ea[idx] = 0.0;
            eb[idx] = 0.0;
        }
        __syncwarp();
        if (lane < 8) {
            ea[0 * 16 + lane] = tr8_val;
            ea[0 * 16 + 8 + lane] = pair_val;
            eb[lane * 8 + 0] = 0.5;
            eb[(8 + lane) * 8 + 0] = 1.0;
        }
        __syncwarp();
        // Use Z[0..63]? No, we don't need Z anymore! Use Z as acc[8,8]
        for (int idx = lane; idx < 64; idx += 32) Z[idx] = 0.0;
        __syncwarp();
        if (lane == 0) Z[0] = base_z;
        __syncwarp();
        warp_dmma_gemm(8, 8, 16, ea, 16, eb, 8, Z, 8, true, lane);
        __syncwarp();
        if (lane == 0) {
            totals[atom * 10 + 0] = Z[0];
        }
    }

    // 5. Reverse head: G = V^T
    // Store G in tmp[16, 16]
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        tmp[col * 16 + r] = V[idx];
    }
    __syncwarp();

    // Unblock G (bar_C) into Z[32..47, 16]
    for (int idx = lane; idx < 256; idx += 32) {
        int row = idx >> 4;
        int col = idx & 15;
        int a = row >> 2, alpha = row & 3;
        int b = col >> 2, beta = col & 3;
        Z[(32 + (a << 2) + b) * 16 + ((alpha << 2) + beta)] = tmp[idx];
    }
    __syncwarp();

    // bar_A = G * B^T -> store B^T in V, compute bar_A in M[0..255] (M is no longer needed!)
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        V[col * 16 + r] = B[idx];
    }
    __syncwarp();
    warp_dmma_gemm(16, 16, 16, tmp, 16, V, 16, M, 16, false, lane);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        int row = idx >> 4;
        int col = idx & 15;
        int a = row >> 2, alpha = row & 3;
        int b = col >> 2, beta = col & 3;
        Z[(0 + (a << 2) + b) * 16 + ((alpha << 2) + beta)] = M[idx];
    }
    __syncwarp();

    // bar_B = A^T * G -> store A^T in V, compute bar_B in M[0..255]
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int col = idx & 15;
        V[col * 16 + r] = A[idx];
    }
    __syncwarp();
    warp_dmma_gemm(16, 16, 16, V, 16, tmp, 16, M, 16, false, lane);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        int row = idx >> 4;
        int col = idx & 15;
        int a = row >> 2, alpha = row & 3;
        int b = col >> 2, beta = col & 3;
        Z[(16 + (a << 2) + b) * 16 + ((alpha << 2) + beta)] = M[idx];
    }
    __syncwarp();

    // 6. Y[K, 16] = Wz^T[K, 48] * Z[48, 16] + seed (seed[:, 0] = cz)
    // Store Y in M[K, 16]
    for (int idx = lane; idx < K * 16; idx += 32) {
        int row = idx >> 4;
        int col = idx & 15;
        M[idx] = (col == 0) ? cz[row] : 0.0;
    }
    __syncwarp();

    // Wz is [48, K] row-major, so Wz^T[i, h] = Wz[h * K + i]
    int group = lane >> 2;
    int tid = lane & 3;
    for (int i = 0; i < K; i += 8) {
        for (int j = 0; j < 16; j += 8) {
            double c0 = M[(i + group) * 16 + (j + 2 * tid)];
            double c1 = M[(i + group) * 16 + (j + 2 * tid + 1)];
            for (int h = 0; h < 48; h += 4) {
                double a = Wz[(h + tid) * K + (i + group)];
                double b = Z[(h + tid) * 16 + (j + group)];
                dmma_m8n8k4(c0, c1, a, b, c0, c1);
            }
            M[(i + group) * 16 + (j + 2 * tid)] = c0;
            M[(i + group) * 16 + (j + 2 * tid + 1)] = c1;
        }
    }
    __syncwarp();

    // 7. Symmetrize Y: D_a = Y_a + Y_a^T via DMMA with I_8
    // Prepare I_8 in tmp[0..63]
    for (int idx = lane; idx < 64; idx += 32) {
        int r = idx >> 3;
        int col = idx & 7;
        tmp[idx] = (r == col) ? 1.0 : 0.0;
    }
    __syncwarp();

    // Store Y^T (each 4x4 transposed) into V? We have K 4x4 matrices = 2*K rows of 8.
    // Process in chunks of 4 4x4 matrices (= 8x8 tile)!
    double *D_out = D_all + static_cast<size_t>(atom) * K * 16;
    for (int m0 = 0; m0 < K; m0 += 4) {
        // other[8, 8] in A[0..63], Y_chunk[8, 8] in B[0..63]
        for (int idx = lane; idx < 64; idx += 32) {
            int mat = idx >> 4; // 0..3
            int elem = idx & 15;
            int r4 = elem >> 2;
            int c4 = elem & 3;
            A[idx] = M[(m0 + mat) * 16 + (c4 * 4 + r4)];
            B[idx] = M[(m0 + mat) * 16 + (r4 * 4 + c4)];
        }
        __syncwarp();
        warp_dmma_gemm(8, 8, 8, A, 8, tmp, 8, B, 8, true, lane);
        __syncwarp();
        for (int idx = lane; idx < 64; idx += 32) {
            D_out[m0 * 16 + idx] = B[idx];
        }
        __syncwarp();
    }
}

// ============================================================================
// Kernel 3: Strict Reverse Strips (1 warp per strip)
// ============================================================================
__global__ void k3_strict_reverse_strips(
    int num_strips, int S,
    const int *__restrict__ strip_atom,
    const int *__restrict__ strip_sp,
    const int *__restrict__ strip_start,
    const int *__restrict__ strip_len,
    const double *__restrict__ x_all,
    const double *__restrict__ D_all,
    double *__restrict__ g_all) {

    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ StripSmem s_mem[WARPS_PER_BLOCK];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sid = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (sid >= num_strips) return;

    StripSmem &sm = s_mem[warp_id];
    int atom = strip_atom[sid];
    int sp = strip_sp[sid];
    int start = strip_start[sid];
    int ne = strip_len[sid];

    if (lane < 8) {
        if (lane < ne) {
            int e = start + lane;
            sm.x[lane * 3 + 0] = x_all[e * 3 + 0];
            sm.x[lane * 3 + 1] = x_all[e * 3 + 1];
            sm.x[lane * 3 + 2] = x_all[e * 3 + 2];
        } else {
            sm.x[lane * 3 + 0] = 0.0;
            sm.x[lane * 3 + 1] = 0.0;
            sm.x[lane * 3 + 2] = 0.0;
        }
    }
    __syncwarp();

    // 1. Rebuild basis B[8, 16] and Bp[8, 16]
    strict_eval_basis(sm, ne, lane);

    // 2. Contract adjoints: H[8, 16] = B * D_sp, Hp[8, 16] = Bp * D_sp
    const double *D_sp = D_all + (static_cast<size_t>(atom) * S + sp) * 256;
    warp_dmma_gemm(8, 16, 16, sm.B, 16, D_sp, 16, sm.P, 16, false, lane);
    warp_dmma_gemm(8, 16, 16, sm.Bp, 16, D_sp, 16, sm.Hp, 16, false, lane);
    __syncwarp();

    // 3. v_and_w[8, 8] = sum_{j=0..3} diag(p[:, j]) * [H[:, :, j], Hp[:, :, j]]
    // Store vw in sm.c[8, 8]
    for (int idx = lane; idx < 64; idx += 32) sm.c[idx] = 0.0;
    __syncwarp();

    // We need 8x8 diag(p[:, j]) * rhs[8, 8] -> 2 DMMAs (k=0..3 and k=4..7)
    // Use sm.B[0..63] for diag(p[:, j]) and sm.Bp[0..63] for rhs[8, 8]
    for (int j = 0; j < 4; ++j) {
        for (int idx = lane; idx < 64; idx += 32) {
            int r = idx >> 3;
            int col = idx & 7;
            sm.B[idx] = (r == col) ? sm.p[r * 4 + j] : 0.0;
            if (col < 4) {
                sm.Bp[idx] = sm.P[r * 16 + col * 4 + j];
            } else {
                sm.Bp[idx] = sm.Hp[r * 16 + (col - 4) * 4 + j];
            }
        }
        __syncwarp();
        warp_dmma_gemm(8, 8, 8, sm.B, 8, sm.Bp, 8, sm.c, 8, true, lane);
        __syncwarp();
    }

    // 4. lam = diag(vw[:, 4:8] * p^T)
    if (lane < 32) {
        int r = lane >> 2;
        int col = lane & 3;
        sm.a[r * 4 + col] = sm.c[r * 8 + 4 + col];
        sm.b[col * 8 + r] = sm.p[r * 4 + col];
    }
    __syncwarp();
    // Store result in sm.B[0..63]
    warp_dmma_8x8x4_smem(sm.a, 4, sm.b, 8, sm.B, 8, false, lane);
    __syncwarp();

    // 5. dx = diag(lam) * [0, x, 0..0] + vw
    // Put diag(lam) in sm.Bp[0..63], rhs in sm.P[0..63]
    double lam_r = (lane < 8) ? sm.B[lane * 8 + lane] : 0.0;
    for (int idx = lane; idx < 64; idx += 32) {
        int r = idx >> 3;
        int col = idx & 7;
        double lv = __shfl_sync(0xffffffff, lam_r, r);
        sm.Bp[idx] = (r == col) ? lv : 0.0;
        sm.P[idx] = (col >= 1 && col <= 3) ? sm.x[r * 3 + (col - 1)] : 0.0;
    }
    __syncwarp();

    warp_dmma_gemm(8, 8, 8, sm.Bp, 8, sm.P, 8, sm.c, 8, true, lane);
    __syncwarp();

    // Write g_all[edge] = dx[:, 1..3] (unscaled by inv_rc yet; scaled in incidence kernel!)
    if (lane < ne) {
        int e = start + lane;
        g_all[e * 3 + 0] = sm.c[lane * 8 + 1];
        g_all[e * 3 + 1] = sm.c[lane * 8 + 2];
        g_all[e * 3 + 2] = sm.c[lane * 8 + 3];
    }
}

// ============================================================================
// Kernel 4: Strict Incidence Force & Virial Assembly (1 warp per atom)
// ============================================================================
__global__ void k4_strict_incidence(
    int N, int S, double inv_rc,
    const int *__restrict__ atom_sp_off,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const double *__restrict__ d_all,
    const double *__restrict__ g_all,
    double *__restrict__ F_out,
    double *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ double s_left[WARPS_PER_BLOCK][8 * 4];
    __shared__ double s_right[WARPS_PER_BLOCK][4 * 8];
    __shared__ double s_sums[WARPS_PER_BLOCK][8 * 8];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    double *left = s_left[warp_id];
    double *right = s_right[warp_id];
    double *sums = s_sums[warp_id];

    int out_begin = atom_sp_off[atom * S];
    int out_end = atom_sp_off[(atom + 1) * S];
    int n_out = out_end - out_begin;

    int in_begin = in_off[atom];
    int in_end = in_off[atom + 1];
    int n_in = in_end - in_begin;

    int total_inc = n_out + n_in;

    for (int idx = lane; idx < 64; idx += 32) sums[idx] = 0.0;
    __syncwarp();

    for (int k0 = 0; k0 < total_inc; k0 += 4) {
        for (int idx = lane; idx < 32; idx += 32) {
            left[idx] = 0.0;
            right[idx] = 0.0;
        }
        __syncwarp();

        if (lane < 4) {
            int pos = k0 + lane;
            if (pos < n_out) {
                int e = out_begin + pos;
                left[0 * 4 + lane] = 1.0;
                left[1 * 4 + lane] = d_all[e * 3 + 0];
                left[2 * 4 + lane] = d_all[e * 3 + 1];
                left[3 * 4 + lane] = d_all[e * 3 + 2];
                right[lane * 8 + 0] = g_all[e * 3 + 0];
                right[lane * 8 + 1] = g_all[e * 3 + 1];
                right[lane * 8 + 2] = g_all[e * 3 + 2];
            } else if (pos < total_inc) {
                int e = in_edge_idx[in_begin + (pos - n_out)];
                left[0 * 4 + lane] = -1.0;
                right[lane * 8 + 0] = g_all[e * 3 + 0];
                right[lane * 8 + 1] = g_all[e * 3 + 1];
                right[lane * 8 + 2] = g_all[e * 3 + 2];
            }
        }
        __syncwarp();

        warp_dmma_8x8x4_smem(left, 4, right, 8, sums, 8, true, lane);
        __syncwarp();
    }

    // Scale output by inv_rc: vals = sums[:, 0..3] * diag(inv_rc)
    if (lane < 32) {
        int r = lane >> 2;
        int col = lane & 3;
        left[r * 4 + col] = sums[r * 8 + col];
        right[lane] = 0.0;
    }
    __syncwarp();
    if (lane < 3) {
        right[lane * 8 + lane] = inv_rc;
    }
    __syncwarp();

    warp_dmma_8x8x4_smem(left, 4, right, 8, sums, 8, false, lane);
    __syncwarp();

    if (lane < 3) {
        F_out[atom * 3 + lane] = sums[0 * 8 + lane];
    }
    if (lane < 9) {
        int r = lane / 3; // 0..2
        int col = lane % 3; // 0..2
        // totals[atom, 1..9] = vals[1..3, 0..2]^T.ravel()
        totals[atom * 10 + 1 + lane] = sums[(1 + col) * 8 + r];
    }
}

// ============================================================================
// Kernel 5: Strict Global Reduction (1 warp, DMMA)
// ============================================================================
__global__ void k5_strict_reduce(
    int N,
    const double *__restrict__ totals,
    double *__restrict__ E_out,
    double *__restrict__ virial_out) {

    __shared__ double s_signs[8 * 4];
    __shared__ double s_data[4 * 16];
    __shared__ double s_res[8 * 16];

    int lane = threadIdx.x & 31;

    for (int idx = lane; idx < 32; idx += 32) {
        int r = idx >> 2;
        s_signs[idx] = (r == 0) ? 1.0 : ((r == 1) ? -1.0 : 0.0);
    }
    for (int idx = lane; idx < 128; idx += 32) s_res[idx] = 0.0;
    __syncwarp();

    for (int i0 = 0; i0 < N; i0 += 4) {
        for (int idx = lane; idx < 64; idx += 32) {
            int r = idx >> 4;
            int col = idx & 15;
            int atom = i0 + r;
            s_data[idx] = (atom < N && col < 10) ? totals[atom * 10 + col] : 0.0;
        }
        __syncwarp();

        // 2 DMMAs: cols 0..7 and cols 8..15
        warp_dmma_8x8x4_smem(s_signs, 4, s_data, 16, s_res, 16, true, lane);
        warp_dmma_8x8x4_smem(s_signs, 4, s_data + 8, 16, s_res + 8, 16, true, lane);
        __syncwarp();
    }

    if (lane == 0) {
        *E_out = s_res[0 * 16 + 0];
    }
    if (lane < 9) {
        virial_out[lane] = s_res[1 * 16 + 1 + lane];
    }
}

void launch_mmp_strict(
    const ModelParams &params,
    const GraphCSR &graph,
    const double *r,
    const double *H,
    const int *z,
    Workspace &ws,
    cudaStream_t stream) {

    int N = graph.N;
    int S = graph.S;

    {
        int threads = 4 * 32;
        int blocks = (N + 3) / 4;
        k1_strict_forward_strips<<<blocks, threads, 0, stream>>>(
            N, S, params.inv_rc, r, H, graph.dst, graph.shift,
            graph.atom_sp_off, ws.d_all, ws.x_all, ws.M_all);
    }
    {
        int threads = 2 * 32;
        int blocks = (N + 1) / 2;
        k2_strict_head<<<blocks, threads, 0, stream>>>(
            N, S, z, params.W, params.c, params.base,
            ws.M_all, ws.D_all, ws.totals);
    }
    if (graph.num_strips > 0) {
        int threads = 4 * 32;
        int blocks = (graph.num_strips + 3) / 4;
        k3_strict_reverse_strips<<<blocks, threads, 0, stream>>>(
            graph.num_strips, S,
            graph.strip_atom, graph.strip_sp, graph.strip_start, graph.strip_len,
            ws.x_all, ws.D_all, ws.g_all);
    }
    {
        int threads = 4 * 32;
        int blocks = (N + 3) / 4;
        k4_strict_incidence<<<blocks, threads, 0, stream>>>(
            N, S, params.inv_rc,
            graph.atom_sp_off, graph.in_off, graph.in_edge_idx,
            ws.d_all, ws.g_all, ws.F_out, ws.totals);
    }
    {
        k5_strict_reduce<<<1, 32, 0, stream>>>(
            N, ws.totals, ws.E_out, ws.virial_out);
    }
}

} // namespace mmp
