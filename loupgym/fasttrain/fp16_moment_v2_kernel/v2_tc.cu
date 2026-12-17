#include "v2_common.cuh"

namespace v2m {

// ============================================================================
// FastMoment-HMMA v2 (Optimized):
//   k1_v2_tc_fwd_head: 1 warp/atom, 16-edge HMMA pooling (M = Y^T * R) + 1-term HMMA head
//   k2_v2_tc_rev_edge: 1 thread/edge (97k threads, 0 B smem, D_all hot in L2)
//   k3_v2_tc_assemble: 1 thread/atom (outgoing/incoming F + virial, zero atomics)
//   k4_v2_tc_reduce:   global E + virial reduction
// ============================================================================
struct WarpSmemFwd {
    float M[16 * 16];   // 1 KiB
    float V[16 * 16];   // 1 KiB
    float V2[16 * 16];  // 1 KiB
    float tmp[16 * 16]; // 1 KiB
}; // 4 KiB/warp -> 4 warps/block = 16 KiB/block

__global__ void __launch_bounds__(128, 6) k1_v2_tc_fwd_head(
    int N, int S, double rc_d, double inv_rc_d,
    const double *__restrict__ r,
    const double *__restrict__ H,
    const int *__restrict__ z,
    const int *__restrict__ dst,
    const int *__restrict__ dst_sp,
    const int *__restrict__ shift,
    const int *__restrict__ atom_sp_off,
    const float *__restrict__ W_all,
    const float *__restrict__ b_all,
    const float *__restrict__ pair_all,
    float *__restrict__ d_all_f32,
    float *__restrict__ D_all_f32,
    float *__restrict__ totals) {

    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ WarpSmemFwd s_mem[WARPS_PER_BLOCK];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int atom = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (atom >= N) return;

    WarpSmemFwd &sm = s_mem[warp_id];
    int center = z[atom];

    double ri0 = r[atom * 3 + 0], ri1 = r[atom * 3 + 1], ri2 = r[atom * 3 + 2];
    double H00 = H[0], H01 = H[1], H02 = H[2];
    double H10 = H[3], H11 = H[4], H12 = H[5];
    double H20 = H[6], H21 = H[7], H22 = H[8];
    float rc_f = static_cast<float>(rc_d);
    float inv_rc_f = static_cast<float>(inv_rc_d);

    for (int idx = lane; idx < 256; idx += 32) sm.M[idx] = 0.0f;
    __syncwarp();

    float e_pair_acc = 0.0f;
    int e_begin = atom_sp_off[atom * S];
    int e_end = atom_sp_off[(atom + 1) * S];

    // 1. Pool M[16, 16] = sum_strips Y^T[16, 16] * R[16, 16] via 1-term HMMA!
    for (int start = e_begin; start < e_end; start += 16) {
        int ne = e_end - start;
        if (ne > 16) ne = 16;

        // Zero sm.V (Y^T) and sm.V2 (R)
        for (int idx = lane; idx < 256; idx += 32) {
            sm.V[idx] = 0.0f;
            sm.V2[idx] = 0.0f;
        }
        __syncwarp();

        if (lane < ne) {
            int e = start + lane;
            int j = dst[e];
            int sp = dst_sp[e];
            double n0 = static_cast<double>(shift[e * 3 + 0]);
            double n1 = static_cast<double>(shift[e * 3 + 1]);
            double n2 = static_cast<double>(shift[e * 3 + 2]);
            float d0 = static_cast<float>(r[j * 3 + 0] - ri0 + H00 * n0 + H01 * n1 + H02 * n2);
            float d1 = static_cast<float>(r[j * 3 + 1] - ri1 + H10 * n0 + H11 * n1 + H12 * n2);
            float d2 = static_cast<float>(r[j * 3 + 2] - ri2 + H20 * n0 + H21 * n1 + H22 * n2);
            float r2 = d0 * d0 + d1 * d1 + d2 * d2;

            if (r2 < rc_f * rc_f && r2 > 1e-12f) {
                float inv_r = rsqrtf(r2);
                float dist = r2 * inv_r;
                d_all_f32[e * 4 + 0] = d0;
                d_all_f32[e * 4 + 1] = d1;
                d_all_f32[e * 4 + 2] = d2;
                d_all_f32[e * 4 + 3] = dist;

                float w, dw_dr, R[4], dR[4];
                eval_warped_radial(dist, rc_f, inv_rc_f, w, dw_dr, R, dR);

                const float *pw = pair_all + (center * S + sp) * 4;
                e_pair_acc += pw[0] * R[0] + pw[1] * R[1] + pw[2] * R[2] + pw[3] * R[3];

                float Y[16];
                eval_Y_l3(d0 * inv_r, d1 * inv_r, d2 * inv_r, Y);

                // Write Y^T[m, lane] into sm.V and R[lane, 4*sp + k] into sm.V2
                #pragma unroll
                for (int m = 0; m < 16; ++m) sm.V[m * 16 + lane] = Y[m];
                #pragma unroll
                for (int k = 0; k < 4; ++k) sm.V2[lane * 16 + sp * 4 + k] = R[k];
            } else {
                d_all_f32[e * 4 + 3] = -1.0f; // inactive sentinel
            }
        }
        __syncwarp();

        // M += Y^T * R (2 HMMA instructions for all 16 edges!)
        warp_hmma_16x16x16_1term(sm.V, 16, sm.V2, 16, sm.M, 16, true, lane);
        __syncwarp();
    }

    // 2. 1-term FP16 HMMA.16816.F32 quartic head (8 HMMA instructions)
    const float *Wc = W_all + center * 256;
    const float *bc = b_all + center * 256;

    for (int idx = lane; idx < 256; idx += 32) {
        sm.tmp[idx] = Wc[idx];
        sm.V[idx] = bc[idx];
    }
    __syncwarp();

    warp_hmma_16x16x16_1term(sm.tmp, 16, sm.M, 16, sm.V, 16, true, lane);
    __syncwarp();
    warp_hmma_16x16x16_1term(sm.V, 16, sm.V, 16, sm.V2, 16, false, lane);
    __syncwarp();
    warp_hmma_16x16x16_1term(sm.V2, 16, sm.V, 16, sm.M, 16, false, lane);
    __syncwarp();

    float e_part = 0.0f;
    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        e_part += sm.V2[r16 * 16 + c16] * sm.V2[c16 * 16 + r16];
    }
    e_part = e_pair_acc + 0.25f * e_part;
    for (int off = 16; off > 0; off >>= 1) e_part += __shfl_down_sync(0xffffffff, e_part, off);
    if (lane == 0) totals[atom * 10 + 0] = e_part;

    for (int idx = lane; idx < 256; idx += 32) {
        int r16 = idx >> 4, c16 = idx & 15;
        sm.V[c16 * 16 + r16] = sm.tmp[idx];
        sm.V2[c16 * 16 + r16] = sm.M[idx];
    }
    __syncwarp();

    warp_hmma_16x16x16_1term(sm.V, 16, sm.V2, 16, sm.M, 16, false, lane);
    __syncwarp();

    float *D_out = D_all_f32 + static_cast<size_t>(atom) * 256;
    for (int idx = lane; idx < 256; idx += 32) D_out[idx] = sm.M[idx];
}

// 1 thread per edge: 97,290 threads, 0 B smem, D_all hot in L2 cache!
__global__ void __launch_bounds__(256, 4) k2_v2_tc_rev_edge(
    int E, int S, float rc_f, float inv_rc_f,
    const int *__restrict__ src,
    const int *__restrict__ dst_sp,
    const int *__restrict__ z,
    const float *__restrict__ pair_all,
    const float *__restrict__ d_all_f32,
    const float *__restrict__ D_all_f32,
    float *__restrict__ g_all_f32) {

    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    float4 dv = reinterpret_cast<const float4 *>(d_all_f32)[e];
    float dist = dv.w;
    if (dist <= 0.0f) {
        g_all_f32[e * 3 + 0] = 0.0f;
        g_all_f32[e * 3 + 1] = 0.0f;
        g_all_f32[e * 3 + 2] = 0.0f;
        return;
    }

    int atom = src[e];
    int center = z[atom];
    int sp = dst_sp[e];

    float inv_r = 1.0f / dist;
    float ux = dv.x * inv_r, uy = dv.y * inv_r, uz = dv.z * inv_r;

    float w, dw_dr, R[4], dR[4];
    eval_warped_radial(dist, rc_f, inv_rc_f, w, dw_dr, R, dR);

    float Y[16];
    eval_Y_l3(ux, uy, uz, Y);

    const float *pw = pair_all + (center * S + sp) * 4;
    float dE_dr = pw[0] * dR[0] + pw[1] * dR[1] + pw[2] * dR[2] + pw[3] * dR[3];

    const float *D_atom = D_all_f32 + static_cast<size_t>(atom) * 256 + sp * 4;
    float a_ang[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        float4 dm = *reinterpret_cast<const float4 *>(D_atom + m * 16);
        a_ang[m] = dm.x * R[0] + dm.y * R[1] + dm.z * R[2] + dm.w * R[3];
        dE_dr += Y[m] * (dm.x * dR[0] + dm.y * dR[1] + dm.z * dR[2] + dm.w * dR[3]);
    }

    float gx_u, gy_u, gz_u;
    grad_Y_l3_contract(ux, uy, uz, a_ang, gx_u, gy_u, gz_u);
    float dot_gu = gx_u * ux + gy_u * uy + gz_u * uz;
    g_all_f32[e * 3 + 0] = dE_dr * ux + (gx_u - dot_gu * ux) * inv_r;
    g_all_f32[e * 3 + 1] = dE_dr * uy + (gy_u - dot_gu * uy) * inv_r;
    g_all_f32[e * 3 + 2] = dE_dr * uz + (gz_u - dot_gu * uz) * inv_r;
}

__global__ void k3_v2_tc_assemble(
    int N, int S,
    const int *__restrict__ atom_sp_off,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const float *__restrict__ d_all_f32,
    const float *__restrict__ g_all_f32,
    float *__restrict__ F_out,
    float *__restrict__ totals) {
    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;

    int ob = atom_sp_off[atom * S], oe = atom_sp_off[(atom + 1) * S];
    int ib = in_off[atom], ie = in_off[atom + 1];

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (int e = ob; e < oe; ++e) {
        float4 dv = reinterpret_cast<const float4 *>(d_all_f32)[e];
        if (dv.w <= 0.0f) continue;
        float g0 = g_all_f32[e * 3 + 0], g1 = g_all_f32[e * 3 + 1], g2 = g_all_f32[e * 3 + 2];
        fx += g0; fy += g1; fz += g2;
        v[0] -= g0 * dv.x; v[1] -= g0 * dv.y; v[2] -= g0 * dv.z;
        v[3] -= g1 * dv.x; v[4] -= g1 * dv.y; v[5] -= g1 * dv.z;
        v[6] -= g2 * dv.x; v[7] -= g2 * dv.y; v[8] -= g2 * dv.z;
    }
    for (int idx = ib; idx < ie; ++idx) {
        int e = in_edge_idx[idx];
        fx -= g_all_f32[e * 3 + 0];
        fy -= g_all_f32[e * 3 + 1];
        fz -= g_all_f32[e * 3 + 2];
    }
    F_out[atom * 3 + 0] = fx;
    F_out[atom * 3 + 1] = fy;
    F_out[atom * 3 + 2] = fz;
    for (int m = 0; m < 9; ++m) totals[atom * 10 + 1 + m] = v[m];
}

__global__ void k4_v2_tc_reduce(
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

void launch_v2_tc(
    const ModelParams &params, const GraphCSR &graph,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream) {
    int N = graph.N, E = graph.E;
    k1_v2_tc_fwd_head<<<(N + 3) / 4, 128, 0, stream>>>(
        N, graph.S, params.rc, params.inv_rc, r, H, z,
        graph.dst, graph.dst_sp, graph.shift, graph.atom_sp_off,
        params.W_f32, params.b_f32, params.pair_f32,
        ws.d_all_f32, ws.D_all_f32, ws.totals_f32);
    if (E > 0) {
        k2_v2_tc_rev_edge<<<(E + 255) / 256, 256, 0, stream>>>(
            E, graph.S, static_cast<float>(params.rc), static_cast<float>(params.inv_rc),
            graph.src, graph.dst_sp, z, params.pair_f32,
            ws.d_all_f32, ws.D_all_f32, ws.g_all_f32);
    }
    k3_v2_tc_assemble<<<(N + 127) / 128, 128, 0, stream>>>(
        N, graph.S, graph.atom_sp_off, graph.in_off, graph.in_edge_idx,
        ws.d_all_f32, ws.g_all_f32, ws.F_out_f32, ws.totals_f32);
    k4_v2_tc_reduce<<<1, 256, 0, stream>>>(
        N, ws.totals_f32, ws.E_out_f32, ws.virial_out_f32);
}

} // namespace v2m
