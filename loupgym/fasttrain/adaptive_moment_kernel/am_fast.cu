#include "am_common.cuh"

namespace am {

// ============================================================================
// Ultra-Fast Packed Adaptive Cartesian Moment Kernel:
//   1. Packed edge metadata: dst_packed = (sp << 28) | dst (4 B), shift_packed = 3x int8 (4 B)
//   2. Symmetric 10-float D_all layout (2.40 MB vs 3.84 MB, -38% D_all traffic)
//   3. Zero cudaMemsetAsync nodes in CUDA Graph (zeroed in k1a thread 0)
//   4. 0 spills across all 4 kernels
// ============================================================================

__global__ void __launch_bounds__(256, 6) k1a_am_fwd_geom(
    int E, int S, float inv_L,
    const float *__restrict__ r_f32,
    const float *__restrict__ H_f32,
    const int *__restrict__ z,
    const int *__restrict__ src,
    const int *__restrict__ dst_packed,
    const int *__restrict__ shift_packed,
    const float *__restrict__ o_all,
    float *__restrict__ x_t_all,
    float *__restrict__ E_out,
    float *__restrict__ virial_out) {

    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < 10) {
        if (e == 0) *E_out = 0.0f;
        else virial_out[e - 1] = 0.0f;
    }
    if (e >= E) return;

    int i = src[e];
    int dp = dst_packed[e];
    int j = dp & 0x0fffffff;
    int sp = dp >> 28;
    int center = z[i];

    int spk = shift_packed[e];
    float n0 = static_cast<float>(static_cast<int8_t>(spk & 0xff));
    float n1 = static_cast<float>(static_cast<int8_t>((spk >> 8) & 0xff));
    float n2 = static_cast<float>(static_cast<int8_t>((spk >> 16) & 0xff));

    float x0 = (r_f32[j * 3 + 0] - r_f32[i * 3 + 0] + H_f32[0] * n0 + H_f32[1] * n1 + H_f32[2] * n2) * inv_L;
    float x1 = (r_f32[j * 3 + 1] - r_f32[i * 3 + 1] + H_f32[3] * n0 + H_f32[4] * n1 + H_f32[5] * n2) * inv_L;
    float x2 = (r_f32[j * 3 + 2] - r_f32[i * 3 + 2] + H_f32[6] * n0 + H_f32[7] * n1 + H_f32[8] * n2) * inv_L;
    float t = x0 * x0 + x1 * x1 + x2 * x2 - o_all[center * S + sp];

    reinterpret_cast<float4 *>(x_t_all)[e] = make_float4(x0, x1, x2, t);
}

// 16 threads per atom (lanes 0..11 = 12 channels; 16 atoms per 256-thread block)
// Writes compact 10-float symmetric D_all[atom, 12, 10]
__global__ void __launch_bounds__(256, 4) k1b_am_pool_head(
    int N, int S,
    const int *__restrict__ z,
    const int *__restrict__ atom_sp_off,
    const float *__restrict__ b_all,
    const float *__restrict__ d_all,
    const float *__restrict__ c_all,
    const float *__restrict__ K0_all,
    const float *__restrict__ K1_all,
    const float *__restrict__ K2_all,
    const float *__restrict__ x_t_all,
    float *__restrict__ D_sym10_all,
    float *__restrict__ E_out) {

    constexpr int ATOMS_PER_BLOCK = 16;
    __shared__ float s_M[ATOMS_PER_BLOCK][12][10];
    __shared__ float s_E[256];

    int local_atom = threadIdx.x >> 4;
    int ch = threadIdx.x & 15;
    int atom = blockIdx.x * ATOMS_PER_BLOCK + local_atom;

    float e_contrib = 0.0f;
    if (atom < N && ch < 12) {
        int center = z[atom];
        int sp = ch >> 2;
        int a = ch & 3;
        float ba = b_all[(center * S + sp) * 4 + a];
        float da = d_all[(center * S + sp) * 4 + a];

        int eb = atom_sp_off[atom * S + sp];
        int ee = atom_sp_off[atom * S + sp + 1];

        float m0 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        float q00 = 0.0f, q01 = 0.0f, q02 = 0.0f, q11 = 0.0f, q12 = 0.0f, q22 = 0.0f;

        for (int e = eb; e < ee; ++e) {
            float4 xt = reinterpret_cast<const float4 *>(x_t_all)[e];
            float diff = ba - xt.w;
            if (diff > 0.0f) {
                float fa = da * diff * diff * diff;
                float fx0 = fa * xt.x, fx1 = fa * xt.y, fx2 = fa * xt.z;
                m0  += fa;
                v0  += fx0; v1 += fx1; v2 += fx2;
                q00 += fx0 * xt.x; q01 += fx0 * xt.y; q02 += fx0 * xt.z;
                q11 += fx1 * xt.y; q12 += fx1 * xt.z; q22 += fx2 * xt.z;
            }
        }
        float *dstM = s_M[local_atom][ch];
        dstM[0] = m0; dstM[1] = v0; dstM[2] = v1; dstM[3] = v2;
        dstM[4] = q00; dstM[5] = q01; dstM[6] = q02; dstM[7] = q11; dstM[8] = q12; dstM[9] = q22;
    }
    __syncwarp();

    if (atom < N && ch < 12) {
        int center = z[atom];
        const float *K0 = K0_all + center * 144 + ch * 12;
        const float *K1 = K1_all + center * 144 + ch * 12;
        const float *K2 = K2_all + center * 144 + ch * 12;
        float cz = c_all[center * 12 + ch];

        float km = 0.0f, kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f;
        float kq00 = 0.0f, kq01 = 0.0f, kq02 = 0.0f, kq11 = 0.0f, kq12 = 0.0f, kq22 = 0.0f;

        #pragma unroll
        for (int b = 0; b < 12; ++b) {
            const float *Mb = s_M[local_atom][b];
            float w0 = K0[b], w1 = K1[b], w2 = K2[b];
            km   += w0 * Mb[0];
            kv0  += w1 * Mb[1]; kv1 += w1 * Mb[2]; kv2 += w1 * Mb[3];
            kq00 += w2 * Mb[4]; kq01 += w2 * Mb[5]; kq02 += w2 * Mb[6];
            kq11 += w2 * Mb[7]; kq12 += w2 * Mb[8]; kq22 += w2 * Mb[9];
        }

        const float *Ma = s_M[local_atom][ch];
        e_contrib = cz * Ma[0] + 0.5f * (
            km * Ma[0]
            + kv0 * Ma[1] + kv1 * Ma[2] + kv2 * Ma[3]
            + kq00 * Ma[4] + kq11 * Ma[7] + kq22 * Ma[9]
            + 2.0f * (kq01 * Ma[5] + kq02 * Ma[6] + kq12 * Ma[8]));

        float *D10 = D_sym10_all + (static_cast<size_t>(atom) * 12 + ch) * 10;
        D10[0] = cz + km;
        D10[1] = 0.5f * kv0; D10[2] = 0.5f * kv1; D10[3] = 0.5f * kv2;
        D10[4] = kq00; D10[5] = kq01; D10[6] = kq02;
        D10[7] = kq11; D10[8] = kq12; D10[9] = kq22;
    }

    s_E[threadIdx.x] = e_contrib;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_E[threadIdx.x] += s_E[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(E_out, s_E[0]);
}

__global__ void __launch_bounds__(256, 6) k2_am_ultra_rev_edge(
    int E, int S,
    const int *__restrict__ src,
    const int *__restrict__ dst_packed,
    const int *__restrict__ z,
    const float *__restrict__ b_all,
    const float *__restrict__ d_all,
    const float *__restrict__ x_t_all,
    const float *__restrict__ D_sym10_all,
    float *__restrict__ g_all_f4) {

    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    float4 xt = reinterpret_cast<const float4 *>(x_t_all)[e];
    float x0 = xt.x, x1 = xt.y, x2 = xt.z, t = xt.w;

    int atom = src[e];
    int center = z[atom];
    int sp = dst_packed[e] >> 28;

    float4 bv = *reinterpret_cast<const float4 *>(b_all + (center * S + sp) * 4);
    float4 dv = *reinterpret_cast<const float4 *>(d_all + (center * S + sp) * 4);
    float ba[4] = {bv.x, bv.y, bv.z, bv.w};
    float da[4] = {dv.x, dv.y, dv.z, dv.w};

    const float *D_sp = D_sym10_all + (static_cast<size_t>(atom) * 12 + sp * 4) * 10;

    float V0 = 0.0f, V1 = 0.0f, V2 = 0.0f;
    float W0 = 0.0f, W1 = 0.0f, W2 = 0.0f, W3 = 0.0f;

    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        float diff = ba[a] - t;
        if (diff > 0.0f) {
            float rho = da[a] * diff * diff;
            const float *Da = D_sp + a * 10;
            float d00 = Da[0], dv0 = Da[1], dv1 = Da[2], dv2 = Da[3];
            float q00 = Da[4], q01 = Da[5], q02 = Da[6], q11 = Da[7], q12 = Da[8], q22 = Da[9];
            float dp0 = d00 + x0 * dv0 + x1 * dv1 + x2 * dv2;
            float dp1 = dv0 + x0 * q00 + x1 * q01 + x2 * q02;
            float dp2 = dv1 + x0 * q01 + x1 * q11 + x2 * q12;
            float dp3 = dv2 + x0 * q02 + x1 * q12 + x2 * q22;
            float cV = 2.0f * ba[a] * rho;
            float cW = -2.0f * rho;
            V0 += cV * dp1; V1 += cV * dp2; V2 += cV * dp3;
            W0 += cW * dp0; W1 += cW * dp1; W2 += cW * dp2; W3 += cW * dp3;
        }
    }

    float pW = W0 + x0 * W1 + x1 * W2 + x2 * W3;
    float g0 = V0 + t * W1 + 3.0f * x0 * pW;
    float g1 = V1 + t * W2 + 3.0f * x1 * pW;
    float g2 = V2 + t * W3 + 3.0f * x2 * pW;
    reinterpret_cast<float4 *>(g_all_f4)[e] = make_float4(g0, g1, g2, 0.0f);
}

__global__ void k3_am_ultra_assemble(
    int N, int S, float inv_L,
    const int *__restrict__ atom_sp_off,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const float *__restrict__ x_t_all,
    const float *__restrict__ g_all_f4,
    float *__restrict__ F_out,
    float *__restrict__ virial_out) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    float v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    if (atom < N) {
        int ob = atom_sp_off[atom * S], oe = atom_sp_off[(atom + 1) * S];
        int ib = in_off[atom], ie = in_off[atom + 1];

        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        for (int e = ob; e < oe; ++e) {
            float4 xt = reinterpret_cast<const float4 *>(x_t_all)[e];
            float4 g = reinterpret_cast<const float4 *>(g_all_f4)[e];
            fx += g.x; fy += g.y; fz += g.z;
            v[0] -= g.x * xt.x; v[1] -= g.x * xt.y; v[2] -= g.x * xt.z;
            v[3] -= g.y * xt.x; v[4] -= g.y * xt.y; v[5] -= g.y * xt.z;
            v[6] -= g.z * xt.x; v[7] -= g.z * xt.y; v[8] -= g.z * xt.z;
        }
        for (int idx = ib; idx < ie; ++idx) {
            int e = in_edge_idx[idx];
            float4 g = reinterpret_cast<const float4 *>(g_all_f4)[e];
            fx -= g.x; fy -= g.y; fz -= g.z;
        }
        F_out[atom * 3 + 0] = fx * inv_L;
        F_out[atom * 3 + 1] = fy * inv_L;
        F_out[atom * 3 + 2] = fz * inv_L;
    }

    #pragma unroll
    for (int m = 0; m < 9; ++m) {
        for (int off = 16; off > 0; off >>= 1) v[m] += __shfl_down_sync(0xffffffff, v[m], off);
    }
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int m = 0; m < 9; ++m) atomicAdd(&virial_out[m], v[m]);
    }
}

void launch_am_ultra(
    const ModelParams &p, const GraphCSR &g,
    const float *r_f32, const float *H_f32, const int *z,
    Workspace &ws, cudaStream_t stream) {
    int N = g.N, E = g.E;
    if (E > 0) {
        k1a_am_fwd_geom<<<(E + 255) / 256, 256, 0, stream>>>(
            E, g.S, static_cast<float>(p.inv_L), r_f32, H_f32, z,
            g.src, g.dst_packed, g.shift_packed, p.o_f32, ws.x_t_all_f32,
            ws.E_out_f32, ws.virial_out_f32);
    }
    k1b_am_pool_head<<<(N + 15) / 16, 256, 0, stream>>>(
        N, g.S, z, g.atom_sp_off, p.b_f32, p.d_f32, p.c_f32,
        p.K0_f32, p.K1_f32, p.K2_f32, ws.x_t_all_f32, ws.D_all_f32, ws.E_out_f32);
    if (E > 0) {
        k2_am_ultra_rev_edge<<<(E + 255) / 256, 256, 0, stream>>>(
            E, g.S, g.src, g.dst_packed, z, p.b_f32, p.d_f32,
            ws.x_t_all_f32, ws.D_all_f32, ws.g_all_f32);
    }
    k3_am_ultra_assemble<<<(N + 127) / 128, 128, 0, stream>>>(
        N, g.S, static_cast<float>(p.inv_L), g.atom_sp_off, g.in_off, g.in_edge_idx,
        ws.x_t_all_f32, ws.g_all_f32, ws.F_out_f32, ws.virial_out_f32);
}

void launch_am_fast(
    const ModelParams &p, const GraphCSR &g,
    const double *r, const double *H, const int *z,
    Workspace &ws, cudaStream_t stream) {}

} // namespace am
