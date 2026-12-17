#include "cm2_common.cuh"

namespace cm2 {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// ============================================================================
// k1: Forward geometry (1 thread/edge, 0 B smem) + zero global accumulators
// ============================================================================
__global__ void __launch_bounds__(256, 6) k1_cm2_fwd_geom(
    int E, float inv_rc1,
    const float *__restrict__ r_f32,
    const float *__restrict__ H_f32,
    const int *__restrict__ src,
    const int *__restrict__ dst_packed,
    const int *__restrict__ shift_packed,
    float *__restrict__ x_s_all,
    float *__restrict__ E_out,
    float *__restrict__ virial_out) {

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < 10) {
        if (tid == 0) *E_out = 0.0f;
        else virial_out[tid - 1] = 0.0f;
    }
    if (tid >= E) return;

    int i = src[tid];
    int j = dst_packed[tid] & 0x0fffffff;
    int spk = shift_packed[tid];
    float n0 = static_cast<float>(static_cast<int8_t>(spk & 0xff));
    float n1 = static_cast<float>(static_cast<int8_t>((spk >> 8) & 0xff));
    float n2 = static_cast<float>(static_cast<int8_t>((spk >> 16) & 0xff));

    float x0 = (r_f32[j * 3 + 0] - r_f32[i * 3 + 0] + H_f32[0] * n0 + H_f32[1] * n1 + H_f32[2] * n2) * inv_rc1;
    float x1 = (r_f32[j * 3 + 1] - r_f32[i * 3 + 1] + H_f32[3] * n0 + H_f32[4] * n1 + H_f32[5] * n2) * inv_rc1;
    float x2 = (r_f32[j * 3 + 2] - r_f32[i * 3 + 2] + H_f32[6] * n0 + H_f32[7] * n1 + H_f32[8] * n2) * inv_rc1;
    float s = x0 * x0 + x1 * x1 + x2 * x2;
    reinterpret_cast<float4 *>(x_s_all)[tid] = make_float4(x0, x1, x2, s);
}

// ============================================================================
// k2: Hop-1 pooling + Block-1 SiLU MLP (1 thread/atom, 64 thr/blk -> 79 blks/48 SMs)
// ============================================================================
__global__ void __launch_bounds__(64, 6) k2_cm2_hop1_atom(
    int N, int S,
    const int *__restrict__ z,
    const int *__restrict__ atom_off,
    const int *__restrict__ dst_packed,
    const float *__restrict__ alpha1,
    const float *__restrict__ d1,
    const float *__restrict__ core_c,
    const float *__restrict__ W1_in,
    const float *__restrict__ b1_in,
    const float *__restrict__ W1_out,
    const float *__restrict__ b1_out,
    const float *__restrict__ x_s_all,
    float *__restrict__ M_all,
    float *__restrict__ H_all,
    float *__restrict__ z1_all,
    float *__restrict__ E_out) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    float e_core = 0.0f;

    if (atom < N) {
        int center = z[atom];
        int eb = atom_off[atom], ee = atom_off[atom + 1];

        float m_ch[12] = {0};
        float v0x = 0, v0y = 0, v0z = 0, v1x = 0, v1y = 0, v1z = 0;
        float q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0;

        for (int e = eb; e < ee; ++e) {
            float4 xs = reinterpret_cast<const float4 *>(x_s_all)[e];
            int sp = dst_packed[e] >> 28;
            float s = xs.w;
            if (s < 1.0f) {
                float uc = 1.0f - s;
                e_core += core_c[center * S + sp] * uc * uc * uc;
            }
            const float *al = alpha1 + (center * S + sp) * 4;
            const float *da = d1 + (center * S + sp) * 4;
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                float diff = al[a] - s;
                if (diff > 0.0f) {
                    float fa = da[a] * diff * diff * diff;
                    m_ch[sp * 4 + a] += fa;
                    if ((a & 1) == 0) { v0x += fa*xs.x; v0y += fa*xs.y; v0z += fa*xs.z; }
                    else              { v1x += fa*xs.x; v1y += fa*xs.y; v1z += fa*xs.z; }
                    if (a < 2) {
                        q0 += fa*xs.x*xs.x; q1 += fa*xs.x*xs.y; q2 += fa*xs.x*xs.z;
                        q3 += fa*xs.y*xs.y; q4 += fa*xs.y*xs.z; q5 += fa*xs.z*xs.z;
                    }
                }
            }
        }

        float *Ma = M_all + atom * 24;
        #pragma unroll
        for (int c = 0; c < 12; ++c) Ma[c] = m_ch[c];
        Ma[12] = v0x; Ma[13] = v0y; Ma[14] = v0z;
        Ma[15] = v1x; Ma[16] = v1y; Ma[17] = v1z;
        Ma[18] = q0; Ma[19] = q1; Ma[20] = q2; Ma[21] = q3; Ma[22] = q4; Ma[23] = q5;

        float inv[16];
        #pragma unroll
        for (int c = 0; c < 12; ++c) inv[c] = m_ch[c];
        inv[12] = v0x*v0x + v0y*v0y + v0z*v0z;
        inv[13] = v1x*v1x + v1y*v1y + v1z*v1z;
        inv[14] = q0*q0 + q3*q3 + q5*q5 + 2.0f*(q1*q1 + q2*q2 + q4*q4);
        inv[15] = v0x*(q0*v0x + q1*v0y + q2*v0z)
                + v0y*(q1*v0x + q3*v0y + q4*v0z)
                + v0z*(q2*v0x + q4*v0y + q5*v0z);

        const float *W1i = W1_in + center * 32 * 16;
        const float *b1i = b1_in + center * 32;
        const float *W1o = W1_out + center * 8 * 32;
        const float *b1o = b1_out + center * 8;

        float out8[8];
        #pragma unroll
        for (int o = 0; o < 8; ++o) out8[o] = b1o[o];

        float *z1_out = z1_all + atom * 32;
        for (int h = 0; h < 32; ++h) {
            float sum = b1i[h];
            const float *wh = W1i + h * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) sum += wh[k] * inv[k];
            z1_out[h] = sum;
            float act = silu(sum);
            #pragma unroll
            for (int o = 0; o < 8; ++o) out8[o] += W1o[o * 32 + h] * act;
        }

        float *Ha = H_all + atom * 12;
        #pragma unroll
        for (int c = 0; c < 6; ++c) Ha[c] = out8[c];
        Ha[6] = out8[6]*v0x; Ha[7] = out8[6]*v0y; Ha[8]  = out8[6]*v0z;
        Ha[9] = out8[7]*v1x; Ha[10] = out8[7]*v1y; Ha[11] = out8[7]*v1z;
    }

    // Block-level reduction into E_out (only 1 atomicAdd per 64 atoms!)
    __shared__ float s_e[2];
    e_core = warp_sum(e_core);
    if ((threadIdx.x & 31) == 0) s_e[threadIdx.x >> 5] = e_core;
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(E_out, s_e[0] + s_e[1]);
}

// ============================================================================
// k3: Hop-2 relay + Readout MLP fwd & bwd (1 thread/atom, 64 thr/blk)
// ============================================================================
__global__ void __launch_bounds__(64, 6) k3_cm2_hop2_readout(
    int N,
    const int *__restrict__ z,
    const int *__restrict__ atom_off,
    const int *__restrict__ deg_inner,
    const int *__restrict__ dst_packed,
    const float *__restrict__ alpha2,
    const float *__restrict__ d2,
    const float *__restrict__ W2_00,
    const float *__restrict__ W2_01,
    const float *__restrict__ W2_10,
    const float *__restrict__ W2_11,
    const float *__restrict__ Wr_in,
    const float *__restrict__ br_in,
    const float *__restrict__ Wr_out,
    const float *__restrict__ br_out,
    const float *__restrict__ x_s_all,
    const float *__restrict__ H_all,
    float *__restrict__ dH_all,
    float *__restrict__ dHop2_all,
    float *__restrict__ E_out) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    float e_atom = 0.0f;

    if (atom < N) {
        int center = z[atom];
        int eb = atom_off[atom];
        int ee = eb + deg_inner[atom];

        float a2_0 = alpha2[0], a2_1 = alpha2[1], d2_0 = d2[0], d2_1 = d2[1];
        const float *w00 = W2_00 + center * 36;
        const float *w01 = W2_01 + center * 12;
        const float *w10 = W2_10 + center * 12;
        const float *w11 = W2_11 + center * 4;

        float m2[12] = {0};
        float v20[6] = {0};

        for (int e = eb; e < ee; ++e) {
            float4 xs = reinterpret_cast<const float4 *>(x_s_all)[e];
            float s = xs.w;
            float diff0 = a2_0 - s, diff1 = a2_1 - s;
            if (diff0 <= 0.0f && diff1 <= 0.0f) continue;
            float psi0 = (diff0 > 0.0f) ? (d2_0 * diff0 * diff0 * diff0) : 0.0f;
            float psi1 = (diff1 > 0.0f) ? (d2_1 * diff1 * diff1 * diff1) : 0.0f;

            int j = dst_packed[e] & 0x0fffffff;
            const float *Hj = H_all + j * 12;
            float dot0 = Hj[6]*xs.x + Hj[7]*xs.y + Hj[8]*xs.z;
            float dot1 = Hj[9]*xs.x + Hj[10]*xs.y + Hj[11]*xs.z;

            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float sm = w01[c*2+0]*dot0 + w01[c*2+1]*dot1;
                #pragma unroll
                for (int k = 0; k < 6; ++k) sm += w00[c*6+k] * Hj[k];
                m2[c] += psi0 * sm;
                m2[6 + c] += psi1 * sm;
            }
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float sc = 0.0f;
                #pragma unroll
                for (int k = 0; k < 6; ++k) sc += w10[c*6+k] * Hj[k];
                v20[c*3+0] += psi0 * (sc*xs.x + w11[c*2+0]*Hj[6] + w11[c*2+1]*Hj[9]);
                v20[c*3+1] += psi0 * (sc*xs.y + w11[c*2+0]*Hj[7] + w11[c*2+1]*Hj[10]);
                v20[c*3+2] += psi0 * (sc*xs.z + w11[c*2+0]*Hj[8] + w11[c*2+1]*Hj[11]);
            }
        }

        const float *Hi = H_all + atom * 12;
        float rin[20];
        #pragma unroll
        for (int c = 0; c < 6; ++c) rin[c] = Hi[c];
        #pragma unroll
        for (int c = 0; c < 12; ++c) rin[6 + c] = m2[c];
        rin[18] = Hi[6]*v20[0] + Hi[7]*v20[1] + Hi[8]*v20[2];
        rin[19] = Hi[9]*v20[3] + Hi[10]*v20[4] + Hi[11]*v20[5];

        const float *Wri = Wr_in + center * 32 * 20;
        const float *bri = br_in + center * 32;
        const float *Wro = Wr_out + center * 32;

        // Fused forward + backward of Readout MLP (no zr[32] array!)
        e_atom = br_out[center];
        float drin[20] = {0};
        for (int h = 0; h < 32; ++h) {
            float sum = bri[h];
            const float *wh = Wri + h * 20;
            #pragma unroll
            for (int k = 0; k < 20; ++k) sum += wh[k] * rin[k];
            float sig = 1.0f / (1.0f + __expf(-sum));
            e_atom += Wro[h] * (sum * sig);
            float dz = Wro[h] * sig * (1.0f + sum * (1.0f - sig));
            #pragma unroll
            for (int k = 0; k < 20; ++k) drin[k] += dz * wh[k];
        }

        float *dHi = dH_all + atom * 12;
        #pragma unroll
        for (int c = 0; c < 6; ++c) dHi[c] = drin[c];
        dHi[6] = drin[18]*v20[0]; dHi[7] = drin[18]*v20[1]; dHi[8]  = drin[18]*v20[2];
        dHi[9] = drin[19]*v20[3]; dHi[10] = drin[19]*v20[4]; dHi[11] = drin[19]*v20[5];

        float *dh2 = dHop2_all + atom * 24;
        #pragma unroll
        for (int c = 0; c < 12; ++c) dh2[c] = drin[6 + c];
        dh2[12] = drin[18]*Hi[6]; dh2[13] = drin[18]*Hi[7]; dh2[14] = drin[18]*Hi[8];
        dh2[15] = drin[19]*Hi[9]; dh2[16] = drin[19]*Hi[10]; dh2[17] = drin[19]*Hi[11];
    }

    __shared__ float s_e[2];
    e_atom = warp_sum(e_atom);
    if ((threadIdx.x & 31) == 0) s_e[threadIdx.x >> 5] = e_atom;
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(E_out, s_e[0] + s_e[1]);
}

// ============================================================================
// k4: Atomic-free Hop-2 dH_j gather + Block-1 MLP backward (runs BEFORE edge bwd!)
// ============================================================================
__global__ void __launch_bounds__(64, 6) k4_cm2_bwd_hop1_atom(
    int N,
    const int *__restrict__ z,
    const int *__restrict__ src,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const float *__restrict__ alpha2,
    const float *__restrict__ d2,
    const float *__restrict__ W2_00,
    const float *__restrict__ W2_01,
    const float *__restrict__ W2_10,
    const float *__restrict__ W2_11,
    const float *__restrict__ W1_in,
    const float *__restrict__ W1_out,
    const float *__restrict__ x_s_all,
    const float *__restrict__ M_all,
    const float *__restrict__ z1_all,
    const float *__restrict__ dH_all,
    const float *__restrict__ dHop2_all,
    float *__restrict__ D_all) {

    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= N) return;

    float dHa[12];
    const float *dH_skip = dH_all + atom * 12;
    #pragma unroll
    for (int c = 0; c < 12; ++c) dHa[c] = dH_skip[c];

    int ib = in_off[atom], ie = in_off[atom + 1];
    float a2_0 = alpha2[0], a2_1 = alpha2[1], d2_0 = d2[0], d2_1 = d2[1];
    for (int idx = ib; idx < ie; ++idx) {
        int e = in_edge_idx[idx];
        float4 xs = reinterpret_cast<const float4 *>(x_s_all)[e];
        float diff0 = a2_0 - xs.w, diff1 = a2_1 - xs.w;
        if (diff0 <= 0.0f && diff1 <= 0.0f) continue;
        float psi0 = (diff0 > 0.0f) ? (d2_0 * diff0 * diff0 * diff0) : 0.0f;
        float psi1 = (diff1 > 0.0f) ? (d2_1 * diff1 * diff1 * diff1) : 0.0f;
        int i = src[e];
        int ci = z[i];
        const float *dh2 = dHop2_all + i * 24;
        const float *w00 = W2_00 + ci * 36;
        const float *w01 = W2_01 + ci * 12;
        const float *w10 = W2_10 + ci * 12;
        const float *w11 = W2_11 + ci * 4;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            float dsm = dh2[c]*psi0 + dh2[6+c]*psi1;
            #pragma unroll
            for (int k = 0; k < 6; ++k) dHa[k] += dsm * w00[c*6+k];
            float ddot0 = dsm * w01[c*2+0], ddot1 = dsm * w01[c*2+1];
            dHa[6] += ddot0*xs.x; dHa[7] += ddot0*xs.y; dHa[8] += ddot0*xs.z;
            dHa[9] += ddot1*xs.x; dHa[10] += ddot1*xs.y; dHa[11] += ddot1*xs.z;
        }
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float pdvx = psi0*dh2[12+c*3+0], pdvy = psi0*dh2[12+c*3+1], pdvz = psi0*dh2[12+c*3+2];
            float dsc = pdvx*xs.x + pdvy*xs.y + pdvz*xs.z;
            #pragma unroll
            for (int k = 0; k < 6; ++k) dHa[k] += dsc * w10[c*6+k];
            dHa[6] += w11[c*2+0]*pdvx; dHa[7] += w11[c*2+0]*pdvy; dHa[8] += w11[c*2+0]*pdvz;
            dHa[9] += w11[c*2+1]*pdvx; dHa[10] += w11[c*2+1]*pdvy; dHa[11] += w11[c*2+1]*pdvz;
        }
    }

    int center = z[atom];
    const float *Ma = M_all + atom * 24;
    const float *z1 = z1_all + atom * 32;
    const float *W1i = W1_in + center * 32 * 16;
    const float *W1o = W1_out + center * 8 * 32;

    float v0[3] = {Ma[12], Ma[13], Ma[14]};
    float v1[3] = {Ma[15], Ma[16], Ma[17]};
    float q[6] = {Ma[18], Ma[19], Ma[20], Ma[21], Ma[22], Ma[23]};

    float dout8[8];
    #pragma unroll
    for (int c = 0; c < 6; ++c) dout8[c] = dHa[c];
    dout8[6] = dHa[6]*v0[0] + dHa[7]*v0[1] + dHa[8]*v0[2];
    dout8[7] = dHa[9]*v1[0] + dHa[10]*v1[1] + dHa[11]*v1[2];

    float gate6 = 0.0f, gate7 = 0.0f;
    float dinv[16] = {0};
    for (int h = 0; h < 32; ++h) {
        float zh = z1[h];
        float sig = 1.0f / (1.0f + __expf(-zh));
        float act = zh * sig;
        gate6 += W1o[6 * 32 + h] * act;
        gate7 += W1o[7 * 32 + h] * act;
        float dact = 0.0f;
        #pragma unroll
        for (int o = 0; o < 8; ++o) dact += dout8[o] * W1o[o * 32 + h];
        float dz = dact * sig * (1.0f + zh * (1.0f - sig));
        const float *wh = W1i + h * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) dinv[k] += dz * wh[k];
    }

    float *Da = D_all + atom * 24;
    #pragma unroll
    for (int c = 0; c < 12; ++c) Da[c] = dinv[c];

    float qv0 = q[0]*v0[0] + q[1]*v0[1] + q[2]*v0[2];
    float qv1 = q[1]*v0[0] + q[3]*v0[1] + q[4]*v0[2];
    float qv2 = q[2]*v0[0] + q[4]*v0[1] + q[5]*v0[2];

    Da[12] = gate6*dHa[6] + 2.0f*dinv[12]*v0[0] + 2.0f*dinv[15]*qv0;
    Da[13] = gate6*dHa[7] + 2.0f*dinv[12]*v0[1] + 2.0f*dinv[15]*qv1;
    Da[14] = gate6*dHa[8] + 2.0f*dinv[12]*v0[2] + 2.0f*dinv[15]*qv2;
    Da[15] = gate7*dHa[9] + 2.0f*dinv[13]*v1[0];
    Da[16] = gate7*dHa[10] + 2.0f*dinv[13]*v1[1];
    Da[17] = gate7*dHa[11] + 2.0f*dinv[13]*v1[2];

    Da[18] = 2.0f*dinv[14]*q[0] + dinv[15]*v0[0]*v0[0];
    Da[19] = 4.0f*dinv[14]*q[1] + 2.0f*dinv[15]*v0[0]*v0[1];
    Da[20] = 4.0f*dinv[14]*q[2] + 2.0f*dinv[15]*v0[0]*v0[2];
    Da[21] = 2.0f*dinv[14]*q[3] + dinv[15]*v0[1]*v0[1];
    Da[22] = 4.0f*dinv[14]*q[4] + 2.0f*dinv[15]*v0[1]*v0[2];
    Da[23] = 2.0f*dinv[14]*q[5] + dinv[15]*v0[2]*v0[2];
}

// ============================================================================
// k5: FUSED Hop-1 + Hop-2 edge backward (1 thread/edge, writes g_all_f4 ONCE!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k5_cm2_bwd_all_edges(
    int E, int S,
    const int *__restrict__ z,
    const int *__restrict__ src,
    const int *__restrict__ dst_packed,
    const float *__restrict__ alpha1,
    const float *__restrict__ d1,
    const float *__restrict__ core_c,
    const float *__restrict__ alpha2,
    const float *__restrict__ d2,
    const float *__restrict__ W2_00,
    const float *__restrict__ W2_01,
    const float *__restrict__ W2_10,
    const float *__restrict__ W2_11,
    const float *__restrict__ x_s_all,
    const float *__restrict__ H_all,
    const float *__restrict__ dHop2_all,
    const float *__restrict__ D_all,
    float *__restrict__ g_all_f4) {

    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    float4 xs = reinterpret_cast<const float4 *>(x_s_all)[e];
    float s = xs.w;
    int i = src[e];
    int dp = dst_packed[e];
    int j = dp & 0x0fffffff;
    int sp = dp >> 28;
    int center = z[i];

    float dE_ds = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;

    // 1. Hop-1 + pair core
    if (s < 1.0f) {
        float uc = 1.0f - s;
        dE_ds += -3.0f * core_c[center * S + sp] * uc * uc;
    }
    const float *al = alpha1 + (center * S + sp) * 4;
    const float *da = d1 + (center * S + sp) * 4;
    const float *Da = D_all + i * 24;

    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        float diff = al[a] - s;
        if (diff > 0.0f) {
            float fa = da[a] * diff * diff * diff;
            float dfa = -3.0f * da[a] * diff * diff;
            int vg = a & 1;
            float dv0 = Da[12 + vg*3 + 0], dv1 = Da[12 + vg*3 + 1], dv2 = Da[12 + vg*3 + 2];
            float vdot = dv0*xs.x + dv1*xs.y + dv2*xs.z;
            float qdot = 0.0f;
            if (a < 2) {
                qdot = Da[18]*xs.x*xs.x + Da[19]*xs.x*xs.y + Da[20]*xs.x*xs.z
                     + Da[21]*xs.y*xs.y + Da[22]*xs.y*xs.z + Da[23]*xs.z*xs.z;
                gx += fa * (2.0f*Da[18]*xs.x + Da[19]*xs.y + Da[20]*xs.z);
                gy += fa * (Da[19]*xs.x + 2.0f*Da[21]*xs.y + Da[22]*xs.z);
                gz += fa * (Da[20]*xs.x + Da[22]*xs.y + 2.0f*Da[23]*xs.z);
            }
            dE_ds += dfa * (Da[sp*4 + a] + vdot + qdot);
            gx += fa * dv0; gy += fa * dv1; gz += fa * dv2;
        }
    }

    // 2. Hop-2 (only if inside rc2!)
    float diff0 = alpha2[0] - s, diff1 = alpha2[1] - s;
    if (diff0 > 0.0f || diff1 > 0.0f) {
        float psi0 = (diff0 > 0.0f) ? (d2[0] * diff0 * diff0 * diff0) : 0.0f;
        float psi1 = (diff1 > 0.0f) ? (d2[1] * diff1 * diff1 * diff1) : 0.0f;
        float dpsi0 = (diff0 > 0.0f) ? (-3.0f * d2[0] * diff0 * diff0) : 0.0f;
        float dpsi1 = (diff1 > 0.0f) ? (-3.0f * d2[1] * diff1 * diff1) : 0.0f;

        const float *Hj = H_all + j * 12;
        const float *dh2 = dHop2_all + i * 24;
        const float *w00 = W2_00 + center * 36;
        const float *w01 = W2_01 + center * 12;
        const float *w10 = W2_10 + center * 12;
        const float *w11 = W2_11 + center * 4;

        float dot0 = Hj[6]*xs.x + Hj[7]*xs.y + Hj[8]*xs.z;
        float dot1 = Hj[9]*xs.x + Hj[10]*xs.y + Hj[11]*xs.z;

        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            float sm = w01[c*2+0]*dot0 + w01[c*2+1]*dot1;
            #pragma unroll
            for (int k = 0; k < 6; ++k) sm += w00[c*6+k] * Hj[k];
            float dsm = dh2[c]*psi0 + dh2[6+c]*psi1;
            dE_ds += (dh2[c]*dpsi0 + dh2[6+c]*dpsi1) * sm;
            float ddot0 = dsm * w01[c*2+0], ddot1 = dsm * w01[c*2+1];
            gx += ddot0*Hj[6] + ddot1*Hj[9];
            gy += ddot0*Hj[7] + ddot1*Hj[10];
            gz += ddot0*Hj[8] + ddot1*Hj[11];
        }
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float sc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) sc += w10[c*6+k] * Hj[k];
            float vx = sc*xs.x + w11[c*2+0]*Hj[6] + w11[c*2+1]*Hj[9];
            float vy = sc*xs.y + w11[c*2+0]*Hj[7] + w11[c*2+1]*Hj[10];
            float vz = sc*xs.z + w11[c*2+0]*Hj[8] + w11[c*2+1]*Hj[11];
            float dvx = dh2[12 + c*3 + 0], dvy = dh2[12 + c*3 + 1], dvz = dh2[12 + c*3 + 2];
            dE_ds += dpsi0 * (dvx*vx + dvy*vy + dvz*vz);
            gx += psi0*dvx*sc; gy += psi0*dvy*sc; gz += psi0*dvz*sc;
        }
    }

    float g0 = gx + 2.0f * dE_ds * xs.x;
    float g1 = gy + 2.0f * dE_ds * xs.y;
    float g2 = gz + 2.0f * dE_ds * xs.z;
    reinterpret_cast<float4 *>(g_all_f4)[e] = make_float4(g0, g1, g2, 0.0f);
}

// ============================================================================
// k6: Atomic-free force + warp-reduced virial assembly (1 thread/atom)
// ============================================================================
__global__ void k6_cm2_assemble(
    int N, float inv_rc1,
    const int *__restrict__ atom_off,
    const int *__restrict__ in_off,
    const int *__restrict__ in_edge_idx,
    const float *__restrict__ x_s_all,
    const float *__restrict__ g_all_f4,
    float *__restrict__ F_out,
    float *__restrict__ virial_out) {
    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    float v[9] = {0};
    if (atom < N) {
        int ob = atom_off[atom], oe = atom_off[atom + 1];
        int ib = in_off[atom], ie = in_off[atom + 1];
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        for (int e = ob; e < oe; ++e) {
            float4 xs = reinterpret_cast<const float4 *>(x_s_all)[e];
            float4 g = reinterpret_cast<const float4 *>(g_all_f4)[e];
            fx += g.x; fy += g.y; fz += g.z;
            v[0] -= g.x*xs.x; v[1] -= g.x*xs.y; v[2] -= g.x*xs.z;
            v[3] -= g.y*xs.x; v[4] -= g.y*xs.y; v[5] -= g.y*xs.z;
            v[6] -= g.z*xs.x; v[7] -= g.z*xs.y; v[8] -= g.z*xs.z;
        }
        for (int idx = ib; idx < ie; ++idx) {
            float4 g = reinterpret_cast<const float4 *>(g_all_f4)[in_edge_idx[idx]];
            fx -= g.x; fy -= g.y; fz -= g.z;
        }
        F_out[atom * 3 + 0] = fx * inv_rc1;
        F_out[atom * 3 + 1] = fy * inv_rc1;
        F_out[atom * 3 + 2] = fz * inv_rc1;
    }
    #pragma unroll
    for (int m = 0; m < 9; ++m) v[m] = warp_sum(v[m]);
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int m = 0; m < 9; ++m) atomicAdd(&virial_out[m], v[m]);
    }
}

void launch_cm2_fast(
    const ParamsCM2 &p, const GraphCM2 &g,
    const float *r_f32, const float *H_f32, const int *z,
    WorkspaceCM2 &ws, cudaStream_t stream) {
    int N = g.N, E = g.E;
    if (E > 0) {
        k1_cm2_fwd_geom<<<(E + 255) / 256, 256, 0, stream>>>(
            E, p.inv_rc1, r_f32, H_f32, g.src, g.dst_packed, g.shift_packed,
            ws.x_s_all, ws.E_out, ws.virial_out);
    }
    k2_cm2_hop1_atom<<<(N + 63) / 64, 64, 0, stream>>>(
        N, g.S, z, g.atom_off, g.dst_packed, p.alpha1, p.d1, p.core_c,
        p.W1_in, p.b1_in, p.W1_out, p.b1_out, ws.x_s_all,
        ws.M_all, ws.H_all, ws.z1_all, ws.E_out);
    k3_cm2_hop2_readout<<<(N + 63) / 64, 64, 0, stream>>>(
        N, z, g.atom_off, g.deg_inner, g.dst_packed, p.alpha2, p.d2,
        p.W2_00, p.W2_01, p.W2_10, p.W2_11, p.Wr_in, p.br_in, p.Wr_out, p.br_out,
        ws.x_s_all, ws.H_all, ws.dH_all, ws.dHop2_all, ws.E_out);
    k4_cm2_bwd_hop1_atom<<<(N + 63) / 64, 64, 0, stream>>>(
        N, z, g.src, g.in_off, g.in_edge_idx, p.alpha2, p.d2,
        p.W2_00, p.W2_01, p.W2_10, p.W2_11, p.W1_in, p.W1_out,
        ws.x_s_all, ws.M_all, ws.z1_all, ws.dH_all, ws.dHop2_all, ws.D_sym10_all);
    if (E > 0) {
        k5_cm2_bwd_all_edges<<<(E + 255) / 256, 256, 0, stream>>>(
            E, g.S, z, g.src, g.dst_packed, p.alpha1, p.d1, p.core_c,
            p.alpha2, p.d2, p.W2_00, p.W2_01, p.W2_10, p.W2_11,
            ws.x_s_all, ws.H_all, ws.dHop2_all, ws.D_sym10_all, ws.g_hop2_all);
    }
    k6_cm2_assemble<<<(N + 127) / 128, 128, 0, stream>>>(
        N, p.inv_rc1, g.atom_off, g.in_off, g.in_edge_idx,
        ws.x_s_all, ws.g_hop2_all, ws.F_out, ws.virial_out);
}

} // namespace cm2
