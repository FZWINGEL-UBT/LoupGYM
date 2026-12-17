#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace cm2 {

constexpr int S_MAX = 3;
constexpr int K1 = 4;            // 4 shifted-cubic radial knots per species in Hop 1
constexpr int C1_TOT = S_MAX * K1; // 12 Hop-1 channels
constexpr int H_DIM = 32;        // MLP hidden width
constexpr int C0_STATE = 6;      // Hop-2 scalar state dim
constexpr int C1_STATE = 2;      // Hop-2 vector state dim (2 x 3 = 6 floats)
constexpr int STATE_DIM = C0_STATE + C1_STATE * 3; // 12 floats
constexpr int K2 = 2;            // 2 shifted-cubic radial knots in Hop 2
constexpr int HOP2_OUT = K2 * (C0_STATE + C1_STATE * 3); // 24 floats

// 64-bit packed 3x21-bit signed integer force encoding (scale = 2^14 ~ 16384 -> +/- 64 eV/A, 6e-5 eV/A LSB)
// Exact zero net integer force: adding +p to src and -p to dst cancels bit-for-bit!
constexpr float FORCE_PACK_SCALE = 16384.0f;
constexpr float FORCE_UNPACK_SCALE = 1.0f / 16384.0f;

__device__ __forceinline__ uint64_t pack_force_3x21(float fx, float fy, float fz) {
    int64_t ix = static_cast<int64_t>(__float2ll_rn(fx * FORCE_PACK_SCALE));
    int64_t iy = static_cast<int64_t>(__float2ll_rn(fy * FORCE_PACK_SCALE));
    int64_t iz = static_cast<int64_t>(__float2ll_rn(fz * FORCE_PACK_SCALE));
    uint64_t ux = static_cast<uint64_t>(ix) & 0x1fffffULL;
    uint64_t uy = static_cast<uint64_t>(iy) & 0x1fffffULL;
    uint64_t uz = static_cast<uint64_t>(iz) & 0x1fffffULL;
    return ux | (uy << 21) | (uz << 42);
}

__device__ __forceinline__ void unpack_force_3x21(uint64_t p, float &fx, float &fy, float &fz) {
    auto sext21 = [](uint64_t u) -> int64_t {
        u &= 0x1fffffULL;
        return (u & 0x100000ULL) ? static_cast<int64_t>(u | ~0x1fffffULL) : static_cast<int64_t>(u);
    };
    fx = static_cast<float>(sext21(p)) * FORCE_UNPACK_SCALE;
    fy = static_cast<float>(sext21(p >> 21)) * FORCE_UNPACK_SCALE;
    fz = static_cast<float>(sext21(p >> 42)) * FORCE_UNPACK_SCALE;
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_grad(float x) {
    float sig = 1.0f / (1.0f + __expf(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

struct GraphCM2 {
    int N, S, E;
    const int *src;          // [E]
    const int *dst_packed;   // [E]: (sp << 28) | dst
    const int *shift_packed; // [E]: 3x int8 packed into int32
    const int *atom_off;     // [N + 1] (sorted: inner Hop-2 edges first!)
    const int *deg_inner;    // [N] number of Hop-2 edges (r < rc2 + skin) at start of atom_off[i]
    const int *in_off;       // [N + 1]
    const int *in_edge_idx;  // [E]
};

struct ParamsCM2 {
    int S;
    float rc1, inv_rc1;
    float rc2, inv_rc2;
    // Hop-1 shifted-cubic knots: alpha1[S, S, 4], d1[S, S, 4], core_c[S, S]
    const float *alpha1;     // [S * S * 4]
    const float *d1;         // [S * S * 4]
    const float *core_c;     // [S * S]
    // Hop-2 knots: alpha2[2], d2[2]
    const float *alpha2;     // [2]
    const float *d2;         // [2]
    // Atom Mixing Block 1 (per species): inv_dim = 16 -> H=32 -> out = 12 (h0[6], h1_g[2] + skip)
    const float *W1_in;      // [S, 32, 16]
    const float *b1_in;      // [S, 32]
    const float *W1_out;     // [S, 8, 32]  (6 scalar h0 + 2 vector gates for h1)
    const float *b1_out;     // [S, 8]
    // Hop-2 relay weights (per center species): W00[6,6], W01[6,2], W10[2,6], W11[2,2]
    const float *W2_00;      // [S, 36]
    const float *W2_01;      // [S, 12]
    const float *W2_10;      // [S, 12]
    const float *W2_11;      // [S, 4]
    // Readout MLP (per species): in_dim = 20 (h0[6], m2[12], cross_dot[2]) -> H=32 -> 1
    const float *Wr_in;      // [S, 32, 20]
    const float *br_in;      // [S, 32]
    const float *Wr_out;     // [S, 32]
    const float *br_out;     // [S]
};

struct WorkspaceCM2 {
    float *x_s_all;          // [E * 4] (x0, x1, x2, s)
    float *M_all;            // [N * 12 * 10]
    float *H_all;            // [N * 12] (h0[6], h1[2, 3])
    float *z1_all;           // [N * 32] (pre-SiLU hidden of Block 1)
    float *dH_all;           // [N * 12] (grad wrt H_all)
    float *dHop2_all;        // [N * 24] (grad wrt m2[12], v2[2,2,3])
    float *D_sym10_all;      // [N * 12 * 10]
    float *g_hop2_all;       // [E * 4] (only written for inner edges, or fused)
    uint64_t *F_packed;      // [N] (3x21-bit packed integer forces)
    float *F_out;            // [N * 3]
    float *E_out;            // [1]
    float *virial_out;       // [9]
};

void launch_cm2_fast(
    const ParamsCM2 &p, const GraphCM2 &g,
    const float *r_f32, const float *H_f32, const int *z,
    WorkspaceCM2 &ws, cudaStream_t stream = 0);

} // namespace cm2
