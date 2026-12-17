// Pure C++/CUDA native trainer for Loup-CM2 (Asymmetric 2-Hop Cartesian-Moment GNN)
// Zero PyTorch. Exact conservative F = -dE/dr, exact virial Xi = -sum_e g_e x_e^T,
// and exact analytic parameter gradients via templated Dual-number forward-over-reverse.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace {

// ---------------------------------------------------------------------------
// Dual number arithmetic for exact forward-over-reverse (JVP of VJP)
// ---------------------------------------------------------------------------
struct Dual {
    double v, d;
    __host__ __device__ __forceinline__ Dual() : v(0.0), d(0.0) {}
    __host__ __device__ __forceinline__ Dual(double val) : v(val), d(0.0) {}
    __host__ __device__ __forceinline__ Dual(double val, double der) : v(val), d(der) {}
};

__device__ __forceinline__ Dual operator+(const Dual& a, const Dual& b) { return {a.v + b.v, a.d + b.d}; }
__device__ __forceinline__ Dual operator-(const Dual& a, const Dual& b) { return {a.v - b.v, a.d - b.d}; }
__device__ __forceinline__ Dual operator-(const Dual& a) { return {-a.v, -a.d}; }
__device__ __forceinline__ Dual operator*(const Dual& a, const Dual& b) { return {a.v * b.v, a.v * b.d + a.d * b.v}; }
__device__ __forceinline__ Dual operator*(double a, const Dual& b) { return {a * b.v, a * b.d}; }
__device__ __forceinline__ Dual operator*(const Dual& a, double b) { return {a.v * b, a.d * b}; }
__device__ __forceinline__ Dual operator/(const Dual& a, const Dual& b) {
    double inv = 1.0 / b.v;
    return {a.v * inv, (a.d * b.v - a.v * b.d) * inv * inv};
}
__device__ __forceinline__ Dual& operator+=(Dual& a, const Dual& b) { a.v += b.v; a.d += b.d; return a; }
__device__ __forceinline__ Dual& operator-=(Dual& a, const Dual& b) { a.v -= b.v; a.d -= b.d; return a; }

__device__ __forceinline__ double val_of(double x) { return x; }
__device__ __forceinline__ double val_of(const Dual& x) { return x.v; }

__device__ __forceinline__ double sqrt_T(double x) { return sqrt(x); }
__device__ __forceinline__ Dual sqrt_T(const Dual& x) {
    double s = sqrt(x.v);
    return {s, (s > 0.0) ? (0.5 * x.d / s) : 0.0};
}

__device__ __forceinline__ double exp_T(double x) { return exp(x); }
__device__ __forceinline__ Dual exp_T(const Dual& x) {
    double e = exp(x.v);
    return {e, e * x.d};
}

template <typename T>
__device__ __forceinline__ T silu_T(T x) {
    T e = exp_T(-x);
    return x / (T(1.0) + e);
}

template <typename T>
__device__ __forceinline__ T silu_grad_T(T x) {
    T e = exp_T(-x);
    T s = T(1.0) / (T(1.0) + e);
    return s * (T(1.0) + x * (T(1.0) - s));
}

__device__ __forceinline__ void atomicAdd_T(double* addr, double val) {
    atomicAdd(addr, val);
}
__device__ __forceinline__ void atomicAdd_T(Dual* addr, const Dual& val) {
    atomicAdd(&addr->v, val.v);
    atomicAdd(&addr->d, val.d);
}

__device__ __forceinline__ void acc_param_grad(double* addr, double aE, double g) {
    atomicAdd(addr, aE * g);
}
__device__ __forceinline__ void acc_param_grad(double* addr, double aE, const Dual& g) {
    atomicAdd(addr, aE * g.v + g.d);
}

// ---------------------------------------------------------------------------
// Architecture constants (max bounds for stack arrays)
// ---------------------------------------------------------------------------
static constexpr int MAX_S = 3;
static constexpr int K1 = 4;
static constexpr int MAX_A = MAX_S * K1;       // 12
static constexpr int MAX_D1 = 5 * MAX_A;       // 60
static constexpr int MAX_K2 = 4;
static constexpr int MAX_C0 = 8;
static constexpr int MAX_C1 = 4;
static constexpr int MAX_M2 = MAX_K2 * (MAX_C0 + MAX_C1); // 48
static constexpr int MAX_H = 64;
static constexpr int MAX_D2 = MAX_M2 * 2 + MAX_C1 * MAX_M2; // 288

// Flat parameter layout helper (per species c in 0..S-1):
// 1. W1_1:  [S, H, D1]
// 2. b1_1:  [S, H]
// 3. W1_h0: [S, C0, H]
// 4. b1_h0: [S, C0]
// 5. W1_g1: [S, C1, H]
// 6. b1_g1: [S, C1]
// 7. Wv:    [S, C1, A]
// 8. WQv:   [S, C1, A]
// 9. W2_1:  [S, H, H + D2]
// 10. b2_1: [S, H]
// 11. w2_2: [S, H]
// 12. c_pair: [S, A]   (analytic linear pair core on Hop-1 radial basis)
// 13. E0:   [S]
struct CM2Offsets {
    int S, A, D1, K2, C0, C1, M2, D2, H, D2_in;
    int off_W1_1, off_b1_1, off_W1_h0, off_b1_h0, off_W1_g1, off_b1_g1;
    int off_Wv, off_WQv, off_W2_1, off_b2_1, off_w2_2, off_cpair, off_E0;
    int total_params;
};

__host__ __device__ CM2Offsets make_offsets(int S, int K2, int C0, int C1, int H) {
    CM2Offsets o;
    o.S = S;
    o.A = S * K1;
    o.D1 = 5 * o.A;
    o.K2 = K2;
    o.C0 = C0;
    o.C1 = C1;
    o.M2 = K2 * (C0 + C1);
    o.D2 = o.M2 * 2 + C1 * o.M2;
    o.H = H;
    o.D2_in = H + o.D2;

    int p = 0;
    o.off_W1_1  = p; p += S * H * o.D1;
    o.off_b1_1  = p; p += S * H;
    o.off_W1_h0 = p; p += S * C0 * H;
    o.off_b1_h0 = p; p += S * C0;
    o.off_W1_g1 = p; p += S * C1 * H;
    o.off_b1_g1 = p; p += S * C1;
    o.off_Wv    = p; p += S * C1 * o.A;
    o.off_WQv   = p; p += S * C1 * o.A;
    o.off_W2_1  = p; p += S * H * o.D2_in;
    o.off_b2_1  = p; p += S * H;
    o.off_w2_2  = p; p += S * H;
    o.off_cpair = p; p += S * o.A;
    o.off_E0    = p; p += S;
    o.total_params = p;
    return o;
}

// Radial coordinate u(r) and cubic basis f_k(u) = scale_k * max(alpha_k - u, 0)^3
template <typename T>
__device__ __forceinline__ void radial_u(
    T dx0, T dx1, T dx2, double inv_rc, double warp_r0,
    T& u_out, T& r2_out, T& inv_r_out
) {
    r2_out = dx0 * dx0 + dx1 * dx1 + dx2 * dx2;
    if (warp_r0 <= 0.0) {
        u_out = r2_out * (inv_rc * inv_rc);
        inv_r_out = T(0.0);
    } else {
        T r = sqrt_T(r2_out);
        inv_r_out = T(1.0) / r;
        u_out = r / (r + T(warp_r0));
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Hop-1 pooling (m, v, Q) per atom (1 thread per atom, CSR loop)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_hop1_pool(
    int n_atoms, CM2Offsets o,
    const int* __restrict__ row_ptr,
    const int* __restrict__ edge_dst,
    const T* __restrict__ edge_dx,
    const int* __restrict__ atom_species,
    const double* __restrict__ knots1, // [S, K1] alpha values in u-space
    const double* __restrict__ scale1, // [S, K1] normalization
    double rc1, double warp_r0,
    T* __restrict__ m_out,   // [n_atoms, A]
    T* __restrict__ v_out,   // [n_atoms, A, 3]
    T* __restrict__ Q_out    // [n_atoms, A, 6] (xx, yy, zz, xy, xz, yz)
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;

    T m_loc[MAX_A];
    T v_loc[MAX_A][3];
    T Q_loc[MAX_A][6];
    for (int a = 0; a < o.A; ++a) {
        m_loc[a] = T(0.0);
        for (int d = 0; d < 3; ++d) v_loc[a][d] = T(0.0);
        for (int d = 0; d < 6; ++d) Q_loc[a][d] = T(0.0);
    }

    double inv_rc1 = 1.0 / rc1;
    double rc1_sq = rc1 * rc1;
    int start = row_ptr[i];
    int end = row_ptr[i + 1];

    for (int e = start; e < end; ++e) {
        T dx0 = edge_dx[3 * e + 0];
        T dx1 = edge_dx[3 * e + 1];
        T dx2 = edge_dx[3 * e + 2];
        double r2_val = val_of(dx0) * val_of(dx0) + val_of(dx1) * val_of(dx1) + val_of(dx2) * val_of(dx2);
        if (r2_val >= rc1_sq || r2_val <= 1e-24) continue;

        T u, r2, inv_r;
        radial_u(dx0, dx1, dx2, inv_rc1, warp_r0, u, r2, inv_r);
        T x0 = dx0 * inv_rc1;
        T x1 = dx1 * inv_rc1;
        T x2 = dx2 * inv_rc1;
        T s_third = (x0 * x0 + x1 * x1 + x2 * x2) * (1.0 / 3.0);
        T q0 = x0 * x0 - s_third;
        T q1 = x1 * x1 - s_third;
        T q2 = x2 * x2 - s_third;
        T q3 = x0 * x1;
        T q4 = x0 * x2;
        T q5 = x1 * x2;

        int zj = atom_species[edge_dst[e]];
        for (int k = 0; k < K1; ++k) {
            int a = zj * K1 + k;
            double alpha = knots1[a];
            if (val_of(u) >= alpha) continue;
            T t = T(alpha) - u;
            T f = T(scale1[a]) * t * t * t;
            m_loc[a] += f;
            v_loc[a][0] += f * x0;
            v_loc[a][1] += f * x1;
            v_loc[a][2] += f * x2;
            Q_loc[a][0] += f * q0;
            Q_loc[a][1] += f * q1;
            Q_loc[a][2] += f * q2;
            Q_loc[a][3] += f * q3;
            Q_loc[a][4] += f * q4;
            Q_loc[a][5] += f * q5;
        }
    }

    for (int a = 0; a < o.A; ++a) {
        m_out[(size_t)i * o.A + a] = m_loc[a];
        for (int d = 0; d < 3; ++d) v_out[((size_t)i * o.A + a) * 3 + d] = v_loc[a][d];
        for (int d = 0; d < 6; ++d) Q_out[((size_t)i * o.A + a) * 6 + d] = Q_loc[a][d];
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Atom Mixing Block 1 -> u1, h0, h1
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_atom_mix1(
    int n_atoms, CM2Offsets o,
    const int* __restrict__ atom_species,
    const double* __restrict__ theta,
    const T* __restrict__ m_in,
    const T* __restrict__ v_in,
    const T* __restrict__ Q_in,
    T* __restrict__ u1_out,  // [n_atoms, H]
    T* __restrict__ h0_out,  // [n_atoms, C0]
    T* __restrict__ h1_out   // [n_atoms, C1, 3]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;
    int sp = atom_species[i];

    T z1[MAX_D1];
    T Qv[MAX_A][3];

    for (int a = 0; a < o.A; ++a) {
        T ma = m_in[(size_t)i * o.A + a];
        const T* va = v_in + ((size_t)i * o.A + a) * 3;
        const T* Qa = Q_in + ((size_t)i * o.A + a) * 6;

        T v2 = va[0] * va[0] + va[1] * va[1] + va[2] * va[2];
        T Q2 = Qa[0] * Qa[0] + Qa[1] * Qa[1] + Qa[2] * Qa[2]
             + T(2.0) * (Qa[3] * Qa[3] + Qa[4] * Qa[4] + Qa[5] * Qa[5]);

        T qv0 = Qa[0] * va[0] + Qa[3] * va[1] + Qa[4] * va[2];
        T qv1 = Qa[3] * va[0] + Qa[1] * va[1] + Qa[5] * va[2];
        T qv2 = Qa[4] * va[0] + Qa[5] * va[1] + Qa[2] * va[2];
        Qv[a][0] = qv0; Qv[a][1] = qv1; Qv[a][2] = qv2;

        T vQv = va[0] * qv0 + va[1] * qv1 + va[2] * qv2;
        T Qv2 = qv0 * qv0 + qv1 * qv1 + qv2 * qv2;

        z1[5 * a + 0] = ma;
        z1[5 * a + 1] = v2;
        z1[5 * a + 2] = Q2;
        z1[5 * a + 3] = vQv;
        z1[5 * a + 4] = Qv2;
    }

    const double* W1_1 = theta + o.off_W1_1 + (size_t)sp * o.H * o.D1;
    const double* b1_1 = theta + o.off_b1_1 + (size_t)sp * o.H;
    T u1[MAX_H];
    for (int h = 0; h < o.H; ++h) {
        T acc = T(b1_1[h]);
        for (int d = 0; d < o.D1; ++d) acc += W1_1[h * o.D1 + d] * z1[d];
        u1[h] = silu_T(acc);
        u1_out[(size_t)i * o.H + h] = u1[h];
    }

    const double* W1_h0 = theta + o.off_W1_h0 + (size_t)sp * o.C0 * o.H;
    const double* b1_h0 = theta + o.off_b1_h0 + (size_t)sp * o.C0;
    for (int c0 = 0; c0 < o.C0; ++c0) {
        T acc = T(b1_h0[c0]);
        for (int h = 0; h < o.H; ++h) acc += W1_h0[c0 * o.H + h] * u1[h];
        h0_out[(size_t)i * o.C0 + c0] = acc;
    }

    const double* W1_g1 = theta + o.off_W1_g1 + (size_t)sp * o.C1 * o.H;
    const double* b1_g1 = theta + o.off_b1_g1 + (size_t)sp * o.C1;
    const double* Wv    = theta + o.off_Wv    + (size_t)sp * o.C1 * o.A;
    const double* WQv   = theta + o.off_WQv   + (size_t)sp * o.C1 * o.A;

    for (int c1 = 0; c1 < o.C1; ++c1) {
        T gate = T(b1_g1[c1]);
        for (int h = 0; h < o.H; ++h) gate += W1_g1[c1 * o.H + h] * u1[h];
        T vec0 = T(0.0), vec1 = T(0.0), vec2 = T(0.0);
        for (int a = 0; a < o.A; ++a) {
            double wv = Wv[c1 * o.A + a];
            double wqv = WQv[c1 * o.A + a];
            const T* va = v_in + ((size_t)i * o.A + a) * 3;
            vec0 += wv * va[0] + wqv * Qv[a][0];
            vec1 += wv * va[1] + wqv * Qv[a][1];
            vec2 += wv * va[2] + wqv * Qv[a][2];
        }
        h1_out[((size_t)i * o.C1 + c1) * 3 + 0] = gate * vec0;
        h1_out[((size_t)i * o.C1 + c1) * 3 + 1] = gate * vec1;
        h1_out[((size_t)i * o.C1 + c1) * 3 + 2] = gate * vec2;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Hop-2 scalar + dipole relay pooling (1 thread per atom, CSR loop)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_hop2_pool(
    int n_atoms, CM2Offsets o,
    const int* __restrict__ row_ptr,
    const int* __restrict__ edge_dst,
    const T* __restrict__ edge_dx,
    const T* __restrict__ h0_in,
    const T* __restrict__ h1_in,
    const double* __restrict__ knots2, // [K2] alpha values in u2-space
    const double* __restrict__ scale2, // [K2]
    double rc2, double warp_r0,
    T* __restrict__ m2_out,  // [n_atoms, M2]
    T* __restrict__ v2_out   // [n_atoms, M2, 3]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;

    T m2_loc[MAX_M2];
    T v2_loc[MAX_M2][3];
    for (int m = 0; m < o.M2; ++m) {
        m2_loc[m] = T(0.0);
        v2_loc[m][0] = T(0.0); v2_loc[m][1] = T(0.0); v2_loc[m][2] = T(0.0);
    }

    double inv_rc2 = 1.0 / rc2;
    double rc2_sq = rc2 * rc2;
    int start = row_ptr[i];
    int end = row_ptr[i + 1];

    for (int e = start; e < end; ++e) {
        T dx0 = edge_dx[3 * e + 0];
        T dx1 = edge_dx[3 * e + 1];
        T dx2 = edge_dx[3 * e + 2];
        double r2_val = val_of(dx0) * val_of(dx0) + val_of(dx1) * val_of(dx1) + val_of(dx2) * val_of(dx2);
        if (r2_val >= rc2_sq || r2_val <= 1e-24) continue;

        T u, r2, inv_r;
        radial_u(dx0, dx1, dx2, inv_rc2, warp_r0, u, r2, inv_r);
        T x0 = dx0 * inv_rc2;
        T x1 = dx1 * inv_rc2;
        T x2 = dx2 * inv_rc2;

        int j = edge_dst[e];
        const T* h0j = h0_in + (size_t)j * o.C0;
        const T* h1j = h1_in + (size_t)j * o.C1 * 3;

        for (int k = 0; k < o.K2; ++k) {
            double alpha = knots2[k];
            if (val_of(u) >= alpha) continue;
            T t = T(alpha) - u;
            T psi = T(scale2[k]) * t * t * t;
            int base = k * (o.C0 + o.C1);
            for (int c0 = 0; c0 < o.C0; ++c0) {
                T ph = psi * h0j[c0];
                m2_loc[base + c0] += ph;
                v2_loc[base + c0][0] += ph * x0;
                v2_loc[base + c0][1] += ph * x1;
                v2_loc[base + c0][2] += ph * x2;
            }
            for (int c1 = 0; c1 < o.C1; ++c1) {
                T hx = h1j[3 * c1 + 0];
                T hy = h1j[3 * c1 + 1];
                T hz = h1j[3 * c1 + 2];
                T dot = hx * x0 + hy * x1 + hz * x2;
                m2_loc[base + o.C0 + c1] += psi * dot;
                v2_loc[base + o.C0 + c1][0] += psi * hx;
                v2_loc[base + o.C0 + c1][1] += psi * hy;
                v2_loc[base + o.C0 + c1][2] += psi * hz;
            }
        }
    }

    for (int m = 0; m < o.M2; ++m) {
        m2_out[(size_t)i * o.M2 + m] = m2_loc[m];
        v2_out[((size_t)i * o.M2 + m) * 3 + 0] = v2_loc[m][0];
        v2_out[((size_t)i * o.M2 + m) * 3 + 1] = v2_loc[m][1];
        v2_out[((size_t)i * o.M2 + m) * 3 + 2] = v2_loc[m][2];
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Readout MLP forward + reverse to (adj_u1, adj_h1_direct, adj_m2, adj_v2, adj_m_pair)
//           Also accumulates pred_E and (if grad_theta != nullptr) param grads for readout + pair + E0!
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_readout_fwd_bwd(
    int n_atoms, CM2Offsets o,
    const int* __restrict__ atom_species,
    const int* __restrict__ atom_frame,
    const double* __restrict__ theta,
    const T* __restrict__ m_in,
    const T* __restrict__ u1_in,
    const T* __restrict__ h1_in,
    const T* __restrict__ m2_in,
    const T* __restrict__ v2_in,
    const double* __restrict__ adj_E_frame, // nullptr in forward-only; [n_frames] in grad mode
    double* __restrict__ pred_E,            // non-null in forward-only
    double* __restrict__ grad_theta,        // non-null in grad mode
    T* __restrict__ adj_u1_out,             // [n_atoms, H]
    T* __restrict__ adj_h1_out,             // [n_atoms, C1, 3]
    T* __restrict__ adj_m2_out,             // [n_atoms, M2]
    T* __restrict__ adj_v2_out              // [n_atoms, M2, 3]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;
    int sp = atom_species[i];
    int f = atom_frame[i];
    double aE = adj_E_frame ? adj_E_frame[f] : 0.0;

    T x2[MAX_H + MAX_D2];
    for (int h = 0; h < o.H; ++h) x2[h] = u1_in[(size_t)i * o.H + h];
    int idx = o.H;
    for (int m = 0; m < o.M2; ++m) x2[idx++] = m2_in[(size_t)i * o.M2 + m];
    for (int m = 0; m < o.M2; ++m) {
        const T* vm = v2_in + ((size_t)i * o.M2 + m) * 3;
        x2[idx++] = vm[0] * vm[0] + vm[1] * vm[1] + vm[2] * vm[2];
    }
    for (int c1 = 0; c1 < o.C1; ++c1) {
        const T* hc = h1_in + ((size_t)i * o.C1 + c1) * 3;
        for (int m = 0; m < o.M2; ++m) {
            const T* vm = v2_in + ((size_t)i * o.M2 + m) * 3;
            x2[idx++] = hc[0] * vm[0] + hc[1] * vm[1] + hc[2] * vm[2];
        }
    }

    const double* W2_1 = theta + o.off_W2_1 + (size_t)sp * o.H * o.D2_in;
    const double* b2_1 = theta + o.off_b2_1 + (size_t)sp * o.H;
    const double* w2_2 = theta + o.off_w2_2 + (size_t)sp * o.H;
    const double* cpair = theta + o.off_cpair + (size_t)sp * o.A;

    T E_i = T(theta[o.off_E0 + sp]);
    for (int a = 0; a < o.A; ++a) {
        T ma = m_in[(size_t)i * o.A + a];
        E_i += cpair[a] * ma;
        if (grad_theta) {
            acc_param_grad(&grad_theta[o.off_cpair + sp * o.A + a], aE, ma);
        }
    }
    if (grad_theta) {
        acc_param_grad(&grad_theta[o.off_E0 + sp], aE, T(1.0));
    }

    T adj_x2[MAX_H + MAX_D2];
    for (int d = 0; d < o.D2_in; ++d) adj_x2[d] = T(0.0);

    for (int h = 0; h < o.H; ++h) {
        T pre = T(b2_1[h]);
        for (int d = 0; d < o.D2_in; ++d) pre += W2_1[h * o.D2_in + d] * x2[d];
        T act = silu_T(pre);
        E_i += w2_2[h] * act;

        T dpre = T(w2_2[h]) * silu_grad_T(pre);
        if (grad_theta) {
            acc_param_grad(&grad_theta[o.off_w2_2 + sp * o.H + h], aE, act);
            acc_param_grad(&grad_theta[o.off_b2_1 + sp * o.H + h], aE, dpre);
            double* gW2 = grad_theta + o.off_W2_1 + (size_t)sp * o.H * o.D2_in + h * o.D2_in;
            for (int d = 0; d < o.D2_in; ++d) {
                acc_param_grad(&gW2[d], aE, dpre * x2[d]);
            }
        }
        for (int d = 0; d < o.D2_in; ++d) {
            adj_x2[d] += dpre * W2_1[h * o.D2_in + d];
        }
    }

    if (pred_E) {
        atomicAdd(&pred_E[f], val_of(E_i));
    }

    for (int h = 0; h < o.H; ++h) adj_u1_out[(size_t)i * o.H + h] = adj_x2[h];

    idx = o.H;
    for (int m = 0; m < o.M2; ++m) adj_m2_out[(size_t)i * o.M2 + m] = adj_x2[idx++];

    T av2[MAX_M2][3];
    for (int m = 0; m < o.M2; ++m) {
        T gnorm = adj_x2[idx++];
        const T* vm = v2_in + ((size_t)i * o.M2 + m) * 3;
        av2[m][0] = T(2.0) * gnorm * vm[0];
        av2[m][1] = T(2.0) * gnorm * vm[1];
        av2[m][2] = T(2.0) * gnorm * vm[2];
    }

    for (int c1 = 0; c1 < o.C1; ++c1) {
        T ah0 = T(0.0), ah1 = T(0.0), ah2 = T(0.0);
        const T* hc = h1_in + ((size_t)i * o.C1 + c1) * 3;
        for (int m = 0; m < o.M2; ++m) {
            T gdot = adj_x2[idx++];
            const T* vm = v2_in + ((size_t)i * o.M2 + m) * 3;
            ah0 += gdot * vm[0];
            ah1 += gdot * vm[1];
            ah2 += gdot * vm[2];
            av2[m][0] += gdot * hc[0];
            av2[m][1] += gdot * hc[1];
            av2[m][2] += gdot * hc[2];
        }
        adj_h1_out[((size_t)i * o.C1 + c1) * 3 + 0] = ah0;
        adj_h1_out[((size_t)i * o.C1 + c1) * 3 + 1] = ah1;
        adj_h1_out[((size_t)i * o.C1 + c1) * 3 + 2] = ah2;
    }

    for (int m = 0; m < o.M2; ++m) {
        adj_v2_out[((size_t)i * o.M2 + m) * 3 + 0] = av2[m][0];
        adj_v2_out[((size_t)i * o.M2 + m) * 3 + 1] = av2[m][1];
        adj_v2_out[((size_t)i * o.M2 + m) * 3 + 2] = av2[m][2];
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Hop-2 edge backward -> accumulate adj_h0[j], adj_h1[j] + Hop-2 forces/virial
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_hop2_bwd_edge(
    int n_edges, CM2Offsets o,
    const int* __restrict__ edge_src,
    const int* __restrict__ edge_dst,
    const T* __restrict__ edge_dx,
    const int* __restrict__ atom_frame,
    const T* __restrict__ h0_in,
    const T* __restrict__ h1_in,
    const T* __restrict__ adj_m2_in,
    const T* __restrict__ adj_v2_in,
    const double* __restrict__ knots2,
    const double* __restrict__ scale2,
    double rc2, double warp_r0,
    T* __restrict__ adj_h0_out,  // [n_atoms, C0] (atomicAdd)
    T* __restrict__ adj_h1_out,  // [n_atoms, C1, 3] (atomicAdd)
    double* __restrict__ pred_F, // non-null in forward-only
    double* __restrict__ pred_V  // non-null in forward-only
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;

    T dx0 = edge_dx[3 * e + 0];
    T dx1 = edge_dx[3 * e + 1];
    T dx2 = edge_dx[3 * e + 2];
    double rc2_sq = rc2 * rc2;
    double r2_val = val_of(dx0) * val_of(dx0) + val_of(dx1) * val_of(dx1) + val_of(dx2) * val_of(dx2);
    if (r2_val >= rc2_sq || r2_val <= 1e-24) return;

    double inv_rc2 = 1.0 / rc2;
    T u, r2, inv_r;
    radial_u(dx0, dx1, dx2, inv_rc2, warp_r0, u, r2, inv_r);
    T x0 = dx0 * inv_rc2;
    T x1 = dx1 * inv_rc2;
    T x2 = dx2 * inv_rc2;

    int i = edge_src[e];
    int j = edge_dst[e];
    const T* h0j = h0_in + (size_t)j * o.C0;
    const T* h1j = h1_in + (size_t)j * o.C1 * 3;
    const T* am2 = adj_m2_in + (size_t)i * o.M2;
    const T* av2 = adj_v2_in + (size_t)i * o.M2 * 3;

    T g_u = T(0.0);
    T gx0 = T(0.0), gx1 = T(0.0), gx2 = T(0.0);

    for (int k = 0; k < o.K2; ++k) {
        double alpha = knots2[k];
        if (val_of(u) >= alpha) continue;
        T t = T(alpha) - u;
        T psi = T(scale2[k]) * t * t * t;
        T dpsi_du = T(-3.0 * scale2[k]) * t * t;
        int base = k * (o.C0 + o.C1);

        T dE_dpsi = T(0.0);
        for (int c0 = 0; c0 < o.C0; ++c0) {
            T am = am2[base + c0];
            const T* av = av2 + (base + c0) * 3;
            T av_dot_x = av[0] * x0 + av[1] * x1 + av[2] * x2;
            T coeff = am + av_dot_x;
            atomicAdd_T(&adj_h0_out[(size_t)j * o.C0 + c0], psi * coeff);
            dE_dpsi += h0j[c0] * coeff;
            T ph = psi * h0j[c0];
            gx0 += ph * av[0];
            gx1 += ph * av[1];
            gx2 += ph * av[2];
        }
        for (int c1 = 0; c1 < o.C1; ++c1) {
            T am = am2[base + o.C0 + c1];
            const T* av = av2 + (base + o.C0 + c1) * 3;
            T hx = h1j[3 * c1 + 0], hy = h1j[3 * c1 + 1], hz = h1j[3 * c1 + 2];
            T dot = hx * x0 + hy * x1 + hz * x2;
            atomicAdd_T(&adj_h1_out[((size_t)j * o.C1 + c1) * 3 + 0], psi * (am * x0 + av[0]));
            atomicAdd_T(&adj_h1_out[((size_t)j * o.C1 + c1) * 3 + 1], psi * (am * x1 + av[1]));
            atomicAdd_T(&adj_h1_out[((size_t)j * o.C1 + c1) * 3 + 2], psi * (am * x2 + av[2]));
            dE_dpsi += am * dot + (av[0] * hx + av[1] * hy + av[2] * hz);
            gx0 += psi * am * hx;
            gx1 += psi * am * hy;
            gx2 += psi * am * hz;
        }
        g_u += dE_dpsi * dpsi_du;
    }

    if (pred_F) {
        double gamma;
        if (warp_r0 <= 0.0) {
            gamma = 2.0 * inv_rc2 * inv_rc2;
        } else {
            double r = sqrt(r2_val);
            double rp = r + warp_r0;
            gamma = warp_r0 / (r * rp * rp);
        }
        double gu = val_of(g_u) * gamma;
        double gd0 = val_of(gx0) * inv_rc2 + gu * val_of(dx0);
        double gd1 = val_of(gx1) * inv_rc2 + gu * val_of(dx1);
        double gd2 = val_of(gx2) * inv_rc2 + gu * val_of(dx2);

        atomicAdd(&pred_F[3 * i + 0],  gd0);
        atomicAdd(&pred_F[3 * i + 1],  gd1);
        atomicAdd(&pred_F[3 * i + 2],  gd2);
        atomicAdd(&pred_F[3 * j + 0], -gd0);
        atomicAdd(&pred_F[3 * j + 1], -gd1);
        atomicAdd(&pred_F[3 * j + 2], -gd2);

        int f = atom_frame[i];
        double* Vf = pred_V + (size_t)f * 9;
        double d0 = val_of(dx0), d1 = val_of(dx1), d2 = val_of(dx2);
        atomicAdd(&Vf[0], -gd0 * d0); atomicAdd(&Vf[1], -gd0 * d1); atomicAdd(&Vf[2], -gd0 * d2);
        atomicAdd(&Vf[3], -gd1 * d0); atomicAdd(&Vf[4], -gd1 * d1); atomicAdd(&Vf[5], -gd1 * d2);
        atomicAdd(&Vf[6], -gd2 * d0); atomicAdd(&Vf[7], -gd2 * d1); atomicAdd(&Vf[8], -gd2 * d2);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Atom Mixing Block 1 backward -> adj_m, adj_v, adj_Q + param grads
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_atom_mix1_bwd(
    int n_atoms, CM2Offsets o,
    const int* __restrict__ atom_species,
    const int* __restrict__ atom_frame,
    const double* __restrict__ theta,
    const T* __restrict__ m_in,
    const T* __restrict__ v_in,
    const T* __restrict__ Q_in,
    const T* __restrict__ u1_in,
    const T* __restrict__ adj_u1_in,
    const T* __restrict__ adj_h0_in,
    const T* __restrict__ adj_h1_in,
    const double* __restrict__ adj_E_frame,
    double* __restrict__ grad_theta,
    T* __restrict__ adj_m_out,  // [n_atoms, A]
    T* __restrict__ adj_v_out,  // [n_atoms, A, 3]
    T* __restrict__ adj_Q_out   // [n_atoms, A, 6]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;
    int sp = atom_species[i];
    double aE = adj_E_frame ? adj_E_frame[atom_frame[i]] : 0.0;

    T z1[MAX_D1];
    T Qv[MAX_A][3];
    for (int a = 0; a < o.A; ++a) {
        T ma = m_in[(size_t)i * o.A + a];
        const T* va = v_in + ((size_t)i * o.A + a) * 3;
        const T* Qa = Q_in + ((size_t)i * o.A + a) * 6;
        T v2 = va[0] * va[0] + va[1] * va[1] + va[2] * va[2];
        T Q2 = Qa[0] * Qa[0] + Qa[1] * Qa[1] + Qa[2] * Qa[2]
             + T(2.0) * (Qa[3] * Qa[3] + Qa[4] * Qa[4] + Qa[5] * Qa[5]);
        T qv0 = Qa[0] * va[0] + Qa[3] * va[1] + Qa[4] * va[2];
        T qv1 = Qa[3] * va[0] + Qa[1] * va[1] + Qa[5] * va[2];
        T qv2 = Qa[4] * va[0] + Qa[5] * va[1] + Qa[2] * va[2];
        Qv[a][0] = qv0; Qv[a][1] = qv1; Qv[a][2] = qv2;
        z1[5 * a + 0] = ma;
        z1[5 * a + 1] = v2;
        z1[5 * a + 2] = Q2;
        z1[5 * a + 3] = va[0] * qv0 + va[1] * qv1 + va[2] * qv2;
        z1[5 * a + 4] = qv0 * qv0 + qv1 * qv1 + qv2 * qv2;
    }

    const T* u1 = u1_in + (size_t)i * o.H;
    T au1[MAX_H];
    for (int h = 0; h < o.H; ++h) au1[h] = adj_u1_in[(size_t)i * o.H + h];

    // Backward through h0 = W1_h0 @ u1 + b1_h0
    const double* W1_h0 = theta + o.off_W1_h0 + (size_t)sp * o.C0 * o.H;
    for (int c0 = 0; c0 < o.C0; ++c0) {
        T ah0 = adj_h0_in[(size_t)i * o.C0 + c0];
        if (grad_theta) {
            acc_param_grad(&grad_theta[o.off_b1_h0 + sp * o.C0 + c0], aE, ah0);
            double* gW = grad_theta + o.off_W1_h0 + (size_t)sp * o.C0 * o.H + c0 * o.H;
            for (int h = 0; h < o.H; ++h) acc_param_grad(&gW[h], aE, ah0 * u1[h]);
        }
        for (int h = 0; h < o.H; ++h) au1[h] += ah0 * W1_h0[c0 * o.H + h];
    }

    // Backward through h1[c1] = gate[c1] * sum_a (Wv[c1,a]*v[a] + WQv[c1,a]*Qv[a])
    const double* W1_g1 = theta + o.off_W1_g1 + (size_t)sp * o.C1 * o.H;
    const double* b1_g1 = theta + o.off_b1_g1 + (size_t)sp * o.C1;
    const double* Wv    = theta + o.off_Wv    + (size_t)sp * o.C1 * o.A;
    const double* WQv   = theta + o.off_WQv   + (size_t)sp * o.C1 * o.A;

    T av_direct[MAX_A][3];
    T aQv_direct[MAX_A][3];
    for (int a = 0; a < o.A; ++a) {
        for (int d = 0; d < 3; ++d) { av_direct[a][d] = T(0.0); aQv_direct[a][d] = T(0.0); }
    }

    for (int c1 = 0; c1 < o.C1; ++c1) {
        T gate = T(b1_g1[c1]);
        for (int h = 0; h < o.H; ++h) gate += W1_g1[c1 * o.H + h] * u1[h];
        T vec0 = T(0.0), vec1 = T(0.0), vec2 = T(0.0);
        for (int a = 0; a < o.A; ++a) {
            const T* va = v_in + ((size_t)i * o.A + a) * 3;
            vec0 += Wv[c1 * o.A + a] * va[0] + WQv[c1 * o.A + a] * Qv[a][0];
            vec1 += Wv[c1 * o.A + a] * va[1] + WQv[c1 * o.A + a] * Qv[a][1];
            vec2 += Wv[c1 * o.A + a] * va[2] + WQv[c1 * o.A + a] * Qv[a][2];
        }
        const T* ah1 = adj_h1_in + ((size_t)i * o.C1 + c1) * 3;
        T agate = ah1[0] * vec0 + ah1[1] * vec1 + ah1[2] * vec2;
        if (grad_theta) {
            acc_param_grad(&grad_theta[o.off_b1_g1 + sp * o.C1 + c1], aE, agate);
            double* gWg = grad_theta + o.off_W1_g1 + (size_t)sp * o.C1 * o.H + c1 * o.H;
            for (int h = 0; h < o.H; ++h) acc_param_grad(&gWg[h], aE, agate * u1[h]);
        }
        for (int h = 0; h < o.H; ++h) au1[h] += agate * W1_g1[c1 * o.H + h];

        T gah0 = gate * ah1[0], gah1 = gate * ah1[1], gah2 = gate * ah1[2];
        for (int a = 0; a < o.A; ++a) {
            const T* va = v_in + ((size_t)i * o.A + a) * 3;
            if (grad_theta) {
                acc_param_grad(&grad_theta[o.off_Wv  + (sp * o.C1 + c1) * o.A + a], aE, gah0 * va[0] + gah1 * va[1] + gah2 * va[2]);
                acc_param_grad(&grad_theta[o.off_WQv + (sp * o.C1 + c1) * o.A + a], aE, gah0 * Qv[a][0] + gah1 * Qv[a][1] + gah2 * Qv[a][2]);
            }
            av_direct[a][0]  += Wv[c1 * o.A + a]  * gah0;
            av_direct[a][1]  += Wv[c1 * o.A + a]  * gah1;
            av_direct[a][2]  += Wv[c1 * o.A + a]  * gah2;
            aQv_direct[a][0] += WQv[c1 * o.A + a] * gah0;
            aQv_direct[a][1] += WQv[c1 * o.A + a] * gah1;
            aQv_direct[a][2] += WQv[c1 * o.A + a] * gah2;
        }
    }

    // Backward through u1 = silu(W1_1 @ z1 + b1_1)
    const double* W1_1 = theta + o.off_W1_1 + (size_t)sp * o.H * o.D1;
    const double* b1_1 = theta + o.off_b1_1 + (size_t)sp * o.H;
    T az1[MAX_D1];
    for (int d = 0; d < o.D1; ++d) az1[d] = T(0.0);

    for (int h = 0; h < o.H; ++h) {
        T pre = T(b1_1[h]);
        for (int d = 0; d < o.D1; ++d) pre += W1_1[h * o.D1 + d] * z1[d];
        T dpre = au1[h] * silu_grad_T(pre);
        if (grad_theta) {
            acc_param_grad(&grad_theta[o.off_b1_1 + sp * o.H + h], aE, dpre);
            double* gW1 = grad_theta + o.off_W1_1 + (size_t)sp * o.H * o.D1 + h * o.D1;
            for (int d = 0; d < o.D1; ++d) acc_param_grad(&gW1[d], aE, dpre * z1[d]);
        }
        for (int d = 0; d < o.D1; ++d) az1[d] += dpre * W1_1[h * o.D1 + d];
    }

    // Backward through invariants z1 -> (adj_m, adj_v, adj_Q) + pair core cpair
    const double* cpair = theta + o.off_cpair + (size_t)sp * o.A;
    for (int a = 0; a < o.A; ++a) {
        const T* va = v_in + ((size_t)i * o.A + a) * 3;
        const T* Qa = Q_in + ((size_t)i * o.A + a) * 6;
        T am = az1[5 * a + 0] + T(cpair[a]);
        T av2 = az1[5 * a + 1];
        T aQ2 = az1[5 * a + 2];
        T avQv = az1[5 * a + 3];
        T aQv2 = az1[5 * a + 4];

        // Total adjoint w.r.t. Qv[a]: aQv_direct + avQv * va + 2 * aQv2 * Qv[a]
        T aqv0 = aQv_direct[a][0] + avQv * va[0] + T(2.0) * aQv2 * Qv[a][0];
        T aqv1 = aQv_direct[a][1] + avQv * va[1] + T(2.0) * aQv2 * Qv[a][1];
        T aqv2 = aQv_direct[a][2] + avQv * va[2] + T(2.0) * aQv2 * Qv[a][2];

        // adj_v: av_direct + 2*av2*va + avQv*Qv + Q * aqv
        T av0 = av_direct[a][0] + T(2.0) * av2 * va[0] + avQv * Qv[a][0]
              + (Qa[0] * aqv0 + Qa[3] * aqv1 + Qa[4] * aqv2);
        T av1 = av_direct[a][1] + T(2.0) * av2 * va[1] + avQv * Qv[a][1]
              + (Qa[3] * aqv0 + Qa[1] * aqv1 + Qa[5] * aqv2);
        T av2_c = av_direct[a][2] + T(2.0) * av2 * va[2] + avQv * Qv[a][2]
                + (Qa[4] * aqv0 + Qa[5] * aqv1 + Qa[2] * aqv2);

        // adj_Q (symmetric 6 comps: xx, yy, zz, xy, xz, yz)
        T aQ0 = T(2.0) * aQ2 * Qa[0] + aqv0 * va[0];
        T aQ1 = T(2.0) * aQ2 * Qa[1] + aqv1 * va[1];
        T aQ2_c = T(2.0) * aQ2 * Qa[2] + aqv2 * va[2];
        T aQ3 = T(4.0) * aQ2 * Qa[3] + aqv0 * va[1] + aqv1 * va[0];
        T aQ4 = T(4.0) * aQ2 * Qa[4] + aqv0 * va[2] + aqv2 * va[0];
        T aQ5 = T(4.0) * aQ2 * Qa[5] + aqv1 * va[2] + aqv2 * va[1];

        if (adj_m_out) {
            adj_m_out[(size_t)i * o.A + a] = am;
            adj_v_out[((size_t)i * o.A + a) * 3 + 0] = av0;
            adj_v_out[((size_t)i * o.A + a) * 3 + 1] = av1;
            adj_v_out[((size_t)i * o.A + a) * 3 + 2] = av2_c;
            adj_Q_out[((size_t)i * o.A + a) * 6 + 0] = aQ0;
            adj_Q_out[((size_t)i * o.A + a) * 6 + 1] = aQ1;
            adj_Q_out[((size_t)i * o.A + a) * 6 + 2] = aQ2_c;
            adj_Q_out[((size_t)i * o.A + a) * 6 + 3] = aQ3;
            adj_Q_out[((size_t)i * o.A + a) * 6 + 4] = aQ4;
            adj_Q_out[((size_t)i * o.A + a) * 6 + 5] = aQ5;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: Hop-1 edge backward -> forces & virial (only needed in forward-only T=double)
// ---------------------------------------------------------------------------
__global__ void k_hop1_bwd_edge(
    int n_edges, CM2Offsets o,
    const int* __restrict__ edge_src,
    const int* __restrict__ edge_dst,
    const double* __restrict__ edge_dx,
    const int* __restrict__ atom_species,
    const int* __restrict__ atom_frame,
    const double* __restrict__ adj_m_in,
    const double* __restrict__ adj_v_in,
    const double* __restrict__ adj_Q_in,
    const double* __restrict__ knots1,
    const double* __restrict__ scale1,
    double rc1, double warp_r0,
    double* __restrict__ pred_F,
    double* __restrict__ pred_V
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;

    double dx0 = edge_dx[3 * e + 0];
    double dx1 = edge_dx[3 * e + 1];
    double dx2 = edge_dx[3 * e + 2];
    double r2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2;
    double rc1_sq = rc1 * rc1;
    if (r2 >= rc1_sq || r2 <= 1e-24) return;

    double inv_rc1 = 1.0 / rc1;
    double u, gamma;
    if (warp_r0 <= 0.0) {
        u = r2 * inv_rc1 * inv_rc1;
        gamma = 2.0 * inv_rc1 * inv_rc1;
    } else {
        double r = sqrt(r2);
        double rp = r + warp_r0;
        u = r / rp;
        gamma = warp_r0 / (r * rp * rp);
    }

    double x0 = dx0 * inv_rc1;
    double x1 = dx1 * inv_rc1;
    double x2 = dx2 * inv_rc1;
    double s_third = (x0 * x0 + x1 * x1 + x2 * x2) * (1.0 / 3.0);
    double q0 = x0 * x0 - s_third;
    double q1 = x1 * x1 - s_third;
    double q2 = x2 * x2 - s_third;
    double q3 = x0 * x1;
    double q4 = x0 * x2;
    double q5 = x1 * x2;

    int i = edge_src[e];
    int j = edge_dst[e];
    int zj = atom_species[j];

    double g_u = 0.0;
    double gx0 = 0.0, gx1 = 0.0, gx2 = 0.0;

    for (int k = 0; k < K1; ++k) {
        int a = zj * K1 + k;
        double alpha = knots1[a];
        if (u >= alpha) continue;
        double t = alpha - u;
        double f = scale1[a] * t * t * t;
        double df_du = -3.0 * scale1[a] * t * t;

        double am = adj_m_in[(size_t)i * o.A + a];
        const double* av = adj_v_in + ((size_t)i * o.A + a) * 3;
        const double* aQ = adj_Q_in + ((size_t)i * o.A + a) * 6;

        double dE_df = am
            + av[0] * x0 + av[1] * x1 + av[2] * x2
            + aQ[0] * q0 + aQ[1] * q1 + aQ[2] * q2 + aQ[3] * q3 + aQ[4] * q4 + aQ[5] * q5;
        g_u += dE_df * df_du;

        double tr_aQ_third = (aQ[0] + aQ[1] + aQ[2]) * (2.0 / 3.0);
        gx0 += f * (av[0] + 2.0 * aQ[0] * x0 + aQ[3] * x1 + aQ[4] * x2 - tr_aQ_third * x0);
        gx1 += f * (av[1] + 2.0 * aQ[1] * x1 + aQ[3] * x0 + aQ[5] * x2 - tr_aQ_third * x1);
        gx2 += f * (av[2] + 2.0 * aQ[2] * x2 + aQ[4] * x0 + aQ[5] * x1 - tr_aQ_third * x2);
    }

    double gu = g_u * gamma;
    double gd0 = gx0 * inv_rc1 + gu * dx0;
    double gd1 = gx1 * inv_rc1 + gu * dx1;
    double gd2 = gx2 * inv_rc1 + gu * dx2;

    atomicAdd(&pred_F[3 * i + 0],  gd0);
    atomicAdd(&pred_F[3 * i + 1],  gd1);
    atomicAdd(&pred_F[3 * i + 2],  gd2);
    atomicAdd(&pred_F[3 * j + 0], -gd0);
    atomicAdd(&pred_F[3 * j + 1], -gd1);
    atomicAdd(&pred_F[3 * j + 2], -gd2);

    int f_idx = atom_frame[i];
    double* Vf = pred_V + (size_t)f_idx * 9;
    atomicAdd(&Vf[0], -gd0 * dx0); atomicAdd(&Vf[1], -gd0 * dx1); atomicAdd(&Vf[2], -gd0 * dx2);
    atomicAdd(&Vf[3], -gd1 * dx0); atomicAdd(&Vf[4], -gd1 * dx1); atomicAdd(&Vf[5], -gd1 * dx2);
    atomicAdd(&Vf[6], -gd2 * dx0); atomicAdd(&Vf[7], -gd2 * dx1); atomicAdd(&Vf[8], -gd2 * dx2);
}

// Helper kernel: build Dual edge displacements from (edge_dx, adj_F, adj_V)
__global__ void k_make_dual_dx(
    int n_edges,
    const int* __restrict__ edge_src,
    const int* __restrict__ edge_dst,
    const int* __restrict__ atom_frame,
    const double* __restrict__ edge_dx,
    const double* __restrict__ adj_F,
    const double* __restrict__ adj_V,
    Dual* __restrict__ edge_dx_dual
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;
    int i = edge_src[e];
    int j = edge_dst[e];
    int f = atom_frame[i];
    const double* aV = adj_V + (size_t)f * 9;
    double d0 = edge_dx[3 * e + 0];
    double d1 = edge_dx[3 * e + 1];
    double d2 = edge_dx[3 * e + 2];

    // dx.d = (aF[i] - aF[j]) - aV @ d  =>  dE/dt = +sum(aF . F) + sum(<aV, Xi>)
    double t0 = (adj_F[3 * i + 0] - adj_F[3 * j + 0]) - (aV[0] * d0 + aV[1] * d1 + aV[2] * d2);
    double t1 = (adj_F[3 * i + 1] - adj_F[3 * j + 1]) - (aV[3] * d0 + aV[4] * d1 + aV[5] * d2);
    double t2 = (adj_F[3 * i + 2] - adj_F[3 * j + 2]) - (aV[6] * d0 + aV[7] * d1 + aV[8] * d2);

    edge_dx_dual[3 * e + 0] = Dual(d0, t0);
    edge_dx_dual[3 * e + 1] = Dual(d1, t1);
    edge_dx_dual[3 * e + 2] = Dual(d2, t2);
}

} // namespace

struct CM2Ctx {
    int n_atoms, n_edges, n_frames;
    CM2Offsets o;
    double rc1, rc2, warp_r0;

    int *d_row_ptr, *d_edge_src, *d_edge_dst, *d_atom_species, *d_atom_frame;
    double *d_edge_dx, *d_knots1, *d_scale1, *d_knots2, *d_scale2;
    double *d_theta, *d_grad_theta;
    double *d_pred_E, *d_pred_F, *d_pred_V;
    double *d_adj_E, *d_adj_F, *d_adj_V;

    // FP64 workspaces
    double *d_m, *d_v, *d_Q, *d_u1, *d_h0, *d_h1, *d_m2, *d_v2;
    double *d_au1, *d_ah0, *d_ah1, *d_am2, *d_av2, *d_am, *d_av, *d_aQ;

    // Dual workspaces
    Dual *D_edge_dx;
    Dual *D_m, *D_v, *D_Q, *D_u1, *D_h0, *D_h1, *D_m2, *D_v2;
    Dual *D_au1, *D_ah0, *D_ah1, *D_am2, *D_av2;
};

extern "C" {

int cm2_total_params(int S, int K2, int C0, int C1, int H) {
    return make_offsets(S, K2, C0, C1, H).total_params;
}

CM2Ctx* cm2_create(
    int n_atoms, int n_edges, int n_frames,
    int S, int K2, int C0, int C1, int H,
    const int* row_ptr, const int* edge_src, const int* edge_dst,
    const double* edge_dx, const int* atom_species, const int* atom_frame,
    const double* knots1, const double* scale1,
    const double* knots2, const double* scale2,
    double rc1, double rc2, double warp_r0
) {
    auto* c = new CM2Ctx();
    c->n_atoms = n_atoms;
    c->n_edges = n_edges;
    c->n_frames = n_frames;
    c->o = make_offsets(S, K2, C0, C1, H);
    c->rc1 = rc1; c->rc2 = rc2; c->warp_r0 = warp_r0;
    const auto& o = c->o;

    cudaMalloc(&c->d_row_ptr, (size_t)(n_atoms + 1) * sizeof(int));
    cudaMalloc(&c->d_edge_src, (size_t)n_edges * sizeof(int));
    cudaMalloc(&c->d_edge_dst, (size_t)n_edges * sizeof(int));
    cudaMalloc(&c->d_edge_dx, (size_t)n_edges * 3 * sizeof(double));
    cudaMalloc(&c->d_atom_species, (size_t)n_atoms * sizeof(int));
    cudaMalloc(&c->d_atom_frame, (size_t)n_atoms * sizeof(int));
    cudaMalloc(&c->d_knots1, (size_t)o.A * sizeof(double));
    cudaMalloc(&c->d_scale1, (size_t)o.A * sizeof(double));
    cudaMalloc(&c->d_knots2, (size_t)o.K2 * sizeof(double));
    cudaMalloc(&c->d_scale2, (size_t)o.K2 * sizeof(double));

    cudaMemcpy(c->d_row_ptr, row_ptr, (size_t)(n_atoms + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_edge_src, edge_src, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_edge_dst, edge_dst, (size_t)n_edges * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_edge_dx, edge_dx, (size_t)n_edges * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_atom_species, atom_species, (size_t)n_atoms * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_atom_frame, atom_frame, (size_t)n_atoms * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_knots1, knots1, (size_t)o.A * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_scale1, scale1, (size_t)o.A * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_knots2, knots2, (size_t)o.K2 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_scale2, scale2, (size_t)o.K2 * sizeof(double), cudaMemcpyHostToDevice);

    cudaMalloc(&c->d_theta, (size_t)o.total_params * sizeof(double));
    cudaMalloc(&c->d_grad_theta, (size_t)o.total_params * sizeof(double));
    cudaMalloc(&c->d_pred_E, (size_t)n_frames * sizeof(double));
    cudaMalloc(&c->d_pred_F, (size_t)n_atoms * 3 * sizeof(double));
    cudaMalloc(&c->d_pred_V, (size_t)n_frames * 9 * sizeof(double));
    cudaMalloc(&c->d_adj_E, (size_t)n_frames * sizeof(double));
    cudaMalloc(&c->d_adj_F, (size_t)n_atoms * 3 * sizeof(double));
    cudaMalloc(&c->d_adj_V, (size_t)n_frames * 9 * sizeof(double));

    // FP64 workspaces
    cudaMalloc(&c->d_m,   (size_t)n_atoms * o.A * sizeof(double));
    cudaMalloc(&c->d_v,   (size_t)n_atoms * o.A * 3 * sizeof(double));
    cudaMalloc(&c->d_Q,   (size_t)n_atoms * o.A * 6 * sizeof(double));
    cudaMalloc(&c->d_u1,  (size_t)n_atoms * o.H * sizeof(double));
    cudaMalloc(&c->d_h0,  (size_t)n_atoms * o.C0 * sizeof(double));
    cudaMalloc(&c->d_h1,  (size_t)n_atoms * o.C1 * 3 * sizeof(double));
    cudaMalloc(&c->d_m2,  (size_t)n_atoms * o.M2 * sizeof(double));
    cudaMalloc(&c->d_v2,  (size_t)n_atoms * o.M2 * 3 * sizeof(double));
    cudaMalloc(&c->d_au1, (size_t)n_atoms * o.H * sizeof(double));
    cudaMalloc(&c->d_ah0, (size_t)n_atoms * o.C0 * sizeof(double));
    cudaMalloc(&c->d_ah1, (size_t)n_atoms * o.C1 * 3 * sizeof(double));
    cudaMalloc(&c->d_am2, (size_t)n_atoms * o.M2 * sizeof(double));
    cudaMalloc(&c->d_av2, (size_t)n_atoms * o.M2 * 3 * sizeof(double));
    cudaMalloc(&c->d_am,  (size_t)n_atoms * o.A * sizeof(double));
    cudaMalloc(&c->d_av,  (size_t)n_atoms * o.A * 3 * sizeof(double));
    cudaMalloc(&c->d_aQ,  (size_t)n_atoms * o.A * 6 * sizeof(double));

    // Dual workspaces
    cudaMalloc(&c->D_edge_dx, (size_t)n_edges * 3 * sizeof(Dual));
    cudaMalloc(&c->D_m,   (size_t)n_atoms * o.A * sizeof(Dual));
    cudaMalloc(&c->D_v,   (size_t)n_atoms * o.A * 3 * sizeof(Dual));
    cudaMalloc(&c->D_Q,   (size_t)n_atoms * o.A * 6 * sizeof(Dual));
    cudaMalloc(&c->D_u1,  (size_t)n_atoms * o.H * sizeof(Dual));
    cudaMalloc(&c->D_h0,  (size_t)n_atoms * o.C0 * sizeof(Dual));
    cudaMalloc(&c->D_h1,  (size_t)n_atoms * o.C1 * 3 * sizeof(Dual));
    cudaMalloc(&c->D_m2,  (size_t)n_atoms * o.M2 * sizeof(Dual));
    cudaMalloc(&c->D_v2,  (size_t)n_atoms * o.M2 * 3 * sizeof(Dual));
    cudaMalloc(&c->D_au1, (size_t)n_atoms * o.H * sizeof(Dual));
    cudaMalloc(&c->D_ah0, (size_t)n_atoms * o.C0 * sizeof(Dual));
    cudaMalloc(&c->D_ah1, (size_t)n_atoms * o.C1 * 3 * sizeof(Dual));
    cudaMalloc(&c->D_am2, (size_t)n_atoms * o.M2 * sizeof(Dual));
    cudaMalloc(&c->D_av2, (size_t)n_atoms * o.M2 * 3 * sizeof(Dual));

    // Precompute Hop-1 FP64 moments once (geometry is fixed!)
    int blk_a = (n_atoms + 127) / 128;
    k_hop1_pool<double><<<blk_a, 128>>>(
        n_atoms, o, c->d_row_ptr, c->d_edge_dst, c->d_edge_dx, c->d_atom_species,
        c->d_knots1, c->d_scale1, rc1, warp_r0, c->d_m, c->d_v, c->d_Q
    );
    cudaDeviceSynchronize();
    return c;
}

void cm2_destroy(CM2Ctx* c) {
    if (!c) return;
    cudaFree(c->d_row_ptr); cudaFree(c->d_edge_src); cudaFree(c->d_edge_dst);
    cudaFree(c->d_edge_dx); cudaFree(c->d_atom_species); cudaFree(c->d_atom_frame);
    cudaFree(c->d_knots1); cudaFree(c->d_scale1); cudaFree(c->d_knots2); cudaFree(c->d_scale2);
    cudaFree(c->d_theta); cudaFree(c->d_grad_theta);
    cudaFree(c->d_pred_E); cudaFree(c->d_pred_F); cudaFree(c->d_pred_V);
    cudaFree(c->d_adj_E); cudaFree(c->d_adj_F); cudaFree(c->d_adj_V);
    cudaFree(c->d_m); cudaFree(c->d_v); cudaFree(c->d_Q);
    cudaFree(c->d_u1); cudaFree(c->d_h0); cudaFree(c->d_h1);
    cudaFree(c->d_m2); cudaFree(c->d_v2);
    cudaFree(c->d_au1); cudaFree(c->d_ah0); cudaFree(c->d_ah1);
    cudaFree(c->d_am2); cudaFree(c->d_av2);
    cudaFree(c->d_am); cudaFree(c->d_av); cudaFree(c->d_aQ);
    cudaFree(c->D_edge_dx);
    cudaFree(c->D_m); cudaFree(c->D_v); cudaFree(c->D_Q);
    cudaFree(c->D_u1); cudaFree(c->D_h0); cudaFree(c->D_h1);
    cudaFree(c->D_m2); cudaFree(c->D_v2);
    cudaFree(c->D_au1); cudaFree(c->D_ah0); cudaFree(c->D_ah1);
    cudaFree(c->D_am2); cudaFree(c->D_av2);
    delete c;
}

void cm2_forward(CM2Ctx* c, const double* theta, double* pred_E, double* pred_F, double* pred_V) {
    const auto& o = c->o;
    int blk_a = (c->n_atoms + 127) / 128;
    int blk_e = (c->n_edges + 255) / 256;

    cudaMemcpy(c->d_theta, theta, (size_t)o.total_params * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(c->d_pred_E, 0, (size_t)c->n_frames * sizeof(double));
    cudaMemset(c->d_pred_F, 0, (size_t)c->n_atoms * 3 * sizeof(double));
    cudaMemset(c->d_pred_V, 0, (size_t)c->n_frames * 9 * sizeof(double));
    cudaMemset(c->d_ah0, 0, (size_t)c->n_atoms * o.C0 * sizeof(double));

    k_atom_mix1<double><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_atom_species, c->d_theta,
        c->d_m, c->d_v, c->d_Q, c->d_u1, c->d_h0, c->d_h1
    );
    k_hop2_pool<double><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_row_ptr, c->d_edge_dst, c->d_edge_dx,
        c->d_h0, c->d_h1, c->d_knots2, c->d_scale2, c->rc2, c->warp_r0,
        c->d_m2, c->d_v2
    );
    k_readout_fwd_bwd<double><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_atom_species, c->d_atom_frame, c->d_theta,
        c->d_m, c->d_u1, c->d_h1, c->d_m2, c->d_v2,
        nullptr, c->d_pred_E, nullptr,
        c->d_au1, c->d_ah1, c->d_am2, c->d_av2
    );
    if (blk_e > 0) {
        k_hop2_bwd_edge<double><<<blk_e, 256>>>(
            c->n_edges, o, c->d_edge_src, c->d_edge_dst, c->d_edge_dx, c->d_atom_frame,
            c->d_h0, c->d_h1, c->d_am2, c->d_av2, c->d_knots2, c->d_scale2, c->rc2, c->warp_r0,
            c->d_ah0, c->d_ah1, c->d_pred_F, c->d_pred_V
        );
    }
    k_atom_mix1_bwd<double><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_atom_species, c->d_atom_frame, c->d_theta,
        c->d_m, c->d_v, c->d_Q, c->d_u1, c->d_au1, c->d_ah0, c->d_ah1,
        nullptr, nullptr, c->d_am, c->d_av, c->d_aQ
    );
    if (blk_e > 0) {
        k_hop1_bwd_edge<<<blk_e, 256>>>(
            c->n_edges, o, c->d_edge_src, c->d_edge_dst, c->d_edge_dx,
            c->d_atom_species, c->d_atom_frame, c->d_am, c->d_av, c->d_aQ,
            c->d_knots1, c->d_scale1, c->rc1, c->warp_r0, c->d_pred_F, c->d_pred_V
        );
    }

    cudaMemcpy(pred_E, c->d_pred_E, (size_t)c->n_frames * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(pred_F, c->d_pred_F, (size_t)c->n_atoms * 3 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(pred_V, c->d_pred_V, (size_t)c->n_frames * 9 * sizeof(double), cudaMemcpyDeviceToHost);
}

void cm2_backward(
    CM2Ctx* c,
    const double* adj_E, const double* adj_F, const double* adj_V,
    double* grad_theta
) {
    const auto& o = c->o;
    int blk_a = (c->n_atoms + 127) / 128;
    int blk_e = (c->n_edges + 255) / 256;

    cudaMemcpy(c->d_adj_E, adj_E, (size_t)c->n_frames * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_adj_F, adj_F, (size_t)c->n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_adj_V, adj_V, (size_t)c->n_frames * 9 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(c->d_grad_theta, 0, (size_t)o.total_params * sizeof(double));
    cudaMemset(c->D_ah0, 0, (size_t)c->n_atoms * o.C0 * sizeof(Dual));

    if (blk_e > 0) {
        k_make_dual_dx<<<blk_e, 256>>>(
            c->n_edges, c->d_edge_src, c->d_edge_dst, c->d_atom_frame,
            c->d_edge_dx, c->d_adj_F, c->d_adj_V, c->D_edge_dx
        );
    }
    k_hop1_pool<Dual><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_row_ptr, c->d_edge_dst, c->D_edge_dx, c->d_atom_species,
        c->d_knots1, c->d_scale1, c->rc1, c->warp_r0, c->D_m, c->D_v, c->D_Q
    );
    k_atom_mix1<Dual><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_atom_species, c->d_theta,
        c->D_m, c->D_v, c->D_Q, c->D_u1, c->D_h0, c->D_h1
    );
    k_hop2_pool<Dual><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_row_ptr, c->d_edge_dst, c->D_edge_dx,
        c->D_h0, c->D_h1, c->d_knots2, c->d_scale2, c->rc2, c->warp_r0,
        c->D_m2, c->D_v2
    );
    k_readout_fwd_bwd<Dual><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_atom_species, c->d_atom_frame, c->d_theta,
        c->D_m, c->D_u1, c->D_h1, c->D_m2, c->D_v2,
        c->d_adj_E, nullptr, c->d_grad_theta,
        c->D_au1, c->D_ah1, c->D_am2, c->D_av2
    );
    if (blk_e > 0) {
        k_hop2_bwd_edge<Dual><<<blk_e, 256>>>(
            c->n_edges, o, c->d_edge_src, c->d_edge_dst, c->D_edge_dx, c->d_atom_frame,
            c->D_h0, c->D_h1, c->D_am2, c->D_av2, c->d_knots2, c->d_scale2, c->rc2, c->warp_r0,
            c->D_ah0, c->D_ah1, nullptr, nullptr
        );
    }
    k_atom_mix1_bwd<Dual><<<blk_a, 128>>>(
        c->n_atoms, o, c->d_atom_species, c->d_atom_frame, c->d_theta,
        c->D_m, c->D_v, c->D_Q, c->D_u1, c->D_au1, c->D_ah0, c->D_ah1,
        c->d_adj_E, c->d_grad_theta, nullptr, nullptr, nullptr
    );

    cudaMemcpy(grad_theta, c->d_grad_theta, (size_t)o.total_params * sizeof(double), cudaMemcpyDeviceToHost);
}

} // extern "C"
