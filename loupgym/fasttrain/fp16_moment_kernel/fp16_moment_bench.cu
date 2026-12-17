#include "fp16_moment_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

struct HostGraph {
    int N, S, E;
    std::vector<int> dst, shift, atom_sp_off, in_off, in_edge_idx;
};

static HostGraph build_csr_graph(
    int N, int S, const std::vector<int> &z,
    const std::vector<int> &src, const std::vector<int> &dst,
    const std::vector<int> &shift) {
    HostGraph g;
    g.N = N; g.S = S; g.E = static_cast<int>(src.size());
    std::vector<std::vector<int>> buckets(N * S);
    for (int e = 0; e < g.E; ++e) buckets[src[e] * S + z[dst[e]]].push_back(e);

    g.atom_sp_off.resize(N * S + 1, 0);
    g.dst.reserve(g.E);
    g.shift.reserve(g.E * 3);
    int cur = 0;
    for (int a = 0; a < N; ++a) {
        for (int sp = 0; sp < S; ++sp) {
            g.atom_sp_off[a * S + sp] = cur;
            for (int e : buckets[a * S + sp]) {
                g.dst.push_back(dst[e]);
                g.shift.push_back(shift[e * 3 + 0]);
                g.shift.push_back(shift[e * 3 + 1]);
                g.shift.push_back(shift[e * 3 + 2]);
                cur++;
            }
        }
    }
    g.atom_sp_off[N * S] = cur;

    std::vector<std::vector<int>> in_buckets(N);
    for (int e = 0; e < g.E; ++e) in_buckets[g.dst[e]].push_back(e);
    g.in_off.resize(N + 1, 0);
    g.in_edge_idx.reserve(g.E);
    int in_cur = 0;
    for (int a = 0; a < N; ++a) {
        g.in_off[a] = in_cur;
        for (int e : in_buckets[a]) { g.in_edge_idx.push_back(e); in_cur++; }
    }
    g.in_off[N] = in_cur;
    return g;
}

static HostGraph build_cubic_candidates(
    int N, int S, const std::vector<double> &r, const std::vector<int> &z,
    double L, double radius) {
    int nc = std::max(1, static_cast<int>(std::floor(L / radius)));
    double cell_len = L / nc;
    std::vector<std::vector<int>> cells(nc * nc * nc);
    for (int i = 0; i < N; ++i) {
        int cx = ((static_cast<int>(std::floor(r[i * 3 + 0] / cell_len)) % nc) + nc) % nc;
        int cy = ((static_cast<int>(std::floor(r[i * 3 + 1] / cell_len)) % nc) + nc) % nc;
        int cz = ((static_cast<int>(std::floor(r[i * 3 + 2] / cell_len)) % nc) + nc) % nc;
        cells[(cx * nc + cy) * nc + cz].push_back(i);
    }
    double r2 = radius * radius;
    std::vector<int> src, dst, shift;
    src.reserve(N * 40); dst.reserve(N * 40); shift.reserve(N * 120);
    for (int i = 0; i < N; ++i) {
        double rx = r[i * 3 + 0], ry = r[i * 3 + 1], rz = r[i * 3 + 2];
        int cx = ((static_cast<int>(std::floor(rx / cell_len)) % nc) + nc) % nc;
        int cy = ((static_cast<int>(std::floor(ry / cell_len)) % nc) + nc) % nc;
        int cz = ((static_cast<int>(std::floor(rz / cell_len)) % nc) + nc) % nc;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = cx + dx, sx = 0;
            if (nx < 0) { nx += nc; sx = -1; } else if (nx >= nc) { nx -= nc; sx = 1; }
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = cy + dy, sy = 0;
                if (ny < 0) { ny += nc; sy = -1; } else if (ny >= nc) { ny -= nc; sy = 1; }
                for (int dz = -1; dz <= 1; ++dz) {
                    int nz = cz + dz, sz = 0;
                    if (nz < 0) { nz += nc; sz = -1; } else if (nz >= nc) { nz -= nc; sz = 1; }
                    for (int j : cells[(nx * nc + ny) * nc + nz]) {
                        if (i == j && sx == 0 && sy == 0 && sz == 0) continue;
                        double d0 = r[j * 3 + 0] - rx + sx * L;
                        double d1 = r[j * 3 + 1] - ry + sy * L;
                        double d2 = r[j * 3 + 2] - rz + sz * L;
                        if (d0 * d0 + d1 * d1 + d2 * d2 < r2) {
                            src.push_back(i); dst.push_back(j);
                            shift.push_back(sx); shift.push_back(sy); shift.push_back(sz);
                        }
                    }
                }
            }
        }
    }
    return build_csr_graph(N, S, z, src, dst, shift);
}

__global__ void vv_step1_f32(int N, double dt, double *r, double *v, const float *F, const double *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        double vel = v[i * 3 + d] + 0.5 * dt * static_cast<double>(F[i * 3 + d]) * im;
        v[i * 3 + d] = vel;
        r[i * 3 + d] += dt * vel;
    }
}

__global__ void vv_step2_f32(int N, double dt, double *v, const float *F, const double *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        v[i * 3 + d] += 0.5 * dt * static_cast<double>(F[i * 3 + d]) * im;
    }
}

__global__ void vv_step1_f64(int N, double dt, double *r, double *v, const double *F, const double *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        double vel = v[i * 3 + d] + 0.5 * dt * F[i * 3 + d] * im;
        v[i * 3 + d] = vel;
        r[i * 3 + d] += dt * vel;
    }
}

__global__ void vv_step2_f64(int N, double dt, double *v, const double *F, const double *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        v[i * 3 + d] += 0.5 * dt * F[i * 3 + d] * im;
    }
}

extern "C" int fp16m_eval_ctypes(
    int mode, // 0 = FP16 TC SplitWeights, 1 = FP64 ref
    int N, int S, int E, double rc,
    const double *h_W, const double *h_b,
    const double *h_r, const double *h_H, const int *h_z,
    const int *h_src, const int *h_dst, const int *h_shift,
    double *h_E_out, double *h_F_out, double *h_virial_out) {

    std::vector<int> vz(h_z, h_z + N), vsrc(h_src, h_src + E), vdst(h_dst, h_dst + E), vshift(h_shift, h_shift + E * 3);
    HostGraph g = build_csr_graph(N, S, vz, vsrc, vdst, vshift);

    std::vector<float> h_Wf(S * 256), h_bf(S * 256);
    for (int i = 0; i < S * 256; ++i) { h_Wf[i] = static_cast<float>(h_W[i]); h_bf[i] = static_cast<float>(h_b[i]); }

    double *d_W64, *d_b64, *d_r, *d_H;
    float *d_W32, *d_b32;
    int *d_z, *d_dst, *d_shift, *d_off, *d_inoff, *d_inidx;
    fp16m::Workspace ws{};

    CUDA_CHECK(cudaMalloc(&d_W64, sizeof(double) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_b64, sizeof(double) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_W32, sizeof(float) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_b32, sizeof(float) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_H, sizeof(double) * 9));
    CUDA_CHECK(cudaMalloc(&d_z, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_dst, sizeof(int) * std::max(1, g.E)));
    CUDA_CHECK(cudaMalloc(&d_shift, sizeof(int) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&d_off, sizeof(int) * (N * S + 1)));
    CUDA_CHECK(cudaMalloc(&d_inoff, sizeof(int) * (N + 1)));
    CUDA_CHECK(cudaMalloc(&d_inidx, sizeof(int) * std::max(1, g.E)));

    CUDA_CHECK(cudaMalloc(&ws.g_all_f32, sizeof(float) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&ws.F_out_f32, sizeof(float) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.totals_f32, sizeof(float) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.E_out_f32, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out_f32, sizeof(float) * 9));
    CUDA_CHECK(cudaMalloc(&ws.g_all_f64, sizeof(double) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&ws.F_out_f64, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.totals_f64, sizeof(double) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.E_out_f64, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out_f64, sizeof(double) * 9));

    CUDA_CHECK(cudaMemcpy(d_W64, h_W, sizeof(double) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b64, h_b, sizeof(double) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W32, h_Wf.data(), sizeof(float) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b32, h_bf.data(), sizeof(float) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r, sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, sizeof(double) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z, sizeof(int) * N, cudaMemcpyHostToDevice));
    if (g.E > 0) {
        CUDA_CHECK(cudaMemcpy(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inidx, g.in_edge_idx.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_off, g.atom_sp_off.data(), sizeof(int) * (N * S + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inoff, g.in_off.data(), sizeof(int) * (N + 1), cudaMemcpyHostToDevice));

    fp16m::ModelParams params{S, d_W64, d_b64, d_W32, d_b32, rc, 1.0 / rc};
    fp16m::GraphCSR graph{N, S, g.E, d_dst, d_shift, d_off, d_inoff, d_inidx};

    if (mode == 0) {
        fp16m::launch_fp16m_tc(params, graph, d_r, d_H, d_z, ws);
        CUDA_CHECK(cudaDeviceSynchronize());
        float ef, vf[9];
        std::vector<float> ff(N * 3);
        CUDA_CHECK(cudaMemcpy(&ef, ws.E_out_f32, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ff.data(), ws.F_out_f32, sizeof(float) * N * 3, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vf, ws.virial_out_f32, sizeof(float) * 9, cudaMemcpyDeviceToHost));
        *h_E_out = ef;
        for (int i = 0; i < N * 3; ++i) h_F_out[i] = ff[i];
        for (int i = 0; i < 9; ++i) h_virial_out[i] = vf[i];
    } else {
        fp16m::launch_fp16m_ref64(params, graph, d_r, d_H, d_z, ws);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_E_out, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_F_out, ws.F_out_f64, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_virial_out, ws.virial_out_f64, sizeof(double) * 9, cudaMemcpyDeviceToHost));
    }

    cudaFree(d_W64); cudaFree(d_b64); cudaFree(d_W32); cudaFree(d_b32);
    cudaFree(d_r); cudaFree(d_H); cudaFree(d_z);
    cudaFree(d_dst); cudaFree(d_shift); cudaFree(d_off); cudaFree(d_inoff); cudaFree(d_inidx);
    cudaFree(ws.g_all_f32); cudaFree(ws.F_out_f32); cudaFree(ws.totals_f32); cudaFree(ws.E_out_f32); cudaFree(ws.virial_out_f32);
    cudaFree(ws.g_all_f64); cudaFree(ws.F_out_f64); cudaFree(ws.totals_f64); cudaFree(ws.E_out_f64); cudaFree(ws.virial_out_f64);
    return 0;
}

#ifdef FP16M_BUILD_BENCH
int main(int argc, char **argv) {
    int warmup = 200, block_steps = 1000, num_blocks = 5, rebuild_every = 20;
    double rc = 4.0, skin = 0.25;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--rc") == 0 && i + 1 < argc) rc = atof(argv[++i]);
        else if (strcmp(argv[i], "--skin") == 0 && i + 1 < argc) skin = atof(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) block_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) num_blocks = atoi(argv[++i]);
    }

    const int nx = 10, ny = 10, nz = 10;
    const double a = 3.905, L = nx * a;
    const int N = 5 * nx * ny * nz, S = 3;
    double basis[5][3] = {{0,0,0},{.5,.5,.5},{.5,.5,0},{.5,0,.5},{0,.5,.5}};
    int basis_z[5] = {0, 1, 2, 2, 2};

    std::vector<double> h_r(N * 3);
    std::vector<int> h_z(N);
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    int idx = 0;
    for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < ny; ++iy)
            for (int iz = 0; iz < nz; ++iz)
                for (int b = 0; b < 5; ++b) {
                    h_r[idx * 3 + 0] = (ix + basis[b][0]) * a + 0.05 * nd(rng);
                    h_r[idx * 3 + 1] = (iy + basis[b][1]) * a + 0.05 * nd(rng);
                    h_r[idx * 3 + 2] = (iz + basis[b][2]) * a + 0.05 * nd(rng);
                    h_z[idx] = basis_z[b];
                    idx++;
                }

    double h_H[9] = {L, 0, 0, 0, L, 0, 0, 0, L};
    std::vector<double> h_W64(S * 256), h_b64(S * 256, 0.0);
    std::vector<float> h_W32(S * 256), h_b32(S * 256, 0.0f);
    for (int i = 0; i < S * 256; ++i) { h_W64[i] = 0.32 * nd(rng); h_W32[i] = static_cast<float>(h_W64[i]); }
    for (int sp = 0; sp < S; ++sp) {
        for (int r16 = 0; r16 < 16; ++r16) {
            double b0 = 0.25 * nd(rng), b1 = 0.12 * nd(rng);
            h_b64[sp * 256 + r16 * 16 + 0] = b0;
            h_b64[sp * 256 + r16 * 16 + 5] = b1;
            h_b64[sp * 256 + r16 * 16 + 10] = b1;
            h_b64[sp * 256 + r16 * 16 + 15] = b1;
            h_b32[sp * 256 + r16 * 16 + 0] = static_cast<float>(b0);
            h_b32[sp * 256 + r16 * 16 + 5] = static_cast<float>(b1);
            h_b32[sp * 256 + r16 * 16 + 10] = static_cast<float>(b1);
            h_b32[sp * 256 + r16 * 16 + 15] = static_cast<float>(b1);
        }
    }

    HostGraph g = build_cubic_candidates(N, S, h_r, h_z, L, rc + skin);
    printf("SrTiO3 10x10x10: N=%d, S=%d, rc=%.2f A, skin=%.2f A, E=%d (%.2f/atom)\n",
           N, S, rc, skin, g.E, double(g.E) / N);

    double *d_W64, *d_b64, *d_r, *d_v, *d_invm, *d_H;
    float *d_W32, *d_b32;
    int *d_z, *d_dst, *d_shift, *d_off, *d_inoff, *d_inidx;
    fp16m::Workspace ws{};

    CUDA_CHECK(cudaMalloc(&d_W64, sizeof(double) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_b64, sizeof(double) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_W32, sizeof(float) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_b32, sizeof(float) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_v, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_invm, sizeof(double) * N));
    CUDA_CHECK(cudaMalloc(&d_H, sizeof(double) * 9));
    CUDA_CHECK(cudaMalloc(&d_z, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_dst, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_shift, sizeof(int) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&d_off, sizeof(int) * (N * S + 1)));
    CUDA_CHECK(cudaMalloc(&d_inoff, sizeof(int) * (N + 1)));
    CUDA_CHECK(cudaMalloc(&d_inidx, sizeof(int) * g.E));

    CUDA_CHECK(cudaMalloc(&ws.g_all_f32, sizeof(float) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&ws.F_out_f32, sizeof(float) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.totals_f32, sizeof(float) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.E_out_f32, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out_f32, sizeof(float) * 9));
    CUDA_CHECK(cudaMalloc(&ws.g_all_f64, sizeof(double) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&ws.F_out_f64, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.totals_f64, sizeof(double) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.E_out_f64, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out_f64, sizeof(double) * 9));

    std::vector<double> h_v(N * 3, 0.0), h_invm(N, 1.0 / 50.0);
    CUDA_CHECK(cudaMemcpy(d_W64, h_W64.data(), sizeof(double) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b64, h_b64.data(), sizeof(double) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W32, h_W32.data(), sizeof(float) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b32, h_b32.data(), sizeof(float) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_invm, h_invm.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, sizeof(double) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, g.atom_sp_off.data(), sizeof(int) * (N * S + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inoff, g.in_off.data(), sizeof(int) * (N + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inidx, g.in_edge_idx.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));

    fp16m::ModelParams params{S, d_W64, d_b64, d_W32, d_b32, rc, 1.0 / rc};
    fp16m::GraphCSR graph{N, S, g.E, d_dst, d_shift, d_off, d_inoff, d_inidx};

    // Parity check between FP16 TC SplitWeights and FP64 ref
    float E_tc; double E_ref;
    std::vector<float> F_tc(N * 3); std::vector<double> F_ref(N * 3);
    fp16m::launch_fp16m_tc(params, graph, d_r, d_H, d_z, ws);
    fp16m::launch_fp16m_ref64(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_tc, ws.E_out_f32, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&E_ref, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_tc.data(), ws.F_out_f32, sizeof(float) * N * 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_ref.data(), ws.F_out_f64, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));
    double sse = 0.0;
    for (int i = 0; i < N * 3; ++i) { double d = F_tc[i] - F_ref[i]; sse += d * d; }
    double f_rmse_mev = std::sqrt(sse / (N * 3)) * 1000.0;
    printf("FP16 TC SplitWeights vs FP64 Ref (5000 atoms): |dE/N|=%.4f meV/atom, F_RMSE=%.4f meV/A\n",
           std::abs(E_tc - E_ref) / N * 1000.0, f_rmse_mev);

    for (int s = 0; s < warmup; ++s) {
        fp16m::launch_fp16m_tc(params, graph, d_r, d_H, d_z, ws);
        fp16m::launch_fp16m_ref64(params, graph, d_r, d_H, d_z, ws);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto time_fixed = [&](int mode, int steps) -> double {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0));
        for (int s = 0; s < steps; ++s) {
            if (mode == 0) fp16m::launch_fp16m_tc(params, graph, d_r, d_H, d_z, ws);
            else fp16m::launch_fp16m_ref64(params, graph, d_r, d_H, d_z, ws);
        }
        CUDA_CHECK(cudaEventRecord(t1)); CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms);
    };

    auto time_full = [&](int mode, int steps) -> double {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
        int threads = 128, blocks = (N + threads - 1) / threads;
        CUDA_CHECK(cudaEventRecord(t0));
        for (int s = 0; s < steps; ++s) {
            if (mode == 0) vv_step1_f32<<<blocks, threads>>>(N, 0.0, d_r, d_v, ws.F_out_f32, d_invm);
            else vv_step1_f64<<<blocks, threads>>>(N, 0.0, d_r, d_v, ws.F_out_f64, d_invm);
            if (s > 0 && (s % rebuild_every == 0)) {
                CUDA_CHECK(cudaMemcpyAsync(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
            }
            if (mode == 0) fp16m::launch_fp16m_tc(params, graph, d_r, d_H, d_z, ws);
            else fp16m::launch_fp16m_ref64(params, graph, d_r, d_H, d_z, ws);
            if (mode == 0) vv_step2_f32<<<blocks, threads>>>(N, 0.0, d_v, ws.F_out_f32, d_invm);
            else vv_step2_f64<<<blocks, threads>>>(N, 0.0, d_v, ws.F_out_f64, d_invm);
        }
        CUDA_CHECK(cudaEventRecord(t1)); CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms);
    };

    std::vector<double> tc_fixed, ref_fixed, tc_full, ref_full;
    int order[4] = {0, 1, 1, 0};
    for (int b = 0; b < num_blocks; ++b) {
        int m0 = order[(2 * b) % 4], m1 = order[(2 * b + 1) % 4];
        double ta = time_fixed(m0, block_steps), tb = time_fixed(m1, block_steps);
        if (m0 == 0) { tc_fixed.push_back(ta); ref_fixed.push_back(tb); }
        else { ref_fixed.push_back(ta); tc_fixed.push_back(tb); }

        double fa = time_full(m0, block_steps), fb = time_full(m1, block_steps);
        if (m0 == 0) { tc_full.push_back(fa); ref_full.push_back(fb); }
        else { ref_full.push_back(fa); tc_full.push_back(fb); }
    }

    auto summarize = [&](const char *label, std::vector<double> &v) {
        std::sort(v.begin(), v.end());
        double med_ms = v[v.size() / 2];
        double ns_per_atom_step = (med_ms * 1e6) / (double(block_steps) * double(N));
        double steps_per_s = (double(block_steps) * 1000.0) / med_ms;
        printf("%-30s | med_ms=%8.2f | ns/atom-step=%7.2f | steps/s=%8.2f\n",
               label, med_ms, ns_per_atom_step, steps_per_s);
    };

    printf("\n=== 5,000-atom SrTiO3 FP16 Moments ABBA (%d blocks x %d steps) ===\n", num_blocks, block_steps);
    summarize("FP16 TC SplitWeights (fixed)", tc_fixed);
    summarize("FP64 Reference (fixed)", ref_fixed);
    summarize("FP16 TC SplitWeights (full)", tc_full);
    summarize("FP64 Reference (full)", ref_full);
    return 0;
}
#endif
