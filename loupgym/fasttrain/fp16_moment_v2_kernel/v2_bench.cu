#include "v2_common.cuh"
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
    std::vector<int> src, dst, dst_sp, shift, atom_sp_off, in_off, in_edge_idx;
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
    g.src.reserve(g.E); g.dst.reserve(g.E); g.dst_sp.reserve(g.E); g.shift.reserve(g.E * 3);
    int cur = 0;
    for (int a = 0; a < N; ++a) {
        for (int sp = 0; sp < S; ++sp) {
            g.atom_sp_off[a * S + sp] = cur;
            for (int e : buckets[a * S + sp]) {
                g.src.push_back(a);
                g.dst.push_back(dst[e]);
                g.dst_sp.push_back(sp);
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
    for (int d = 0; d < 3; ++d) v[i * 3 + d] += 0.5 * dt * static_cast<double>(F[i * 3 + d]) * im;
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
    for (int d = 0; d < 3; ++d) v[i * 3 + d] += 0.5 * dt * F[i * 3 + d] * im;
}

int main(int argc, char **argv) {
    bool parity_only = false;
    int warmup = 200, block_steps = 1000, num_blocks = 5, rebuild_every = 20;
    double rc = 4.0, skin = 0.25;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (strcmp(argv[i], "--rc") == 0 && i + 1 < argc) rc = atof(argv[++i]);
        else if (strcmp(argv[i], "--skin") == 0 && i + 1 < argc) skin = atof(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) block_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) num_blocks = atoi(argv[++i]);
    }

    const int nx = parity_only ? 2 : 10, ny = nx, nz = nx;
    const double a = 3.905, L = nx * a;
    const int N = 5 * nx * ny * nz, S = 3;
    double basis[5][3] = {{0,0,0},{.5,.5,.5},{.5,.5,0},{.5,0,.5},{0,.5,.5}};
    int basis_z[5] = {0, 1, 2, 2, 2};

    std::vector<double> h_r(N * 3);
    std::vector<int> h_z(N);
    std::mt19937_64 rng(123);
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
    std::vector<double> h_W64(S * 256), h_b64(S * 256), h_p64(S * S * 4);
    std::vector<float> h_W32(S * 256), h_b32(S * 256), h_p32(S * S * 4);
    for (int i = 0; i < S * 256; ++i) {
        h_W64[i] = 0.05 * nd(rng); h_W32[i] = static_cast<float>(h_W64[i]);
        h_b64[i] = 0.05 * nd(rng); h_b32[i] = static_cast<float>(h_b64[i]);
    }
    for (int i = 0; i < S * S * 4; ++i) {
        h_p64[i] = 0.2 * nd(rng); h_p32[i] = static_cast<float>(h_p64[i]);
    }

    HostGraph g = build_cubic_candidates(N, S, h_r, h_z, L, rc + skin);
    printf("SrTiO3 %dx%dx%d: N=%d, S=%d, rc=%.2f A, skin=%.2f A, E=%d (%.2f/atom)\n",
           nx, ny, nz, N, S, rc, skin, g.E, double(g.E) / N);

    double *d_W64, *d_b64, *d_p64, *d_r, *d_v, *d_invm, *d_H;
    float *d_W32, *d_b32, *d_p32;
    int *d_z, *d_src, *d_dst, *d_dst_sp, *d_shift, *d_off, *d_inoff, *d_inidx;
    v2m::Workspace ws{};

    CUDA_CHECK(cudaMalloc(&d_W64, sizeof(double) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_b64, sizeof(double) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_p64, sizeof(double) * S * S * 4));
    CUDA_CHECK(cudaMalloc(&d_W32, sizeof(float) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_b32, sizeof(float) * S * 256));
    CUDA_CHECK(cudaMalloc(&d_p32, sizeof(float) * S * S * 4));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_v, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_invm, sizeof(double) * N));
    CUDA_CHECK(cudaMalloc(&d_H, sizeof(double) * 9));
    CUDA_CHECK(cudaMalloc(&d_z, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_src, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_dst, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_dst_sp, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_shift, sizeof(int) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&d_off, sizeof(int) * (N * S + 1)));
    CUDA_CHECK(cudaMalloc(&d_inoff, sizeof(int) * (N + 1)));
    CUDA_CHECK(cudaMalloc(&d_inidx, sizeof(int) * g.E));

    CUDA_CHECK(cudaMalloc(&ws.d_all_f32, sizeof(float) * g.E * 4));
    CUDA_CHECK(cudaMalloc(&ws.D_all_f32, sizeof(float) * N * 256));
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
    CUDA_CHECK(cudaMemcpy(d_p64, h_p64.data(), sizeof(double) * S * S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W32, h_W32.data(), sizeof(float) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b32, h_b32.data(), sizeof(float) * S * 256, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p32, h_p32.data(), sizeof(float) * S * S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_invm, h_invm.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, sizeof(double) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_src, g.src.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst_sp, g.dst_sp.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, g.atom_sp_off.data(), sizeof(int) * (N * S + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inoff, g.in_off.data(), sizeof(int) * (N + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inidx, g.in_edge_idx.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));

    v2m::ModelParams params{S, d_W32, d_b32, d_p32, d_W64, d_b64, d_p64, rc, 1.0 / rc};
    v2m::GraphCSR graph{N, S, g.E, d_src, d_dst, d_dst_sp, d_shift, d_off, d_inoff, d_inidx};

    // 1. Engine-to-FP64-reference parity check
    float E_tc; double E_ref;
    std::vector<float> F_tc(N * 3); std::vector<double> F_ref(N * 3);
    v2m::launch_v2_tc(params, graph, d_r, d_H, d_z, ws);
    v2m::launch_v2_ref64(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_tc, ws.E_out_f32, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&E_ref, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_tc.data(), ws.F_out_f32, sizeof(float) * N * 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_ref.data(), ws.F_out_f64, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));
    double sse = 0.0, f_rms_ref = 0.0;
    for (int i = 0; i < N * 3; ++i) {
        double d = F_tc[i] - F_ref[i];
        sse += d * d;
        f_rms_ref += F_ref[i] * F_ref[i];
    }
    double f_rmse_mev = std::sqrt(sse / (N * 3)) * 1000.0;
    f_rms_ref = std::sqrt(f_rms_ref / (N * 3));
    printf("v2 1-term HMMA vs FP64 Ref: |dE/N|=%.4f meV/atom, F_RMSE=%.4f meV/A (ref F_RMS=%.3f eV/A)\n",
           std::abs(E_tc - E_ref) / N * 1000.0, f_rmse_mev, f_rms_ref);

    if (parity_only) {
        // Finite-difference conservative force check on 6 coordinates
        double eps = 1e-6, max_fd_err = 0.0;
        for (int coord = 0; coord < 6; ++coord) {
            std::vector<double> r_p = h_r, r_m = h_r;
            r_p[coord] += eps; r_m[coord] -= eps;
            double Ep, Em;
            CUDA_CHECK(cudaMemcpy(d_r, r_p.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
            v2m::launch_v2_ref64(params, graph, d_r, d_H, d_z, ws);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&Ep, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(d_r, r_m.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
            v2m::launch_v2_ref64(params, graph, d_r, d_H, d_z, ws);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&Em, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
            double f_fd = -(Ep - Em) / (2.0 * eps);
            max_fd_err = std::max(max_fd_err, std::abs(f_fd - F_ref[coord]));
        }
        printf("Conservative FD check (F = -dE/dr): max|F_analytic - F_FD| = %.3e eV/A\n", max_fd_err);
        return (max_fd_err < 1e-8 && f_rmse_mev < 0.75) ? 0 : 1;
    }

    for (int s = 0; s < warmup; ++s) {
        v2m::launch_v2_tc(params, graph, d_r, d_H, d_z, ws);
        v2m::launch_v2_ref64(params, graph, d_r, d_H, d_z, ws);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto time_fixed = [&](int mode, int steps) -> double {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0));
        for (int s = 0; s < steps; ++s) {
            if (mode == 0) v2m::launch_v2_tc(params, graph, d_r, d_H, d_z, ws);
            else v2m::launch_v2_ref64(params, graph, d_r, d_H, d_z, ws);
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
            if (mode == 0) v2m::launch_v2_tc(params, graph, d_r, d_H, d_z, ws);
            else v2m::launch_v2_ref64(params, graph, d_r, d_H, d_z, ws);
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

    printf("\n=== 5,000-atom SrTiO3 FastMoment-HMMA v2 ABBA (%d blocks x %d steps) ===\n", num_blocks, block_steps);
    summarize("v2 1-term HMMA (fixed)", tc_fixed);
    summarize("v2 FP64 Reference (fixed)", ref_fixed);
    summarize("v2 1-term HMMA (full)", tc_full);
    summarize("v2 FP64 Reference (full)", ref_full);
    return 0;
}
