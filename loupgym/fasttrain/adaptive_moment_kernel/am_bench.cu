#include "am_common.cuh"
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
    std::vector<int> src, dst, dst_sp, shift, dst_packed, shift_packed, atom_sp_off, in_off, in_edge_idx;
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
    g.dst_packed.reserve(g.E); g.shift_packed.reserve(g.E);
    int cur = 0;
    for (int a = 0; a < N; ++a) {
        for (int sp = 0; sp < S; ++sp) {
            g.atom_sp_off[a * S + sp] = cur;
            for (int e : buckets[a * S + sp]) {
                g.src.push_back(a);
                g.dst.push_back(dst[e]);
                g.dst_sp.push_back(sp);
                int s0 = shift[e * 3 + 0], s1 = shift[e * 3 + 1], s2 = shift[e * 3 + 2];
                g.shift.push_back(s0);
                g.shift.push_back(s1);
                g.shift.push_back(s2);
                g.dst_packed.push_back((sp << 28) | dst[e]);
                g.shift_packed.push_back((s0 & 0xff) | ((s1 & 0xff) << 8) | ((s2 & 0xff) << 16));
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

int main(int argc, char **argv) {
    bool parity_only = false;
    int warmup = 200, block_steps = 1000, num_blocks = 5;
    double rc = 4.25, skin = 0.25;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (strcmp(argv[i], "--rc") == 0 && i + 1 < argc) rc = atof(argv[++i]);
        else if (strcmp(argv[i], "--skin") == 0 && i + 1 < argc) skin = atof(argv[++i]);
    }

    const int nx = parity_only ? 2 : 10, ny = nx, nz = nx;
    const double a = 3.905, L_box = nx * a, L_scale = 4.0;
    const int N = 5 * nx * ny * nz, S = 3;
    double basis[5][3] = {{0,0,0},{.5,.5,.5},{.5,.5,0},{.5,0,.5},{0,.5,.5}};
    int basis_z[5] = {0, 1, 2, 2, 2};

    std::vector<double> h_r(N * 3);
    std::vector<int> h_z(N);
    std::mt19937_64 rng(777);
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

    double h_H[9] = {L_box, 0, 0, 0, L_box, 0, 0, 0, L_box};
    // Pair-specific knots (Page 4-5): Ti-O (2.16, 2.47, 2.97, 4.25) A, etc.
    double R_knots[4] = {2.16, 2.47, 2.97, rc};
    std::vector<double> h_o64(S * S, 0.2), h_b64(S * S * 4), h_d64(S * S * 4);
    std::vector<float> h_o32(S * S, 0.2f), h_b32(S * S * 4), h_d32(S * S * 4);
    for (int c = 0; c < S; ++c) {
        for (int sp = 0; sp < S; ++sp) {
            for (int k = 0; k < 4; ++k) {
                double alpha = (R_knots[k] / L_scale) * (R_knots[k] / L_scale);
                double da = std::pow(2.0, std::round(-3.0 * std::log2(alpha)));
                h_b64[(c * S + sp) * 4 + k] = alpha - h_o64[c * S + sp];
                h_d64[(c * S + sp) * 4 + k] = da;
                h_b32[(c * S + sp) * 4 + k] = static_cast<float>(alpha - h_o64[c * S + sp]);
                h_d32[(c * S + sp) * 4 + k] = static_cast<float>(da);
            }
        }
    }

    std::vector<double> h_c64(S * 12), h_K0_64(S * 144), h_K1_64(S * 144), h_K2_64(S * 144);
    std::vector<float> h_c32(S * 12), h_K0_32(S * 144), h_K1_32(S * 144), h_K2_32(S * 144);
    for (int i = 0; i < S * 12; ++i) { h_c64[i] = 0.05 * nd(rng); h_c32[i] = static_cast<float>(h_c64[i]); }
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < 12; ++i) {
            for (int j = i; j < 12; ++j) {
                double v0 = 0.01 * nd(rng), v1 = 0.01 * nd(rng), v2 = 0.01 * nd(rng);
                h_K0_64[s * 144 + i * 12 + j] = h_K0_64[s * 144 + j * 12 + i] = v0;
                h_K1_64[s * 144 + i * 12 + j] = h_K1_64[s * 144 + j * 12 + i] = v1;
                h_K2_64[s * 144 + i * 12 + j] = h_K2_64[s * 144 + j * 12 + i] = v2;
                h_K0_32[s * 144 + i * 12 + j] = h_K0_32[s * 144 + j * 12 + i] = static_cast<float>(v0);
                h_K1_32[s * 144 + i * 12 + j] = h_K1_32[s * 144 + j * 12 + i] = static_cast<float>(v1);
                h_K2_32[s * 144 + i * 12 + j] = h_K2_32[s * 144 + j * 12 + i] = static_cast<float>(v2);
            }
        }
    }

    HostGraph g = build_cubic_candidates(N, S, h_r, h_z, L_box, rc + skin);
    printf("Adaptive Moment SrTiO3 %dx%dx%d: N=%d, S=%d, rc=%.2f A, skin=%.2f A, E=%d (%.2f/atom)\n",
           nx, ny, nz, N, S, rc, skin, g.E, double(g.E) / N);

    double *d_o64, *d_b64, *d_d64, *d_c64, *d_K0_64, *d_K1_64, *d_K2_64, *d_r, *d_H;
    float *d_o32, *d_b32, *d_d32, *d_c32, *d_K0_32, *d_K1_32, *d_K2_32, *d_r32, *d_H32;
    int *d_z, *d_src, *d_dst, *d_dst_sp, *d_shift, *d_dst_pk, *d_sh_pk, *d_off, *d_inoff, *d_inidx;
    am::Workspace ws{};

    CUDA_CHECK(cudaMalloc(&d_o64, sizeof(double) * S * S));
    CUDA_CHECK(cudaMalloc(&d_b64, sizeof(double) * S * S * 4));
    CUDA_CHECK(cudaMalloc(&d_d64, sizeof(double) * S * S * 4));
    CUDA_CHECK(cudaMalloc(&d_c64, sizeof(double) * S * 12));
    CUDA_CHECK(cudaMalloc(&d_K0_64, sizeof(double) * S * 144));
    CUDA_CHECK(cudaMalloc(&d_K1_64, sizeof(double) * S * 144));
    CUDA_CHECK(cudaMalloc(&d_K2_64, sizeof(double) * S * 144));
    CUDA_CHECK(cudaMalloc(&d_o32, sizeof(float) * S * S));
    CUDA_CHECK(cudaMalloc(&d_b32, sizeof(float) * S * S * 4));
    CUDA_CHECK(cudaMalloc(&d_d32, sizeof(float) * S * S * 4));
    CUDA_CHECK(cudaMalloc(&d_c32, sizeof(float) * S * 12));
    CUDA_CHECK(cudaMalloc(&d_K0_32, sizeof(float) * S * 144));
    CUDA_CHECK(cudaMalloc(&d_K1_32, sizeof(float) * S * 144));
    CUDA_CHECK(cudaMalloc(&d_K2_32, sizeof(float) * S * 144));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_H, sizeof(double) * 9));
    CUDA_CHECK(cudaMalloc(&d_r32, sizeof(float) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_H32, sizeof(float) * 9));
    CUDA_CHECK(cudaMalloc(&d_z, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_src, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_dst, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_dst_sp, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_shift, sizeof(int) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&d_dst_pk, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_sh_pk, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_off, sizeof(int) * (N * S + 1)));
    CUDA_CHECK(cudaMalloc(&d_inoff, sizeof(int) * (N + 1)));
    CUDA_CHECK(cudaMalloc(&d_inidx, sizeof(int) * g.E));

    CUDA_CHECK(cudaMalloc(&ws.x_t_all_f32, sizeof(float) * g.E * 4));
    CUDA_CHECK(cudaMalloc(&ws.D_all_f32, sizeof(float) * N * 192));
    CUDA_CHECK(cudaMalloc(&ws.g_all_f32, sizeof(float) * g.E * 4));
    CUDA_CHECK(cudaMalloc(&ws.F_out_f32, sizeof(float) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.totals_f32, sizeof(float) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.E_out_f32, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out_f32, sizeof(float) * 9));
    CUDA_CHECK(cudaMalloc(&ws.g_all_f64, sizeof(double) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&ws.F_out_f64, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.totals_f64, sizeof(double) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.E_out_f64, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out_f64, sizeof(double) * 9));

    CUDA_CHECK(cudaMemcpy(d_o64, h_o64.data(), sizeof(double) * S * S, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b64, h_b64.data(), sizeof(double) * S * S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d64, h_d64.data(), sizeof(double) * S * S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c64, h_c64.data(), sizeof(double) * S * 12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K0_64, h_K0_64.data(), sizeof(double) * S * 144, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K1_64, h_K1_64.data(), sizeof(double) * S * 144, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K2_64, h_K2_64.data(), sizeof(double) * S * 144, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_o32, h_o32.data(), sizeof(float) * S * S, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b32, h_b32.data(), sizeof(float) * S * S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d32, h_d32.data(), sizeof(float) * S * S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c32, h_c32.data(), sizeof(float) * S * 12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K0_32, h_K0_32.data(), sizeof(float) * S * 144, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K1_32, h_K1_32.data(), sizeof(float) * S * 144, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K2_32, h_K2_32.data(), sizeof(float) * S * 144, cudaMemcpyHostToDevice));
    std::vector<float> h_r32(N * 3), h_H32(9);
    for (int i = 0; i < N * 3; ++i) h_r32[i] = static_cast<float>(h_r[i]);
    for (int i = 0; i < 9; ++i) h_H32[i] = static_cast<float>(h_H[i]);
    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, sizeof(double) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r32, h_r32.data(), sizeof(float) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H32, h_H32.data(), sizeof(float) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_src, g.src.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst_sp, g.dst_sp.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst_pk, g.dst_packed.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_pk, g.shift_packed.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, g.atom_sp_off.data(), sizeof(int) * (N * S + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inoff, g.in_off.data(), sizeof(int) * (N + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inidx, g.in_edge_idx.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));

    am::ModelParams params{S, L_scale, 1.0 / L_scale, d_o32, d_b32, d_d32, d_c32, d_K0_32, d_K1_32, d_K2_32,
                           d_o64, d_b64, d_d64, d_c64, d_K0_64, d_K1_64, d_K2_64};
    am::GraphCSR graph{N, S, g.E, d_src, d_dst, d_dst_sp, d_shift, d_dst_pk, d_sh_pk, d_off, d_inoff, d_inidx};

    double E_ref; float E_1t, E_3t;
    std::vector<double> F_ref(N * 3);
    std::vector<float> F_1t(N * 3), F_3t(N * 3);
    am::launch_am_ref64(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_ref, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_ref.data(), ws.F_out_f64, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));

    am::launch_am_tc_1term(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_1t, ws.E_out_f32, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_1t.data(), ws.F_out_f32, sizeof(float) * N * 3, cudaMemcpyDeviceToHost));

    am::launch_am_tc_3term(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_3t, ws.E_out_f32, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_3t.data(), ws.F_out_f32, sizeof(float) * N * 3, cudaMemcpyDeviceToHost));

    am::launch_am_ultra(params, graph, d_r32, d_H32, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    float E_fast; std::vector<float> F_fast(N * 3);
    CUDA_CHECK(cudaMemcpy(&E_fast, ws.E_out_f32, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_fast.data(), ws.F_out_f32, sizeof(float) * N * 3, cudaMemcpyDeviceToHost));

    auto rmse = [&](const std::vector<float> &F) {
        double s = 0.0;
        for (int i = 0; i < N * 3; ++i) { double d = F[i] - F_ref[i]; s += d * d; }
        return std::sqrt(s / (N * 3)) * 1000.0;
    };
    printf("Adaptive Ultra (FP32, 0-g_all) vs FP64 Ref: |dE/N|=%.4f meV/at, F_RMSE=%.4f meV/A\n", std::abs(E_fast - E_ref) / N * 1000.0, rmse(F_fast));

    if (parity_only) {
        double eps = 1e-6, max_fd_err = 0.0;
        for (int coord = 0; coord < 6; ++coord) {
            std::vector<double> rp = h_r, rm = h_r;
            rp[coord] += eps; rm[coord] -= eps;
            double Ep, Em;
            CUDA_CHECK(cudaMemcpy(d_r, rp.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
            am::launch_am_ref64(params, graph, d_r, d_H, d_z, ws);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&Ep, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(d_r, rm.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
            am::launch_am_ref64(params, graph, d_r, d_H, d_z, ws);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&Em, ws.E_out_f64, sizeof(double), cudaMemcpyDeviceToHost));
            max_fd_err = std::max(max_fd_err, std::abs(-(Ep - Em) / (2.0 * eps) - F_ref[coord]));
        }
        printf("Conservative FD check (F = -dE/dr): max|F_analytic - F_FD| = %.3e eV/A\n", max_fd_err);
        return (max_fd_err < 1e-8) ? 0 : 1;
    }

    // Capture CUDA Graph for am_ultra
    cudaStream_t cap_stream;
    CUDA_CHECK(cudaStreamCreate(&cap_stream));
    cudaGraph_t cu_graph;
    cudaGraphExec_t cu_graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    am::launch_am_ultra(params, graph, d_r32, d_H32, d_z, ws, cap_stream);
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &cu_graph));
    CUDA_CHECK(cudaGraphInstantiate(&cu_graph_exec, cu_graph, nullptr, nullptr, 0));

    for (int s = 0; s < warmup; ++s) {
        am::launch_am_ultra(params, graph, d_r32, d_H32, d_z, ws, cap_stream);
        CUDA_CHECK(cudaGraphLaunch(cu_graph_exec, cap_stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    auto time_mode = [&](int mode) -> double {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0, cap_stream));
        for (int s = 0; s < block_steps; ++s) {
            if (mode == 0) CUDA_CHECK(cudaGraphLaunch(cu_graph_exec, cap_stream));
            else if (mode == 1) am::launch_am_ultra(params, graph, d_r32, d_H32, d_z, ws, cap_stream);
            else am::launch_am_tc_1term(params, graph, d_r, d_H, d_z, ws, cap_stream);
        }
        CUDA_CHECK(cudaEventRecord(t1, cap_stream)); CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms);
    };

    std::vector<double> t_graph, t_ultra, t_1t;
    for (int b = 0; b < num_blocks; ++b) {
        if (b % 2 == 0) { t_graph.push_back(time_mode(0)); t_ultra.push_back(time_mode(1)); t_1t.push_back(time_mode(2)); }
        else { t_1t.push_back(time_mode(2)); t_ultra.push_back(time_mode(1)); t_graph.push_back(time_mode(0)); }
    }

    auto summarize = [&](const char *label, std::vector<double> &v) {
        std::sort(v.begin(), v.end());
        double med_ms = v[v.size() / 2];
        double ns_per_atom_step = (med_ms * 1e6) / (double(block_steps) * double(N));
        double steps_per_s = (double(block_steps) * 1000.0) / med_ms;
        printf("%-34s | med_ms=%7.2f | ns/atom-step=%6.2f | steps/s=%9.2f\n",
               label, med_ms, ns_per_atom_step, steps_per_s);
    };

    printf("\n=== 5,000-atom SrTiO3 Adaptive Ultra ABBA (%d blocks x %d steps) ===\n", num_blocks, block_steps);
    summarize("Adaptive Ultra (CUDA Graph)", t_graph);
    summarize("Adaptive Ultra (uncaptured)", t_ultra);
    summarize("Adaptive 1-term HMMA (fused)", t_1t);
    return 0;
}
