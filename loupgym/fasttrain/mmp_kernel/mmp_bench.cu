#include "mmp_common.cuh"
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
    int N, S, E, num_strips;
    std::vector<int> dst, shift, atom_sp_off;
    std::vector<int> strip_atom, strip_sp, strip_start, strip_len;
    std::vector<int> in_off, in_edge_idx;
};

// Build CSR candidate graph from (src, dst, shift) arrays
static HostGraph build_csr_graph(
    int N, int S, const std::vector<int> &z,
    const std::vector<int> &src, const std::vector<int> &dst,
    const std::vector<int> &shift) {
    HostGraph g;
    g.N = N;
    g.S = S;
    g.E = static_cast<int>(src.size());

    // Group outgoing edges by (src, z[dst])
    std::vector<std::vector<int>> buckets(N * S);
    for (int e = 0; e < g.E; ++e) {
        int a = src[e];
        int sp = z[dst[e]];
        buckets[a * S + sp].push_back(e);
    }

    g.atom_sp_off.resize(N * S + 1, 0);
    g.dst.reserve(g.E);
    g.shift.reserve(g.E * 3);

    int cur = 0;
    for (int a = 0; a < N; ++a) {
        for (int sp = 0; sp < S; ++sp) {
            g.atom_sp_off[a * S + sp] = cur;
            const auto &b = buckets[a * S + sp];
            for (int start = 0; start < static_cast<int>(b.size()); start += 8) {
                int len = std::min(8, static_cast<int>(b.size()) - start);
                g.strip_atom.push_back(a);
                g.strip_sp.push_back(sp);
                g.strip_start.push_back(cur + start);
                g.strip_len.push_back(len);
            }
            for (int e : b) {
                g.dst.push_back(dst[e]);
                g.shift.push_back(shift[e * 3 + 0]);
                g.shift.push_back(shift[e * 3 + 1]);
                g.shift.push_back(shift[e * 3 + 2]);
                cur++;
            }
        }
    }
    g.atom_sp_off[N * S] = cur;
    g.num_strips = static_cast<int>(g.strip_atom.size());

    // Build incoming edge list
    std::vector<std::vector<int>> in_buckets(N);
    for (int e = 0; e < g.E; ++e) {
        in_buckets[g.dst[e]].push_back(e);
    }
    g.in_off.resize(N + 1, 0);
    g.in_edge_idx.reserve(g.E);
    int in_cur = 0;
    for (int a = 0; a < N; ++a) {
        g.in_off[a] = in_cur;
        for (int e : in_buckets[a]) {
            g.in_edge_idx.push_back(e);
            in_cur++;
        }
    }
    g.in_off[N] = in_cur;
    return g;
}

// Fast cell-list candidate builder for cubic periodic box of side L
static HostGraph build_cubic_candidates(
    int N, int S, const std::vector<double> &r, const std::vector<int> &z,
    double L, double radius) {
    int nc = std::max(1, static_cast<int>(std::floor(L / radius)));
    double cell_len = L / nc;
    std::vector<std::vector<int>> cells(nc * nc * nc);
    for (int i = 0; i < N; ++i) {
        int cx = static_cast<int>(std::floor(r[i * 3 + 0] / cell_len)) % nc;
        int cy = static_cast<int>(std::floor(r[i * 3 + 1] / cell_len)) % nc;
        int cz = static_cast<int>(std::floor(r[i * 3 + 2] / cell_len)) % nc;
        if (cx < 0) cx += nc;
        if (cy < 0) cy += nc;
        if (cz < 0) cz += nc;
        cells[(cx * nc + cy) * nc + cz].push_back(i);
    }

    double r2 = radius * radius;
    std::vector<int> src, dst, shift;
    src.reserve(N * 100);
    dst.reserve(N * 100);
    shift.reserve(N * 300);

    for (int i = 0; i < N; ++i) {
        double rx = r[i * 3 + 0], ry = r[i * 3 + 1], rz = r[i * 3 + 2];
        int cx = static_cast<int>(std::floor(rx / cell_len)) % nc;
        int cy = static_cast<int>(std::floor(ry / cell_len)) % nc;
        int cz = static_cast<int>(std::floor(rz / cell_len)) % nc;
        if (cx < 0) cx += nc;
        if (cy < 0) cy += nc;
        if (cz < 0) cz += nc;

        for (int dx = -1; dx <= 1; ++dx) {
            int nx = cx + dx, sx = 0;
            if (nx < 0) { nx += nc; sx = -1; }
            else if (nx >= nc) { nx -= nc; sx = 1; }
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = cy + dy, sy = 0;
                if (ny < 0) { ny += nc; sy = -1; }
                else if (ny >= nc) { ny -= nc; sy = 1; }
                for (int dz = -1; dz <= 1; ++dz) {
                    int nz = cz + dz, sz = 0;
                    if (nz < 0) { nz += nc; sz = -1; }
                    else if (nz >= nc) { nz -= nc; sz = 1; }

                    const auto &cvec = cells[(nx * nc + ny) * nc + nz];
                    for (int j : cvec) {
                        if (i == j && sx == 0 && sy == 0 && sz == 0) continue;
                        double d0 = r[j * 3 + 0] - rx + sx * L;
                        double d1 = r[j * 3 + 1] - ry + sy * L;
                        double d2 = r[j * 3 + 2] - rz + sz * L;
                        if (d0 * d0 + d1 * d1 + d2 * d2 < r2) {
                            src.push_back(i);
                            dst.push_back(j);
                            shift.push_back(sx);
                            shift.push_back(sy);
                            shift.push_back(sz);
                        }
                    }
                }
            }
        }
    }
    return build_csr_graph(N, S, z, src, dst, shift);
}

// Simple Velocity-Verlet half-step kernel for full-step MD timing
__global__ void vv_step1_kernel(int N, double dt, double *r, double *v, const double *F, const double *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        double vel = v[i * 3 + d] + 0.5 * dt * F[i * 3 + d] * im;
        v[i * 3 + d] = vel;
        r[i * 3 + d] += dt * vel;
    }
}

__global__ void vv_step2_kernel(int N, double dt, double *v, const double *F, const double *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        v[i * 3 + d] += 0.5 * dt * F[i * 3 + d] * im;
    }
}

// C-ABI entry point for Python parity verification
extern "C" int mmp_eval_ctypes(
    int mode, // 0 = strict, 1 = hybrid
    int N, int S, int E, double inv_rc,
    const double *h_W, const double *h_c, const double *h_base,
    const double *h_r, const double *h_H, const int *h_z,
    const int *h_src, const int *h_dst, const int *h_shift,
    double *h_E_out, double *h_F_out, double *h_virial_out) {

    std::vector<int> vz(h_z, h_z + N);
    std::vector<int> vsrc(h_src, h_src + E);
    std::vector<int> vdst(h_dst, h_dst + E);
    std::vector<int> vshift(h_shift, h_shift + E * 3);
    HostGraph g = build_csr_graph(N, S, vz, vsrc, vdst, vshift);

    int K = S * 16;
    double *d_W, *d_c, *d_base, *d_r, *d_H;
    int *d_z, *d_dst, *d_shift, *d_atom_sp_off, *d_sa, *d_ss, *d_sst, *d_sl, *d_inoff, *d_inidx;
    mmp::Workspace ws;

    CUDA_CHECK(cudaMalloc(&d_W, sizeof(double) * S * 48 * K));
    CUDA_CHECK(cudaMalloc(&d_c, sizeof(double) * S * K));
    CUDA_CHECK(cudaMalloc(&d_base, sizeof(double) * S));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_H, sizeof(double) * 9));
    CUDA_CHECK(cudaMalloc(&d_z, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_dst, sizeof(int) * std::max(1, g.E)));
    CUDA_CHECK(cudaMalloc(&d_shift, sizeof(int) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&d_atom_sp_off, sizeof(int) * (N * S + 1)));
    CUDA_CHECK(cudaMalloc(&d_sa, sizeof(int) * std::max(1, g.num_strips)));
    CUDA_CHECK(cudaMalloc(&d_ss, sizeof(int) * std::max(1, g.num_strips)));
    CUDA_CHECK(cudaMalloc(&d_sst, sizeof(int) * std::max(1, g.num_strips)));
    CUDA_CHECK(cudaMalloc(&d_sl, sizeof(int) * std::max(1, g.num_strips)));
    CUDA_CHECK(cudaMalloc(&d_inoff, sizeof(int) * (N + 1)));
    CUDA_CHECK(cudaMalloc(&d_inidx, sizeof(int) * std::max(1, g.E)));

    CUDA_CHECK(cudaMalloc(&ws.d_all, sizeof(double) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&ws.x_all, sizeof(double) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&ws.g_all, sizeof(double) * std::max(1, g.E) * 3));
    CUDA_CHECK(cudaMalloc(&ws.M_all, sizeof(double) * N * K * 16));
    CUDA_CHECK(cudaMalloc(&ws.D_all, sizeof(double) * N * K * 16));
    CUDA_CHECK(cudaMalloc(&ws.totals, sizeof(double) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.F_out, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.E_out, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out, sizeof(double) * 9));

    CUDA_CHECK(cudaMemcpy(d_W, h_W, sizeof(double) * S * 48 * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, sizeof(double) * S * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base, h_base, sizeof(double) * S, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r, sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, sizeof(double) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z, sizeof(int) * N, cudaMemcpyHostToDevice));
    if (g.E > 0) {
        CUDA_CHECK(cudaMemcpy(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inidx, g.in_edge_idx.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_atom_sp_off, g.atom_sp_off.data(), sizeof(int) * (N * S + 1), cudaMemcpyHostToDevice));
    if (g.num_strips > 0) {
        CUDA_CHECK(cudaMemcpy(d_sa, g.strip_atom.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ss, g.strip_sp.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sst, g.strip_start.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sl, g.strip_len.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_inoff, g.in_off.data(), sizeof(int) * (N + 1), cudaMemcpyHostToDevice));

    mmp::ModelParams params{S, d_W, d_c, d_base, inv_rc};
    mmp::GraphCSR graph{N, S, g.E, g.num_strips, d_dst, d_shift, d_atom_sp_off,
                        d_sa, d_ss, d_sst, d_sl, d_inoff, d_inidx};

    if (mode == 0) {
        mmp::launch_mmp_strict(params, graph, d_r, d_H, d_z, ws);
    } else {
        mmp::launch_mmp_hybrid(params, graph, d_r, d_H, d_z, ws);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_E_out, ws.E_out, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_F_out, ws.F_out, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_virial_out, ws.virial_out, sizeof(double) * 9, cudaMemcpyDeviceToHost));

    cudaFree(d_W); cudaFree(d_c); cudaFree(d_base); cudaFree(d_r); cudaFree(d_H);
    cudaFree(d_z); cudaFree(d_dst); cudaFree(d_shift); cudaFree(d_atom_sp_off);
    cudaFree(d_sa); cudaFree(d_ss); cudaFree(d_sst); cudaFree(d_sl);
    cudaFree(d_inoff); cudaFree(d_inidx);
    cudaFree(ws.d_all); cudaFree(ws.x_all); cudaFree(ws.g_all);
    cudaFree(ws.M_all); cudaFree(ws.D_all); cudaFree(ws.totals);
    cudaFree(ws.F_out); cudaFree(ws.E_out); cudaFree(ws.virial_out);
    return 0;
}

#ifdef MMP_BUILD_BENCH
int main(int argc, char **argv) {
    int warmup = 200;
    int block_steps = 1000;
    int num_blocks = 5;
    double rc = 6.0;
    double skin = 0.4;
    int rebuild_every = 20;
    bool ncu_mode = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ncu") == 0) ncu_mode = true;
        else if (strcmp(argv[i], "--rc") == 0 && i + 1 < argc) rc = atof(argv[++i]);
        else if (strcmp(argv[i], "--skin") == 0 && i + 1 < argc) skin = atof(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) block_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) num_blocks = atoi(argv[++i]);
    }

    // Build 10x10x10 cubic SrTiO3 supercell (5,000 atoms, a = 3.905 A)
    const int nx = 10, ny = 10, nz = 10;
    const double a = 3.905;
    const double L = nx * a;
    const int N = 5 * nx * ny * nz;
    const int S = 3;
    const int K = S * 16;

    double basis[5][3] = {
        {0.0, 0.0, 0.0},
        {0.5, 0.5, 0.5},
        {0.5, 0.5, 0.0},
        {0.5, 0.0, 0.5},
        {0.0, 0.5, 0.5}
    };
    int basis_z[5] = {0, 1, 2, 2, 2};

    std::vector<double> h_r(N * 3);
    std::vector<int> h_z(N);
    std::mt19937_64 rng(613);
    std::normal_distribution<double> ndist(0.0, 1.0);

    int idx = 0;
    for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < ny; ++iy)
            for (int iz = 0; iz < nz; ++iz)
                for (int b = 0; b < 5; ++b) {
                    h_r[idx * 3 + 0] = (ix + basis[b][0]) * a;
                    h_r[idx * 3 + 1] = (iy + basis[b][1]) * a;
                    h_r[idx * 3 + 2] = (iz + basis[b][2]) * a;
                    h_z[idx] = basis_z[b];
                    idx++;
                }

    double h_H[9] = {L, 0, 0, 0, L, 0, 0, 0, L};
    std::vector<double> h_W(S * 48 * K), h_c(S * K), h_base(S, 0.0);
    for (auto &v : h_W) v = 0.09 * ndist(rng);
    for (auto &v : h_c) v = 0.12 * ndist(rng);

    HostGraph g = build_cubic_candidates(N, S, h_r, h_z, L, rc + skin);
    printf("SrTiO3 10x10x10: N=%d, S=%d, rc=%.2f A, skin=%.2f A, E=%d (%.2f/atom), strips=%d (%.2f/atom)\n",
           N, S, rc, skin, g.E, double(g.E) / N, g.num_strips, double(g.num_strips) / N);

    // Allocate device memory
    double *d_W, *d_c, *d_base, *d_r, *d_H, *d_v, *d_invm;
    int *d_z, *d_dst, *d_shift, *d_atom_sp_off, *d_sa, *d_ss, *d_sst, *d_sl, *d_inoff, *d_inidx;
    mmp::Workspace ws;

    CUDA_CHECK(cudaMalloc(&d_W, sizeof(double) * S * 48 * K));
    CUDA_CHECK(cudaMalloc(&d_c, sizeof(double) * S * K));
    CUDA_CHECK(cudaMalloc(&d_base, sizeof(double) * S));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_v, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&d_invm, sizeof(double) * N));
    CUDA_CHECK(cudaMalloc(&d_H, sizeof(double) * 9));
    CUDA_CHECK(cudaMalloc(&d_z, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_dst, sizeof(int) * g.E));
    CUDA_CHECK(cudaMalloc(&d_shift, sizeof(int) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&d_atom_sp_off, sizeof(int) * (N * S + 1)));
    CUDA_CHECK(cudaMalloc(&d_sa, sizeof(int) * g.num_strips));
    CUDA_CHECK(cudaMalloc(&d_ss, sizeof(int) * g.num_strips));
    CUDA_CHECK(cudaMalloc(&d_sst, sizeof(int) * g.num_strips));
    CUDA_CHECK(cudaMalloc(&d_sl, sizeof(int) * g.num_strips));
    CUDA_CHECK(cudaMalloc(&d_inoff, sizeof(int) * (N + 1)));
    CUDA_CHECK(cudaMalloc(&d_inidx, sizeof(int) * g.E));

    CUDA_CHECK(cudaMalloc(&ws.d_all, sizeof(double) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&ws.x_all, sizeof(double) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&ws.g_all, sizeof(double) * g.E * 3));
    CUDA_CHECK(cudaMalloc(&ws.M_all, sizeof(double) * N * K * 16));
    CUDA_CHECK(cudaMalloc(&ws.D_all, sizeof(double) * N * K * 16));
    CUDA_CHECK(cudaMalloc(&ws.totals, sizeof(double) * N * 10));
    CUDA_CHECK(cudaMalloc(&ws.F_out, sizeof(double) * N * 3));
    CUDA_CHECK(cudaMalloc(&ws.E_out, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.virial_out, sizeof(double) * 9));

    std::vector<double> h_v(N * 3, 0.0), h_invm(N, 1.0 / 50.0);
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), sizeof(double) * S * 48 * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), sizeof(double) * S * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), sizeof(double) * S, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), sizeof(double) * N * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_invm, h_invm.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, sizeof(double) * 9, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_atom_sp_off, g.atom_sp_off.data(), sizeof(int) * (N * S + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sa, g.strip_atom.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ss, g.strip_sp.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sst, g.strip_start.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, g.strip_len.data(), sizeof(int) * g.num_strips, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inoff, g.in_off.data(), sizeof(int) * (N + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inidx, g.in_edge_idx.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));

    mmp::ModelParams params{S, d_W, d_c, d_base, 1.0 / rc};
    mmp::GraphCSR graph{N, S, g.E, g.num_strips, d_dst, d_shift, d_atom_sp_off,
                        d_sa, d_ss, d_sst, d_sl, d_inoff, d_inidx};

    if (ncu_mode) {
        mmp::launch_mmp_strict(params, graph, d_r, d_H, d_z, ws);
        mmp::launch_mmp_hybrid(params, graph, d_r, d_H, d_z, ws);
        CUDA_CHECK(cudaDeviceSynchronize());
        printf("NCU single-pass complete.\n");
        return 0;
    }

    // Parity check between strict and hybrid on 5,000-atom SrTiO3
    double E_strict, E_hybrid;
    std::vector<double> F_strict(N * 3), F_hybrid(N * 3), V_strict(9), V_hybrid(9);
    mmp::launch_mmp_strict(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_strict, ws.E_out, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_strict.data(), ws.F_out, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(V_strict.data(), ws.virial_out, sizeof(double) * 9, cudaMemcpyDeviceToHost));

    mmp::launch_mmp_hybrid(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&E_hybrid, ws.E_out, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(F_hybrid.data(), ws.F_out, sizeof(double) * N * 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(V_hybrid.data(), ws.virial_out, sizeof(double) * 9, cudaMemcpyDeviceToHost));

    double max_dF = 0.0, max_dV = 0.0;
    for (int i = 0; i < N * 3; ++i) max_dF = std::max(max_dF, std::abs(F_strict[i] - F_hybrid[i]));
    for (int i = 0; i < 9; ++i) max_dV = std::max(max_dV, std::abs(V_strict[i] - V_hybrid[i]));
    printf("Strict vs Hybrid parity (5000 atoms): |dE|=%.3e, max|dF|=%.3e, max|dV|=%.3e\n",
           std::abs(E_strict - E_hybrid), max_dF, max_dV);

    // Warmup 200 steps
    for (int s = 0; s < warmup; ++s) {
        mmp::launch_mmp_strict(params, graph, d_r, d_H, d_z, ws);
        mmp::launch_mmp_hybrid(params, graph, d_r, d_H, d_z, ws);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto time_fixed = [&](int mode, int steps) -> double {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0));
        for (int s = 0; s < steps; ++s) {
            if (mode == 0) mmp::launch_mmp_strict(params, graph, d_r, d_H, d_z, ws);
            else mmp::launch_mmp_hybrid(params, graph, d_r, d_H, d_z, ws);
        }
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms);
    };

    auto time_full = [&](int mode, int steps) -> double {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        int threads = 128, blocks = (N + threads - 1) / threads;
        CUDA_CHECK(cudaEventRecord(t0));
        for (int s = 0; s < steps; ++s) {
            vv_step1_kernel<<<blocks, threads>>>(N, 0.0, d_r, d_v, ws.F_out, d_invm);
            if (s > 0 && (s % rebuild_every == 0)) {
                // Re-upload CSR graph to model periodic rebuild cost
                CUDA_CHECK(cudaMemcpyAsync(d_dst, g.dst.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_shift, g.shift.data(), sizeof(int) * g.E * 3, cudaMemcpyHostToDevice));
            }
            if (mode == 0) mmp::launch_mmp_strict(params, graph, d_r, d_H, d_z, ws);
            else mmp::launch_mmp_hybrid(params, graph, d_r, d_H, d_z, ws);
            vv_step2_kernel<<<blocks, threads>>>(N, 0.0, d_v, ws.F_out, d_invm);
        }
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms);
    };

    // Alternating ABBA blocks: 5 blocks x 1000 steps
    std::vector<double> strict_fixed, hybrid_fixed, strict_full, hybrid_full;
    int order[4] = {0, 1, 1, 0}; // A B B A
    for (int b = 0; b < num_blocks; ++b) {
        int m0 = order[(2 * b) % 4];
        int m1 = order[(2 * b + 1) % 4];
        double t_a = time_fixed(m0, block_steps);
        double t_b = time_fixed(m1, block_steps);
        if (m0 == 0) { strict_fixed.push_back(t_a); hybrid_fixed.push_back(t_b); }
        else { hybrid_fixed.push_back(t_a); strict_fixed.push_back(t_b); }

        double f_a = time_full(m0, block_steps);
        double f_b = time_full(m1, block_steps);
        if (m0 == 0) { strict_full.push_back(f_a); hybrid_full.push_back(f_b); }
        else { hybrid_full.push_back(f_a); strict_full.push_back(f_b); }
    }

    auto summarize = [&](const char *label, std::vector<double> &v) {
        std::sort(v.begin(), v.end());
        double med_ms = v[v.size() / 2];
        double ns_per_atom_step = (med_ms * 1e6) / (double(block_steps) * double(N));
        double steps_per_s = (double(block_steps) * 1000.0) / med_ms;
        printf("%-26s | med_ms=%8.2f | ns/atom-step=%7.2f | steps/s=%8.2f\n",
               label, med_ms, ns_per_atom_step, steps_per_s);
    };

    printf("\n=== 5,000-atom SrTiO3 ABBA Benchmark (%d blocks x %d steps) ===\n", num_blocks, block_steps);
    summarize("Strict DMMA (fixed-list)", strict_fixed);
    summarize("Hybrid FP64 (fixed-list)", hybrid_fixed);
    summarize("Strict DMMA (full-step)", strict_full);
    summarize("Hybrid FP64 (full-step)", hybrid_full);
    return 0;
}
#endif
