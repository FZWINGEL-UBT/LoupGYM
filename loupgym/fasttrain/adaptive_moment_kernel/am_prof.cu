#include "am_common.cuh"
#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d: %s\n", (int)e, cudaGetErrorString(e)); exit(1); } } while(0)

// Forward declare internal kernels from am_fast.cu
namespace am {
__global__ void k1_am_ultra_fwd_head(int, int, float, const float*, const float*, const int*, const int*, const int*, const int*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*);
__global__ void k2_am_ultra_rev_edge(int, int, const int*, const int*, const int*, const float*, const float*, const float*, const float*, float*);
__global__ void k3_am_ultra_assemble(int, int, float, const int*, const int*, const int*, const float*, const float*, float*, float*);
__global__ void k4_am_ultra_reduce(int, const float*, float*, float*);
}

int main() {
    const int nx = 10, N = 5000, S = 3;
    const double a = 3.905, L_box = nx * a, L_scale = 4.0, rc = 4.25, skin = 0.25;
    double basis[5][3] = {{0,0,0},{.5,.5,.5},{.5,.5,0},{.5,0,.5},{0,.5,.5}};
    int basis_z[5] = {0, 1, 2, 2, 2};
    std::vector<float> h_r(N * 3); std::vector<int> h_z(N);
    std::mt19937_64 rng(777); std::normal_distribution<double> nd(0.0, 1.0);
    int idx = 0;
    for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < nx; ++iy)
            for (int iz = 0; iz < nx; ++iz)
                for (int b = 0; b < 5; ++b) {
                    h_r[idx*3+0] = (ix + basis[b][0]) * a + 0.05 * nd(rng);
                    h_r[idx*3+1] = (iy + basis[b][1]) * a + 0.05 * nd(rng);
                    h_r[idx*3+2] = (iz + basis[b][2]) * a + 0.05 * nd(rng);
                    h_z[idx++] = basis_z[b];
                }
    float h_H[9] = {(float)L_box,0,0, 0,(float)L_box,0, 0,0,(float)L_box};

    // Build cell list
    double radius = rc + skin, r2 = radius * radius;
    int nc = std::max(1, (int)std::floor(L_box / radius));
    double cl = L_box / nc;
    std::vector<std::vector<int>> cells(nc*nc*nc);
    for (int i = 0; i < N; ++i) {
        int cx = (((int)std::floor(h_r[i*3+0]/cl)%nc)+nc)%nc;
        int cy = (((int)std::floor(h_r[i*3+1]/cl)%nc)+nc)%nc;
        int cz = (((int)std::floor(h_r[i*3+2]/cl)%nc)+nc)%nc;
        cells[(cx*nc+cy)*nc+cz].push_back(i);
    }
    std::vector<std::vector<int>> b_dst(N*S), b_sh(N*S);
    int E = 0;
    for (int i = 0; i < N; ++i) {
        double rx = h_r[i*3], ry = h_r[i*3+1], rz = h_r[i*3+2];
        int cx = (((int)std::floor(rx/cl)%nc)+nc)%nc, cy = (((int)std::floor(ry/cl)%nc)+nc)%nc, cz = (((int)std::floor(rz/cl)%nc)+nc)%nc;
        for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
            int nx_ = cx+dx, sx=0; if (nx_<0){nx_+=nc;sx=-1;} else if (nx_>=nc){nx_-=nc;sx=1;}
            int ny_ = cy+dy, sy=0; if (ny_<0){ny_+=nc;sy=-1;} else if (ny_>=nc){ny_-=nc;sy=1;}
            int nz_ = cz+dz, sz=0; if (nz_<0){nz_+=nc;sz=-1;} else if (nz_>=nc){nz_-=nc;sz=1;}
            for (int j : cells[(nx_*nc+ny_)*nc+nz_]) {
                if (i==j && !sx && !sy && !sz) continue;
                double d0 = h_r[j*3]-rx+sx*L_box, d1 = h_r[j*3+1]-ry+sy*L_box, d2 = h_r[j*3+2]-rz+sz*L_box;
                if (d0*d0+d1*d1+d2*d2 < r2) {
                    int b = i*S + h_z[j];
                    b_dst[b].push_back(j);
                    b_sh[b].push_back(sx); b_sh[b].push_back(sy); b_sh[b].push_back(sz);
                    E++;
                }
            }
        }
    }
    std::vector<int> src(E), dst(E), dst_sp(E), shift(E*3), off(N*S+1), in_off(N+1), in_idx(E);
    std::vector<std::vector<int>> inb(N);
    int cur = 0;
    for (int i = 0; i < N; ++i) for (int sp = 0; sp < S; ++sp) {
        off[i*S+sp] = cur;
        auto &bd = b_dst[i*S+sp], &bs = b_sh[i*S+sp];
        for (size_t k = 0; k < bd.size(); ++k) {
            src[cur] = i; dst[cur] = bd[k]; dst_sp[cur] = sp;
            shift[cur*3] = bs[k*3]; shift[cur*3+1] = bs[k*3+1]; shift[cur*3+2] = bs[k*3+2];
            inb[bd[k]].push_back(cur);
            cur++;
        }
    }
    off[N*S] = cur;
    int ic = 0;
    for (int i = 0; i < N; ++i) { in_off[i] = ic; for (int e : inb[i]) in_idx[ic++] = e; }
    in_off[N] = ic;

    float *d_r, *d_H, *d_o, *d_b, *d_d, *d_c, *d_K0, *d_K1, *d_K2, *d_xt, *d_D, *d_g, *d_F, *d_tot, *d_E, *d_V;
    int *d_z, *d_src, *d_dst, *d_dsp, *d_sh, *d_off, *d_ioff, *d_iidx;
    CUDA_CHECK(cudaMalloc(&d_r, N*12)); CUDA_CHECK(cudaMalloc(&d_H, 36));
    CUDA_CHECK(cudaMalloc(&d_o, 36)); CUDA_CHECK(cudaMalloc(&d_b, 144)); CUDA_CHECK(cudaMalloc(&d_d, 144));
    CUDA_CHECK(cudaMalloc(&d_c, 144)); CUDA_CHECK(cudaMalloc(&d_K0, S*144*4)); CUDA_CHECK(cudaMalloc(&d_K1, S*144*4)); CUDA_CHECK(cudaMalloc(&d_K2, S*144*4));
    CUDA_CHECK(cudaMalloc(&d_xt, E*16)); CUDA_CHECK(cudaMalloc(&d_D, N*192*4)); CUDA_CHECK(cudaMalloc(&d_g, E*12));
    CUDA_CHECK(cudaMalloc(&d_F, N*12)); CUDA_CHECK(cudaMalloc(&d_tot, N*40)); CUDA_CHECK(cudaMalloc(&d_E, 4)); CUDA_CHECK(cudaMalloc(&d_V, 36));
    CUDA_CHECK(cudaMalloc(&d_z, N*4)); CUDA_CHECK(cudaMalloc(&d_src, E*4)); CUDA_CHECK(cudaMalloc(&d_dst, E*4));
    CUDA_CHECK(cudaMalloc(&d_dsp, E*4)); CUDA_CHECK(cudaMalloc(&d_sh, E*12)); CUDA_CHECK(cudaMalloc(&d_off, (N*S+1)*4));
    CUDA_CHECK(cudaMalloc(&d_ioff, (N+1)*4)); CUDA_CHECK(cudaMalloc(&d_iidx, E*4));

    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), N*12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H, 36, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), N*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_src, src.data(), E*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, dst.data(), E*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsp, dst_sp.data(), E*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh, shift.data(), E*12, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, off.data(), (N*S+1)*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ioff, in_off.data(), (N+1)*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iidx, in_idx.data(), E*4, cudaMemcpyHostToDevice));

    // Warmup
    for (int i = 0; i < 200; ++i) {
        am::k1_am_ultra_fwd_head<<<(N+3)/4, 128>>>(N, S, 0.25f, d_r, d_H, d_z, d_dst, d_sh, d_off, d_o, d_b, d_d, d_c, d_K0, d_K1, d_K2, d_xt, d_D, d_tot);
        am::k2_am_ultra_rev_edge<<<(E+255)/256, 256>>>(E, S, d_src, d_dsp, d_z, d_b, d_d, d_xt, d_D, d_g);
        am::k3_am_ultra_assemble<<<(N+127)/128, 128>>>(N, S, 0.25f, d_off, d_ioff, d_iidx, d_xt, d_g, d_F, d_tot);
        am::k4_am_ultra_reduce<<<1, 256>>>(N, d_tot, d_E, d_V);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto time_fn = [&](const char *name, auto fn) {
        cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int i = 0; i < 2000; ++i) fn();
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
        double us = ms * 1000.0 / 2000.0;
        printf("%-24s: %6.2f us/step  (%5.2f ns/atom-step)\n", name, us, us * 1000.0 / N);
    };

    printf("Per-kernel breakdown (N=%d, E=%d, rc=%.2f+%.2f A):\n", N, E, rc, skin);
    time_fn("k1_am_ultra_fwd_head", [&]() { am::k1_am_ultra_fwd_head<<<(N+3)/4, 128>>>(N, S, 0.25f, d_r, d_H, d_z, d_dst, d_sh, d_off, d_o, d_b, d_d, d_c, d_K0, d_K1, d_K2, d_xt, d_D, d_tot); });
    time_fn("k2_am_ultra_rev_edge", [&]() { am::k2_am_ultra_rev_edge<<<(E+255)/256, 256>>>(E, S, d_src, d_dsp, d_z, d_b, d_d, d_xt, d_D, d_g); });
    time_fn("k3_am_ultra_assemble", [&]() { am::k3_am_ultra_assemble<<<(N+127)/128, 128>>>(N, S, 0.25f, d_off, d_ioff, d_iidx, d_xt, d_g, d_F, d_tot); });
    time_fn("k4_am_ultra_reduce", [&]() { am::k4_am_ultra_reduce<<<1, 256>>>(N, d_tot, d_E, d_V); });
    return 0;
}
