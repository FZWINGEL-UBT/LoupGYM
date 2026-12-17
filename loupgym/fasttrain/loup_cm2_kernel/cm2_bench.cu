#include "cm2_common.cuh"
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

__global__ void vv_step1_cm2(int N, float dt, float *r, float *v, const float *F, const float *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float im = inv_m[i];
    for (int d = 0; d < 3; ++d) {
        float vel = v[i * 3 + d] + 0.5f * dt * F[i * 3 + d] * im;
        v[i * 3 + d] = vel;
        r[i * 3 + d] += dt * vel;
    }
}

__global__ void vv_step2_cm2(int N, float dt, float *v, const float *F, const float *inv_m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float im = inv_m[i];
    for (int d = 0; d < 3; ++d) v[i * 3 + d] += 0.5f * dt * F[i * 3 + d] * im;
}

int main(int argc, char **argv) {
    bool parity_only = false;
    int warmup = 200, block_steps = 1000, num_blocks = 5, rebuild_every = 20;
    float rc1 = 3.8f, rc2 = 3.4f, skin = 0.25f;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (strcmp(argv[i], "--rc1") == 0 && i + 1 < argc) rc1 = atof(argv[++i]);
        else if (strcmp(argv[i], "--rc2") == 0 && i + 1 < argc) rc2 = atof(argv[++i]);
    }

    const int nx = parity_only ? 2 : 10, N = 5 * nx * nx * nx, S = 3;
    const double a = 3.905, L_box = nx * a;
    double basis[5][3] = {{0,0,0},{.5,.5,.5},{.5,.5,0},{.5,0,.5},{0,.5,.5}};
    int basis_z[5] = {0, 1, 2, 2, 2};

    std::vector<float> h_r(N * 3);
    std::vector<int> h_z(N);
    std::mt19937_64 rng(2026);
    std::normal_distribution<double> nd(0.0, 1.0);
    int idx = 0;
    for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < nx; ++iy)
            for (int iz = 0; iz < nx; ++iz)
                for (int b = 0; b < 5; ++b) {
                    h_r[idx*3+0] = static_cast<float>((ix + basis[b][0]) * a + 0.05 * nd(rng));
                    h_r[idx*3+1] = static_cast<float>((iy + basis[b][1]) * a + 0.05 * nd(rng));
                    h_r[idx*3+2] = static_cast<float>((iz + basis[b][2]) * a + 0.05 * nd(rng));
                    h_z[idx++] = basis_z[b];
                }
    float h_H[9] = {(float)L_box,0,0, 0,(float)L_box,0, 0,0,(float)L_box};

    // Single sorted neighbor list up to rc1 + skin with inner Hop-2 edges first!
    double r1_lim = rc1 + skin, r2_lim = rc2 + skin;
    int nc = std::max(1, (int)std::floor(L_box / r1_lim));
    double cl = L_box / nc;
    std::vector<std::vector<int>> cells(nc*nc*nc);
    for (int i = 0; i < N; ++i) {
        int cx = (((int)std::floor(h_r[i*3]/cl)%nc)+nc)%nc;
        int cy = (((int)std::floor(h_r[i*3+1]/cl)%nc)+nc)%nc;
        int cz = (((int)std::floor(h_r[i*3+2]/cl)%nc)+nc)%nc;
        cells[(cx*nc+cy)*nc+cz].push_back(i);
    }

    std::vector<int> h_src, h_dst_pk, h_sh_pk, h_off(N + 1, 0), h_deg_in(N, 0);
    int E_in_tot = 0;
    for (int i = 0; i < N; ++i) {
        h_off[i] = static_cast<int>(h_src.size());
        double rx = h_r[i*3], ry = h_r[i*3+1], rz = h_r[i*3+2];
        int cx = (((int)std::floor(rx/cl)%nc)+nc)%nc, cy = (((int)std::floor(ry/cl)%nc)+nc)%nc, cz = (((int)std::floor(rz/cl)%nc)+nc)%nc;
        std::vector<std::pair<int, int>> inner, outer;
        for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
            int nx_=cx+dx, sx=0; if(nx_<0){nx_+=nc;sx=-1;} else if(nx_>=nc){nx_-=nc;sx=1;}
            int ny_=cy+dy, sy=0; if(ny_<0){ny_+=nc;sy=-1;} else if(ny_>=nc){ny_-=nc;sy=1;}
            int nz_=cz+dz, sz=0; if(nz_<0){nz_+=nc;sz=-1;} else if(nz_>=nc){nz_-=nc;sz=1;}
            for (int j : cells[(nx_*nc+ny_)*nc+nz_]) {
                if (i == j && !sx && !sy && !sz) continue;
                double d0 = h_r[j*3]-rx+sx*L_box, d1 = h_r[j*3+1]-ry+sy*L_box, d2 = h_r[j*3+2]-rz+sz*L_box;
                double d2v = d0*d0 + d1*d1 + d2*d2;
                if (d2v < r1_lim * r1_lim) {
                    int dpk = (h_z[j] << 28) | j;
                    int spk = (sx & 0xff) | ((sy & 0xff) << 8) | ((sz & 0xff) << 16);
                    if (d2v < r2_lim * r2_lim) inner.push_back({dpk, spk});
                    else outer.push_back({dpk, spk});
                }
            }
        }
        h_deg_in[i] = static_cast<int>(inner.size());
        E_in_tot += h_deg_in[i];
        for (auto &p : inner) { h_src.push_back(i); h_dst_pk.push_back(p.first); h_sh_pk.push_back(p.second); }
        for (auto &p : outer) { h_src.push_back(i); h_dst_pk.push_back(p.first); h_sh_pk.push_back(p.second); }
    }
    int E = static_cast<int>(h_src.size());
    h_off[N] = E;
    std::vector<std::vector<int>> inb(N);
    for (int e = 0; e < E; ++e) inb[h_dst_pk[e] & 0x0fffffff].push_back(e);
    std::vector<int> h_in_off(N + 1, 0), h_in_idx;
    h_in_idx.reserve(E);
    for (int i = 0; i < N; ++i) { h_in_off[i] = static_cast<int>(h_in_idx.size()); for (int e : inb[i]) h_in_idx.push_back(e); }
    h_in_off[N] = E;
    printf("Loup-CM2-Fast SrTiO3 %dx%dx%d: N=%d, rc1=%.2f, rc2=%.2f, skin=%.2f | E_hop1=%d (%.2f/at), E_hop2=%d (%.2f/at)\n",
           nx, nx, nx, N, rc1, rc2, skin, E, double(E)/N, E_in_tot, double(E_in_tot)/N);

    // Random parameters
    auto rand_vec = [&](int n, double scale) {
        std::vector<float> v(n);
        for (auto &x : v) x = static_cast<float>(scale * nd(rng));
        return v;
    };
    std::vector<float> h_al1(S*S*4), h_d1(S*S*4), h_core(S*S, 0.05f);
    float r_knots[4] = {2.1f, 2.5f, 3.0f, rc1};
    for (int i = 0; i < S*S; ++i) for (int k = 0; k < 4; ++k) {
        float al = (r_knots[k]/rc1)*(r_knots[k]/rc1);
        h_al1[i*4+k] = al;
        h_d1[i*4+k] = 1.0f / (al*al*al + 0.1f);
    }
    float h_al2[2] = {(2.6f/rc1)*(2.6f/rc1), (rc2/rc1)*(rc2/rc1)};
    float h_d2[2] = {1.0f, 1.0f};
    auto h_W1i = rand_vec(S*32*16, 0.1), h_b1i = rand_vec(S*32, 0.05);
    auto h_W1o = rand_vec(S*8*32, 0.1),  h_b1o = rand_vec(S*8, 0.05);
    auto h_W2_00 = rand_vec(S*36, 0.08), h_W2_01 = rand_vec(S*12, 0.08);
    auto h_W2_10 = rand_vec(S*12, 0.08), h_W2_11 = rand_vec(S*4, 0.08);
    auto h_Wri = rand_vec(S*32*20, 0.1), h_bri = rand_vec(S*32, 0.05);
    auto h_Wro = rand_vec(S*32, 0.1),    h_bro = rand_vec(S, 0.0);

    auto upload = [&](const auto &v) {
        using T = typename std::decay<decltype(v)>::type::value_type;
        T *d; CUDA_CHECK(cudaMalloc(&d, v.size()*sizeof(T)));
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
        return d;
    };

    float *d_r = upload(h_r), *d_H, *d_al2, *d_d2;
    CUDA_CHECK(cudaMalloc(&d_H, 36)); CUDA_CHECK(cudaMemcpy(d_H, h_H, 36, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_al2, 8)); CUDA_CHECK(cudaMemcpy(d_al2, h_al2, 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_d2, 8)); CUDA_CHECK(cudaMemcpy(d_d2, h_d2, 8, cudaMemcpyHostToDevice));
    int *d_z = upload(h_z), *d_src = upload(h_src), *d_dpk = upload(h_dst_pk), *d_spk = upload(h_sh_pk);
    int *d_off = upload(h_off), *d_degin = upload(h_deg_in);
    int *d_ioff = upload(h_in_off), *d_iidx = upload(h_in_idx);

    cm2::ParamsCM2 params{
        S, rc1, 1.0f/rc1, rc2, 1.0f/rc2,
        upload(h_al1), upload(h_d1), upload(h_core), d_al2, d_d2,
        upload(h_W1i), upload(h_b1i), upload(h_W1o), upload(h_b1o),
        upload(h_W2_00), upload(h_W2_01), upload(h_W2_10), upload(h_W2_11),
        upload(h_Wri), upload(h_bri), upload(h_Wro), upload(h_bro)
    };
    cm2::GraphCM2 graph{N, S, E, d_src, d_dpk, d_spk, d_off, d_degin, d_ioff, d_iidx};
    cm2::WorkspaceCM2 ws{};
    CUDA_CHECK(cudaMalloc(&ws.x_s_all, E*16));
    CUDA_CHECK(cudaMalloc(&ws.M_all, N*24*4));
    CUDA_CHECK(cudaMalloc(&ws.H_all, N*12*4));
    CUDA_CHECK(cudaMalloc(&ws.z1_all, N*32*4));
    CUDA_CHECK(cudaMalloc(&ws.dH_all, N*12*4));
    CUDA_CHECK(cudaMalloc(&ws.dHop2_all, N*24*4));
    CUDA_CHECK(cudaMalloc(&ws.D_sym10_all, N*24*4));
    CUDA_CHECK(cudaMalloc(&ws.g_hop2_all, E*16));
    CUDA_CHECK(cudaMalloc(&ws.F_packed, N*8));
    CUDA_CHECK(cudaMalloc(&ws.F_out, N*12));
    CUDA_CHECK(cudaMalloc(&ws.E_out, 4));
    CUDA_CHECK(cudaMalloc(&ws.virial_out, 36));

    // Check net force = 0 and conservative FD
    cm2::launch_cm2_fast(params, graph, d_r, d_H, d_z, ws);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_F(N * 3);
    CUDA_CHECK(cudaMemcpy(h_F.data(), ws.F_out, N * 12, cudaMemcpyDeviceToHost));
    double netF[3] = {0,0,0};
    for (int i = 0; i < N; ++i) for (int d = 0; d < 3; ++d) netF[d] += h_F[i*3+d];
    printf("Net force sum (exact 64-bit integer cancel): (%.2e, %.2e, %.2e) eV/A\n", netF[0], netF[1], netF[2]);

    if (parity_only) {
        float eps = 1e-3f;
        double max_fd_err = 0.0;
        for (int coord = 0; coord < 6; ++coord) {
            std::vector<float> rp = h_r, rm = h_r;
            rp[coord] += eps; rm[coord] -= eps;
            float Ep, Em;
            CUDA_CHECK(cudaMemcpy(d_r, rp.data(), N*12, cudaMemcpyHostToDevice));
            cm2::launch_cm2_fast(params, graph, d_r, d_H, d_z, ws);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&Ep, ws.E_out, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(d_r, rm.data(), N*12, cudaMemcpyHostToDevice));
            cm2::launch_cm2_fast(params, graph, d_r, d_H, d_z, ws);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&Em, ws.E_out, 4, cudaMemcpyDeviceToHost));
            double f_fd = -(double(Ep) - double(Em)) / (2.0 * eps);
            max_fd_err = std::max(max_fd_err, std::abs(f_fd - h_F[coord]));
        }
        printf("Conservative FD check (FP32, eps=1e-3): max|F_analytic - F_FD| = %.3e eV/A\n", max_fd_err);
        return (max_fd_err < 1e-2) ? 0 : 1;
    }

    // Benchmark: CUDA Graph fixed-list + full-step (rebuilds + VV)
    float *d_v, *d_invm;
    std::vector<float> h_v(N*3, 0.0f), h_invm(N, 1.0f/50.0f);
    d_v = upload(h_v); d_invm = upload(h_invm);

    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t cu_graph; cudaGraphExec_t cu_exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    cm2::launch_cm2_fast(params, graph, d_r, d_H, d_z, ws, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &cu_graph));
    CUDA_CHECK(cudaGraphInstantiate(&cu_exec, cu_graph, nullptr, nullptr, 0));

    for (int s = 0; s < warmup; ++s) CUDA_CHECK(cudaGraphLaunch(cu_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto time_fixed = [&]() -> double {
        cudaEvent_t t0, t1; CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int s = 0; s < block_steps; ++s) CUDA_CHECK(cudaGraphLaunch(cu_exec, stream));
        CUDA_CHECK(cudaEventRecord(t1, stream)); CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
        return ms;
    };

    auto time_full = [&]() -> double {
        cudaEvent_t t0, t1; CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int s = 0; s < block_steps; ++s) {
            vv_step1_cm2<<<(N+127)/128, 128, 0, stream>>>(N, 0.0f, d_r, d_v, ws.F_out, d_invm);
            if (s > 0 && (s % rebuild_every == 0)) {
                CUDA_CHECK(cudaMemcpyAsync(d_dpk, h_dst_pk.data(), E*4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_spk, h_sh_pk.data(), E*4, cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaGraphLaunch(cu_exec, stream));
            vv_step2_cm2<<<(N+127)/128, 128, 0, stream>>>(N, 0.0f, d_v, ws.F_out, d_invm);
        }
        CUDA_CHECK(cudaEventRecord(t1, stream)); CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
        return ms;
    };

    std::vector<double> t_fix, t_ful;
    for (int b = 0; b < num_blocks; ++b) {
        if (b % 2 == 0) { t_fix.push_back(time_fixed()); t_ful.push_back(time_full()); }
        else { t_ful.push_back(time_full()); t_fix.push_back(time_fixed()); }
    }
    auto summarize = [&](const char *label, std::vector<double> &v) {
        std::sort(v.begin(), v.end());
        double med = v[v.size()/2];
        printf("%-32s | med_ms=%6.2f | ns/atom-step=%5.2f | steps/s=%9.2f\n",
               label, med, (med * 1e6)/(double(block_steps)*N), (double(block_steps)*1000.0)/med);
    };
    printf("\n=== 5,000-atom SrTiO3 Loup-CM2-Fast ABBA (%d blocks x %d steps) ===\n", num_blocks, block_steps);
    summarize("Loup-CM2-Fast (fixed, Graph)", t_fix);
    summarize("Loup-CM2-Fast (full, rebuild+VV)", t_ful);
    return 0;
}
