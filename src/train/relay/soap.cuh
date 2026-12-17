#pragma once

#include "../lrsk/lrsk_full_soap.cuh"
#include <algorithm>
#include <stdexcept>
#include <vector>

// SOAP (Vyas et al., arXiv:2409.11321) on independent, two-sided tiles;
// cautious Adam (Liang et al., arXiv:2411.16085) on each remaining vector.
class RelaySoap {
    using Param = lrsk_opt::PDesc<float>;
    using Matrix = lrsk_opt::SoapMat;

    static void ck(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    template<class T> struct Buffer {
        T* ptr = nullptr;
        Buffer() = default;
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
        ~Buffer() { if (ptr) cudaFree(ptr); }
        void alloc(size_t n) { ck(cudaMalloc(&ptr, n * sizeof(T))); }
        void upload(const std::vector<T>& v) {
            alloc(v.size());
            ck(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    };

    Buffer<Param> params_;
    Buffer<Matrix> matrices_;
    Buffer<int> soap_ids_, adam_ids_;
    Buffer<int2> units_, eigen_;
    Buffer<float> state_, workspace_;
    Buffer<double> norm2_;
    float* scales_;
    int nsoap_, nadam_, ntiles_, step_ = 0;

public:
    // p and g are caller-owned, flat device arrays. Only optimizer state is owned here.
    RelaySoap(float* p, float* g, int species, int hidden, bool prepass) {
        constexpr int tile = lrsk_opt::TS;
        // A single column marks a vector. No alignment gaps between tensors or species.
        const int shape[][2] = {{8, 15}, {species * (prepass ? 6 : 5), 15}, {23, 1}, {64, hidden},
                                {hidden, 1}, {hidden, 1}, {1, 1}};
        long stride = 0;
        for (auto& s : shape) stride += s[0] * s[1];
        const long count = species * stride;
        state_.alloc(3 * count + 6);
        float* m = state_.ptr + count;
        float* aux = m + count; // Adam v or SOAP clipped gradient, on disjoint slices
        scales_ = aux + count;
        ck(cudaMemcpy(state_.ptr, p, count * sizeof(float), cudaMemcpyDeviceToDevice));
        ck(cudaMemset(m, 0, 2 * count * sizeof(float)));
        norm2_.alloc(1);

        std::vector<Param> params;
        std::vector<Matrix> matrices;
        std::vector<int> soap, adam;
        std::vector<int2> units, eigen;
        long used = 0;
        auto reserve = [&](int n) {
            const long start = used;
            used += n;
            return start;
        };
        long off = 0;
        for (int z = 0; z < species; ++z) {
            for (auto& s : shape) {
                const int rows = s[0], cols = s[1];
                const bool matrix = cols > 1;
                const int pid = static_cast<int>(params.size());
                (matrix ? soap : adam).push_back(pid);
                Param q{};
                q.p = p + off;
                q.g = g + off;
                q.ema = state_.ptr + off;
                q.m = m + off;
                if (matrix) q.dir = aux + off;
                else q.v = aux + off;
                q.n = rows * cols;
                q.is_soap = matrix;
                q.lr_scale = 1.f;
                params.push_back(q);
                off += q.n;
                if (!matrix) continue;

                // All columns fit in one shared-memory tile. Split tall matrices by
                // rows so even a wide hidden layer gets both preconditioners.
                for (int row = 0; row < rows; row += tile) {
                    const int h = std::min(tile, rows - row);
                    Matrix a{};
                    a.param = pid;
                    a.off = row * cols;
                    a.m = std::min(h, cols);
                    a.n = std::max(h, cols);
                    a.xi = h <= cols ? cols : 1;
                    a.xj = h <= cols ? 1 : cols;
                    a.pm = a.pn = a.nch = a.use_smem = 1;
                    a.Lm = reserve(a.m * a.m);
                    a.Qm = reserve(a.m * a.m);
                    a.Rn = reserve(a.n * a.n);
                    a.Qn = reserve(a.n * a.n);
                    a.V = reserve(a.m * a.n);
                    const int id = static_cast<int>(matrices.size());
                    matrices.push_back(a);
                    units.push_back(make_int2(id, 0));
                    eigen.push_back(make_int2(id, 0));
                    eigen.push_back(make_int2(id, 1));
                }
            }
        }
        nsoap_ = static_cast<int>(soap.size());
        nadam_ = static_cast<int>(adam.size());
        ntiles_ = static_cast<int>(units.size());
        params_.upload(params);
        matrices_.upload(matrices);
        soap_ids_.upload(soap);
        adam_ids_.upload(adam);
        units_.upload(units);
        eigen_.upload(eigen);
        workspace_.alloc(used);
        ck(cudaMemset(workspace_.ptr, 0, used * sizeof(float)));
        for (const auto& a : matrices) {
            lrsk_opt::k_init_eye<<<(a.m * a.m + 255) / 256, 256>>>(workspace_.ptr + a.Qm, a.m);
            lrsk_opt::k_init_eye<<<(a.n * a.n + 255) / 256, 256>>>(workspace_.ptr + a.Qn, a.n);
        }
        ck(cudaGetLastError());
    }

    const float* ema() const { return state_.ptr; }

    void step(float lr, float beta, float decay, int freq) {
        using namespace lrsk_opt;
        constexpr double eps = 1e-8, max_norm = 1.0, soap_mult = 1.5;
        constexpr size_t smem = 2 * TS * LDV * sizeof(float);
        if (freq < 1) throw std::invalid_argument("SOAP refresh frequency must be positive");
        const bool refresh = step_ % freq == 0;
        ++step_;
        const int np = nsoap_ + nadam_;
        ck(cudaMemsetAsync(norm2_.ptr, 0, sizeof(double)));
        k_grad_norm2<<<dim3(4, np), 256>>>(params_.ptr, np, norm2_.ptr);
        k_opt_prep<<<1, 1>>>(norm2_.ptr, max_norm, lr, beta, beta, beta, beta, decay, step_, scales_);
        k_caut_adam_compact<<<nadam_, 256>>>(params_.ptr, adam_ids_.ptr, scales_, beta, beta, eps, 1);
        k_soap_prep_params<<<dim3(4, nsoap_), 256>>>(params_.ptr, soap_ids_.ptr, scales_,
                                                     lr, soap_mult, 0.0, beta);
        // On non-refresh steps the covariance kernel also applies the update.
        k_soap_a<<<ntiles_, 256, smem>>>(matrices_.ptr, units_.ptr, params_.ptr, scales_,
                                         workspace_.ptr, lr * soap_mult, beta, eps, refresh);
        if (refresh) {
            k_soap_eig<<<2 * ntiles_, 256, smem>>>(matrices_.ptr, eigen_.ptr, workspace_.ptr,
                                                   step_ == 1 ? 30 : 4, 1e-4);
            k_soap_ap<<<ntiles_, 256, smem>>>(matrices_.ptr, units_.ptr, params_.ptr, scales_,
                                              workspace_.ptr, lr * soap_mult, beta, eps);
        }
        ck(cudaGetLastError());
    }
};
