#pragma once
#include "options.hpp"
#include "model.hpp"
#include "loup_f3r/engine.cuh"
#include "loup_f_soap.cuh"

namespace gym {
template<class T> struct Device {
    T* p=nullptr;
    size_t size;
    explicit Device(size_t n) : size(n) {
        LFG1_CUDA_CHECK(loup::device_malloc(&p, size*sizeof(T)));
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void clear() { LFG1_CUDA_CHECK(cudaMemsetAsync(p,0,size*sizeof(T))); }
    void put(const T* data) { LFG1_CUDA_CHECK(cudaMemcpy(p,data,size*sizeof(T),cudaMemcpyHostToDevice)); }
    void get(T* data) const { LFG1_CUDA_CHECK(cudaMemcpy(data,p,size*sizeof(T),cudaMemcpyDeviceToHost)); }
};

inline double rate(const Options& o, int step, int steps) {
    const double warm=std::min(1.,step/std::max(1.,.05*steps));
    const double phase=3.141592653589793*(double(step)/steps);
    return warm*(o.final_lr+(o.lr-o.final_lr)*.5*(1+std::cos(phase)));
}

// Vyas et al., SOAP (arXiv:2409.11321, Algorithm 1); Loup-F's centered
// diagonal variance and cautious AMSGrad for vectors (Liang et al.,
// arXiv:2411.16085, Algorithm 1). Never let a wide matrix become Adam.
struct Optimizer {
    Device<float> live, grad, ema;
    loup_f_g1::LoupFSoapOptimizer<float> soap;
    explicit Optimizer(const f3r::Layout& layout, const Options& o)
        : live(layout.size), grad(layout.size), ema(layout.size) {
        auto& cfg=soap.cfg;
        cfg.soap_b1=cfg.soap_b2=.995;
        cfg.soap_center=true;
        cfg.soap_refresh=o.refresh;
        cfg.ema_decay=o.ema;
        cfg.soap_audit=true;
        cfg.grad_clip=1.;
        int next=0, vectors=0, wide=0;
        for (const auto& b:layout.blocks) {
            require(b.offset==next && b.rows>0 && b.cols>0 &&
                    int64_t(b.rows)*b.cols<=layout.size-next, "non-contiguous parameter layout: "+b.name);
            const int size=b.rows*b.cols;
            const bool matrix=b.rows>1 && b.cols>1;
            const int pid=soap.add_param(live.p+next,grad.p+next,ema.p+next,size,matrix);
            next+=size;
            if (!matrix) { vectors+=size; continue; }
            // Balance the last rectangles (e.g. 129 -> 65 + 64, not 128 + 1).
            // Each logical block starts at a representation boundary; the 64
            // cap keeps the two-sided projections on the shared-memory path.
            constexpr int cap=lrsk_opt::TS;
            const int nr=1+(b.rows-1)/cap, nc=1+(b.cols-1)/cap;
            if (std::max(b.rows,b.cols)>128) wide+=size;
            int coverage=0;
            for (int i=0; i<nr; ++i) for (int j=0; j<nc; ++j) {
                int r=int(int64_t(i)*b.rows/nr), c=int(int64_t(j)*b.cols/nc);
                int rows=int(int64_t(i+1)*b.rows/nr)-r, cols=int(int64_t(j+1)*b.cols/nc)-c;
                soap.add_soap_block(pid,r*b.cols+c,rows,cols);
                auto& tile=soap.h_mats.back();
                // Registration assumes compact rows. Preserve the PARENT pitch,
                // including when the eigensolver orients the shorter side first.
                tile.xi=rows<=cols ? b.cols : 1;
                tile.xj=rows<=cols ? 1 : b.cols;
                require(tile.pm && tile.pn && !tile.active_only && tile.nch==1 &&
                        tile.off+(tile.m-1)*tile.xi+(tile.n-1)*tile.xj<size,
                        "SOAP coverage failure: "+b.name);
                coverage+=tile.m*tile.n;
            }
            require(coverage==size,"incomplete SOAP matrix: "+b.name);
        }
        require(next==layout.size && next>vectors, "incomplete parameter registration");
        std::printf("[SOAP] parameters=%d two_sided=%d one_sided=0 adam=%d wide=%d tiles=%zu two_sided_fraction=%.8f beta=0.995 clip=1\n",
                    next,next-vectors,vectors,wide,soap.h_mats.size(),double(next-vectors)/next);
        soap.finalize();
    }
    void initialize(const f3r::Layout& layout, uint64_t seed) {
        auto values=layout.initialize(seed);
        require(values.size()==live.size,"initializer size mismatch");
        std::vector<float> p(values.begin(),values.end());
        live.put(p.data());
        LFG1_CUDA_CHECK(cudaMemcpy(ema.p,live.p,live.size*sizeof(float),cudaMemcpyDeviceToDevice));
    }
    void report() {
        soap.collect_peaks();
        double norm2=0;
        LFG1_CUDA_CHECK(cudaMemcpy(&norm2,soap.d_norm2,sizeof(norm2),cudaMemcpyDeviceToHost));
        require(std::isfinite(norm2),"non-finite gradient norm");
        std::printf("[SOAP-Audit] grad_norm=%.8g max_excess_step=%.8g\n",std::sqrt(norm2),
                    double(*std::max_element(soap.peaks.begin(),soap.peaks.end())));
    }
    void export_ema(const f3r::Config& config, const std::string& path) const {
        std::vector<float> p(ema.size);
        ema.get(p.data());
        for (float x:p) require(std::isfinite(x),"non-finite EMA");
        f3r::Weights weights{config,std::vector<double>(p.begin(),p.end())};
        weights.save(path+".part");
        require(!std::rename((path+".part").c_str(),path.c_str()),"cannot publish "+path);
    }
};
} // namespace gym
