#pragma once
#include "optimizer.cuh"
#include <fstream>

namespace gym {
struct Progress {
    int step=0;
    uint64_t structures=0, atoms=0, edges=0;
    double seconds=0, loss=0;
};

// State is captured only after complete effective batches. The immutable
// configuration must match, even for an interruption within the first epoch.
inline uint64_t recipe(const Options& o, const Dataset& data, const f3r::Config& c,
                       const f3r::Layout& layout) {
    Fingerprint h=data.supervision;
    h.add(c.variant); h.add(c.width); h.add(c.chemical); h.add(c.rank); h.add(c.cutoff);
    h.add(c.species); h.add(c.e0);
    for (const auto& name:c.heads) h.add(name);
    for (const auto& b:layout.blocks) { h.add(b.name); h.add(b.offset); h.add(b.rows); h.add(b.cols); }
    auto& s=o.sampling;
    h.add(s.samples); h.add(s.replay); h.add(s.protect); h.add(s.batch);
    h.add(s.low_head); h.add(s.tail_head); h.add(s.paired_head); h.add(data.pair_length);
    h.add(o.micro); h.add(o.epochs); h.add(o.lr); h.add(o.final_lr); h.add(o.ema);
    h.add(o.seed); h.add(o.draw_seed); h.add(o.refresh); h.add(lrsk_opt::TS);
    auto& w=o.loss;
    h.add(w.energy); h.add(w.force); h.add(w.stress); h.add(w.sites);
    h.add(w.huber); h.add(w.center); h.add(w.pair);
    return h.hash;
}

class Restart {
    bool reading;
    std::fstream file;
    Fingerprint checksum;
    std::vector<float> staging;
    void bytes(void* p, size_t n) {
        if (!n) return;
        auto* raw=static_cast<char*>(p);
        if (reading) file.read(raw,n);
        else file.write(raw,n);
        checksum.bytes(p,n);
    }
    template<class T> void scalar(T& x) { bytes(&x,sizeof(x)); }
    void match(uint64_t expected) {
        auto actual=expected;
        scalar(actual);
        require(actual==expected, "incompatible restart version, training data, configuration or dimensions");
    }
    void indices(std::vector<int>& v) {
        match(v.size()); bytes(v.data(),v.size()*sizeof(int));
    }
    void tensor(float* p, size_t n) {
        match(n);
        staging.resize(n);
        const size_t len=n*sizeof(float);
        if (!reading) LFG1_CUDA_CHECK(cudaMemcpy(staging.data(),p,len,cudaMemcpyDeviceToHost));
        bytes(staging.data(),len);
        if (reading) LFG1_CUDA_CHECK(cudaMemcpy(p,staging.data(),len,cudaMemcpyHostToDevice));
    }
public:
    Restart(const std::string& path, bool load, uint64_t signature, Progress& progress,
            Sampler& draw, Optimizer& opt) : reading(load) {
        const auto part=path+".part";
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.open(reading ? path : part,std::ios::binary | (reading ? std::ios::in : std::ios::out|std::ios::trunc));
        match(0x46335247594d0001ULL);
        match(signature);
        scalar(progress.step); scalar(progress.structures); scalar(progress.atoms);
        scalar(progress.edges); scalar(progress.seconds); scalar(progress.loss);
        scalar(draw.rng.s);
        indices(draw.low); indices(draw.pool);
        if (reading && draw.order.empty()) draw.order.resize(draw.count);
        indices(draw.order);
        tensor(opt.live.p,opt.live.size); tensor(opt.ema.p,opt.ema.size);
        auto& soap=opt.soap;
        match(soap.h_desc.size());
        for (auto& d:soap.h_desc) {
            tensor(d.m,d.n);
            if (!d.is_soap) { tensor(d.v,d.n); tensor(d.vmax,d.n); }
        }
        // Every tile's V (centered history), L/R covariance and Q bases live
        // in one contiguous workspace; no device addresses go to disk.
        tensor(soap.d_ws,soap.ws_elems);
        const auto expected=checksum.hash;
        auto stored=expected;
        scalar(stored);
        require(stored==expected && (!reading || file.peek()==EOF), "corrupt or trailing restart state");
        file.close();
        if (!reading) require(!std::rename(part.c_str(),path.c_str()),"cannot publish "+path);
    }
};
} // namespace gym
