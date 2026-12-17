#pragma once
#include <cuda_runtime.h>
#include "extxyz_dataset.hpp"
#include <climits>
#include <numeric>
#include <stdexcept>

namespace gym {
using loup_f_g1::Frame;
using loup_f_g1::Vocab;
using loup_f_g1::Rng64;
using loup_f_g1::shuffle_indices;
using Frames = std::vector<Frame>;

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Draw hashes deliberately mix frame indices, not bytes, as in Gate 1.
constexpr uint64_t basis = 14695981039346656037ULL;
inline uint64_t mix(uint64_t hash, uint64_t v) { return (hash ^ v) * 1099511628211ULL; }

struct Fingerprint {
    uint64_t hash = basis;
    void bytes(const void* ptr, size_t n) {
        const auto* p = static_cast<const unsigned char*>(ptr);
        while (n--) hash = mix(hash, *p++);
    }
    template<class T> void add(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&v, sizeof(v));
    }
    void add(const std::string& v) { add(v.size()); bytes(v.data(), v.size()); }
    template<class T> void add(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        add(v.size()); bytes(v.data(), v.size() * sizeof(T));
    }
};

struct Source { std::string head, path; bool paired=false; };
struct Sampling {
    int batch = 256, samples = 0, replay = 0, protect = 0;
    std::string low_head, tail_head, paired_head;
};

// Each adjacent doublet must be an actual labelled displacement, not just two
// consecutive trajectory frames. Separation = 2*delta, independently per pair.
inline double separation(const Frame& a, const Frame& b) {
    require(a.has_F && b.has_F && a.weight == b.weight && a.head_id == b.head_id &&
            a.Z == b.Z && std::equal(a.cell, a.cell+9, b.cell) && std::equal(a.pbc, a.pbc+3, b.pbc),
            "displacement pair requires equal cell, PBC, ordered atoms, head and weight, and force labels");
    double length = 0;
    for (int i=0; i<a.n; ++i) {
        double d2 = 0;
        for (int k=3*i; k<3*i+3; ++k) {
            const double x = a.pos[k] - b.pos[k];
            d2 += x*x;
        }
        if (d2 > 1e-20) {
            require(!length, "displacement pair changes multiple sites");
            length = std::sqrt(d2);
        }
    }
    require(length > 0 && std::isfinite(length), "invalid displacement separation");
    return length;
}

struct Dataset {
    Vocab vocab;
    Frames train, valid;
    Fingerprint supervision;
    std::vector<double> pair_length, valid_length; // nonzero only on the first frame of a doublet

    void read(const std::vector<Source>& files, bool training, const Sampling& s, int threads) {
        auto& dst = training ? train : valid;
        for (const auto& file : files) {
            Frames frames;
            std::string error;
            if (!loup_f_g1::read_extxyz_checked(file.path, vocab, file.head, 1., training, frames, &error, threads))
                throw std::runtime_error(error);
            require(dst.size()+frames.size() <= INT_MAX, "too many frames for 32-bit draw indices");
            for (const auto& f : frames) {
                require(f.head_name == file.head, "ExtXYZ head conflicts with method: " + file.path);
                require(!f.has_S || (f.vol > 1e-9 && std::isfinite(f.vol)), "stress without finite volume");
                for (double x : f.S) require(std::isfinite(x), "non-finite stress");
                require(f.has_E || f.has_F || f.has_S, "frame without labels: " + file.path);
                if (!training) continue;
                auto& h = supervision;
                h.add(f.head_name); h.add(f.weight); h.add(f.cell); h.add(f.pbc);
                h.add(f.Z); h.add(f.pos); h.add(f.has_E); h.add(f.E);
                h.add(f.has_F); h.add(f.F); h.add(f.has_S); h.add(f.S);
            }
            auto& lengths=training ? pair_length : valid_length;
            const bool paired=training ? file.head==s.paired_head : file.paired;
            if (paired || !lengths.empty()) lengths.resize(dst.size()+frames.size());
            if (paired) {
                require(frames.size()%2 == 0, "paired input must contain complete adjacent doublets");
                for (size_t i=0; i<frames.size(); i+=2)
                    lengths[dst.size()+i] = separation(frames[i],frames[i+1]);
            }
            loup_f_g1::append_frames(dst, std::move(frames));
        }
    }
};

// Reproduce Gate 1's SplitMix64 stream, including the previous epoch's
// permutations. Saving the seed alone is NOT sufficient for a mid-epoch resume.
struct Sampler {
    Rng64 rng;
    int count, replay, ordinary = 0;
    std::vector<int> fixed, low, pool, order;
    Sampler(const Dataset& data, const Sampling& s, uint64_t seed)
        : rng(seed+777), count(s.samples ? s.samples : int(data.train.size())), replay(s.replay) {
        const int n = int(data.train.size());
        require(n > 0 && count > 0 && count <= n, "epoch sample count outside training pool");
        order.reserve(n);
        if (replay) {
            require(s.samples && s.paired_head.empty() && s.low_head != s.tail_head,
                    "replay needs an explicit budget and distinct heads, without pairs");
            int remaining = s.protect;
            // Low and ordinary pools retain reverse order. Protect only the
            // specified head's suffix, even if other heads follow in the file.
            for (int i=n-1; i>=0; --i) {
                const Frame& f = data.train[i];
                if (f.head_name == s.low_head) {
                    require(f.has_F, "low-force replay requires forces");
                    fixed.push_back(i);
                    int quiet=0;
                    for (int a=0; a<f.n; ++a) {
                        const double* v=&f.F[3*a];
                        quiet += v[0]*v[0]+v[1]*v[1]+v[2]*v[2] < .25;
                    }
                    if (2*quiet >= f.n) low.push_back(i);
                } else if (remaining && f.head_name == s.tail_head) {
                    fixed.push_back(i); --remaining;
                } else pool.push_back(i);
            }
            require(!remaining && replay <= int(low.size()), "protected or low-force quota exceeds eligible pool");
            ordinary = count-int(fixed.size())-replay;
            require(ordinary >= 0 && ordinary <= int(pool.size()), "epoch cannot satisfy replay quotas");
            std::reverse(fixed.begin(),fixed.end());
            std::printf("[Balance] low_head=%s base=%zu eligible=%zu replay=%d tail_head=%s protected=%d other=%d\n",
                        s.low_head.c_str(),fixed.size()-s.protect,low.size(),replay,
                        s.protect ? s.tail_head.c_str() : "-",s.protect,ordinary);
        } else if (!s.paired_head.empty()) {
            require(!s.samples && !(s.batch%2), "paired training needs full epochs and even batch");
            for (int i=0; i<n; ++i) {
                if (data.pair_length[i]) { fixed.push_back(i); ++i; }
                else pool.push_back(i);
            }
            require(!fixed.empty(), "no paired training frames");
        } else {
            order.resize(n);
            std::iota(order.begin(), order.end(), 0);
        }
    }
    void draw() {
        if (replay) {
            shuffle_indices(low,rng); shuffle_indices(pool,rng);
            order.assign(low.begin(), low.begin()+replay);
            order.insert(order.end(), fixed.begin(), fixed.end());
            order.insert(order.end(), pool.end()-ordinary, pool.end());
            shuffle_indices(order,rng);
        } else if (!fixed.empty()) {
            shuffle_indices(pool,rng);
            order.clear();
            for (int i : fixed) { order.push_back(i); order.push_back(i+1); }
            order.insert(order.end(), pool.begin(), pool.end());
            for (int i=count/2-1; i>0; --i) {
                const int j=int(rng.next()%uint64_t(i+1));
                std::swap(order[2*i],order[2*j]);
                std::swap(order[2*i+1],order[2*j+1]);
            }
        } else shuffle_indices(order,rng);
    }
    uint64_t hash() const {
        uint64_t h=basis;
        for (int i=0; i<count; ++i) h=mix(h,order[i]);
        return h;
    }
};
} // namespace gym
