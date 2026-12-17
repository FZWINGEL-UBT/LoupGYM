#pragma once
#include "optimizer.cuh"
#include "loss.cuh"
#include "images.hpp"

namespace gym {
struct Capacity {
    int n=0, edges=0, frames=0;
    int outputs() const { return 7*frames+3*n; }
    size_t bytes() const {
        return frames*sizeof(Label)+(6ULL*n+3ULL*edges)*sizeof(double)+(frames+3ULL*n+1+edges)*sizeof(int);
    }
};

inline Capacity prepare(Dataset& data, const Options& o, double cutoff) {
    const loup_f_g1::ZblTable core(2,data.vocab);
    int atoms=0, edges=1;
    size_t resident=0, raw_edges=0, packed=0;
    bool active=false;
    for (auto* split:{&data.train,&data.valid}) {
        const bool fit=split==&data.train;
        loup_f_g1::frame_ranges(split->size(),o.threads,[&](size_t begin,size_t end) {
            for (size_t i=begin;i<end;++i) {
                auto& f=(*split)[i];
                loup_f_g1::build_frame_csr(f,cutoff,f.csr1);
                if (fit && f.has_E) {
                    // Only the TRAIN ridge fit needs E-E_ZBL. Engine::evaluate
                    // adds both offsets itself; NEVER subtract from raw labels.
                    loup_f_g1::precompute_frame_zbl(f,core);
                    std::vector<double>().swap(f.F_zbl);
                }
                compact_images(f);
            }
            return std::string{};
        });
        for (auto& f:*split) {
            atoms=std::max(atoms,f.n);
            edges=std::max(edges,int(f.csr1.col.size()));
            const auto& el=f.csr1;
            raw_edges+=el.col.size();
            if (el.dx.empty()) packed+=el.col.size();
            resident+=(el.row.capacity()+el.col.capacity())*sizeof(int)
                     +(el.dx.capacity()+el.dy.capacity()+el.dz.capacity())*sizeof(double);
            if (fit) active |= (f.has_E && o.loss.energy) || (f.has_F && o.loss.force) || (f.has_S && o.loss.stress);
        }
    }
    std::printf("[CSR] edges=%zu packed=%zu resident_bytes=%zu unpacked_edge_bytes=%zu\n",
                raw_edges,packed,resident,raw_edges*(sizeof(int)+3*sizeof(double)));
    require(active,"no labels for active training objectives");
    loup_f_g1::fit_per_head_e0(data.train,data.vocab);
    // Avoid provisioning microbatch * largest outlier. Pack fewer structures
    // when an outlier is drawn, never breaking an optimizer batch or pair.
    int unit=o.sampling.paired_head.empty()?1:2;
    return {std::max(atoms*unit,32*o.micro),std::max(edges*unit,2048*o.micro),o.micro};
}

// A single H2D per disjoint CSR. Host slots are reusable as soon as the copy
// has completed; GPU consumers and the next upload are ordered on stream 0.
struct Packet {
    Label* labels;
    double *xyz,*force,*image;
    int *heads,*frame,*species,*row,*col;
    Packet(unsigned char* base, Capacity c) {
        labels=reinterpret_cast<Label*>(base);
        xyz=reinterpret_cast<double*>(labels+c.frames);
        force=xyz+3*c.n; image=force+3*c.n;
        heads=reinterpret_cast<int*>(image+3*c.edges);
        frame=heads+c.frames; species=frame+c.n; row=species+c.n; col=row+c.n+1;
    }
};
struct Slot {
    unsigned char* host=nullptr;
    cudaEvent_t copied;
    Slot() { LFG1_CUDA_CHECK(cudaEventCreateWithFlags(&copied,cudaEventDisableTiming)); }
    ~Slot() { cudaEventDestroy(copied); cudaFreeHost(host); }
};
struct Batches {
    Capacity limit;
    Slot slots[3];
    unsigned cursor=0;
    Device<unsigned char> storage;
    Device<double> outputs, seeds;
    explicit Batches(Capacity c) : limit(c),storage(c.bytes()),outputs(c.outputs()),seeds(c.outputs()) {
        for (auto& slot:slots) LFG1_CUDA_CHECK(cudaMallocHost(&slot.host,c.bytes()));
    }
    static f3r::Output view(double* p, int b) { return {p,p+7*b,p+b}; }
    struct Batch {
        f3r::Graph g;
        Label* labels;
        double* ref;
        f3r::Output pred,seed;
    };
    Batch upload(const Frame* data, const int* ids, int available, const double* pair) {
        auto index=[&](int i) { return ids ? ids[i] : i; };
        auto at=[&](int i)->const Frame& { return data[index(i)]; };
        Capacity c;
        while (c.frames<available) {
            int i=c.frames, unit=pair && pair[index(i)] ? 2 : 1;
            if (i+unit>limit.frames || i+unit>available) break;
            int n=c.n, edges=c.edges;
            for (int j=i;j<i+unit;++j) { n+=at(j).n; edges+=int(at(j).csr1.col.size()); }
            if (n>limit.n || edges>limit.edges) break;
            c={n,edges,i+unit};
        }
        require(c.frames>0,"cannot pack complete training unit");
        auto& slot=slots[cursor++%3];
        LFG1_CUDA_CHECK(cudaEventSynchronize(slot.copied));
        Packet h(slot.host,c),d(storage.p,c);
        int atom=0,edge=0;
        for (int b=0;b<c.frames;++b) {
            const auto& f=at(b);
            auto& target=h.labels[b];
            target.energy=f.E;
            target.inv_volume=f.has_S ? 1./f.vol : 0;
            constexpr int voigt[]={0,4,8,1,2,5};
            for (int k=0;k<6;++k) target.stress[k]=f.S[voigt[k]];
            target.weight=f.weight; target.n=f.n;
            target.has_energy=f.has_E; target.has_force=f.has_F; target.has_stress=f.has_S;
            target.separation=pair ? pair[index(b)] : 0;
            target.partner=target.separation ? f.n : 0;
            if (b && h.labels[b-1].partner>0) {
                target.partner=-f.n; target.separation=h.labels[b-1].separation;
            }
            h.heads[b]=f.head_id;
            std::fill_n(h.frame+atom,f.n,b);
            std::copy_n(f.pos.data(),3*f.n,h.xyz+3*atom);
            if (f.has_F) std::copy_n(f.F.data(),3*f.n,h.force+3*atom);
            std::copy_n(f.sp.data(),f.n,h.species+atom);
            const auto& el=f.csr1;
            for (int i=0;i<f.n;++i) {
                h.row[atom+i]=edge;
                for (int e=el.row[i];e<el.row[i+1];++e,++edge) {
                    const int j=el.col[e];
                    if (el.dx.empty()) {
                        h.col[edge]=atom+(j&65535);
                        image_vector(f,j,h.image+3*edge);
                    } else {
                        h.col[edge]=atom+j;
                        h.image[3*edge]=el.dx[e]-(f.pos[3*j]-f.pos[3*i]);
                        h.image[3*edge+1]=el.dy[e]-(f.pos[3*j+1]-f.pos[3*i+1]);
                        h.image[3*edge+2]=el.dz[e]-(f.pos[3*j+2]-f.pos[3*i+2]);
                    }
                }
            }
            atom+=f.n;
        }
        h.row[c.n]=edge;
        LFG1_CUDA_CHECK(cudaMemcpyAsync(storage.p,slot.host,c.bytes(),cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaEventRecord(slot.copied));
        return {{c.n,c.edges,0,d.species,d.row,d.col,d.xyz,d.image,c.frames,d.frame,d.heads},
                 d.labels,d.force,view(outputs.p,c.frames),view(seeds.p,c.frames)};
    }
};
} // namespace gym
