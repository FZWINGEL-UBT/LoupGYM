#pragma once
#include "options.hpp"
#include "loup_f3r/engine.cuh"
#include <map>

namespace gym {
// Negative entries are explicitly new target rows. Only these rows retain
// the target's seed initialization, exactly as in the paired scratch run.
template<class T> std::vector<int> transfer_rows(const std::vector<T>& src, const std::vector<T>& dst,
        const std::set<T>& fresh, bool drop, const std::string& kind) {
    std::vector<int> rows;
    int added=0;
    for (const auto& key:dst) {
        auto it=std::find(src.begin(),src.end(),key);
        if (it==src.end()) {
            require(fresh.count(key),"--init-from: missing target "+kind+"; declare --init-new-"+kind);
            ++added;
            rows.push_back(-1);
        } else rows.push_back(int(it-src.begin()));
    }
    require(size_t(added)==fresh.size(),"--init-new-"+kind+" must name absent source rows present in TRAIN");
    size_t shared=rows.size()-added;
    require(drop || shared==src.size(),"--init-from: unused source "+kind+"; declare --init-drop-unused");
    std::printf("[Init] %s shared=%zu new=%d dropped=%zu\n",kind.c_str(),shared,added,src.size()-shared);
    return rows;
}

inline std::vector<double> transfer(const f3r::Weights& source, const f3r::Config& target,
                                    const f3r::Layout& layout, const Options& o) {
    const auto& c=source.config;
    require(c.variant==target.variant && c.width==target.width && c.rank==target.rank &&
            c.chemical==target.chemical && c.cutoff==target.cutoff,
            "--init-from: incompatible variant, width, rank, chemical width or cutoff");
    const auto species=transfer_rows(c.species,target.species,o.new_species,o.drop_unused,"species");
    const auto heads=transfer_rows(c.heads,target.heads,o.new_heads,o.drop_unused,"head");
    const f3r::Layout original(c);
    std::map<std::string,const f3r::Block*> blocks;
    for (const auto& b:original.blocks)
        require(blocks.emplace(b.name,&b).second,"duplicate source block "+b.name);
    auto result=o.new_species.empty() && o.new_heads.empty()
            ? std::vector<double>(layout.size) : layout.initialize(o.seed);
    int copied=0;
    for (const auto& dst:layout.blocks) {
        auto it=blocks.find(dst.name);
        require(it!=blocks.end(),"--init-from: missing source block "+dst.name);
        const auto& src=*it->second;
        blocks.erase(it);
        const auto* in=source.theta.data()+src.offset;
        auto* out=result.data()+dst.offset;
        const bool readout=dst.name.size()>7 && dst.name.compare(dst.name.size()-7,7,".energy")==0;
        const auto* rows=dst.name=="element" ? &species : dst.name=="method" || readout ? &heads : nullptr;
        require(src.cols==dst.cols && (rows ? rows->size()==size_t(dst.rows) &&
                size_t(src.rows)==(rows==&heads ? c.heads.size() : c.species.size()) : src.rows==dst.rows),
                "--init-from: incompatible block "+dst.name);
        if (!rows) {
            std::copy_n(in,dst.rows*dst.cols,out);
            copied+=dst.rows*dst.cols;
        } else for (int j=0;j<dst.rows;++j) {
            int k=(*rows)[j];
            if (k<0) continue;
            std::copy_n(in+k*src.cols,src.cols,out+j*dst.cols);
            copied+=dst.cols;
        }
    }
    require(blocks.empty(),"--init-from: unconsumed source blocks");
    std::printf("[Init] copied=%d fresh=%d e0=TRAIN optimizer=fresh\n",copied,layout.size-copied);
    return result;
}
} // namespace gym
