// Loup-Response (17 Dec 2026), §3, §7.1. Distinct input j<k and output i.
// A triple in L_c union L_d must put two atoms in one ball. The third
// belongs to reach_c = union_{d in R_c} L_d, including c. Use all centers.
#include <array>
#include <bitset>
#include <vector>

namespace {
constexpr int N=648;
using Mask=std::bitset<N>;
struct Row { Mask local,outer,reach,wedge; std::vector<int> centers; };
}

extern "C" void census(const double *dist,double a,double r,double pad,unsigned short *counts){
    std::array<Row,N> rows{};
    for(int c=0;c<N;c++)for(int j=0;j<N;j++){
        double d=dist[N*c+j];auto& u=rows[c];
        if(d<=a+pad) u.local.set(j);
        if(d<=r+pad) u.outer.set(j);
        if(d<4.8&&c!=j) u.wedge.set(j);
        if(d<=r+pad) rows[j].centers.push_back(c);
    }
    for(auto& row:rows)for(int c:row.centers)row.reach|=rows[c].local;
    // Walk centers containing j on their outer ball. For a bridge with k on
    // the local ball and j only in reach, walk k's centers separately below.
    for(int j=0;j<N;j++)for(int k=j+1;k<N;k++){
        Mask local,linear,bridge,star;
        for(int c:rows[j].centers){
            const auto& u=rows[c];
            bool lj=u.local[j],lk=u.local[k],rk=u.outer[k];
            if(lj&&lk){local|=u.local;linear|=u.outer;bridge|=u.reach;}
            if((lj&&rk)||lk){linear|=u.local;star|=u.outer;}
            if(rk) star|=u.local;
            if(lj&&u.reach[k]) bridge|=u.local;
        }
        for(int c:rows[k].centers)if(rows[c].local[k]&&rows[c].reach[j])bridge|=rows[c].local;
        Mask w=rows[j].wedge&rows[k].wedge;
        Mask all;all.set();all.reset(j);all.reset(k);
        Mask naive=w&~(rows[j].local|rows[k].local);
        *counts++=naive.count();
        for(auto population:{w,all}){
            *counts++=population.count();
            for(const auto& support:{local,linear,bridge,star,bridge|star}) *counts++=(population&~support).count();
        }
    }
}
