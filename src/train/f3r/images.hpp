#pragma once
#include "sampler.hpp"

namespace gym {
// After TRAIN E0 fitting preparation, keep only the local neighbour (16 bits)
// and three signed five-bit lattice shifts in the existing CSR column. Large
// cells or widely unwrapped coordinates retain the exact displacement arrays.
// A nonempty compact list is distinguished by an empty dx array.
inline void image_vector(const Frame& f, int code, double* image) {
    int a=((code>>16)&31)-16, b=((code>>21)&31)-16, c=((code>>26)&31)-16;
    for (int k=0;k<3;++k) image[k]=a*f.cell[k]+b*f.cell[3+k]+c*f.cell[6+k];
}

inline void compact_images(Frame& f) {
    auto& el=f.csr1;
    if (f.n>65536 || el.col.empty()) return;
    const bool periodic=f.pbc[0] || f.pbc[1] || f.pbc[2];
    double inv[9]={};
    if (periodic && !loup_f_g1::inv3x3(f.cell,inv)) return;
    std::vector<int> codes(el.col.size());
    for (int i=0;i<f.n;++i) for (int e=el.row[i];e<el.row[i+1];++e) {
        int j=el.col[e], code=j;
        double d[3]={el.dx[e],el.dy[e],el.dz[e]}, delta[3], shift[3];
        for (int k=0;k<3;++k) {
            delta[k]=f.pos[3*j+k]-f.pos[3*i+k];
            shift[k]=d[k]-delta[k];
        }
        for (int k=0;k<3;++k) {
            double x=f.pbc[k] ? std::round(shift[0]*inv[k]+shift[1]*inv[3+k]+shift[2]*inv[6+k]) : 0;
            if (!(x>=-16 && x<=15)) return;
            code|=(int(x)+16)<<(16+5*k);
        }
        image_vector(f,code,shift);
        for (int k=0;k<3;++k) if (delta[k]+shift[k]!=d[k]) return;
        codes[e]=code;
    }
    el.col.swap(codes);
    std::vector<double>().swap(el.dx);
    std::vector<double>().swap(el.dy);
    std::vector<double>().swap(el.dz);
}
} // namespace gym
