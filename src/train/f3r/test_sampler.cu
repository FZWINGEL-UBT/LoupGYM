#include "images.hpp"
#include <cassert>
#include <set>
using namespace gym;

// The suffix is relative to OMat, not the last rows of the concatenation.
// A norm exactly 0.5 is NOT quiet; half the sites below threshold qualifies.
int main() {
    Dataset data;
    Sampling s;
    s.low_head="matpes"; s.tail_head="omat24";
    s.samples=6; s.protect=2; s.replay=1;
    data.train.resize(8);
    for (auto& f:data.train) {
        f.n=2; f.head_name=s.tail_head; f.has_F=true;
        f.F={.5,0,0,.5,0,0};
    }
    data.train[1].head_name=data.train[7].head_name=s.low_head;
    data.train[7].F[3]=.499;
    Sampler draw(data,s,42);
    for (int epoch=1;epoch<=5;++epoch) {
        draw.draw();
        std::multiset<int> ids(draw.order.begin(),draw.order.end());
        assert(ids.count(1)==1 && ids.count(7)==2 && ids.count(5)==1 && ids.count(6)==1);
        assert(ids.count(0)+ids.count(2)+ids.count(3)+ids.count(4)==1);
    }
    s.samples=4;
    try { Sampler invalid(data,s,42); return 1; } catch (const std::runtime_error&) {}
    s={}; s.paired_head="pbesol"; s.batch=4;
    data.pair_length={0,.02,0,0,.04,0,0,0};
    Sampler pairs(data,s,42);
    for (int epoch=1;epoch<=5;++epoch) {
        pairs.draw();
        for (int i:{1,4}) {
            auto k=std::find(pairs.order.begin(),pairs.order.end(),i)-pairs.order.begin();
            assert(k<7 && !(k%2) && pairs.order[k+1]==i+1);
        }
    }
    Frame f;
    f.n=2; f.cell[0]=4.; f.cell[1]=.5;
    f.pos={0,0,0,7.625,.5,0};
    loup_f_g1::build_frame_csr(f,5.,f.csr1);
    auto src=f.csr1;
    compact_images(f);
    assert(!src.col.empty() && f.csr1.dx.empty());
    for (int i=0;i<2;++i) for (int e=src.row[i];e<src.row[i+1];++e) {
        int code=f.csr1.col[e],j=code&65535;
        double image[3];
        image_vector(f,code,image);
        assert(src.col[e]==j && f.pos[j*3]-f.pos[i*3]+image[0]==src.dx[e]);
        assert(f.pos[j*3+1]-f.pos[i*3+1]+image[1]==src.dy[e]);
    }
    f.pos[3]+=4*32; f.pos[4]+=.5*32;
    loup_f_g1::build_frame_csr(f,5.,f.csr1);
    src=f.csr1;
    compact_images(f);
    assert(src.col==f.csr1.col && src.dx==f.csr1.dx);
    std::puts("PASS: replay boundaries, intact doublets, periodic images and distant unwrapped fallback");
}
