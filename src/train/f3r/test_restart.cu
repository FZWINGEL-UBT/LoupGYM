#include "restart.cuh"
#include <cassert>
#include <unistd.h>

using namespace gym;

// Isolate restart fidelity from atomic reductions in the physical engine. Feed
// both optimizers the same exact, nonconstant gradients through a SOAP refresh,
// an epoch boundary and a partially consumed replay permutation.
int main() {
    Options o;
    o.refresh=2; o.epochs=2;
    auto& s=o.sampling;
    s.low_head="matpes"; s.tail_head="omat24"; s.batch=4; s.samples=12; s.replay=2; s.protect=2;
    Dataset data;
    for (int i=0;i<16;++i) {
        Frame f;
        f.n=1; f.has_F=true; f.F={.01*i,0,0};
        f.head_name=i<6 ? s.low_head : s.tail_head;
        data.train.push_back(std::move(f));
    }
    f3r::Config c;
    c.narrow(); c.species={8,14}; c.heads={s.low_head,s.tail_head}; c.e0={0,0,0,0};
    f3r::Layout layout(c);
    uint64_t signature=recipe(o,data,c,layout);
    Optimizer direct(layout,o),continued(layout,o);
    Sampler original(data,s,42),restored(data,s,42);
    Progress a,b;
    direct.initialize(layout.initialize(o.seed));
    original.draw();
    auto update=[&](Optimizer& opt, Sampler& draw, Progress& p) {
        if (p.step==3) draw.draw();
        Rng64 rng(draw.hash()+p.step);
        std::vector<float> g(layout.size);
        for (auto& x:g) x=rng.unif(-.001,.001);
        opt.grad.put(g.data());
        ++p.step; p.structures+=s.batch;
        opt.soap.step(rate(o,p.step,6),p.step);
    };
    update(direct,original,a); update(direct,original,a);
    char path[]="f3r-resume-XXXXXX";
    int fd=mkstemp(path);
    if (fd<0) return 1;
    close(fd);
    Restart(path,false,signature,a,original,direct);
    Restart(path,true,signature,b,restored,continued);
    std::remove(path);
    std::vector<float> left(layout.size),right(layout.size);
    auto same=[&]() {
        assert(a.step==b.step && a.structures==b.structures && original.order==restored.order &&
               original.rng.s==restored.rng.s && original.pool==restored.pool && original.low==restored.low);
        direct.live.get(left.data()); continued.live.get(right.data()); assert(left==right);
        direct.ema.get(left.data()); continued.ema.get(right.data()); assert(left==right);
    };
    same();
    for (int t=3;t<=6;++t) {
        update(direct,original,a); update(continued,restored,b);
        same();
    }
    std::puts("PASS: identical live, EMA, RNG and replay after resume, epoch change and basis refresh");
}
