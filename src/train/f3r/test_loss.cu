#include "loss.cuh"
#include <cassert>
using namespace gym;

int main() {
    Frame a,b;
    a.has_F=b.has_F=true;
    a.n=b.n=1; a.Z=b.Z={14};
    a.pos={0,.01,0}; b.pos={0,-.01,0};
    Label first{},second{};
    first.n=second.n=1;
    first.partner=1; second.partner=-1;
    first.separation=second.separation=separation(a,b);
    double pred[6]={.04,0,0,-.08,0,0},ref[6]={.02,0,0,-.06,0,0},seed[6];
    Loss w; w.force=3;
    auto loss=[&]() {
        double v=force_loss(w,first,.5,pred,ref,seed);
        return v+force_loss(w,second,.5,pred+3,ref+3,seed+3);
    };
    // Opposite residuals ±.02 separated by .02: D = 2 eV/A^2.
    assert(std::abs(loss()-4)<1e-12 && std::abs(seed[0]-200)<1e-10 && std::abs(seed[3]+200)<1e-10);
    pred[1]=.003; pred[4]=.004; w.huber=.5; w.center=.3; w.pair=.7; w.sites=12;
    for (int k=0;k<6;++k) {
        constexpr double h=1e-7;
        loss(); double s=seed[k];
        pred[k]+=h; double plus=loss(); pred[k]-=2*h; double minus=loss(); pred[k]+=h;
        assert(std::abs((plus-minus)/(2*h)-s)<1e-7);
    }
    Label frame{};
    frame.n=2; frame.inv_volume=.1; frame.has_energy=frame.has_stress=true;
    frame.stress[3]=-.2; frame.energy=1;
    double W[6]={0,0,0,-1,0,0},sw[6],se;
    w.energy=2; w.stress=6;
    frame_loss(w,frame,.5,3,W,se,sw);
    assert(std::abs(se-1)<1e-12 && std::abs(sw[3]-.01)<1e-12 && !sw[4]);
    std::puts("PASS: antipodal sign, 2delta denominator, robust pair FD, E/N and shear stress");
}
