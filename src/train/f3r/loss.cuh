#pragma once
#include "options.hpp"
#include "loup_f3r/engine.cuh"

namespace gym {
struct Label {
    double energy, stress[6], inv_volume, weight;
    int n, partner; // signed atom offset to corresponding atom; zero if unpaired
    double separation;
    bool has_energy, has_force, has_stress;
};

// Both partners contribute to the mean over structures. The loss of either
// partner is identical for a doublet, so its gradient needs BOTH occurrences.
// D = (error_plus - error_minus)/(2*delta); M = (error_plus + error_minus)/2.
__host__ __device__ inline double force_loss(const Loss& w, const Label& f, double scale,
        const double* pred, const double* ref, double* seed) {
    const bool paired = f.partner && w.pair;
    double d[3], m[3], d2=0, m2=0;
    for (int k=0;k<3;++k) {
        double e=pred[k]-ref[k];
        int j=k+3*f.partner;
        double other=paired ? pred[j]-ref[j] : 0;
        d[k]=paired ? (e-other)/f.separation : e;
        m[k]=paired ? (e+other)*.5 : 0;
        d2+=d[k]*d[k]; m2+=m[k]*m[k];
    }
    double root=w.huber ? sqrt(1+d2/(3*w.huber*w.huber)) : 1;
    double factor=scale*w.force/(3.*(w.sites ? w.sites : f.n));
    double mult=paired ? w.pair : 1;
    for (int k=0;k<3;++k)
        seed[k]=2*factor*(mult*d[k]/root*(paired ? 2/f.separation : 1)+w.center*m[k]);
    return factor*(mult*2*d2/(1+root)+w.center*m2);
}

// strain stores +dE/deformation, not negative virial or stress. Upper
// triangular engineering shears are independent, with no factor of two.
__host__ __device__ inline double frame_loss(const Loss& w, const Label& f, double scale,
        double energy, const double* strain, double& se, double* sw) {
    double e=f.has_energy ? (energy-f.energy)/f.n : 0;
    se=2*scale*w.energy*e/f.n;
    double loss=scale*w.energy*e*e;
    for (int k=0;k<6;++k) {
        double s=f.has_stress ? strain[k]*f.inv_volume-f.stress[k] : 0;
        sw[k]=2*scale*w.stress*s*f.inv_volume/6;
        loss+=scale*w.stress*s*s/6;
    }
    return loss;
}

__global__ void loss_seeds(f3r::Graph g, const Label* labels, const double* force,
                           f3r::Output pred, f3r::Output seed, Loss w, int batch, double* loss) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=g.n) return;
    double value=0;
    if (i<g.frames) {
        const auto& f=labels[i];
        value=frame_loss(w,f,f.weight/batch,pred.energy[i],pred.strain+6*i,
                         seed.energy[i],seed.strain+6*i);
    }
    const auto& f=labels[g.frame[i]];
    if (f.has_force)
        value+=force_loss(w,f,f.weight/batch,pred.force+3*i,force+3*i,seed.force+3*i);
    else for (int k=0;k<3;++k) seed.force[3*i+k]=0;
    atomicAdd(loss,value);
}

struct Error {
    double sum2=0, absolute=0, count=0;
    __device__ void record(double error) {
        atomicAdd(&sum2,error*error); atomicAdd(&absolute,fabs(error)); atomicAdd(&count,1.);
    }
    double rmse() const { return count ? 1000*std::sqrt(sum2/count) : NAN; }
    double mae() const { return count ? 1000*absolute/count : NAN; }
};
struct Metrics { Error e,f,s,pressure,shear,response; };

__global__ void error_sums(f3r::Graph g, const Label* labels, const double* ref,
                           f3r::Output pred, Metrics* heads) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=g.n) return;
    if (i<g.frames) {
        const auto& f=labels[i];
        auto& m=heads[g.heads[i]];
        if (f.has_energy) m.e.record((pred.energy[i]-f.energy)/f.n);
        if (f.has_stress) {
            double p=0;
            for (int k=0;k<6;++k) {
                double d=pred.strain[6*i+k]*f.inv_volume-f.stress[k];
                m.s.record(d);
                if (k<3) p-=d/3; else m.shear.record(d);
            }
            m.pressure.record(p);
        }
    }
    int b=g.frame[i];
    if (labels[b].has_force) for (int k=3*i;k<3*i+3;++k) {
        auto& m=heads[g.heads[b]];
        double error=pred.force[k]-ref[k];
        m.f.record(error);
        if (labels[b].partner>0) {
            int j=k+3*labels[b].partner;
            m.response.record((error-(pred.force[j]-ref[j]))/labels[b].separation);
        }
    }
}
} // namespace gym
