#include "batch.cuh"
#include "restart.cuh"
#include "transfer.hpp"
#include <chrono>
#include <cinttypes>

namespace gym {
using Clock=std::chrono::steady_clock;
using Engine=f3r::Engine<float>;

void evaluate(Engine& engine, Batches& batches, const Dataset& data, const float* ema,
              Device<Metrics>& sums, int epoch, bool timing, const int* ids=nullptr, int count=0) {
    if (!ids) count=int(data.valid.size());
    if (!count) return;
    const char* tag=ids ? "Train" : "Valid";
    auto start=Clock::now();
    sums.clear();
    for (int i=0; i<count;) {
        const double* pairs=ids || data.valid_length.empty() ? nullptr : data.valid_length.data()+i;
        auto b=batches.upload(ids ? data.train.data() : data.valid.data()+i,ids ? ids+i : nullptr,count-i,pairs);
        engine.evaluate(b.g,ema,b.pred);
        error_sums<<<(b.g.n+127)/128,128>>>(b.g,b.labels,b.ref,b.pred,sums.p);
        i+=b.g.frames;
    }
    std::vector<Metrics> host(sums.size);
    sums.get(host.data());
    for (size_t h=0;h<sums.size;++h) {
        auto& m=host[h];
        if (!m.e.count && !m.f.count && !m.s.count) continue;
        for (auto v:{m.e,m.f,m.s,m.pressure,m.shear,m.response})
            require(std::isfinite(v.sum2) && std::isfinite(v.absolute),"non-finite validation residuals");
        std::printf("[%s] epoch=%d head=%s E=%.9g F=%.9g S=%.9g E_mae=%.9g F_mae=%.9g S_mae=%.9g "
                    "pressure=%.9g shear=%.9g nE=%.0f nF=%.0f nS=%.0f\n",tag,epoch,data.vocab.head_names[h].c_str(),
                    m.e.rmse(),m.f.rmse(),m.s.rmse(),m.e.mae(),m.f.mae(),m.s.mae(),m.pressure.rmse(),m.shear.rmse(),
                    m.e.count,m.f.count,m.s.count);
        if (m.response.count)
            std::printf("[Response] epoch=%d head=%s rmse=%.9g mae=%.9g components=%.0f\n",
                        epoch,data.vocab.head_names[h].c_str(),m.response.rmse(),m.response.mae(),m.response.count);
    }
    if (timing) std::printf("[ValidationTime] epoch=%d split=%s seconds=%.6f\n",epoch,tag,
                           std::chrono::duration<double>(Clock::now()-start).count());
}

void announce(const Sampler& draw,int epoch) {
    std::printf("[Draw] epoch=%d hash=%016" PRIx64 "\n",epoch,draw.hash());
}

void run(const Options& o) {
    const auto wall_start=Clock::now();
    Dataset data;
    data.read(o.train,true,o.sampling,o.threads);
    data.read(o.valid,false,o.sampling,o.threads);
    auto& s=o.sampling;
    std::printf("[Config] arm=R%d narrow=%d seed=%d draw_seed=%d epochs=%d batch=%d microbatch=%d "
                "lr=%.12g lr_final=%.12g ema=%.12g soap_refresh=%d soap_center=1 wE=%.12g wF=%.12g wS=%.12g "
                "force_sites=%d supervision=%016" PRIx64 "\n",o.arm,int(o.narrow),o.seed,o.draw_seed,o.epochs,
                s.batch,o.micro,o.lr,o.final_lr,o.ema,o.refresh,o.loss.energy,o.loss.force,o.loss.stress,
                o.loss.sites,data.supervision.hash);
    Sampler draw(data,s,o.draw_seed);
    require(o.train_metrics<=draw.count,"--train-metrics exceeds epoch");
    const int steps=1+(draw.count-1)/s.batch;
    require(o.epochs<=INT_MAX/steps,"schedule exceeds optimizer step range");
    const int total=steps*o.epochs;
    require(o.stop<=total,"--stop-after beyond final update");
    if (o.draw_only) {
        uint64_t atoms=0;
        for (int ep=1;ep<=o.epochs;++ep) {
            draw.draw(); announce(draw,ep);
            for (int k=0;k<draw.count;++k) atoms+=data.train[draw.order[k]].n;
            std::printf("[Planned] epoch=%d updates=%d structures=%" PRIu64 " atoms=%" PRIu64 "\n",
                        ep,steps*ep,uint64_t(ep)*draw.count,atoms);
        }
        return;
    }
    f3r::Config c;
    c.variant=o.arm;
    if (o.narrow) c.narrow();
    c.species=data.vocab.sp_z; c.heads=data.vocab.head_names;
    auto capacity=prepare(data,o,c.cutoff);
    c.e0=data.vocab.e0;
    if (!s.paired_head.empty()) {
        auto first=c.e0.begin()+c.head(s.paired_head)*c.species.size();
        double maximum=0;
        for (size_t j=0;j<c.species.size();++j) maximum=std::max(maximum,std::abs(first[j]));
        const auto pairs=std::count_if(data.pair_length.begin(),data.pair_length.end(),[](double x){return x>0;});
        std::printf("[Pairs] head=%s mode=%s pairs=%zu max_abs_e0=%.9g\n",s.paired_head.c_str(),
                    o.loss.pair ? "delta" : "absolute",size_t(pairs),maximum);
    }
    f3r::Layout layout(c);
    uint64_t signature=recipe(o,data,c,layout);
    std::printf("[Model] species=%zu heads=%zu params=%d max_atoms=%d max_edges=%d recipe=%016" PRIx64 "\n",
                c.species.size(),c.heads.size(),layout.size,capacity.n,capacity.edges,signature);
    Batches batches(capacity);
    Engine engine(c,capacity.n,capacity.edges,true);
    Optimizer opt(layout,o);
    Device<Metrics> sums(c.heads.size());
    Device<double> loss(1);
    Progress p;
    if (!o.resume.empty()) {
        Restart(o.resume,true,signature,p,draw,opt);
        require(p.step>0 && p.step<(o.stop ? o.stop : total),"resume has no remaining updates");
        std::printf("[Resume] updates=%d structures=%" PRIu64 "\n",p.step,p.structures);
    } else {
        if (o.init.empty()) opt.initialize(layout.initialize(o.seed));
        else opt.initialize(transfer(f3r::Weights::load(o.init),c,layout,o));
        evaluate(engine,batches,data,opt.ema.p,sums,0,o.timing);
    }
    auto start=Clock::now();
    while (p.step<total) {
        int epoch=1+p.step/steps, offset=(p.step%steps)*s.batch;
        if (!offset) { draw.draw(); p.loss=0; }
        announce(draw,epoch);
        if (!p.step && o.train_metrics) {
            if (o.timing) p.seconds+=std::chrono::duration<double>(Clock::now()-start).count();
            evaluate(engine,batches,data,opt.ema.p,sums,0,o.timing,draw.order.data(),o.train_metrics);
            start=Clock::now();
        }
        loss.put(&p.loss);
        while (offset<draw.count) {
            const int batch=std::min(s.batch,draw.count-offset);
            const int end=offset+batch;
            opt.grad.clear();
            while (offset<end) {
                auto b=batches.upload(data.train.data(),draw.order.data()+offset,end-offset,
                                      data.pair_length.empty() ? nullptr : data.pair_length.data());
                engine.evaluate(b.g,opt.live.p,b.pred);
                loss_seeds<<<(b.g.n+127)/128,128>>>(b.g,b.labels,b.ref,b.pred,b.seed,o.loss,batch,loss.p);
                engine.mixed(b.g,opt.live.p,{b.seed.energy,b.seed.force,b.seed.strain},opt.grad.p);
                offset+=b.g.frames; p.structures+=b.g.frames; p.atoms+=b.g.n; p.edges+=b.g.edges;
            }
            ++p.step;
            const double lr=rate(o,p.step,total);
            opt.soap.step(lr,p.step);
            LFG1_CUDA_CHECK(cudaGetLastError());
            const bool final=p.step==total, pause=p.step==o.stop && !final;
            const bool boundary=offset==draw.count;
            bool checkpoint=!o.state.empty() && (final || pause || (o.save_every && !(p.step%o.save_every)));
            if (!(boundary || pause || checkpoint)) continue;
            loss.get(&p.loss); // waits for the completed optimizer step as well
            if (o.timing) p.seconds+=std::chrono::duration<double>(Clock::now()-start).count();
            require(std::isfinite(p.loss),"non-finite training loss");
            opt.report();
            if (boundary || pause) {
                std::printf("[Work] epoch=%d updates=%d structures=%" PRIu64 " atoms=%" PRIu64 " edges=%" PRIu64
                            " loss=%.10g lr=%.10g complete=%d\n",epoch,p.step,p.structures,p.atoms,p.edges,
                            p.loss/(1+(offset-1)/s.batch),lr,int(boundary));
                if (o.timing) std::printf("[Timing] train_seconds=%.6f structures_per_s=%.6f seconds_per_update=%.6f\n",
                                          p.seconds,p.structures/p.seconds,p.seconds/p.step);
            }
            std::string snapshot;
            if (checkpoint) {
                snapshot=o.state;
                const auto pos=snapshot.find("{step}");
                if (pos!=std::string::npos) snapshot.replace(pos,6,std::to_string(p.step));
                require(snapshot!=o.save && snapshot!=o.init && snapshot+".part"!=o.init,
                        "restart path conflicts with inference model");
                for (const auto* inputs:{&o.train,&o.valid}) for (const auto& input:*inputs)
                    require(snapshot!=input.path,"restart path conflicts with training or validation data");
                Restart(snapshot,false,signature,p,draw,opt);
                std::printf("[Snapshot] updates=%d path=%s\n",p.step,snapshot.c_str());
            }
            if (boundary && (epoch==1 || epoch%o.eval_every==0 || final)) {
                if (o.train_metrics)
                    evaluate(engine,batches,data,opt.ema.p,sums,epoch,o.timing,draw.order.data(),o.train_metrics);
                evaluate(engine,batches,data,opt.ema.p,sums,epoch,o.timing);
            }
            if (pause) { std::printf("[Paused] updates=%d state=%s\n",p.step,snapshot.c_str()); return; }
            start=Clock::now();
        }
    }
    opt.export_ema(c,o.save);
    std::printf("[EMA] updates=%d path=%s\n",p.step,o.save.c_str());
    if (o.timing) std::printf("[Wall] invocation_seconds=%.6f\n",std::chrono::duration<double>(Clock::now()-wall_start).count());
}
} // namespace gym

int main(int argc, char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try { gym::run(gym::Options(argc,argv)); }
    catch (const std::exception& e) { std::fprintf(stderr,"f3r_train: %s\n",e.what()); return 1; }
}
