#include "batch.cuh"
#include <numeric>

using namespace gym;

// Probe the actual packed loader -> E/F/strain -> loss seeds -> mixed reverse
// chain, not an independent copy of the objective or an untrained initializer.
// Take one TRAIN row per checkpoint method, or one complete displacement pair.
int main(int argc,char** argv) {
    try {
        bool pair=argc>1 && std::string(argv[1])=="--pair";
        int model=1+int(pair);
        require(argc>model+1,"test_mixed [--pair] MODEL TRAIN.xyz [TRAIN2.xyz ...]");
        auto w=f3r::Weights::load(argv[model]);
        auto& c=w.config;
        require(argc-model-1==int(c.heads.size()) && (!pair || c.heads.size()==1),
                "expected one file per checkpoint method in order (one method for --pair)");
        Vocab vocab;
        for (auto z:c.species) vocab.get_or_add_z(z);
        for (auto& h:c.heads) vocab.get_or_add_head(h);
        Frames frames;
        for (size_t h=0;h<c.heads.size();++h) {
            auto rows=loup_f_g1::read_extxyz(argv[model+1+h],vocab,c.heads[h],1.,false);
            require(rows.size()>=size_t(1+pair),"insufficient reference rows");
            for (int j=0;j<=int(pair);++j) {
                auto& f=rows[j];
                require(f.head_id==int(h) && f.has_F && (pair || (f.has_E && f.has_S && f.vol>0)),
                        "unexpected head or missing labels");
                frames.push_back(std::move(f));
            }
        }
        int n=int(frames.size());
        std::vector<int> ids(n);
        std::iota(ids.begin(),ids.end(),0);
        double distances[2]={pair ? separation(frames[0],frames[1]) : 0,0};
        Capacity cap{0,0,n};
        for (auto& f:frames) {
            loup_f_g1::build_frame_csr(f,c.cutoff,f.csr1);
            compact_images(f);
            cap.n+=f.n; cap.edges+=int(f.csr1.col.size());
        }
        Batches batches(cap);
        f3r::Engine<double> engine(c,cap.n,cap.edges,true);
        auto b=batches.upload(frames.data(),ids.data(),n,pair ? distances : nullptr);
        Device<double> params(w.theta.size()),grad(w.theta.size()),loss(1);
        Loss objective;
        objective.huber=.5;
        if (pair) { objective.center=.3; objective.pair=.7; }
        auto value=[&]() {
            params.put(w.theta.data()); loss.clear();
            engine.evaluate(b.g,params.p,b.pred);
            loss_seeds<<<(b.g.n+127)/128,128>>>(b.g,b.labels,b.ref,b.pred,b.seed,objective,n,loss.p);
            double v; loss.get(&v); return v;
        };
        double base=value();
        grad.clear();
        engine.mixed(b.g,params.p,{b.seed.energy,b.seed.force,b.seed.strain},grad.p);
        std::vector<double> g(grad.size);
        grad.get(g.data());
        Rng64 rng(4242);
        double exact=0;
        constexpr double h=1.e-6;
        for (size_t k=0;k<g.size();++k) {
            double direction=rng.unif(-1.,1.);
            exact+=direction*g[k];
            w.theta[k]+=h*direction;
        }
        double plus=value();
        rng.s=4242;
        for (double& x:w.theta) x-=2*h*rng.unif(-1.,1.);
        double minus=value();
        double fd=(plus-minus)/(2*h);
        double err=std::abs(exact-fd)/std::max(std::abs(fd),1.e-8);
        std::printf("[Mixed] mode=%s frames=%d atoms=%d edges=%d loss=%.10g exact=%.12g fd=%.12g relative=%.4g\n",
                    pair ? "delta" : "EFS",n,cap.n,cap.edges,base,exact,fd,err);
        require(std::isfinite(base) && std::abs(fd)>1.e-8 && err<2.e-5,"mixed derivative mismatch");
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
