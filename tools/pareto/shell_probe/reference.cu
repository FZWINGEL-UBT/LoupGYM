// LoupMD-fasttiers 4f467a64902abefd2fe9e70c0331d79db944f2e1. Use the existing
// conservative FP64 evaluator, not rounded WS forces or strain secants.
#define main loupt_main
#include "loupt.cu"
#undef main

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    Opts o;
    o.load=argv[1];
    apply_checkpoint_opts(o);
    auto frames=load_extxyz(argv[2]);
    std::set<int> elements;
    for (const auto& f:frames) elements.insert(f.Z.begin(),f.Z.end());
    std::vector<int> zs(elements.begin(),elements.end());
    assign_species(frames,zs);
    Model<double> m;
    m.setup_dims(o,zs);
    m.init_params(o.seed);
    Dataset<double> data;
    std::vector<double> zeros(zs.size());
    build_dataset(data,frames,o,make_zbl(o,zs),zeros);
    m.compute_G(data);
    calibrate(m,data);
    load_checkpoint(m,o,zs);
    FILE *fp=std::fopen(argv[3],"wb");
    if (!fp) die("cannot open output");
    for (int stripped=0;stripped<2;++stripped) {
        if (stripped) {
            // Remove *only* message-dependent inputs to the last head. Keep
            // local hidden columns, biases, skip from the local readout, pair
            // tail, baseline repulsion, offsets and all original switches.
            std::vector<double> p;
            m.p.down(p,m.ntot);
            auto w=m.slots.at(m.iW3);
            if (w.cols!=o.H+m.D.D2f || !m.D.D2f) die("wrong B2 head shape");
            for (int h=0;h<w.rows;++h)
                std::fill_n(p.begin()+w.off+h*w.cols+o.H,m.D.D2f,0.);
            if (o.l2_skip) {
                auto u=m.slots.at(m.iu2lin);
                std::fill_n(p.begin()+u.off,u.n,0.);
            }
            m.p.up(p);
        }
        std::vector<double> E,F,V;
        auto metric=evaluate(m,data,zeros,&E,&F,&V);
        printf("%s stripped=%d frames=%d F=%.9g E=%.9g S=%.9g\n",argv[3],stripped,metric.nfr,metric.f_rmse,metric.e_rmse,metric.s_rmse);
        for (auto v:{&E,&F,&V})
            if (std::fwrite(v->data(),sizeof(double),v->size(),fp)!=v->size()) die("write failed");
    }
    return std::fclose(fp)!=0;
}
