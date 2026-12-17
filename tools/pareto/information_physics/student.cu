// Deterministic FP64 checkpoint path used by ../shell_probe/reference.cu.
// Retain the intact head only: the archived water student is quadratic (H2=0).
#define main loupt_main
#include "loupt.cu"
#undef main

int main(int argc,char** argv){
    if(argc!=4)return 2;
    Opts o;o.load=argv[1];apply_checkpoint_opts(o);
    auto f=load_extxyz(argv[2]);
    std::set<int> elements;
    for(auto& a:f)elements.insert(a.Z.begin(),a.Z.end());
    std::vector<int> zs(elements.begin(),elements.end());assign_species(f,zs);
    Model<double> m;m.setup_dims(o,zs);m.init_params(o.seed);
    Dataset<double> data;std::vector<double> zeros(zs.size());
    build_dataset(data,f,o,make_zbl(o,zs),zeros);
    m.compute_G(data);calibrate(m,data);load_checkpoint(m,o,zs);
    std::vector<double> E,F,V;
    evaluate(m,data,zeros,&E,&F,&V);
    auto fp=std::fopen(argv[3],"wb");if(!fp)die("cannot write");
    for(auto p:{&E,&F,&V})if(std::fwrite(p->data(),sizeof(double),p->size(),fp)!=p->size())die("short write");
    return std::fclose(fp)!=0;
}
