#define main loupt_original_main
#include "native.cu"
#undef main
#include <fstream>

// Per-frame binary rows: absolute E, nine tensile stress entries and 3N forces.
// FD probes omit the constant atomic offsets to avoid cancellation.
int main(int argc,char **argv){
    if(argc!=5)return 2;
    Opts o;o.load=argv[1];apply_checkpoint_opts(o);
    if(o.Cm!=2||o.Cv!=1||o.Cq||o.H2||o.var!=7||o.nb2!=8||o.rc2!=4.8||o.rc1!=3.3||o.warp!=2)
        die("wrong archived configuration");
    auto frames=load_extxyz(argv[2]);
    for(auto& f:frames){
        if(f.n!=648)die("unsupported cell size");
        for(int k=0;k<f.n;++k)if(f.Z[k]!=(k%3?1:8))die("expected verified OHH triples");
    }
    std::vector<int> zs{1,8};assign_species(frames,zs);
    Model<double> m;m.setup_dims(o,zs);m.init_params(o.seed);
    Dataset<double> data;
    std::vector<double> zeros(zs.size());
    build_dataset(data,frames,o,make_zbl(o,zs),zeros);
    m.compute_G(data);calibrate(m,data);load_checkpoint(m,o,zs);
    if(m.ntot!=3934)die("wrong parameter count");
    if(std::string(argv[3])=="fd")m.e0z.zero(2,m.st);
    constexpr int batch=8;
    CK(cudaMalloc(&outer,5*648*batch*sizeof(double)));
    std::ifstream plan(argv[4]);
    std::string id;
    while(plan>>id){
        if(!(plan>>cut.parity>>cut.band>>cut.receiver>>cut.sender>>cut.source_project
                 >>cut.aa>>cut.ab>>cut.ba>>cut.bb>>cut.p))die("bad intervention");
        if(cut.parity&&cut.receiver!=1)die("H pairs only");
        std::string path=std::string(argv[3])+"."+id;
        std::ofstream out(path,std::ios::binary);
        auto emit=[&](const double* p,long count){out.write(reinterpret_cast<const char*>(p),count*sizeof(double));};
        std::vector<double> E,F,V,fields;
        for(int first=0;first<data.nf;first+=batch){
            int nb=std::min(batch,data.nf-first),fr[batch];
            for(int k=0;k<nb;++k)fr[k]=first+k;
            auto seg=m.make_seg(data,fr,nb);m.load_batch(data,seg);m.forward();
            if(id=="field"){
                fields.resize(5*m.N);
                CK(cudaMemcpyAsync(fields.data(),outer,fields.size()*sizeof(double),cudaMemcpyDeviceToHost,m.st));
                CK(cudaStreamSynchronize(m.st));
                emit(fields.data(),fields.size());continue;
            }
            m.reverse_forces();m.Eg.down(E,nb);m.F.down(F,3*m.N);m.Vg.down(V,9*nb);
            for(int k=0;k<nb;++k){
                for(int l=0;l<9;++l)V[k*9+l]/=frames[first+k].vol;
                emit(&E[k],1);emit(&V[9*k],9);emit(&F[3*seg.a0[k]],648*3);
            }
        }
        out.close();if(!out)die("failed output",path);
        std::printf("complete %s %d\n",path.c_str(),data.nf);std::fflush(stdout);
    }
    CK(cudaFree(outer));
    return plan.eof()?0:2;
}
