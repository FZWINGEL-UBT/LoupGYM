#define main loupt_original_main
#include "coupled_native.cu"
#undef main
#include <fstream>

int main(int argc,char **argv){
    if(argc!=4)return 2;
    Opts o;o.load=argv[1];apply_checkpoint_opts(o);
    if(o.Cm!=2||o.Cv!=1||o.Cq||o.H2||o.var!=7||o.nb2!=8||o.rc2!=4.8||o.rc1!=3.3||o.warp!=2)
        die("wrong archived configuration");
    auto frames=load_extxyz(argv[2]);
    std::vector<int> zs{1,8};assign_species(frames,zs);
    Model<double> m;m.setup_dims(o,zs);m.init_params(o.seed);
    Dataset<double> data;
    std::vector<double> zeros(zs.size());
    build_dataset(data,frames,o,make_zbl(o,zs),zeros);
    m.compute_G(data);calibrate(m,data);load_checkpoint(m,o,zs);
    if(m.ntot!=3934)die("wrong parameter count");
    if(std::string(argv[3])=="cfd")m.e0z.zero(2,m.st);
    constexpr int batch=8;
    CK(cudaMalloc(&outer,5*648*batch*sizeof(double)));
    CK(cudaMalloc(&band_d,216*batch*sizeof(double)));
    CK(cudaMalloc(&band_b,216*batch*sizeof(double)));
    // Build the 5.5 Å graph once. Reverse gathers use exactly the same images.
    std::vector<BandRow> rows;std::vector<BandEdge> edges;
    for(int k=0;k<data.nf;++k){
        auto& f=frames[k];if(f.n!=648)die("wrong atom count");
        auto g=build_edges(f,5.5);
        for(int i=0;i<648;i+=3){
            if(f.Z[i]!=8||f.Z[i+1]!=1||f.Z[i+2]!=1)die("expected verified OHH");
            BandRow row{};int arms=0;row.start=int(edges.size());
            for(int e=g.row[i];e<g.row[i+1];++e){
                int j=g.snd[e];auto v=&g.vec[3*e];BandVec x{{-v[0],-v[1],-v[2]}};
                if(j==i+1){row.a=x;++arms;}
                else if(j==i+2){row.b=x;++arms;}
                else edges.push_back({x,(k%batch)*648+j});
            }
            if(arms!=2)die("invalid arm images");
            row.end=int(edges.size());rows.push_back(row);
        }
    }
    BandEdge *de;BandRow *dr;
    CK(cudaMalloc(&de,sizeof(BandEdge)*edges.size()));CK(cudaMalloc(&dr,sizeof(BandRow)*rows.size()));
    CK(cudaMemcpy(de,edges.data(),sizeof(BandEdge)*edges.size(),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dr,rows.data(),sizeof(BandRow)*rows.size(),cudaMemcpyHostToDevice));
    std::ifstream plan("coupled.plan");std::string id;
    while(plan>>id){
        Band b;
        if(!(plan>>cut.parity>>cut.band>>cut.receiver>>cut.sender>>cut.source_project
                 >>cut.aa>>cut.ab>>cut.ba>>cut.bb>>cut.p>>b.profile>>b.o>>b.h))die("bad intervention");
        std::string path=std::string(argv[3])+"."+id;
        std::ofstream out(path,std::ios::binary);
        auto emit=[&](const double* p,long count){out.write(reinterpret_cast<const char*>(p),count*sizeof(double));};
        std::vector<double> E,F,V,d(batch*216);
        for(int first=0;first<data.nf;first+=batch){
            int nb=std::min(batch,data.nf-first),fr[batch];
            for(int k=0;k<nb;++k)fr[k]=first+k;
            auto seg=m.make_seg(data,fr,nb);m.load_batch(data,seg);
            for(int k=0;k<nb;++k)if(seg.a0[k]!=k*648)die("unexpected batch layout");
            int n=216*nb;auto r=dr+216*first;
            band_eval<false><<<nblk(n*32),256,0,m.st>>>(n,b,r,de,band_d,nullptr,nullptr,nullptr);
            m.forward();m.reverse_forces();
            band_eval<true><<<nblk(n*32),256,0,m.st>>>(n,b,r,de,band_d,band_b,m.F.p,m.Vg.p);
            CK(cudaMemcpyAsync(d.data(),band_d,n*sizeof(double),cudaMemcpyDeviceToHost,m.st));
            CK(cudaStreamSynchronize(m.st));
            m.Eg.down(E,nb);m.F.down(F,3*m.N);m.Vg.down(V,9*nb);
            for(int k=0;k<nb;++k){
                for(int l=0;l<9;++l)V[k*9+l]/=frames[first+k].vol;
                emit(&E[k],1);emit(&V[9*k],9);emit(&F[3*seg.a0[k]],648*3);emit(&d[216*k],216);
            }
        }
        out.close();if(!out)die("failed output",path);
        std::printf("complete %s %d\n",path.c_str(),data.nf);std::fflush(stdout);
    }
    CK(cudaFree(de));CK(cudaFree(dr));CK(cudaFree(outer));CK(cudaFree(band_d));CK(cudaFree(band_b));
    return plan.eof()?0:2;
}
