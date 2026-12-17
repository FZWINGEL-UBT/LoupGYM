#pragma once
#include "kernels.cuh"
#include "soap.cuh"
#include "loupt_host.hpp"
#include <array>
#include <random>
#include <numeric>
#include <fstream>
#include <chrono>
#include <memory>
namespace relay {
using std::vector;
using std::string;
using Frame=loupt::Frame;
inline vector<Frame> frames(const string& path,int ns){
    auto f=loupt::load_extxyz(path);
    loupt::assign_species(f,ns==2?vector<int>{8,1}:vector<int>{38,22,8});
    if(f.empty())throw std::runtime_error("empty split: "+path);
    for(auto& a:f)if(!(a.has_E&&a.has_F&&a.has_S&&a.vol>0))throw std::runtime_error("missing E/F/stress: "+path);
    return f;
}
struct Batch {
    Buffer<int> z,row,dst,rev;
    Buffer<double3> x,ref;
    Buffer<double> stress;
    int n,m;double energy,vol;
    Batch(const Frame& f,double cutoff,double offset):n(f.n),energy(f.E-offset*n),vol(f.vol){
        auto h=loupt::build_edges(f,cutoff);m=int(h.snd.size());
        if(!m)throw std::runtime_error("empty edge list");
        z.upload(f.sp.data(),n);row.upload(h.row.data(),n+1);dst.upload(h.snd.data(),m);rev.upload(h.rev.data(),m);
        for(auto& v:h.vec)v=-v;
        x.upload(reinterpret_cast<const double3*>(h.vec.data()),m);
        ref.upload(reinterpret_cast<const double3*>(f.F.data()),n);stress.upload(f.S,9);
    }
};
struct Output {
    Buffer<double> E,W,eps;
    Buffer<double3> F,dr;
    void reserve(int n){E.reserve(n);W.reserve(n*9);F.reserve(n);dr.reserve(n);eps.reserve(10);}
    Graph graph(const Batch& b){return {b.n,b.z.p,b.row.p,b.dst.p,b.rev.p,b.x.p,E.p,F.p,W.p};}
};
using Dataset=vector<std::unique_ptr<Batch>>;
inline Dataset pack(const vector<Frame>& f,Config c,double offset){
    Dataset b(f.size());
    #pragma omp parallel for schedule(dynamic) num_threads(8)
    for(int i=0;i<int(f.size());i++)b[i]=std::make_unique<Batch>(f[i],c.radius(),offset);
    return b;
}
struct Model {
    Config c;double offset=0;
    vector<float> p,norm;
    explicit Model(Config cfg):c(cfg),p(c.size()),norm(128*c.ns){}
    void init(const vector<Frame>& f,int seed){
        for(auto& a:f)offset+=a.E/a.n;
        offset/=f.size();
        std::mt19937 rng(seed);std::normal_distribution<float> rand;
        for(int z=0;z<c.ns;z++){
            auto w=p.data()+z*c.stride();
            // Low and high frequency profiles start distinct. All spline controls train.
            for(int j=0;j<c.source()/15;j++)for(int k=0;k<15;k++){
                double f0=std::cos((.6+(j%4))*3.14159265*(k-1)/12+.5*z+.3*j);
                w[15*j+k]=(j<8?.5:.12)*(f0+.1*rand(rng));
            }
            for(int j=0;j<23;j++)w[c.source()+j]=.22f*rand(rng);
            for(int j=0;j<64*c.hidden;j++)w[c.head()+j]=.085f*rand(rng);
            for(int j=0;j<c.hidden;j++)w[c.head()+65*c.hidden+j]=.02f*rand(rng);
        }
    }
    void save(const string& path)const{
        std::ofstream out(path,std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);
        out.write("RLY1",4);
        for(int i:{c.ns,c.hidden,c.mode})out.write((const char*)&i,sizeof(i));
        for(double d:{c.R,c.L,c.taper,offset})out.write((const char*)&d,sizeof(d));
        out.write((const char*)p.data(),p.size()*sizeof(float));out.write((const char*)norm.data(),norm.size()*sizeof(float));out.close();
    }
    static Model load(const string& path){
        std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);
        char magic[4];in.read(magic,4);Config c{};
        for(int* i:{&c.ns,&c.hidden,&c.mode})in.read((char*)i,sizeof(int));
        if(memcmp(magic,"RLY1",4)||(c.ns!=2&&c.ns!=3)||(c.hidden!=16&&c.hidden!=32)||c.mode<0||c.mode>4)throw std::runtime_error("invalid Relay checkpoint");
        for(double* d:{&c.R,&c.L,&c.taper})in.read((char*)d,sizeof(double));
        Model m(c);in.read((char*)&m.offset,sizeof(double));
        in.read((char*)m.p.data(),m.p.size()*sizeof(float));in.read((char*)m.norm.data(),m.norm.size()*sizeof(float));return m;
    }
};
// Loss = (w_E (dE/N)^2 + mean(dF^2) + w_S mean(dS^2))/2.
// Virial = -dE/deps; force and strain tangents thus have opposite signs.
__global__ void loss(Graph g,const double3* f,const double* S,double energy,double vol,double we,double ws,double scale,double3* dr,double* eps){
    int l=threadIdx.x, k=threadIdx.y;
    if(k==0)for(int i=l;i<g.n;i+=32){
        double3 u=g.F[i],r=f[i];double a=-scale/(3*g.n);
        dr[i]={(u.x-r.x)*a,(u.y-r.y)*a,(u.z-r.z)*a};
    }
    double a=0;
    for(int i=l;i<g.n;i+=32)a+=k==9?g.E[i]:g.W[i*9+k];
    a=sum(a);
    if(!l)eps[k]=scale*(k==9?we*(a-energy)/(double(g.n)*g.n):ws*(-a/vol-S[k])/(9*vol));
}
struct Score {
    double e=0,f=0,s=0,worst=0;long nf=0,na=0;
    void add(const Batch& b,const Output& out){
        vector<double> y(b.n),w(b.n*9),stress(9);vector<double3> F(b.n),ref(b.n);
        out.E.read(y.data(),b.n);out.F.read(F.data(),b.n);out.W.read(w.data(),w.size());
        b.ref.read(ref.data(),b.n);b.stress.read(stress.data(),9);
        double d=(std::accumulate(y.begin(),y.end(),0.)-b.energy)/b.n;e+=d*d;
        for(int k=0;k<9;k++){
            double sum=0;for(int i=0;i<b.n;i++)sum+=w[9*i+k];
            d=-sum/b.vol-stress[k];s+=d*d;
        }
        for(int i=0;i<b.n;i++)for(double x:{F[i].x-ref[i].x,F[i].y-ref[i].y,F[i].z-ref[i].z}){f+=x*x;worst=std::max(worst,std::abs(x));}
        nf++;na+=b.n;
        if(!std::isfinite(e+f+s))throw std::runtime_error("nonfinite model prediction");
    }
    double rmse()const{return 1000*sqrt(f/(3*na));}
    void print(const char* name)const{
        printf("%s frames=%ld E=%.6f F=%.6f S=%.6f maxF=%.5f\n",name,nf,1000*sqrt(e/nf),rmse(),1000*sqrt(s/(9*nf)),1000*worst);fflush(stdout);
    }
};
template<class R> struct Session {
    Config c;Buffer<R> p,norm,dp;Output out;
    Engine<R,R> predict;
    Engine<Jet<R>,R> tangent;
    explicit Session(const Model& m):c(m.c),p(c.size()),norm(c.ns*128),dp(c.size()),predict(c,p.p,norm.p),tangent(c,p.p,norm.p){
        p.upload(vector<R>(m.p.begin(),m.p.end()).data(),m.p.size());
        norm.upload(vector<R>(m.norm.begin(),m.norm.end()).data(),m.norm.size());
    }
    void reserve(const Dataset& data,bool train){
        int n=0,e=0;for(auto& b:data){n=std::max(n,b->n);e=std::max(e,b->m);}
        out.reserve(n);predict.reserve(n,e);if(train)tangent.reserve(n,e);
    }
    Score score(const Dataset& data,const R* weights){
        predict.p=weights;Score s;
        for(auto& b:data){predict.run(out.graph(*b));s.add(*b,out);}
        predict.p=p.p;return s;
    }
    void backward(const Batch& b,double we,double ws,double scale){
        auto g=out.graph(b);
        loss<<<1,dim3(32,10)>>>(g,b.ref.p,b.stress.p,b.energy,b.vol,we,ws,scale,out.dr.p,out.eps.p);
        ck(cudaMemsetAsync(dp.p,0,c.size()*sizeof(R)));
        tangent.run(g,{out.dr.p,out.eps.p},dp.p);
    }
    void calibrate(Model& model,const Dataset& train,const vector<Frame>& f){
        vector<double> stats(c.ns*128),counts(c.ns);
        Buffer<R> buf;vector<R> h;
        int step=std::max(1,int(train.size())/64);
        for(int a=0;a<int(train.size());a+=step){
            auto& b=*train[a];h.resize(b.n*64);buf.reserve(h.size());
            predict.run(out.graph(b),{},nullptr,buf.p);buf.read(h.data(),h.size());
            for(int i=0;i<b.n;i++){
                int z=f[a].sp[i];counts[z]++;
                for(int k=0;k<64;k++){int j=z*128+k;double x=h[i*64+k];stats[j]+=x;stats[j+64]+=x*x;}
            }
        }
        for(int z=0;z<c.ns;z++)for(int k=0;k<64;k++){
            int j=z*128+k;double mean=stats[j]/counts[z];
            double var=std::max(0.,stats[j+64]/counts[z]-mean*mean);
            double floor=k<9?.08:k<37?.012:k<47?.006:.003;
            model.norm[j]=mean;model.norm[j+64]=1/std::max({sqrt(var),.25*std::abs(mean),floor});
        }
        norm.upload(vector<R>(model.norm.begin(),model.norm.end()).data(),model.norm.size());
    }
};
inline void fit(Model& m,const vector<Frame>& f,const vector<Frame>& valid,int seed,int epochs,double lr,const string& path,double close_scale){
    m.init(f,seed);auto train=pack(f,m.c,m.offset),dev=pack(valid,m.c,m.offset);
    Session<float> net(m);net.reserve(train,true);net.reserve(dev,false);net.calibrate(m,train,f);
    RelaySoap opt(net.p.p,net.dp.p,m.c.ns,m.c.hidden,m.c.mode>=3);
    std::mt19937 rng(seed);vector<int> order(train.size());std::iota(order.begin(),order.end(),0);
    double best=1e20;int n=0,total=epochs*int(train.size());
    auto start=std::chrono::steady_clock::now();
    for(int ep=1;ep<=epochs;ep++){
        std::shuffle(order.begin(),order.end(),rng);
        for(int a:order){
            auto& b=*train[a];net.predict.run(net.out.graph(b));
            // Match the close-contact attenuation of the water B2-R screen.
            bool close=m.c.ns==2&&f[a].regime=="close";
            net.backward(b,4,m.c.ns==2?30:40,close?close_scale:100);
            ++n;double rate=lr*std::min(1.,n/200.)*(.505+.495*std::cos(3.141592653589793*n/total));
            opt.step(rate,.995,.99,10);
        }
        if(ep==1||ep%5==0||ep==epochs){
            auto s=net.score(dev,opt.ema());
            printf("epoch=%d steps=%d seconds=%.2f ",ep,n,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());s.print("valid");
            if(s.rmse()<best){
                best=s.rmse();ck(cudaMemcpy(m.p.data(),opt.ema(),m.p.size()*sizeof(float),cudaMemcpyDeviceToHost));
                m.save(path);
            }
        }
    }
}
} // namespace relay
