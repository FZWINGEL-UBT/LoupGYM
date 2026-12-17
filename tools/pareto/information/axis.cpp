// C++17 CPU frozen-column diagnostic. Loup-Information §2 and the independent
// src/train/arms/probe.cuh plane experiment: raw axes, no molecular assignment.
#include "loupt_host.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace axis {
using loupt::Frame;
using std::vector;
using V=std::array<double,3>;
struct M { V m[3]{}; };
inline V operator+(V a,V b){for(int i=0;i<3;i++)a[i]+=b[i];return a;}
inline V operator*(V a,double b){for(double& x:a)x*=b;return a;}
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double trace(const M& a){return a.m[0][0]+a.m[1][1]+a.m[2][2];}
inline double dot(const M& a,const M& b){return dot(a.m[0],b.m[0])+dot(a.m[1],b.m[1])+dot(a.m[2],b.m[2]);}
inline V mul(const M& a,V b){return {dot(a.m[0],b),dot(a.m[1],b),dot(a.m[2],b)};}
inline void add(M& a,const M& b,double t){for(int i=0;i<3;i++)a.m[i]=a.m[i]+b.m[i]*t;}
inline void outer(M& a,V x,double t){for(int i=0;i<3;i++)a.m[i]=a.m[i]+x*(x[i]*t);}
struct Weight {double v,d;}; // derivative w.r.t. r²
inline Weight rise(double s,double a,double b){
    if(s<=a*a)return {0,0};
    if(s>=b*b)return {1,0};
    double inv=1/(b*b-a*a),t=(s-a*a)*inv;
    return {t*t*t*(10+t*(-15+6*t)),30*inv*t*t*(1-t)*(1-t)};
}
inline Weight fall(Weight w){return {1-w.v,-w.d};}
inline Weight operator*(Weight a,Weight b){return {a.v*b.v,a.v*b.d+a.d*b.v};}
struct Arm {int j;V h;Weight w;};
constexpr int windows=3,cols=2*windows;
struct Site {
    vector<Arm> arms;
    double W=0, tr[windows]{};
    V H{};
    M second,C,adj[windows];
    void append(int j,V h,double s){
        Weight w=s<.81*.81?rise(s,.65,.81):fall(rise(s,1.10,1.32));
        if(!w.v)return;
        W+=w.v;H=H+h*w.v;outer(second,h,w.v);arms.push_back({j,h,w});
    }
    void finish(){add(C,second,W);outer(C,H,-1);}
};
struct Table {
    int n,m;
    vector<double> y;
    explicit Table(int atoms):n(atoms),m(10+3*n),y(cols*m){}
    double* col(int k){return y.data()+m*k;}
    // Rows: total E, full dE/dstrain (not pressure), then forces. x = rj-ri.
    void scatter(int k,int i,int j,V x,V g){
        auto p=col(k);
        for(int a=0;a<3;++a){
            p[10+3*i+a]+=g[a];p[10+3*j+a]-=g[a];
            for(int b=0;b<3;++b)p[1+3*a+b]+=g[a]*x[b];
        }
    }
};
Table design(const Frame& f){
    auto e=loupt::build_edges(f,5.50);
    auto vec=[&](int k)->V{auto p=&e.vec[3*k];return {-p[0],-p[1],-p[2]};};
    vector<Site> a(f.n);
    Table t(f.n);
    for(int i=0;i<f.n;++i)if(f.Z[i]==8){
        for(int k=e.row[i];k<e.row[i+1];++k)if(f.Z[e.snd[k]]==1){
            V h=vec(k);double s=dot(h,h);
            if(s<1.32*1.32)a[i].append(e.snd[k],h,s);
        }
        a[i].finish();
    }
    // Each undirected pair exactly once; sum both endpoints' cotangents.
    for(int i=0;i<f.n;++i)if(f.Z[i]==8){
        for(int k=e.row[i];k<e.row[i+1];++k){
            int j=e.snd[k];if(j<=i||f.Z[j]!=8)continue;
            V x=vec(k);double s=dot(x,x);
            double b=25.81/(9+s),h=b*b*b*b*b;
            Weight oo=rise(s,1.6,2.18)*fall(rise(s,4.95,5.50))*Weight{h,-5*h/(9+s)};
            Weight out=rise(s,3.3,3.6),far=rise(s,4.10,4.55);
            Weight radial[windows]={oo*fall(out),oo*out*fall(far),oo*out*far};
            double ci=trace(a[i].C),cj=trace(a[j].C);
            double value[]={dot(a[i].C,a[j].C),ci*cj/3};
            for(int l=0;l<windows;++l)if(radial[l].v){
                double w=radial[l].v;
                for(int q=0;q<2;++q){
                    *t.col(2*l+q)+=w*value[q];
                    t.scatter(2*l+q,i,j,x,x*(2*radial[l].d*value[q]));
                }
                add(a[i].adj[l],a[j].C,w);add(a[j].adj[l],a[i].C,w);
                a[i].tr[l]+=w*cj/3;a[j].tr[l]+=w*ci/3;
            }
        }
    }
    for(int i=0;i<f.n;++i)if(f.Z[i]==8){
        Site& u=a[i];
        for(int l=0;l<windows;++l)for(int q=0;q<2;++q){
            M z{};
            if(!q)z=u.adj[l];
            else for(int k=0;k<3;++k)z.m[k][k]=u.tr[l];
            double ds=dot(z,u.second);
            for(auto& arm:u.arms){
                V h=arm.h;
                double dw=ds+dot(h,mul(z,h*u.W+u.H*(-2)));
                V g=mul(z,h*u.W+u.H*(-1))*(2*arm.w.v)+h*(2*arm.w.d*dw);
                t.scatter(2*l+q,i,arm.j,h,g);
            }
        }
    }
    return t;
}
void check(Frame f,const char* label){
    auto table=design(f);double cart=0,vir=0,net=0,skew=0;
    for(int mode=-3;mode<9;++mode){
        auto shift=[&](double h){
            Frame u=f;
            if(mode<0){for(int j=0;j<3*f.n;++j)u.pos[j]+=h*std::sin((j+1)*1.234*mode);}
            else{
                for(int j=0;j<f.n;++j)u.pos[3*j+mode/3]+=h*f.pos[3*j+mode%3];
                for(int j=0;j<3;++j)u.cell[3*j+mode/3]+=h*f.cell[3*j+mode%3];
                u.vol=std::abs(loupt::det3(u.cell));
            }
            return design(u);
        };
        const double h=2e-5;
        auto a=shift(h),b=shift(-h),c=shift(h*.5),d=shift(-h*.5);
        for(int k=0;k<cols;++k){
            double num=(8*(*c.col(k)-*d.col(k))-(*a.col(k)-*b.col(k)))/(6*h);
            auto p=table.col(k);double exact=0;
            if(mode<0)for(int j=0;j<3*f.n;++j)exact-=p[10+j]*std::sin((j+1)*1.234*mode);
            else exact=p[1+mode];
            auto& error=mode<0?cart:vir;
            if(!std::isfinite(exact+num))throw std::runtime_error("invalid derivative");
            error=std::max(error,std::abs(exact-num)/std::max(1.,std::abs(exact)));
            for(int j=0;j<3;++j){
                double sum=0;for(int z=0;z<f.n;++z)sum+=p[10+3*z+j];
                net=std::max(net,std::abs(sum));
                for(int z=0;z<3;++z)skew=std::max(skew,std::abs(p[1+3*z+j]-p[1+3*j+z]));
            }
        }
    }
    std::cout<<label<<" cart="<<cart<<" strain="<<vir<<" net="<<net<<" skew="<<skew<<std::endl;
    if(std::max(cart,vir)>2e-5||std::max(net,skew)>1e-8)throw std::runtime_error("FD check failed");
}
void dump(const char* source,const char* path,int nf){
    auto frames=loupt::load_extxyz(source);
    if(int(frames.size())!=nf)throw std::runtime_error("frame count changed");
    if(nf==30)check(frames[0],"liquid");
    if(nf==256){
        // Force both O-O contact and covalent gates active, three H in range
        // on one O. No reference labels or molecule metadata enter design().
        Frame u=frames[0];
        u.pos={5,5,5, 5,.74+5,5, 5,5,6.21, 6.96,5,5, 5.78,5,5, 7.5,5.8,5};
        check(u,"overcoordination");
    }
    std::ofstream out(path,std::ios::binary);
    #pragma omp parallel for ordered schedule(static,1)
    for(int k=0;k<nf;++k){
        auto t=design(frames[k]);
        #pragma omp ordered
        out.write(reinterpret_cast<const char*>(t.y.data()),sizeof(double)*t.y.size());
    }
    out.close();if(!out)throw std::runtime_error("write failed");
}
}
int main(){
    axis::dump("../loupt_screen/data/water/train_aug.xyz","axes.train",540);
    axis::dump("../loupt_screen/data/water/valid.xyz","axes.valid",30);
    axis::dump("../loupi_physics17/dimers_teacher.xyz","axes.dimer",256);
}
