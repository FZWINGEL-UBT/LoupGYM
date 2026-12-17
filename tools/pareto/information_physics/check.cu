#include <cuda_runtime.h>
#include "harmonic.cuh"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace h4;
using Vec=V<double>;
#define CHECK(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}}while(false)
template<class T> T* device(size_t n){T* p;CHECK(cudaMallocManaged(&p,n*sizeof(T)));return p;}

int main(){
    // Distinct skinned rows: empty, ordinary, boundary, overflowing. Share
    // neighbors so transpose gather is non-trivial. Reuse across motion.
    const int m=5,n=80;
    int *z=device<int>(n),*hub=device<int>(n),*ti=device<int>(m),*row=device<int>(m+1);
    auto x=device<double3>(n);auto shift=device<double3>(2);
    shift[0]={};shift[1]={8.,0.,0.};
    std::mt19937 rng(4711);std::normal_distribution<double> normal;
    std::vector<std::vector<int>> incoming(n);
    for(int j=0;j<n;j++){
        hub[j]=j<m?j:-1;z[j]=j<m?22:(j%2?38:8);
        double a=normal(rng),b=normal(rng),c=normal(rng);
        double r=j<m?.018:(z[j]==8?2.45:3.35)+.16*normal(rng),k=r/std::sqrt(a*a+b*b+c*c);
        x[j]={a*k-(j>=m&&j%3==0?8.:0.),b*k,c*k};
    }
    auto list=device<Neighbor>(m*n);int ne=0;
    constexpr int sizes[]={0,14,32,33,73};
    for(int i=0;i<m;i++){
        ti[i]=i;row[i]=ne;
        for(int j=m;j<m+sizes[i];j++){
            incoming[j].push_back(ne);list[ne++]={j,j%3==0};
        }
    }
    row[m]=ne;int *tr=device<int>(n+1),*ids=device<int>(ne);int p=0;
    for(int i=0;i<n;i++){
        tr[i]=p;for(auto id:incoming[i])ids[p++]=id;
    }
    tr[n]=p;auto site=device<Site>(m);auto slot=device<V<float>>(ne);auto F=device<V<float>>(n);
    Hubs graph{m,ti,row,z,list,x,shift};
    constexpr double coefficient=-.15;
    auto energy=[&](int direction,double h){
        double sum=0;
        for(int i=0;i<m;i++){
            auto bond=[&](int e){
                int j=list[e].j;auto s=shift[list[e].image];
                double d[3]={x[j].x-x[i].x+s.x,x[j].y-x[i].y+s.y,x[j].z-x[i].z+s.z};
                if(direction<3*n)d[direction%3]+=h*((direction/3==j)-(direction/3==i));
                else d[(direction-3*n)/3]+=h*d[direction%3];
                return Bond<double>({d[0],d[1],d[2]},z[j]==8);
            };
            M<double> A{};
            for(int e=row[i];e<row[i+1];e++)if(z[list[e].j]==38)A=A+bond(e).moment();
            A=A.stf();
            for(int e=row[i];e<row[i+1];e++)if(z[list[e].j]==8)sum+=query(bond(e),A).e;
        }
        return coefficient*sum;
    };
    double worst[3]={},peak[3]={};
    for(int step=0;step<3;step++){
        for(int j=0;j<n;j++)x[j].y+=.001*normal(rng);
        response<<<2,128>>>(graph,coefficient,site,slot);
        gather<<<1,128>>>(n,hub,tr,ids,site,slot,F);CHECK(cudaDeviceSynchronize());
        for(int k=0;k<=3*n+9;k++){
            int g=k<3*n?1:k==3*n+9?0:2;
            constexpr double h=2e-6;
            double ref=g==0?energy(0,0):(energy(k,h)-energy(k,-h))/(2*h),gpu=0;
            if(g==1){auto v=F[k/3];gpu=-(k%3==0?v.x:k%3==1?v.y:v.z);}
            else for(int i=0;i<m;i++)gpu+=g==0?site[i].E:site[i].strain[k-3*n];
            peak[g]=std::max(peak[g],std::abs(ref));worst[g]=std::max(worst[g],std::abs(ref-gpu));
        }
    }
    double ideal[2]={};
    for(int j=0;j<2;j++)for(int k=0;k<6;k++){
        double angle=(2*(k%2)+j)*std::acos(-1.)/4;
        Vec n=k<4?Vec{1.95*std::cos(angle),1.95*std::sin(angle),0}:Vec{0,0,1.95};
        double t=std::sqrt(.5);ideal[j]+=query(Bond<double>(n,true),M<double>{t,-t,0,0,0,0}).e;
    }
    std::printf("ideal %.12g %.12g\n",ideal[0],ideal[1]);
    assert(std::abs(ideal[0]-1.2)<1e-12&&std::abs(ideal[1]+.8)<1e-12);
    for(int i=0;i<3;i++){
        std::printf("%s peak=%.10g maxAbs=%.10g relative=%.10g\n",i==0?"E":i==1?"F":"strain",peak[i],worst[i],worst[i]/peak[i]);
        assert(worst[i]<peak[i]*2.e-5);
    }
}
