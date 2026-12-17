#pragma once
#include "compact.cuh"
namespace relay {
template<class T,class R> struct Engine {
    Config c;const R *p,*norm;
    Buffer<Saved<T>> state;Buffer<Source<T>> Z;Buffer<Vec<R>> records;
    Buffer<Hub<T>> hub;Buffer<Endpoint<T>> incoming;
    Buffer<R> transpose;
    Buffer<float4> controls;
    bool optimized=false;
    Frozen frozen{};
    Engine(Config cfg,const R* params,const R* stats):c(cfg),p(params),norm(stats){}
    void freeze(const std::vector<float>& weights){
        optimized=std::is_same_v<T,float>;
        std::vector<float4> bank(c.ns*c.ns*(knots-3)*filters);
        for(int a=0;a<c.ns;a++)for(int b=0;b<c.ns;b++)
            for(int k=0;k<knots-3;k++)for(int j=0;j<filters;j++){
                auto v=weights.data()+a*c.stride()+b*pair_size+j*knots+k;
                bank[((a*c.ns+b)*(knots-3)+k)*filters+j]={v[0],v[1],v[2],v[3]};
            }
        controls.upload(bank.data(),bank.size());
        frozen={c,Domain::make(c.R,c.taper),controls.p};
        std::vector<R> wt(D*H*c.ns);
        for(int z=0;z<c.ns;z++)for(int k=0;k<D;k++)for(int j=0;j<H;j++)
            wt[(z*H+j)*D+k]=weights[z*c.stride()+c.head()+k*H+j];
        transpose.upload(wt.data(),wt.size());
    }
    void reserve(int n,int edges,int shells){
        state.reserve(n);Z.reserve(n);
        if(c.mode){hub.reserve(n);incoming.reserve(shells);}
        if constexpr(std::is_arithmetic_v<T>)records.reserve(edges);
    }
    template<int W> void shell(Graph g,Coordinates pos,Tangent t,R* dp){
        int grid=(g.shell.n+threads/W-1)/(threads/W);
        if(grid)response<W><<<grid,threads>>>(c,g,pos,t,p,dp,norm,static_cast<Local<T>*>(nullptr),Z.p,hub.p,incoming.p);
    }
    template<class C> void launch(C cfg,Graph g,Coordinates pos,Tangent t,R* dp,R* stats){
        int grid=(g.n+threads/32-1)/(threads/32);
        encode<T><<<grid,threads>>>(cfg,g,pos,t,p,norm,state.p,Z.p,stats);
        if(!stats){
            if(c.mode){if(c.ns==2)shell<16>(g,pos,t,dp);else shell<8>(g,pos,t,dp);}
            finish<T><<<grid,threads>>>(cfg,g,pos,t,p,dp,norm,state.p,records.p,hub.p,incoming.p,transpose.p);
            if constexpr(std::is_arithmetic_v<T>)collect<<<grid,threads>>>(g,records.p);
        }
        ck(cudaGetLastError());
    }
    void run(Graph g,Tangent t={},R* dp=nullptr,R* stats=nullptr,Coordinates pos={}){
        if constexpr(std::is_same_v<T,float>)if(optimized)return launch(frozen,g,pos,t,dp,stats);
        launch(c,g,pos,t,dp,stats);
    }
};
} // namespace relay
