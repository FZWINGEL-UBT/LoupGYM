#pragma once
namespace relay {
// This pass is shared by the production FP32, FP64 oracle and mixed-derivative
// paths. The encoder VJP is called exactly once per sender, then the short
// all-species list supplies the local VJP and the analytic guard.
template<class T,class R,class C> __global__ void finish(C c,Graph g,const R* p,R* dp,Tangent t,const Local<T>* X,
        const Source<T>* Z,const Local<T>* G,Vec<R>* records,const Hub<T>* hub,const Endpoint<T>* incoming,const float4* data){
    constexpr bool fast=std::is_same_v<C,Frozen>;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Local<T>)];
    auto& h=reinterpret_cast<Local<T>*>(storage)[threadIdx.x/32];
    for(int k=l;k<50;k+=32)reinterpret_cast<T*>(&h)[k]=reinterpret_cast<const T*>(G+i)[k];
    int a=g.sp[i],base=a*c.stride();
    T E{};Vec<T> F{},wx{},wy{},wz{};
    __syncwarp();
    if(c.mode&&c.packet(a)){
        Field<T> lambda{};
        if(a==c.oxygen()){
            auto s=g.shell;
            for(int j=s.in[i]+l;j<s.in[i+1];j+=32){
                const auto& r=incoming[s.index[j]];
                lambda.p=lambda.p+r.adj.p;lambda.q+=r.adj.q;
                if constexpr(std::is_arithmetic_v<T>)F=F-r.g;
            }
            lambda={sum(lambda.q),lambda.p.reduce()};
        }
        if(!l){
            if(c.mode==19&&a==c.hub())lambda.p=lambda.p+hub[i].center;
            pull(h,X+i,Z[i],lambda,p+base+c.source(),dp?dp+base+c.source():nullptr);
        }
    }
    if(c.mode&&a==c.hub()&&!l){
        if(c.mode==16)for(int k=0;k<4;k++)h.m[k]+=hub[i].gates[k];
        if constexpr(std::is_arithmetic_v<T>){F=F+hub[i].f;wx=hub[i].wx;wy=hub[i].wy;wz=hub[i].wz;}
    }
    __syncwarp();
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        auto x=load_edge<fast,T>(g,i,e,t,data);Vec<T> r{};
        if(val(x.dot(x))<c.R*c.R)r=reverse_local(c,x,a,g.sp[g.dst[e]],h,p+base,dp?dp+base:nullptr,E);
        if constexpr(std::is_arithmetic_v<T>){
            records[e]=r;F=F+r;wx=wx-x*r.x;wy=wy-x*r.y;wz=wz-x*r.z;
        }
    }
    if constexpr(std::is_arithmetic_v<T>){
        E=sum(E);F=F.reduce();wx=wx.reduce();wy=wy.reduce();wz=wz.reduce();
        if(!l){
            g.E[i]+=E;g.F[i]={F.x,F.y,F.z};auto w=g.W+9*i;
            w[0]=wx.x;w[1]=wx.y;w[2]=wx.z;w[3]=wy.x;w[4]=wy.y;w[5]=wy.z;w[6]=wz.x;w[7]=wz.y;w[8]=wz.z;
        }
    }
}
template<class T,class R> struct Engine {
    Config c;const R *p,*norm;
    Buffer<Local<T>> X,G;Buffer<Source<T>> Z;Buffer<Vec<R>> records;
    Buffer<Hub<T>> hub;Buffer<Endpoint<T>> incoming;
    Buffer<R> transpose;Buffer<float4> packed;
    bool optimized=false;
    Frozen frozen{};
    Engine(Config cfg,const R* params,const R* stats):c(cfg),p(params),norm(stats){}
    void freeze(const std::vector<float>& weights){
        optimized=std::is_same_v<T,float>;
        frozen={c,Domain::make(c.R,c.taper),{}};
        int H=c.hidden;std::vector<R> wt(64*H*c.ns);
        for(int z=0;z<c.ns;z++)for(int k=0;k<64;k++)for(int j=0;j<H;j++)
            wt[(z*H+j)*64+k]=weights[z*c.stride()+c.head()+k*H+j];
        transpose.upload(wt.data(),wt.size());
    }
    void reserve(int n,int edges,int shells){
        X.reserve(n);G.reserve(n);
        if(c.mode){Z.reserve(n);hub.reserve(n);incoming.reserve(shells);}
        if(optimized)packed.reserve(edges);
        if constexpr(std::is_arithmetic_v<T>)records.reserve(edges);
    }
    template<int W> void shell(Graph g,Coordinates pos,Tangent t,R* dp){
        int grid=(g.shell.n+threads/W-1)/(threads/W);
        if(grid)response<W><<<grid,threads>>>(c,g,pos,t,p,dp,norm,X.p,Z.p,hub.p,incoming.p);
    }
    template<int H> void head(Graph g,int grid){
        site<float,float,H><<<grid,threads>>>(c,g,p,nullptr,norm,{},X.p,G.p,nullptr,transpose.p);
    }
    void run(Graph g,Tangent t={},R* dp=nullptr,R* stats=nullptr,Coordinates pos={}){
        int grid=(g.n+threads/32-1)/(threads/32);
        if constexpr(std::is_same_v<T,float>){
            if(optimized&&!stats){
                if(c.ns==2)moments<true><<<grid,threads>>>(frozen,g,p,packed.p,X.p,Z.p,pos);
                else moments<false><<<grid,threads>>>(frozen,g,p,packed.p,X.p,Z.p,pos);
                if(c.hidden==32)head<32>(g,grid);else head<16>(g,grid);
                if(c.mode){if(c.ns==2)shell<16>(g,pos,t,dp);else shell<8>(g,pos,t,dp);}
                finish<T><<<grid,threads>>>(frozen,g,p,dp,t,X.p,Z.p,G.p,records.p,hub.p,incoming.p,packed.p);
                collect<<<grid,threads>>>(g,records.p);ck(cudaGetLastError());return;
            }
        }
        local_forward<T><<<grid,threads>>>(c,g,p,t,X.p,Z.p);
        site<T><<<grid,threads>>>(c,g,p,dp,norm,t,X.p,G.p,stats,transpose.p);
        if(!stats){
            if(c.mode)shell<8>(g,pos,t,dp);
            finish<T><<<grid,threads>>>(c,g,p,dp,t,X.p,Z.p,G.p,records.p,hub.p,incoming.p,nullptr);
            if constexpr(std::is_arithmetic_v<T>)collect<<<grid,threads>>>(g,records.p);
        }
        ck(cudaGetLastError());
    }
};
} // namespace relay
