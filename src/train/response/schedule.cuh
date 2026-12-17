#pragma once
namespace relay {
// Receiver and sender cotangents are complete here. The only per-edge
// records are directed *short* derivatives; collect subtracts their reverse.
template<class T,class R,class C> __global__ void finish(C c,Graph g,const R* p,R* dp,Tangent t,const Local<T>* X,
        const Source<T>* Z,const Local<T>* G,Vec<R>* records,const Row<T>* result,const Field<T>* beta,const float4* data){
    constexpr bool fast=std::is_same_v<C,Frozen>;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Local<T>)];
    auto& h=reinterpret_cast<Local<T>*>(storage)[threadIdx.x/32];
    for(int k=l;k<50;k+=32)reinterpret_cast<T*>(&h)[k]=reinterpret_cast<const T*>(G+i)[k];
    int a=g.sp[i],base=a*c.stride();T E{};Vec<T> F{},wx{},wy{},wz{};
    __syncwarp();
    if(!l){
        auto adj=beta[i];
        if(c.mode){
            unpack(c.mode,Z[i].z,result[i].adj,adj);
            if constexpr(std::is_arithmetic_v<T>){F=result[i].f;wx=result[i].wx;wy=result[i].wy;wz=result[i].wz;}
        }
        pull(h,X+i,Z[i],adj,p+base+c.source(),dp?dp+base+c.source():nullptr);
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
    Buffer<T> field;Buffer<Packet<T>> packet;Buffer<Field<T>> beta;Buffer<Row<T>> row;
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
    void reserve(int n,int edges){
        X.reserve(n);G.reserve(n);Z.reserve(n);beta.reserve(n);
        if(c.mode){packet.reserve(n);row.reserve(n);}
        if(c.collective())field.reserve(n);
        if(optimized)packed.reserve(edges);
        if constexpr(std::is_arithmetic_v<T>)records.reserve(edges);
    }
    template<int M> void bridge(int grid,Graph g,Tangent t,R* dp){
        central<M,T><<<grid,threads>>>(c,g,p,dp,t,packed.p,packet.p,row.p);
    }
    template<int H> void head(int grid,Graph g,Tangent t,R* dp,R* stats){
        site<T,R,H><<<grid,threads>>>(c,g,p,dp,norm,t,X.p,Z.p,G.p,beta.p,stats,transpose.p,field.p,packet.p);
    }
    void run(Graph g,Tangent t={},R* dp=nullptr,R* stats=nullptr,Coordinates pos={}){
        int grid=(g.n+threads/32-1)/(threads/32);
        if constexpr(std::is_same_v<T,float>){
            if(optimized&&!stats){
                if(c.collective())moments<true><<<grid,threads>>>(frozen,g,p,packed.p,X.p,Z.p,pos,field.p);
                else moments<false><<<grid,threads>>>(frozen,g,p,packed.p,X.p,Z.p,pos,nullptr);
                if(c.hidden==32)head<32>(grid,g,t,dp,stats);else head<16>(grid,g,t,dp,stats);
            }
        }
        if(!optimized||stats){
            local_forward<T><<<grid,threads>>>(c,g,p,t,X.p,Z.p,field.p);
            head<0>(grid,g,t,dp,stats);
        }
        if(!stats){
            switch(c.mode){
                case 1:bridge<1>(grid,g,t,dp);break;
                case 2:case 3:bridge<2>(grid,g,t,dp);break;
                case 4:bridge<4>(grid,g,t,dp);break;
                case 5:bridge<5>(grid,g,t,dp);break;
            }
            if constexpr(std::is_same_v<T,float>){
                if(optimized)finish<T><<<grid,threads>>>(frozen,g,p,dp,t,X.p,Z.p,G.p,records.p,row.p,beta.p,packed.p);
            }
            if(!optimized)finish<T><<<grid,threads>>>(c,g,p,dp,t,X.p,Z.p,G.p,records.p,row.p,beta.p,nullptr);
            if constexpr(std::is_arithmetic_v<T>)collect<<<grid,threads>>>(g,records.p);
        }
        ck(cudaGetLastError());
    }
};
} // namespace relay
