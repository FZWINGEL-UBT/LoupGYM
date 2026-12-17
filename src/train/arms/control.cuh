#pragma once
namespace relay {
// I3: remove H moments in the *extra arm probe only*. The ordinary local
// energies, baseline shell records, and cross-species radial weights survive.
template<class T> RD Local<T> oxygen_only(const Local<T>& x){
    Local<T> a{};
    #pragma unroll
    for(int k=0;k<4;k++)a.m[k]=x.m[k];
    #pragma unroll
    for(int k=0;k<3;k++)a.v[k]=x.v[k];
    #pragma unroll
    for(int k=0;k<2;k++)a.Q[k]=x.Q[k];
    return a;
}
template<class T,class R> __global__ void send_masked(Graph g,const Local<T>* X,const R* w,Source<T>* Z){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=g.shell.n)return;
    int i=g.shell.hubs[id];Z[i]=encode(oxygen_only(X[i]),w);
}
template<class T,class R> __global__ void masked_pull(Graph g,const Local<T>* X,const Source<T>* Z,const R* w,R* dw,
                                                     const Field<T>* delta,Local<T>* G){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    auto s=g.shell;if(id>=s.n)return;
    int i=s.hubs[id];Field<T> lambda{};
    for(int j=s.in[i]+l;j<s.in[i+1];j+=32){auto v=delta[s.index[j]];lambda.p=lambda.p+v.p;lambda.q+=v.q;}
    lambda={sum(lambda.q),lambda.p.reduce()};
    if(!l){
        Local<T> a=oxygen_only(X[i]),b{};
        pull(b,&a,Z[i],lambda,w,dw);
        #pragma unroll
        for(int k=0;k<4;k++)G[i].m[k]+=b.m[k];
        #pragma unroll
        for(int k=0;k<3;k++)G[i].v[k]=G[i].v[k]+b.v[k];
        #pragma unroll
        for(int k=0;k<2;k++)G[i].Q[k]=G[i].Q[k]+b.Q[k];
    }
}
} // namespace relay
