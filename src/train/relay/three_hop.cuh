#pragma once
#include "relay.cuh"

namespace relay {
// Frozen polar inference. The tangent and FP64 reference keep the general
// stencil. A single aligned load carries the original FP32 displacement and
// 2*d(theta_i)/d(r_ij^2); skin-only entries always have zero derivative.
RD Vec<float> displacement(float4 q){return {q.x,q.y,q.z};}

RD Vec<float> geometry_edge(Graph g,Coordinates pos,double3 xi,int i,int e,int j){
    if(!pos.x)return edge<float>(g,i,e,{});
    auto v=pos.x[j],h=pos.shifts[pos.image[e]];
    return {float(v.x-xi.x+h.x),float(v.y-xi.y+h.y),float(v.z-xi.z+h.z)};
}

template<bool water> __global__ void prepare_sender(Frozen c,Graph g,const float* p,float* theta,float4* packed,Coordinates pos){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    int a=g.sp[i];p+=a*c.stride()+c.prepass();
    float u=0;
    double3 xi=pos.x?pos.x[i]:double3{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        int j=g.dst[e];auto x=geometry_edge(g,pos,xi,i,e,j);
        float s=x.dot(x),d=0;
        if(s<c.R*c.R){
            int b=g.sp[j];
            Spline<float> radial(s,a,b,water,c.local);
            u+=radial.eval(p,b,&d);
        }
        packed[e]={x.x,x.y,x.z,2*d};
    }
    u=sum(u);if(!l)theta[i]=u;
}

// Accumulate the whole row before the warp reduction. Unrolling the fixed
// species layout keeps the 50 components in registers instead of local memory.
template<bool water,bool sender> __global__ void moments(Frozen c,Graph g,const float* p,float4* packed,
                                              const float* theta,Local<float>* X,Source<float>* Z,Coordinates pos){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    int a=g.sp[i];p+=a*c.stride();
    Local<float> h{};
    double3 xi=!sender&&pos.x?pos.x[i]:double3{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        int j=g.dst[e];Vec<float> x;
        if constexpr(sender)x=displacement(packed[e]);
        else{
            // The two-hop model has no sender pass. Preserve the union list
            // here, including field-only neighbors beyond the local cutoff.
            x=geometry_edge(g,pos,xi,i,e,j);
            packed[e]={x.x,x.y,x.z,0};
        }
        float s=x.dot(x);
        if(s>=c.R*c.R)continue;
        int b=g.sp[j];auto slot=slots(water,b);
        Spline<float> radial(s,a,b,water,c.local);
        float f[4];
        #pragma unroll
        for(int k=0;k<4;k++)f[k]=k<slot.nm?radial.eval(p,slot.m+k):0;
        auto y=x*float(1/c.R);auto Q=sym(y,y).stf();float factor=sender?1+theta[j]:1;
        #pragma unroll
        for(int z=0;z<(water?2:3);z++){
            auto u=slots(water,z);
            #pragma unroll
            for(int k=0;k<4;k++)if(k<u.nm){
                float w=z==b?f[k]:0;
                h.m[u.m+k]+=k==u.nm-1?w*factor:w;
                if(k<u.nv)h.v[u.v+k]=h.v[u.v+k]+y*w;
                if(k<u.nq)h.Q[u.q+k]=h.Q[u.q+k]+Q*w;
            }
        }
    }
    __shared__ Local<float> scratch[threads/32];
    auto& out=scratch[threadIdx.x/32];
    #pragma unroll
    for(int k=0;k<50;k++){
        auto& v=reinterpret_cast<float*>(&h)[k];
        v=sum(v);
        if(!l)reinterpret_cast<float*>(&out)[k]=v;
    }
    __syncwarp();
    for(int k=l;k<50;k+=32)reinterpret_cast<float*>(X+i)[k]=reinterpret_cast<float*>(&out)[k];
    if(!l)Z[i]=encode(h,p+c.source());
}

// The scalar adjoint is complete only after every reverse row has run.
// Form the combined directed derivative here and reduce forces and virials
// once, rather than reducing a partial tensor and reading it back to add to it.
static __global__ void finish_sender(Graph g,const float4* packed,const float* adj,Vec<float>* records){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    int first=g.off[i]+l,last=g.off[i+1];
    float u=0;
    #pragma unroll 2
    for(int e=first;e<last;e+=32)u+=adj[g.rev[e]];
    u=sum(u);
    Vec<float> F{},wx{},wy{},wz{};
    #pragma unroll 1
    for(int e=first;e<last;e+=32){
        auto q=packed[e];auto x=displacement(q);
        auto r=records[e]+x*(q.w*u);records[e]=r;
        F=F+r;wx=wx-x*r.x;wy=wy-x*r.y;wz=wz-x*r.z;
    }
    F=F.reduce();wx=wx.reduce();wy=wy.reduce();wz=wz.reduce();
    if(!l)g.F[i]={F.x,F.y,F.z};
    if(l<9){
        auto row=l<3?wx:l<6?wy:wz;
        g.W[9*i+l]=l%3==0?row.x:l%3==1?row.y:row.z;
    }
}
} // namespace relay
