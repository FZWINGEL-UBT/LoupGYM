#pragma once
// A sparse second interaction for Loup-T (17 Dec 2026), §§2,5–7.
// Share the actual 15-term seed and pull with the independent CPU oracle.
#include "shell_response.cuh"
namespace relay {
namespace sh=loup_shell;
template<class T> RD sh::V<T> sv(Vec<T> a){return {a.x,a.y,a.z};}
template<class T> RD Vec<T> rv(sh::V<T> a){return {a.x,a.y,a.z};}
// Degrees need not fit a tile. A receiver owns one or more successive tiles;
// a short row keeps its only tile in registers across both reductions.
template<int W,class T> RD T reduce_tile(T a){
    unsigned mask=((1u<<W)-1u)<<(threadIdx.x%32/W*W);
    #pragma unroll
    for(int k=W/2;k;k/=2)a+=__shfl_xor_sync(mask,a,k,W);
    return a;
}
template<int W,class T> RD Jet<T> reduce_tile(Jet<T> a){return {reduce_tile<W>(a.v),reduce_tile<W>(a.d)};}
template<int W,class T> RD Vec<T> reduce_tile(Vec<T> a){return {reduce_tile<W>(a.x),reduce_tile<W>(a.y),reduce_tile<W>(a.z)};}
template<int W,class T> RD sh::V<T> reduce_tile(sh::V<T> a){return sv(reduce_tile<W>(rv(a)));}
template<class T> RD T smooth_scale(T s){return T(1)/sqrt(T(1)+s);}
template<class T> RD Jet<T> smooth_scale(Jet<T> s){T a=smooth_scale(s.v);return {a,T(-.5)*a*a*a*s.d};}
template<class T> struct ShellEdge {
    sh::V<T> x,n,p,v; T q,u,w,d,ap,aq;
};
template<class T> struct Hub {T gates[4];Vec<T> center,f,wx,wy,wz;};
template<class T> struct Endpoint {Field<T> adj;Vec<T> g;};
// Static fit/FD references the exact displacement buffer of the primal graph.
// MD reads only the separate skinned shell CSR and current coordinates.
template<class T> RD ShellEdge<T> shell_edge(Config c,Graph g,Coordinates pos,Tangent t,const Source<T>* Z,int i,int e,double inv){
    auto s=g.shell; int j=s.dst[e];Vec<T> x;
    if constexpr(std::is_same_v<T,float>){
        if(pos.x){auto a=pos.x[i],b=pos.x[j],d=pos.shifts[s.image[e]];
            x={float(b.x-a.x+d.x),float(b.y-a.y+d.y),float(b.z-a.z+d.z)};}
        else x=edge<T>(g,i,s.ref[e],t);
    }else x=edge<T>(g,i,s.ref[e],t);
    T r2=x.dot(x);if(val(r2)>=c.L*c.L)return {};
    const bool water=c.ns==2;
    double start=c.L-(water?.55:.30);T h=T(1/(c.L*c.L-start*start));
    T a=(T(c.L*c.L)-r2)*h;
    T w=T(1),d{};
    if(val(a)<1){w=Spline<T>::switch5(a);d=-h*Spline<T>::dswitch5(a);}
    auto inner=guard(water,c.hub(),c.oxygen());
    if(val(r2)<inner.b*inner.b){
        T k=T(1/(inner.b*inner.b-inner.r*inner.r));T b=(r2-T(inner.r*inner.r))*k;
        if(val(b)<=0)return {};
        d=d*Spline<T>::switch5(b)+w*k*Spline<T>::dswitch5(b);w=w*Spline<T>::switch5(b);
    }
    auto z=Z[j].z;
    // Bound the learned packet, not its gradient. Its complete Jacobian is
    // applied below, including the derivative of that Jacobian for SOAP.
    T ap=smooth_scale(z.p.dot(z.p)),aq=smooth_scale(z.q*z.q);
    auto p=sv(z.p*ap);T q=z.q*aq;
    return {sv(x),sv(x*T(inv)),p,p*w,q,q*w,w,d,ap,aq};
}
template<int W,class T,class R> __global__ void response(Config c,Graph g,Coordinates pos,Tangent t,const R* params,R* dp,
        const R* norm,const Local<T>* X,const Source<T>* Z,Hub<T>* hub,Endpoint<T>* records){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/W,lane=threadIdx.x%W;
    auto s=g.shell;if(id>=s.n)return;
    int i=s.hubs[id],first=s.row[i]+lane,last=s.row[i+1];
    double inv=c.ns==2?1./2.8:1./1.95;
    ShellEdge<T> reg{};sh::Sums<T> z{};T self{};
    // Matched seven-column controls. Slot 4 contains either the diagonal
    // of R² (mode 20) or just the ordered j != k sum (21). D and B stay free.
    const int count=c.mode>=20?7:c.mode;
    #pragma unroll 1
    for(int e=first;e<last;e+=W){
        auto a=shell_edge(c,g,pos,t,Z,i,e,inv);if(e==first)reg=a;
        sh::accumulate(z,a.n,a.v,a.u);
        if(c.mode>=20){auto r=sh::cross(a.n,a.v);self+=sh::dot(r,r);}
    }
    z.P=reduce_tile<W>(z.P);z.L=reduce_tile<W>(z.L);
    if(c.mode>=4)z.T=reduce_tile<W>(z.T);
    if(c.mode>=5)z.R=reduce_tile<W>(z.R);
    if(c.mode>=6)z.D=reduce_tile<W>(z.D);
    if(c.mode>=7)z.B=reduce_tile<W>(z.B);
    if(count>=8){z.Jx=reduce_tile<W>(z.Jx);z.Jy=reduce_tile<W>(z.Jy);z.Jz=reduce_tile<W>(z.Jz);}
    if(count>=15){z.U=reduce_tile<W>(z.U);z.Vq=reduce_tile<W>(z.Vq);z.C=reduce_tile<W>(z.C);z.H=reduce_tile<W>(z.H);}
    T I[15],b[15]{},energy{},adj=T(1);sh::features(z,I);
    if(c.mode>=20){self=reduce_tile<W>(self);I[4]=c.mode==20?self:I[4]-self;}
    if constexpr(!std::is_arithmetic_v<T>)adj.d=R(t.deps[9]);
    int base=c.hub()*c.stride()+120;norm+=128*c.hub();
    T gate[4]{},dgate[4]{};
    #pragma unroll
    for(int k=0;k<4;k++)if(c.mode==16)gate[k]=(X[i].m[k]-T(norm[k]))*T(norm[64+k]);
    #pragma unroll
    for(int a=0;a<15;a++)if(a<count){
        T scale=a>=8?T(.005):T(.04),coef=T(params[base+a]);
        if constexpr(!std::is_arithmetic_v<T>)if(!lane)grad(dp,base+a,adj*scale*I[a]);
        #pragma unroll
        for(int k=0;k<4;k++)if(c.mode==16){
            int j=base+15*(k+1)+a;T u=T(params[j])*T(.25);
            coef+=gate[k]*u;dgate[k]+=u*adj*scale*I[a];
            if constexpr(!std::is_arithmetic_v<T>)if(!lane)grad(dp,j,T(.25)*adj*scale*I[a]*gate[k]);
        }
        b[a]=adj*scale*coef;energy+=scale*coef*I[a];
    }
    #pragma unroll
    for(int k=0;k<4;k++)if(!lane&&c.mode==16)hub[i].gates[k]=dgate[k]*T(norm[64+k]);
    auto seeds=sh::seed(z,b);Vec<T> f{},wx{},wy{},wz{};
    if(c.mode==20)seeds.R={};
    // Mode 19 adds a central vector, not another copy of the sender.
    // In water the two pullbacks meet at the same oxygen before encode VJP.
    if(c.mode==19){
        auto raw=Z[i].z.p;T gain=smooth_scale(raw.dot(raw));auto p=raw*gain;
        T extra[4]={p.dot(rv(z.P)),p.dot(rv(z.L)),z.T,z.U},a[4];
        #pragma unroll
        for(int k=0;k<4;k++){
            T scale=k==3?T(.005):T(.04);
            a[k]=T(params[base+15+k])*scale;energy+=a[k]*extra[k];a[k]=a[k]*adj;
            if constexpr(!std::is_arithmetic_v<T>)if(!lane)grad(dp,base+15+k,scale*adj*extra[k]);
        }
        seeds.P=seeds.P+sv(p*a[0]);seeds.L=seeds.L+sv(p*a[1]);
        seeds.T+=a[2];seeds.U+=a[3];
        auto d=rv(z.P)*a[0]+rv(z.L)*a[1];
        if(!lane)hub[i].center=(d-p*d.dot(p))*gain;
    }
    #pragma unroll 1
    for(int e=first;e<last;e+=W){
        auto a=e==first?reg:shell_edge(c,g,pos,t,Z,i,e,inv);
        auto edge_seed=seeds;
        if(c.mode>=20)edge_seed.R=edge_seed.R+sh::cross(a.n,a.v)*(b[4]*T(c.mode==20?2:-2));
        auto d=sh::unweight(sh::pull(edge_seed,a.n,a.v,a.u),a.x,a.p,a.q,T(inv),a.w,a.d);
        auto v=rv(a.p),dv=rv(d.p);auto u=d.q*a.aq*(T(1)-a.q*a.q);
        records[e].adj={u,(dv-v*dv.dot(v))*a.ap};
        if constexpr(std::is_arithmetic_v<T>){
            auto r=rv(d.x),x=rv(a.x);records[e].g=r;
            f=f+r;wx=wx-x*r.x;wy=wy-x*r.y;wz=wz-x*r.z;
        }
    }
    if constexpr(std::is_arithmetic_v<T>){
        f=reduce_tile<W>(f);wx=reduce_tile<W>(wx);wy=reduce_tile<W>(wy);wz=reduce_tile<W>(wz);
        if(!lane){g.E[i]+=double(energy);hub[i].f=f;hub[i].wx=wx;hub[i].wy=wy;hub[i].wz=wz;}
    }
}
} // namespace relay
