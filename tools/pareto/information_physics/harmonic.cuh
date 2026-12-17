#pragma once
// Loup-Information §3 and kit/oxide.py (17 Dec 2026). n is not a unit
// vector. Work with symmetric 3x3 matrices only; inner product is Frobenius.
#include "shell_response.cuh"
#include <cmath>
#ifdef __CUDACC__
#define H4_FN __host__ __device__ __forceinline__
#else
#define H4_FN inline
#endif
namespace h4 {
using loup_shell::V;
using loup_shell::dot;
template<class T> struct M {
    T x,y,z,a,b,c;
    H4_FN M operator+(M v)const{return {x+v.x,y+v.y,z+v.z,a+v.a,b+v.b,c+v.c};}
    H4_FN M operator*(T k)const{return {x*k,y*k,z*k,a*k,b*k,c*k};}
    H4_FN M stf()const{T m=(x+y+z)/T(3);return {x-m,y-m,z-m,a,b,c};}
    H4_FN T norm(M v)const{return x*v.x+y*v.y+z*v.z+T(2)*(a*v.a+b*v.b+c*v.c);}
    H4_FN V<T> mv(V<T> v)const{return {x*v.x+a*v.y+b*v.z,a*v.x+y*v.y+c*v.z,b*v.x+c*v.y+z*v.z};}
    H4_FN M sq()const{return {x*x+a*a+b*b,y*y+a*a+c*c,z*z+b*b+c*c,a*(x+y)+b*c,b*(x+z)+a*c,c*(y+z)+a*b};}
};
template<class T> H4_FN M<T> sym(V<T> u,V<T> v){return {u.x*v.x,u.y*v.y,u.z*v.z,
    (u.x*v.y+u.y*v.x)*T(.5),(u.x*v.z+u.z*v.x)*T(.5),(u.y*v.z+u.z*v.y)*T(.5)};}
template<class T> struct Bond {
    V<T> x,n;
    T w,d,inv; // d = (dw/dr)/r
    H4_FN Bond(V<T> v,bool oxygen):x(v),w(1),d(0),inv(oxygen?T(1./1.95):T(1./3.38)){
        n=x*inv;
        T s=dot(x,x),lo=oxygen?T(2.3):T(3.2),hi=oxygen?T(2.6):T(3.5);
        if(s>=hi*hi)w=0;
        else if(s>lo*lo){
            T r=std::sqrt(s),u=(hi-r)/(hi-lo),v=T(1)-u;
            w=u*u*u*(T(1)+T(3)*v+T(6)*v*v);
            d=-T(30)*u*u*v*v/((hi-lo)*r);
        }
    }
    H4_FN M<T> moment()const{return sym(n,n)*w;}
    H4_FN V<T> reverse(M<T> adj)const{
        auto a=adj.mv(n);return a*(T(2)*inv*w)+x*(d*dot(n,a));
    }
};
template<class T> struct Query {T e;V<T> g;M<T> bar;};
// u,v,w select the directional square and its two lower-order controls.
// Project the entire Sr adjoint to STF once, after all O lanes reduce.
template<class T> H4_FN Query<T> query(Bond<T> o,M<T> A,T u=T(1),T v=T(-4./7),T w=T(2./35)){
    auto n=o.n,a=A.mv(n);
    T s=dot(n,n),p=dot(n,a),q=dot(a,a),t=A.norm(A);
    T h=u*p*p+v*s*q+w*s*s*t;
    auto dn=a*(T(4)*u*p)+n*(T(2)*v*q+T(4)*w*s*t)+A.mv(a)*(T(2)*v*s);
    auto bar=sym(n,n*(T(2)*u*p)+a*(T(2)*v*s))+A*(T(2)*w*s*s);
    return {o.w*h,dn*(o.inv*o.w)+o.x*(o.d*h),bar*o.w};
}
#ifdef __CUDACC__
__device__ __forceinline__ float reduce(float v){
    #pragma unroll
    for(int k=16;k;k/=2)v+=__shfl_xor_sync(0xffffffff,v,k);
    return v;
}
__device__ __forceinline__ M<float> reduce(M<float> a){
    return {reduce(a.x),reduce(a.y),reduce(a.z),reduce(a.a),reduce(a.b),reduce(a.c)};
}
// Caller supplies skinned Ti←(O,Sr) CSR + transpose. Fast rows keep the first
// tile live across both reductions. No six-nearest assignment or degree cap.
struct Neighbor {int j,image;};
struct Hubs {
    int count;
    const int *ti,*row,*Z;
    const Neighbor* list;
    const double3 *x,*shift;
    __device__ __forceinline__ Bond<float> bond(double3 p,int e)const{
        auto slot=list[e];auto q=x[slot.j],s=shift[slot.image];
        return {{float(q.x-p.x+s.x),float(q.y-p.y+s.y),float(q.z-p.z+s.z)},Z[slot.j]==8};
    }
};
struct Site {float E;V<float> F;float strain[9];};
__global__ void response(Hubs h,float coefficient,Site* site,V<float>* slot){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=h.count)return;
    int start=h.row[i]+l,last=h.row[i+1];auto p=h.x[h.ti[i]];
    Bond<float> hold({},false);M<float> A{},bar{};
    for(int e=start;e<last;e+=32){
        auto b=h.bond(p,e);if(e==start)hold=b;
        if(h.Z[h.list[e].j]==38)A=A+b.moment();
    }
    A=reduce(A).stf();float E=0;V<float> held{};
    for(int e=start;e<last;e+=32)if(h.Z[h.list[e].j]==8){
        auto q=query(e==start?hold:h.bond(p,e),A);
        E+=q.e;bar=bar+q.bar;
        if(e==start)held=q.g;else slot[e]=q.g;
    }
    bar=reduce(bar).stf();V<float> F{},sx{},sy{},sz{};
    for(int e=start;e<last;e+=32){
        auto b=e==start?hold:h.bond(p,e);
        auto g=(h.Z[h.list[e].j]==8?(e==start?held:slot[e]):b.reverse(bar))*coefficient;
        slot[e]=g;F=F+g;sx=sx+b.x*g.x;sy=sy+b.x*g.y;sz=sz+b.x*g.z;
    }
    Site y{coefficient*reduce(E),{reduce(F.x),reduce(F.y),reduce(F.z)},
           {reduce(sx.x),reduce(sx.y),reduce(sx.z),reduce(sy.x),reduce(sy.y),reduce(sy.z),reduce(sz.x),reduce(sz.y),reduce(sz.z)}};
    if(!l)site[i]=y;
}
__global__ void gather(int n,const int* hub,const int* row,const int* ids,const Site* site,const V<float>* slot,V<float>* F){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    V<float> v=hub[i]<0?V<float>{}:site[hub[i]].F;
    for(int k=row[i];k<row[i+1];k++)v=v+slot[ids[k]]*(-1.f);
    F[i]=v;
}
#endif
} // namespace h4
#undef H4_FN
