#pragma once
// RelayDesign (17 Dec 2026), pp. 3-8. Symmetric tensors store xx,yy,zz,xy,xz,yz;
// tensor adjoints use the Frobenius metric, not six independent entries.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

inline void ck(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
namespace relay {
#define RD __device__ __forceinline__
constexpr int threads=128;
// Coefficients shared by every edge of a frozen radius. Compute divisions
// in double once on the host, then round as in the direct FP32 evaluator.
struct Domain {
    float limit,inv,inv_width;
    float3 warp[3];
    static Domain make(double C,double taper){
        Domain d{float(C*C),float(1/(C*C)),taper>0?float(1/(C*C-(C-taper)*(C-taper))):0,{}};
        for(int i=0;i<3;i++){
            double t=i==0?2.8:i==1?1.15:1.9,r=t*t;
            d.warp[i]={float(r),float(C*C+r),float((C*C+r)*r/(C*C))};
        }
        return d;
    }
};
struct Config {
    int ns, hidden, mode;  // 0 local, 1 scalar, 2 polar, 3/4 scalar/all-moment sender conditioning
    double R,L,taper;
    __host__ __device__ int prepass() const { return (8+5*ns)*15; }
    __host__ __device__ int source() const { return prepass()+(mode>=3?15*ns:0); }
    __host__ __device__ int head() const { return source()+23; }
    __host__ __device__ int stride() const { return head()+66*hidden+1; }
    int size() const { return ns*stride(); }
    double radius() const { return mode ? std::max(R,L) : R; }
};
struct Frozen : Config {
    Domain local,field;
};
struct Graph {
    int n;
    const int *sp,*off,*dst,*rev;
    const double3 *x; // r_j + image - r_i
    double *E;
    double3 *F;
    double *W;
};
struct Coordinates {
    const double3 *x,*shifts;
    const unsigned char* image;
};
struct Tangent {
    const double3* dr;
    const double* deps; // per frame: 9 affine components then dLoss/dE
};
// Directional derivative through the energy VJP. Seed its output with (1,dL/dE)
// so the tangent of each parameter adjoint includes the energy loss term too.
template<class R> struct Jet {
    R v,d;
    Jet() = default;
    RD Jet(R x,R y=0):v(x),d(y) {}
    RD friend Jet operator+(Jet a,Jet b){return {a.v+b.v,a.d+b.d};}
    RD friend Jet operator-(Jet a,Jet b){return {a.v-b.v,a.d-b.d};}
    RD friend Jet operator-(Jet a){return {-a.v,-a.d};}
    RD friend Jet operator*(Jet a,Jet b){return {a.v*b.v,a.v*b.d+a.d*b.v};}
    RD friend Jet operator/(Jet a,Jet b){R t=a.v/b.v;return {t,(a.d-t*b.d)/b.v};}
    RD Jet& operator+=(Jet a){*this=*this+a;return *this;}
};
template<class T> RD T val(T x){return x;}
template<class T> RD T val(Jet<T> x){return x.v;}
template<class T> RD T sigmoid(T x){return T(1)/(T(1)+exp(-x));}
template<class T> RD Jet<T> sigmoid(Jet<T> x){T s=sigmoid(x.v);return {s,x.d*s*(1-s)};}
template<class T> RD T sum(T a){
    #pragma unroll
    for(int k=16;k;k/=2) a+=__shfl_xor_sync(0xffffffff,a,k);
    return a;
}
template<class R> RD Jet<R> sum(Jet<R> a){return {sum(a.v),sum(a.d)};}
template<class R> RD void grad(R* g,int i,Jet<R> x){atomicAdd(g+i,x.d);}
template<class R> RD void grad(R*,int,R){}

template<class T> struct Vec {
    T x,y,z;
    RD Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    RD Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    RD Vec operator-()const{return {-x,-y,-z};}
    RD Vec operator*(T k)const{return {x*k,y*k,z*k};}
    RD T dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    RD Vec reduce()const{return {sum(x),sum(y),sum(z)};}
};
template<class T> struct Mat {
    T x,y,z,a,b,c;
    RD Mat operator+(Mat v)const{return {x+v.x,y+v.y,z+v.z,a+v.a,b+v.b,c+v.c};}
    RD Mat operator*(T k)const{return {x*k,y*k,z*k,a*k,b*k,c*k};}
    RD Vec<T> mv(Vec<T> v)const{return {x*v.x+a*v.y+b*v.z,a*v.x+y*v.y+c*v.z,b*v.x+c*v.y+z*v.z};}
    RD T dot(Mat u)const{return x*u.x+y*u.y+z*u.z+T(2)*(a*u.a+b*u.b+c*u.c);}
    RD Mat stf()const{T m=(x+y+z)*T(1./3);return {x-m,y-m,z-m,a,b,c};}
    RD Mat square()const{return {x*x+a*a+b*b,y*y+a*a+c*c,z*z+b*b+c*c,a*(x+y)+b*c,b*(x+z)+a*c,c*(y+z)+a*b};}
    RD Mat reduce()const{return {sum(x),sum(y),sum(z),sum(a),sum(b),sum(c)};}
};
template<class T> RD Mat<T> sym(Vec<T> u,Vec<T> v){
    return {u.x*v.x,u.y*v.y,u.z*v.z,(u.x*v.y+v.x*u.y)*T(.5),(u.x*v.z+v.x*u.z)*T(.5),(u.y*v.z+v.y*u.z)*T(.5)};
}
template<class T> struct Field{T q;Vec<T> p;};
template<class T> struct Local { T m[8]; Vec<T> v[6]; Mat<T> Q[4]; };
template<class T> struct Source{Field<T> z; Vec<T> u; Mat<T> B;};
template<class T> RD Vec<T> edge(const Graph& g,int i,int e,Tangent t){
    double3 x=g.x[e];
    if constexpr(std::is_arithmetic_v<T>) return {T(x.x),T(x.y),T(x.z)};
    else {
        double3 u=t.dr[i],v=t.dr[g.dst[e]];
        auto h=t.deps;
        using R=decltype(T{}.v);
        return {{R(x.x),R(v.x-u.x+h[0]*x.x+h[1]*x.y+h[2]*x.z)},
                {R(x.y),R(v.y-u.y+h[3]*x.x+h[4]*x.y+h[5]*x.z)},
                {R(x.z),R(v.z-u.z+h[6]*x.x+h[7]*x.y+h[8]*x.z)}};
    }
}
struct Guard { double r,b,A; };
RD Guard guard(bool water,int i,int j){
    int a=min(i,j),b=max(i,j);
    if(water) return b==0?Guard{1.6,2.18,7}:a==0?Guard{.65,.81,4}:Guard{1,1.24,5};
    if(b==2) return a==0?Guard{1.45,1.77,6}:a==1?Guard{1.15,1.42,4}:Guard{1.4,1.55,5};
    return a==b?Guard{2,2.52,6}:Guard{1.9,2.36,6};
}
// ds derivatives are needed only on the ordinary inference pass. The mixed pass
// differentiates the spline weights directly, including both smooth envelopes.
template<class T> struct Spline {
    int k;
    T w[4],ds[4];
    RD Spline(T s,int i,int j,bool water,double C,double taper){
        double tau=i+j==1?1.15:(i?1.9:2.8),r=tau*tau;
        T ic=T(1/(C*C)), y=s*ic,dy=ic;
        if(water){T q=T(1)/(s+T(r));y=y*T(C*C+r)*q;dy=T((C*C+r)*r/(C*C))*q*q;}
        basis(s,i,j,water,y,dy,ic,taper>0,T(C*C),taper>0?T(1/(C*C-(C-taper)*(C-taper))):T(0));
    }
    RD Spline(T s,int i,int j,bool water,const Domain& domain){
        T ic=T(domain.inv),y=s*ic,dy=ic;
        if(water){
            float3 w=i+j==1?domain.warp[1]:i?domain.warp[2]:domain.warp[0];
            T q=T(1)/(s+T(w.x));y=y*T(w.y)*q;dy=T(w.z)*q*q;
        }
        basis(s,i,j,water,y,dy,ic,domain.inv_width!=0,T(domain.limit),T(domain.inv_width));
    }
    RD void basis(T s,int i,int j,bool water,T y,T dy,T ic,bool taper,T limit,T h){
        T u=T(12)*y; k=min(11,int(val(u))); u=u-T(k);
        T v=T(1)-u;
        w[0]=v*v*v*T(1./6);w[1]=(T(4)+u*u*(T(3)*u-T(6)))*T(1./6);
        w[2]=(T(4)+v*v*(T(3)*v-T(6)))*T(1./6);w[3]=u*u*u*T(1./6);
        ds[0]=T(-6)*v*v*dy;ds[1]=(T(-24)+T(18)*u)*u*dy;
        ds[2]=(T(24)-T(18)*v)*v*dy;ds[3]=T(6)*u*u*dy;
        Guard g=guard(water,i,j);
        T a=T(1)-s*ic, f=a*a*a,d=T(-3)*ic*a*a;
        if(taper){
            T t=(limit-s)*h;
            if(val(t)>=1){f=T(1);d=T(0);} else {f=switch5(t);d=-h*dswitch5(t);}
        }
        if(val(s)<g.b*g.b){
            T h=T(1/(g.b*g.b-g.r*g.r)),t=(s-T(g.r*g.r))*h;
            if(val(t)<=0){f=T(0);d=T(0);} else {d=d*switch5(t)+f*h*dswitch5(t);f=f*switch5(t);}
        }
        #pragma unroll
        for(int l=0;l<4;l++){ds[l]=f*ds[l]+d*w[l];w[l]=w[l]*f;}
    }
    RD static T switch5(T t){return t*t*t*(T(10)+t*(T(6)*t-T(15)));}
    RD static T dswitch5(T t){T a=t*(T(1)-t);return T(30)*a*a;}
    template<class R> RD T eval(const R* p,int slot,T* deriv=nullptr)const{
        T x{},d{};
        #pragma unroll
        for(int l=0;l<4;l++){T a=T(p[slot*15+k+l]);x+=a*w[l];if(deriv)d+=a*ds[l];}
        if(deriv)*deriv=d;
        return x;
    }
    template<class R> RD void back(R* g,int slot,T a)const{
        #pragma unroll
        for(int l=0;l<4;l++)grad(g,slot*15+k+l,a*w[l]);
    }
};
struct Slots { int m,v,q,nm,nv,nq; };
RD Slots slots(bool water,int j){
    if(water)return {4*j,3*j,2*j,4,3,2};
    return j==0?Slots{0,0,0,2,1,1}:j==1?Slots{2,1,1,2,2,1}:Slots{4,3,2,4,3,2};
}
template<class T,class R> RD Source<T> encode(const Local<T>& X,const R* w){
    Source<T> a{}; T q=T(w[18]);
    #pragma unroll
    for(int i=0;i<8;i++)q+=T(w[i])*X.m[i];
    #pragma unroll
    for(int i=0;i<6;i++)a.u=a.u+X.v[i]*T(w[8+i]);
    #pragma unroll
    for(int i=0;i<4;i++)a.B=a.B+X.Q[i]*T(w[14+i]);
    a.z.q=q+T(w[19])*a.u.dot(a.u)+T(w[20])*a.B.dot(a.B);
    a.z.p=a.u*(T(1)+T(w[21])*a.z.q)+a.B.mv(a.u)*T(w[22]);return a;
}
template<class T,class R> RD void pull(Local<T>& G,const Local<T>* X,const Source<T>& a,Field<T> l,const R* w,R* dw){
    T s=a.u.dot(l.p),h=l.q+T(w[21])*s;
    Vec<T> du=l.p*(T(1)+T(w[21])*a.z.q)+a.B.mv(l.p)*T(w[22])+a.u*(T(2)*T(w[19])*h);
    Mat<T> dB=(sym(l.p,a.u)*T(w[22])+a.B*(T(2)*T(w[20])*h)).stf();
    grad(dw,18,h);grad(dw,19,h*a.u.dot(a.u));grad(dw,20,h*a.B.dot(a.B));
    grad(dw,21,s*a.z.q);grad(dw,22,l.p.dot(a.B.mv(a.u)));
    #pragma unroll
    for(int k=0;k<8;k++){G.m[k]+=T(w[k])*h;if constexpr(!std::is_arithmetic_v<T>)grad(dw,k,h*X->m[k]);}
    #pragma unroll
    for(int k=0;k<6;k++){G.v[k]=G.v[k]+du*T(w[8+k]);if constexpr(!std::is_arithmetic_v<T>)grad(dw,8+k,du.dot(X->v[k]));}
    #pragma unroll
    for(int k=0;k<4;k++){G.Q[k]=G.Q[k]+dB*T(w[14+k]);if constexpr(!std::is_arithmetic_v<T>)grad(dw,14+k,dB.dot(X->Q[k]));}
}
} // namespace relay
