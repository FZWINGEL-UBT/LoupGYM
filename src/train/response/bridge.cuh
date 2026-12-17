#pragma once
// Loup-Response (user memo, 17 Dec 2026) §§4–5: shifted bridge.
// LoupEcosystem/playbooks/response-screening.md §3: collective, no b.
namespace relay {
RD Vec<float> displacement(float4 q);
// Segment in a cardinal cubic. Last three controls of the directed density
// are identically zero, hence f,f',f'' vanish at s=1. The bridge instead
// has an external envelope. Its argument always lies inside (-.51,1.51).
template<class T> struct Cubic {
    int k; T w[4],d[4];
    RD Cubic(T u,T scale){
        k=int(val(u)); u=u-T(k); T v=T(1)-u;
        w[0]=v*v*v*T(1./6);w[1]=(T(4)+u*u*(T(3)*u-T(6)))*T(1./6);
        w[2]=(T(4)+v*v*(T(3)*v-T(6)))*T(1./6);w[3]=u*u*u*T(1./6);
        d[0]=T(-.5)*v*v*scale;d[1]=(T(-2)+T(1.5)*u)*u*scale;
        d[2]=(T(2)-T(1.5)*v)*v*scale;d[3]=T(.5)*u*u*scale;
    }
    template<bool cut=false,class R> RD T eval(const R* p,T& ds)const{
        T x{};ds=T(0);
        #pragma unroll
        for(int l=0;l<4;l++)if(!cut||k+l<16){T a=T(p[k+l]);x+=a*w[l];ds+=a*d[l];}
        return x;
    }
    template<bool cut=false,class R> RD void back(R* dp,T a)const{
        #pragma unroll
        for(int l=0;l<4;l++)if(!cut||k+l<16)grad(dp,k+l,a*w[l]);
    }
};
template<class T> RD Cubic<T> density(T s){return {s*T(16),T(16)};}
template<class T> RD T shrink(T x){return T(1)/sqrt(T(1)+x);}
template<class R> RD Jet<R> shrink(Jet<R> x){R s=shrink(x.v);return {s,-R(.5)*s*s*s*x.d};}
template<class T> RD T energy_seed(Tangent t){
    T a=T(1);if constexpr(!std::is_arithmetic_v<T>)a.d=t.deps[9];return a;
}
template<class T> RD Field<T> publish(int mode,Field<T> z,T lambda){
    if(mode>=4)lambda=T(mode==4?.1:1)*z.q*shrink(z.q*z.q);
    return {lambda,z.p*(T(.15)*shrink(z.p.dot(z.p)))};
}
template<class T> RD void unpack(int mode,Field<T> z,Field<T> l,Field<T>& a){
    if(mode>=4){T h=shrink(z.q*z.q);a.q+=T(mode==4?.1:1)*h*h*h*l.q;}
    T h=shrink(z.p.dot(z.p));
    a.p=a.p+(l.p-z.p*(l.p.dot(z.p)*h*h))*(T(.15)*h);
}
// FP32 production: a single aligned sender read. No sender-side hidden
// state or packet derivative crosses the edge. For the collective use the
// fourth coordinate lane from the geometry sweep for each directed slope.
template<class T> struct alignas(16) Packet {Field<T> f;};
template<class T> RD Field<T> fetch(const Packet<T>* a,int i){return a[i].f;}
template<> RD Field<float> fetch(const Packet<float>* a,int i){
    float4 v=__ldg(reinterpret_cast<const float4*>(a)+i);return {v.x,{v.y,v.z,v.w}};
}
template<class T> struct Row {Field<T> adj;Vec<T> f,wx,wy,wz;};
template<int M,class T,class R> __global__ void central(Config c,Graph g,const R* p,R* dp,Tangent tangent,
        const float4* data,const Packet<T>* z,Row<T>* row){
    constexpr bool ordinary=std::is_arithmetic_v<T>;
    constexpr bool collective=M==2, free_pair=M==5;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    auto u=fetch(z,i);int a=g.sp[i];T inv=T(1/c.L),seed=energy_seed<T>(tangent);
    T E{};Vec<T> F{},wx{},wy{},wz{};Field<T> bar{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        Vec<T> x;
        if constexpr(std::is_same_v<T,float>)x=data?displacement(data[e]):edge<T>(g,i,e,tangent);
        else x=edge<T>(g,i,e,tangent);
        auto y=x*inv;T s=y.dot(y);
        if(val(s)>=1)continue;
        int j=g.dst[e],b=g.sp[j];auto v=fetch(z,j);
        T d=T(1)-s,w=d*d*d,dw=T(-3)*d*d,ct=u.p.dot(v.p);
        int base=c.bridge()+(a+b)*(free_pair?128:64);
        Vec<T> grad_y{};
        if constexpr(free_pair){
            // Four unconstrained controls: charge, antisymmetric coupling,
            // transverse and longitudinal. y (not y/|y|) keeps coincidence regular.
            Cubic<T> r(s*T(29),T(29)); T A,B,C,D;
            T h=r.eval(p+base,A),m=r.eval(p+base+32,B),n=r.eval(p+base+64,C),o=r.eval(p+base+96,D);
            T l0=u.p.dot(y),l1=v.p.dot(y),q=u.q*v.q,odd=u.q*l1-v.q*l0,ax=l0*l1;
            bar.q+=w*(h*v.q+m*l1);
            bar.p=bar.p+(v.p*n+y*(o*l1-m*v.q))*w;
            if constexpr(ordinary){
                T f=h*q+m*odd+n*ct+o*ax; E+=w*f;
                grad_y=y*(T(2)*(dw*f+w*(A*q+B*odd+C*ct+D*ax)))
                       +(v.p*(m*u.q+o*l0)+u.p*(o*l1-m*v.q))*w;
            }else{
                T h0=T(.5)*seed*w;
                r.back(dp+base,h0*q);r.back(dp+base+32,h0*odd);r.back(dp+base+64,h0*ct);r.back(dp+base+96,h0*ax);
            }
        }else{
            auto delta=v.p-u.p; T t=s+y.dot(delta);
            if constexpr(M==4)t+=u.q+v.q;
            T scale=T(29/2.02);Cubic<T> r((t+T(.51))*scale,scale);
            T A,B;T phi=r.eval(p+base,A),psi=r.eval(p+base+32,B);
            T G=w*(A+ct*B);
            if constexpr(M==4)bar.q+=G;
            bar.p=bar.p+v.p*(w*psi)-y*G;
            if constexpr(ordinary){
                T U=phi+ct*psi; E+=w*U; T ds=dw*U+G;
                if constexpr(collective){
                    T l0,l1;
                    if constexpr(std::is_same_v<T,float>){
                        if(data){l0=data[e].w;l1=data[g.rev[e]].w;}
                        else {auto basis=density(s);basis.template eval<true>(p+c.filter(a,b),l0);basis.template eval<true>(p+c.filter(b,a),l1);}
                    }else{auto basis=density(s);basis.template eval<true>(p+c.filter(a,b),l0);basis.template eval<true>(p+c.filter(b,a),l1);}
                    ds+=u.q*l0+v.q*l1;
                }
                grad_y=y*(T(2)*ds)+delta*G;
            }else{
                T h0=T(.5)*seed*w;r.back(dp+base,h0);r.back(dp+base+32,h0*ct);
                if constexpr(collective)density(s).template back<true>(dp+c.filter(a,b),seed*u.q);
            }
        }
        if constexpr(ordinary){
            F=F+grad_y*inv; wx=wx-y*grad_y.x;wy=wy-y*grad_y.y;wz=wz-y*grad_y.z;
        }
    }
    bar={sum(bar.q)*seed,bar.p.reduce()*seed};
    if constexpr(ordinary){
        E=sum(E);F=F.reduce();wx=wx.reduce()*T(.5);wy=wy.reduce()*T(.5);wz=wz.reduce()*T(.5);
        if(!l){g.E[i]+=.5*double(E);row[i]={bar,F,wx,wy,wz};}
    }else if(!l)row[i].adj=bar;
}
} // namespace relay
