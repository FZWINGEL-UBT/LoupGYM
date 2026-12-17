#pragma once
// A sparse second interaction for Loup-T (17 Dec 2026), §§5–7.
// One warp per site. The forward, its conservative pullback and the mixed
// loss pullback all use the same spline, invariants, packet and SiLU head.
namespace relay {
constexpr int H=32, D=24, filters=13, knots=12;
constexpr int pair_size=filters*knots;
RD int tri(int i,int j){int a=min(i,j);return a*4-a*(a+1)/2+max(i,j);}

template<class T> struct Scratch {
    Local<T> x,g;
    T y[D],d[D],dh[H],gamma[4];
    RD void features(int l){
        if(l<8)y[l]=x.m[l];
        if(l<10){int i=l<4?0:l<7?1:l<9?2:3,j=l-i*4+i*(i+1)/2;
            y[8+l]=x.v[i].dot(x.v[j]);}
        if(l==10)y[18]=x.Q.dot(x.Q);
        if(l==11)y[19]=x.Q.dot(x.Q.square());
        if(l<4)y[20+l]=x.v[l].dot(x.Q.mv(x.v[l]));
    }
    RD void reverse(int l,Vec<T> dp){
        if(l<8)g.m[l]=d[l];
        if(l<4){
            auto v=x.v[l];
            auto a=v*d[8+tri(l,l)]+x.Q.mv(v)*(T(2)*d[20+l])+dp*gamma[l];
            #pragma unroll
            for(int j=0;j<4;j++)a=a+x.v[j]*d[8+tri(l,j)];
            g.v[l]=a;
        }
        if(l==4){
            auto a=x.Q*(T(2)*d[18])+x.Q.square()*(T(3)*d[19]);
            #pragma unroll
            for(int j=0;j<4;j++)a=a+sym(x.v[j],x.v[j])*d[20+j];
            g.Q=a.stf();
        }
    }
};
// Keep the preactivation instead of doing a second dense multiply. The
// nonlinear packet weights are needed again when pulling through p=sum gamma V.
template<class T> struct Saved {Local<T> x;T pre[H],gamma[4];};

template<class C,class T> RD Vec<T> local_edge(Graph g,Coordinates pos,Tangent t,double3 xi,int i,int e,int j){
    if constexpr(std::is_same_v<C,Frozen>)return geometry_edge(g,pos,xi,i,e,j);
    else return edge<T>(g,i,e,t);
}
// Every active interval needs a sliding four-control window. Pack the
// overlapping windows once at freeze, retaining the original FP32 values.
struct PackedSpline : Spline<float> {
    const float4* row;
    RD PackedSpline(const Frozen& c,float s,int a,int b):Spline<float>(s,a,b,c.ns==2,c.local),
        row(c.controls+((a*c.ns+b)*(knots-3)+k)*filters){}
    RD float eval(const float*,int slot,float* deriv=nullptr)const{
        float4 v=row[slot];
        if(deriv)*deriv=v.x*ds[0]+v.y*ds[1]+v.z*ds[2]+v.w*ds[3];
        return v.x*w[0]+v.y*w[1]+v.z*w[2]+v.w*w[3];
    }
};
template<class C,class T> RD auto basis(const C& c,T s,int a,int b){
    if constexpr(std::is_same_v<C,Frozen>)return PackedSpline(c,s,a,b);
    else return Spline<T>(s,a,b,c.ns==2,c.R,c.taper);
}
template<class T,class R,class C> __global__ void encode(C c,Graph g,Coordinates pos,Tangent t,const R* p,
        const R* norm,Saved<T>* save,Source<T>* Z,R* stats){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Scratch<T>)];
    auto& h=reinterpret_cast<Scratch<T>*>(storage)[threadIdx.x/32];
    int a=g.sp[i];auto w=p+a*c.stride();norm+=a*2*D;
    double3 xi=pos.x?pos.x[i]:double3{};
    Local<T> x{};
    #pragma unroll 1
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        int j=g.dst[e];auto r=local_edge<C,T>(g,pos,t,xi,i,e,j);T s=r.dot(r);
        if(val(s)>=c.R*c.R)continue;
        int b=g.sp[j];auto f=basis(c,s,a,b);auto row=w+b*pair_size;
        auto y=r*T(1/c.R);
        #pragma unroll
        for(int k=0;k<8;k++)x.m[k]+=f.eval(row,k);
        #pragma unroll
        for(int k=0;k<4;k++)x.v[k]=x.v[k]+y*f.eval(row,8+k);
        x.Q=x.Q+sym(y,y)*f.eval(row,12);
    }
    #pragma unroll
    for(int k=0;k<8;k++){auto v=sum(x.m[k]);if(!l)h.x.m[k]=v;}
    #pragma unroll
    for(int k=0;k<4;k++){auto v=x.v[k].reduce();if(!l)h.x.v[k]=v;}
    auto Q=x.Q.reduce();if(!l)h.x.Q=Q.stf();
    __syncwarp();h.features(l);__syncwarp();
    if(stats){if(l<D)stats[i*D+l]=val(h.y[l]);return;}
    if(l<26)reinterpret_cast<T*>(&save[i].x)[l]=reinterpret_cast<T*>(&h.x)[l];
    if(l<D)h.y[l]=(h.y[l]-T(norm[l]))*T(norm[D+l]);
    __syncwarp();
    auto W=w+c.head();T u=T(W[D*H+l]);
    #pragma unroll
    for(int k=0;k<D;k++)u+=T(W[k*H+l])*h.y[k];
    save[i].pre[l]=u;T y=u*sigmoid(u);
    if constexpr(std::is_arithmetic_v<T>){
        T E=sum(T(.1)*T(W[(D+1)*H+l])*y);
        if(!l)g.E[i]=double(E)+W[(D+2)*H];
    }
    // Mode zero intentionally retains the oxygen packet as a deployment floor.
    if(c.packet(a)){
        auto A=p+c.packet_base(a);Source<T> out{};
        #pragma unroll
        for(int k=0;k<4;k++){
            T gamma=T(A[k*(H+1)+H])+sum(T(A[k*(H+1)+l])*y);
            if(!l){save[i].gamma[k]=gamma;out.z.p=out.z.p+h.x.v[k]*gamma;}
        }
        if(a==c.oxygen())out.z.q=T(A[4*(H+1)+H])+sum(T(A[4*(H+1)+l])*y);
        if(!l)Z[i]=out;
    }
}

template<class T,class R,class C> RD Vec<T> pull_edge(const C& c,Vec<T> x,int a,int b,
        const Local<T>& g,const R* w,R* dw,T& E){
    T s=x.dot(x);auto f=basis(c,s,a,b);auto y=x*T(1/c.R);
    auto q=g.Q.mv(y);
    if constexpr(!std::is_arithmetic_v<T>){
        #pragma unroll
        for(int k=0;k<8;k++)f.back(dw,k,g.m[k]);
        #pragma unroll
        for(int k=0;k<4;k++)f.back(dw,8+k,y.dot(g.v[k]));
        f.back(dw,12,y.dot(q));return {};
    }else{
        T ds{},dr;Vec<T> dy{};
        #pragma unroll
        for(int k=0;k<8;k++){f.eval(w,k,&dr);ds+=g.m[k]*dr;}
        #pragma unroll
        for(int k=0;k<4;k++){
            dy=dy+g.v[k]*f.eval(w,8+k,&dr);ds+=y.dot(g.v[k])*dr;
        }
        dy=dy+q*(T(2)*f.eval(w,12,&dr));ds+=y.dot(q)*dr;
        Guard h=guard(c.ns==2,a,b);
        if(s<h.b*h.b){T v=T(h.b)/sqrt(s),d=v-T(1);E+=T(.5*h.A)*d*d*d;ds+=T(-.75*h.A)*v*d*d/s;}
        return x*(T(2)*ds)+dy*T(1/c.R);
    }
}

template<class T,class R,class C> __global__ void finish(C c,Graph g,Coordinates pos,Tangent t,const R* p,R* dp,
        const R* norm,const Saved<T>* save,Vec<R>* records,const Hub<T>* hub,const Endpoint<T>* incoming,const R* wt){
    constexpr bool train=!std::is_arithmetic_v<T>;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Scratch<T>)];
    auto& h=reinterpret_cast<Scratch<T>*>(storage)[threadIdx.x/32];
    int a=g.sp[i],base=a*c.stride(),head=base+c.head();auto W=p+head;norm+=a*2*D;
    if(l<26)reinterpret_cast<T*>(&h.x)[l]=reinterpret_cast<const T*>(&save[i].x)[l];
    if(l<4)h.gamma[l]=c.mode&&c.packet(a)?save[i].gamma[l]:T(0);
    __syncwarp();
    T E{};Vec<T> F{},wx{},wy{},wz{};Field<T> lambda{};
    if(c.mode&&a==c.oxygen()){
        auto s=g.shell;
        for(int j=s.in[i]+l;j<s.in[i+1];j+=32){
            const auto& r=incoming[s.index[j]];
            lambda.p=lambda.p+r.adj.p;lambda.q+=r.adj.q;
            if constexpr(!train)F=F-r.g;
        }
        lambda={sum(lambda.q),lambda.p.reduce()};
    }
    if(c.mode&&a==c.hub()){
        if(c.mode==19)lambda.p=lambda.p+hub[i].center;
        if constexpr(!train)if(!l){F=F+hub[i].f;wx=hub[i].wx;wy=hub[i].wy;wz=hub[i].wz;}
    }
    T pre=save[i].pre[l],f=sigmoid(pre),y=pre*f,seed=T(.1);
    if constexpr(train){
        seed.d=R(.1*t.deps[9]);
        grad(dp,head+(D+1)*H+l,seed*y);
        if(!l)atomicAdd(dp+head+(D+2)*H,R(t.deps[9]));
    }
    T dy=seed*T(W[(D+1)*H+l]);
    if(c.mode&&c.packet(a)){
        int off=c.packet_base(a);
        #pragma unroll
        for(int k=0;k<5;k++)if(k<4||a==c.oxygen()){
            T d=k==4?lambda.q:h.x.v[k].dot(lambda.p);
            int j=off+k*(H+1);dy+=T(p[j+l])*d;
            if constexpr(train){grad(dp,j+l,d*y);if(!l)grad(dp,j+H,d);}
        }
    }
    T dh=dy*f*(T(1)+pre*(T(1)-f));h.dh[l]=dh;
    if constexpr(train){
        h.features(l);__syncwarp();
        if(l<D)h.y[l]=(h.y[l]-T(norm[l]))*T(norm[D+l]);
        __syncwarp();grad(dp,head+D*H+l,dh);
        #pragma unroll 4
        for(int k=0;k<D;k++)grad(dp,head+k*H+l,dh*h.y[k]);
    }
    __syncwarp();
    if(l<D){
        T v{};
        #pragma unroll 8
        for(int j=0;j<H;j++){
            if constexpr(std::is_same_v<C,Frozen>)v+=T(wt[(a*H+j)*D+l])*h.dh[j];
            else v+=T(W[l*H+j])*h.dh[j];
        }
        h.d[l]=v*T(norm[D+l]);
    }
    __syncwarp();h.reverse(l,lambda.p);__syncwarp();
    double3 xi=pos.x?pos.x[i]:double3{};
    #pragma unroll 1
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        int j=g.dst[e];auto x=local_edge<C,T>(g,pos,t,xi,i,e,j);Vec<T> r{};
        if(val(x.dot(x))<c.R*c.R){
            int b=g.sp[j],off=base+b*pair_size;
            r=pull_edge(c,x,a,b,h.g,p+off,train?dp+off:nullptr,E);
        }
        if constexpr(!train){records[e]=r;F=F+r;wx=wx-x*r.x;wy=wy-x*r.y;wz=wz-x*r.z;}
    }
    if constexpr(!train){
        E=sum(E);F=F.reduce();wx=wx.reduce();wy=wy.reduce();wz=wz.reduce();
        if(!l){g.E[i]+=E;g.F[i]={F.x,F.y,F.z};}
        if(l<9){auto v=l<3?wx:l<6?wy:wz;g.W[9*i+l]=l%3==0?v.x:l%3==1?v.y:v.z;}
    }
}
} // namespace relay
