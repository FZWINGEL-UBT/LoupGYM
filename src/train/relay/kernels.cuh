#pragma once
#include <vector>
#include "relay.cuh"
#include "three_hop.cuh"
namespace relay {
// One warp owns the complete neighbor row. Use a union list and test both
// physical radii independently: skin edges outside both must emit zero.
// Third hop modulates the last scalar (mode 3) or every moment (mode 4)
// by (1+theta_j). There is no charge constraint or new tensor channel.
template<class T,class R,bool back> __global__ void sender(Config c,Graph g,const R* p,Tangent t,T* theta,const T* adj,R* dp,Vec<R>* records){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    int a=g.sp[i],base=a*c.stride()+c.prepass();
    T u{};
    if constexpr(back){
        for(int e=g.off[i]+l;e<g.off[i+1];e+=32)u+=adj[g.rev[e]];
        u=sum(u);
    }
    Vec<T> F{},wx{},wy{},wz{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        auto x=edge<T>(g,i,e,t);T s=x.dot(x);
        if(val(s)>=c.R*c.R)continue;
        int b=g.sp[g.dst[e]];
        Spline<T> radial(s,a,b,c.ns==2,c.R,c.taper);
        if constexpr(!back)u+=radial.eval(p+base,b);
        else if constexpr(!std::is_arithmetic_v<T>)radial.back(dp+base,b,u);
        else {
            T d;radial.eval(p+base,b,&d);
            auto v=x*(T(2)*d*u);records[e]=records[e]+v;
            F=F+v;wx=wx-x*v.x;wy=wy-x*v.y;wz=wz-x*v.z;
        }
    }
    if constexpr(!back){u=sum(u);if(!l)theta[i]=u;}
    else if constexpr(std::is_arithmetic_v<T>){
        F=F.reduce();wx=wx.reduce();wy=wy.reduce();wz=wz.reduce();
        if(!l){
            auto& f=g.F[i];f.x+=F.x;f.y+=F.y;f.z+=F.z;auto w=g.W+9*i;
            w[0]+=wx.x;w[1]+=wx.y;w[2]+=wx.z;w[3]+=wy.x;w[4]+=wy.y;w[5]+=wy.z;w[6]+=wz.x;w[7]+=wz.y;w[8]+=wz.z;
        }
    }
}
template<class T,class R> __global__ void local_forward(Config c,Graph g,const R* p,Tangent t,Local<T>* X,Source<T>* Z,const T* theta){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    int a=g.sp[i];p+=a*c.stride();
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Local<T>)];
    auto& h=reinterpret_cast<Local<T>*>(storage)[threadIdx.x/32];
    for(int k=l;k<50;k+=32)reinterpret_cast<T*>(&h)[k]=T(0);
    __syncwarp();
    // Reduce one species block at a time instead of a dynamically indexed
    // 50-value array per lane. Rows above 32 are never silently truncated.
    for(int start=g.off[i];start<g.off[i+1];start+=32){
        int e=start+l,b=-1;T f[4]{},factor=T(1);Vec<T> y{};
        if(e<g.off[i+1]){
            auto x=edge<T>(g,i,e,t);T s=x.dot(x);
            if(val(s)<c.R*c.R){
                int j=g.dst[e];b=g.sp[j];auto slot=slots(c.ns==2,b);
                Spline<T> radial(s,a,b,c.ns==2,c.R,c.taper);y=x*T(1/c.R);
                #pragma unroll
                for(int k=0;k<4;k++)if(k<slot.nm)f[k]=radial.eval(p,slot.m+k);
                if(theta)factor+=theta[j];
            }
        }
        auto Q=sym(y,y).stf();
        for(int z=0;z<c.ns;z++){
            auto slot=slots(c.ns==2,z);
            #pragma unroll
            for(int k=0;k<4;k++)if(k<slot.nm){
                T w=z==b?f[k]:T(0);
                if(c.mode==4)w=w*factor;
                T v=sum(c.mode==3&&k==slot.nm-1?w*factor:w);
                if(!l)h.m[slot.m+k]+=v;
                if(k<slot.nv){auto q=(y*w).reduce();if(!l)h.v[slot.v+k]=h.v[slot.v+k]+q;}
                if(k<slot.nq){auto q=(Q*w).reduce();if(!l)h.Q[slot.q+k]=h.Q[slot.q+k]+q;}
            }
        }
    }
    __syncwarp();
    for(int k=l;k<50;k+=32)reinterpret_cast<T*>(X+i)[k]=reinterpret_cast<T*>(&h)[k];
    if(!l&&c.mode)Z[i]=encode(h,p+c.source());
}
template<bool packed,class T> RD Vec<T> load_edge(Graph g,int i,int e,Tangent t,const float4* data){
    if constexpr(packed)return displacement(data[e]);
    else return edge<T>(g,i,e,t);
}
template<bool field,class T,class C> RD Spline<T> radial(const C& c,T s,int a,int b){
    if constexpr(std::is_same_v<C,Frozen>)return Spline<T>(s,a,b,c.ns==2,field?c.field:c.local);
    else return Spline<T>(s,a,b,c.ns==2,field?c.L:c.R,c.taper);
}
template<class T,class R,int mode=0,class C> __global__ void field_forward(C c,Graph g,const R* p,Tangent t,const Source<T>* Z,Field<T>* M,const float4* data){
    constexpr bool fast=std::is_same_v<C,Frozen>;
    // Both polar modes evaluate the same field but have different species strides.
    if constexpr(fast)c.mode=mode;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    int a=g.sp[i];p+=a*c.stride()+120;
    Field<T> h{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){
        Vec<T> x=load_edge<fast,T>(g,i,e,t,data);T s=x.dot(x);
        if(val(s)>=c.L*c.L)continue;
        int j=g.dst[e],b=g.sp[j];auto z=Z[j].z;
        auto r=radial<true>(c,s,a,b);
        int k=b*5;h.q+=r.eval(p,k)*z.q;
        if(c.mode>=2){
            T dot=x.dot(z.p);
            h.q+=r.eval(p,k+1)*dot;
            h.p=h.p+z.p*r.eval(p,k+2)+x*(r.eval(p,k+3)*dot+r.eval(p,k+4)*z.q);
        }
    }
    h={sum(h.q),h.p.reduce()};if(!l)M[i]=h;
}
// Unique slots for the full upper triangle including the diagonal.
RD int tri(int i,int j,int n){int a=min(i,j);return a*n-a*(a+1)/2+max(i,j);}
template<class T> struct Site {
    Local<T> x;
    Field<T> m;
    T y[64],d[64],dh[32];
    RD Vec<T> v(int k)const{return k==6?m.p:x.v[k];}
    RD void features(int l){
        if(l<8)y[l]=x.m[l];
        if(l==8)y[8]=m.q;
        if(l<28){
            int i=0,j=l;
            #pragma unroll
            for(int k=7;k>1;k--)if(j>=k){j-=k;++i;}else break;
            y[9+l]=v(i).dot(v(i+j));
        }
        if(l<10){int i=l<4?0:l<7?1:l<9?2:3;int j=l-i*4+i*(i+1)/2;y[37+l]=x.Q[i].dot(x.Q[j]);}
        if(l<4){
            auto Q=x.Q[l];int k=47+4*l;
            y[k]=v(l).dot(Q.mv(v(l+1)));y[k+1]=m.p.dot(Q.mv(v(l)));
            y[k+2]=m.p.dot(Q.mv(m.p));y[k+3]=Q.dot(Q.square());
        }
        if(l==4)y[63]=v(0).dot(x.Q[3].mv(v(5)));
    }
    RD void back(int l,Local<T>& G,Field<T>& beta)const{
        if(l<8)G.m[l]=d[l];
        if(l==8)beta.q=d[8];
        if(l<7){
            Vec<T> a=v(l)*d[9+tri(l,l,7)];
            #pragma unroll
            for(int j=0;j<7;j++)a=a+v(j)*d[9+tri(l,j,7)];
            if(l<4)a=a+x.Q[l].mv(v(l+1)*d[47+4*l]+m.p*d[48+4*l]);
            if(l>0 && l<=4)a=a+x.Q[l-1].mv(v(l-1))*d[47+4*(l-1)];
            if(l==0)a=a+x.Q[3].mv(v(5))*d[63];
            if(l==5)a=a+x.Q[3].mv(v(0))*d[63];
            if(l==6){
                #pragma unroll
                for(int k=0;k<4;k++)a=a+x.Q[k].mv(v(k)*d[48+4*k]+m.p*(T(2)*d[49+4*k]));
                beta.p=a;
            }else G.v[l]=a;
        }
        if(l>=8 && l<12){
            int k=l-8,r=47+4*k;
            auto a=x.Q[k]*d[37+tri(k,k,4)];
            #pragma unroll
            for(int j=0;j<4;j++)a=a+x.Q[j]*d[37+tri(k,j,4)];
            a=a+sym(v(k),v(k+1))*d[r]+sym(m.p,v(k))*d[r+1]+sym(m.p,m.p)*d[r+2]+x.Q[k].square()*(T(3)*d[r+3]);
            if(k==3)a=a+sym(v(0),v(5))*d[63];
            G.Q[k]=a.stf();
        }
    }
};
// One lane per hidden unit. Store W feature-major so both forward and
// gradient stores coalesce. The transpose contraction uses the same W.
template<class T,class R,int width=0> __global__ void site(Config c,Graph g,const R* p,R* gradp,const R* norm,Tangent t,
        const Local<T>* X,const Field<T>* M,Local<T>* G,Field<T>* beta,R* stats,const R* transpose){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Site<T>)];
    auto& h=reinterpret_cast<Site<T>*>(storage)[threadIdx.x/32];
    int z=g.sp[i],base=z*c.stride()+c.head(),H=width?width:c.hidden;
    auto W=p+base;auto b=W+64*H;auto u=b+H;
    norm+=z*128;
    for(int k=l;k<50;k+=32)reinterpret_cast<T*>(&h.x)[k]=reinterpret_cast<const T*>(X+i)[k];
    if(l==0)h.m=c.mode?M[i]:Field<T>{};
    __syncwarp();h.features(l);__syncwarp();
    if(!width&&stats){
        for(int k=l;k<64;k+=32)stats[i*64+k]=val(h.y[k]);
        return;
    }
    for(int k=l;k<64;k+=32)h.y[k]=(h.y[k]-T(norm[k]))*T(norm[k+64]);
    __syncwarp();
    T E{};
    if(l<H){
        T q=T(b[l]);
        #pragma unroll 8
        for(int k=0;k<64;k++)q+=T(W[k*H+l])*h.y[k];
        T f=sigmoid(q),s=q*f,a=T(.1)*T(u[l]);E=a*s;
        T seed=T(.1);
        if constexpr(!std::is_arithmetic_v<T>)seed.d=R(.1*t.deps[9]);
        h.dh[l]=seed*T(u[l])*f*(T(1)+q*(T(1)-f));
        if constexpr(!std::is_arithmetic_v<T>){
            grad(gradp,base+65*H+l,seed*s);grad(gradp,base+64*H+l,h.dh[l]);
            #pragma unroll 4
            for(int k=0;k<64;k++)grad(gradp,base+k*H+l,h.dh[l]*h.y[k]);
        }
    }
    if constexpr(std::is_arithmetic_v<T>){E=sum(E);if(!l)g.E[i]=double(E)+u[H];}
    else if(!l)atomicAdd(gradp+base+66*H,R(t.deps[9]));
    __syncwarp();
    for(int k=l;k<64;k+=32){
        T d{};
        if(width||transpose){
            auto wt=transpose+64*H*z;
            #pragma unroll 8
            for(int j=0;j<H;j++)d+=T(wt[j*64+k])*h.dh[j];
        }else{
            #pragma unroll 8
            for(int j=0;j<H;j++)d+=T(W[k*H+j])*h.dh[j];
        }
        h.d[k]=d*T(norm[64+k]);
    }
    __syncwarp();h.back(l,G[i],beta[i]);
}
// Transposed derivative belongs to the reverse image. The force collector
// differences the two records; the global virial therefore needs only h*x^T.
template<class Params,class T,class R> RD Vec<T> reverse_field(Params c,Vec<T> x,int a,int b,Field<T> z,Field<T> beta,
        const R* p,R* dp,Field<T>& lambda){
    T s=x.dot(x),t=x.dot(z.p),w=x.dot(beta.p),v=beta.p.dot(z.p);
    auto r=radial<true>(c,s,b,a);
    int k=b*c.stride()+120+a*75;
    T da,db{},dc{},dd{},de{},B{},C{},D{},E{};
    T A=r.eval(p+k,0,&da);
    if(c.mode>=2){B=r.eval(p+k,1,&db);C=r.eval(p+k,2,&dc);D=r.eval(p+k,3,&dd);E=r.eval(p+k,4,&de);}
    lambda.q+=A*beta.q+E*w;
    lambda.p=lambda.p+beta.p*C+x*(D*w+B*beta.q);
    if constexpr(!std::is_arithmetic_v<T>){
        r.back(dp+k,0,beta.q*z.q);
        if(c.mode>=2){r.back(dp+k,1,beta.q*t);r.back(dp+k,2,v);r.back(dp+k,3,w*t);r.back(dp+k,4,w*z.q);}
        return {};
    }else{
        T a2=T(2)*(beta.q*(da*z.q+db*t)+dc*v+w*(dd*t+de*z.q));
        return -(x*a2+z.p*(B*beta.q+D*w)+beta.p*(D*t+E*z.q));
    }
}
template<class C,class T,class R> RD Vec<T> reverse_local(C c,Vec<T> x,int a,int b,const Local<T>& G,const R* p,R* dp,T& energy,T theta,T* adj){
    T s=x.dot(x); Slots u=slots(c.ns==2,b);
    auto r=radial<false>(c,s,a,b);
    Vec<T> y=x*T(1/c.R),dy{}; T ds{};
    #pragma unroll
    for(int k=0;k<4;k++)if(k<u.nm){
        int m=u.m+k;T f=G.m[m];Vec<T> d{};
        if(c.mode==3&&k==u.nm-1){*adj=f*r.eval(p,m);f=f*(T(1)+theta);}
        if(k<u.nv){d=G.v[u.v+k];f+=y.dot(d);}
        if(k<u.nq){auto q=G.Q[u.q+k].mv(y);f+=y.dot(q);d=d+q*T(2);}
        if(c.mode==4){
            *adj+=f*r.eval(p,m);
            f=f*(T(1)+theta);d=d*(T(1)+theta);
        }
        if constexpr(std::is_arithmetic_v<T>){T dr;dy=dy+d*r.eval(p,m,&dr);ds+=f*dr;}
        else r.back(dp,m,f);
    }
    if constexpr(std::is_arithmetic_v<T>){
        Guard h=guard(c.ns==2,a,b);
        if(s<h.b*h.b){T q=T(h.b)/sqrt(s),d=q-T(1);energy+=T(.5*h.A)*d*d*d;ds+=T(-.75*h.A)*q*d*d/s;}
    }
    return x*(T(2)*ds)+dy*T(1/c.R);
}
template<class T,class R,int mode=0,class C> __global__ void reverse(C c,Graph g,const R* p,R* dp,Tangent t,const Local<T>* X,
        const Source<T>* Z,const Field<T>* beta,const Local<T>* G,Vec<R>* records,const T* theta,T* adj,const float4* data){
    constexpr bool fast=std::is_same_v<C,Frozen>;
    if constexpr(fast)c.mode=mode;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    __shared__ __align__(16) unsigned char storage[threads/32*sizeof(Local<T>)];
    auto& h=reinterpret_cast<Local<T>*>(storage)[threadIdx.x/32];
    for(int k=l;k<50;k+=32)reinterpret_cast<T*>(&h)[k]=reinterpret_cast<const T*>(G+i)[k];
    int a=g.sp[i],base=a*c.stride(),first=g.off[i]+l,last=g.off[i+1];
    Vec<T> held{};
    __syncwarp();
    if(c.mode){
        Field<T> lambda{};
        for(int e=first;e<last;e+=32){
            auto x=load_edge<fast,T>(g,i,e,t,data);int j=g.dst[e];Vec<T> r{};
            if(val(x.dot(x))<c.L*c.L)r=reverse_field(c,-x,a,g.sp[j],Z[i].z,beta[j],p,dp,lambda);
            if constexpr(std::is_arithmetic_v<T>){if(e==first)held=r;else records[e]=r;}
        }
        lambda={sum(lambda.q),lambda.p.reduce()};
        if(!l)pull(h,X+i,Z[i],lambda,p+base+c.source(),dp?dp+base+c.source():nullptr);
        __syncwarp();
    }
    T E{};Vec<T> F{},wx{},wy{},wz{};
    for(int e=first;e<last;e+=32){
        auto x=load_edge<fast,T>(g,i,e,t,data);Vec<T> r{};
        T da{};
        T* out=fast?&da:(adj?adj+e:nullptr);
        if(!fast&&out)*out=T(0);
        if(val(x.dot(x))<c.R*c.R){
            int j=g.dst[e];
            r=reverse_local(c,x,a,g.sp[j],h,p+base,dp?dp+base:nullptr,E,theta?theta[j]:T(0),out);
        }
        if constexpr(mode==3)adj[e]=da;
        if constexpr(std::is_arithmetic_v<T>){
            if(c.mode)r=r+(e==first?held:records[e]);
            records[e]=r;
            if constexpr(mode!=3){F=F+r;wx=wx-x*r.x;wy=wy-x*r.y;wz=wz-x*r.z;}
        }
    }
    if constexpr(mode==3){
        E=sum(E);if(!l)g.E[i]+=E;
    }else if constexpr(std::is_arithmetic_v<T>){
        E=sum(E);F=F.reduce();wx=wx.reduce();wy=wy.reduce();wz=wz.reduce();
        if(!l){
            g.E[i]+=E;g.F[i]={F.x,F.y,F.z};auto w=g.W+9*i;
            w[0]=wx.x;w[1]=wx.y;w[2]=wx.z;w[3]=wy.x;w[4]=wy.y;w[5]=wy.z;w[6]=wz.x;w[7]=wz.y;w[8]=wz.z;
        }
    }
}
template<class R> __global__ void collect(Graph g,const Vec<R>* records){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=g.n)return;
    Vec<R> f{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32)f=f+records[g.rev[e]];
    f=f.reduce();
    if(!l){auto u=g.F[i];g.F[i]={u.x-f.x,u.y-f.y,u.z-f.z};}
}
template<class T> struct Buffer {
    T* p=nullptr;size_t cap=0;
    explicit Buffer(size_t n=0){reserve(n);}
    Buffer(const Buffer&)=delete;
    ~Buffer(){if(p)cudaFree(p);}
    void reserve(size_t n){if(n>cap){if(p)ck(cudaFree(p));p=nullptr;ck(cudaMalloc(&p,n*sizeof(T)));cap=n;}}
    void upload(const T* q,size_t n){reserve(n);ck(cudaMemcpy(p,q,n*sizeof(T),cudaMemcpyHostToDevice));}
    void read(T* q,size_t n)const{ck(cudaMemcpy(q,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
template<class T,class R> struct Engine {
    Config c;const R *p,*norm;
    Buffer<Local<T>> X,G;Buffer<Source<T>> Z;Buffer<Field<T>> M,beta;Buffer<Vec<R>> records;
    Buffer<T> theta,adj;
    Buffer<R> transpose;
    Buffer<float4> packed;
    bool optimized=false;
    Frozen frozen{};
    // The dynamic optimizer and gradient probes never cache changing weights.
    void freeze(const std::vector<float>& weights,bool optimize=true){
        optimized=optimize&&(c.mode==2||c.mode==3)&&std::is_same_v<T,float>&&std::is_same_v<R,float>;
        if(optimized){
            frozen={c,Domain::make(c.R,c.taper),Domain::make(c.L,c.taper)};
            packed.reserve(records.cap);
        }
        int H=c.hidden;
        std::vector<R> wt(64*H*c.ns);
        for(int z=0;z<c.ns;z++)for(int k=0;k<64;k++)for(int j=0;j<H;j++)
            wt[(z*H+j)*64+k]=weights[z*c.stride()+c.head()+k*H+j];
        transpose.upload(wt.data(),wt.size());
    }
    Engine(Config cfg,const R* params,const R* stats):c(cfg),p(params),norm(stats){}
    void reserve(int n,int edges){
        X.reserve(n);G.reserve(n);beta.reserve(n);
        if(c.mode){Z.reserve(n);M.reserve(n);}
        if(c.mode>=3){theta.reserve(n);adj.reserve(edges);}
        if(optimized)packed.reserve(edges);
        if constexpr(std::is_arithmetic_v<T>)records.reserve(edges);
    }
    template<int H> void head(Graph g,int grid){
        site<float,float,H><<<grid,threads>>>(c,g,p,nullptr,norm,{},X.p,M.p,G.p,beta.p,nullptr,transpose.p);
    }
    template<bool water,int mode> void run_frozen(Graph g,int grid,Coordinates pos){
        if constexpr(mode==3)prepare_sender<water><<<grid,threads>>>(frozen,g,p,theta.p,packed.p,pos);
        moments<water,mode==3><<<grid,threads>>>(frozen,g,p,packed.p,theta.p,X.p,Z.p,pos);
        field_forward<float,float,mode><<<grid,threads>>>(frozen,g,p,{},Z.p,M.p,packed.p);
        if(c.hidden==32)head<32>(g,grid);else head<16>(g,grid);
        reverse<float,float,mode><<<grid,threads>>>(frozen,g,p,nullptr,{},X.p,Z.p,beta.p,G.p,records.p,theta.p,adj.p,packed.p);
        if constexpr(mode==3)finish_sender<<<grid,threads>>>(g,packed.p,adj.p,records.p);
        collect<<<grid,threads>>>(g,records.p);
        ck(cudaGetLastError());
    }
    void run(Graph g,Tangent t={},R* dp=nullptr,R* stats=nullptr,Coordinates pos={}){
        int grid=(g.n+threads/32-1)/(threads/32);
        if constexpr(std::is_same_v<T,float>&&std::is_same_v<R,float>){
            if(optimized&&!stats){
                if(c.mode==2)return c.ns==2?run_frozen<true,2>(g,grid,pos):run_frozen<false,2>(g,grid,pos);
                return c.ns==2?run_frozen<true,3>(g,grid,pos):run_frozen<false,3>(g,grid,pos);
            }
        }
        if(c.mode>=3)sender<T,R,false><<<grid,threads>>>(c,g,p,t,theta.p,adj.p,dp,records.p);
        local_forward<T><<<grid,threads>>>(c,g,p,t,X.p,Z.p,theta.p);
        if(c.mode)field_forward<T><<<grid,threads>>>(c,g,p,t,Z.p,M.p,nullptr);
        site<T><<<grid,threads>>>(c,g,p,dp,norm,t,X.p,M.p,G.p,beta.p,stats,transpose.p);
        if(!stats){
            reverse<T><<<grid,threads>>>(c,g,p,dp,t,X.p,Z.p,beta.p,G.p,records.p,theta.p,adj.p,nullptr);
            if(c.mode>=3)sender<T,R,true><<<grid,threads>>>(c,g,p,t,theta.p,adj.p,dp,records.p);
            if constexpr(std::is_arithmetic_v<T>)collect<<<grid,threads>>>(g,records.p);
        }
        ck(cudaGetLastError());
    }
};
} // namespace relay
