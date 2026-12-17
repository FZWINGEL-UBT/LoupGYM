#pragma once
// Loup-Information.md (17 Dec 2026), §2. g.off displacement = sender - receiver,
// so the arm query y is h-x. No molecular IDs, sorting, or coordination cap.
namespace relay {
template<class T> struct Gate { T w,d; }; // derivative with respect to r^2
template<class T> RD Gate<T> rise(T s,double lo,double hi){
    if(val(s)<=lo*lo)return {};
    if(val(s)>=hi*hi)return {T(1),T(0)};
    T inv=T(1/(hi*hi-lo*lo)),t=(s-T(lo*lo))*inv;
    return {Spline<T>::switch5(t),inv*Spline<T>::dswitch5(t)};
}
template<class T> RD Gate<T> fall(T s,double lo,double hi){
    if(val(s)<=lo*lo)return {T(1),T(0)};
    if(val(s)>=hi*hi)return {};
    T inv=T(1/(hi*hi-lo*lo)),t=(T(hi*hi)-s)*inv;
    return {Spline<T>::switch5(t),-inv*Spline<T>::dswitch5(t)};
}
template<class T> RD Gate<T> covalent(T s){
    return val(s)<.81*.81?rise(s,.65,.81):fall(s,1.10,1.32);
}
template<class T> RD Vec<T> short_x(Graph g,int i,int e,Tangent t,const float4* data){
    if constexpr(std::is_same_v<T,float>)if(data)return displacement(data[e]);
    return edge<T>(g,i,e,t);
}
// Plane experiment only. C=sum_{a<b} wa wb (ha-hb)(ha-hb)^T, including
// over-coordination. The symmetric pair energy needs just the receiving VJP
// times two because both directed O-O incidences always exist.
template<class T> __global__ void plane_axis(Graph g,Tangent t,const float4* data,Mat<T>* C){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(id>=g.shell.n)return;
    int i=g.shell.hubs[id]; T W{}; Vec<T> H{}; Mat<T> M{};
    for(int e=g.off[i]+l;e<g.off[i+1];e+=32)if(g.sp[g.dst[e]]==1){
        auto h=short_x<T>(g,i,e,t,data);auto w=covalent(h.dot(h)).w;
        W+=w;H=H+h*w;M=M+sym(h,h)*w;
    }
    W=sum(W);H=H.reduce();M=M.reduce();if(!l)C[i]=M*W+sym(H,H)*T(-1);
}
template<class T> struct ProbeEdge { Vec<T> x,p;T q,ap,aq,w,d;bool hydrogen; };
template<class T> RD ProbeEdge<T> packet(Config c,Graph g,Coordinates pos,Tangent t,const Source<T>* Z,int i,int e){
    auto s=g.shell; int j=s.dst[e];Vec<T> x;
    if constexpr(std::is_same_v<T,float>){
        if(pos.x){auto a=pos.x[i],b=pos.x[j],d=pos.shifts[s.image[e]];
            x={float(b.x-a.x+d.x),float(b.y-a.y+d.y),float(b.z-a.z+d.z)};}
        else x=edge<T>(g,i,s.ref[e],t);
    }else x=edge<T>(g,i,s.ref[e],t);
    T r=x.dot(x);bool h=g.sp[j]==1;
    auto win=h?(val(r)<1.68*1.68?rise(r,1.32,1.68):fall(r,3.05,3.60)):
        (val(r)<2.18*2.18?rise(r,1.6,2.18):fall(r,c.L-.55,c.L));
    auto z=Z[j].z;T ap=smooth_scale(z.p.dot(z.p)),aq=smooth_scale(z.q*z.q);
    return {x,z.p*ap,z.q*aq,ap,aq,win.w,win.d,h};
}
template<class T> struct Sums {
    T W,s,u,su,uu,ss;Vec<T> H,Hu;
    RD void add(T w,T r,T v,Vec<T> h){
        W+=w;s+=w*r;u+=w*v;su+=w*r*v;uu+=w*v*v;ss+=w*r*r;H=H+h*w;Hu=Hu+h*(w*v);
    }
};
// One warp owns the O receiver. Scan short-edge ballots in linear order.
// First two scalar fields and the first warp of outer packets stay live
// through the pull; wider rows use the very same expression by re-evaluation.
template<class T,class R> __global__ void probe(Config c,Graph g,Coordinates pos,Tangent t,const R* params,R* dp,
        const Source<T>* Z,Hub<T>* hub,Endpoint<T>* records,const float4* data,Vec<R>* arm,const Mat<T>* C){
    constexpr bool primal=std::is_arithmetic_v<T>;
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    auto csr=g.shell;if(id>=csr.n)return;
    int i=csr.hubs[id],first=csr.row[i]+l,last=csr.row[i+1],base=c.stride()+120;
    bool odd=c.mode!=32,charge=c.mode==31;
    T adj=T(1);if constexpr(!primal)adj.d=R(t.deps[9]);
    T cp=charge?T(0):T(.4)+T(.25)*T(params[base+11]);
    T eta=T(.25)+T(.25)*T(params[base+12]),ch=T(.4)+T(.25)*T(params[base+13]);
    T inv=T(1./(4.8*4.8)),cache0{},cache1{};
    ProbeEdge<T> reg{};if(first<last)reg=packet(c,g,pos,t,Z,i,first);
    Vec<T> P{};T axis{};Mat<T> other{},M{};
    for(int e=first;e<last;e+=32){
        auto a=e==first?reg:packet(c,g,pos,t,Z,i,e);
        if(!a.hydrogen){
            P=P+a.p*a.w;
            if(C){
                T v=T(25.81)/(T(9)+a.x.dot(a.x));
                other=other+C[csr.dst[e]]*(a.w*v*v*v*v*v);
            }
        }
    }
    P=P.reduce();if(C){other=other.reduce();axis=other.dot(C[i])*T(.5);}
    Sums<T> z{},b{}; Vec<T> bp{},F{},wx{},wy{},wz{};
    T baxis{},energy{},gcp{},geta{},gch{};Mat<T> cbar{};
    #pragma unroll 1
    for(int phase=0;phase<2;phase++){
        int na=0;
        for(int start=g.off[i];start<g.off[i+1];start+=32){
            int k=start+l;bool ok=k<g.off[i+1]&&g.sp[g.dst[k]]==1;
            if(ok){auto h=short_x<T>(g,i,k,t,data);T r=h.dot(h);ok=val(r)>.65*.65&&val(r)<1.32*1.32;}
            unsigned bits=__ballot_sync(0xffffffff,ok);
            while(bits){
                int ae=start+__ffs(bits)-1;bits&=bits-1;
                auto h=short_x<T>(g,i,ae,t,data);T r=h.dot(h),s=r-T(.94);auto gate=covalent(r);T w=gate.w;
                T u{};
                if(!phase||na>=2){
                    for(int e=first;e<last;e+=32){
                        auto a=e==first?reg:packet(c,g,pos,t,Z,i,e);auto y=h-a.x;T v=T(1)-inv*y.dot(y);
                        if(val(v)>0)u+=a.w*(a.hydrogen?eta:T(1))*(a.q+(a.hydrogen?ch:cp)*a.p.dot(y))*v*v*v;
                    }
                    u=sum(u);
                }else u=na?cache1:cache0;
                if(!phase){
                    if(!na)cache0=u;else if(na==1)cache1=u;
                    z.add(w,s,u,h);
                    if constexpr(primal)if(C)M=M+sym(h,h)*w;
                    na++;continue;
                }
                T du=w*(b.u+b.su*s+T(2)*u*b.uu+b.Hu.dot(h));
                if constexpr(primal){
                    if(!l){
                        T dw=b.W+b.s*s+b.u*u+b.su*s*u+b.uu*u*u+b.ss*s*s+b.H.dot(h)+b.Hu.dot(h)*u;
                        T ds=w*(b.s+b.su*u+T(2)*b.ss*s);
                        auto dh=(b.H+b.Hu*u)*w;
                        if(C){
                            auto v=h*z.W-z.H;
                            // Use the raw moment, so vanishing weights require no division.
                            dh=dh+cbar.mv(v)*(T(2)*w);
                            dw+=cbar.dot(M)+h.dot(cbar.mv(h*z.W-z.H*T(2)));
                        }
                        arm[ae]=dh+h*(T(2)*(ds+gate.d*dw));
                    }
                }
                Vec<T> dy{};
                for(int e=first;e<last;e+=32){
                    auto a=e==first?reg:packet(c,g,pos,t,Z,i,e);auto y=h-a.x;T v=T(1)-inv*y.dot(y);
                    T c0=a.hydrogen?ch:cp,coef=a.hydrogen?eta:T(1);
                    T dq{},dw{};Vec<T> dv{},dx{};
                    if(val(v)>0){
                        T py=a.p.dot(y),gq=a.q+c0*py,wt=du*coef*a.w;
                        dq=wt*v*v*v;dv=y*(dq*c0);
                        if constexpr(!primal){
                            if(a.hydrogen){gch+=dq*py;geta+=du*a.w*v*v*v*gq;}else gcp+=dq*py;
                        }else{
                            auto dr=a.p*(dq*c0)-y*(T(6)*inv*wt*v*v*gq);
                            dy=dy+dr;dx=-dr;dw=du*coef*gq*v*v*v;
                        }
                    }
                    if(!na&&!a.hydrogen){
                        dv=dv+bp*a.w;
                        if constexpr(primal){
                            dw+=bp.dot(a.p);
                            if(C){
                                T invd=T(1)/(T(9)+a.x.dot(a.x)),v=T(25.81)*invd;
                                T da=baxis*T(.5)*C[i].dot(C[csr.dst[e]])*v*v*v*v*v;
                                dw+=da;dx=dx-a.x*(T(10)*da*a.w*invd);
                            }
                        }
                    }
                    auto& rec=records[e];rec.adj.q+=dq*a.aq*(T(1)-a.q*a.q);
                    rec.adj.p=rec.adj.p+(dv-a.p*dv.dot(a.p))*a.ap;
                    if constexpr(primal){
                        dx=dx+a.x*(T(2)*a.d*dw);rec.g=rec.g+dx;
                        F=F+dx;wx=wx-a.x*dx.x;wy=wy-a.x*dx.y;wz=wz-a.x*dx.z;
                    }
                }
                if constexpr(primal){dy=dy.reduce();if(!l)arm[ae]=arm[ae]+dy;}
                na++;
            }
        }
        if(phase)break;
        if(!na)return;
        T hp=z.H.dot(P),hup=z.Hu.dot(P);
        // Matched common-only control replaces the three odd coordinates by
        // local stretch, stretch variance and common polar power (same width).
        T I[11]={z.u,z.u*z.u,z.s*z.u,hp*z.u,hp,z.s*z.s,z.H.dot(z.H),
            odd?z.W*z.su-z.s*z.u:z.s,odd?z.W*hup-hp*z.u:z.W*z.ss-z.s*z.s,
            odd?z.W*z.uu-z.u*z.u:z.W*P.dot(P),axis};
        T k[11];
        #pragma unroll
        for(int j=0;j<11;j++){
            T scale=j==7?T(.16):j==8?T(.035):j==9?T(.03):j==10?T(.002):T(.02);
            T raw=T(params[base+j]),v=scale*raw;
            // Smooth positive overlap strength; no dimer labels enter the fit.
            if(j==10){
                T h=smooth_scale(raw*raw);
                v=scale*(T(1)/h+raw);scale=scale*(T(1)+raw*h);
            }
            k[j]=v*adj;energy+=v*I[j];
            if constexpr(!primal)if(!l)grad(dp,base+j,adj*scale*I[j]);
        }
        b.u=k[0]+T(2)*k[1]*z.u+k[2]*z.s+k[3]*hp;
        b.s=k[2]*z.u+T(2)*k[5]*z.s;
        T bhp=k[3]*z.u+k[4];
        if(odd){
            b.W=k[7]*z.su+k[8]*hup+k[9]*z.uu;
            b.su=k[7]*z.W;b.s+=-k[7]*z.u;
            b.u+=-k[7]*z.s-k[8]*hp-T(2)*k[9]*z.u;
            b.Hu=P*(k[8]*z.W);bp=z.Hu*(k[8]*z.W);bhp+=-k[8]*z.u;
            b.uu=k[9]*z.W;
        }else{
            b.s+=k[7]-T(2)*k[8]*z.s;b.ss=k[8]*z.W;
            b.W=k[8]*z.ss+k[9]*P.dot(P);bp=P*(T(2)*k[9]*z.W);
        }
        b.H=z.H*(T(2)*k[6])+P*bhp;bp=bp+z.H*bhp;
        baxis=k[10];cbar=other*baxis;
    }
    if constexpr(primal){
        F=F.reduce();wx=wx.reduce();wy=wy.reduce();wz=wz.reduce();
        if(!l){g.E[i]+=double(energy);auto& o=hub[i];o.f=o.f+F;o.wx=o.wx+wx;o.wy=o.wy+wy;o.wz=o.wz+wz;}
    }else{
        gcp=sum(gcp);geta=sum(geta);gch=sum(gch);
        if(!l){if(!charge)grad(dp,base+11,gcp*T(.25));grad(dp,base+12,geta*T(.25));grad(dp,base+13,gch*T(.25));}
    }
}
} // namespace relay
