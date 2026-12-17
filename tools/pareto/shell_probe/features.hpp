#pragma once
// Directed x points from hub to sender (opposite to Loup-T's vec). Equations
// and ordering: 17 Dec user proposal §§2,4,6,8 and shell_response.cuh §1.
#include "loupt_host.hpp"
#include "shell_response.cuh"
#include <array>
#include <stdexcept>

namespace probe {
using Vec = loup_shell::V<double>;
using loupt::Frame;
using std::vector;
constexpr int gates=5, width=20, bank=gates*width;
struct Layout {
    bool water;
    int hub, ns, extra, shell, cols;
    explicit Layout(bool w): water(w),hub(w?8:22),ns(w?2:3),extra(1+width*ns),
                            shell(extra+bank),cols(shell+3*bank) {}
    int sp(int z) const { return water ? (z==8?0:1) : (z==38?0:z==22?1:2); }
};
// A column stores total energy, all 3N negative gradients, then 9 unnormalized
// affine derivatives. Every contribution includes the actual lattice image.
struct Column {
    double *d;
    int n;
    void add(int i,int j,Vec x,Vec g) const {
        double a[]={g.x,g.y,g.z};
        for (int k=0;k<3;++k) {
            d[1+3*i+k]+=a[k]; d[1+3*j+k]-=a[k];
            double *v=d+1+3*n+3*k;
            v[0]+=a[k]*x.x; v[1]+=a[k]*x.y; v[2]+=a[k]*x.z;
        }
    }
};
struct Table {
    int n, rows;
    vector<double> data;
    Table(int n,int cols):n(n),rows(3*n+10),data(size_t(rows)*cols) {}
    Column operator[](int c) { return {data.data()+size_t(rows)*c,n}; }
};
struct Weight { double f=0, d=0; }; // derivative wrt s=r²
inline Weight operator*(Weight a,Weight b){return {a.f*b.f,a.d*b.f+a.f*b.d};}
inline Weight smooth(double s,double lo,double hi){
    const double fac=1/(hi*hi-lo*lo),z=(s-lo*lo)*fac;
    if(z<=0) return {};
    if(z>=1) return {1,0};
    return {z*z*z*(10+z*(-15+6*z)),30*z*z*(1-z)*(1-z)*fac};
}
// Same species ordering and inner intervals as relay/relay.cuh::guard.
inline Weight guard(const Layout& l,int i,int j,double s){
    int a=std::min(i,j),b=std::max(i,j);
    if(l.water) return b==0?smooth(s,1.6,2.18):a==0?smooth(s,.65,.81):smooth(s,1.,1.24);
    if(b==2) return a==0?smooth(s,1.45,1.77):a==1?smooth(s,1.15,1.42):smooth(s,1.4,1.55);
    return a==b?smooth(s,2,2.52):smooth(s,1.9,2.36);
}
struct Edge {
    int j;
    Vec x;
    double s;
    Weight inner;
    Weight window(double rc,double width) const {
        Weight t=smooth(s,rc-width,rc);
        return inner*Weight{1-t.f,-t.d};
    }
};
struct Bond { Edge e; Weight a,b,c; };
struct Packet {
    Vec p{};
    double q=0,r=0;
    vector<Bond> bonds;
    // Primary covalent/oxide packet: p=sum w*x/r0, q=sum w*(s/r0²-1).
    void add(const Edge& e,double r0,Weight w){
        const double t=e.s/(r0*r0)-1;
        Weight a=w*Weight{1/r0,0},b=w*Weight{t,1/(r0*r0)},c=b*Weight{t,1/(r0*r0)};
        p=p+e.x*a.f; q+=b.f; r+=c.f;
        bonds.push_back({e,a,b,c});
    }
    void reverse(Column out,int i,Vec gp,double gq,double gr=0) const {
        for(const auto& z:bonds){
            double ds=dot(gp,z.e.x)*z.a.d+gq*z.b.d+gr*z.c.d;
            out.add(i,z.e.j,z.e.x,gp*z.a.f+z.e.x*(2*ds));
        }
    }
};
struct Hub {
    int i;
    const Packet &p;
    const vector<Edge>& edges;
    double g[gates];
    Hub(int atom,const Packet& packet,const vector<Edge>& row):i(atom),p(packet),edges(row),
        g{1,p.q,dot(p.p,p.p),p.r,0}{
        for(auto& e:edges) g[4]+=e.window(3.5,.65).f*(e.s/9.-1);
    }
    void reverse(Column out,int k,double val) const {
        if(k==0) return;
        if(k==4){
            for(const auto& e:edges){
                Weight w=e.window(3.5,.65);
                out.add(i,e.j,e.x,e.x*(2*val*(w.d*(e.s/9.-1)+w.f/9.)));
            }
        }else p.reverse(out,i,p.p*(k==2?2*val:0),k==1?val:0,k==3?val:0);
    }
};
// Independent 20-column one-hop controls: five species-weighted radial
// moments and their squares, plus ten Gram entries of four vector moments.
struct Mode { const Edge* e; Weight w[5]; };
inline void local(Table& d,int offset,const Frame& f,const Layout& l,const Hub& h,int order){
    double s[5]={}; Vec u[4]{};
    vector<Mode> modes;
    for(auto& e:h.edges){
        const double rc=l.water&&order==10?4.8:3.5;
        if(e.s>=rc*rc) continue;
        auto w=e.window(rc,.55);
        if(!w.f) continue;
        int a=l.sp(f.Z[h.i]),b=l.sp(f.Z[e.j]);
        double tau=(a+b==1?1.15:a?1.9:2.8),t=tau*tau;
        double inv=1/(rc*rc);
        double y=e.s*inv,dy=inv;
        if(l.water){dy=(1+t*inv)*t/((e.s+t)*(e.s+t));y=(1+t*inv)*e.s/(e.s+t);}
        double x=2*y-1, dx=2*dy;
        auto& m=modes.emplace_back(); m.e=&e;
        Weight prev{1,0},cur{x,dx};
        for(int k=0;k<order+5;++k){
            int j=k-order;
            if(j>=0){
                double chemical=1.+.45*std::cos((1+b)*(k+1)*1.32);
                auto z=m.w[j]=w*prev*Weight{chemical,0};
                s[j]+=z.f;
                if(j<4) u[j]=u[j]+e.x*z.f;
            }
            Weight next{2*x*cur.f-prev.f,2*(dx*cur.f+x*cur.d)-prev.d};
            prev=cur;cur=next;
        }
    }
    for(int k=0;k<(order?gates:1);++k){
        double a=h.g[k];
        int j=offset+k*width;
        auto col=[&](double value){Column out=d[j++]; out.d[0]+=value*a;h.reverse(out,k,value);return out;};
        for(int b=0;b<5;++b){
            auto linear=col(s[b]),square=col(s[b]*s[b]);
            for(auto& m:modes){
                Vec g=m.e->x*(2*a*m.w[b].d);
                linear.add(h.i,m.e->j,m.e->x,g);
                square.add(h.i,m.e->j,m.e->x,g*(2*s[b]));
            }
        }
        for(int b=0;b<4;++b)for(int c=b;c<4;++c){
            auto out=col(dot(u[b],u[c]));
            for(auto& m:modes){
                const auto& e=*m.e;
                auto deriv=[&](int b,Vec v){return v*m.w[b].f+e.x*(2*m.w[b].d*dot(e.x,v));};
                out.add(h.i,e.j,e.x,(deriv(b,u[c])+deriv(c,u[b]))*a);
            }
        }
    }
}
struct Incident { const Edge *e; Weight w; Vec n,v; double u; };
inline void response(Table& d,const Frame& f,const Layout& l,const Hub& h,const vector<Packet>& packets,int range){
    using namespace loup_shell;
    const double inv=1/(l.water?2.8:1.95);
    Sums<double> z{};
    vector<Incident> incident;
    double dn=0;
    for(const auto& e:h.edges){
        if(f.Z[e.j]!=8) continue;
        Weight w=e.window(l.water?(range?4.8:3.5):2.6,l.water?.55:.30);
        if(!w.f) continue;
        if(range&&!l.water) w=w*Weight{e.s*inv*inv-1,inv*inv};
        const auto& p=packets[e.j];
        Vec n=e.x*inv,v=p.p*w.f; double u=w.f*p.q;
        accumulate(z,n,v,u);dn+=dot(n,n)*dot(v,v);
        incident.push_back({&e,w,n,v,u});
    }
    double val[width]={}; features(z,val);
    val[15]=dn;val[16]=dot(h.p.p,z.P);val[17]=dot(h.p.p,z.L);val[18]=z.T;val[19]=z.U;
    for(int j=0;j<width;++j){
        double unit[width]={};unit[j]=1;
        auto adj=seed(z,unit);
        if(j==16)adj.P=h.p.p;
        if(j==17)adj.L=h.p.p;
        if(j==18)adj.T=1;
        if(j==19)adj.U=1;
        int offset=l.shell+range*bank+j;
        for(int k=0;k<gates;++k){
            auto out=d[offset+width*k];
            out.d[0]+=h.g[k]*val[j];h.reverse(out,k,val[j]);
            if(j==16||j==17) h.p.reverse(out,h.i,(j==16?z.P:z.L)*h.g[k],0);
        }
        for(auto& a:incident){
            const auto& e=*a.e;const auto& p=packets[e.j];
            auto g=pull(adj,a.n,a.v,a.u);
            if(j==15){g.n=a.n*(2*dot(a.v,a.v));g.v=a.v*(2*dot(a.n,a.n));}
            auto u=unweight(g,e.x,p.p,p.q,inv,a.w.f,a.w.d);
            for(int k=0;k<gates;++k){
                auto out=d[offset+width*k];
                out.add(h.i,e.j,e.x,u.x*h.g[k]);
                p.reverse(out,e.j,u.p*h.g[k],u.q*h.g[k]);
            }
        }
    }
}
inline Table features(const Frame& f,const Layout& l){
    auto list=loupt::build_edges(f,l.water?4.8:3.5);
    vector<vector<Edge>> rows(f.n);
    vector<Packet> packets(f.n);
    for(int i=0;i<f.n;++i){
        auto& row=rows[i];
        int z=f.Z[i];
        for(int k=list.row[i];k<list.row[i+1];++k){
            int j=list.snd[k]; const double *v=&list.vec[3*k];Vec x{-v[0],-v[1],-v[2]};
            double s=dot(x,x);
            if(s>=3.5*3.5&&!(l.water&&z==8&&f.Z[j]==8)) continue;
            Edge e{j,x,s,guard(l,l.sp(z),l.sp(f.Z[j]),s)};
            row.push_back(e);
            if((z==8&&f.Z[j]==(l.water?1:22))||(!l.water&&z==22&&f.Z[j]==8)){
                auto w=l.water?e.window(1.35,.20):e.window(2.6,.30);
                if(w.f) packets[i].add(e,l.water?.96:1.95,w);
            }
        }
    }
    Table d(f.n,l.cols);
    d[0].d[0]=f.n;
    for(int i=0;i<f.n;++i){
        Hub h(i,packets[i],rows[i]);
        local(d,1+width*l.sp(f.Z[i]),f,l,h,0);
        if(f.Z[i]!=l.hub)continue;
        local(d,l.extra,f,l,h,5);
        local(d,l.shell+2*bank,f,l,h,10);
        for(int r=0;r<2;++r)response(d,f,l,h,packets,r);
    }
    return d;
}
} // namespace probe
