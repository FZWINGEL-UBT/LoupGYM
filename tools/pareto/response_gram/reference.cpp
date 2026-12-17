// Independent FP64 CPU reference: RSP1 water modes 1–3 and bounded quadratic
// RQB1 (symmetric) / RQL1 (lower tail only). No trainer headers.
// Loup-Response (17 Dec 2026), LoupEcosystem/playbooks/response-screening.md §3.
// Each unordered bond contributes once. Differentiate the local invariants by a
// scalar tape; carry independent cotangents for the five additive site energies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Vec=array<double,3>;
using Mat=array<Vec,3>;
// Keep the unsplit channels even on a partition run, as an independent
// closure test for E, the complete force field and all nine strain entries.
enum { Local, Linear, Quad, Phi, Psi, LinIn, LinOut, QuadIn, Mixed, Diag, Cross, N };
using Bar=array<double,N>;
static double dot(Vec a,Vec b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static Vec scale(Vec a,double b){for(double& x:a)x*=b;return a;}
static void add(Vec& a,Vec b,double c=1){for(int k=0;k<3;k++)a[k]+=b[k]*c;}

struct Model {
    int H,mode,stride;
    double R,L,taper,split=0;
    bool witness=false,lower=false;
    double cap=0;
    vector<double> w;
    const double *site(int a)const{return w.data()+stride*a;}
    const double *filter(int a,int b)const{return site(2)+16*(2*a+b);}
    const double *pair(int ab)const{return site(2)+(mode==1?0:64)+64*ab;}
    const double *norm(int a)const{return pair(3)+128*a;}
    explicit Model(const char* path){
        ifstream file(path,ios::binary); file.exceptions(ios::badbit|ios::failbit);
        char magic[4]; int ns; double offset;
        auto get=[&](auto& x){file.read(reinterpret_cast<char*>(&x),sizeof(x));};
        get(magic);
        string name(magic,4);
        lower=name=="RQL1";
        if(lower||name=="RQB1"){
            get(cap);
            if(!(cap>0))throw runtime_error("nonpositive energy scale");
        }else if(name!="RSP1")throw runtime_error("water checkpoint magic");
        get(ns);get(H);get(mode);get(R);get(L);get(taper);get(offset);
        if(ns!=2||mode<1||mode>3||(H!=16&&H!=32)||(cap&&mode!=3))throw runtime_error("water ABI");
        stride=144+(65+mode)*H;
        w.resize(2*stride+(mode==1?0:64)+192+256);
        for(double& x:w){float f;get(f);x=f;}
        if(file.peek()!=EOF)throw runtime_error("checkpoint length");
    }
};

// Cardinal cubic B3 and slope, expressed via absolute distance to a knot.
struct Jet {double v=0,d=0;};
static Jet spline(const double* p,int n,double t,double dt){
    Jet out;
    for(int k=int(t);k<min(n,int(t)+4);k++){
        double dx=t+1-k,z=abs(dx),r=2-z;
        double b=z<=1?2./3+z*z*(.5*z-1):r*r*r/6;
        double d=z<=1?dx*(1.5*z-2):-copysign(.5*r*r,dx);
        out.v+=b*p[k]; out.d+=d*p[k];
    }
    out.d*=dt;return out;
}
static Jet smooth(double t,double d){
    if(t<=0)return {};
    if(t>=1)return {1,0};
    return {t*t*t*(10-15*t+6*t*t),30*t*t*(1-t)*(1-t)*d};
}
static Jet product(Jet a,Jet b){return {a.v*b.v,a.d*b.v+a.v*b.d};}
static constexpr double guard[]={2.18,.81,1.24};
static Jet core(int ab,double r2){
    const double A[]={10866.71,13634.51,3673.43};
    double q=guard[ab]/sqrt(r2),x=q-1;
    if(x<=0)return {};
    double r=1/(1+x*(ab==0?24:30)),v=A[ab]*x*x*r*r;
    return {v*x,-v*(1+2*r)*q/(2*r2)};
}

// Reverse tape for the invariant map only. Dense affine and SiLU readouts
// seed this tape directly; no derivative of a fitted model is approximated.
struct Node {int i,j; double a,b,v;Bar g;};
static thread_local vector<Node> tape;
struct Var {
    int i;
    double v()const{return tape[i].v;}
    static Var make(double x,int i=0,int j=0,double a=0,double b=0){
        tape.push_back({i,j,a,b,x,{}});return {int(tape.size())-1};
    }
    Var operator+(Var b)const{return make(v()+b.v(),i,b.i,1,1);}
    Var operator*(Var b)const{return make(v()*b.v(),i,b.i,b.v(),v());}
    Var operator*(double b)const{return make(v()*b,i,0,b);}
    Var operator+(double b)const{return make(v()+b,i,0,1);}
    Bar& grad()const{return tape[i].g;}
};
template<class T> using V=array<T,3>;
template<class T> using M=array<V<T>,3>;
template<class T> struct Moments {T m[8]; V<T> v[6]; M<T> Q[4];};
template<class T> struct Source {T q; V<T> p;};
template<class T> static T inner(const V<T>& x,const V<T>& y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];}
template<class T> static V<T> mv(const M<T>& x,const V<T>& y){return {inner(x[0],y),inner(x[1],y),inner(x[2],y)};}
template<class T> static T frob(const M<T>& a,const M<T>& b){return inner(a[0],b[0])+inner(a[1],b[1])+inner(a[2],b[2]);}
template<class T> static Source<T> encode(const Moments<T>& x,const double* w){
    V<T> u{}; M<T> B{};
    for(int a=0;a<3;a++){
        for(int i=0;i<6;i++)u[a]=u[a]+x.v[i][a]*w[8+i];
        for(int b=0;b<3;b++)for(int i=0;i<4;i++)B[a][b]=B[a][b]+x.Q[i][a][b]*w[14+i];
    }
    T q=inner(u,u)*w[19]+frob(B,B)*w[20]+w[18];
    for(int i=0;i<8;i++)q=q+x.m[i]*w[i];
    auto t=mv(B,u);
    for(int a=0;a<3;a++)u[a]=u[a]*(q*w[21]+1)+t[a]*w[22];
    return {q,u};
}
struct Atom {
    int z; Vec x,p;
    Moments<double> X{};
    double h=0,lambda[N]{},inner=0,outer=0,diag=0,kappa=0;
    Vec dp[N]{},density_force{};
    Moments<Bar> grad{};
};
static void site(const Model& m,Atom& a,Bar& E){
    tape.clear();Var::make(0);
    Moments<Var> x;
    for(int i=0;i<8;i++)x.m[i]=Var::make(a.X.m[i]);
    for(int i=0;i<6;i++)for(int k=0;k<3;k++)x.v[i][k]=Var::make(a.X.v[i][k]);
    for(int i=0;i<4;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)x.Q[i][j][k]=Var::make(a.X.Q[i][j][k]);
    auto w=m.site(a.z),norm=m.norm(a.z);
    auto z=encode(x,w+120);
    auto v=[&](int i){return i==6?z.p:x.v[i];};
    Var y[64]; int l=0;
    for(auto b:x.m)y[l++]=b;
    y[l++]=z.q;
    for(int i=0;i<7;i++)for(int j=i;j<7;j++)y[l++]=inner(v(i),v(j));
    for(int i=0;i<4;i++)for(int j=i;j<4;j++)y[l++]=frob(x.Q[i],x.Q[j]);
    for(int i=0;i<4;i++){
        const auto& Q=x.Q[i];
        y[l++]=inner(v(i),mv(Q,v(i+1)));
        y[l++]=inner(z.p,mv(Q,v(i)));
        y[l++]=inner(z.p,mv(Q,z.p));
        Var tr{};
        for(int j=0;j<3;j++)tr=tr+inner(Q[j],mv(Q,Q[j]));
        y[l++]=tr;
    }
    y[l++]=inner(v(0),mv(x.Q[3],v(5)));
    int H=m.H;
    auto W=w+143, bias=W+64*H, u=bias+H, A=u+H+1;
    E[Local]+=u[H];
    double initial_quad=E[Quad];
    for(int j=0;j<H;j++){
        double t=bias[j];
        for(int i=0;i<64;i++)t+=W[i*H+j]*(y[i].v()-norm[i])*norm[i+64];
        double sig=1/(1+exp(-t)),f=t*sig,df=sig*(1+t*(1-sig));
        double alpha=m.mode>=2?.025*A[j]:0,kappa=m.mode==3?.025*A[H+j]:0;
        auto seed=[&](int c,double scale){
            E[c]+=f*scale;
            for(int i=0;i<64;i++)y[i].grad()[c]+=scale*df*W[i*H+j]*norm[i+64];
        };
        seed(Local,.1*u[j]);
        if(m.mode>=2)seed(Linear,alpha*a.h);
        if(m.mode==3)seed(Quad,kappa*.5*a.h*a.h);
        a.lambda[Linear]+=alpha*f;a.kappa+=kappa*f;
        if(m.split){
            // Short-network VJP includes both the response and stiffness
            // readouts, even when both leaves lie outside the short sphere.
            double b=a.inner,v=a.outer;
            seed(LinIn,alpha*b);seed(LinOut,alpha*v);
            seed(QuadIn,.5*kappa*b*b);seed(Mixed,kappa*b*v);
            seed(Diag,.5*kappa*a.diag);seed(Cross,.5*kappa*(v*v-a.diag));
        }
    }
    a.lambda[Quad]=a.kappa*a.h;
    if(m.cap){
        // Apply the nonlinear bound once per site. Scale the output adjoints
        // before any invariant is pulled back, and the density derivative
        // separately; neither the linear response nor the bridge is clipped.
        double q=.5*a.kappa*a.h*a.h,origin=m.lower?-m.cap:0;
        if(!m.lower||q<origin){
            double t=q-origin,s=m.cap/hypot(m.cap,t),pull=s*s*s;
            E[Quad]=initial_quad+origin+t*s;
            a.lambda[Quad]*=pull;
            for(auto& feature:y)feature.grad()[Quad]*=pull;
        }
    }
    Vec raw={z.p[0].v(),z.p[1].v(),z.p[2].v()};
    double d=1+dot(raw,raw);
    for(int c:{Phi,Psi}){
        double s=dot(raw,a.dp[c])/d;
        for(int i=0;i<3;i++)z.p[i].grad()[c]+=.15*(a.dp[c][i]-s*raw[i])/sqrt(d);
    }
    for(int l=int(tape.size())-1;l>0;l--){
        const Node& r=tape[l];
        for(int c=0;c<N;c++){
            tape[r.i].g[c]+=r.g[c]*r.a;
            if(r.j)tape[r.j].g[c]+=r.g[c]*r.b;
        }
    }
    for(int i=0;i<8;i++)a.grad.m[i]=x.m[i].grad();
    for(int i=0;i<6;i++)for(int k=0;k<3;k++)a.grad.v[i][k]=x.v[i][k].grad();
    for(int i=0;i<4;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)a.grad.Q[i][j][k]=x.Q[i][j][k].grad();
}

struct Edge {int i,j;Vec x;double d2;};
struct Result {
    Bar E{};array<Mat,N> W{};vector<array<Vec,N>> F;
    explicit Result(int n):F(n){}
    void push(const Edge& e,int c,Vec g){
        add(F[e.i][c],g);add(F[e.j][c],g,-1);
        for(int k=0;k<3;k++)add(W[c][k],e.x,-g[k]);
    }
};
static void moments(const Model& m,Atom& a,int b,const Edge& e,Result* out){
    int ab=a.z+b;
    const double lo[]={1.6,.65,1.0},tau[]={2.8,1.15,1.9};
    double t=tau[ab]*tau[ab],r=e.d2,R=m.R*m.R,sq=lo[ab]*lo[ab];
    if(r<=sq||r>=R)return;
    double h=1/(guard[ab]*guard[ab]-sq),width=m.taper*(2*m.R-m.taper);
    Jet env=width?smooth((R-r)/width,-1/width):Jet{pow(1-r/R,3),-3*pow(1-r/R,2)/R};
    env=product(env,smooth((r-sq)*h,h));
    Vec y=scale(e.x,1/m.R); Mat Q;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)Q[i][j]=y[i]*y[j]-(i==j?dot(y,y)/3:0);
    double k=12*(1+t/R)/(r+t);
    for(int i=0;i<4;i++){
        int s=4*b+i,v=3*b+i,q=2*b+i;
        Jet g=product(env,spline(m.site(a.z)+15*s,15,r*k,k*t/(r+t)));
        if(!out){
            a.X.m[s]+=g.v;
            if(i<3)add(a.X.v[v],y,g.v);
            if(i<2)for(int j=0;j<3;j++)add(a.X.Q[q][j],Q[j],g.v);
        }else for(int c=0;c<N;c++){
            double dg=a.grad.m[s][c];Vec dy{};
            if(i<3)for(int j=0;j<3;j++){
                dy[j]=a.grad.v[v][j][c];dg+=dy[j]*y[j];
            }
            if(i<2)for(int j=0;j<3;j++)for(int l=0;l<3;l++){
                double d=a.grad.Q[q][j][l][c];dg+=d*Q[j][l];
                dy[j]+=d*y[l];dy[l]+=d*y[j];if(j==l)add(dy,y,-2*d/3);
            }
            Vec dx=scale(e.x,2*g.d*dg);add(dx,dy,g.v/m.R);out->push(e,c,dx);
        }
    }
}
// The switch is a function of distance in Angstrom; Jet slopes are d/dd².
static Jet outer_weight(double start,double d2){
    double r=sqrt(d2);
    return smooth(4*(r-start),2/r);
}
static void gather(Atom& a,double f,double w){
    a.h+=f;
    double outer=w*f;
    a.outer+=outer;a.inner+=(1-w)*f;a.diag+=outer*outer;
}
static void scatter(Bar& bar,const Atom& a,Jet f,Jet w){
    Jet o=product(f,w);
    double di=f.d-o.d,k=a.kappa;
    bar[LinIn]+=a.lambda[Linear]*di;
    bar[LinOut]+=a.lambda[Linear]*o.d;
    bar[QuadIn]+=k*a.inner*di;
    bar[Mixed]+=k*(a.outer*di+a.inner*o.d);
    bar[Diag]+=k*o.v*o.d;
    bar[Cross]+=k*(a.outer-o.v)*o.d;
}
static Result evaluate(const Model& m,vector<Atom>& a,const vector<Edge>& edges){
    Result out(a.size());
    double inv=1/(m.L*m.L);
    auto density=[&](int i,int j,double d2){return spline(m.filter(a[i].z,a[j].z),16,16*d2*inv,16*inv);};
    auto reverse=[](const Edge& e){return Edge{e.j,e.i,scale(e.x,-1),e.d2};};
    for(const Edge& e:edges){
        int i=e.i,j=e.j;
        auto r=core(a[i].z+a[j].z,e.d2);
        out.E[Local]+=r.v;if(r.d)out.push(e,Local,scale(e.x,2*r.d));
        moments(m,a[i],a[j].z,e,nullptr);moments(m,a[j],a[i].z,reverse(e),nullptr);
        if(m.mode>1&&e.d2*inv<1){
            auto u=density(i,j,e.d2),v=density(j,i,e.d2);
            if(m.split){
                double w=outer_weight(m.split,e.d2).v;
                gather(a[i],u.v,w);gather(a[j],v.v,w);
            }else {a[i].h+=u.v;a[j].h+=v.v;}
        }
    }
    for(auto& u:a){auto v=encode(u.X,m.site(u.z)+120).p;u.p=scale(v,.15/sqrt(1+dot(v,v)));}
    for(const Edge& e:edges){
        double s=e.d2*inv;if(s>=1)continue;
        Atom& i=a[e.i];Atom& j=a[e.j];
        Vec y=scale(e.x,1/m.L),diff=j.p;add(diff,i.p,-1);
        double t=s+dot(y,diff),w=pow(1-s,3),dw=-3*(1-s)*(1-s),k=29/2.02;
        for(int c:{Phi,Psi}){
            Jet b=spline(m.pair(i.z+j.z)+(c==Psi?32:0),32,(t+.51)*k,k);
            double amp=c==Phi?1:dot(i.p,j.p),dt=w*b.d*amp;
            out.E[c]+=amp*w*b.v;
            Vec g=scale(y,2*(dw*b.v*amp+dt));add(g,diff,dt);
            out.push(e,c,scale(g,1/m.L));
            add(i.dp[c],y,-dt);add(j.dp[c],y,dt);
            if(c==Psi){add(i.dp[c],j.p,w*b.v);add(j.dp[c],i.p,w*b.v);}
        }
    }
    for(auto& u:a)site(m,u,out.E);
    for(const Edge& e:edges){
        int i=e.i,j=e.j;
        if(m.mode>1&&e.d2*inv<1){
            auto u=density(i,j,e.d2),v=density(j,i,e.d2);
            for(int c=Linear;c<m.mode;c++){
                Vec g=scale(e.x,2*(u.d*a[i].lambda[c]+v.d*a[j].lambda[c]));
                out.push(e,c,g);
                if(c==Quad&&m.witness){
                    add(a[i].density_force,g);add(a[j].density_force,g,-1);
                }
            }
            if(m.split){
                auto w=outer_weight(m.split,e.d2);
                Bar bar{};scatter(bar,a[i],u,w);scatter(bar,a[j],v,w);
                for(int c=LinIn;c<N;c++)out.push(e,c,scale(e.x,2*bar[c]));
            }
        }
        moments(m,a[i],a[j].z,e,&out);moments(m,a[j],a[i].z,reverse(e),&out);
    }
    return out;
}

// All input cells must have face spacings greater than twice the cutoff.
// Python supplies H, H^-T and (species, x, y, z), and verifies this condition.
int main(int argc,char** argv){
    if(argc!=4&&argc!=5)return 2;
    Model m(argv[1]);int nf=stoi(argv[2]),n=stoi(argv[3]);
    if(argc==5&&string(argv[4])=="witness")m.witness=true;
    else if(argc==5){
        m.split=stod(argv[4]);
        if(m.mode!=3||m.cap||!(m.split>0&&m.split+.25<m.L))throw runtime_error("invalid density split");
    }
    int channels=m.split?N:LinIn;
    int ni=18+4*n,no=channels*(10+3*n)+(m.witness?6*n:0);
    vector<double> frames(ni*nf),pred(no*nf);
    if(fread(frames.data(),sizeof(double),frames.size(),stdin)!=frames.size())return 3;
    #pragma omp parallel for schedule(dynamic)
    for(int f=0;f<nf;f++){
        auto p=frames.data()+f*ni;
        Mat H,B;for(auto u:{&H,&B})for(auto& r:*u)for(auto& t:r)t=*p++;
        vector<Atom> atoms(n);vector<Edge> edges;edges.reserve(32*n);
        for(int i=0;i<n;i++){
            auto& a=atoms[i];a.z=int(*p++);for(double& t:a.x)t=*p++;
            for(int j=0;j<i;j++){
                Vec x=atoms[j].x;add(x,a.x,-1);Vec d=x;
                for(int k=0;k<3;k++)add(d,H[k],-nearbyint(dot(x,B[k])));
                double r=dot(d,d);
                if(r<max(m.R*m.R,m.L*m.L))edges.push_back({i,j,d,r});
            }
        }
        auto out=evaluate(m,atoms,edges);double* q=pred.data()+f*no;
        for(int c=0;c<channels;c++){
            *q++=out.E[c];for(auto& r:out.W[c])for(double x:r)*q++=x;
            for(auto& a:out.F)for(double x:a[c])*q++=x;
        }
        if(m.witness)for(const auto& a:atoms){
            *q++=a.h;*q++=a.kappa;*q++=a.lambda[Linear];
            for(double x:a.density_force)*q++=x;
        }
    }
    return fwrite(pred.data(),sizeof(double),pred.size(),stdout)==pred.size()?0:4;
}
