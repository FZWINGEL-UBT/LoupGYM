#include "ridge.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>

namespace probe {
using std::string;
struct Data {
    vector<Frame> frames;
    struct Baseline {vector<double> E,F,V;} baseline[2];
    vector<int> group;
    int n,ng=0;
    Data(const string& path,const string& predictions,int expected):frames(loupt::load_extxyz(path)),n(frames.at(0).n){
        if(int(frames.size())!=expected)throw std::runtime_error("unexpected split");
        for(const auto& f:frames)if(f.n!=n||!f.has_S||!f.has_E||!f.has_F)throw std::runtime_error("missing labels");
        if(expected==30){
            std::ifstream in(path);std::map<string,int> ids;
            string line,id;
            for(int i=0;i<30;++i){
                std::getline(in,line);std::getline(in,line);
                if(!loupt::find_kv(line,"trajectory_id",id))throw std::runtime_error("no trajectory");
                auto entry=ids.emplace(id,ids.size());group.push_back(entry.first->second);
                for(int j=0;j<n;++j)std::getline(in,line);
            }
            ng=int(ids.size());
            if(ng!=2&&ng!=4)throw std::runtime_error("unexpected group count");
        }
        std::ifstream in(predictions,std::ios::binary);
        auto read=[&](vector<double>& x,int count){
            x.resize(size_t(count)*expected);
            if(!in.read(reinterpret_cast<char*>(x.data()),x.size()*sizeof(double)))throw std::runtime_error("truncated predictions");
        };
        for(auto& p:baseline){read(p.E,1);read(p.F,3*n);read(p.V,9);}
        if(in.peek()!=EOF)throw std::runtime_error("unexpected bytes");
    }
    Table design(int k,const Layout& l,bool scale)const{
        const Frame& f=frames[k];auto d=features(f,l);
        d.data.resize(size_t(l.cols+2)*d.rows);
        for(int v=0;v<2;++v){
            auto& p=baseline[v];auto y=d[l.cols+v].d;
            y[0]=f.E-p.E[k];
            for(int i=0;i<3*n;++i)y[1+i]=f.F[i]-p.F[k*3*n+i];
            for(int i=0;i<9;++i)y[1+3*n+i]=f.vol*f.S[i]-p.V[k*9+i];
        }
        if(scale){
            // Joint objective per frame: mean(F²) + (10 E/N)² + 100 mean(S²).
            // Scale E and Vir only; dsyrk receives the common 1/(3N) factor.
            const double es=10*std::sqrt(3.*n)/n,ss=10*std::sqrt(3.*n)/(3*f.vol);
            for(int c=0;c<l.cols+2;++c){
                double* x=d[c].d;
                x[0]*=es;
                for(int j=1+3*n;j<d.rows;++j)x[j]*=ss;
            }
        }
        return d;
    }
};

// Probe *every* column in both an ordinary frame and one with an active guard.
void check(Frame f,const Layout& l,bool compressed){
    if(compressed){
        auto list=loupt::build_edges(f,3.5);
        bool done=false;
        for(size_t j=0;j<list.snd.size();++j){
            int a=list.rcv[j],b=list.snd[j];
            if(f.Z[a]!=l.hub||f.Z[b]!=8)continue;
            auto x=&list.vec[3*j];double r=std::sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
            for(int i=0;i<3;++i)f.pos[3*b+i]+=x[i]*(1-(l.water?1.90:1.28)/r);
            done=true;break;
        }
        if(!done)throw std::runtime_error("no active pair");
    }
    Table d=features(f,l);
    double force=0,vir=0,anti=0,net=0;
    for(int k=0;k<l.cols;++k){
        double *p=d[k].d,*v=p+1+3*f.n;
        for(int i=0;i<3;++i){
            double sum=0;
            for(int a=0;a<f.n;++a)sum+=p[1+3*a+i];
            net=std::max(net,std::abs(sum));
            for(int j=0;j<3;++j)anti=std::max(anti,std::abs(v[3*i+j]-v[3*j+i]));
        }
    }
    for(int m=-2;m<9;++m){
        auto shifted=[&](double h){
            Frame t=f;
            if(m<0){for(int i=0;i<3*f.n;++i)t.pos[i]+=h*std::sin((i+1)*1.473*m);}
            else {
                for(int i=0;i<f.n;++i)t.pos[3*i+m/3]+=h*f.pos[3*i+m%3];
                for(int i=0;i<3;++i)t.cell[3*i+m/3]+=h*f.cell[3*i+m%3];
                t.vol=std::abs(loupt::det3(t.cell));
            }
            auto b=features(t,l);vector<double> val(l.cols);
            for(int k=0;k<l.cols;++k)val[k]=b[k].d[0];
            return val;
        };
        double step=8e-6;
        auto l1=shifted(-step),r1=shifted(step),l2=shifted(-step/2),r2=shifted(step/2);
        for(int k=0;k<l.cols;++k){
            auto p=d[k].d;
            double exact=0;
            if(m<0)for(int i=0;i<3*f.n;++i)exact-=p[1+i]*std::sin((i+1)*1.473*m);
            else exact=p[1+3*f.n+m];
            double numeric=(8*(r2[k]-l2[k])-(r1[k]-l1[k]))/(6*step);
            double err=std::abs(exact-numeric)/std::max(1.,std::abs(exact));
            if(!std::isfinite(err))throw std::runtime_error("nonfinite derivative");
            auto& maxerr=m<0?force:vir;maxerr=std::max(maxerr,err);
        }
    }
    std::cout<<"FD active_guard="<<compressed<<" cols="<<l.cols<<" force="<<force<<" virial="<<vir<<" anti="<<anti<<" net="<<net<<std::endl;
    if(std::max(force,vir)>2e-5||std::max(anti,net)>1e-7)throw std::runtime_error("derivatives failed");
}
struct Error {
    double f2=0,e2=0,s2=0,proj=0;
    int count=0;
    double rms()const{return std::sqrt(f2/count)*1000;}
};
struct Score {
    Error all,sp[3];vector<Error> groups;
    explicit Score(int ng):groups(ng){}
};
inline Score score(const Data& val,const Layout& l,const vector<Table>& tables,const Fit& fit,int v){
    Score s(val.ng);
    vector<double> err;
    for(size_t k=0;k<tables.size();++k){
        const auto& d=tables[k];const Frame& f=val.frames[k];
        auto start=d.data.begin()+size_t(l.cols+v)*d.rows;
        err.assign(start,start+d.rows);
        for(int c=0;c<l.cols;++c){
            double w=fit.coef(c,v);if(w==0)continue;
            const double* x=d.data.data()+size_t(d.rows)*c;
            for(int i=0;i<d.rows;++i)err[i]-=x[i]*w;
        }
        double de=err[0]/f.n;
        auto& group=s.groups[val.group[k]];
        s.all.e2+=de*de;group.e2+=de*de;
        for(int j=0;j<9;++j){
            double ds=err[1+3*f.n+j]/f.vol;
            s.all.s2+=ds*ds;group.s2+=ds*ds;
        }
        for(int i=0;i<f.n;++i){
            double sq=0,dot=0,norm=0;
            for(int j=3*i;j<3*i+3;++j){
                double e=-err[1+j];sq+=e*e;dot+=e*f.F[j];norm+=f.F[j]*f.F[j];
            }
            for(auto a:{&s.all,&s.sp[l.sp(f.Z[i])],&s.groups[val.group[k]]}){
                a->count+=3;a->f2+=sq;if(norm>0)a->proj+=dot/std::sqrt(norm);
            }
        }
    }
    if(!std::isfinite(s.all.f2+s.all.s2+s.all.e2))throw std::runtime_error("nonfinite validation");
    return s;
}
// Exhaust every ordered resample of G whole validation trajectories, with
// replacement. G=2 water or 4 STO. This is diagnostic, not atom-level CIs.
inline std::pair<double,double> interval(const Score& s,const Score& b){
    int g=s.groups.size(),n=1;for(int i=0;i<g;++i)n*=g;
    vector<double> delta(n);
    for(int i=0;i<n;++i){
        int m=i;Error x,y;
        for(int j=0;j<g;++j){int k=m%g;m/=g;x.f2+=s.groups[k].f2;y.f2+=b.groups[k].f2;x.count+=s.groups[k].count;y.count+=b.groups[k].count;}
        delta[i]=x.rms()-y.rms();
    }
    std::sort(delta.begin(),delta.end());return {delta[n/40],delta[n-1-n/40]};
}
inline void print_score(std::ostream& out,const Layout& l,const Score& s){
    auto& a=s.all;
    out<<','<<a.rms()<<','<<1000*std::sqrt(a.e2/30)<<','<<1000*std::sqrt(a.s2/270)<<','<<3000*a.proj/a.count;
    for(int i=0;i<l.ns;++i)out<<','<<s.sp[i].rms()<<','<<3000*s.sp[i].proj/s.sp[i].count;
    for(auto g:s.groups){
        double nf=30.*g.count/a.count;
        out<<','<<g.rms()<<','<<1000*std::sqrt(g.e2/nf)<<','<<1000*std::sqrt(g.s2/(nf*9));
    }
}

void run(const string& system,const string& train,const string& valid){
    Layout l(system=="water");
    Data tr(train,system+".train",l.water?540:366),val(valid,system+".valid",30);
    check(val.frames[0],l,false);check(val.frames[0],l,true);
    int n=l.cols+2;
    Matrix gram(n,n),contact(n,n);
    #pragma omp parallel
    {
        Matrix normal(n,n),close(n,n);
        #pragma omp for schedule(static)
        for(int k=0;k<int(tr.frames.size());++k){
            auto d=tr.design(k,l,true);
            (tr.frames[k].regime=="close"?close:normal).addGram(d,1./(3*tr.n));
        }
        #pragma omp critical
        for(size_t i=0;i<gram.a.size();++i){gram.a[i]+=normal.a[i];contact.a[i]+=close.a[i];}
    }
    std::cout<<"TRAIN "<<system<<" frames="<<tr.frames.size()<<" columns="<<l.cols<<" groups="<<val.ng<<std::endl;
    vector<Table> tests;tests.reserve(val.frames.size());
    for(size_t i=0;i<val.frames.size();++i)tests.emplace_back(val.design(i,l,false));
    std::ofstream out(system+".csv");
    out<<std::setprecision(11)<<"baseline,close,control,bank,variant,count,rank,independent,F,E,S,projection";
    for(int i=0;i<l.ns;++i)out<<",F"<<i<<",projection"<<i;
    for(int i=0;i<val.ng;++i)out<<",group"<<i<<",gE"<<i<<",gS"<<i;
    out<<",dF,lo,hi,vs_local,lo_local,hi_local,vs_prior,lo_prior,hi_prior\n";
    const int close_frames=std::count_if(tr.frames.begin(),tr.frames.end(),[](auto& f){return f.regime=="close";});
    std::cout<<"close_frames="<<close_frames<<std::endl;
    if(l.water&&close_frames!=240)throw std::runtime_error("close label mismatch");
    for(double wt:(l.water?vector<double>{.03,1.,0.}:vector<double>{1.})){
        Matrix g=gram;
        for(size_t i=0;i<g.a.size();++i)g.a[i]+=wt*contact.a[i];
        g.mirror();
        auto scores=[&](const Fit& fit){return std::array<Score,2>{score(val,l,tests,fit,0),score(val,l,tests,fit,1)};};
        auto raw=scores({Matrix(l.cols,2),0,0});
        for(int nuisance=0;nuisance<=2;++nuisance){
            int end=nuisance==0?1:nuisance==1?l.extra:l.shell;
            Conditional conditional(g,slice(0,end));
            using Scores=decltype(raw);
            const auto base=scores(conditional.fit({}));
            auto report=[&](string range,string label,int count,const Fit& fit,const Scores& s,const Scores* match,const Scores& prior){
                for(int v=0;v<2;++v){
                    out<<(v?"stripped":"frontier")<<','<<wt<<','<<nuisance<<','<<range<<','<<label<<','<<count<<','<<fit.rank<<','<<fit.independent;
                    print_score(out,l,s[v]);
                    for(auto ref:{&base[v],match?&(*match)[v]:nullptr,&prior[v]}){
                        if(!ref){out<<",,,";continue;}
                        auto [lo,hi]=interval(s[v],*ref);
                        out<<','<<s[v].all.rms()-ref->all.rms()<<','<<lo<<','<<hi;
                    }
                    out<<'\n';
                }
            };
            if(!nuisance){
                double archived=l.water?23.740681:8.141178;
                if(std::abs(raw[0].all.rms()-archived)>.01)throw std::runtime_error("out of archived validation envelope");
                report("none","raw",0,{Matrix(0,0),0,0},raw,nullptr,raw);
            }
            report("none","baseline",end,{Matrix(0,0),conditional.q.rank,0},base,nullptr,raw);
            std::map<int,Scores> controls;
            auto local_control=[&](int size)->const Scores*{
                if(nuisance==2&&size>bank)return nullptr;
                if(!controls.count(size)){
                    Block local;
                    for(int i=0;i<size;++i){
                        int offset=(nuisance==2||i>=bank)?l.shell+2*bank:l.extra;
                        local.push_back({{offset+width*(i%gates)+(i%bank)/gates,1}});
                    }
                    auto fit=conditional.fit(local);
                    auto it=controls.emplace(size,scores(fit)).first;
                    report("none","local",size,fit,it->second,nullptr,base);
                }
                return &controls.at(size);
            };
            for(int r=0;r<2;++r){
                string range=l.water?(r?"4.8":"3.5"):(r?"moment":"2.6");
                auto trial=[&](string name,vector<int> ids,const Scores& prior,int ng=gates){
                    auto x=shell(l,r,ids,ng);
                    auto fit=conditional.fit(x);auto s=scores(fit);
                    report(range,name,x.size(),fit,s,local_control(x.size()),prior);
                    return s;
                };
                vector<int> full(15);std::iota(full.begin(),full.end(),0);
                auto pl=trial("PL",{0,1,2},base);
                auto ptd=trial("PLTD",{0,1,2,3,5},pl);
                auto six=trial("six",{0,1,2,3,4,5},ptd);
                auto seven=trial("seven",{0,1,2,3,4,5,6},six);
                auto polar=trial("polar",{0,1,2,3,4,5,6,7},seven);
                auto diag=trial("diagonal",{5,6,15},base);
                auto cross=trial("cross",{-3,-4,-7},base);
                trial("diagonal_cross",{5,6,15,-3,-4,-7},diag);
                trial("cross_T",{-3},base);trial("cross_R",{-4},base);trial("cross_J",{-7},base);
                trial("cross_TR",{-3,-4},cross);
                auto joint=trial("joint",full,polar);
                trial("constant",full,base,1);
                auto linear=trial("linear",{18,19},base);
                auto incident=trial("incident",{16,17,18,19},linear);
                trial("incident_cross",{16,17,18,19,-3,-4,-7},incident);
                trial("incident_diag",{16,17,18,19,5,6,15},incident);
                auto affine=full;affine.insert(affine.end(),{18,19});
                auto a=trial("joint_linear",affine,joint);
                full.insert(full.end(),{16,17,18,19});
                trial("enriched",full,a);
                // Replace T²,R²,J² by diagonals; then append *only* cross terms.
                vector<int> without{0,1,2,5,6,8,9,10,11,12,13,14,15,16,17,18,19};
                auto reduced=trial("no_cross",without,a);
                without.insert(without.end(),{-3,-4,-7});
                trial("add_cross",without,reduced);
                if(!r){
                    auto both=join(shell(l,0,full),shell(l,1,full));
                    auto fit=conditional.fit(both);
                    report("both","enriched",both.size(),fit,scores(fit),local_control(both.size()),base);
                }
            }
        }
    }
}
} // namespace probe
int main(int argc,char** argv){
    if(argc!=4)return 2;
    probe::run(argv[1],argv[2],argv[3]);
}
