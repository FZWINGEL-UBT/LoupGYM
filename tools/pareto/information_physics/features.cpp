// Binary stream per frame: 175 columns (energy, forces, tensile strain derivatives), volume.
#include "features.hpp"
#include "harmonic.cuh"
#include <cstdio>
#include <iostream>

namespace {
using namespace probe;
using Mat=h4::M<double>;
using Bond=h4::Bond<double>;
constexpr int start=161, columns=start+13;

// Same-sublattice oxygen image shell in the ideal lattice. No sublattice
// assignment in distorted cells: all O-O pairs in the C2 band participate.
// V=xi carries transverse stiffness AND isotropic prestress; V=xi²/2 is
// longitudinal and stress-free at the ideal reference separation.
void bridge(Table& d,int i,int j,Vec x,double s){
    constexpr double r0=3.905,inv=1./(r0*r0);
    constexpr double left=3.30,on=3.60,off=4.18,right=4.38;
    if(s<=left*left||s>=right*right)return;
    double w=1,dw=0; // dw=(dw/dr)/r
    if(s<on*on||s>off*off){
        double r=std::sqrt(s);
        bool rising=r<on;
        double scale=rising?1./(on-left):1./(off-right);
        double t=(r-(rising?left:right))*scale;
        w=t*t*t*(10+t*(-15+6*t));
        dw=30*t*t*(1-t)*(1-t)*scale/r;
    }
    double xi=.5*(s*inv-1);
    auto apply=[&](Column out,double v,double grad){
        out.d[0]+=w*v;
        out.add(i,j,x,x*(w*grad*inv+dw*v));
    };
    apply(d[start+11],xi,1.);
    apply(d[start+12],.5*xi*xi,xi);
}

void add_hub(Table& d,int i,const Frame& f,const vector<Edge>& row){
    Mat a{},b{};
    for(auto& e:row){
        if(f.Z[e.j]==38)a=a+Bond(e.x,false).moment();
        if(f.Z[e.j]==8)b=b+Bond(e.x,true).moment();
    }
    a=a.stf();b=b.stf();
    auto aa=a.sq(),bb=b.sq(),ab=(a+b).sq()+aa*(-1.)+bb*(-1.);
    // Seven lower moments, two trace counterparts and a matched scalar
    // degree-four product. All columns are energies with exact pullbacks.
    double A=a.norm(a),B=b.norm(b);
    double value[11]={A,a.norm(aa),B,b.norm(bb),a.norm(b),aa.norm(b),bb.norm(a),0,0,0,A*B};
    Mat da[11]={a*2.,aa*3.,{},{},b,ab,bb,{},{},{},a*(2*B)};
    Mat db[11]={{},{},b*2.,bb*3.,a,aa,ab,{},{},{},b*(2*A)};
    for(auto& e:row)if(f.Z[e.j]==8){
        Bond bond(e.x,true);
        auto apply=[&](int k,h4::Query<double> q){
            value[k]+=q.e;da[k]=da[k]+q.bar;d[start+k].add(i,e.j,e.x,q.g);
        };
        apply(7,h4::query(bond,a,0.,1.,0.));
        apply(8,h4::query(bond,a,0.,0.,1.));
        apply(9,h4::query(bond,a));
    }
    for(int k=0;k<11;k++){
        d[start+k].d[0]+=value[k];da[k]=da[k].stf();db[k]=db[k].stf();
    }
    for(auto& e:row){
        bool o=f.Z[e.j]==8;
        if(!o&&f.Z[e.j]!=38)continue;
        Bond bond(e.x,o);
        for(int k=0;k<11;k++)if(!o||k<7||k==10)
            d[start+k].add(i,e.j,e.x,bond.reverse(o?db[k]:da[k]));
    }
}

vector<double> design(const Frame& f){
    Layout l(false);
    auto list=loupt::build_edges(f,4.38);
    Table d(f.n,columns+1);d[0].d[0]=f.n;
    vector<Edge> row;
    for(int i=0;i<f.n;i++){
        row.clear();int z=f.Z[i];
        for(int e=list.row[i];e<list.row[i+1];e++){
            auto v=list.vec.data()+3*e;Vec x{-v[0],-v[1],-v[2]};double s=dot(x,x);int j=list.snd[e];
            if(s<3.5*3.5)row.push_back({j,x,s,guard(l,l.sp(z),l.sp(f.Z[j]),s)});
            if(z==8&&f.Z[j]==8&&i<j)bridge(d,i,j,x,s);
        }
        Packet packet{};Hub hub(i,packet,row);
        local(d,1+width*l.sp(z),f,l,hub,0);
        if(z==22){local(d,l.extra,f,l,hub,5);add_hub(d,i,f,row);}
    }
    double* labels=d[columns].d;labels[0]=f.E;
    for(int k=0;k<3*f.n;k++)labels[1+k]=f.F[k];
    for(int k=0;k<9;k++)labels[1+3*f.n+k]=f.S[k]*f.vol;
    d.data.push_back(f.vol);return std::move(d.data);
}
}

int main(int argc,char** argv){
    for(int arg=1;arg<argc;arg++){
        auto frames=loupt::load_extxyz(argv[arg]);
        #pragma omp parallel for schedule(static,1) ordered
        for(int i=0;i<int(frames.size());i++){
            if(frames[i].n!=320)throw std::runtime_error("unexpected supercell");
            auto v=design(frames[i]);
            #pragma omp ordered
            if(std::fwrite(v.data(),sizeof(double),v.size(),stdout)!=v.size())throw std::runtime_error("write failed");
        }
    }
}
