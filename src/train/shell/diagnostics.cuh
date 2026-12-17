#pragma once
#include <iomanip>
namespace relay {
// frame, atom, species, then deployed, oracle and teacher forces in eV/A.
void dump(Model& m,const char* path,const char* output){
    auto f=frames(path,m.c.ns);auto data=pack(f,m.c,m.offset);
    Session<float> a(m);Session<double> b(m);a.predict.freeze(m.p);
    a.reserve(data,false);b.reserve(data,false);
    std::ofstream out(output);out.exceptions(std::ios::failbit|std::ios::badbit);out<<std::setprecision(17);
    for(int k=0;k<int(data.size());k++){
        auto& d=*data[k];a.predict.run(a.out.graph(d));b.predict.run(b.out.graph(d));
        vector<double3> x(d.n),y(d.n),r(d.n);
        a.out.F.read(x.data(),d.n);b.out.F.read(y.data(),d.n);d.ref.read(r.data(),d.n);
        for(int i=0;i<d.n;i++){
            out<<k<<'\t'<<i<<'\t'<<f[k].sp[i];
            for(auto v:{x[i],y[i],r[i]})out<<'\t'<<v.x<<'\t'<<v.y<<'\t'<<v.z;
            out<<'\n';
        }
    }
    out.close();
}
} // namespace relay
