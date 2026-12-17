"""Diagnostic-only replay: save true pre-Verlet states and deployed observables.

No change to the potential, lists, force/reduction kernels, step or update.
Use a device history ring: the triggering step is known only after Verlet,
when the ordinary position buffer has already advanced to the next geometry.
"""
from partition import patch

patch('dynamics.cuh',
 ('struct Replay {', '''constexpr int history=64;
struct AtomLog { double3 x,p,f; double w[9]; };
static __global__ void record_atoms(int n,const Sample* state,const double3* x,const double3* p,const double3* F,const double* W,AtomLog* ring){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    int k=state->step;
    auto& a=ring[((k?1+k%history:0)*n)+i];a.x=x[i];a.p=p[i];a.f=F[i];
    for(int j=0;j<9;j++)a.w[j]=W[9*i+j];
}
struct Replay {'''),
 ('    auto advance = [&]() {','''    Buffer<AtomLog> ring((history+1)*n);
    std::vector<Sample> samples(steps+1);
    auto save=[&](int k,double initial){
        std::string root=std::getenv("RSP_TRACE");
        std::ofstream out(root+"/frames.xyz"),summary(root+"/steps.tsv");
        out.exceptions(std::ios::badbit|std::ios::failbit);summary.exceptions(std::ios::badbit|std::ios::failbit);
        out.precision(17);summary.precision(17);
        std::vector<AtomLog> atoms(n);
        summary<<"step\\tdrift_meV_at\\ttemperature_K\\tE\\tF_max\\tatom\\tW00\\tW01\\tW02\\tW10\\tW11\\tW12\\tW20\\tW21\\tW22\\n";
        int last=-1;
        for(int lag:{k,63,48,32,24,16,12,10,8,6,5,4,3,2,1,0}){
            int j=k-lag;if(j<=last)continue;last=j;
            check(cudaMemcpy(atoms.data(),ring.p+(j?1+j%history:0)*n,n*sizeof(AtomLog),cudaMemcpyDeviceToHost));
            auto m=samples[j];double w[9]={};int worst=0;
            out<<n<<"\\nLattice=\\\"";
            for(auto v:{h.a,h.b,h.c})out<<v.x<<' '<<v.y<<' '<<v.z<<' ';
            out<<"\\\" Properties=species:S:1:pos:R:3:mol_id:I:1:momenta:R:3:REF_forces:R:3 step="<<j<<" REF_energy="<<m.potential<<" REF_stress=\\\"_JSON [[0,0,0],[0,0,0],[0,0,0]]\\\" pbc=\\\"T T T\\\"\\n";
            for(int i=0;i<n;i++){
                auto r=atoms[i];auto v=j?add(r.p,scale(r.f,.5*dt*fs)):r.p;
                if(dot(r.f,r.f)>dot(atoms[worst].f,atoms[worst].f))worst=i;
                for(int l=0;l<9;l++)w[l]+=r.w[l];
                out<<(s.species[i]?"H ":"O ")<<r.x.x<<' '<<r.x.y<<' '<<r.x.z<<" 0 "<<v.x<<' '<<v.y<<' '<<v.z<<' '<<r.f.x<<' '<<r.f.y<<' '<<r.f.z<<'\\n';
            }
            summary<<j<<'\\t'<<(m.potential+m.kinetic-initial)*1000/n<<'\\t'<<m.kinetic*to_kelvin<<'\\t'<<m.potential<<'\\t'<<std::sqrt(dot(atoms[worst].f,atoms[worst].f))<<'\\t'<<worst;
            for(double v:w)summary<<'\\t'<<v;summary<<'\\n';
        }
        out.close();summary.close();
    };
    auto advance = [&]() {
        record_atoms<<<grid,threads>>>(n,state.p,x.p,p.p,F.p,W.p,ring.p);'''.replace('m.kinetic*to_kelvin','m.kinetic*2/((3*n-3)*kb)')),
 ('        if (k==steps) break;', '''        samples[k]=obs;
        if(std::abs(drift)>.1||k==steps){
            std::printf("trigger=%d trigger_drift=%.12g ",k,drift);save(k,initial);return;
        }'''))
patch('main.cu',('net.predict.freeze(model.p);','net.predict.freeze(model.p);net.predict.partition=!std::getenv("RSP_UNION");'))
