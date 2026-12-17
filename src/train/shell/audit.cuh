#pragma once
// Included within relay_dynamics. Match tools/loup_f_md/dynamics.cuh's
// 3N-3 Maxwell start at 300 K, but store ASE momenta rather than velocities.
inline void thermal_start(System& s,int seed,const double* masses){
    const int n=int(s.p.size());
    std::mt19937_64 rng(seed);std::normal_distribution<double> normal;
    double total=0,twoke=0;double3 sum{};
    for(int i=0;i<n;i++){
        double m=masses[s.species[i]];total+=m;
        s.p[i]=scale({normal(rng),normal(rng),normal(rng)},std::sqrt(1/m));
        sum=add(sum,scale(s.p[i],m));
    }
    for(int i=0;i<n;i++){
        s.p[i]=sub(s.p[i],scale(sum,1/total));
        twoke+=masses[s.species[i]]*dot(s.p[i],s.p[i]);
    }
    const double factor=std::sqrt((3*n-3)*8.617330337217213e-5*300/twoke);
    for(int i=0;i<n;i++)s.p[i]=scale(scale(s.p[i],factor),masses[s.species[i]]);
    s.com_velocity={};
}
// Check the actual moving sparse lists against an independent host image
// enumeration. This mode is never used for timing or long integrations.
inline void compare_static(relay::Engine<float,float>& predict,const System& s,const double3* x,
                           const double3* F,const double* W,const double* E,int rebuild){
    int n=int(s.x.size());loupt::Frame f{};f.n=n;f.sp=s.species;f.pos.resize(n*3);f.F.resize(n*3);
    auto h=s.box;double3 cell[3]={h.a,h.b,h.c};std::memcpy(f.cell,cell,9*sizeof(double));
    f.vol=std::abs(dot(h.a,cross3(h.b,h.c)));
    f.Z.reserve(n);for(int z:f.sp)f.Z.push_back(predict.c.ns==2?(z?1:8):(z==0?38:z==1?22:8));
    check(cudaMemcpy(f.pos.data(),x,n*sizeof(double3),cudaMemcpyDeviceToHost));
    relay::Batch b(f,predict.c,0);relay::Output out;out.reserve(n);
    relay::Engine<float,float> ref(predict.c,predict.p,predict.norm);ref.reserve(n,b.m,b.ne);ref.run(out.graph(b));
    std::vector<double3> a(n),v(n);out.F.read(a.data(),n);
    check(cudaMemcpy(v.data(),F,n*sizeof(double3),cudaMemcpyDeviceToHost));
    double maxf=0;
    for(int i=0;i<n;i++){
        auto d=sub(a[i],v[i]);double err=std::sqrt(dot(d,d));
        if(!std::isfinite(err))throw std::runtime_error("nonfinite moving force");
        maxf=std::max(maxf,err);
    }
    auto err=[n](const double* src,const relay::Buffer<double>& r,int k){
        std::vector<double> y(k*n),z(k*n);r.read(y.data(),k*n);
        check(cudaMemcpy(z.data(),src,k*n*sizeof(double),cudaMemcpyDeviceToHost));
        double mx=0;
        for(int j=0;j<k;j++){
            double sum=0;for(int i=0;i<n;i++)sum+=y[k*i+j]-z[k*i+j];
            if(!std::isfinite(sum))throw std::runtime_error("nonfinite moving observable");
            mx=std::max(mx,std::abs(sum/n));
        }
        return mx;
    };
    double e=err(E,out.E,1),w=err(W,out.W,9);
    std::printf("moving_parity rebuild=%d n=%d local=%d shell=%d maxF=%.8g dE_atom=%.8g dW_atom=%.8g\n",rebuild,n,b.m,b.ne,maxf,e,w);
    if(!(maxf<.004&&e<.00002&&w<.0001))throw std::runtime_error("moving/static parity failed");
}
