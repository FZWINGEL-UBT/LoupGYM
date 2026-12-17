// Frozen linear pair-energy calibration on training frames only, using the
// exact native E, F and virial design matrices (one conservative energy).
// Objective: LoupMD-fasttiers/plans/bond-student/diagnostics/calibration/balanced.py
// with fixed energy/stress/ridge weights, not a held-out hyperparameter search.
#define main loupt_main
#include "loupt.cu"
#undef main

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    Opts o;
    o.load = argv[1];
    apply_checkpoint_opts(o);
    auto frames = load_extxyz(argv[2]);
    const std::vector<int> zs{1,8};
    assign_species(frames, zs);
    Model<double> m;
    m.setup_dims(o,zs);
    m.init_params(o.seed);
    Dataset<double> ds;
    std::vector<double> e0(2);
    build_dataset(ds, frames, o, make_zbl(o,zs), e0);
    m.compute_G(ds);
    calibrate(m,ds);
    load_checkpoint(m,o,zs,&e0);
    m.e0z.zero(zs.size(),m.st);
    std::vector<double> E,F,V;
    Metrics r = evaluate(m,ds,e0,&E,&F,&V);
    if (o.tail_k != 36 || ds.nf != 540 || !ds.has_S) die("requires 36-term tail and full water training set");
    const int n = ds.tPK, nf = ds.nf, nz = n+1;
    std::vector<double> G(nz*nz), z(nz), scratch(nz), design;
    // Dense Gram on a block of at most 32 frames; symmetric rank update
    // includes residuals as an extra column. Never form a full second copy.
    std::vector<double> ge(nz*nz), gf(nz*nz), gs(nz*nz), mean(nz);
    auto accumulate = [&](std::vector<double>& A, const double* x, double w) {
        for (int j=0; j<nz; ++j)
            for (int k=0; k<=j; ++k) A[j*nz+k] += w*x[j]*x[k];
    };
    double total = 0;
    int close = 0;
    std::vector<double> te, tv;
    ds.tE.down(te,(size_t)ds.Na*n);
    ds.tV.down(tv,(size_t)9*nf*n);
    Buf<double> mat, gram;
    gram.alloc((size_t)nz*nz);
    gram.zero((size_t)nz*nz,m.st);
    int largest = *std::max_element(ds.na.begin(),ds.na.end());
    mat.alloc((size_t)32*3*largest*nz);
    const double one=1;
    for (int f0=0; f0<nf; f0+=32) {
        design.clear();
        for (int f=f0; f<std::min(nf,f0+32); ++f) {
            if (!ds.hasS_h[f]) die("missing stress label");
            const int a = ds.da[f], na=ds.na[f];
            const double w = ds.regime[f] == "close" ? .03 : 1.;
            close += w != 1.;
            total += w;
            std::fill(scratch.begin(),scratch.end(),0.);
            for (int j=0; j<na; ++j)
                for (int k=0; k<n; ++k) scratch[k] += te[(a+j)*n+k]/na;
            scratch[n]=(ds.Eraw[f]-E[f])/na;
            for (int k=0; k<nz; ++k) mean[k] += w*scratch[k];
            accumulate(ge,scratch.data(),w);
            for (int j=9*f; j<9*(f+1); ++j) {
                for (int k=0; k<n; ++k) scratch[k] = tv[j*n+k]/ds.vol_h[f];
                scratch[n]=ds.Sraw[j]-V[j]/ds.vol_h[f];
                accumulate(gs,scratch.data(),w);
            }
            const size_t off = design.size();
            design.resize(off+(size_t)3*na*nz);
            CK(cudaMemcpy2D(design.data()+off,nz*sizeof(double),ds.tF.p+(size_t)3*a*n,n*sizeof(double),n*sizeof(double),3*na,cudaMemcpyDeviceToHost));
            for (int j=0; j<3*na; ++j) design[off+j*nz+n]=ds.Fraw[3*a+j]-F[3*a+j];
            if (w!=1.) for (size_t j=off; j<design.size(); ++j) design[j]*=std::sqrt(w);
        }
        CK(cudaMemcpyAsync(mat.p, design.data(), design.size()*sizeof(double), cudaMemcpyHostToDevice, m.st));
        if (cublasDgemm(m.cb,CUBLAS_OP_N,CUBLAS_OP_T,nz,nz,design.size()/nz,&one,mat.p,nz,mat.p,nz,&one,gram.p,nz)!=CUBLAS_STATUS_SUCCESS)
            die("tail normal equations");
        CK(cudaStreamSynchronize(m.st));
    }
    if (!close) die("missing close regime");
    gram.down(gf,(size_t)nz*nz);
    accumulate(ge,mean.data(),-1./total);
    for (int i=0; i<nz*nz; ++i) G[i]=gf[i]/gf.back()+.001*ge[i]/ge.back()+.01*gs[i]/gs.back();
    for (int j=0; j<n; ++j) {
        G[j*nz+j]*=1.+.0001*(1.+std::pow((j%36)/8.,4));
        z[j]=G[n*nz+j];
        for (int k=0; k<=j; ++k) {
            double x=G[j*nz+k];
            for (int t=0; t<k; ++t) x-=G[j*nz+t]*G[k*nz+t];
            if (j==k && !(x>0)) die("singular tail fit");
            G[j*nz+k]=j==k ? std::sqrt(x) : x/G[k*nz+k];
        }
        for (int k=0; k<j; ++k) z[j]-=G[j*nz+k]*z[k];
        z[j]/=G[j*nz+j];
    }
    double de=mean[n];
    for (int j=n-1; j>=0; --j) {
        for (int k=j+1; k<n; ++k) z[j]-=G[k*nz+j]*z[k];
        z[j]/=G[j*nz+j]; de-=mean[j]*z[j];
    }
    de/=total;
    FILE* out=std::fopen(argv[3],"w");
    if (!out) die("cannot write tail fit");
    std::fprintf(out,"%.17g\n",de);
    for (int j=0; j<n; ++j) std::fprintf(out,"%.17g\n",z[j]);
    std::fclose(out);
    std::printf("tail: %d train (%d close, weight .03); original E/F/S %.6f %.6f %.6f; de %.9g\n",nf,close,r.e_rmse,r.f_rmse,r.s_rmse,de);
}
