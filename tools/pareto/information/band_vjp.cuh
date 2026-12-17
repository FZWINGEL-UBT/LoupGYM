// Validation-only direct replacement. Frozen OHH records; no nearest/sort.
// This extra O-centric graph reaches 5.5 A; the archive's 4.8 A list cannot
// represent every bridge. All forces are derivatives of the modified head.
static double *band_d,*band_b;
constexpr double v0=.9846596653565114, v1=-.17448594046513613;
__global__ void add_contrast(int n,const double* d,double* phi){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double x=d[i];
    phi[6*i+2]+=v0*x;phi[6*i+3]+=v1*x;
    phi[6*i+4]-=v0*x;phi[6*i+5]-=v1*x;
}
__global__ void contrast_seed(int n,const double* phi,double* seed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)seed[i]=v0*(phi[6*i+2]-phi[6*i+4])+v1*(phi[6*i+3]-phi[6*i+5]);
}
struct BandVec {
    double x[3];
    __device__ double s()const{return x[0]*x[0]+x[1]*x[1]+x[2]*x[2];}
    __device__ BandVec operator-(BandVec a)const{return {{x[0]-a.x[0],x[1]-a.x[1],x[2]-a.x[2]}};}
};
struct BandRow {BandVec a,b;int start,end;};
struct BandEdge {BandVec x;int j;};
struct Band {int profile;double o,h;};
struct Window {double w,d;};
__device__ Window bgate(double s,double a,double b){
    double t=(s-a)/(b-a);
    if(t<=0)return {0,0};
    if(t>=1)return {1,0};
    return {t*t*t*(10+t*(-15+6*t)),30*t*t*(1-t)*(1-t)/(b-a)};
}
__device__ Window annular(BandVec y){
    double s=y.s(),inv=1./(4.8*4.8),z=1-s*inv;
    if(s<=3.3*3.3||z<=0)return {0,0};
    double r=sqrt(s);auto m=bgate(r,3.3,3.6);
    return {m.w*z*z*z,z*z*(.5*m.d*z/r-3*inv*m.w)};
}
// x = sender minus O, y_a = H_a minus sender = h_a - x. Use both x- and
// y-derivative terms, including the direct gradient at the receiving oxygen.
template<bool Reverse>
__global__ void band_eval(int n,Band b,const BandRow* rows,const BandEdge* edges,
                          double* d,const double* seed,double* force,double* vir){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=n)return;
    auto row=rows[i];
    double sum=0,local[18]={};
    for(int e=row.start+lane;e<row.end;e+=32){
        auto item=edges[e];bool h=item.j%3!=0;
        if(h&&!b.profile)continue;
        auto x=item.x;double s=x.s();
        double lo=h?1.32:1.6,mid=h?1.68:2.18,rc=h&&b.profile==1?3.6:5.5;
        auto w=s<mid*mid?bgate(s,lo*lo,mid*mid):bgate(s,rc*rc,(rc-.55)*(rc-.55));
        if(!w.w)continue;
        auto y=row.a-x,z=row.b-x;
        Window a=annular(y),c=annular(z);
        double k=h?b.h:b.o;
        if(!Reverse){sum+=.5*k*w.w*(a.w-c.w);continue;}
        double scale=k*seed[i];
        for(int p=0;p<3;++p){
            // gradients of the independent x, y_a and y_b coordinates.
            double dx=scale*w.d*x.x[p]*(a.w-c.w), da=scale*w.w*a.d*y.x[p],db=-scale*w.w*c.d*z.x[p];
            local[p]+=dx;local[3+p]-=da;local[6+p]-=db;
            atomicAdd(force+3*item.j+p,da+db-dx);
            for(int q=0;q<3;++q)local[9+3*p+q]+=dx*x.x[q]+da*y.x[q]+db*z.x[q];
        }
    }
    if(!Reverse){
        for(int m=16;m;m/=2)sum+=__shfl_down_sync(~0u,sum,m);
        if(!lane)d[i]=sum;
    }else{
        for(int k=0;k<18;++k){
            double a=local[k];
            for(int m=16;m;m/=2)a+=__shfl_down_sync(~0u,a,m);
            if(!lane)atomicAdd(k<9?force+9*i+k:vir+9*(i/216)+k-9,a);
        }
    }
}
