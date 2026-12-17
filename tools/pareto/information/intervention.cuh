// Diagnostic for the pinned 2s/1p quadratic-head water checkpoint ONLY.
// Included inside namespace loupt. Ordered O,H,H is verified before use.
// User Loup-Information §1: tapered outer fields, not projected forces.
struct Change {
    int parity, band, receiver, sender, source_project;
    double aa,ab,ba,bb,p;
    __device__ void apply(double *z,bool transpose=false) const {
        double x=z[0],y=z[1];
        z[0]=aa*x+(transpose?ba:ab)*y;
        z[1]=(transpose?ab:ba)*x+bb*y;
        for(int k=2;k<5;++k)z[k]*=p;
    }
};
static Change cut{};
static double *outer=nullptr;
struct Fields {
    const int *z,*row,*j;
    const double *x,*q,*v,*ss,*sd,*dd1,*dd2;
};
struct EdgeInfo {
    double r,u[3],w,dw,K[5],dK[5],packet[5],dot;
    __device__ void init(Fields a,Change c,int i,int e,int j){
        const double* x=a.x+3*e;
        r=sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
        if(r>=4.8||(c.band&&r<=3.3)||!(c.sender&(1<<a.z[j]))){w=0;return;}
        w=1;dw=0;
        if(c.band&&r<3.6){
            double t=(r-3.3)/.3;
            w=t*t*t*(10+t*(-15+6*t));dw=100*t*t*(1-t)*(1-t);
        }
        double phi[8],dphi[8];
        radial<double>(r,4.8,2.,8,phi,dphi);
        for(int k=0;k<5;++k)K[k]=dK[k]=0;
        #pragma unroll
        for(int n=0;n<8;++n){
            int l=8*(a.z[i]+a.z[j])+n;
            double coeff[]={a.ss[2*l],a.ss[2*l+1],a.sd[l],a.dd1[l],a.dd2[l]};
            #pragma unroll
            for(int k=0;k<5;++k){K[k]+=phi[n]*coeff[k];dK[k]+=dphi[n]*coeff[k];}
        }
        for(int k=0;k<2;++k)packet[k]=a.q[2*j+k];
        for(int k=0;k<3;++k){u[k]=x[k]/r;packet[2+k]=a.v[3*j+k];}
        if(c.source_project)c.apply(packet);
        dot=0;
        for(int k=0;k<3;++k)dot+=packet[2+k]*u[k];
    }
    __device__ void forward(double* acc)const{
        acc[0]+=w*(K[0]*packet[0]+K[2]*dot);
        acc[1]+=w*K[1]*packet[1];
        for(int k=0;k<3;++k)acc[2+k]+=w*((K[4]*dot-K[2]*packet[0])*u[k]+K[3]*packet[2+k]);
    }
    __device__ void reverse(Change c,int j,const double *b,double *g,double *qb,double *vb)const{
        double bu=0,bv=0;
        for(int k=0;k<3;++k){bu+=u[k]*b[2+k];bv+=packet[2+k]*b[2+k];}
        double dk[]={packet[0]*b[0],packet[1]*b[1],dot*b[0]-packet[0]*bu,bv,dot*bu};
        double dr=0;
        for(int k=0;k<5;++k)dr+=dk[k]*(dw*K[k]+w*dK[k]);
        double a=K[2]*b[0]+K[4]*bu,y=K[4]*dot-K[2]*packet[0];
        double bp[5]={w*(K[0]*b[0]-K[2]*bu),w*K[1]*b[1]};
        for(int k=0;k<3;++k){
            double du=a*(packet[2+k]-dot*u[k])+y*(b[2+k]-bu*u[k]);
            g[k]+=dr*u[k]+w*du/r;
            bp[2+k]=w*(u[k]*a+K[3]*b[2+k]);
        }
        if(c.source_project)c.apply(bp,true);
        for(int k=0;k<2;++k)atomicAdd(qb+2*j+k,bp[k]);
        for(int k=0;k<3;++k)atomicAdd(vb+3*j+k,bp[2+k]);
    }
};
// One warp per atom. Forward: gather the contribution to subtract. Reverse:
// apply -P^T to the native field cotangents, including the paired row; then
// accumulate directly into the native edge-gradient and local packet buffers.
template<bool Reverse>
__global__ void apply_edges(int n,Fields a,Change c,double* field,const double* qs=nullptr,
                            const double* ps=nullptr,double* g=nullptr,double* qb=nullptr,double* vb=nullptr){
    int lane=threadIdx.x%32,i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=n||!(c.receiver&(1<<a.z[i])))return;
    double x[5]={};
    if(Reverse){
        int other=c.parity?i+(i%3==1?1:-1):i;
        for(int k=0;k<5;++k){
            double b=k<2?qs[2*i+k]:ps[3*i+k-2];
            double d=k<2?qs[2*other+k]:ps[3*other+k-2];
            x[k]=c.parity?-.5*(b+c.parity*d):-b;
        }
        if(!c.source_project)c.apply(x,true);
    }
    for(int e=a.row[i]+lane;e<a.row[i+1];e+=32){
        EdgeInfo edge;int j=a.j[e];edge.init(a,c,i,e,j);
        if(!edge.w)continue;
        if(Reverse)edge.reverse(c,j,x,g+3*e,qb,vb);
        else edge.forward(x);
    }
    if(!Reverse)for(int k=0;k<5;++k){
        for(int h=16;h;h>>=1)x[k]+=__shfl_down_sync(~0u,x[k],h);
        if(!lane)field[5*i+k]=x[k];
    }
}
__global__ void subtract_field(int n,const int *species,Change c,const double* field,double* qs,double* ps){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||!(c.receiver&(1<<species[i])))return;
    int other=c.parity?i+(i%3==1?1:-1):i;
    double x[5];
    for(int k=0;k<5;++k)x[k]=c.parity?.5*(field[5*i+k]+c.parity*field[5*other+k]):field[5*i+k];
    if(!c.source_project)c.apply(x);
    for(int k=0;k<2;++k)qs[2*i+k]-=x[k];
    for(int k=0;k<3;++k)ps[3*i+k]-=x[2+k];
}
