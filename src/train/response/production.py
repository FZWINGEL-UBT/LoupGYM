"""Specialize SHA-pinned Shell+water core privately. Retain the single Relay image list."""
from pathlib import Path
import sys

work, shell = map(Path, sys.argv[1:])
relay = shell.parent/'relay'


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'parent changed: {old}')
    return s.replace(old, new)


def block(s, start, end):
    a = s.index(start)
    return s[a:s.index(end,a)]


def span(s, start, end, new=''):
    return replace(s, block(s,start,end), new)


s=(relay/'relay.cuh').read_text()
s=span(s,'    int ns, hidden, mode;', '    double radius()', '''    int ns, hidden, mode; // 0 local,1 polar,2 linear,3 quadratic,4 shifted,5 free bilinear
    double R,L,taper; // local radius a; bridge radius R; local taper width
    __host__ __device__ bool collective()const{return mode==2||mode==3;}
    __host__ __device__ int source()const{return 120;}
    __host__ __device__ int head()const{return 143;}
    __host__ __device__ int out()const{return head()+66*hidden+1;}
    __host__ __device__ int stride()const{return out()+(collective()?(mode-1)*hidden:0);}
    __host__ __device__ int filter(int i,int j)const{return ns*stride()+16*(2*i+j);}
    __host__ __device__ int bridge()const{return ns*stride()+(collective()?64:0);}
    int size()const{return bridge()+(mode==5?384:mode?192:0);}
    bool valid_mode()const{return ns==2&&mode>=0&&mode<=5;}
''')
(work/'relay.cuh').write_text(s)

s=(work/'packed.cuh').read_text()
s=replace(s,'template<bool water> __global__ void moments','template<bool collective> __global__ void moments')
s=replace(s,'Source<float>* Z,Coordinates pos){','''Source<float>* Z,Coordinates pos,float* field){
    constexpr bool water=true;
    float long_sum=0;
    const float* model=p;''')
s=replace(s,'        packed[e]={x.x,x.y,x.z,0};','''        float slope=0;
        if constexpr(collective){
            auto u=x*float(1/c.L);float ds=u.dot(u);
            if(ds<1)long_sum+=density(ds).eval<true>(model+c.filter(a,g.sp[j]),slope);
        }
        packed[e]={x.x,x.y,x.z,slope};''')
s=replace(s,'    if(!l&&c.mode&&c.packet(a))Z[i]=','''    if constexpr(collective){long_sum=sum(long_sum);if(!l)field[i]=long_sum;}
    if(!l)Z[i]=''')
(work/'packed.cuh').write_text(s)

s=(work/'kernels.cuh').read_text()
s=replace(s,'#include "response.cuh"','')
s=replace(s,'#include "packed.cuh"','#include "bridge.cuh"\n#include "packed.cuh"')
s=replace(s,'Local<T>* X,Source<T>* Z){','''Local<T>* X,Source<T>* Z,T* field){
    T long_sum{};const R* model=p;''')
s=replace(s,'            if(val(s)<c.R*c.R){','''            if(field){
                auto u=x*T(1/c.L);T ds=u.dot(u);
                if(val(ds)<1){T slope;long_sum+=density(ds).template eval<true>(model+c.filter(a,g.sp[g.dst[e]]),slope);}
            }
            if(val(s)<c.R*c.R){''')
s=replace(s,'    if(!l&&c.mode&&c.packet(a))Z[i]=','''    if(field){long_sum=sum(long_sum);if(!l)field[i]=long_sum;}
    if(!l)Z[i]=''')
# Local-only and all bridge controls use *all* 64 columns, including a
# learned 7th vector and 9th scalar from short-range moments only.
s=span(s,'// Unique slots','template<class C,class T,class R> RD Vec<T> reverse_local',
       block((relay/'kernels.cuh').read_text(),'// Unique slots','// Transposed derivative'))
s=replace(s,'const Field<T>* M,Local<T>* G,Field<T>* beta,R* stats,const R* transpose){',
          'const Source<T>* M,Local<T>* G,Field<T>* beta,R* stats,const R* transpose,const T* field,Packet<T>* packet){')
s=replace(s,'if(l==0)h.m=c.mode?M[i]:Field<T>{};','if(l==0)h.m=M[i].z;')
s=replace(s,'    T E{};\n    if(l<H){','''    T E{},lambda{},rho=field?field[i]:T(0);
    if(l<H){''')
s=span(s,'        T f=sigmoid(q),s=q*f,a=', '            #pragma unroll 4', '''        T f=sigmoid(q),s=q*f,coef=T(.1)*T(u[l]);
        T seed=energy_seed<T>(t);
        if(field){
            int ai=base+66*H+1+l;T a=T(.025)*T(p[ai]),k=c.mode==3?T(.025)*T(p[ai+H]):T(0);
            lambda=(a+rho*k)*s;
            coef+=rho*(a+T(.5)*rho*k);
            if constexpr(!std::is_arithmetic_v<T>){
                grad(gradp,ai,seed*T(.025)*s*rho);
                if(c.mode==3)grad(gradp,ai+H,seed*T(.0125)*s*rho*rho);
            }
        }
        E=coef*s;
        h.dh[l]=seed*coef*f*(T(1)+q*(T(1)-f));
        if constexpr(!std::is_arithmetic_v<T>){
            grad(gradp,base+65*H+l,seed*T(.1)*s);grad(gradp,base+64*H+l,h.dh[l]);
''')
s=replace(s,'    if constexpr(std::is_arithmetic_v<T>){E=sum(E);', '''    if(packet){
        if(field)lambda=sum(lambda);
        if(!l)packet[i].f=publish(c.mode,h.m,lambda);
    }
    if constexpr(std::is_arithmetic_v<T>){E=sum(E);''')
(work/'kernels.cuh').write_text(s)

# One union CSR with paired image slots. Never build an unused shell CSR.
s=(relay/'dynamics.cuh').read_text()
parent=(work/'dynamics.cuh').read_text()
s=span(s,'inline std::string field(', '// A bin is at least',block(parent,'#include "audit.cuh"','#include "lists.cuh"'))
s=span(s,'    Replay replay;', '    replay.record(step);',block(parent,'    const bool parity=', '    replay.record(step);'))
s=replace(s,'            if (rebuild()) replay.record(step);','''            if (rebuild()) replay.record(step);
            if(parity){evaluate();compare_static(predict,s,x.p,F.p,W.p,E.p,rebuilds);}''')
s=replace(s,'        check(cudaStreamBeginCapture','        if(std::getenv("SHELL_GRAPH_OFF"))return;\n        check(cudaStreamBeginCapture')
(work/'dynamics.cuh').write_text(s)
s=(shell/'audit.cuh').read_text().replace('b(f,predict.c,0)','b(f,predict.c.radius(),0)').replace('n,b.m,b.ne','n,b.m').replace(' local=%d shell=%d',' edges=%d')
(work/'audit.cuh').write_text(s)
