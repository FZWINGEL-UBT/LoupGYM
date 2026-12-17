"""Specialize the native sparse-shell engine in a private build directory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SHELL = ROOT.parent / 'shell'
OUT = Path(sys.argv[1])
subprocess.run([sys.executable, SHELL / 'generate.py', OUT], check=True)


def patch(text, old, new):
    if old not in text:
        raise ValueError(f'Shell template changed at {old!r}')
    return text.replace(old, new)


def span(text, begin, end, sub=''):
    a = text.index(begin)
    return text[:a] + sub + text[text.index(end, a):]


def put(name, text):
    (OUT / name).write_text(text)


s = (OUT / 'relay.cuh').read_text()
s = span(s, '    __host__ __device__ int source()', '    double radius()', '''    __host__ __device__ int hub()const{return ns==2?0:1;}
    __host__ __device__ int oxygen()const{return ns==2?0:2;}
    __host__ __device__ bool packet(int z)const{return z==oxygen()||(mode==19&&z==hub());}
    bool valid_mode()const{return !mode||(mode>=3&&mode<=8)||mode==15||mode==19;}
    __host__ __device__ int head()const{return ns*13*12;}
    __host__ __device__ int stride()const{return head()+26*32+1;}
    __host__ __device__ int packet_base(int z)const{return ns*stride()+(z==oxygen()?0:5*33);}
    __host__ __device__ int shell_base()const{return ns*stride()+((mode==19&&ns==3)?9:5)*33;}
    int size()const{return shell_base()+mode;}
''')
s = patch(s, 'Domain local,field;', 'Domain local;const float4* controls;')
s = patch(s, 'Vec<T> v[6]; Mat<T> Q[4];', 'Vec<T> v[4]; Mat<T> Q;')
s = patch(s, 'Field<T> z; Vec<T> u; Mat<T> B;', 'Field<T> z;')
s = span(s, 'struct Slots', '} // namespace relay')
# Twelve independent B-spline controls: nine uniform intervals plus three
# support points. Slopes with respect to the warped coordinate scale by 9/12.
s = patch(s, 'T(12)*y; k=min(11', 'T(9)*y; k=min(8')
s = patch(s, 'ds[0]=T(-6)', 'dy=dy*T(.75);ds[0]=T(-6)')
s = patch(s, 'slot*15', 'slot*12')
put('relay.cuh', s)
s = (OUT / 'packed.cuh').read_text()
put('packed.cuh', span(s, '// Accumulate the whole row', '} // namespace relay'))
s = (OUT / 'kernels.cuh').read_text()
put('kernels.cuh', span(s, 'template<class T,class R> __global__ void local_forward', 'template<class R> __global__ void collect'))
# Only change the memory layout; use the parent's response and source Jacobian.
s = (SHELL / 'response.cuh').read_text()
s = patch(s, 'c.hub()*c.stride()+120', 'c.shell_base()')
s = patch(s, 'norm+=128*', 'norm+=48*')
put('response.cuh', patch(s, 'norm[64+k]', 'norm[24+k]'))

s = (OUT / 'soap.cuh').read_text()
s = patch(s, 'int species, int hidden', 'int species, int mode')
s = span(s, '        const int shape', '        state_.alloc', '''        std::vector<std::pair<int,int>> shape;
        for(int z=0;z<species;z++){
            for(int j=0;j<species;j++)shape.emplace_back(13,12);
            shape.insert(shape.end(),{{24,32},{32,1},{32,1},{1,1}});
        }
        // Independent packet rows: activating q does not mix its optimizer
        // geometry with the four gamma rows of the polar control.
        for(int j=0;j<(mode==19&&species==3?9:5);j++)shape.emplace_back(33,1);
        if(mode)shape.emplace_back(mode,1);
        long count=0;
        for(auto [r,c]:shape)count+=r*c;
''')
s = span(s, '        for (int z = 0;', '                const bool matrix', '        for (auto [rows,cols] : shape) {\n')
s = patch(s, '            }\n        }\n        nsoap_', '        }\n        nsoap_')
put('soap.cuh', s)

s = (OUT / 'train.cuh').read_text()
s = patch(s, 'SHL1', 'CMP1')
s = patch(s, '(c.hidden!=16&&c.hidden!=32)', 'c.hidden!=32')
s = span(s, '            // Low and high frequency', '    void save(', '''            for(int b=0;b<c.ns;b++)for(int j=0;j<filters;j++)for(int k=0;k<knots;k++){
                double f0=std::cos((.6+(j%4))*3.14159265*(k-1)/9+.5*z+.3*j+1.4*b);
                float u=.5f*(f0+.1*rand(rng));
                // Initialize V0 on oxygen from Ti or H with a smooth profile.
                // Every control, including the initially suppressed ones, trains.
                if(z==c.oxygen()&&j==8){
                    const bool water=c.ns==2;double r=water?1.26:2.42,s=r*r,y=s/(c.R*c.R);
                    if(water)y*=(c.R*c.R+1.15*1.15)/(s+1.15*1.15);
                    u=b==1?float(.8/(1+exp(5*(k-1-9*y)))):0;
                }
                w[b*pair_size+j*knots+k]=u;
            }
            for(int j=0;j<D*H;j++)w[c.head()+j]=.14f*rand(rng);
            for(int j=0;j<H;j++)w[c.head()+(D+1)*H+j]=.02f*rand(rng);
        }
        for(int z:{c.oxygen(),c.hub()}){
            auto A=p.data()+c.packet_base(z);
            for(int j=0;j<(z==c.oxygen()?5:4);j++)for(int l=0;l<H;l++)A[j*(H+1)+l]=.07f*rand(rng);
            A[H]=1;
            if(c.ns==2||c.mode!=19)break;
        }
    }
''')
for before, after in [('128*c.ns','2*D*c.ns'), ('c.ns*128','c.ns*2*D'), ('b.n*64','b.n*D'), ('i*64+k','i*D+k'),
                      ('z*128+k','z*2*D+k'), ('k<64','k<D'), ('j+64','j+D'), ('k<9?.08:k<37?.012:k<47?.006:.003','k<8?.08:k<18?.012:k==18?.006:.003'),
                      ('m.c.ns,m.c.hidden','m.c.ns,m.c.mode')]:
    s = patch(s, before, after)
s = span(s, '    auto start=std::chrono', '    for(int ep=1;')
s = span(s, '            printf("epoch=', 's.print("valid")', '            printf("epoch=%d steps=%d ",ep,n);')
put('train.cuh', s)

s = (OUT / 'main.cu').read_text()
s = patch(s, '(c.hidden!=16&&c.hidden!=32)', 'c.hidden!=32')
s = span(s, '    vector<int> offsets=', '        vector<double> d(c.size())', '''    vector<int> offsets{0};
    for(int z=0;z<c.ns;z++){
        int base=z*c.stride();
        for(int j=1;j<=c.ns;j++)offsets.push_back(base+j*pair_size);
        for(int j:{D,D+1,D+2})offsets.push_back(base+c.head()+j*H);
        offsets.push_back(base+c.stride());
    }
    for(int j=offsets.back();j<c.shell_base();j+=H+1)offsets.push_back(j+H+1);
    if(c.mode)offsets.push_back(c.size());
    int blocks=int(offsets.size())-1;double worst=0;
    for(int k=0;k<blocks;k++){
        int a=offsets[k],end=offsets[k+1];
''')
s = patch(s, 'gradient species=%d block=', 'gradient block=')
s = patch(s, 'z,k,exact,fd,err', 'k,exact,fd,err')
s = patch(s, 'blocks*c.ns,worst', 'blocks,worst')
put('main.cu', patch(s, 'shell system=', 'compact system='))
