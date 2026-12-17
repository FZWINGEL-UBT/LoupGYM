"""Build the sparse-shell specialization of a pinned native Relay snapshot.

Output is private to the build. No modification of Relay or LoupMD sources.
"""
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True, parents=True)
SHA = {
    'dynamics.cuh':'68c1697fe6b0be040a24af107cdc022b76e4bd5e3dc388fabe9e4fd2b838f9e3',
    'kernels.cuh':'730eb06773329a05866429a036b6ab8b7b7d961fb28a602aee608314a95d1ec9',
    'main.cu':'7e403a13290d749fab21c14997d71d501b872010a3c2af56b509c7b299e6d859',
    'relay.cuh':'6dac013187d20e666e3c21b4a71f078a1fa0b0024c9f021b73966ebfc101cc2a',
    'soap.cuh':'dda8482ab2d30a28e8b24c410ad2a2c9afe56f68d418f47bd02ea1816823d0b0',
    'three_hop.cuh':'8e9fad801b725b437113465af66266b85cf9be662f86c5e4144a079c0712c19d',
    'train.cuh':'8cc1f1b1c520f690221fa8afbff64dcbef25641a51ebc337af3ee3fbf1046f7f',
}

def source(name):
    text = (ROOT.parent / 'relay' / name).read_text()
    if sha256(text.encode()).hexdigest() != SHA[name]:
        raise ValueError(f'Native Relay base changed: {name}')
    return text

def put(name, text):
    (OUT / name).write_text(text)

def span(text, begin, end, sub=''):
    a = text.index(begin)
    return text[:a] + sub + text[text.index(end, a):]

s = source('relay.cuh')
s = span(s,'    int ns, hidden, mode;', '    __host__ __device__ int head()', '''    int ns, hidden, mode;
    double R,L,taper;
    __host__ __device__ int source()const{return 120+75;}
    __host__ __device__ int hub()const{return ns==2?0:1;}
    __host__ __device__ int oxygen()const{return ns==2?0:2;}
    __host__ __device__ bool packet(int z)const{return z==oxygen()||(mode==19&&z==hub());}
    bool valid_mode()const{return !mode||(mode>=3&&mode<=8)||mode==15||mode==16||mode==19||mode==20||mode==21;}
''')
s = s.replace('struct Graph {','''struct ShellCSR {
    int n;const int *hubs,*row,*dst,*in,*index,*ref;const unsigned char* image;
};
struct Graph {''').replace('    double *W;', '    double *W; ShellCSR shell;')
put('relay.cuh',s)

s = source('three_hop.cuh')
s = span(s,'// Frozen polar inference.', 'RD Vec<float> displacement')
s = span(s,'template<bool water> __global__ void prepare_sender', '// Accumulate the whole row')
s = span(s,'// The scalar adjoint', '} // namespace relay')
s = s.replace('template<bool water,bool sender>', 'template<bool water>').replace('const float* theta,','')
s = s.replace('!sender&&pos.x','pos.x')
s = span(s,'        if constexpr(sender)', '        float s=x.dot(x);', '''        x=geometry_edge(g,pos,xi,i,e,j);
        packed[e]={x.x,x.y,x.z,0};
''')
s = s.replace('float factor=sender?1+theta[j]:1;','').replace('k==u.nm-1?w*factor:w','w')
s = s.replace('if(!l)Z[i]=','if(!l&&c.mode&&c.packet(a))Z[i]=')
put('packed.cuh',s)

s = source('kernels.cuh').replace('#include "three_hop.cuh"','#include "packed.cuh"\n#include "response.cuh"')
s = span(s,'// One warp owns', 'template<class T,class R> __global__ void local_forward')
s = s.replace('Source<T>* Z,const T* theta)', 'Source<T>* Z)').replace(',factor=T(1)','')
s = s.replace('if(theta)factor+=theta[j];','').replace('if(c.mode==4)w=w*factor;', '')
s = s.replace('sum(c.mode==3&&k==slot.nm-1?w*factor:w)','sum(w)').replace('if(!l&&c.mode)Z[i]', 'if(!l&&c.mode&&c.packet(a))Z[i]')
s = span(s,'template<class T,class R,int mode=0,class C> __global__ void field_forward', '// Unique slots')
# Keep Relay mode-0 64-column local head, but remove unused packet backprop.
s = s.replace('Local<T>& G,Field<T>& beta','Local<T>& G').replace('if(l==8)beta.q=d[8];','').replace('if(l<7){','if(l<6){')
s = span(s,'            if(l==6){','        }\n        if(l>=8','            G.v[l]=a;\n')
s = s.replace('const Field<T>* M,Local<T>* G,Field<T>* beta,','Local<T>* G,').replace('c.mode?M[i]:Field<T>{}', 'Field<T>{}').replace('h.back(l,G[i],beta[i])','h.back(l,G[i])')
s = span(s,'// Transposed derivative','template<class C,class T,class R> RD Vec<T> reverse_local')
s = s.replace('T& energy,T theta,T* adj','T& energy')
s = span(s,'        if(c.mode==3&&k==u.nm-1)','        if(k<u.nv)')
s = span(s,'        if(c.mode==4){','        if constexpr(std::is_arithmetic_v<T>)')
s = span(s,'template<class T,class R,int mode=0,class C> __global__ void reverse','template<class R> __global__ void collect')
s = span(s,'template<class T,class R> struct Engine','} // namespace relay')
put('kernels.cuh',s+'\n#include "schedule.cuh"\n')

s = source('dynamics.cuh')
# A full image stencil is already visited for every bin. One bin in a
# dimension still covers all ±1 images if its face height exceeds the list
# radius. Do not silently drop distinct images of the same pair.
s = s.replace('if (!(k > 2))','if (!(k > 1))').replace('exceed 2*(cutoff+skin)','exceed cutoff+skin')
s = s.replace('inline std::string field(', '#include "audit.cuh"\ninline std::string field(')
s = s.replace('const std::string prefix = water ?', '''const char* thermal=std::getenv("SHELL_THERMAL_SEED");
    const std::string prefix = thermal ? "species:S:1:pos:R:3" : water ?''')
s = s.replace('double3 x, p;', 'double3 x, p{};')
s = s.replace('(water && !(row >> molecule))', '(!thermal && water && !(row >> molecule))')
s = s.replace('!(row >> p.x >> p.y >> p.z)', '(!thermal && !(row >> p.x >> p.y >> p.z))')
s = s.replace('const Box base = h;', '''if(thermal)thermal_start(s,std::stoi(thermal),masses);
    const Box base = h;''')
s = s.replace('    Replay replay;', '''    const bool parity=std::getenv("SHELL_MD_CHECK")!=nullptr;
    Replay replay;''')
s = s.replace('''    evaluate();
    check(cudaStreamSynchronize(0));''', '''    evaluate();
    if(parity)compare_static(predict,s,x.p,F.p,W.p,E.p,0);
    check(cudaStreamSynchronize(0));''')
s = s.replace('            if (rebuild()) replay.record(step);','''            if (rebuild()) replay.record(step);
            if(parity){evaluate();compare_static(predict,s,x.p,F.p,W.p,E.p,rebuilds);}''')
s = s.replace('// A bin is at least', '#include "lists.cuh"\n// A bin is at least')
s = s.replace('unsigned char* image) {','unsigned char* image,ShellBuild shell) {')
s = s.replace('hit=(code!=13 || i<j) && dot(d,d)<=radius2;', '''double d2=dot(d,d);
                hit=(code!=13 || i<j) && d2<=radius2;
                if(hit&&shell.species){
                    if(d2<=shell.shell2){shell.emit<fill>(i,j,im,total);shell.emit<fill>(j,i,26-im,total);}
                    hit=d2<=shell.local2;
                }''')
s = s.replace('        check(cudaStreamBeginCapture', '        if(std::getenv("SHELL_GRAPH_OFF"))return;\n        check(cudaStreamBeginCapture')
s = s.replace('total(1);','total(2);\n    Child child(predict.c,s.species,z.p,skin);')
s = s.replace('int* data, int length) {','int* data, int length,int* dest) {').replace('Async(cursor.p,data,', 'Async(dest,data,')
s = s.replace('prefix(starts.p,nb);','prefix(starts.p,nb,cursor.p);').replace('prefix(row.p,n);','prefix(row.p,n,cursor.p);')
s = s.replace('check(cudaMemsetAsync(total.p,0,sizeof(*total.p)));','child.reset(n);check(cudaMemsetAsync(total.p,0,2*sizeof(*total.p)));')
s = s.replace('total.p,nullptr,nullptr,nullptr);','total.p,nullptr,nullptr,nullptr,child.b);')
s = s.replace('unsigned long long count;\n        check(cudaMemcpy(&count,total.p,sizeof(count),cudaMemcpyDeviceToHost));', '''unsigned long long counts[2];
        check(cudaMemcpy(counts,total.p,sizeof(counts),cudaMemcpyDeviceToHost));
        auto count=counts[0];''')
s = s.replace('            predict.reserve(n,capacity);\n        }','''        }
        // Both pointer sets live across replays. Counts in row/in change in
        // place; either allocation growing invalidates the captured graph.
        grow=child.allocate(n,counts[1],prefix)||grow;
        if(grow)predict.reserve(n,capacity,child.capacity);''')
s = s.replace('total.p,dst.p,rev.p,image.p);','total.p,dst.p,rev.p,image.p,child.b);')
s = s.replace('dx.p,E.p,F.p,W.p}', 'dx.p,E.p,F.p,W.p,child.view()}')
put('dynamics.cuh',s)

s = source('soap.cuh').replace('int hidden, bool prepass','int hidden').replace('{species * (prepass ? 6 : 5), 15}', '{75, 1}')
put('soap.cuh',s)

s = source('train.cuh')
s = s.replace('    int n,m;double energy,vol;', '''    Buffer<int> hubs,roff,rdst,in,index,refs;
    int n,m,nh=0,ne=0;double energy,vol;
    ShellCSR view()const{return {nh,hubs.p,roff.p,rdst.p,in.p,index.p,refs.p,nullptr};}''')
s = s.replace('const Frame& f,double cutoff,double offset','const Frame& f,Config c,double offset')
s = s.replace('auto h=loupt::build_edges(f,cutoff);','auto h=loupt::build_edges(f,c.radius());')
s = s.replace('        for(auto& v:h.vec)v=-v;', '''        if(c.mode){
            vector<int> hub,row(n+1),to,refedge,back(n+1);
            for(int i=0;i<n;i++){
                if(f.sp[i]==c.hub()){
                    hub.push_back(i);
                    for(int e=h.row[i];e<h.row[i+1];e++)if(f.sp[h.snd[e]]==c.oxygen()){
                        const double* v=&h.vec[3*e];
                        if(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]<c.L*c.L){to.push_back(h.snd[e]);refedge.push_back(e);back[h.snd[e]+1]++;}
                    }
                }
                row[i+1]=int(to.size());
            }
            std::partial_sum(back.begin(),back.end(),back.begin());auto next=back;
            nh=int(hub.size());ne=int(to.size());vector<int> bySender(ne);
            for(int e=0;e<ne;e++)bySender[next[to[e]]++]=e;
            if(nh)hubs.upload(hub.data(),nh);
            roff.upload(row.data(),n+1);in.upload(back.data(),n+1);
            if(ne){rdst.upload(to.data(),ne);refs.upload(refedge.data(),ne);index.upload(bySender.data(),ne);}
        }
        for(auto& v:h.vec)v=-v;''')
s = s.replace('E.p,F.p,W.p};', 'E.p,F.p,W.p,b.view()};').replace('Batch>(f[i],c.radius(),offset)','Batch>(f[i],c,offset)')
s = s.replace('j<c.source()/15','j<8').replace('(j<8?.5:.12)','(.5)')
s = s.replace('            for(int j=0;j<64*c.hidden;', '''            // Matched initialization for every arm: a physical smooth bond
            // profile, not a hard site assignment. It remains fully trainable.
            if(z==c.oxygen()){
                bool water=c.ns==2;int m=water?4:2,v=water?3:1;
                double r=water?1.26:2.42,s=r*r,y=s/(c.R*c.R);
                if(water)y*= (c.R*c.R+1.15*1.15)/(s+1.15*1.15);
                for(int k=0;k<15;k++)w[m*15+k]=float(.5/(1+exp(5*(k-1-12*y))));
                w[c.source()+8+v]=1;
            }
            for(int j=0;j<64*c.hidden;''')
s = s.replace('RLY1','SHL1').replace('c.mode<0||c.mode>4','!c.valid_mode()').replace('invalid Relay checkpoint','invalid sparse shell checkpoint')
s = s.replace('int n=0,e=0;','int n=0,e=0,ne=0;').replace('e=std::max(e,b->m);','e=std::max(e,b->m);ne=std::max(ne,b->ne);')
s = s.replace('reserve(n,e);','reserve(n,e,ne);').replace('m.c.hidden,m.c.mode>=3','m.c.hidden')
put('train.cuh',s)

s = source('main.cu')
# Include coordinates from each species; atom zero alone misses the packets.
s = s.replace('double maxfd=0;', '''double maxfd=0,maxforce=0,maxaffine=0;
    vector<int> first;
    for(int z=0;z<c.ns;z++){
        auto it=std::find(frame.sp.begin(),frame.sp.end(),z);
        if(it!=frame.sp.end())first.push_back(int(it-frame.sp.begin()));
    }''')
s = s.replace('for(int k=0;k<12;k++){','''for(int k=0;k<9+3*int(first.size());k++){
        int id=k>=9?first[(k-9)/3]:0;''')
s = s.replace('component(F.front(),k-9)', 'component(F[id],k%3)')
s = s.replace('component(v[e],k-9)+=eps*((dst[e]==0)-(i==0))','component(v[e],k%3)+=eps*((dst[e]==id)-(i==id))')
s = s.replace('maxfd=std::max(maxfd,', '''if(!std::isfinite(fd-d))throw std::runtime_error("nonfinite position derivative");
        auto& err=k<9?maxaffine:maxforce;err=std::max(err,std::abs(fd-d));
        maxfd=std::max(maxfd,''')
s = s.replace('    printf("gradcheck', r'''    printf("FD_abs force=%.9g affine=%.9g\n",maxforce,maxaffine);
    printf("gradcheck''')
s = s.replace('    if(c.mode>=3)offsets.insert(offsets.begin()+2,c.prepass());','')
s = s.replace('c.mode<0||c.mode>4','!c.valid_mode()').replace('c.taper<std::min(c.R,c.L)','c.taper<c.R')
s = s.replace('(c.mode>=3?3:100)','100').replace('relay system=', 'shell system=')
s = s.replace(',paired=op=="pair"&&argc==8','').replace('compare||paired||','compare||')
s = span(s,'            if(paired&&','            auto b=compare')
s = s.replace('string(paired||compare?', 'string(compare?').replace('freeze(model.p,!paired||side==\'B\');','freeze(model.p);')
s = span(s,'                if(paired)printf','                if(compare)printf')
s = s.replace('md|pair MODEL','md MODEL').replace('relay: %s','shell: %s')
s = s.replace('int main(int argc,','#include "diagnostics.cuh"\nint main(int argc,')
s = s.replace('        if(op=="check"||op=="score"){','''        if(op=="dump"&&argc==5){dump(m,argv[3],argv[4]);return 0;}
        if(op=="check"||op=="score"){''')
s = s.replace('check|score MODEL XYZ', 'dump MODEL XYZ OUT\\ncheck|score MODEL XYZ')
put('main.cu',s)
