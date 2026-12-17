"""Optional RSP1-preserving MD optimization, applied to the generated tree.

Split each CSR row during fill, without another neighbor build or scan. A
short pair pops from the front and a long-only pair from the back at BOTH
endpoints; the consumed front cursor marks the live prefix until next rebuild.
The short radius includes skin, so a suffix cannot enter the physical short
cutoff without forcing a rebuild first. Static evaluation and fitting do not
need the partition. No change to weights or to the checkpoint layout.
"""
from pathlib import Path
import sys

root=Path(sys.argv[1])


def patch(name,*pairs):
    p=root/name
    s=p.read_text()
    for key,new in pairs:
        if s.count(key)!=1:
            raise ValueError(f'{name}: missing or ambiguous {key}')
        s=s.replace(key,new)
    p.write_text(s)


patch('relay.cuh',('    double *W;', '    double *W;\n    const int *short_end=nullptr;'))
patch('schedule.cuh',('    bool optimized=false;', '    bool optimized=false,partition=true;'),
      ('    for(int e=g.off[i]+l;e<g.off[i+1];e+=32){', '''    int end=g.short_end?g.short_end[i]:g.off[i+1];
    for(int e=g.off[i]+l;e<end;e+=32){'''))
patch('kernels.cuh',('    for(int e=g.off[i]+l;e<g.off[i+1];e+=32)f=f+records[g.rev[e]];', '''    int end=g.short_end?g.short_end[i]:g.off[i+1];
    for(int e=g.off[i]+l;e<end;e+=32)f=f+records[g.rev[e]];'''))
# Skip the short-range angular calculation for the suffix even in warps
# straddling a prefix. Geometry plus h and the central pass remain full-row.
patch('packed.cuh',('        if(s>=c.R*c.R)continue;', '        if((g.short_end&&e>=g.short_end[i])||s>=c.R*c.R)continue;'))
patch('dynamics.cuh',
      ('unsigned char* image) {','unsigned char* image, int* tail, double local2) {'),
      ('            bool hit=false;', '            bool hit=false, suffix=false;'),
      ('hit=(code!=13 || i<j) && dot(d,d)<=radius2;', '''double d2=dot(d,d);
                hit=(code!=13 || i<j) && d2<=radius2;
                if constexpr(fill)suffix=tail && d2>local2;'''),
      ('int a=atomicAdd(cursor+i,1), b=atomicAdd(cursor+j,1);', '''int a=suffix?atomicSub(tail+i,1)-1:atomicAdd(cursor+i,1);
                int b=suffix?atomicSub(tail+j,1)-1:atomicAdd(cursor+j,1);'''),
      ('    Buffer<int3> cell(n);','''    const double local=predict.c.R+skin;
    bool split=predict.partition&&local<radius;
    Buffer<int> tail(split?n:1);
    Buffer<int3> cell(n);'''),
      ('row.p,total.p,nullptr,nullptr,nullptr);','row.p,total.p,nullptr,nullptr,nullptr,nullptr,0);'),
      ('        prefix(row.p,n);','''        prefix(row.p,n);
        if(split)check(cudaMemcpyAsync(tail.p,row.p+1,n*sizeof(int),cudaMemcpyDeviceToDevice));'''),
      ('cursor.p,total.p,dst.p,rev.p,image.p);','cursor.p,total.p,dst.p,rev.p,image.p,split?tail.p:nullptr,local*local);'),
      ('dx.p,E.p,F.p,W.p}', 'dx.p,E.p,F.p,W.p,split?cursor.p:nullptr}'),
      ('    rebuild();\n    evaluate();','''    rebuild();
    long long initial_short=edges;
    if(split){
        std::vector<int> start(n),end(n);
        check(cudaMemcpy(start.data(),row.p,n*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(end.data(),cursor.p,n*sizeof(int),cudaMemcpyDeviceToHost));
        initial_short=0;for(int i=0;i<n;i++)initial_short+=end[i]-start[i];
    }
    std::printf("partition=%d initial_edges=%d reverse_edges=%lld ",int(split),edges,initial_short);
    evaluate();'''))
patch('main.cu',('net.predict.freeze(model.p);','''net.predict.freeze(model.p);
                if(compare&&std::getenv("RSP_DISPATCH")){
                    if(string(argv[2])!=argv[3])throw std::runtime_error("dispatch test requires same checkpoint");
                    net.predict.partition=side=='B';
                }'''))
