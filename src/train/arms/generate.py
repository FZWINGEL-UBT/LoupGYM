"""Specialize the private SHW2 dual 19-window generator for water only."""
from pathlib import Path
import shutil
import sys

work, shell = map(Path, sys.argv[1:])


def patch(name, *changes):
    p = work / name
    s = p.read_text()
    for old, new in changes:
        if s.count(old) != 1:
            raise ValueError(f'{p}: unexpected input at {old}')
        s = s.replace(old, new)
    p.write_text(s)


for name in ['lists.cuh']:
    shutil.copyfile(shell / name, work / name)
shutil.copyfile(Path(__file__).with_name('probe.cuh'), work/'probe.cuh')
p = work/'relay.cuh'
s = p.read_text()
s = s[:s.index('    __host__ __device__ bool packet')] + '''    __host__ __device__ bool narrow()const{return mode==34||mode==36;}
    __host__ __device__ bool plane()const{return mode==35||mode==36;}
    __host__ __device__ bool packet(int z)const{return z==oxygen()||narrow();}
    bool valid_mode()const{return ns==2&&mode>=30&&mode<=36&&L>3.6;}
''' + s[s.index('    __host__ __device__ int head'):]
p.write_text(s)
patch('train.cuh',
      ('if(f.sp[h.snd[e]]==c.oxygen()){','if(c.packet(f.sp[h.snd[e]])){'),
      ('<c.L*c.L){to.push_back', '<(f.sp[h.snd[e]]==1?3.6*3.6:c.L*c.L)){to.push_back'),
      ('bank<=(c.mode==21)', 'bank<2'),
      ('invalid window mode','invalid arms mode'))
p=work/'train.cuh'
p.write_text(p.read_text().replace('SHW2','ARM1'))
patch('lists.cuh',
      ('double local2,shell2;', 'double local2,shell2,narrow2;'),
      ('int i,int j,int im,unsigned long long* count)', 'int i,int j,int im,unsigned long long* count,double d2)'),
      ('if(species[i]!=hub||species[j]!=oxygen)return;', 'if(species[i]!=hub||(species[j]!=oxygen&&(!narrow2||d2>narrow2)))return;'),
      ('(c.L+skin)*(c.L+skin),row.p', '(c.L+skin)*(c.L+skin),c.narrow()?(3.6+skin)*(3.6+skin):0,row.p'))
patch('dynamics.cuh', ('i,j,im,total);shell.emit<fill>(j,i,26-im,total);','i,j,im,total,d2);shell.emit<fill>(j,i,26-im,total,d2);'))
patch('response.cuh', ('int j=s.dst[e];Vec<T> x;', 'int j=s.dst[e];if(g.sp[j]!=0)return {};Vec<T> x;'))
patch('schedule.cuh',
      ('#pragma once', '#pragma once\n#include "probe.cuh"'),
      ('        if(a==c.oxygen()){', '        {'),
      ('            records[e]=r;', '''            if(c.mode>30&&a==0&&g.sp[g.dst[e]]==1){
                T s=x.dot(x);if(val(s)>.65*.65&&val(s)<1.32*1.32)r=r+records[e];
            }
            records[e]=r;'''),
      ('Buffer<Hub<T>> hub;', 'Buffer<Mat<T>> C;Buffer<Hub<T>> hub;'),
      ('if(c.mode){Z.reserve(n);', 'if(c.plane())C.reserve(n);\n        if(c.mode){Z.reserve(n);'),
      ('        if(c.mode==21){','        {'),
      ('    }\n    template<int H> void head', '''        if(c.mode>30){
            int blocks=(g.shell.n+threads/32-1)/(threads/32);
            auto data=optimized?packed.p:nullptr;
            if(c.plane())plane_axis<T><<<blocks,threads>>>(g,t,data,C.p);
            probe<T><<<blocks,threads>>>(c,g,pos,t,p,dp,Z.p,hub.p,incoming.p,data,records.p,C.p);
        }
    }
    template<int H> void head'''))
patch('main.cu',('vector<int> offsets={0,120,c.source()', 'vector<int> offsets={0,60,120,127,130,131,134,139,154,173,c.source()'),
      ('if(err>1e-5)printf', 'if(err>1e-5||(z==1&&k>=2&&k<6))printf'),
      ('if(op=="check"||op=="score"){', '''if(op=="probes"){
            auto f=frames(argv[3],m.c.ns);
            for(int j=0;j<int(f.size());j++){
                printf("probe=%d ",j);check_model(m,f[j]);
            }
            parity(m,pack(f,m.c,m.offset));return 0;
        }
        if(op=="check"||op=="score"){'''))
