"""Extend ARM1 with strictly separate O-only probe packets or local common gates.

Modes 30..36 retain their mathematical meaning. As with all other ARM1
modes, the binary refuses unsupported IDs rather than aliasing a checkpoint.
"""
from pathlib import Path
import shutil
import sys

work=Path(sys.argv[1])
shutil.copyfile(Path(__file__).with_name('control.cuh'),work/'control.cuh')


def patch(name,*substitutions):
    p=work/name
    text=p.read_text()
    for key,value in substitutions:
        if text.count(key)!=1:
            raise ValueError(f'{name}: unexpected occurrence count for {key}')
        text=text.replace(key,value)
    p.write_text(text)


patch('relay.cuh',('mode==35||mode==36;', 'mode==35||mode==36||mode==39;'),('mode<=36','mode<=39'))
patch('schedule.cuh', ('#include "probe.cuh"','#include "probe.cuh"\n#include "control.cuh"'),
      ('Buffer<Mat<T>> C;', 'Buffer<Source<T>> masked;Buffer<Field<T>> mask_adj;Buffer<Mat<T>> C;'),
      ('if(c.plane())C.reserve(n);','if(c.mode==37){masked.reserve(n);mask_adj.reserve(shells);}\n        if(c.plane())C.reserve(n);'),
      ('            probe<T><<<blocks,threads>>>(c,g,pos,t,p,dp,Z.p,hub.p,incoming.p,data,records.p,C.p);', '''            if(c.mode==37)send_masked<T><<<(g.shell.n+threads-1)/threads,threads>>>(g,X.p,p+c.source(),masked.p);
            probe<T><<<blocks,threads>>>(c,g,pos,t,p,dp,c.mode==37?masked.p:Z.p,hub.p,incoming.p,data,records.p,C.p,
                                        mask_adj.p,X.p,norm,G.p);
            if(c.mode==37)masked_pull<<<blocks,threads>>>(g,X.p,masked.p,p+c.source(),dp?dp+c.source():nullptr,mask_adj.p,G.p);'''))
patch('probe.cuh',('Vec<R>* arm,const Mat<T>* C){', '''Vec<R>* arm,const Mat<T>* C,
        Field<T>* delta,const Local<T>* X,const R* norm,Local<T>* G){'''),
      ('        if(!a.hydrogen){\n            P=', '        if(delta)delta[e]={};\n        if(!a.hydrogen){\n            P='),
      ('''                    auto& rec=records[e];rec.adj.q+=dq*a.aq*(T(1)-a.q*a.q);
                    rec.adj.p=rec.adj.p+(dv-a.p*dv.dot(a.p))*a.ap;''','''                    auto& rec=records[e];auto& dest=delta?delta[e]:rec.adj;
                    dest.q+=dq*a.aq*(T(1)-a.q*a.q);
                    dest.p=dest.p+(dv-a.p*dv.dot(a.p))*a.ap;'''),
      ('            k[j]=v*adj;energy+=v*I[j];','''            // I2 tuning: 8 local scalar moments modulate four common
            // responses U,U^2,sU,(H.P)U. Preserve all first-layer VJPs.
            if(c.mode>=38&&j<4){
                #pragma unroll 1
                for(int m=0;m<8;m++){
                    int slot=base+14+8*j+m;
                    T x=(X[i].m[m]-T(norm[m]))*T(norm[64+m]);
                    T cgate=T(.003)*T(params[slot]);v+=x*cgate;
                    if(!l){
                        G[i].m[m]+=cgate*T(norm[64+m])*adj*I[j];
                        if constexpr(!primal)grad(dp,slot,adj*T(.003)*x*I[j]);
                    }
                }
            }
            k[j]=v*adj;energy+=v*I[j];'''))
