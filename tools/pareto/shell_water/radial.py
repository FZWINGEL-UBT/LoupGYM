"""Generate private learned O←O response kernels on the calibrated water branch.

Modes 20/21 retain the 19-term response. Each bank has 15 oxygen spline
controls and independent 19-term coefficients. The second bank uses a 3.5 Å
window; reuse the same long CSR, summing adjoints before one local pullback.
"""
from pathlib import Path
import sys

work, shell = map(Path, sys.argv[1:])


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'joint source changed: {old}')
    return text.replace(old, new)


s = (work/'relay.cuh').read_text()
s = replace(s, '||mode==16||mode==19;', '||mode==16||mode==19||(ns==2&&(mode==20||(mode==21&&L>3.5)));')
(work/'relay.cuh').write_text(s)
s = (work/'train.cuh').read_text().replace('SHW1', 'SHW2')
s = replace(s, 'w[c.source()+8+v]=1;', '''w[c.source()+8+v]=1;
                if(c.mode>=20)for(int bank=0;bank<=(c.mode==21);bank++)
                    for(int j=0;j<15;j++)w[120+34*bank+19+j]=1;''')
# At load time validate L *after* reading it, not from a zero-initialized config.
s = replace(s, '||!c.valid_mode()', '')
s = replace(s, '        Model m(c);in.read', '''        if(!c.valid_mode())throw std::runtime_error("invalid window mode");
        Model m(c);in.read''')
(work/'train.cuh').write_text(s)
s = (shell/'response.cuh').read_text()
s = replace(s, 'template<class T> RD ShellEdge<T> shell_edge', 'template<class T,class R> RD ShellEdge<T> shell_edge')
s = replace(s, 'int i,int e,double inv){','int i,int e,double inv,const R* radial){')
s = replace(s, '    double start=c.L-', '''    T w=T(1),d{};
    if(radial){
        Spline<T> basis(r2,0,0,true,c.L,.55);
        w=basis.eval(radial,0,&d);
    }else{
    double start=c.L-''')
s = replace(s, '    T w=T(1),d{};\n    if(val(a)<1)', '    if(val(a)<1)')
s = replace(s, '    auto z=Z[j].z;', '    }\n    auto z=Z[j].z;')
s = replace(s, 'Hub<T>* hub,Endpoint<T>* records){','Hub<T>* hub,Endpoint<T>* records,int bank){')
s = replace(s, '    ShellEdge<T> reg{};', '''    const int base=c.hub()*c.stride()+120+34*bank;
    auto radial=c.mode>=20?params+base+19:nullptr;
    // SHW2 banks are mode 19 plus splines. SHL1 axial-only controls
    // must not enter the forward pass, seeding or the edge pullback.
    if(radial)c.mode=19;
    ShellEdge<T> reg{};''')
s = s.replace('Z,i,e,inv)', 'Z,i,e,inv,radial)')
s = replace(s, 'int base=c.hub()*c.stride()+120;norm+=', 'norm+=')
s = replace(s, 'if(!lane)hub[i].center=(d-p*d.dot(p))*gain;', '''if(!lane){
            auto dc=(d-p*d.dot(p))*gain;
            hub[i].center=bank?hub[i].center+dc:dc;
        }''')
s = replace(s, 'auto d=sh::unweight(sh::pull(edge_seed,a.n,a.v,a.u),a.x,a.p,a.q,T(inv),a.w,a.d);', '''auto pullback=sh::pull(edge_seed,a.n,a.v,a.u);
        if constexpr(!std::is_arithmetic_v<T>){
            if(radial&&val(sh::dot(a.x,a.x))>0){
                // dE/dw includes both packet channels. Differentiate the
                // basis on the mixed path just as in local spline training.
                Spline<T> basis(sh::dot(a.x,a.x),0,0,true,c.L,.55);
                basis.back(dp+base+19,0,sh::dot(pullback.v,a.p)+pullback.u*a.q);
            }
        }
        auto d=sh::unweight(pullback,a.x,a.p,a.q,T(inv),a.w,a.d);''')
s = replace(s, 'records[e].adj={u,(dv-v*dv.dot(v))*a.ap};', '''auto dpj=(dv-v*dv.dot(v))*a.ap;
        if(bank){records[e].adj.q+=u;records[e].adj.p=records[e].adj.p+dpj;}
        else records[e].adj={u,dpj};''')
s = replace(s,'records[e].g=r;', 'records[e].g=bank?records[e].g+r:r;')
for key in ('f','wx','wy','wz'):
    s = replace(s, f'hub[i].{key}={key};', f'hub[i].{key}=bank?hub[i].{key}+{key}:{key};')
(work/'response.cuh').write_text(s)
s = (shell/'schedule.cuh').read_text()
s = replace(s, 'if(c.mode==19&&a==c.hub())', 'if(c.mode>=19&&a==c.hub())')
s = replace(s, 'if(grid)response<W><<<grid,threads>>>(c,g,pos,t,p,dp,norm,X.p,Z.p,hub.p,incoming.p);', '''if(!grid)return;
        response<W><<<grid,threads>>>(c,g,pos,t,p,dp,norm,X.p,Z.p,hub.p,incoming.p,0);
        if(c.mode==21){
            Config short_bank=c;short_bank.L=3.5;
            response<W><<<grid,threads>>>(short_bank,g,pos,t,p,dp,norm,X.p,Z.p,hub.p,incoming.p,1);
        }''')
(work/'schedule.cuh').write_text(s)
