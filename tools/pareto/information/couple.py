"""Generate private includes only; leave the validated I0/I1 evaluator intact."""
from pathlib import Path
from hashlib import sha256
import json
from study import writeplan, change

src=Path('native.cu').read_bytes()
assert sha256(src).hexdigest()==next(s.split()[0] for s in Path('receipt.sha256').read_text().splitlines() if s.endswith('  native.cu'))
code=src.decode()

def insert(needle, text):
    global code
    assert code.count(needle)==1
    code=code.replace(needle,needle+'\n'+text)

insert('#include "intervention.cuh"','#include "band_vjp.cuh"')
insert('subtract_field<<<nblk(N),256,0,st>>>(N,bz.p,cut,outer,rphi.p,rE.p);',
       '                    add_contrast<<<nblk(N/3),256,0,st>>>(N/3,band_d,rphi.p);')
insert('apply_edges<true><<<nblk(32*N),256,0,st>>>(N,f,cut,outer,rphib.p,rEb.p,g_e.p,xmb.p,vsb.p);',
       '                    contrast_seed<<<nblk(N/3),256,0,st>>>(N/3,rphib.p,band_b);')
Path('coupled_native.cu').write_text(code)
frozen=json.loads(Path('../loupi_arms17/frozen.json').read_text())['weights']
plan={}
for tag,kind,h in [('o','O',0),('narrow','O+narrow_H',1),('wide','O+wide_H',2)]:
    coef=frozen[kind+'.band0.sites']['odd']
    for vector in (0,1):
        name=tag+('_scalar' if vector else '_vector')
        plan[name]=change(-1,matrix=(1,0,0,1),vector=vector)+[h,coef[0],coef[1] if h else 0.]
writeplan('coupled',plan)
