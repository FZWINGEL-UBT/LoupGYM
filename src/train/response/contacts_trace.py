"""Closest partners for the *onset* atom, with no molecule assumptions."""
from pathlib import Path
import sys
import numpy as np
import json
sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from stage import frames,lattice
root=Path(sys.argv[1])
steps=np.loadtxt(root/'steps.tsv',skiprows=1)
ids=np.array(list(map(int,sys.argv[2:])))
report=[]
for m,(hdr,rows) in zip(steps,frames(root/'frames.xyz')):
    cell=lattice(hdr);inv=np.linalg.inv(cell)
    x=np.array([row.split()[1:4] for row in rows],float)
    z=np.array([row[0] for row in rows])
    f=np.array([row.split()[-3:] for row in rows],float)
    u=(x[None,:,:]-x[ids,None,:])@inv
    d=(u-np.rint(u))@cell
    r=np.sqrt((d*d).sum(axis=-1));r[np.arange(len(ids)),ids]=np.inf
    step=dict(step=int(m[0]),drift=m[1],atoms={})
    print(int(m[0]),round(m[1],5))
    for i,atom in enumerate(ids):
        selected=np.flatnonzero(r[i]<np.where(z=='O',2.55,1.45))
        selected=selected[np.argsort(r[i,selected])]
        key=z[atom]+str(atom)
        near={z[j]+str(j):dict(r=r[i,j],outward=(f[j]-f[atom])@d[i,j]/(2*r[i,j])) for j in selected}
        norm=np.linalg.norm(f[atom]);step['atoms'][key]=dict(F=norm,contacts=near)
        print(key,round(norm,2),' '.join(f"{a}:{v['r']:.3f}" for a,v in near.items()))
    report.append(step)
(root/'contact_trace.json').write_text(json.dumps(report,indent=2,allow_nan=False))
