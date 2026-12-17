"""Signed deployed and FP64 forces in eV/Å, using compact dump TSVs."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools/pareto/shell_water'))
from contacts import analyze
from stage import frames, lattice, writeframe


# Inner exclusion and outer support of the analytic pair guard.
STO = {('Sr','Sr'):(2.,2.52), ('Ti','Ti'):(2.,2.52), ('Sr','Ti'):(1.9,2.36),
       ('Sr','O'):(1.45,1.77), ('Ti','O'):(1.15,1.42), ('O','O'):(1.4,1.55)}


def scans():
    with Path('sto/dimer.xyz').open('w') as f:
        for (a,b),(_,outer) in STO.items():
            for r in np.linspace(.5*outer,outer,100,endpoint=False):
                # Placeholders for XYZ parsing only. These probes are not labels.
                header = ('Lattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:REF_forces:R:3 '
                          'REF_energy=0 REF_stress="_JSON [[0,0,0],[0,0,0],[0,0,0]]" pbc="T T T"\n')
                writeframe(f,header,[f'{a} 0 0 0 0 0 0\n',f'{b} {r} 0 0 0 0 0\n'])


def oxide(path):
    table = np.loadtxt(path.with_suffix('.tsv'))
    result = {}
    for k,(header,rows) in enumerate(frames(path)):
        n = len(rows)
        z = [row.split()[0] for row in rows]
        x = np.array([row.split()[1:4] for row in rows],float)
        cell = lattice(header)
        i,j = np.triu_indices(n,1)
        f = (x[j]-x[i]) @ np.linalg.inv(cell)
        d = (f-np.rint(f)) @ cell
        r = np.linalg.norm(d,axis=1)
        m = np.argmin(r)
        i,j = int(i[m]),int(j[m])
        kind = (z[i],z[j]); lo,hi = STO[kind]
        assert r[m]<hi
        force = table[k*n:(k+1)*n,3:9].reshape(n,2,3)
        a,b = .5*(force[j]-force[i]) @ (d[m]/r[m])
        key = '-'.join(kind) + ('_excluded' if r[m]<lo else '_switch')
        group = result.setdefault(key,dict(count=0,nonpositive=0))
        group['count']+=1
        group['nonpositive']+=int(a<=0)
        if 'minimum' not in group or a<group['minimum']['model']:
            group['minimum']=dict(model=a,fp64=b,r_A=r[m],i=i,j=j)
    return result


def report():
    result = {name:oxide(Path('sto')/(name+'.xyz')) for name in ('Sr-O','Ti-O','dimer')}
    for name in ('invariance','train_close','dimer'):
        stem = Path('water/data')/name
        cache = Path('water/train_close.json') if name=='train_close' else None
        result['water_'+name]=analyze(stem.with_suffix('.xyz'),stem.with_suffix('.tsv'),cache)
    print(json.dumps(result,indent=2,allow_nan=False,default=int))


if __name__ == '__main__':
    {'scans':scans, 'report':report}[sys.argv[1]]()
