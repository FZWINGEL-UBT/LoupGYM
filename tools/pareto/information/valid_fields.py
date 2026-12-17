"""Frozen water validation-only field targets: no fitting, no labels in native input."""
from pathlib import Path
import sys
import numpy as np
from study import N, dataset, change, writeplan, require

H = 1.e-5
SEED = 692351


def prepare():
    _, meta, frames = dataset('valid')
    require(len(meta)==30 and all(row[4]==0 for row in meta), 'wrong valid split or unusual arms')
    directions = np.random.default_rng(SEED).normal(size=(30,N,3))
    np.save('valid_dir.npy', directions)
    writeplan('validation_only', {'field':change(receiver=3)})
    with open('validation_only.xyz','w') as stream:
        for (x,cell,_),v in zip(frames,directions):
            lattice = ' '.join(map(str,cell.ravel()))
            for h in (0,H,-H,H/2,-H/2):
                print(N,file=stream)
                print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=0 pbc="T T T"',file=stream)
                for i,r in enumerate(x+h*v):
                    print('H' if i%3 else 'O',*r,0,0,0,file=stream)


def pair(x):
    a,b=x[:,1::3],x[:,2::3]
    return np.stack(((a+b)/2,(a-b)/2),axis=2)


def export():
    y=np.fromfile('validation_only.field','<f8').reshape(30,5,N,5)
    require(np.isfinite(y).all(), 'nonfinite field')
    y0,a,b,c,d=y.transpose(1,0,2,3)
    coarse=(a-b)/(2*H)
    fine=(c-d)/H
    jvp=(4*fine-coarse)/3
    for name,x in [('outer',y0),('pair',pair(y0)),('outer_jvp',jvp),('pair_jvp',pair(jvp))]:
        np.save('valid_'+name+'.npy',x)
        print(name,x.shape,'RMS',np.sqrt(np.mean(x*x,axis=tuple(range(x.ndim-1)))))
    for name,fn in [('outer',lambda x:x),('common',lambda x:pair(x)[:,:,0]),('odd',lambda x:pair(x)[:,:,1])]:
        error=fn(fine-coarse)
        relative=np.linalg.norm(error)/np.linalg.norm(fn(jvp))
        print(name,'half-step discrepancy max',abs(error).max(),'relative L2',relative)
        require(relative<1.e-5,'step sensitivity failed')


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='export':export()
    else:raise SystemExit(2)
