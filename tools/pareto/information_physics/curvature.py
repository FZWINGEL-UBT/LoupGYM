"""Fresh native MH-1 force and tensile-stress secants; no fit on these labels."""
from pathlib import Path
import sys
import re
import json
from itertools import product
import numpy as np
from teacher import load,writeframe,digest
from tilts import geometry


def frames(path):
    groups={}
    with open(path) as f:
        while line:=f.readline():
            header=f.readline();n=int(line)
            group=re.search(r'trajectory_id=(\S+)',header)[1]
            cell=np.fromstring(header.split('Lattice="')[1].split('"')[0],sep=' ').reshape(3,3)
            rows=[f.readline().split() for _ in range(n)]
            species=np.array([('Sr','Ti','O').index(row[0]) for row in rows]);x=np.array([row[1:4] for row in rows],float)
            f0=np.array([row[-3:] for row in rows],float)
            assert n==320 and 'split=valid ' in header
            if group not in groups:groups[group]=(cell,x,species,f0)
    assert len(groups)==4
    return groups


def ideal():
    basis=np.array([[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    x=np.vstack([basis+g for g in product(range(4),repeat=3)])*3.905
    return np.eye(3)*4*3.905,x,np.tile([0,1,2,2,2],64),None


def directions(cell,x,species):
    # One independent O per positive bridge. Compare against atlas's
    # separately constructed full octahedral connectivity for each parent.
    project,_=geometry(cell,species,x)
    u,_,v=np.linalg.svd(cell);basis=u@v
    o=np.flatnonzero(species==2);f=x[o]@np.linalg.inv(cell)*4
    d=abs(f-np.rint(f)).argmin(axis=1)
    grid=np.rint(f-.5-.5*np.eye(3)[d]).astype(int)
    for i,name in enumerate(('M','R')):
        for axis in range(3):
            phase=1-2*((grid.sum(1)-(grid[:,axis] if i==0 else 0))%2)
            drive=np.zeros_like(x)
            drive[o]=phase[:,None]*np.cross(basis[axis],basis[d])/np.sqrt(128)
            assert np.allclose(project(drive)['M+R'][0],np.eye(6)[i*3+axis],atol=1.e-12)
            yield name+str(axis),drive,None,.1
    # Independent trace-free homogeneous strain directions of unit Frobenius norm.
    for i,g in enumerate([np.diag([1.,-1.,0.]),np.diag([1.,1.,-2.])]):
        yield 'D'+str(i),None,basis.T@g@basis/np.linalg.norm(g),.002
    for i in range(3):
        g=np.outer(basis[i],basis[(i+1)%3]);yield 'S'+str(i),None,(g+g.T)/np.sqrt(2),.002


def generate(bundle,valid):
    ref=frames(valid);ref['ideal']=ideal()
    engine,meta=load(bundle,'omat_pbe','a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47')
    meta['parents']=list(ref);meta['valid_sha256']=digest(valid)
    checks=[];keys=[];probes=[];steps=[]
    with open('curvature.xyz','w') as stream:
        for parent,(cell,x,species,f0) in enumerate(ref.values()):
            symbols=np.array(['Sr','Ti','O'])[species]
            engine.set_system(np.array([38,22,8])[species],skin=0.)
            if f0 is not None:
                force=engine.evaluate(x,cell)[1]
                checks.append(1000*np.mean((force-f0)**2)**.5)
            for name,drive,G,h in directions(cell,x,species):
                for r in (-1.,-.5,.5,1.):
                    t=h*r; probe=np.zeros(970)
                    if drive is not None:
                        y=x+t*drive;box=cell;probe[1:961]=-drive.ravel()
                    else:
                        deform=np.eye(3)+t*G
                        box=cell@deform.T;y=x@deform.T
                        probe[961:]=(G@np.linalg.inv(deform)).ravel()
                    writeframe(stream,symbols,y,box,*engine.evaluate(y,box),f'curv_{parent}_{name}_{r}')
                    probes.append(probe)
                keys.append((str(parent),name));steps.append(h)
    meta['teacher_label_replay_rms_meV_A']=checks
    assert max(checks)<.15,checks
    meta['xyz_sha256']=digest('curvature.xyz')
    Path('curvature_teacher.json').write_text(json.dumps(meta,indent=2)+'\n')
    np.savez('directions.npz',probes=probes,keys=keys,steps=steps)
    print(len(keys),checks,flush=True)


if __name__=='__main__':generate(*sys.argv[1:])
