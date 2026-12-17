"""Read already-exported Loup bundles only. Native CUDA energy, forces and stress."""
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np


def digest(path):
    with open(path,'rb') as f:
        h=sha256()
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def load(bundle,head,model_sha):
    from loupmd import _core
    with open(bundle,'rb') as f:
        meta=f.read(2048)
    for field in ('head='+head, 'model_sha256='+model_sha):
        if field.encode() not in meta:
            raise ValueError('wrong exported teacher: '+field)
    engine=_core.LoupEngine(bundle)
    print('native',_core.library_version(),engine.info(),flush=True)
    return engine,dict(bundle=Path(bundle).name,bundle_sha256=digest(bundle),head=head,model_sha256=model_sha,
                       library=_core.library_version(),library_sha256=digest(_core.library_path()),
                       kernel_signature=engine.info().kernel_signature)


def writeframe(out,symbols,x,cell,e,force,stress,tag):
    water='H' in symbols
    prop='species:S:1:pos:R:3:'+('mol_id:I:1:' if water else '')+'REF_forces:R:3'
    box=' '.join(map(str,cell.ravel()))
    print(len(x),file=out)
    print(f'Lattice="{box}" Properties={prop} frame_id={tag} REF_energy={e:.17g} '
          f'REF_stress="_JSON {json.dumps(stress.tolist())}" pbc="T T T"',file=out)
    for i,(z,r,f) in enumerate(zip(symbols,x,force)):
        print(z,*r,*([i//3] if water else []),*f,file=out)


def dimers(bundle):
    # Loup-Information-Kit/kit/diag.py: both bisectors parallel to +z.
    engine,meta=load(bundle,'default','e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69')
    engine.set_system([8,1,1]*2,skin=0.)
    theta=np.deg2rad(52.25);a=.96*np.sin(theta);c=.96*np.cos(theta)
    cell=np.eye(3)*25
    with open('dimers_teacher.xyz','w') as out:
        for name in ['roll','twist']:
            for d in [4.1,4.55]:
                o=np.zeros(3);z=np.array([0.,0.,c])
                v=np.array([d,0.,0.] if name=='roll' else [0.,0.,d])
                q=np.array([0.,a,0.] if name=='roll' else [a,0.,0.])
                for i,t in enumerate(np.arange(64)*np.pi/64):
                    p=a*np.array([np.cos(t),np.sin(t),0.])
                    x=np.array([o,z+p,z-p,v,v+z+q,v+z-q])+5.
                    writeframe(out,'OHHOHH',x,cell,*engine.evaluate(x,cell),f'{name}_{d}_{i}')
    meta['xyz_sha256']=digest('dimers_teacher.xyz')
    Path('water_teacher.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    dimers(sys.argv[1])
