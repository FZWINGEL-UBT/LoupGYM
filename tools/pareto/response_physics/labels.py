"""MACE-OFF24-medium: guarded WSL native teacher only; no model conversion."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from teacher import digest, load  # ../information_physics, pinned by run.sh

SHA='e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69'
BANK_SHA='c638c3ebc4012d423fe281cbdf0d74380032244184edd1531bfb830a7dcbdf10'


def evaluate(engine, Z, x, cell):
    """B independent groups of K points, cell in rows. No skin or integration."""
    B,K,N,d=x.shape
    assert d==3 and cell.shape==(B,3,3) and Z.shape==(N,)
    assert x.dtype==cell.dtype==np.float64 and Z.dtype==np.int32
    assert np.isfinite(x).all() and (np.linalg.det(cell)>0).all()
    assert set(Z)=={1,8}
    engine.set_system(Z,skin=0.)
    E=np.empty((B,K));F=np.empty_like(x)
    for i in range(B):
        for k,pos in enumerate(x[i]):
            E[i,k],F[i,k],_=engine.evaluate(pos,cell[i],compute_stress=False)
    assert np.isfinite(E).all() and np.isfinite(F).all()
    return E,F


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=('bridge','support'))
    p.add_argument('bundle',type=Path)
    args=p.parse_args()
    engine,meta=load(args.bundle,'default',SHA)
    assert meta['bundle_sha256']==BANK_SHA and engine.cutoff()==6. and not engine.info().has_long_range
    meta.update(r_max_A=engine.cutoff(),precision='FP64 input/output ABI, native CUDA inference (not FP64 reference)',
                skin_A=0,mode='single points via LoupEngine.evaluate; stress disabled, no MD or dispersion',
                coordinates='angstrom, cell vectors in rows',energy='eV',force='eV/angstrom')
    if args.task=='support':
        assert digest('boxes.npz')=='5911932e4546bfcea0f9a4c42ef4d7cdf6357dc88591025e624c0a8a4cc89c40'
        with np.load('boxes.npz',allow_pickle=False) as data:
            Z,x,cell=(data[k] for k in ('Z','x','box'))
        assert x.shape==(132,8,648,3)
        E,F=evaluate(engine,Z,x,cell)
        np.savez('forces.npz',E=E,F=F)
        meta.update(input_sha256=digest('boxes.npz'),labels_sha256=digest('forces.npz'),shape=F.shape,
                    max_total_force_eV_A=float(np.linalg.norm(F.sum(axis=2),axis=-1).max()))
    else:
        from panels import scans, repeats
        Z,x,cell,names,audit=scans()
        E=[];F=[];controls=[]
        for tag,Q,shift,perm in repeats():
            y=(x[:,:,perm]@Q)+shift
            # Rotate the periodic cell with the geometry. Map force rows and
            # Cartesian components back before comparing to the first oracle.
            e,f=evaluate(engine,Z[perm],y,cell@Q)
            E.append(e);F.append(f[:,:,np.argsort(perm)]@Q.T)
            controls.append(dict(name=tag,permutation=perm.tolist(),row_rotation=Q.tolist(),translation_A=shift.tolist()))
        np.savez('bridge.npz',Z=Z,x=x,cell=cell,names=names,E=E,F=F)
        meta.update(controls=controls,labels_sha256=digest('bridge.npz'),shape=np.shape(F),geometry=audit)
    assert 'torch' not in sys.modules
    Path(args.task+'_teacher.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(args.task,meta['shape'],meta['labels_sha256'],flush=True)


if __name__=='__main__':main()
