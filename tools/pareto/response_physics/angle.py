"""Frozen-background angular witness on loupr17/rewind256/forward/start.xyz."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from labels import SHA,BANK_SHA
from teacher import digest,load

SOURCE='24d0a92ab9138c619f699ef90ce01fd7d980cdb8fd82c4e7c61c2b741f72949b'
O=5079


def geometry():
    assert digest('start.xyz')==SOURCE
    lines=Path('start.xyz').read_text().splitlines();assert int(lines[0])==5184 and len(lines)==5186
    cell=np.fromstring(lines[1].split('Lattice="')[1].split('"')[0],sep=' ').reshape(3,3)
    assert np.array_equal(cell,np.eye(3)*cell[0,0]) and cell[0,0]>20
    atoms=[s.split() for s in lines[2:]]
    assert ''.join(a[0] for a in atoms)=='OHH'*1728
    x=np.array([a[1:4] for a in atoms],float)
    arms=x[O+1:O+3]-x[O]
    lengths=np.linalg.norm(arms,axis=1);assert (lengths<1.5).all()
    u,v=arms/lengths[:,None]
    theta0=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u,v)),u@v))
    assert abs(theta0-160.9644851)<1e-6
    b=(u+v)/np.linalg.norm(u+v);p=(u-v)/np.linalg.norm(u-v)
    theta=np.array([100.,104.,120.,130.,135.,145.,150.,155.,160.,theta0-2,theta0-1,theta0,theta0+1,theta0+2,165.,170.,175.,178.])
    h=np.deg2rad(theta[:,None,None])/2
    sign=np.array([1.,-1.])[:,None]
    dr=lengths[:,None]*(np.cos(h)*b+np.sin(h)*p*sign)
    tangent=.5*lengths[:,None]*(-np.sin(h)*b+np.cos(h)*p*sign)
    X=np.broadcast_to(x,(len(theta),*x.shape)).copy();X[:,O+1:O+3]=x[O]+dr
    np.testing.assert_allclose(X[11],x,rtol=0,atol=1.e-13)
    X[11]=x   # Exact source row, without rounding the reconstructed arms.
    offset=X[:,O+1:O+3]-x[O]
    assert abs(np.linalg.norm(offset,axis=-1)-lengths).max()<1.e-13
    assert abs((offset*tangent).sum(-1)).max()<1.e-13
    assert abs(offset@np.cross(b,p)).max()<1.e-13
    dirs=offset/lengths[:,None]
    np.testing.assert_allclose(dirs.sum(axis=1),2*np.cos(h[:,0])*b,rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(np.rad2deg(np.arccos((dirs[:,0]*dirs[:,1]).sum(-1))),theta,rtol=0.,atol=1.e-10)
    return X,cell,theta,tangent,lengths,b,p


def contacts(x,cell):
    # Full-cell minimum image against all 5181 external atoms; consult atom
    # indices rather than mol_id (all zero in this exact restart).
    indices=np.arange(len(x));other=indices[indices//3!=O//3]
    dx=x[other]-x[O:O+3,None]
    dx-=np.rint(dx/cell.diagonal())*cell.diagonal()
    dist=np.linalg.norm(dx,axis=-1);out={}
    for i,atom in enumerate(('O','H1','H2')):
        for z,mask in [('O',other%3==0),('H',other%3!=0)]:
            target=other[mask];d=dist[i,mask];j=d.argmin()
            out[atom+'_to_'+z+'_A']=d[j];out[atom+'_to_'+z+'_index']=int(target[j])
    out['H1H2_A']=float(np.linalg.norm(x[O+1]-x[O+2]))
    return out


def write_xyz(path,X,cell,theta):
    box=' '.join(map(str,cell.ravel()))
    with open(path,'w') as stream:
        for i,(x,t) in enumerate(zip(X,theta)):
            print(len(x),file=stream)
            print(f'Lattice="{box}" Properties=species:S:1:pos:R:3:mol_id:I:1 frame_id=rewind256_{i} theta_deg={t:.17g} pbc="T T T"',file=stream)
            for j,(a,b,c) in enumerate(x):
                print(f'{"OHH"[j%3]} {a:.17g} {b:.17g} {c:.17g} 0',file=stream)


def scan(bundle):
    X,cell,theta,tangent,lengths,b,p=geometry()
    neighbors=[contacts(x,cell) for x in X]
    meta=dict(source_sha256=SOURCE,source='loupr17/rewind256/forward/start.xyz',indices_zero_based=[O,O+1,O+2],
              angle0_deg=theta[11],lengths_A=lengths.tolist(),bisector=b.tolist(),split_direction=p.tolist(),
              cell_A=cell.tolist(),generalized_force='sum F_H dot dx_H/dtheta in meV/rad, positive opens',
              coordinates='Frozen cell and background, fixed O, each unit OH rotates +/- half the angle change in radians.',
              contacts='All atoms outside the indexed OHH, minimum image, indices zero based. Identical fluid distances attached to both rows.',
              phases={})
    if bundle is not None:
        engine,bank=load(bundle,'default',SHA)
        assert bank['bundle_sha256']==BANK_SHA and engine.cutoff()==6. and not engine.info().has_long_range
        meta.update(teacher=bank,mode='LoupEngine.evaluate, no stress, zero skin, native CUDA, FP64 I/O; no dispersion')
    rows=[]
    for tag,frames,path,start in [('fluid',X,'angle.xyz',O),('monomer',X[:,O:O+3],'angle_mono.xyz',0)]:
        if bundle is None:
            write_xyz(path,frames,cell,theta)
            continue
        engine.set_system([8,1,1]*(frames.shape[1]//3),skin=0.)
        energy=[];q=[];net=[]
        for x,t in zip(frames,tangent):
            E,F,_=engine.evaluate(x,cell,compute_stress=False)
            energy.append(E);net.append(np.linalg.norm(F.sum(axis=0)))
            q.append(1000*(t*F[start+1:start+3]).sum())
        delta=(np.array(energy)-energy[11])*1e3
        assert np.isfinite(delta).all() and np.isfinite(q).all()
        for i,angle in enumerate(theta):
            rows.append(dict(phase=tag,index=i,theta_deg=angle,E_eV=energy[i],dE_meV=delta[i],Q_meV_rad=q[i],**neighbors[i]))
        # -dE/dtheta: independent 2-point secants at ±1°, ±2° and Richardson.
        one=(delta[10]-delta[12])/(2*np.deg2rad(1.));two=(delta[9]-delta[13])/(2*np.deg2rad(2.))
        fd=(4*one-two)/3
        meta['phases'][tag]=dict(natoms=frames.shape[1],xyz_sha256=digest(path),Q0_meV_rad=q[11],
            Q_fd1=one,Q_fd2=two,Q_Richardson_meV_rad=fd,abs_discrepancy_meV_rad=abs(q[11]-fd),max_net_eV_A=max(net))
        print(tag,meta['phases'][tag],flush=True)
        assert abs(fd-q[11])<max(2.,abs(q[11])*.02)
    if bundle is None:
        print(theta, lengths,neighbors[11]);return
    assert 'torch' not in sys.modules
    with open('angle.csv','w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    meta['csv_sha256']=digest('angle.csv')
    Path('angle.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',nargs='?',type=Path)
    scan(parser.parse_args().bundle)
