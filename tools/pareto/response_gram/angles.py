"""Fixed-geometry opening force, FP64 checkpoint and native OFF24 diagnostics.
Run `python3 angles.py ../loupr17 ../loupr_physics17 > angles.json` alongside reference.
The monomer has the same box and the same O and H coordinates as in liquid.
"""
import csv
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import numpy as np
import gram


def frames(path):
    with path.open() as f:
        while line := f.readline():
            header = next(f)
            h = np.fromstring(re.search('Lattice="([^"]+)', header)[1], sep=' ').reshape(3,3)
            rows = [next(f).split() for _ in range(int(line))]
            z = np.array([{'O':0, 'H':1}[r[0]] for r in rows])
            x = np.array([r[1:4] for r in rows], float)
            yield h, z, x


def mic(d, h):
    return d-np.rint(d @ np.linalg.inv(h)) @ h


def phase(h, z, x, oxygen, teachers, models):
    nf, n = z.shape
    hydrogens = [oxygen+1, oxygen+2]
    assert np.all(z[:, oxygen]==0) and np.all(z[:, hydrogens]==1)
    d = mic(x[:,hydrogens]-x[:,oxygen,None,:], h)
    r = np.linalg.norm(d, axis=2)
    u = d/r[...,None]
    theta = np.degrees(np.arccos((u[:,0]*u[:,1]).sum(axis=1)))
    # Fix the O and bisector. Rotate one H clockwise and the other
    # counterclockwise about the normal by half the opening angle each.
    axis = np.cross(u[:,0], u[:,1])
    axis /= np.linalg.norm(axis, axis=1)[:,None]
    dx = np.stack((np.cross(d[:,0],axis),np.cross(axis,d[:,1])), axis=1)/2
    assert gram.peak(r-r[0]) < 1e-6
    assert len(teachers)==nf and gram.peak(theta-np.array([float(t['theta_deg']) for t in teachers])) < 1e-5
    start = int(np.argmin(abs(theta-160.96448513259094)))
    assert abs(theta[start]-160.96448513259094) < 1e-5
    data = dict(angle_deg=theta.tolist(), start=start, bond_A=r[start].tolist())
    if n>3:
        other = np.ones(n, bool); other[[oxygen,*hydrogens]]=False
        assert gram.peak(x[:, other]-x[0,other]) < 1e-9
        for species in (0,1):
            idx = np.flatnonzero(other & (z[0]==species))
            sep = np.stack([np.linalg.norm(mic(x[:,idx]-x[:,i,None], h), axis=2) for i in hydrogens], axis=1)
            data['nearest_H'+'OH'[species]+'_A'] = sep.min(axis=(1,2)).tolist()
    teacher_q = np.array([float(t['Q_meV_rad']) for t in teachers])
    teacher_e = np.array([float(t['dE_meV']) for t in teachers])
    # Negative derivative using the teacher's four neighboring angular energies,
    # ordered by signed displacement, independent of stored phase row order.
    offsets = np.array([-2, -1, 1, 2])
    ids = [np.argmin(abs(theta-theta[start]-shift)) for shift in offsets]
    assert gram.peak(theta[ids]-theta[start]-offsets) < 1e-5
    fd_teacher = float(np.array([-1.,8.,-8.,1.]) @ teacher_e[ids]/(12*np.deg2rad(1.)))
    assert np.sign(fd_teacher)==np.sign(teacher_q[start])
    data['off24'] = dict(Q=teacher_q.tolist(), dE=teacher_e.tolist(), fd_start=fd_teacher)
    # Independent negative energy derivative: rotate positions on the circle,
    # not along straight tangents. Use exactly the stored start as the origin.
    eps = 2.e-4
    half = eps*np.array([-2,-1,1,2])[:,None,None]/2
    pert = np.repeat(x[start:start+1],4,axis=0)
    pert[:,hydrogens] += d[start]*(np.cos(half)-1)+2*dx[start]*np.sin(half)
    probe = (np.concatenate((h,np.repeat(h[start:start+1],4,axis=0))),np.concatenate((x,pert)),
             np.concatenate((z,np.repeat(z[start:start+1],4,axis=0))))
    for tag, model in models.items():
        raw = model.read_bytes()
        _, _, _, a, R = struct.unpack_from('<3i2d', raw, 4 if raw[:4]==b'RSP1' else 12)
        terms = gram.reference(model,max(a,R),*probe)
        energy = terms[:nf,:,0]
        f = terms[:nf,:,10:].reshape(nf,len(gram.ALL),n,3)
        proj = np.einsum('ftij,fij->ft', f[:,:,hydrogens], dx)*1000
        fd = -1000*np.array([1.,-8.,8.,-1.]) @ terms[nf:,:,0]/(12*eps)
        error = gram.peak(fd-proj[start])
        assert error < .005, (tag, error)
        q = proj.sum(axis=1)
        data[tag] = dict(Q=q.tolist(), Q_terms=proj.tolist(), dE=(1000*(energy-energy[start]).sum(axis=1)).tolist(),
                         fd_start=float(fd.sum()), fd_max_term_error=error, Q_minus_off24=(q-teacher_q).tolist())
    return data


def run(root, teacher):
    files = [teacher/'angle.xyz', teacher/'angle_mono.xyz',teacher/'angle.csv', Path(__file__),
             Path(gram.__file__), Path(__file__).with_name('reference.cpp')]
    files.append(teacher/'angle.json')
    meta = json.loads(files[-1].read_text())
    assert meta['csv_sha256']==gram.digest(files[2])
    for key, path in zip(('fluid','monomer'), files):
        assert meta['phases'][key]['xyz_sha256']==gram.digest(path)
    with files[2].open() as f:
        rows=list(csv.DictReader(f))
    fluid, mono = [tuple(map(np.array,zip(*frames(p)))) for p in files[:2]]
    assert gram.peak(fluid[0]-mono[0]) < 1e-8
    assert gram.peak(mic(fluid[2][:,5079:5082]-mono[2], fluid[0])) < 1e-7
    models = {tag:root/tag/'model.shl' for tag in ('ls342','ls242','bound42','lower42')}
    files.extend(models.values())
    result = dict(sha256={str(p):gram.digest(p) for p in files}, units='Q meV/rad opening positive; dE meV relative to start',
                  term_order=gram.ALL)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
        for fit in ('bound42','lower42'):
            raw = models[fit].read_bytes(); old = models['ls342'].read_bytes()
            assert raw[12:56]==old[4:48]
            p = Path(temp)/fit
            p.write_bytes(raw[:12]+old[4:]); models[fit+'_frozen'] = p
        for name, geom, i in [('fluid',fluid,5079), ('monomer',mono,0)]:
            labels = [r for r in rows if r['phase']==name]
            result[name] = phase(*geom,i,labels,models)
    return result


if __name__ == '__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])), indent=2, allow_nan=False))
