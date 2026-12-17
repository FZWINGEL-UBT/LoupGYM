"""Frozen interventions: read/validate, write native batch plans, train-only 5-point Gram.
See Loup-Information §1. No fitting on validation or the supplied fresh fixture.
"""
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import minimize_scalar

WATER = Path('../loupt_screen/data/water')
PATHS = {'train': WATER/'train_aug.xyz', 'valid': WATER/'valid.xyz', 'fresh': Path('fresh.xyz')}
N = 648
SIZE = 10 + 3*N
TH = np.arange(5)*np.pi/5
SPECIAL = .317
PUB = np.deg2rad(82.67)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dataset(split):
    reference, metadata, geom = [], [], []
    with PATHS[split].open() as stream:
        for n in stream:
            require(int(n) == N, 'unexpected cell size')
            header = next(stream)
            tags = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', header))
            if split != 'fresh':
                require(tags['split'] == split, 'split mismatch')
            a = np.array([next(stream).split() for _ in range(N)])
            spec = tags['Properties'].split(':')
            ix, start = {}, 0
            for key, width in zip(spec[::3], spec[2::3]):
                ix[key] = slice(start, start+int(width))
                start += int(width)
            require((a[:, 0].reshape(-1, 3) == ['O','H','H']).all(), 'non-OHH order')
            ids = a[:, ix['mol_id']].astype(int).reshape(-1, 3)
            require(np.all(ids == ids[:, :1]) and len(np.unique(ids)) == N//3, 'wrong mol_id')
            cell = np.fromstring(tags['Lattice'].strip('"'), sep=' ').reshape(3, 3)
            x = a[:, ix['pos']].astype(float)
            t = x.reshape(-1, 3, 3)
            frac = (t[:, 1:]-t[:, :1]) @ np.linalg.inv(cell)
            arms = (frac-np.rint(frac)) @ cell
            r = np.linalg.norm(arms, axis=-1)
            # Diagnostic topology always comes from mol_id, not a closeness sort.
            # Track unusually extended/contracted arms separately, especially close.
            unusual = int(((r > 1.25) | (r < .65)).sum())
            require((r > .1).all() and np.isfinite(r).all(), 'degenerate mol_id arms')
            S = np.array(json.loads(tags['REF_stress'].strip('"').removeprefix('_JSON ')))
            F = a[:, ix['REF_forces']].astype(float)
            reference.append(np.r_[float(tags['REF_energy']), S.flatten(), F.flatten()])
            metadata.append([tags.get('frame_id', ''), tags.get('trajectory_id', ''), tags.get('temperature_K',''),
                             tags.get('regime', ''), unusual, r.min(), r.max()])
            geom.append((x, cell, arms))
    require(len(geom) == {'train':540,'fresh':16,'valid':30}[split], 'unexpected frame count')
    return np.array(reference), metadata, geom


def change(parity=0, band=1, receiver=1, sender=3, source=0, matrix=(0,0,0,0), vector=0):
    return [parity, band, receiver, sender, source, *matrix, vector]


def rank(kind, theta):
    x, y = np.cos(theta), np.sin(theta)
    outer = (x*x,x*y,x*y,y*y)
    return change(parity={'odd':-1,'odd_q':-1,'common':1}.get(kind, 0),
                  band=int(kind not in ('send','send_H','send_O','all_r','H_r')),
                  receiver=3 if kind in ('all','all_r') or kind.startswith('send') else 1,
                  sender={'send_H':1,'send_O':2}.get(kind, 3), source=int(kind.startswith('send')),
                  matrix=outer, vector=int(kind == 'odd_q'))


# odd retains one q and p; odd_q also drops p. H fits both H parities
# simultaneously (same projection on each H), all also includes O receivers.
KINDS = ('odd','odd_q','H','common','all','H_r','all_r','send','send_H','send_O')


def interventions():
    both = (1,0,0,1)
    plan = {'original': change(receiver=0),
            'drop_all_odd': change(-1, matrix=both, vector=1),
            'drop_scalar_odd': change(-1, matrix=both),
            'drop_vector_odd': change(-1, vector=1),
            'one_scalar_plus_vector': rank('odd', PUB), 'one_scalar': rank('odd_q', PUB),
            'drop_common': change(1, matrix=both, vector=1),
            'drop_scalar_common': change(1, matrix=both), 'drop_vector_common': change(1, vector=1),
            'drop_H_sender_odd': change(-1, sender=1, matrix=both, vector=1),
            'drop_O_sender_odd': change(-1, sender=2, matrix=both, vector=1)}
    for kind in KINDS:
        plan[kind+'_q0'] = rank(kind, np.pi/2)
    return plan


def writeplan(name, rows):
    with open(name+'.plan', 'w') as stream:
        for label, params in rows.items():
            print(label, *params, file=stream)


def readplan(name):
    return [line.split()[0] for line in Path(name+'.plan').read_text().splitlines()]


def pred(split, label):
    data = np.fromfile(split+'.'+label, '<f8').reshape(-1, SIZE)
    require(np.isfinite(data).all(), 'nonfinite prediction')
    return data


def fd_geometry(geom):
    # Central difference on frozen topology, three displacement directions and
    # all 9 affine components (cell and atoms). Native evaluator omits constant e0.
    x, cell, _ = geom
    directions = np.random.default_rng(692351).normal(size=(3, N, 3))
    np.save('directions.npy', directions)
    with open('fd.xyz','w') as stream:
        def emit(pos, box):
            print(N, file=stream)
            lattice = ' '.join(map(str, box.flatten()))
            print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=0 pbc="T T T"', file=stream)
            for i, xx in enumerate(pos):
                print('H' if i%3 else 'O', *xx, 0, 0, 0, file=stream)
        emit(x, cell)
        for d in range(12):
            for h in (1e-5, -1e-5, 5e-6, -5e-6):
                if d < 3:
                    emit(x+h*directions[d], cell)
                else:
                    a = np.eye(3)
                    a.flat[d-3] += h
                    emit(x @ a.T, cell @ a.T)


def prepare():
    with open('frames.csv','w') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow(['split','i','id','trajectory','temperature_K','regime','unusual','rmin','rmax'])
        for split in PATHS:
            labels, meta, geom = dataset(split)
            print(split,len(meta),'unusual frames',sum(bool(m[4]) for m in meta),min(m[5] for m in meta),max(m[6] for m in meta))
            for i, m in enumerate(meta):
                out.writerow([split, i, *m])
            if split == 'valid':
                fd_geometry(geom[0])
    plan = {'original':change(receiver=0), 'field':change(receiver=3)}
    plan.update({k:v for k,v in interventions().items() if k.startswith('drop_')})
    for kind in KINDS:
        for k, theta in enumerate([*TH, SPECIAL]):
            plan[f'{kind}_{k}'] = rank(kind,theta)
    for slope in (-1,0,1):
        plan['tie_'+str(slope)] = change(band=0,receiver=3,source=1,matrix=(0,0,-slope,1))
    writeplan('scan', plan)


def basis(t):
    return np.stack((np.ones_like(t), np.cos(2*t), np.sin(2*t), np.cos(4*t), np.sin(4*t)), -1)


def optimal(g):
    def loss(theta):
        u = basis(theta)
        return ((u@g)*u).sum(-1)
    dt = np.pi/2048
    x = np.argmin(loss(dt*np.arange(2048)))*dt
    return minimize_scalar(loss, bounds=(x-dt,x+dt), method='bounded', options={'xatol':1e-12}).x % np.pi


def fit():
    labels, meta, _ = dataset('train')
    weights = np.array([.03 if m[3] == 'close' else 1. for m in meta])
    weights /= weights.sum()
    field = np.fromfile('train.field','<f8').reshape(len(meta),N,5)
    require(np.isfinite(field).all(), 'nonfinite training fields')
    np.save('outer.npy',field)
    a,b = field[:,1::3],field[:,2::3]
    np.save('pair.npy',np.stack(((a+b)/2,(a-b)/2),axis=2))
    original = pred('train','original')
    angles, score, grams = {}, interventions(), {}
    inv = np.linalg.inv(basis(TH))
    for kind in KINDS:
        y = np.stack([pred('train',f'{kind}_{k}')-original for k in range(5)])
        coeff = (inv@y.reshape(5,-1)).reshape(y.shape)
        check = (basis(SPECIAL)@coeff.reshape(5,-1)).reshape(original.shape)
        delta = check-(pred('train',kind+'_5')-original)
        error = [abs(delta[:,10:]).max(), abs(delta[:,0]).max()/N, abs(delta[:,1:10]).max()]
        require(max(error)<5e-9, f'five-point error: {error}')
        angles[kind] = dict(check=error)
        for objective in ('preserve','joint'):
            z = coeff.copy()
            if objective == 'joint':
                z[0] += original-labels
                # Independent joint squared error to teacher with 10x E/atom
                # and sqrt(120)x mean stress. No molecular or node targets.
                z[:,:,0] *= 10/N
                z[:,:,1:10] *= np.sqrt(120/9)
            else:
                z[:,:,:10] = 0
            z[:,:,10:] /= np.sqrt(3*N)
            z *= np.sqrt(weights)[None,:,None]
            z = z.reshape(5,-1)
            g = z@z.T
            theta = optimal(g)
            score[kind+'_'+objective] = rank(kind,theta)
            cost = float(np.sqrt(max(0,basis(theta)@g@basis(theta))))
            angles[kind][objective] = dict(deg=np.rad2deg(theta), kept=[np.sin(theta),-np.cos(theta)], rms=1000*cost)
            grams[kind+'_'+objective]=g
        print(kind,angles[kind],flush=True)
    # A physically foldable oblique sender: keep q0 exactly, recreate q1=b*q0.
    # Three points suffice (energy head quadratic in the modified field).
    m,c,p = [pred('train','tie_'+str(i))[:,10:]-original[:,10:] for i in (-1,0,1)]
    a = np.stack((c,(p-m)/2,(p+m)/2-c))*np.sqrt(weights[None,:,None]/(3*N))
    g = a.reshape(3,-1)@a.reshape(3,-1).T
    polynomial = np.bincount(np.indices((3,3)).sum(0).ravel(),g.ravel())
    roots = np.polynomial.Polynomial(polynomial).deriv().roots()
    loss = np.polynomial.Polynomial(polynomial)
    slope = min([r.real for r in roots if abs(r.imag)<1e-8], key=loss)
    score['tie_preserve'] = change(band=0,receiver=3,source=1,matrix=(0,0,-slope,1))
    angles['tie'] = dict(slope=slope,rms=1000*np.sqrt(loss(slope)))
    grams['tie_preserve']=g
    Path('angles.json').write_text(json.dumps(angles, indent=2)+'\n')
    np.savez('gram.npz', **grams)
    writeplan('score',score)
    keys = ['original','drop_common','drop_all_odd','odd_preserve','odd_q_preserve','H_preserve','send_preserve']
    writeplan('fd',{k:score[k] for k in keys})


if __name__ == '__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='fit':fit()
    elif sys.argv[1]=='analysis':
        from analyse import analyse
        analyse()
    else: raise SystemExit(2)
