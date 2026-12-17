"""Paired validation error, movement and molecular QR by frozen intervention."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from study import N, SIZE, PATHS, TH, KINDS, PUB, dataset, pred, readplan, require, basis

MODES = ['translation','bisect','transverse','normal','symmetric','antisymmetric','bend']


def qr(frames):
    # Same ordered Euclidean decomposition as the supplied kit/diag.py.
    raw = np.stack([g[2] for g in frames])
    def unit(v):
        return v/np.linalg.norm(v, axis=-1, keepdims=True)
    t = unit(raw)
    b, d = unit(t.sum(-2)), unit(t[:,:,0]-t[:,:,1])
    y = np.concatenate((np.zeros_like(raw[:,:,:1]), raw), axis=2)
    y -= y.mean(2, keepdims=True)
    vectors = [np.broadcast_to(ax, y.shape) for ax in np.eye(3)]
    vectors.extend(np.cross(ax[:,:,None,:], y) for ax in (b,d,np.cross(b,d)))
    for sign in (1,-1):
        a = t.copy()
        a[:,:,1] *= sign
        vectors.append(np.concatenate((-a.sum(2,keepdims=True), a), axis=2))
    matrix = np.stack(vectors,-1).reshape(len(frames),N//3,9,8)
    q, r = np.linalg.qr(matrix,mode='complete')
    require(abs(r.diagonal(axis1=-2,axis2=-1)).min() > .1, 'degenerate mode basis')
    return q


def project(q, u):
    x = u.reshape(len(q),N//3,9)
    c = np.einsum('fmi,fmij->fmj',x,q)
    a = (c*c).sum(1)
    require(np.allclose(a.sum(1),(x*x).sum((1,2)),atol=1.e-16,rtol=1.e-12),'mode closure')
    return np.column_stack((a[:,:3].sum(1),a[:,3:]))


def groups(meta, split):
    yield 'all',np.ones(len(meta),bool)
    for i, key in [(1,'traj'),(2,'K'),(3,'regime')]:
        for v in dict.fromkeys(m[i] for m in meta):
            if v and not (i==1 and split=='train'):
                yield key+'_'+v,np.array([m[i]==v for m in meta])


def controls(split,orig):
    if split != 'train':
        for name in readplan('score'):
            yield name,pred(split,name)
        if split=='valid':
            raw = np.fromfile('../shell_probe17/water.valid','<f8')
            k = 30*(1+3*N)
            v = np.array([np.linalg.det(box) for _,box,_ in dataset(split)[2]])
            yield 'compactP',np.column_stack((raw[:30], raw[k:k+270].reshape(30,9)/v[:,None], raw[30:k].reshape(30,-1)))
        return
    # Evaluate the training-only liquid and close strata without a second GPU run.
    angles = json.loads(Path('angles.json').read_text())
    for label in readplan('scan'):
        if label == 'original' or label.startswith('drop_'):
            yield label,pred('train',label)
    for kind in KINDS:
        points = np.array([pred('train',f'{kind}_{k}')-orig for k in range(5)])
        for name,x in [('q0',np.pi/2), ('preserve',np.deg2rad(angles[kind]['preserve']['deg'])),
                       ('joint',np.deg2rad(angles[kind]['joint']['deg']))]:
            coef = np.linalg.solve(basis(TH).T,basis(x))
            yield kind+'_'+name, orig+np.tensordot(coef,points,axes=1)
        if kind in ('odd','odd_q'):
            name = 'one_scalar' if kind=='odd_q' else 'one_scalar_plus_vector'
            coef = np.linalg.solve(basis(TH).T,basis(PUB))
            yield name, orig+np.tensordot(coef,points,axes=1)
    m,c,p = [pred('train','tie_'+str(i)) for i in (-1,0,1)]
    slope = angles['tie']['slope']
    yield 'tie_preserve', c+(p-m)*(.5*slope)+(p+m-2*c)*(.5*slope*slope)


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def metrics(split,out):
    labels,meta,geom = dataset(split)
    orig = pred(split,'original')
    q = qr(geom)
    baseline = project(q,1000*(orig-labels)[:,10:])
    norm = np.array([3,1,1,1,1,1,1])*(N//3)
    ss0 = baseline.sum(1)
    group = list(groups(meta,split))
    for name,p in controls(split,orig):
        require(p.shape == labels.shape and np.isfinite(p).all(), 'shape or nonfinite')
        err,move = 1000*(p-labels),1000*(p-orig)
        u,v = project(q,err[:,10:]),project(q,move[:,10:])
        for key,sel in group:
            def mean(x):return x[sel].mean(0)
            eu,ev,prior = mean(u),mean(v),mean(baseline)
            forces = err[sel,10:].reshape(-1,3,3)
            F = rms(forces)
            row = [split,key,sel.sum(),name,F,rms(err[sel,0])/N,rms(err[sel,1:10]),
                   rms(move[sel,10:]),rms(move[sel,0])/N,rms(move[sel,1:10]),
                   rms(forces[:,0]),rms(forces[:,1:]),F-np.sqrt(mean(ss0)/(3*N)),
                   np.count_nonzero(u[sel].sum(1)>ss0[sel]+1e-10)]
            # Mode SSE change = movement SSE + 2(residual·movement). Both
            # are needed: large movement can cancel against pre-existing error.
            for i, mode in enumerate(MODES+['stretch']):
                k = slice(4,6) if mode=='stretch' else slice(i,i+1)
                base,now,change = prior[k].sum(),eu[k].sum(),ev[k].sum()
                n = norm[k].sum()
                row.extend([np.sqrt(now/n),np.sqrt(change/n),now/eu.sum(),
                            change/ev.sum() if ev.sum() else '',(now-base)/(3*N),
                            (now-base-change)/(3*N)])
            out.writerow(row)


def check_fd():
    box = dataset('valid')[2][0][1]
    directions = np.load('directions.npy')
    errors = {}
    for label in readplan('fd'):
        rows = pred('fd',label)
        x = rows[0]; a,b,c,d = rows[1:,0].reshape(-1,4).T
        fd = (8*(c-d)-(a-b))/(6e-5)
        exact = np.r_[-directions.reshape(3,-1)@x[10:],x[1:10]*np.linalg.det(box)]
        diff = abs(fd-exact)
        errors[label] = {'max_cart_eV_A':max(diff[:3]), 'max_affine_eV':max(diff[3:]),
                         'max_scaled':max(diff/np.maximum(1,abs(exact))),
                         'net':abs(x[10:].reshape(-1,3).sum(0)).max()}
    return errors


def parity():
    external = np.load('oracle.npy')
    names = readplan('score')[:len(external)]
    reference = json.loads(Path('../loupi_kit17/kit/fresh.json').read_text())['frames']
    labels = dataset('fresh')[0]
    base = pred('fresh','original')
    stats = {}
    for label,a in zip(names,external):
        b = pred('fresh',label)
        diff = abs(a-b)
        stats[label] = {'max_E_per_atom':diff[:,0].max()/N, 'max_F':diff[:,10:].max(),
                        'max_S':diff[:,1:10].max()}
        if label in reference[0]:
            delta = []
            for k,frame in enumerate(reference):
                saved = frame[label]
                err = (b[k]-labels[k])*1000
                delta.extend((rms(err[10:])-saved['force'], rms(err[1:10])-saved['stress'],
                              err[0]/N-saved['energy'], 1000*rms(b[k,10:]-base[k,10:])-saved['movement']))
            stats[label]['kit_frame_max_meV'] = max(abs(np.array(delta)))
    return stats


def analyse():
    checks = dict(parity=parity(), fd=check_fd())
    print(json.dumps(checks,indent=2),flush=True)
    Path('checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    require(max(x['max_F'] for x in checks['parity'].values())<1.e-8,'external parity failed')
    require(max(x['max_scaled'] for x in checks['fd'].values())<1.e-5,'derivatives failed')
    with open('results.csv','w') as stream:
        out = csv.writer(stream, lineterminator='\n')
        header = 'split group n model F E S change_F change_E change_S O H dF worsened'.split()
        for mode in MODES+['stretch']:
            header.extend(mode+'_'+key for key in ('rms','move','error_frac','move_frac','dMSE','cross'))
        out.writerow(header)
        for split in ('valid','fresh','train'):
            metrics(split,out)
