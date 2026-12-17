"""Calibrate the existing compact repulsion using training perturbations only.

For x = r_j-r_i the pair E=A(b/r-1)^3 at r<b gives
F_j/A=3 (b/r-1)^2 b/r^2 xhat. Fit its amplitude to the *change* in teacher
forces from the unperturbed parent on the train-close split. Parent forces
retain the unperturbed local PES. This is a linear prior diagnostic, not a
trained shell model or a validation score.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from contacts import GUARD
from stage import frames, field


def teacher(header, rows):
    p = field('Properties', header).split(':')
    m = p[::3].index('REF_forces')
    j = sum(map(int, p[2:3*m:3]))
    return np.array([s.split()[j:j+3] for s in rows], float)


def diagnostics():
    known, changes, targets, block = {}, [], [], []
    for h, rows in frames(Path('data/train_aug.xyz')):
        f = teacher(h, rows)
        if field('regime', h) == 'close':
            parent = field('base_frame_id', h)
            targets.append(f)
            changes.append(f-known[parent])
            block.append(parent.split(':')[0])
        else:
            known[field('frame_id', h)] = f
    y = np.array(changes)
    # Keep b and the learned-feature exclusion unchanged. C2 alternative
    # E=A d^3/(1+c*d)^2, d=b/r-1. Avoid a sharp boundary at d=0 by limiting c.
    grid = np.array([0., 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 12., 16., 20., 24., 30.])
    samples = []
    groups = defaultdict(list)
    original = np.array([7., 4., 5.])
    for pair in json.loads(Path('train_close.json').read_text()):
        k, i, j, kind, r = (pair[a] for a in ('frame','i','j','kind','r_A'))
        lo, b = GUARD[kind]
        if r >= b:
            continue
        unit = np.array(pair['unit'])
        idx = list(GUARD).index(kind)
        basis = 3*(b/r-1)**2*b/r**2
        t = grid*(b/r-1)
        samples.append((k,i,j,idx,unit,basis*(3+t)/(3*(1+t)**3)))
        group = kind + ('_inter' if pair['inter'] else '_intra') + ('_excluded' if r < lo else '_switch')
        force = .5*(targets[k][j]-targets[k][i]) @ unit
        groups[group].append(dict(k=k, i=i, j=j, r_A=r, teacher=force, prior=basis*original[idx]))
    # Only incident endpoints have a nonzero row. Retain cross-terms on
    # sites that participate in multiple contacts, even across species.
    ids = sorted({(k,a) for k,i,j,*_ in samples for a in (i,j)})
    rows = {key:n for n,key in enumerate(ids)}
    x = np.zeros((len(ids),3,len(GUARD),len(grid)))
    for k,i,j,idx,unit,g in samples:
        x[rows[k,i],:,idx,:] -= np.outer(unit,g)
        x[rows[k,j],:,idx,:] += np.outer(unit,g)
    X = x.reshape(3*len(ids), -1)
    Y = y[tuple(np.array(ids).T)].ravel()
    fids = np.repeat([k for k,_ in ids],3)
    starts = np.arange(len(GUARD))*len(grid)
    choices = np.indices((len(grid),)*len(GUARD)).reshape(3,-1).T + starts
    def fit(mask):
        keep = mask[fids]
        u = X[keep]
        q, l = u.T@u, u.T@Y[keep]
        normal = q[choices[:,:,None], choices[:,None,:]]
        w = np.linalg.solve(normal, l[choices][:,:,None])[:,:,0]
        benefit = np.sum(w*l[choices],axis=1)
        benefit[(w<=0).any(axis=1)] = -np.inf
        index = benefit.argmax()
        assert np.isfinite(benefit[index])
        return choices[index], w[index]
    choice, all_fit = fit(np.ones(len(y),bool))
    def error(keys,w,mask):
        keep = mask[fids]
        residual = y[mask].ravel() @ y[mask].ravel() - Y[keep]@Y[keep]
        e = X[keep][:,keys]@w - Y[keep]
        return np.sqrt((residual+e@e)/y[mask].size)*1000
    cv = []
    for trajectory in sorted(set(block)):
        group = np.array(block) == trajectory
        keys, a = fit(~group)
        cv.append(dict(trajectory=trajectory, test_n=int(group.sum()), train_fit_A=a.tolist(),
                       c=grid[keys-starts].tolist(), original=error(starts,original,group),
                       calibrated=error(keys,a,group)))
    print(json.dumps(dict(basis=list(GUARD), original_A=original.tolist(), fit_A=all_fit.tolist(),
        c=grid[choice-starts].tolist(),
        cross_validation=cv, contacts={key:dict(n=len(rows), teacher_nonpositive=sum(r['teacher'] <= 0 for r in rows),
            worst_teacher=min(rows,key=lambda a:a['teacher']), worst_prior=max(rows,key=lambda a:abs(a['teacher']-a['prior'])))
            for key,rows in groups.items()}), indent=2, allow_nan=False, default=int))


if __name__ == '__main__':
    diagnostics()
