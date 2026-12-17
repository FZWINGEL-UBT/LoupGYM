"""Frozen RSP1 channels, exact force least squares, no teacher-label selection.

Usage: python3 gram.py model.shl data/ train.tsv valid.tsv > receipt.json
Dumps from `response dump`, with .ew companions. Compile reference.cpp with
`g++ -std=c++17 -O3 -march=native -fopenmp reference.cpp -o reference`.
The empirical Gram is that of total force columns after summing all sites
(Loup-ATG, gate and dual methodology, 17 Dec 2026), not a product-law bound.
"""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CHANNELS = ['ah', 'kh2_half', 'phi', 'psi']
ALL = ['core_and_e'] + CHANNELS
SPLIT = ['ah_inner', 'ah_outer', 'q_inner', 'q_mixed', 'q_outer_diag', 'q_outer_cross']


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    cell, xyz, z, mol, labels, kind = [], [], [], [], [], []
    with path.open() as inp:
        while line := inp.readline():
            n = int(line)
            title = next(inp)
            kind.append(re.search(r'\bregime=(\w+)', title)[1])
            cell.append(np.fromstring(re.search('Lattice="([^"]+)', title)[1], sep=' '))
            props = re.search(r'Properties=(\S+)', title)[1].split(':')
            cols, offset = {}, 0
            for name, count in zip(props[::3], props[2::3]):
                cols[name] = offset
                offset += int(count)
            lines = [next(inp).split() for _ in range(n)]
            z.append([{'O': 0, 'H': 1}[r[cols['species']]] for r in lines])
            mol.append([int(r[cols['mol_id']]) for r in lines])
            for key, out in [('pos', xyz), ('REF_forces', labels)]:
                j = cols[key]
                out.append(np.asarray([r[j:j+3] for r in lines], float))
    return (np.asarray(cell).reshape(-1, 3, 3), np.array(xyz), np.array(z),
            np.array(mol), np.array(labels), np.array(kind))


def reference(model, radius, h, x, z, start=None):
    nf, n = z.shape
    inv = np.linalg.inv(h).transpose(0, 2, 1)
    assert 2*radius*np.linalg.norm(inv, axis=2).max() < 1
    block = np.concatenate((h.reshape(nf, 9), inv.reshape(nf, 9),
                            np.concatenate((z[..., None], x), axis=2).reshape(nf, -1)), axis=1)
    args = [HERE/'reference', model, str(nf), str(n)]
    if start is not None:
        args.append(str(start))
    out = subprocess.run(args, input=block.tobytes(), stdout=subprocess.PIPE, check=True).stdout
    raw = np.frombuffer(out, dtype='<f8').reshape(nf, -1)
    assert np.isfinite(raw).all()
    if start == 'witness':
        return raw[:, :-6*n].reshape(nf, len(ALL), 10+3*n), raw[:, -6*n:].reshape(nf, n, 6)
    cols = len(ALL) + (0 if start is None else len(SPLIT))
    return raw.reshape(nf, cols, 10+3*n)


def peak(x):
    return float(np.abs(x).max())


def finite(model, radius, h, x, z, base, start=None):
    # All terms independently: a whole-frame directional derivative and
    # each of nine unsymmetrized strain derivatives, also deforming the cell.
    direction = np.sin(np.arange(x.size).reshape(x.shape)*.7+1)
    u = np.eye(9).reshape(9, 3, 3)
    dh = np.concatenate((np.zeros((1, 3, 3)), h @ u.transpose(0, 2, 1)))
    dx = np.concatenate((direction[None], x @ u.transpose(0, 2, 1)))
    step = 1e-5
    t = step*np.array([-2, -1, 1, 2])[:, None, None, None]
    y = reference(model, radius, (h+t*dh).reshape(-1, 3, 3), (x+t*dx).reshape(-1, *x.shape),
                  np.tile(z, (40, 1)), start)[:, :, 0].reshape(4, 10, -1)
    fd = (y[0]-8*y[1]+8*y[2]-y[3])/(12*step)
    exact = -np.column_stack([base[:, 10:] @ direction.ravel(), base[:, 1:10]]).T
    err = np.abs(fd-exact)/np.maximum(1, np.abs(exact))
    assert peak(err) < 1e-6, err
    return {'step': step, 'direction': err[0].tolist(), 'strain9_max': err[1:].max(axis=0).tolist()}


def check(pred, dump, z, mol, labels):
    nf, n = z.shape
    gpu = np.loadtxt(dump).reshape(nf, n, 12)
    ew = np.loadtxt(str(dump)+'.ew').reshape(nf, 21)
    idx = np.arange(nf)
    assert np.array_equal(ew[:, 0], idx)
    assert (gpu[:, :, 0] == idx[:, None]).all() and (gpu[:, :, 1] == np.arange(n)).all()
    assert np.array_equal(gpu[:, :, 2], z) and np.array_equal(gpu[:, :, 9:], labels)
    full = pred.sum(axis=1)
    a = full[:, :10]-ew[:, 11:]
    f = full[:, 10:].reshape(labels.shape)-gpu[:, :, 6:9]
    net = pred[:, :, 10:].reshape(nf, pred.shape[1], n, 3).sum(axis=2)
    w = pred[:, :, 1:10].reshape(nf, pred.shape[1], 3, 3)
    order = np.argsort(mol, axis=1)
    grouped = np.take_along_axis(mol, order, axis=1).reshape(nf, -1, 3)
    assert (grouped[:, :, 0:1] == grouped).all() and (np.diff(grouped[:, :, 0], axis=1) > 0).all()
    mol_error = np.take_along_axis(f, order[:, :, None], axis=1).reshape(nf, -1, 3, 3).sum(axis=2)
    result = dict(energy_eV=peak(a[:, 0]), virial_eV=peak(a[:, 1:]), force_eVA=peak(f),
                  molecule_net_eVA=peak(mol_error), channel_net_eVA=peak(net),
                  channel_skew_eV=peak(w-w.transpose(0, 1, 3, 2)))
    assert max(result.values()) < 2e-8, result
    result['gpu64_rmse_meVA'] = float(1000*np.sqrt(np.mean((gpu[:, :, 6:9]-labels)**2)))
    result['gpu32_rmse_meVA'] = float(1000*np.sqrt(np.mean((gpu[:, :, 3:6]-labels)**2)))
    return result


def gram(pred, labels, weight):
    # MSE in (meV/A)^2 = [coef;1]^T G [coef;1]. Fixed core+e always on.
    X = np.roll(pred[:, :, 10:], -1, axis=1)
    X[:, -1] -= labels.reshape(len(weight), -1)
    return np.einsum('f,fik,fjk->ij', weight, X, X, optimize=True) * (1e6/(weight.sum()*X.shape[2]))


def fit(G, active):
    # Solve the tiny scaled normal system only where it is well-conditioned.
    coef = np.zeros(len(G)-1)
    if len(active):
        A = G[np.ix_(active, active)]
        scale = np.sqrt(A.diagonal())
        R = A/np.outer(scale, scale)
        assert np.linalg.eigvalsh(R)[0] > 1e-8
        coef[active] = np.linalg.solve(R, -G[active, -1]/scale)/scale
    return coef


def report(grams, partition):
    train, valid = grams['train_aug'], grams['valid']
    active = np.flatnonzero(train.diagonal()[:-1] > 0)
    def score(coef):
        c = np.r_[coef, 1.]
        return {'coef': coef.tolist(), 'rmse_meVA': {k: float(np.sqrt(c @ G @ c)) for k, G in grams.items()}}
    frozen = np.zeros(len(train)-1)
    frozen[active] = 1.
    full = score(fit(train, active))
    base = score(frozen)
    cases = {'fixed_core_e': score(np.zeros_like(frozen)), 'intact': base, 'train_calibrated': full}
    names = SPLIT+CHANNELS[2:] if partition else CHANNELS
    groups = {names[j]: [j] for j in active}
    if partition:
        groups.update(outer_quadratic=[3, 4, 5], outer_linear_and_quadratic=[1, 3, 4, 5],
                      any_quadratic=[2, 3, 4, 5], outer_pair=[4, 5])
    else:
        groups.update(collective=[0, 1], bridge=[2, 3])
    controls = {}
    for key, group in groups.items():
        ids = np.intersect1d(group, active)
        if not len(ids):
            continue
        keep = np.setdiff1d(active, ids)
        drop = frozen.copy()
        drop[ids] = 0
        deletion = score(drop)
        restricted = score(fit(train, keep))
        D = train[np.ix_(ids, ids)]
        B = train[np.ix_(keep, ids)]
        conditioned = D-B.T @ np.linalg.solve(train[np.ix_(keep, keep)], B)
        coef = np.asarray(full['coef'])[ids]
        gain = coef @ conditioned @ coef
        diff = restricted['rmse_meVA']['train_aug']**2 - full['rmse_meVA']['train_aug']**2
        assert np.isclose(gain, diff, rtol=1e-8, atol=1e-7)
        controls[key] = dict(frozen_delete=deletion, train_refit_others=restricted,
                             fraction_norm_after_nuisance=np.sqrt(conditioned.diagonal()/D.diagonal()).tolist(),
                             train_partial_rms_meVA=float(np.sqrt(gain)),
                             valid_delete_minus_intact=deletion['rmse_meVA']['valid']-base['rmse_meVA']['valid'],
                             valid_refit_others_minus_all=restricted['rmse_meVA']['valid']-full['rmse_meVA']['valid'])
    # This is an in-sample diagnostic in this fixed span only. No coefficients
    # estimated on validation are reused in any other split or control.
    oracle = np.r_[fit(valid, active), 1.]
    return dict(models=cases, controls=controls, valid_same_set_floor_meVA=float(np.sqrt(oracle @ valid @ oracle)))


def split_columns(pred):
    # Directly evaluated inner and outer terms, not complements by subtraction.
    errors = {}
    for name, parent, idx in [('linear', 1, slice(5, 7)), ('quadratic', 2, slice(7, 11))]:
        d = pred[:, parent]-pred[:, idx].sum(axis=1)
        errors[name] = dict(energy_eV=peak(d[:, 0]), virial_eV=peak(d[:, 1:10]), force_eVA=peak(d[:, 10:]))
        assert peak(d) < 1e-9, errors
    return pred[:, [0, 5, 6, 7, 8, 9, 10, 3, 4]], errors


def run(model, data, train, valid, shift=None):
    with model.open('rb') as f:
        magic, ns, H, mode, a, R, taper, _ = struct.unpack('<4s3i4d', f.read(48))
    assert magic == b'RSP1' and ns == 2 and mode in (1, 2, 3)
    start = None if shift is None else a+float(shift)
    names = CHANNELS if start is None else SPLIT+CHANNELS[2:]
    grams, checks, counts = {}, {}, {}
    files = [Path(__file__), HERE/'reference.cpp', model]
    for split, dump in [('train_aug', train), ('valid', valid)]:
        path = data/(split+'.xyz')
        files.extend([path, dump, Path(str(dump)+'.ew')])
        h, x, z, mol, labels, kind = load(path)
        assert z.shape == (540 if split=='train_aug' else 30, 648)
        assert sum(kind=='close') == (240 if split=='train_aug' else 0)
        pred = reference(model, max(R, a), h, x, z, start)
        i = int(np.flatnonzero(kind=='close')[0]) if split=='train_aug' else 0
        fd = finite(model, max(R, a), h[i], x[i], z[i], pred[i], start)
        if start is not None:
            pred, closure = split_columns(pred)
        checks[split] = check(pred, dump, z, mol, labels)
        checks[split]['fd'] = dict(frame=i, order=ALL+([] if start is None else SPLIT), **fd)
        if start is not None:
            checks[split]['closure'] = closure
        counts[split] = {str(k): int(sum(kind == k)) for k in np.unique(kind)}
        grams[split] = gram(pred, labels, np.where(kind=='close', .03, 1.))
        for regime in counts[split]:
            mask = kind == regime
            grams[split+'_'+regime] = gram(pred[mask], labels[mask], np.ones(mask.sum()))
        del pred
    return dict(checkpoint=str(model), config=dict(a=a, R=R, H=H, mode=mode, taper=taper),
                sha256={str(p): digest(p) for p in files}, counts=counts, checks=checks,
                switch_A=None if start is None else [start, start+.25],
                gram_order=names+['core_and_e_minus_ref'], force_gram_meVA2={k: v.tolist() for k,v in grams.items()},
                close_weight=.03, **report(grams, start is not None))


if __name__ == '__main__':
    print(json.dumps(run(*map(Path, sys.argv[1:5]), *sys.argv[5:]), indent=2, allow_nan=False))
