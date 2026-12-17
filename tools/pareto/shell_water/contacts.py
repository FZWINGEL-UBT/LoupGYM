"""Read shell dump TSVs. Distances in Å, pair projections in eV/Å, force errors in meV/Å."""
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

from stage import field, frames, lattice

# Inner exclusion and outer repulsion support, respectively, in Relay's guard().
GUARD = {'OO': (1.60, 2.18), 'OH': (.65, .81), 'HH': (1., 1.24)}


def close_pairs(path):
    # The shortest atom pair need not be the perturbed site. Retain the shortest
    # intermolecular pair separately, plus EVERY pair inside its own core support.
    pairs = []
    for k, (header, rows) in enumerate(frames(path)):
        atoms = [row.split(None, 5)[:5] for row in rows]
        x = np.array([a[1:4] for a in atoms], float)
        z = np.array([a[0] == 'H' for a in atoms], int)
        mol = np.array([a[4] for a in atoms], int)
        cell = lattice(header)
        inv = np.linalg.inv(cell)
        # Half minimum face height exceeds every reported distance, so only
        # one image can be in range, and fractional rounding gives that image.
        half_height = .5 / np.linalg.norm(inv, axis=0).max()
        assert half_height > 2.18
        if k == 0:
            i, j = np.triu_indices(len(x), 1)
        d = (x[j]-x[i]) @ inv
        dx = (d-np.rint(d)) @ cell
        r = np.sqrt(np.einsum('ij,ij->i', dx, dx))
        kind = z[i]+z[j]
        inter = mol[i] != mol[j]
        closest = r.argmin()
        outside = np.where(inter, r, np.inf).argmin()
        assert r[outside] < half_height
        picked = r < np.take([GUARD[a][1] for a in ('OO','OH','HH')], kind)
        picked[[closest, outside]] = True
        for m in np.flatnonzero(picked):
            name = ('OO','OH','HH')[kind[m]]
            lo, hi = GUARD[name]
            groups = []
            if m == closest:
                groups.append('closest')
            if m == outside:
                groups.append('closest_inter')
            if r[m] < hi:
                groups += ['core', name + ('_inter' if inter[m] else '_intra')]
            if r[m] < lo:
                groups.append('excluded')
            pairs.append(dict(frame=k, i=int(i[m]), j=int(j[m]), kind=name, inter=bool(inter[m]),
                              r_A=r[m], unit=(dx[m]/r[m]).tolist(), groups=groups))
    return pairs


def projected(values, pairs):
    groups = defaultdict(list)
    for pair in pairs:
        k, i, j = pair['frame'], pair['i'], pair['j']
        p = .5 * (values[k,j]-values[k,i]) @ pair['unit']
        row = dict(frame=k, i=i, j=j, kind=pair['kind'], inter=pair['inter'], r_A=pair['r_A'],
                   model=p[0], reference=p[2], fp64=p[1])
        for group in pair['groups']:
            groups[group].append(row)
    report = {}
    for name, entries in groups.items():
        pos = [e for e in entries if e['reference'] > 0]
        missed = [e for e in pos if e['model'] <= 0]
        report[name] = dict(pairs=len(entries), frames=len(set(r['frame'] for r in entries)),
                            kinds=Counter(r['kind'] for r in entries), inter=sum(r['inter'] for r in entries),
                            min_A=min(e['r_A'] for e in entries), nonpositive=sum(e['model'] <= 0 for e in entries),
                            teacher_nonpositive=len(entries)-len(pos), missed_repulsions=len(missed),
                            minimum=min(entries, key=lambda e:e['model']),
                            worst_miss=min(missed, key=lambda e:e['model'], default=None),
                            largest_error=max(entries, key=lambda e:abs(e['model']-e['reference'])))
    return report


def dimers(values, path):
    scans = defaultdict(list)
    for k, (header, rows) in enumerate(frames(path)):
        name = field('frame_id', header).split('-')[0]
        r = float(rows[1].split()[1])
        lo, hi = GUARD[name]
        f = .5*(values[k,1,:,0]-values[k,0,:,0])
        if r < hi:
            group = name + ('_excluded' if r < lo else '_switch')
            scans[group].append(dict(r_A=r, model=f[0], fp64=f[1]))
    def intervals(scan):
        # Runs of sampled points, not estimates of unsampled zero crossings.
        for fail, rows in groupby(scan, key=lambda p:p['model'] <= 0):
            if fail:
                d = [p['r_A'] for p in rows]
                yield [d[0], d[-1]]
    return {name:dict(count=len(s), nonpositive=sum(p['model'] <= 0 for p in s),
                      failed_sample_runs_A=list(intervals(s)),
                      minimum=min(s, key=lambda p:p['model'])) for name, s in scans.items()}


def errors(x, y):
    diff = 1000*(x-y)
    return dict(rms=np.sqrt(np.mean(diff**2)), maximum=np.abs(diff).max(), mean=diff.mean(),
                aligned_mean=(np.sign(y)*diff).mean())


def analyze(path, dump, cache=None):
    raw = np.loadtxt(dump)
    assert raw.shape[1] == 12 and np.isfinite(raw).all()
    count = int(raw[-1,0])+1
    table = raw.reshape(count, -1, 12)
    assert np.all(table[:,:,0] == np.arange(count)[:,None])
    assert np.all(table[:,:,1] == np.arange(table.shape[1]))
    values = table[:,:,3:].reshape(count, -1, 3, 3)
    x, y, ref = (values[:,:,i] for i in range(3))
    if path.stem == 'dimer':
        return dimers(values, path)
    if path.stem == 'invariance':
        assert count == 2 and np.array_equal(ref[0], ref[1,::-1])
        return dict(fp32=errors(x[0], x[1,::-1]), fp64=errors(y[0], y[1,::-1]))
    result = dict(frames=count, teacher=errors(x, ref), parity=errors(x, y),
                  max_net_eV_A=np.linalg.norm(x.sum(axis=1), axis=1).max())
    if cache:
        result['signed_eV_A'] = projected(values, json.loads(cache.read_text()))
    if path.stem == 'valid':
        regimes = np.array([field('regime', header) for header, _ in frames(path)])
        result['trajectory'] = {key:errors(x[regimes==key],ref[regimes==key]) for key in sorted(set(regimes))}
    return result


if __name__ == '__main__':
    if sys.argv[1] == 'pairs':
        out = close_pairs(Path(sys.argv[2]))
    else:
        out = analyze(*map(Path,sys.argv[1:]))
    print(json.dumps(out, indent=2, allow_nan=False, default=int))
