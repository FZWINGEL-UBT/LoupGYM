"""Frozen STO validation forces only. No fitting, phonons or MD.

Run under shell_probe17 with the managed NumPy interpreter. The projected
subspace lives on 192 unique O sites, NOT on 64*6 independent bonds.
"""
import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path
import re

import numpy as np

XYZ = Path('../loupt_screen/data/sto/valid.xyz')
EDGE = Path('sto.valid')
NSITE = 320
NFRAME = 30
B = np.eye(3)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lengths(x):
    return np.linalg.norm(x, axis=-1)


def geometry(cell, species, x):
    # Geometry is required to remain in the slightly strained 4x4x4 parent.
    # Check all bonds, not the closest six. For singular values >14 Å, an
    # image beyond ±1/2 fractional cannot lie inside our shell cutoff.
    u, s, vt = np.linalg.svd(cell)
    Q = u @ vt
    require(np.linalg.det(Q) > 0 and min(s) > 14 and max(s) < 18, 'non-cubic parent')
    ti, o = (np.flatnonzero(species == z) for z in (1, 2))
    require(len(ti) == 64 and len(o) == 192, 'not SrTiO3-4x4x4')
    f = x @ np.linalg.inv(cell)
    grid = np.rint(4*f[ti]-.5).astype(int)
    shift = 4*f[ti]-.5-grid
    require(abs(shift).max() < .32 and len(np.unique(grid % 4, axis=0)) == 64,
            'ambiguous Ti grid')
    frac = f[o][None, :, :] - f[ti][:, None, :]
    r = (frac - np.rint(frac)) @ cell
    mask = lengths(r) < 2.6
    require((mask.sum(0) == 2).all() and (mask.sum(1) == 6).all(), 'non-bridging network')
    i, j = np.nonzero(mask)
    bonds = r[i, j]
    cart = bonds @ Q.T
    axis = abs(cart).argmax(1)
    signs = np.sign(cart[np.arange(len(i)), axis]).astype(int)
    align = abs(cart).max(1)/lengths(bonds)
    labels = i*6+axis*2+(signs > 0)
    require(align.min() > .83 and len(np.unique(labels)) == 384, 'ambiguous octahedron')
    # Each oxygen stores exactly one positive-oriented Ti->Ti bridge.
    def by_oxygen(sign):
        select = np.flatnonzero(signs == sign)
        require(np.array_equal(np.sort(j[select]), np.arange(192)), 'wrong bridge orientation')
        return select[np.argsort(j[select])]

    pos, neg = by_oxygen(1), by_oxygen(-1)
    ia, ib, d = i[pos], i[neg], axis[pos]
    require(np.array_equal(axis[neg], d) and
            ((grid[ib] - grid[ia] - B[d]) % 4 == 0).all(), 'broken Ti neighbours')
    bridge = bonds[pos] - bonds[neg]
    long = bridge/lengths(bridge)[:, None]
    ideal = Q[d]
    midpoint = grid[ia] + .5 + .5*B[d]
    mismatch = 4*f[o] - midpoint
    mismatch -= 4*np.rint(mismatch/4)
    require(abs(mismatch).max() < .36, 'wrong oxygen sublattice')

    # A corner-sharing tilt must agree across the two ends: average the two
    # endpoint predictions on a single shared oxygen. Analytic unit vectors
    # use a common ideal lever, not thermal displacement from one endpoint.
    def patterns(k):
        phase = 1-2*((grid @ k.T) % 2)
        amplitude = .5*(phase[ia]-phase[ib]).T
        return amplitude[:, :, None]*np.cross(Q[:, None, :], ideal)

    gamma = patterns(np.zeros((3, 3), int))
    require(not gamma.any(), 'spurious rigid Gamma tilt')
    # Component a of M is the arm with wavevector zero along a.
    tilt = np.concatenate((patterns(1-B), patterns(np.ones((3, 3), int))))
    tilt /= np.sqrt(128)
    require(np.allclose(tilt.reshape(6, -1) @ tilt.reshape(6, -1).T, np.eye(6), atol=1e-12, rtol=0)
            and np.abs((tilt*ideal).sum(-1)).max() < 1e-12, 'nonorthogonal tilt basis')
    stats = (lengths(bonds).min(), lengths(bonds).max(), align.min(), abs(mismatch).max(),
             lengths(r)[~mask].min())

    def project(F):
        oxygen = F[o]
        axial = (oxygen*ideal).sum(-1)
        tangent = oxygen-axial[:, None]*ideal
        actual = (oxygen*long).sum(-1)
        mode = np.einsum('kij,ij->k', tilt, tangent)
        rest = tangent - np.einsum('k,kij->ij', mode, tilt)
        # One half of each shared oxygen force is attributed to each Ti.
        # Overlapping local torques are diagnostics, not independent modes.
        torque = .5*np.cross(bonds, oxygen[j]).reshape(64, 6, 3).sum(1) @ Q.T
        return {'all': (F, 960), 'Sr': (F[species == 0], 192), 'Ti': (F[ti], 192),
                'O': (oxygen, 576), 'axial': (axial, 192), 'tangent': (tangent, 384),
                'actual_axial': (actual, 192), 'actual_tangent': (oxygen-actual[:, None]*long, 384),
                'torque': (torque, 192), 'M': (mode[:3], 3), 'R': (mode[3:], 3),
                'M+R': (mode, 6), 'other_tangent': (rest, 378),
                **{name: (mode[k:k+1], 1) for k, name in enumerate(('Mx','My','Mz','Rx','Ry','Rz'))}}

    return project, stats


def read_frames():
    verified = {Path(path).name: sha for sha, path in
                (s.split() for s in Path('targets.sha256').read_text().splitlines()) if '/water/' not in path}
    for path in (XYZ, EDGE):
        require(digest(path) == verified[path.name], 'frozen data hash mismatch')
    ops, geometry_stats, references, species, groups = [], [], [], [], []
    with XYZ.open() as src:
        for k in range(NFRAME):
            require(int(next(src)) == NSITE, 'unexpected atom count')
            header = next(src)
            require('split=valid ' in header and 'source=SrTiO3-4x4x4 ' in header, 'unexpected split')
            fields = re.search('Properties=(\\S+)', header)[1].split(':')
            width = 0
            columns = {}
            for name, count in zip(fields[::3], fields[2::3]):
                columns[name] = slice(width, width+int(count))
                width += int(count)
            groups.append(re.search(r'trajectory_id=(\S+)', header)[1])
            cell = np.fromstring(re.search('Lattice="([^"]+)"', header)[1], sep=' ').reshape(3, 3)
            a = np.array([next(src).split() for _ in range(NSITE)])
            z = np.array([('Sr', 'Ti', 'O').index(sym) for sym in a[:, 0]])
            proj, stats = geometry(cell, z, a[:, columns['pos']].astype(float))
            ops.append(proj)
            geometry_stats.append(stats)
            references.append(a[:, columns['REF_forces']].astype(float))
            species.append(z)
        require(not src.read().strip(), 'unexpected extra frames')
    stats = np.array(geometry_stats)
    print('topology: bonds=%.6f..%.6f min_alignment=%.6f max_site_mismatch=%.6f min_nonbond=%.6f' %
          (stats[:, 0].min(), stats[:, 1].max(), stats[:, 2].min(), stats[:, 3].max(), stats[:, 4].min()))
    group = np.array([list(dict.fromkeys(groups)).index(label) for label in groups])
    require(np.array_equal(np.bincount(group), [10, 5, 10, 5]), 'wrong trajectory split')
    return ops, np.array(references), np.array(species), group


def projections(ops, force):
    rows = [project(x) for project, x in zip(ops, force*1000)]
    result = {}
    for key in rows[0]:
        x = np.stack([r[key][0] for r in rows]).reshape(NFRAME, -1)
        ss = (x*x).sum(1)
        result[key] = (ss, rows[0][key][1], x)
    require(np.allclose(result['O'][0], sum(result[k][0] for k in ('axial', 'M', 'R', 'other_tangent')),
                        rtol=1e-12, atol=1e-12), 'oxygen projection closure')
    return result


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    arg.add_argument('--modes', type=int, nargs='+', default=[4, 5, 7, 20, 21])
    arg.add_argument('--root', type=Path, default=Path('../shell_exp17/sto'))
    args = arg.parse_args()
    ops, ref, z, group = read_frames()
    y = projections(ops, ref)
    edge = np.fromfile(EDGE, dtype='<f8', offset=NFRAME*8, count=3*NFRAME*NSITE).reshape(ref.shape)
    edge_error = projections(ops, edge-ref)
    tables, deltas, manifest = [], [], []
    resample = np.array(list(product(range(4), repeat=4)))
    counts = np.bincount(group)

    def score(seed, precision, model, errors):
        for key, (ss, n, x) in errors.items():
            refss, _, r = y[key]
            # Average signed amplitude error is meaningful per scalar axis.
            # Normalized radial bias is a vector diagnostic for whole blocks.
            bias = x.mean() if key in ('Mx','My','Mz','Rx','Ry','Rz') else ''
            length = np.sqrt(refss)
            radial = np.divide((x*r).sum(1), length, out=np.zeros_like(length), where=length > 0)
            tables.append([seed, precision, model, key, n, np.sqrt(refss.mean()/n),
                           np.sqrt(ss.mean()/n), bias, radial.mean()/np.sqrt(n),
                           (x*r).sum()/refss.sum(), *[np.sqrt(ss[group == k].mean()/n) for k in range(4)]])

    # Mutually exclusive force subspaces only; torque has different units
    # and counts shared sites, so it must not enter this accounting.
    partition = ('Sr', 'Ti', 'axial', 'other_tangent', 'M', 'R')
    score('-', 64, 'edge', edge_error)
    for seed in args.seeds:
        err = {32: {}, 64: {}}
        for mode in args.modes:
            path = args.root/f'ax{seed}-{mode}.tsv'
            data = np.loadtxt(path).reshape(NFRAME, NSITE, 12)
            require(np.isfinite(data).all() and (data[:, :, 0] == np.arange(NFRAME)[:, None]).all()
                    and (data[:, :, 1] == np.arange(NSITE)).all() and (data[:, :, 2] == z).all()
                    and abs(data[:, :, 9:]-ref).max() < 1e-7, f'{path}: identity/labels mismatch')
            manifest.append(f'{digest(path)}  {path}\n')
            for precision, k in [(32, 3), (64, 6)]:
                proj = projections(ops, data[:, :, k:k+3]-ref)
                score(seed, precision, mode, proj)
                err[precision][mode] = proj
        for precision, by_mode in err.items():
            for a, b in ((4, 5), (5, 7), (20, 21), (20, 7), (21, 7)):
                if a not in by_mode or b not in by_mode:
                    continue
                gain = (by_mode[a]['all'][0] - by_mode[b]['all'][0]).mean()
                for key, (ss, n, _) in by_mode[a].items():
                    tt = by_mode[b][key][0]
                    change = (ss-tt).mean()
                    def rms(v):
                        return np.sqrt(v.mean()/n)
                    def grouped(v):
                        return np.bincount(group, weights=v)
                    def bootstrap(v):
                        return np.sqrt(grouped(v)[resample].sum(1)/counts[resample].sum(1)/n)
                    delta = np.sort(bootstrap(tt)-bootstrap(ss))
                    deltas.append([seed, precision, a, b, key, rms(ss), rms(tt), rms(tt)-rms(ss),
                                   delta[6], delta[-7], 1-tt.sum()/ss.sum(),
                                   change/960 if key in partition else '',
                                   change/gain if key in partition and gain != 0 else '',
                                   *((np.sqrt(grouped(tt)/counts)-np.sqrt(grouped(ss)/counts))/np.sqrt(n))])
    for name, head, rows in [
        ('tilts', 'seed precision model channel dof ref_rms error_rms signed_mean radial_bias fractional_slope g0 g1 g2 g3', tables),
        ('tilt_pairs', 'seed precision from to channel rms_a rms_b delta lo hi mse_removed total_mse_gain gain_share dg0 dg1 dg2 dg3', deltas)]:
        with open(name+'.csv', 'w', newline='') as stream:
            out = csv.writer(stream, lineterminator='\n')
            out.writerow(head.split())
            out.writerows(rows)
    Path('tilt_inputs.sha256').write_text(''.join(manifest))


if __name__ == '__main__':
    main()
