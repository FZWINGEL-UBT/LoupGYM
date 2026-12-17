"""CPU replay of the supplied Loup-R NVE ring, not an MD run or a teacher score.
Usage: python3 witness.py ../loupr17/ls342/model.shl ../loupr17/trace
The trace uses REF_forces as storage for the moving deployed force and dummy
mol_id/stress. Read actual summed virials from steps.tsv; energy omits offset.
"""
import json
from pathlib import Path
import re
import struct
import sys

import numpy as np

from gram import ALL, digest, peak, reference


def load(path):
    with path.open() as f:
        while line := f.readline():
            header = next(f)
            step = int(re.search(r'\bstep=(\d+)', header)[1])
            box = np.fromstring(re.search('Lattice="([^"]+)', header)[1], sep=' ').reshape(3, 3)
            rows = [next(f).split() for _ in range(int(line))]
            z = np.array([{'O': 0, 'H': 1}[r[0]] for r in rows])
            vals = np.array([r[1:] for r in rows], float)
            yield step, box, z, vals[:, :3], vals[:, 4:7], vals[:, 7:10]


def environment(i, h, z, x, f, force, field):
    # Separate the analytic rational repulsion from the fixed local column.
    # A positive projection points in the direction of actual acceleration.
    d = x-x[i]
    d -= np.rint(d @ np.linalg.inv(h)) @ h
    r = np.linalg.norm(d, axis=1)
    r[i] = np.inf
    pair = z+z[i]
    q = np.array([2.18, .81, 1.24])[pair]/r
    t = np.maximum(0., q-1)
    u = 1/(1+np.array([24, 30, 30])[pair]*t)
    slope = -np.array([10866.71, 13634.51, 3673.43])[pair]*(u*t)**2*(1+2*u)*q/r
    core = (slope/r) @ d
    direction = force/np.linalg.norm(force)
    blocks = np.vstack((core, f[0]-core, f[1:]))
    near = np.argsort(r)[:5]
    return dict(atom=int(i), species='OH'[z[i]],
                nearest=[(int(j), 'OH'[z[j]], float(r[j])) for j in near],
                moving_F=force.tolist(), F_blocks=blocks.tolist(),
                quad_h_path=float(field[i, 3:] @ direction),
                quad_k_path=float((f[2]-field[i, 3:]) @ direction),
                projection=(blocks @ direction).tolist(), norm=float(np.linalg.norm(force)))


def summarize(model, root):
    inputs = [root/'steps.tsv', root/'frames.xyz', root/'static.tsv', root/'static.tsv.ew']
    with model.open('rb') as f:
        magic, ns, H, mode, a, R, taper, _ = struct.unpack('<4s3i4d', f.read(48))
    assert magic == b'RSP1' and ns == 2 and mode == 3
    steps, h, z, x, p, forces = map(np.array, zip(*load(inputs[1])))
    nframes, n = z.shape
    log = np.loadtxt(inputs[0], skiprows=1, ndmin=2)
    norm = np.linalg.norm(forces, axis=2)
    assert np.array_equal(log[:, 0], steps)
    assert np.allclose(log[:, 4], norm.max(axis=1), rtol=1e-12) and (log[:, 5] == norm.argmax(axis=1)).all()
    oracle, field = reference(model, max(R, a), h, x, z, 'witness')
    density, stiffness = field[:, :, 0], field[:, :, 1]
    quad = .5*stiffness*density**2
    assert peak(quad.sum(axis=1)-oracle[:, 2, 0]) < 1e-8
    terms = oracle[:, :, 10:].reshape(nframes, len(ALL), n, 3)
    total = oracle.sum(axis=1)
    gpu = np.loadtxt(inputs[2]).reshape(nframes, n, 12)
    ew = np.loadtxt(inputs[3]).reshape(nframes, 21)
    assert np.array_equal(gpu[:, :, 9:], forces) and np.array_equal(gpu[:, :, 2], z)
    assert (gpu[:, :, 0] == np.arange(nframes)[:, None]).all() and (gpu[:, :, 1] == np.arange(n)).all()
    assert np.array_equal(ew[:, 0], np.arange(nframes))
    f = total[:, 10:].reshape(forces.shape)
    cpu_check = dict(force_eVA=peak(f-gpu[:, :, 6:9]), energy_eV=peak(total[:, 0]-ew[:, 11]),
                     virial_eV=peak(total[:, 1:10]-ew[:, 12:]))
    ke = .5*np.sum(np.sum(p*p, axis=2)/np.array([15.999, 1.008])[z], axis=1)
    cpu_te = ke+total[:, 0]
    j = int(norm[-1].argmax())
    rows = []
    for k, step in enumerate(steps):
        i = int(norm[k].argmax())
        def site(l):
            return environment(l, h[k], z[k], x[k], terms[k, :, l], forces[k, l], field[k])
        worst = np.argsort(quad[k])[:4]
        extrema = {}
        for species in (0, 1):
            pick = z[k] == species
            extrema['OH'[species]] = dict(k_min=float(stiffness[k, pick].min()), k_max=float(stiffness[k, pick].max()),
                                         h_abs_max=peak(density[k, pick]))
        rows.append(dict(step=int(step), drift_meV_atom=float(log[k, 1]), temperature_K=float(log[k, 2]),
                         cpu_drift_on_moving_states=float((cpu_te[k]-cpu_te[0])*1000/n),
                         E_terms=oracle[k, :, 0].tolist(), kinetic=float(ke[k]),
                         extrema=extrema, lowest_quad=[
                             dict(atom=int(l), species='OH'[z[k,l]], h=float(density[k,l]), k=float(stiffness[k,l]),
                                  E=float(quad[k,l]), ah=float(field[k,l,2]*density[k,l])) for l in worst],
                         moving_vs_cpu=dict(force_max=peak(forces[k]-f[k]),
                                            energy=peak(log[k, 3]-total[k, 0]),
                                            virial_max=peak(log[k, 6:]-total[k, 1:10])),
                         moving_vs_static32_max=peak(forces[k]-gpu[k, :, 3:6]),
                         peak=site(i), trigger_site=site(j) if i!=j else None))
    # Independent lossless coordinate probe of the peak atom in the trigger
    # geometry. The projection axes and all other coordinates are held fixed.
    d = forces[-1, j]/norm[-1, j]
    eps = 1e-5
    displaced = np.repeat(x[-1:], 4, axis=0)
    displaced[:, j] += eps*np.array([-2, -1, 1, 2])[:, None]*d
    energy = reference(model, max(a, R), np.repeat(h[-1:], 4, axis=0), displaced, np.repeat(z[-1:], 4, axis=0))[:, :, 0]
    fd = -np.array([1., -8., 8., -1.]) @ energy/(12*eps)
    expected = terms[-1, :, j] @ d
    return dict(sha256={str(path): digest(path) for path in [model, *inputs, Path(__file__),
                Path(__file__).with_name('reference.cpp'), Path(__file__).with_name('gram.py')]},
                n=n, step_fs=.5, energy_order=ALL, force_order=['core', 'local_e']+ALL[1:],
                cpu_vs_static64_max=cpu_check, trigger_projection_fd=fd.tolist(),
                trigger_projection_exact=expected.tolist(), fd_scaled=peak((fd-expected)/np.maximum(1, abs(expected))),
                rows=rows)


if __name__ == '__main__':
    print(json.dumps(summarize(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
