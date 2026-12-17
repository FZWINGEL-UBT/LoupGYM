"""Project each energy channel onto extension of each O–H in a replay.

Usage: python3 bonds.py ../loupr17 rewind64/forward 5079 5080 5081
The reaction coordinate moves each pair at fixed pair center of mass;
positive means tensile force. Other positions are fixed, not minimized.
"""
from pathlib import Path
import json
import sys
import struct
import numpy as np
import gram
import witness


def run(root, trace, oxygen, *hydrogens):
    frame_path = root/trace/'frames.xyz'
    steps, h, z, x, _, motion = map(np.array, zip(*witness.load(frame_path)))
    files = [Path(__file__), Path(gram.__file__), Path(witness.__file__),
             Path(__file__).with_name('reference.cpp'), frame_path]
    nf, n = z.shape
    assert (z[:, oxygen] == 0).all() and (z[:, hydrogens] == 1).all() and len(hydrogens) == 2
    d = x-x[:, oxygen, None, :]
    d -= np.rint(d @ np.linalg.inv(h)) @ h
    r = np.linalg.norm(d, axis=2)
    u = d[:, hydrogens]/r[:, hydrogens, None]
    cosine = np.einsum('fi,fi->f', u[:, 0], u[:, 1])
    # Positive generalized force opens H–O–H. Keep O and both lengths fixed;
    # increase the angle symmetrically about its bisector (radians).
    tangent = (cosine[:,None,None]*u-u[:,::-1])/np.sqrt(1-cosine**2)[:,None,None]
    dx = .5*r[:,hydrogens,None]*tangent
    r[:, [oxygen, *hydrogens]] = np.inf
    nearest_h = np.argmin(np.where(z == 1, r, np.inf), axis=1)
    nearest_o = np.argmin(np.where(z == 0, r, np.inf), axis=1)
    out = dict(trace=trace, steps=steps.tolist(), oxygen=oxygen, hydrogens=hydrogens,
               length_A=np.linalg.norm(d[:,hydrogens], axis=2).tolist(), angle_deg=np.degrees(np.arccos(cosine)).tolist(),
               other_H=nearest_h.tolist(), other_H_A=r[np.arange(nf),nearest_h].tolist(),
               other_O=nearest_o.tolist(), other_O_A=r[np.arange(nf),nearest_o].tolist(), order=gram.ALL)
    for tag in ('ls342', 'bound42', 'lower42'):
        model = root/tag/'model.shl'
        files.append(model)
        raw = model.read_bytes()
        offset = 4 if raw[:4]==b'RSP1' else 12
        ns, hidden, mode, a, R = struct.unpack_from('<3i2d', raw, offset)
        assert ns==2 and mode==3
        term, field = gram.reference(model, max(a,R), h, x, z, 'witness')
        force = term[:, :, 10:].reshape(nf, len(gram.ALL), n, 3)
        relative = (15.999*force[:, :, hydrogens]-1.008*force[:, :, oxygen, None, :])/17.007
        axial = np.einsum('ftij,fij->fit', relative, u)
        opening = np.einsum('ftij,fij->ft', force[:, :, hydrogens], dx)
        rho, k, alpha = field[:, oxygen, :3].T
        q = .5*k*rho**2
        if raw[:4]==b'RSP1':
            out['parent_motion_error_eVA'] = gram.peak(force.sum(axis=1)-motion)
        elif raw[:4]==b'RQB1':
            C = struct.unpack_from('<d', raw, 4)[0]
            q /= np.hypot(1, q/C)
        elif raw[:4]==b'RQL1':
            C = struct.unpack_from('<d', raw, 4)[0]
            mask = q < -C
            q[mask] = (q[mask]+C)/np.hypot(1, (q[mask]+C)/C)-C
        out[tag] = dict(h=rho.tolist(), k=k.tolist(), q=q.tolist(), ah=(rho*alpha).tolist(),
                        bond_force_terms=axial.tolist(), bond_force_total=axial.sum(axis=2).tolist(),
                        angle_force_terms=opening.tolist(), angle_force_total=opening.sum(axis=1).tolist())
    out['sha256'] = {str(p):gram.digest(p) for p in files}
    return out


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:])), indent=2, allow_nan=False))
