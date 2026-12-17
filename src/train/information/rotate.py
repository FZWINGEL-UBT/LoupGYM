"""Proper rotation independent of the FP64 reflection and strain FD checks."""
from pathlib import Path
import json
import re
import subprocess
import sys
import numpy as np

sys.path.insert(0, 'pareto/water')
from gate import frames, targets

out, obj, ck, path = map(Path, sys.argv[1:])
frame, header, rows = next(frames(path))
_, _, p = targets(header, rows)
axis = np.array([3., 1., -2.])/np.sqrt(14.)
a = .714
q = np.cos(a)*np.eye(3) + (1.-np.cos(a))*np.outer(axis, axis) + np.sin(a)*np.cross(np.eye(3), axis)
cell = np.fromstring(re.search('Lattice="([^"]+)', header)[1], sep=' ').reshape(3, 3)
rotated = re.sub('Lattice="[^"]+"', 'Lattice="' + ' '.join(map(str, (cell@q).ravel())) + '"', header)
xyz = out/'rot.xyz'
with xyz.open('w') as f:
    f.write(frame)
    f.write(f'{len(rows)}\n'+rotated)
    # Labels in the second row are immaterial: only compare model predictions.
    for pos, row in zip(p@q, rows):
        x = row.split()
        print(x[0], *pos, *x[4:], file=f)
with (out/'rotation.log').open('w') as log:
    subprocess.run([obj/'reference', '--train', xyz, '--load', ck, '--name', 'rot', '--epochs', '0', '--out', out, '--dump-pred', out/'rot'],
                   stdout=log, stderr=subprocess.STDOUT, check=True)
raw = np.fromfile(out/'rot_train.bin', '<f8', offset=16)
forces = raw[4:].reshape(2, 2, -1, 3)[1]
e = abs(raw[2]-raw[3])
df = abs(forces[0]@q-forces[1]).max()
print(json.dumps(dict(rotation_F_eVA=df, rotation_E_eV=e), allow_nan=False))
assert e < 1e-8 and df < 1e-8
