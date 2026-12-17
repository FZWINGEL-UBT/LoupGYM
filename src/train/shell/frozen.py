"""Remove only the diagonal or cross part of trained R² without refitting.

Run under experiment.sh's guarded `frozen` operation after the axial campaign.
The 7/20/21 arms have identical normalizers, encoder, and parameter layout.
Use FP64 here to avoid cancellation from differencing tiny force responses.
"""
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe, source, frame = sys.argv[1:]
source = Path(source)
raw = source.read_bytes()
magic, ns, hidden, mode = struct.unpack_from('<4siii', raw)
assert (magic, ns, mode) == (b'SHL1', 3, 7)


def prediction(path):
    pred, target = [], []
    with path.open() as f:
        for row in f:
            vals = row.split()
            pred.extend(map(float, vals[6:9]))
            target.extend(map(float, vals[9:12]))
    return pred, target


def diff(a,b):
    return [1000*(x-y) for x,y in zip(a,b)]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))/len(a)


def rms(a):
    return sqrt(dot(a,a))


residual = {}
with tempfile.TemporaryDirectory(dir='tmp') as tmp:
    ck, out = Path(tmp)/'frozen.shl', Path(tmp)/'forces.tsv'
    for variant in (7,20,21):
        ck.write_bytes(raw[:12] + struct.pack('<i',variant) + raw[16:])
        subprocess.run([exe,'dump',str(ck),frame,str(out)],check=True)
        pred, truth = prediction(out)
        residual[variant] = diff(pred,truth)
full, diag, cross = residual.values()
without = [d+c-f for d,c,f in zip(diag,cross,full)]
axial_diag = [f-c for f,c in zip(full,cross)]
axial_cross = [f-d for f,d in zip(full,diag)]
print(json.dumps(dict(checkpoint_sha256=sha256(raw).hexdigest(), components=len(full),
                      full=rms(full), only_diagonal=rms(diag), only_cross=rms(cross),
                      no_axial=rms(without), diagonal_force=rms(axial_diag),
                      cross_force=rms(axial_cross), full_residual_dot_cross=dot(full,axial_cross),
                      full_residual_dot_diagonal=dot(full,axial_diag),
                      diagonal_dot_cross=dot(axial_diag,axial_cross)),allow_nan=False))
