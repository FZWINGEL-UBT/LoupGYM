"""Score LOUPT_WS_DUMP_EF at the deployed weights and compare with its FP32 reference."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def frames(path):
    with path.open() as f:
        while line := f.readline():
            header = f.readline()
            rows = [f.readline() for _ in range(int(line))]
            yield line + header + ''.join(rows), header, rows


def targets(header, rows):
    properties = re.search(r'Properties=(\S+)', header)[1].split(':')
    fields = {}
    start = 0
    for k, width in zip(properties[::3], properties[2::3]):
        fields[k] = slice(start, start + int(width))
        start += int(width)
    arr = np.array([s.split() for s in rows])
    energy = float(re.search(r'REF_energy=(\S+)', header)[1])
    # In --bench mode LOUPT_WS_DUMP_EF includes e0 for both WS and FP32.
    return energy, arr[:, fields['REF_forces']].astype(float), arr[:, fields['pos']].astype(float)


def closest(header, pos):
    cell = np.fromstring(re.search('Lattice="([^"]+)', header)[1], sep=' ').reshape(3, 3)
    # Water cells have mild shear. Wrap fractional distances; only short pairs matter.
    i, j = np.triu_indices(len(pos), 1)
    x = (pos[i]-pos[j]) @ np.linalg.inv(cell)
    dx = (x-np.rint(x)) @ cell
    return float(np.sqrt(np.einsum('ij,ij->i', dx, dx).min()))


def score(name, ckpt, split, logdir):
    err, energies, distances = [], [], []
    with tempfile.TemporaryDirectory(dir=logdir) as folder:
        temp = Path(folder)
        plan = []
        for k, (frame, _, _) in enumerate(frames(split)):
            (temp/f'{k}.xyz').write_text(frame)
            plan.append(f'{name} {ckpt} {temp}/{k}.xyz 1,1,1 {temp}/{k}.ef\n')
        with (logdir/f'{name}-{split.stem}.log').open('w') as log:
            subprocess.run(['./series'], input=''.join(plan), text=True, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        for k, (_, header, rows) in enumerate(frames(split)):
            vals = np.fromfile(temp/f'{k}.ef', '<f8')
            native, ref = vals[2:].reshape(2, len(rows), 3)
            e, f, pos = targets(header, rows)
            err.append(np.stack((native-f, ref-f, native-ref, (native-ref)*np.sign(ref))))
            energies.append((vals[:2]-e)/len(rows))
            if split.stem == 'close_test':
                distances.append(closest(header, pos))
    diff = np.concatenate(err, axis=1)*1000
    rms = np.sqrt((diff**2).mean(axis=(1, 2)))
    ener = np.sqrt((np.array(energies)**2).mean(axis=0))*1000
    record = dict(model=name, split=split.stem, frames=len(err), components=diff[0].size,
                  ws_F=rms[0], ref_F=rms[1], ws_E=ener[0], ref_E=ener[1],
                  ws_max_F=np.abs(diff[0]).max(), ws_ref_rms=rms[2],
                  ws_ref_max=np.abs(diff[2]).max(), ws_ref_signed=diff[3].mean())
    if distances:
        record.update(min_A=min(distances), below_1A=sum(d < 1 for d in distances))
    if split.stem == 'valid':
        # The historical supplemental rollout was seeded from the first valid cell.
        rest = diff[0, err[0].shape[1]:]
        record['ws_F_excluding_seed'] = float(np.sqrt(np.mean(rest**2)))
    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logdir', type=Path)
    parser.add_argument('name')
    parser.add_argument('ckpt', type=Path)
    parser.add_argument('splits', type=Path, nargs='+')
    args = parser.parse_args()
    for split in args.splits:
        score(args.name, args.ckpt, split, args.logdir)
