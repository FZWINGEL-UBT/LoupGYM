"""Audit the separate, validation-seeded DAgger arm without consulting held-out labels."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from gate import frames


root = Path('/mnt/homes/zwingel/loupt_screen')
merged = root/'dagger_work/wat_train_dag250.xyz'
supplement = root/'dagger_work/wat_dag250.xyz'
base = root/'data/water/train_aug.xyz'


def fractional(header, rows):
    cell = np.fromstring(re.search('Lattice="([^"]+)"', header)[1], sep=' ').reshape(3, 3)
    x = np.array([s.split()[1:4] for s in rows], float)
    return (x-x[0]) @ np.linalg.inv(cell), cell


def main():
    h = sha256(base.read_bytes())
    h.update(supplement.read_bytes())
    assert h.hexdigest() == sha256(merged.read_bytes()).hexdigest()
    src = root/'harvest_wat_only.sh'
    assert '--md-init "$DW/valid.xyz" --md-frame 0' in src.read_text()
    selected = np.array([fractional(head, rows)[0] for _, head, rows in frames(supplement)])
    assert len(selected) == 250
    info = {'merged_sha256': h.hexdigest(), 'harvest_sha256': sha256(src.read_bytes()).hexdigest(),
            'source': 'valid[0] seeded 10 rollouts. Not an independent validation set.',
            'check': 'nearest RMS displacement in A, atom order preserved, translation and periodic wrapping removed'}
    for key in ('valid', 'teacher-test', 'close_test'):
        minimum = float('inf')
        for _, head, rows in frames(root/f'data/water/{key}.xyz'):
            frac, cell = fractional(head, rows)
            delta = selected-frac
            cart = (delta-np.rint(delta)) @ cell
            square = np.einsum('ijk,ijk->i', cart, cart)/len(rows)
            minimum = min(minimum, float(np.sqrt(square.min())))
        if minimum < 1.e-4:
            raise ValueError(f'geometry overlap with {key}: {minimum}')
        info[key] = minimum
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
