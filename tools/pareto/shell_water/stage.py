"""Stage training inputs only; audit held-out identity metadata and geometry, not targets."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np


def frames(path):
    with path.open() as f:
        while line := f.readline():
            header = f.readline()
            rows = [f.readline() for _ in range(int(line))]
            yield header, rows


def field(name, header):
    return re.search(r'(?:^| )' + name + r'=(\S+)', header)[1]


def lattice(header):
    return np.fromstring(re.search('Lattice="([^"]+)', header)[1], sep=' ').reshape(3, 3)


def writeframe(out, header, rows):
    out.write(str(len(rows)) + '\n' + header)
    out.writelines(rows)


def invariant_probe(header, rows, out):
    # Reverse atom order, translate, and shift individual atoms by lattice vectors.
    cell = lattice(header)
    moved = []
    for i, row in enumerate(rows):
        a = row.split()
        x = np.array(a[1:4], float) + [2.78, -1.353, 5.041] + (-1)**i * cell[i % 3]
        moved.append(' '.join([a[0], *map(str, x), *a[4:]]) + '\n')
    writeframe(out, header, rows)
    writeframe(out, header, moved[::-1])


def dimers(out):
    # Scan up to the exact *outer* contact switch, b. Restrict signs to r < b.
    # Zero labels are format fields only; no dimer enters fitting or scoring.
    for kind, stop in [('OO', 2.18), ('OH', .81), ('HH', 1.24)]:
        for k, r in enumerate(np.linspace(.5*stop, stop, 101)):
            h = ('Lattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:mol_id:I:1:REF_forces:R:3 '
                 f'frame_id={kind}-{k} REF_energy=0 REF_stress="_JSON [[0,0,0],[0,0,0],[0,0,0]]" pbc="T T T"\n')
            writeframe(out, h, [f'{kind[0]} 0 0 0 0 0 0 0\n', f'{kind[1]} {r} 0 0 1 0 0 0\n'])


def stage(source):
    dest = Path('data')
    dest.mkdir(exist_ok=True)
    report, groups, hashes, ids = {}, {}, {}, set()
    for split, name, n in [('train', 'train_aug', 540), ('valid', 'valid', 30),
                           ('teacher-test', 'teacher-test', 60), ('teacher-test', 'close_test', 48)]:
        path = source / (name + '.xyz')
        stats, trajectories, parents = Counter(), set(), set()
        coords = set()
        fingerprint = sha256()
        if name == 'train_aug':
            close = (dest / 'train_close.xyz').open('w')
        for k, (header, rows) in enumerate(frames(path)):
            assert len(rows) == 648 and field('split', header) == split
            frame = field('frame_id', header)
            assert frame not in ids, frame
            ids.add(frame)
            regime = field('regime', header)
            stats[regime] += 1
            if regime == 'close':
                parent = field('base_frame_id', header)
                parents.add(parent)
                trajectories.add(parent.split(':')[0])
                if name == 'train_aug':
                    writeframe(close, header, rows)
            else:
                trajectories.add(field('trajectory_id', header))
            if k == 0 and name == 'valid':
                with (dest / 'invariance.xyz').open('w') as out:
                    invariant_probe(header, rows, out)
            # Include species and cell; exclude label columns, momenta and molecule IDs.
            atoms = [row.split(None, 4)[:4] for row in rows]
            canonical = np.array([a[1:] for a in atoms], '<f8')
            digest = sha256(lattice(header).astype('<f8').tobytes() + ''.join(a[0] for a in atoms).encode()
                            + canonical.tobytes()).digest()
            coords.add(digest)
            fingerprint.update(digest)
        if name == 'train_aug':
            close.close()
            assert stats == {'target': 200, 'hot': 100, 'close': 240}
        assert sum(stats.values()) == n == len(coords)
        assert not any(coords & other for other in hashes.values())
        assert not any(trajectories & other for key, other in groups.items() if key != split)
        assert parents <= ids and all(p.startswith(split + '-') for p in parents)
        groups.setdefault(split, set()).update(trajectories)
        hashes[name] = coords
        report[name] = dict(frames=n, regimes=stats, trajectories=sorted(trajectories),
                            unique_close_parents=len(parents), geometry_sha256=fingerprint.hexdigest())
    for name in ['train_aug.xyz', 'valid.xyz']:
        link = dest / name
        if not link.is_symlink():
            link.symlink_to((source / name).resolve())
        assert link.samefile(source / name)
    with (dest / 'dimer.xyz').open('w') as out:
        dimers(out)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    stage(Path(sys.argv[1]))
