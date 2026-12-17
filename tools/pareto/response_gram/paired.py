"""Score only the two RQL1 data controls on the original post hoc angle panel.

Usage: python3 paired.py ../loupr_physics17 REPLAY_MODEL BENT_MODEL > paired.json
The replay and bent inputs are hashed only. They are never used as evaluation
geometries. Compare the panel and evaluator to the original angles.json hashes.
"""
import csv
import json
from pathlib import Path
import struct
import sys

import numpy as np
import angles
from gram import ALL, digest


def run(teacher, replay, bent):
    root = Path(__file__).resolve().parent
    base = json.loads((root/'angles.json').read_text())
    pinned = {Path(key).name: sha for key, sha in base['sha256'].items()}
    common = [teacher/name for name in ('angle.xyz', 'angle_mono.xyz', 'angle.csv', 'angle.json')]
    common.extend(root/name for name in ('angles.py', 'gram.py', 'reference.cpp'))
    hashes = {str(p): digest(p) for p in common}
    assert all(pinned[p.name]==hashes[str(p)] for p in common)
    models = dict(replay=replay, bent=bent)
    headers = [struct.unpack_from('<4sd3i3d', p.read_bytes()) for p in models.values()]
    assert headers[0] == headers[1] and headers[0][0] == b'RQL1' and headers[0][4] == 3
    assert digest(replay)!=digest(bent)
    bind = [teacher/'bend'/name for name in ('bend.json', 'replay.xyz', 'bent.xyz')]
    hashes.update({str(p): digest(p) for p in [*bind, *models.values(), root/'angles.json', Path(__file__)]})
    design = json.loads(bind[0].read_text())
    assert design['frame_count']==564 and design['bends']==288
    for p in bind[1:]:
        assert hashes[str(p)]==design['outputs'][p.stem]['sha256']
    out = dict(sha256=hashes, units=base['units'], term_order=ALL, C_eV=headers[0][1],
               checkpoints={key:str(p) for key,p in models.items()})
    with common[2].open() as f:
        rows = list(csv.DictReader(f))
    for key, path, i in [('fluid',common[0],5079), ('monomer',common[1],0)]:
        h, z, x = map(np.array,zip(*angles.frames(path)))
        data = angles.phase(h,z,x,i,[r for r in rows if r['phase']==key],models)
        assert data['start']==base[key]['start'] and data['off24']==base[key]['off24']
        assert np.allclose(data['angle_deg'],base[key]['angle_deg'],rtol=0,atol=1e-10)
        out[key] = data
    return out


if __name__ == '__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])), indent=2, allow_nan=False))
