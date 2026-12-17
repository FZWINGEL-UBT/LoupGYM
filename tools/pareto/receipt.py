"""Reduce a Relay / lift experiment directory to a machine-readable receipt.

On the NFS, from relay/lift, run python3 -B receipt.py > receipt.json.
Only completed runs appear. The training recipe is recorded separately from
whether the frozen checkpoint passed the deployed held-out and MD gates.
"""
import array
import hashlib
import json
import math
import re
import shlex
from pathlib import Path
from statistics import mean

root = Path.cwd()
relay = root.parent / 'LoupGYM-matrix-moment/src/train/relay'


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def numbers(line):
    return {k: float(v) for k, v in re.findall(r'\b(\w+)=([-+\d.eE]+)\b', line)}


def paired(rows):
    a, b = rows[0]['name'], rows[1]['name']
    assert a != b and [r['name'] for r in rows] == [a,b,b,a,b,a,a,b]
    first = rows[0]
    result = {k: first[k] for k in ('N', 'steps', 'dt', 'T0')}
    for r in rows:
        assert all(r[k] == v for k, v in result.items()) and r['graph'] and not r.get('u1_respa', 0)
        assert 0 < r['T_end'] < 1000 and r['whole_md_ns']*r['N']*r['steps'] > 3e9
    for name in (a, b):
        times = [r['whole_md_ns'] for r in rows if r['name'] == name]
        result[name] = {'ns': times, 'mean': mean(times), 'ABBA': mean(times[:2]), 'BAAB': mean(times[2:])}
    return result


def trajectory_errors(folder, model, ids, expected):
    # The 60 frames come from just two trajectories. Do not treat 57,600
    # force components as independent samples of generalization performance.
    prefix = folder/(model+'_test')
    data = prefix.with_suffix('.bin').read_bytes()
    truth = memoryview(data)[8+20*len(ids):].cast('d')
    errors = {}
    for i, trajectory in enumerate(ids):
        pred = array.array('d', Path(f'{prefix}_{i}.bin').read_bytes())
        assert len(pred) == 1922
        mse = sum((pred[j+2]-truth[960*i+j])**2 for j in range(960))/960
        errors.setdefault(trajectory, []).append(mse)
    pooled = 1000*math.sqrt(mean(x for group in errors.values() for x in group))
    assert math.isclose(pooled, expected, rel_tol=1e-10)
    return {key: 1000*math.sqrt(mean(group)) for key, group in errors.items()}


def training():
    for path in sorted(root.glob('*/fit.log')):
        folder = path.parent
        ckpt = folder / (folder.name + '.loupt')
        if ckpt.exists():
            record, = [json.loads(row[7:]) for row in path.read_text().splitlines() if row.startswith('RESULT ')]
            args = shlex.split((folder/'command').read_text())
            inputs = (folder/'inputs.sha256').read_text().splitlines()
            yield folder.name, {'metrics': record, 'sha256': sha(ckpt), 'parent': inputs[1].split()[1],
                                    'init_sha256': inputs[2].split()[0], 'train': Path(args[args.index('--train')+1]).name,
                                    'epochs': int(args[args.index('--epochs')+1]), 'seed': int(args[args.index('--seed')+1]),
                                    'lr': float(args[args.index('--lr-peak')+1])}


def native():
    for path in sorted(relay.glob('*.fit')):
        ckpt = path.with_suffix('.rly')
        check = path.with_suffix('.check')
        if not check.exists():
            continue
        cfg = path.read_text().splitlines()[0].split()
        sys, mode, hidden, r, length, taper, seed, epochs, lr = [s.split('=')[1] for s in cfg[1:]]
        grad, valid, precision = check.read_text().splitlines()[-3:]
        assert 'gradcheck' in grad and 'valid.xyz' in valid and 'fp32_vs_fp64' in precision
        cmd = f'fit {sys} {mode} {hidden} {r} {length} {taper} {seed} {epochs} {lr} $D/{sys} {ckpt.name}'
        item = {'command': cmd, 'sha256': sha(ckpt), 'valid': numbers(valid), 'gradient': numbers(grad), 'precision': numbers(precision)}
        for label in ('test', 'close', 'nve', 'bulk'):
            file = path.with_suffix('.'+label)
            if file.is_file():
                item[label] = numbers(next(line for line in file.read_text().splitlines() if 'frames=' in line or 'relay_md' in line))
        for label in ('Sr-O', 'Ti-O'):
            contact = path.with_suffix('.'+label)
            if contact.exists():
                # Synthetic contact labels are stale; only compare precision.
                item[label] = numbers(contact.read_text().splitlines()[-1])
        yield path.stem, item


out = {'nfs': str(root.parent), 'units': 'meV/Angstrom, meV/atom, meV/Angstrom^3; ns/atom-step',
           'relay': dict(native()), 'lift': dict(training()), 'ws': {}, 'pairs': {}, 'short_screen_240': {}, 'gates': {}}
out['protocol'] = {
    'gpu': 'RTX 4000 Ada, driver 595.99.02; same-process ABBA then BAAB, graph MD with actual displacements',
    'oxide': '320000 atoms, initial 600 K, dt 1 fs, 200 warmup + 1500 timed per leg; train_2x for replay.sh models',
    'water': '331776 atoms, initial 300 K, dt 0.5 fs, 100 warmup + 640 timed per leg; compactP from water/reproduce.sh',
    'score': 'valid 30 frames, teacher-test 60. ws_valid and ws_test from all deployed frames; E/S from native trainer.',
    'relay': 'FP32; bulk timings are unpaired screens with XYZ momenta, not paired LOUPT_WS results. Deep water fits use 0.03 close weight.',
}
out['sources'] = (root/'relay.sha256').read_text().splitlines()
out['engines'] = {name: sha(root/name) for name in ('paired', 'series', 'gradient.v2', 'conserve.v2')}
data_dir = Path('/mnt/homes/zwingel/loupt_screen/data')
out['splits'] = {f'{system}/{split}.xyz': sha(data_dir/system/(split+'.xyz'))
                 for system, train in [('sto', ['train', 'train_2x', 'train_melt']), ('water', ['train_aug', 'close_test'])]
                 for split in [*train, 'valid', 'teacher-test']}
with (data_dir/'sto/teacher-test.xyz').open() as f:
    ids = [row.split(' trajectory_id=', 1)[1].split(' ', 1)[0] for row in f if row.startswith('Lattice=')]
assert len(ids) == 60
out['heldout_by_trajectory'] = {}
for path in sorted(root.glob('*/results.json')):
    data = json.loads(path.read_text())
    folder = path.parent
    row = next(iter(data.values()))
    if 'ns' in row:
        log = (folder/'pair.log').read_text().splitlines()
        out['pairs'][folder.name] = paired([json.loads(r.split(' ', 1)[1]) for r in log if r.startswith('RESULT_WS_MD ')])
    elif 'whole_md_ns' in row:
        out['short_screen_240'][folder.name] = {k: r['whole_md_ns'] for k, r in data.items()}
    elif 'nve' in row:
        for record in data.values():
            assert record['nve']['steps']*record['nve']['dt'] == 10000
            record['attractive_contacts'] = [
                label for label in ('Sr-O', 'Ti-O')
                if min(record[label]['ws_repulsion_eV_A'], record[label]['trainer_repulsion_eV_A']) <= 0
            ]
        out['gates'].update(data)
    else:
        out['ws'][folder.name] = data
        if 'ws_test' in row:
            for name, run in data.items():
                out['heldout_by_trajectory'][name] = trajectory_errors(folder, name, ids, run['ws_test']['rmse'])
for path in sorted(root.glob('water*/md.json')):
    out['pairs'][path.parent.name] = paired(json.loads(path.read_text()))
for key, folder in [('lift', root), ('relay', relay)]:
    out[key+'_audit'] = {str(p.relative_to(folder)): [r for r in p.read_text().splitlines() if 'SUMMARY:' in r or r.startswith(('FD ', 'parameter gradients:'))]
                          for pattern in ('san*/*check.log', 'audit*/*.log', '*.memcheck', '*.racecheck') for p in sorted(folder.glob(pattern))}
print(json.dumps(out, indent=2, allow_nan=False))
