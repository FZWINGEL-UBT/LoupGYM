"""Reduce the retained leeloo experiment logs to JSON, without touching a GPU.

From /mnt/homes/zwingel/pareto_dec17/sto: python3 -B receipt.py > receipt.json
Every new checkpoint is <name>/<name>.loupt, with exact invocation in <name>/flags.
Speed screens are single short probes, not the paired sustained comparisons.
"""
import csv
import json
from pathlib import Path
import statistics
from measure import parity
from physics import probe


def result(path, prefix):
    for row in path.read_text().splitlines():
        if row.startswith(prefix+' '):
            yield json.loads(row.split(' ', 1)[1])


def clocks(path):
    with path.open() as f:
        rows = list(csv.reader(f))[1:]
    active = [r for r in rows if int(r[1].split()[0]) >= 90]
    return dict(sm_mhz=statistics.median(float(x[3].split()[0]) for x in active),
                watts=statistics.median(float(x[4].split()[0]) for x in active)) if active else {}


report = dict(nfs=str(Path.cwd()), host='leeloo', gpu='RTX 4000 Ada', driver='595.99.02',
              source='LoupMD-fasttiers 4f467a64902abefd2fe9e70c0331d79db944f2e1 + snapshot hashes in build.sha256',
              units='meV/Angstrom, meV/atom, meV/Angstrom^3; ns/atom-step; force_max_ref_eV in eV/Angstrom',
              train={}, speed_screen_240={}, pairs={})
for log in sorted(Path('.').glob('*/train.log')):
    r, = result(log, 'RESULT')
    path = log.parent
    report['train'][path.name] = {k: r[k] for k in ('params','valid_F','valid_E','valid_S','train_s')}
    report['train'][path.name]['sha256'] = (path/'hashes').read_text().splitlines()[-1].split()[0]

for path in sorted(Path('.').glob('*/results.json')):
    folder = path.parent
    data = json.loads(path.read_text())
    sample = next(iter(data.values()))
    if 'ns' in sample:
        rows = list(result(folder/'pair.log', 'RESULT_WS_MD'))
        for name, summary in data.items():
            summary['abba_baab_means'] = [statistics.mean(summary['ns'][k:k+2]) for k in (0, 2)]
        report['pairs'][folder.name] = dict(data=data, order=[r['name'] for r in rows],
                                           initial_clients=len((folder/'initial_clients.csv').read_text().splitlines())-1,
                                           clocks=clocks(folder/'gpu.csv'), steps=rows[0]['steps'], N=rows[0]['N'],
                                           temperatures=[r['T_end'] for r in rows])
    elif 'whole_md_ns' in sample:
        report['speed_screen_240'].update({k: r['whole_md_ns'] for k, r in data.items()})
    else:
        if 'nve' in sample:
            for name, row in data.items():
                for label in ('Sr-O', 'Ti-O'):
                    row[label] = parity(folder/f'{name}_{label}.bin', folder/f'{label}.xyz')
        report[folder.name] = data
report['fp64'] = {}
for path in sorted(Path('.').glob('fd*/*_gradcheck.log')):
    key = path.name[:-len('_gradcheck.log')]
    report['fp64'][key] = dict(
        max_trained_force_fd_eV_A=probe(path.with_name(key+'_valid.bin')),
        shape_checks=[x for x in path.read_text().splitlines() if x.startswith(
            ('forces:', 'rotation:', 'virial:', 'parameter gradients:', 'GRADCHECK'))])
report['sanitizer'] = {}
for path in sorted(Path('.').glob('san*/*check.log')):
    report['sanitizer'][str(path)] = [x for x in path.read_text().splitlines() if 'SUMMARY' in x]
report['inputs'] = (Path('c16f_e384_s1')/'hashes').read_text().splitlines()[:4]
report['engine'] = Path('build.sha256').read_text().splitlines()[-1]
report['initial_screen_engine'] = Path('initial/build.sha256').read_text().splitlines()[-1]
report['fd_engine'] = Path('fd.sha256').read_text().strip()
report['anchors_sha256'] = Path('anchors/hashes').read_text().splitlines()[4:]
print(json.dumps(report, indent=2, allow_nan=False))
