"""Collect validation, deployed evaluations and ordered whole-step measurements as JSON."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
import statistics
import sys

from gate import frames


root = Path('/mnt/homes/zwingel/loupt_screen')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def splits():
    result = {}
    seen = set()
    for key in ('train_aug', 'valid', 'teacher-test', 'close_test'):
        p = root/'data/water'/f'{key}.xyz'
        geometries = set()
        regimes = Counter()
        for _, header, rows in frames(p):
            lattice = re.search('Lattice="([^"]+)"', header)[1]
            geom = sha256(lattice.encode())
            for row in rows:
                geom.update((' '.join(row.split()[:4])+'\n').encode())
            geometries.add(geom.digest())
            regimes[re.search(r'regime=(\S+)', header)[1]] += 1
        assert not seen.intersection(geometries), f'exact geometry overlap: {key}'
        seen.update(geometries)
        result[key] = dict(sha256=digest(p), regimes=regimes)
    return result


def md(folder):
    rows = json.loads((folder/'md.json').read_text())
    fields = ['name', 'N', 'steps', 'dt', 'graph', 'whole_md_ns', 'force_skin_ns', 'n_outer',
              'n_l2', 'n_inner', 'T_end', 'dE_mev_pa', 'step0_rms_mev']
    times = [{k: row[k] for k in fields} for row in rows]
    gpu = [line.split(',') for line in (folder/'gpu.csv').read_text().splitlines()]
    stats = {}
    for i, k in enumerate(('sm_MHz', 'power_W', 'util_pct', 'free_MiB'), 1):
        values = [float(s[i]) for s in gpu]
        stats[k] = [min(values), statistics.median(values), max(values)]
    return dict(order=times, telemetry_min_median_max=stats)


def main():
    results = {'host': socket.gethostname().split('.')[0], 'nfs': str(Path.cwd()),
               'source': 'NFS src_fmr3/loupt; source tree commit unknown, checksums below',
               'training': 'native FP32 blocked SOAP + cautious Adam, q16=0; replay with reproduce.sh',
               'selection': 'compactP locked on validation; test and close reserved for compactP vs s32w12w. compactV and leanV are later validation-only trials.',
               'precision': 'LOUPT_WS DG2 DM1, FP32 reference. Stress is native FP32 only.',
               'md_protocol': '300 K initial velocities, 0.5 fs, 100 warmup, graph on, validation frame 0, NVE endpoint shifts',
               'caveats': ['Shared device; only forward/reverse compare the accuracy pair in both orders.',
                           'One continuation seed per stage; no independent seed uncertainty estimate.',
                           'Close contact clearance requires independent accuracy and stability qualification.',
                           'grad_compactP is the random-initialization diagnostic, grad_trained is the checkpoint-specific test.',
                           'No melt, NPT or long-term stability clearance.'],
               'units': {'F': 'meV/A component', 'E': 'meV/atom', 'S': 'meV/A^3', 'whole_md_ns': 'ns/atom-step'},
               'splits': splits(), 'checksums': {}, 'native': [], 'deployed': [], 'md': {}}
    for name in ('forward', 'reverse'):
        log = Path(name+'.log')
        if not log.exists():
            log = Path('md-'+name+'.log')
        lines = log.read_text().splitlines()
        samples = [s for s in lines if re.match(r'^\\d+, \\d+, \\d+, [\\d.]+, [\\d.]+, NVIDIA', s)]
        results.setdefault('before_timing', {})[name] = {
            'util_freeMiB_clockMHz_powerW_driver_gpu': samples,
            'compute_processes_over_three_probes': sum(bool(re.match(r'^\\d+, .*, \\d+ MiB$', s)) for s in lines)}
    for line in Path('inputs.sha256').read_text().splitlines()+Path('obj/source.sha256').read_text().splitlines():
        sha, file = line.split()
        results['checksums'][file] = sha
    for folder in map(Path, sys.argv[1:]):
        if folder.name.startswith(('grad_', 'fd_', 'memcheck_', 'racecheck_')):
            lines = (folder/'run.log').read_text().splitlines()
            picked = [s for s in lines if s.startswith(('FD ', 'rotation:', 'forces:', 'virial:',
                                                        'parameter gradients:', 'GRADCHECK ')) or 'SUMMARY:' in s]
            if not picked:
                raise ValueError(f'No physics result: {folder}')
            results.setdefault('physics', {})[folder.name] = picked
        elif (folder/'run.log').exists():
            row, = [line for line in (folder/'run.log').read_text().splitlines() if line.startswith('RESULT ')]
            info = json.loads(row[7:])
            if not folder.name.endswith('.eval'):
                path = folder/(folder.name+'.loupt')
                results['checksums'][str(path)] = digest(path)
                info['command'] = (folder/'command').read_text().strip()
                inputs = (folder/'input.sha256').read_text().splitlines()
                info['initial_sha256'] = inputs[-1].split()[0]
            results['native'].append(info)
        elif (folder/'metrics.jsonl').exists():
            results['deployed'].extend(map(json.loads, (folder/'metrics.jsonl').read_text().splitlines()))
        else:
            results['md'][folder.name] = md(folder)
    delta = {}
    for order in ('forward', 'reverse'):
        rows = results['md'][order]['order']
        assert [x['name'] for x in rows] == (['s32w12w', 'compactP', 'compactP', 's32w12w']
                                            if order == 'forward' else ['compactP', 's32w12w', 's32w12w', 'compactP'])
        delta[order] = {m: statistics.mean(x['whole_md_ns'] for x in rows if x['name'] == m)
                        for m in ('s32w12w', 'compactP')}
    delta['pooled'] = {m: statistics.mean(z[m] for z in delta.values()) for m in ('s32w12w', 'compactP')}
    for row in delta.values():
        row['relative_time'] = row['compactP']/row['s32w12w']
    results['mean_ns_per_atom_step'] = delta
    if Path('extra_compactD/metrics.jsonl').is_file():
        record = Path('compactD/run.log').read_text().splitlines()
        metric, = [json.loads(s[7:]) for s in record if s.startswith('RESULT ')]
        results['supplemental_validation_only'] = {
            'audit': json.loads(Path('dagger.json').read_text()),
            'labels': '540 frozen frames plus 250 committee mean E/F pseudo-labels from the shared archive',
            'model_sha256': digest(Path('compactD/compactD.loupt')),
            'command': Path('compactD/command').read_text().strip(),
            'native': metric,
            'deployed': [json.loads((Path('extra_'+m)/'metrics.jsonl').read_text())
                         for m in ('compactD', 'compactP', 'compactV')]}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
