"""Transfer an oxide B2-V anchor to a nested radial space or a smaller inference graph."""
import argparse
from pathlib import Path


def lift(source, output, basis, half, no_tail, quad, fuse, rc1):
    lines = source.read_text().splitlines()
    sl = next(i for i, x in enumerate(lines) if x.startswith('slots '))
    count = int(lines[sl].split()[1])
    params = next(i for i, x in enumerate(lines) if x.startswith('params '))
    weights = lines[params+1:]
    opts = {k: v for row in lines[:sl] if row.startswith('opt ') for _, k, v in [row.split()]}
    if lines[0] != 'LOUPT1' or 'species 8 22 38' not in lines or any(
            opts.get(k) != v for k, v in {'layer2': '3', 'nb': '4', 'nbv': '2', 'basis_r2': '1', 'rad_rank': '0'}.items()):
        raise ValueError('Expected uncompressed SrTiO3 B2-V with four squared-distance profiles')
    slots = {}
    end = 0
    for row in lines[sl+1:sl+1+count]:
        key, start, nr, nc = row.split()
        nr, nc = int(nr), int(nc)
        if int(start) != end or key in slots:
            raise ValueError(f'Bad parameter layout: {row}')
        slots[key] = [weights[i:i+nc] for i in range(end, end+nr*nc, nc)]
        end += nr*nc
    if end != len(weights) or lines[params] != f'params {end}':
        raise ValueError('Truncated checkpoint')
    updates = {}
    if rc1 is not None:
        # Keep the B2-V list a subset of layer one. Its support, the sender
        # radius and the pair tail stay fixed. Retrain the rescaled C1 basis.
        if not float(opts['rc2']) <= rc1 <= float(opts['rc1']):
            raise ValueError('Require rc2 <= new rc1 <= old rc1')
        updates['rc1'] = rc1
    if half:
        if opts['H2'] != '16':
            raise ValueError('Head pruning requires 16 hidden units')
        # Shared neuron selection: use all species, no validation labels.
        score = [sum(float(u)**2 for u in group) for group in zip(*slots['u2'])]
        keep = sorted(sorted(range(16), key=score.__getitem__)[-8:])
        slots['W3'] = [slots['W3'][i] for i in keep]
        for k in ('alpha2', 'u2'):
            slots[k] = [[row[i] for i in keep] for row in slots[k]]
        updates['H2'] = 8
    if no_tail:
        del slots['Wt']
        updates['tail_rc'] = 0
    if fuse:
        # Keep the capacity but restrict support to the second neighbor pass.
        # Zero the now-incompatible Chebyshev coefficients before retraining.
        updates['tail_rc'] = opts['rc2']
        slots['Wt'] = [['0'] * len(row) for row in slots['Wt']]
    if quad:
        # The quadrupole is appended after the directional columns. Starting
        # at zero preserves the anchor's PES, including stresses, at step 0.
        if opts.get('l0_quad', '0') != '0' or opts['l0_dir'] != '1':
            raise ValueError('Expected dipole-only sender')
        slots['Wl0'] = [row + ['0'] * (3 * int(opts['l0'])) for row in slots['Wl0']]
        updates['l0_quad'] = 1
    if basis > 4:
        # C1 stays rank four. Per pair the first four polynomial modes are
        # identical at transfer. The production engine folds Wr into its LUT.
        updates.update(nb=basis, rad_rank=4)
        wr = [[str(int(j == i % 4)) for j in range(basis)] for i in range(len(slots['C1_0']))]
        names = list(slots)
        slots['Wr'] = wr
        names.insert(names.index('Wp_1'), 'Wr')
        slots = {k: slots[k] for k in names}
    head = []
    for row in lines[:sl]:
        key = row.removeprefix('opt ').split()[0]
        if key in updates:
            row = row.rsplit(' ', 1)[0] + ' ' + str(updates[key])
        if quad and 'l0_quad' not in opts and row.startswith('opt l0_dir '):
            head.append('opt l0_quad 1')
        if basis > 4 and row.startswith('opt rc '):
            head.append('radrank 4')
        head.append(row)
    head.append(f'slots {len(slots)}')
    body = []
    for k, w in slots.items():
        head.append(f'{k} {len(body)} {len(w)} {len(w[0])}')
        body.extend(x for row in w for x in row)
    head.extend(lines[sl+1+count:params])
    output.write_text('\n'.join(head + [f'params {len(body)}'] + body) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--basis', type=int, choices=range(4, 13), default=4)
    ap.add_argument('--half', action='store_true')
    ap.add_argument('--quad', action='store_true')
    ap.add_argument('--rc1', type=float)
    tail = ap.add_mutually_exclusive_group()
    tail.add_argument('--no-tail', action='store_true')
    tail.add_argument('--fuse', action='store_true')
    lift(**vars(ap.parse_args()))
