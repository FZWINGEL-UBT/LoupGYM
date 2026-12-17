"""Native q1p1 checkpoint surgery. Expand only for the existing HMMA L1 ABI."""
from pathlib import Path
import argparse
import numpy as np


def convert(src, dst, mode, mix=0., delta=None):
    lines = src.read_text().splitlines()
    sl = next(i for i, row in enumerate(lines) if row.startswith('slots '))
    start = next(i for i, row in enumerate(lines) if row.startswith('params '))
    nslots = int(lines[sl].split()[1])
    opts = dict(row[4:].split() for row in lines if row.startswith('opt '))
    assert opts['Cv'] == opts['b2r_x'] == '1' and opts['Cq'] == '0'
    nonlinear = int(opts['H2']) > 0
    assert 'species 1 8' in lines
    values = np.asarray(lines[start+1:], float)
    slots = {}
    for row in lines[sl+1:sl+1+nslots]:
        name, off, nr, nc = row.split()
        off, nr, nc = int(off), int(nr), int(nc)
        slots[name] = values[off:off+nr*nc].reshape(nr, nc)
    assert sum(m.size for m in slots.values()) == len(values)
    changes = {}
    tail = lines[sl+1+nslots:start]
    # Nonlinear head ordering from k_b2r_features: phi, q*phi, p.E,
    # E.E, upper triangular phi*phi, off-diagonal q*phi.
    active = [0, 2, 4, 5, 6]
    if nonlinear:
        idx = next(i for i, row in enumerate(tail) if row.startswith('istd2 '))
        std = np.fromstring(tail[idx].split(' ', 1)[1], sep=' ')
    # Wpol: phi00, phi01, phi11, E.E, p.E, phi0, phi1. Cm=1 has only
    # the four active invariants. No force or SOAP updates on padded weights.
    keep = [0, 3, 4, 5]
    if mode == 'reduce':
        assert opts['Cm'] == '2'
        changes['Cm'] = 1
        slots['Wx'] = slots['Wx'][:1] + mix*slots['Wx'][1:]
        slots['bx'] = slots['bx'][:, :1] + mix*slots['bx'][:, 1:]
        slots['Wss'] = slots['Wss'][:, :1]
        if nonlinear:
            std = std[active]
            slots['W3'] = slots['W3'][:, list(range(32))+[32+i for i in active]]
        else:
            slots['Wpol'] = slots['Wpol'][keep]
            slots['bpol'] = slots['bpol'][:, keep]
    elif mode == 'pack':
        assert opts['Cm'] == '1'
        changes['Cm'] = 2
        slots['Wx'] = np.pad(slots['Wx'], ((0, 1), (0, 0)))
        for k in ('bx', 'Wss'):
            slots[k] = np.pad(slots[k], ((0, 0), (0, 1)))
        if nonlinear:
            s = np.ones(11)
            s[active] = std
            std = s
            w = np.zeros((int(opts['H2']), 43))
            w[:, list(range(32))+[32+i for i in active]] = slots['W3']
            slots['W3'] = w
        else:
            w, b = np.zeros((7, 32)), np.zeros((2, 7))
            w[keep] = slots['Wpol']
            b[:, keep] = slots['bpol']
            slots['Wpol'], slots['bpol'] = w, b
    elif mode == 'calibrate':
        shift, *dw = np.loadtxt(delta)
        slots['Wt'] += np.asarray(dw).reshape(3, 36)
        j = next(i for i, row in enumerate(lines) if row.startswith('e0 '))
        lines[j] = 'e0 ' + ' '.join(str(float(x)+shift) for x in lines[j].split()[1:])
    elif mode == 'widen':
        assert opts['nb'] == '4' and opts['rad_rank'] == '0' and opts['nb2'] == '8'
        assert opts['b2r_sp'] == '1' and opts['tail_k'] == '12'
        changes.update(nb=12, nb2=12, b2r_sp=2, rad_rank=4, tail_k=36)
        for key in ('Wss', 'Wsd', 'Wdd1', 'Wdd2'):
            n = slots[key].shape[1]
            x = slots[key].reshape(3, 8, n)[[0, 1, 1, 2]]
            slots[key] = np.pad(x, ((0, 0), (0, 4), (0, 0))).reshape(-1, n)
        slots['Wt'] = np.pad(slots['Wt'], ((0, 0), (0, 24)))
        slots['Wr'] = np.tile(np.eye(4, 12), (4, 1))
        keys = list(slots)[:-1]
        keys.insert(keys.index('C1_2')+1, 'Wr')
        slots = {k: slots[k] for k in keys}
    elif mode == 'gate':
        assert not int(opts.get('l1_eqgate', '0'))
        changes['l1_eqgate'] = 1
        rng = np.random.default_rng(42)
        keys = list(slots)
        at = keys.index('W3' if nonlinear else 'Wt')
        # Zero gates preserve the initial potential while leaving a nonzero
        # first derivative through four vector probes and the Q-v product.
        slots['Wev'] = rng.normal(0., .125, (4, 16))
        slots['Weq'] = rng.normal(0., .125, (2, 16))
        slots['Weqg'] = np.zeros((5, 32))
        slots['beqg'] = np.zeros((2, 5))
        keys[at:at] = ['Wev', 'Weq', 'Weqg', 'beqg']
        slots = {k: slots[k] for k in keys}
    elif mode == 'table':
        assert opts['nb'] == '4' and opts['rad_rank'] == '0' and opts['nb2'] == '12'
        changes.update(nb=12, rad_rank=4)
        wr = np.loadtxt(src.with_name('water_radial4_basis.txt')).reshape(4, 8)
        slots['Wr'] = np.tile(np.pad(wr, ((0, 0), (0, 4))), (4, 1))
        keys = list(slots)[:-1]
        keys.insert(keys.index('C1_2')+1, 'Wr')
        slots = {k: slots[k] for k in keys}
    head = []
    for row in lines[:sl]:
        key = row.removeprefix('opt ').split()[0]
        if key in changes:
            row = row.rsplit(' ', 1)[0] + ' ' + str(changes[key])
        if mode in ('table', 'widen') and row.startswith('opt rc '):
            head.append('radrank 4')
        if mode == 'gate' and row.startswith('species ') and 'l1_eqgate' not in opts:
            head.append('opt l1_eqgate 1')
        head.append(row)
    head.append(f'slots {len(slots)}')
    params = []
    for name, w in slots.items():
        head.append(f'{name} {len(params)} {w.shape[0]} {w.shape[1]}')
        params.extend(map(str, w.ravel().tolist()))
    if nonlinear:
        tail[idx] = 'istd2 ' + ' '.join(map(str, std))
    head.extend(tail)
    dst.write_text('\n'.join(head+[f'params {len(params)}']+params)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['table', 'reduce', 'pack', 'widen', 'gate', 'calibrate'])
    p.add_argument('--delta', type=Path)
    p.add_argument('src', type=Path)
    p.add_argument('dst', type=Path)
    p.add_argument('--mix', type=float, default=0.)
    convert(**vars(p.parse_args()))
