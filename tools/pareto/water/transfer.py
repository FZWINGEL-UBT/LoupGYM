"""Transfer LOUPT1 water weights into smaller B2-R shells, heads, or directed radial banks."""
import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as cheb


# Match eval_rad_bank and tail_basis in src/train/loupt/loupt.cu. Fit both
# value and derivative on a fixed grid: no labels or validation distances.
def bank(r, rc, n, tail):
    t = np.minimum(r / rc, 1.)
    if tail:
        x, dx = 2*t-1, 2/rc
        env, slope = (1-t*t)**3, -6*t*(1-t*t)**2/rc
    else:
        x, dx = 6*t/(1+2*t)-1, 6/(rc*(1+2*t)**2)
        env, slope = 1-21*t**5+35*t**6-15*t**7, -105*t**4*(1-t)**2/rc
    v = cheb.chebvander(x, n-1)
    grad = v[:, :-1] @ cheb.chebder(np.eye(n))
    return np.vstack((v*env[:, None], v*slope[:, None]+grad*(env*dx)[:, None]))


def project(rc, new_rc, n, new_n, tail=False):
    if rc == new_rc and n <= new_n:
        return np.eye(new_n, n)
    r = np.linspace(.35, max(rc, new_rc), 1024)
    return np.linalg.lstsq(bank(r, new_rc, new_n, tail), bank(r, rc, n, tail), rcond=None)[0]


def transfer(src, dest, inner, outer, half, lean):
    lines = src.read_text().splitlines()
    sl = next(i for i, row in enumerate(lines) if row.startswith('slots '))
    start = next(i for i, row in enumerate(lines) if row.startswith('params '))
    opts = {k: v for row in lines if row.startswith('opt ') for _, k, v in [row.split()]}
    for key in ('basis_r2', 'ron', 'ron2', 'l0', 'rc_ang'):
        assert float(opts[key]) == 0
    assert float(opts['warp']) == 2 and 'species 1 8' in lines
    rc1, rc2 = float(opts['rc1']), float(opts['rc2'])
    assert rc2 == float(opts['tail_rc']) == float(opts['rc'])
    rc1_new, rc2_new = inner or rc1, outer or rc2
    new = {'rc1': rc1_new, 'rc2': rc2_new, 'rc': rc2_new, 'tail_rc': rc2_new}
    slots = {}
    count = int(lines[sl].split()[1])
    params = np.array(lines[start+1:], float)
    for row in lines[sl+1:sl+1+count]:
        name, off, nr, nc = row.split()
        off, nr, nc = int(off), int(nr), int(nc)
        slots[name] = params[off:off+nr*nc].reshape(nr, nc)
    assert sum(m.size for m in slots.values()) == len(params)
    if half:
        assert slots['u2'].shape == (2, 32)
        keep = np.sort(np.argsort(np.linalg.norm(slots['u2'], axis=0))[-16:])
        slots['W3'] = slots['W3'][keep]
        for name in ('alpha2', 'u2'):
            slots[name] = slots[name][:, keep]
        new['H2'] = 16
    if lean:
        assert opts['rad_rank'] == '0' and opts['nb'] == '4' and opts['b2r_sp'] == '1'
        assert opts['H2'] == '0' and opts['Cq'] == '0'
        new.update(nb=12, rad_rank=4, b2r_sp=2, nb2=12)
        slots['Wr'] = np.tile(np.eye(4, 12), (4, 1))
        order = list(slots)[:-1]
        order.insert(order.index('C1_2')+1, 'Wr')
        slots = {k: slots[k] for k in order}
    if rc1_new != rc1:
        w = slots['Wr']
        slots['Wr'] = w @ project(rc1, rc1_new, w.shape[1], w.shape[1]).T
    if rc2_new != rc2 or lean:
        n = int(opts['nb2'])
        m = project(rc2, rc2_new, n, new.get('nb2', n))
        for key in ('Wss', 'Wsd', 'Wdd1', 'Wdd2', 'Wsq', 'Wqq1', 'Wqq2', 'Wdq1', 'Wdq2'):
            if key not in slots:
                continue
            cols = slots[key].shape[1]
            w = slots[key].reshape(-1, n, cols)
            if lean:
                w = w[[0, 1, 1, 2]]
            slots[key] = (m @ w).reshape(-1, cols)
        k = slots['Wt'].shape[1]
        slots['Wt'] = slots['Wt'] @ project(rc2, rc2_new, k, k, True).T
    head = []
    for row in lines[:sl+1]:
        key = row.removeprefix('opt ').split()[0]
        if key in new:
            row = row.rsplit(' ', 1)[0] + ' ' + str(new[key])
        if lean and row.startswith('opt rc '):
            head.append('radrank 4')
        head.append(row)
    head[-1] = f'slots {len(slots)}'
    values = []
    for name, w in slots.items():
        head.append(f'{name} {len(values)} {w.shape[0]} {w.shape[1]}')
        values.extend(map(str, w.ravel().tolist()))
    head.extend(lines[sl+1+count:start])
    dest.write_text('\n'.join(head+[f'params {len(values)}']+values)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--inner', type=float)
    parser.add_argument('--outer', type=float)
    parser.add_argument('--half', action='store_true')
    parser.add_argument('--lean', action='store_true')
    transfer(**vars(parser.parse_args()))
