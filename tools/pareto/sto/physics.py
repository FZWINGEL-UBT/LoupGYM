"""Check trained energies against forces and the native shape's gradients in FP64."""
import argparse
import math
import os
import socket
import struct
import subprocess
import time
from pathlib import Path

from measure import checkpoint, gpu, DATA, ROOT

F64 = Path.cwd()/'trained_fd'
H = 1e-5
AXES = [(i*53 % 320, i % 3) for i in range(12)]


def displace(target):
    with (DATA/'valid.xyz').open() as f:
        frame = [f.readline() for _ in range(322)]
    assert int(frame[0]) == 320
    with target.open('w') as f:
        f.writelines(frame)
        for atom, axis in AXES:
            index = atom + 2
            original = frame[index]
            for sign in (-1, 1):
                row = original.split()
                row[axis+1] = str(float(row[axis+1])+H*sign)
                frame[index] = ' '.join(row)+'\n'
                f.writelines(frame)
            frame[index] = original


def probe(binary):
    # The native --dump-pred layout stores all frame energies, then force components.
    data = binary.read_bytes()
    nf, na = struct.unpack_from('=ii', data)
    assert nf == 1+2*len(AXES) and na == nf*320
    start = 8+nf*4
    e = struct.unpack_from(f'={nf}d', data, start+nf*8)
    forces = struct.unpack_from('=960d', data, start+(nf*2+na*3)*8)
    delta = [abs((e[2*i+1]-e[2*i+2])/(2*H) - forces[atom*3+axis])
             for i, (atom, axis) in enumerate(AXES)]
    if not all(map(math.isfinite, delta)):
        raise ValueError('Non-finite FD result')
    return max(delta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('names', nargs='+')
    args = p.parse_args()
    out = args.out.resolve()
    if socket.gethostname().split('.')[0] not in ('leeloo', 'leto') or not str(out).startswith('/mnt/homes/zwingel/'):
        p.error('leeloo or leto NFS directory required')
    out.mkdir()
    os.environ.update(TMPDIR=str(out), LD_LIBRARY_PATH=str(ROOT/'lib'), CUDA_CACHE_PATH=str(out/'cuda-cache'))
    for i in range(3):
        if not gpu():
            raise SystemExit(75)
        time.sleep(0.6)
    probe_file = out/'displaced.xyz'
    displace(probe_file)
    with (out/'hashes').open('w') as f:
        subprocess.run(['sha256sum', F64, probe_file, *map(checkpoint, args.names)], stdout=f, check=True)
    for name in args.names:
        flags = [F64, '--name', name, '--load', checkpoint(name), '--q16', '0', '--out', out]
        with (out/(name+'.log')).open('w') as f:
            subprocess.run([*flags, '--train', DATA/'train.xyz', '--valid', probe_file, '--epochs', '0',
                            '--dump-pred', out/name], stdout=f, stderr=subprocess.STDOUT, check=True)
        err = probe(out/(name+'_valid.bin'))
        print(name, 'trained max force FD error (eV/A):', err, flush=True)
        if err > 1e-6:
            raise ValueError('Trained FD mismatch')
        # The built-in --gradcheck uses the checkpoint's shape but perturbed random parameters.
        log = out/(name+'_gradcheck.log')
        with log.open('w') as f:
            subprocess.run([*flags, '--train', DATA/'valid.xyz', '--gradcheck', '--gc-h', '1e-6',
                            '--gc-w', '1,1,1,0,0'], stdout=f, stderr=subprocess.STDOUT, check=True)
        for row in log.read_text().splitlines():
            if row.startswith(('rotation:', 'forces:', 'virial:', 'parameter gradients:', 'GRADCHECK')):
                print(row)


if __name__ == '__main__':
    main()
