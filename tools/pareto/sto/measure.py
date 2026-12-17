"""Use a fresh output directory name per call, with paired in the working directory.

Example: python3 measure.py pair speed s22n36 d1t_e480_s1
Valid/test evaluate the trainer and WS separately. Reserve test for frozen finalists.
Gate reports 0.8 Å compression parity and 10 ps NVE; frame labels are not used
on compressed cells. The 320k timing trajectory starts from validation frame 0.
The s14n12 control is the archived s14n12_r2_2L_l2_full_dir_35_33_r040_h216_cv1_tl
checkpoint copied to s14n12.loupt. See the retained receipt for hashes.
"""
import argparse
import array
import json
import math
import os
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import time

ROOT = Path('/mnt/homes/zwingel/loupt_screen')
DATA = ROOT / 'data/sto'


def checkpoint(name):
    if name == 's22n36':
        return ROOT / 'verify_ckpts/s22n36.loupt'
    if name in ('s20n40', 's22n42'):
        ck, = (ROOT / 'out').glob(name + '_*/*.loupt')
        return ck
    if name == 's14n12':
        return Path('s14n12.loupt')
    return Path(name) / (name + '.loupt')


def gpu():
    line = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw',
                                    '--format=csv,noheader,nounits'], text=True)
    used, free, clk, watts = map(float, line.split(','))
    print('GPU:', used, free, clk, watts, flush=True)
    return used < 90 and free >= 10000


def cells(out):
    with (DATA / 'valid.xyz').open() as f:
        n = int(f.readline())
        header = f.readline()
        rows = [f.readline().split() for _ in range(n)]
    # Compress one Sr-O or Ti-O pair along its bond at fixed lattice; no label comparison.
    for i, symbol in enumerate(['Sr', 'Ti']):
        assert rows[i][0] == symbol and rows[2][0] == 'O'
        pos = [list(map(float, r[1:4])) for r in rows]
        d = math.dist(pos[i], pos[2])
        pos[2] = [a + 0.8 * (b-a) / d for a, b in zip(pos[i], pos[2])]
        target = out / (symbol + '-O.xyz')
        with target.open('w') as f:
            print(n, file=f)
            f.write(header)
            for r, p in zip(rows, pos):
                print(r[0], *p, *r[4:], file=f)
        yield target


def parity(path, cell):
    values = array.array('d', path.read_bytes())
    n = (len(values)-2) // 6
    assert n == 320 and all(map(math.isfinite, values))
    ref = values[2+3*n:]
    err = [1000*(x-y) for x, y in zip(values[2:], ref)]
    result = dict(force_rms=math.sqrt(statistics.mean(x*x for x in err)),
                  force_signed=statistics.mean(x if y >= 0 else -x for x, y in zip(err, ref)),
                  force_max=max(map(abs, err)), force_max_ref_eV=max(map(abs, ref)),
                  energy_per_atom=1000*(values[0]-values[1])/n)
    if cell.stem in ('Sr-O', 'Ti-O'):
        i = 0 if cell.stem == 'Sr-O' else 1
        xyz = [list(map(float, s.split()[1:4])) for s in cell.read_text().splitlines()[2:5]]
        distance = math.dist(xyz[i], xyz[2])
        result['distance_A'] = distance
        for key, forces in [('ws', values[2:]), ('trainer', ref)]:
            # Positive for repulsion; half the force difference along the bond.
            result[key+'_repulsion_eV_A'] = sum((forces[6+k]-forces[3*i+k])*(xyz[2][k]-xyz[i][k])
                                                 for k in range(3)) / (2*distance)
    return result


def evaluate_ws(out, name, split, opts, dg, run):
    # Load teacher forces from the trainer's native prediction dump. Unit is
    # eV/A in both native formats. The WS reference is the q16-folded trainer.
    data = (out/(name+'_'+split+'.bin')).read_bytes()
    nf, na = struct.unpack_from('=ii', data)
    assert nf == (60 if split == 'test' else 30) and na == nf*320
    truth = memoryview(data)[8+20*nf:].cast('d')
    prefix = out/(name+'_'+split+'_')
    source = DATA/('teacher-test.xyz' if split == 'test' else 'valid.xyz')
    with source.open() as f:
        for i in range(nf):
            xyz = Path(str(prefix)+str(i)+'.xyz')
            lines = [f.readline() for _ in range(322)]
            assert int(lines[0]) == 320
            xyz.write_text(''.join(lines))
    run(name+'_'+split+'_ws', ['--frames', prefix, str(nf), *opts, '--bench', '1,1,1',
                                '--bench-steps', '0', '--q16', '0'], LOUPT_WS_DG=dg)
    sq = absolute = signed = deviation = 0.
    for i in range(nf):
        base = str(prefix)+str(i)
        values = array.array('d', Path(base+'.bin').read_bytes())
        assert len(values) == 1922 and all(map(math.isfinite, values))
        for j in range(960):
            pred = values[2+j]
            ref = values[962+j]
            err = pred-truth[i*960+j]
            sq += err*err
            absolute += abs(err)
            signed += pred-ref if ref >= 0 else ref-pred
            deviation += (pred-ref)**2
        Path(base+'.xyz').unlink()
    return dict(rmse=1000*math.sqrt(sq/(3*na)), mae=1000*absolute/(3*na),
                trainer_rms=1000*math.sqrt(deviation/(3*na)), trainer_signed=1000*signed/(3*na))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['screen', 'pair', 'gate', 'valid', 'test'])
    p.add_argument('out', type=Path)
    p.add_argument('names', nargs='+')
    args = p.parse_args()
    out = args.out.resolve()
    if socket.gethostname().split('.')[0] not in ('leeloo', 'leto') or not str(out).startswith('/mnt/homes/zwingel/'):
        p.error('leeloo or leto NFS directory required')
    if args.mode == 'pair' and len(args.names) != 2:
        p.error('pair requires exactly two names')
    out.mkdir()
    os.environ.update(TMPDIR=str(out), LD_LIBRARY_PATH=str(ROOT/'lib'), LOUPT_WS='1', LOUPT_WS_DM='1',
                      LOUPT_WS_LITE='1', LOUPT_WS_MD='1', LOUPT_WS_MD_DT='1', LOUPT_WS_MD_TEMP='600',
                      LOUPT_WS_MD_GRAPH='1', LOUPT_WS_MD_PART='1', CUDA_CACHE_PATH=str(out/'cuda-cache'))
    for i in range(3):
        if not gpu():
            raise SystemExit(75)
        time.sleep(0.6)
    telemetry = out / 'gpu.csv'
    fields = 'timestamp,utilization.gpu,memory.free,clocks.sm,power.draw'
    procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv'], text=True)
    (out / 'initial_clients.csv').write_text(procs)
    report = {}
    def run(label, flags, **env):
        log = out / (label + '.log')
        cache = out / (label + '.cache')
        cache.mkdir()
        with log.open('w') as f:
            print(json.dumps([flags, env], default=str), file=f, flush=True)
            subprocess.run(['./paired', *flags], env=dict(os.environ, LOUP_CACHE_DIR=str(cache), **env),
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        return [json.loads(row.split(' ', 1)[1]) for row in log.read_text().splitlines()
                if row.startswith(('RESULT_WS_MD ', 'RESULT '))]

    files = [Path('paired'), DATA/'train.xyz', DATA/'valid.xyz', DATA/'teacher-test.xyz']
    pair = ['--pair']
    for name in args.names:
        ck = checkpoint(name)
        files.append(ck)
        dg = next(x.split()[1] for x in ck.read_text().splitlines() if x.startswith('lmax '))
        pair.extend([name, ck, dg])
    with (out / 'hashes').open('w') as f:
        subprocess.run(['sha256sum', *files], stdout=f, check=True)
    common = ['--bench-steps', '0', '--q16', '0']
    valid = DATA/'valid.xyz'
    md = ['--train', valid, '--bench', '10,10,10', *common]
    with telemetry.open('w') as f:
        monitor = subprocess.Popen(['nvidia-smi', '--query-gpu='+fields, '--format=csv', '-lms', '500'], stdout=f)
        try:
            if args.mode == 'pair':
                rows = run('pair', pair+md, LOUPT_WS_MD_STEPS='1500', LOUPT_WS_MD_WARM='200')
                a, b = args.names
                assert [r['name'] for r in rows] == [a,b,b,a,b,a,a,b]
                for name in args.names:
                    times = [r['whole_md_ns'] for r in rows if r['name'] == name]
                    report[name] = dict(ns=times, mean=statistics.mean(times))
            else:
                contacts = list(cells(out)) if args.mode == 'gate' else []
                for name, ck, dg in zip(pair[1::3], pair[2::3], pair[3::3]):
                    opts = ['--name', name, '--load', ck]
                    if args.mode in ('valid', 'test'):
                        flags = ['--train', DATA/'train.xyz', '--valid', valid, '--epochs', '0',
                                 '--dump-pred', out/name, '--out', out, '--q16', '0']
                        if args.mode == 'test':
                            flags.extend(['--test', DATA/'teacher-test.xyz'])
                        report[name], = run(name, opts+flags)
                        report[name]['ws_'+args.mode] = evaluate_ws(out, name, args.mode, opts, dg, run)
                    elif args.mode == 'screen':
                        report[name], = run(name, opts+md, LOUPT_WS_DG=dg, LOUPT_WS_MD_WARM='100', LOUPT_WS_MD_STEPS='240')
                    else:
                        report[name] = {}
                        for cell in [valid, *contacts]:
                            tag = name+'_'+cell.stem
                            dump = out/(tag+'.bin')
                            run(tag, opts+['--train', cell, '--bench', '1,1,1', *common], LOUPT_WS_DG=dg,
                                LOUPT_WS_DUMP_EF=str(dump))
                            report[name][cell.stem] = parity(dump, cell)
                        report[name]['nve'], = run(name, opts+['--train', valid, '--bench', '2,2,2', *common],
                                                 LOUPT_WS_DG=dg, LOUPT_WS_MD_WARM='200', LOUPT_WS_MD_STEPS='10000')
                    print(name, report[name], flush=True)
        finally:
            monitor.terminate()
            monitor.wait()
    (out/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if args.mode == 'pair':
        print(report)


if __name__ == '__main__':
    main()
