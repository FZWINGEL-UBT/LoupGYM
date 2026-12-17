"""Collect actual STO logs and force dumps from a staged experiment.sh run."""
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re
from statistics import mean

logs, sto = Path('logs'), Path('sto')
source = Path('/mnt/homes/zwingel/loupt_screen/data/sto')
contacts = Path('/mnt/homes/zwingel/pareto_dec17/relay/lift/gatesE')
small = Path('/mnt/homes/zwingel/loup-f-radial/v1/sto-40.xyz')


def digest(file):
    with file.open('rb') as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def kv(line):
    result = {}
    for key, raw in re.findall(r'([\w]+)=([^\s]+)', line):
        try:
            result[key] = int(raw) if raw.isdigit() else float(raw)
        except ValueError:
            result[key] = raw
    return result


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def sub(a, b):
    return [x-y for x, y in zip(a, b)]


def contact(path, pair):
    # Unlabelled compression: the source frame's original forces are stale.
    # Do NOT compare these to the teacher, only deployment vs FP64 and sign.
    xyz = (contacts / (pair+'.xyz')).read_text().splitlines()[2:]
    names = [s.split()[0] for s in xyz]
    i, j = (names.index(s) for s in pair.split('-'))
    x = [[float(v) for v in s.split()[1:4]] for s in xyz]
    dx = sub(x[j], x[i]);r = sqrt(dot(dx, dx))
    assert abs(r-.8) < 1e-8
    f = [[float(v) for v in s.split()[3:9]] for s in path.read_text().splitlines()]
    assert len(f) == len(x)
    err = [1000*a for v in f for a in sub(v[:3], v[3:])]
    margins = [dot(dx, sub(f[j][k:k+3],f[i][k:k+3]))/(2*r) for k in (0,3)]
    return dict(r_A=r, signed_pair_eV_A_fp32_fp64=margins, rms_meV_A=sqrt(dot(err,err)/len(err)),
                max_meV_A=max(map(abs,err)), sha256=digest(path))


def observation(log):
    text = log.read_text().splitlines()
    run = next(l[4:].rstrip() for l in text if l.startswith('run '))
    guard = [l.split(', ') for l in text if re.match(r'^\d+, \d+,', l)]
    assert len(guard)==3 and max(int(x[0]) for x in guard)<90
    result = dict(command=run, sha256=digest(log), guard_percent=[int(x[0]) for x in guard],
                  min_free_MiB=min(int(x[1]) for x in guard))
    if log.suffix=='.fit':
        rows = [kv(l) for l in text if l.startswith('epoch=')]
        cfg = kv(next(l for l in text if l.startswith('shell system=')))
        assert rows[-1]['epoch']==cfg['epochs']
        best = min(rows,key=lambda r:r['F'])
        model = sto/(log.stem+'.shl')
        assert digest(model)==(logs/(log.stem+'.sha')).read_text().split()[0]
        result.update(model_sha256=digest(model), best=best, final=rows[-1],
                      curve={r['epoch']:r['F'] for r in rows})
    if log.suffix in ('.check','.test'):
        result.update({k:v for l in text if l.startswith(('FD_abs','gradcheck','fp32_vs_fp64','/mnt/')) for k,v in kv(l).items()})
    if log.suffix in ('.memcheck','.racecheck'):
        result['summary']=next(l for l in text if 'SUMMARY:' in l)
    if log.suffix=='.images':
        rows=[kv(l) for l in text if l.startswith('moving_parity')]
        result['maxima']={k:max(row[k] for row in rows) for k in ('maxF','dE_atom','dW_atom')}
        result['frames']=len(rows)
    if log.suffix in ('.Ti-O','.Sr-O'):
        result.update(contact(sto/(log.name+'.tsv'),log.suffix[1:]))
    if log.suffix=='.frozen':
        result['fp64_meV_A']=json.loads(text[-1])
    if log.suffix=='.dump':
        result['tsv_sha256']=digest(sto/(log.stem+'.tsv'))
    md=[kv(l) for l in text if 'relay_md n=' in l]
    if md:
        result['md']=md
        if log.suffix=='.pair':
            assert ''.join(r['model'] for r in md)=='ABBABAAB'
            assert min(r['wall_s'] for r in md)>=3
            result['means_ns_atom_step']={k:[mean(r['ns_atom_step'] for r in group if r['model']==k)
                                              for group in (md[:4],md[4:],md)] for k in 'AB'}
    return result


runs={file.name:observation(file) for file in sorted(logs.iterdir())
      if re.match(r'^(first|ax\d+|widen|longR|relayR|both|nom|best)-\d+', file.name) and file.suffix!='.sha'}
files=[source/'train.xyz',source/'valid.xyz',small,contacts/'Sr-O.xyz',contacts/'Ti-O.xyz']
if any(name.endswith('.test') for name in runs):files.append(source/'teacher-test.xyz')
files.extend(path for path in Path().glob('shell*') if path.is_file() and re.fullmatch('shell(-v[0-9]+)?',path.name))
manifest={str(path):digest(path) for path in files}
for line in (logs/'build-v4').read_text().splitlines():
    if re.match('[0-9a-f]{64}  ',line):
        sha,path=line.split('  ',1)
        if not path.endswith(('.py','.sh')):manifest[str(Path(path).resolve())]=sha
out=dict(root=str(Path.cwd()),machine='murphy / NVIDIA RTX 4000 Ada',inputs=manifest,
         basis='P²,P·L,L²,T²,R²,D,B,J²,U²,UT,V²,V·P,V·L,C,H; modes 3..8,15 use prefix; '
               '0=local; 16=15 + four gates; 19=15 + hub p·P,p·L,T,U; '
               '20/21=7 with slot 5 replaced by diagonal/off-diagonal R² respectively',
         protocol='Validation EMA minimum, 30 frames. Force meV/A per component, E meV/atom, S meV/A³. '
                  'Guard three spaced readings. Short screens not paired. Small-cell seed in filename; '
                  'max_abs_drift includes every Verlet endpoint. Contacts not labelled.',runs=runs)
print(json.dumps(out,indent=1,allow_nan=False))
