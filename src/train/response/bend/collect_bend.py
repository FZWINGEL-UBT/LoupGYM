"""Bind every paired job to its unchanged binary, data and checkpoint hashes."""
from hashlib import sha256
from pathlib import Path
import json
import statistics
import struct
import sys
import zipfile
sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from receipt import logs,kv,digest,score


def attestation(d):
    info={}
    for line in (d/'input.sha256').read_text().splitlines():
        sha,path=line.split()
        assert digest(Path(path))==sha
        info[path]=sha
    guard=logs(d,'guard')
    obs=[line for line in guard if 'NVIDIA RTX' in line]
    assert len(obs)==3 and max(int(s.split(',')[0]) for s in obs)<90
    return dict(inputs=info,guard=guard,host=(d/'host').read_text().strip(),commands=(d/'commands').read_text().splitlines(),binary=digest(d/'shell'))


split=json.loads(Path('split.json').read_text())
report=dict(split=split,checkpoint_format='RQL1',cap_eV=.08,units='E meV/atom, F meV/A, S meV/A^3',
            protocol='Initial train_aug 540 unchanged, then 24 ordinary OFF24 examples (same parents replayed vs bent). Close 3:100; equal cold starts, 110 x 564, validation 30 EMA selection. No test.',
            sources={p.name:digest(p) for g in ('*.py','*.sh') for p in Path('.').glob(g)},
            rewind256_start=digest(Path('rewind256/forward/start.xyz')),fits={},jobs={})
with zipfile.ZipFile('weights.zip','w',zipfile.ZIP_DEFLATED) as z:
    for arm in ('replay','bent'):
        for seed in (42,44):
            d=Path(arm+str(seed));assert (d/'done').exists()
            rec=attestation(d);model=d/'model.shl';z.write(model)
            rec['sha256']=digest(model);assert rec['sha256']==(d/'model.sha256').read_text().split()[0]
            assert rec['binary']==digest(Path('lower'))
            assert split[arm]['sha256'] in rec['inputs'].values() and split['valid_sha256'] in rec['inputs'].values()
            rows=logs(d,'fit');meta=kv(rows[0]);history=[kv(x) for x in rows if x.startswith('epoch=')]
            assert meta['close_scale']==3 and meta['seed']==seed and history[-1]['steps']==62040
            assert f' {arm} ' in rec['commands'][0]
            best=min(history,key=lambda m:m['F'])
            rec.update(config=meta,history=history,initial=kv(rows[1]),best_epoch=best['epoch'],valid=score(d,'valid'),train_close=score(d,'train_close'))
            assert abs(rec['valid']['F']-best['F'])<.005
            report['fits'][d.name]=rec
for done in sorted(Path('.').glob('*/done')):
    d=done.parent
    if d.is_symlink() or (d/'model.shl').exists():continue
    rec=attestation(d)
    for stem in ('valid','train_close','dimer','invariance'):
        f=d/f'{stem}.json'
        if f.exists():rec[stem]=json.loads(f.read_text())
    if (d/'check.log').exists():rec['check']=logs(d,'check')
    if (d/'rescue.log').exists():
        rec['rescue']=json.loads((d/'rescue.log').read_text())
        rec['observables']={p.name:digest(p) for p in (d/'steps.tsv',d/'frames.xyz')}
    if (d/'nve.log').exists():
        rec['nve']=kv(logs(d,'nve')[-1]);rec['thermal_seed']=7711 if d.name.startswith('thermal') else 'saved'
        assert rec['nve']['steps']==20000 and rec['nve']['dt_fs']==.5
    report['jobs'][d.name]=rec
report['weights_sha256']=digest(Path('weights.zip'))
report['summary']={}
for key in ('valid','train_close'):
    groups={}
    for arm in ('replay','bent'):
        rows=[report['fits'][arm+str(seed)][key] for seed in (42,44)]
        groups[arm]={k:statistics.mean(row[k] for row in rows) for k in ('E','F','S')}
        groups[arm]['paired_F']=[r['F'] for r in rows]
    groups['bent_minus_replay_F']=[x-y for x,y in zip(groups['bent']['paired_F'],groups['replay']['paired_F'])]
    report['summary'][key]=groups
print(json.dumps(report,indent=2,allow_nan=False))
