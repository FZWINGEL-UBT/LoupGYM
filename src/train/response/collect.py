"""Run on NFS, verify all consumed artifacts before exporting a human-portable receipt."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics as stat
import struct
import sys
import zipfile

sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from receipt import kv,logs,score


def digest(f):
    with f.open('rb') as src:
        h=sha256()
        for chunk in iter(lambda:src.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


checked={}

def verify(path):
    rows={}
    for line in path.read_text().splitlines():
        target,p=line.split(maxsplit=1)
        resolved=Path(p).resolve()
        if resolved not in checked:checked[resolved]=digest(resolved)
        assert checked[resolved]==target,(p,target)
        rows[p]=target
    return rows


def timed(d):
    legs=[kv(line) for line in logs(d,'pair') if 'ns_atom_step=' in line]
    assert ''.join(l['model'] for l in legs)=='ABBABAAB'
    assert all(l['n']==331776 and l['graph']==1 and l['packed']==1 and l['wall_s']>=3 and l['rebuilds']>0 for l in legs)
    def side(key,rows):return [l['ns_atom_step'] for l in rows if l['model']==key]
    A,B=[side(k,legs) for k in 'AB']
    ratios=[stat.mean(side('B',rows))/stat.mean(side('A',rows)) for rows in (legs[:4],legs[4:])]
    return dict(legs=legs,mean=[stat.mean(A),stat.mean(B)],sd=[stat.stdev(A),stat.stdev(B)],min_s=min(l['wall_s'] for l in legs),B_over_A=ratios)


def load_job(d):
    inputs=verify(d/'input.sha256')
    guard=logs(d,'guard')
    samples=[line for line in guard if 'NVIDIA RTX' in line]
    assert len(samples)==3 and max(int(line.split(',')[0]) for line in samples)<90
    rec=dict(inputs=inputs,host=(d/'host').read_text().strip(),guard=guard,post=logs(d,'post'),commands=(d/'commands').read_text().splitlines())
    for key in ('valid','train_close','dimer','invariance'):
        path=d/f'{key}.json'
        if path.exists():rec[key]=json.loads(path.read_text())
    for key in ('check','moving','bulk','pair','nve','memcheck','racecheck','train'):
        f=d/f'{key}.log'
        if not f.exists():continue
        rows=logs(d,key);rec[key]=rows
        if key=='pair':rec['timing']=timed(d)
        if key=='moving':
            checks=[kv(line) for line in rows if 'moving_parity ' in line]
            assert len(checks)>1
            rec['moving_max']={k:max(r[k] for r in checks) for k in ('maxF','dE_atom','dW_atom')}
        if key=='nve':
            row=kv(rows[-1]);assert row['steps']==20000 and row['dt_fs']==.5 and row['graph']==1
            rec['nve_metrics']=row
        if key in ('memcheck','racecheck'):
            rec['version']=(d/'version').read_text().strip()
            assert any('0 errors' in line or '0 hazards displayed' in line for line in rows)
    if (d/'ablate.log').exists():
        kind='ablate'
        if (d/'steps.tsv').exists():kind='trajectory'
        elif 'knots' in d.name:kind='knots'
        elif 'fixed' in d.name:kind='fixed_history'
        elif d.name.startswith('rewind'):kind='reconstruction'
        elif d.name.startswith('rescue'):kind='intervention'
        rec[kind]=json.loads((d/'ablate.log').read_text())
        if kind=='trajectory':
            rec['witness']={n:digest(d/n) for n in ('steps.tsv','frames.xyz','static.tsv','static.tsv.ew')}
            if (d/'contact_trace.json').exists():rec['neighborhoods']=json.loads((d/'contact_trace.json').read_text())
        if kind in ('reconstruction','intervention'):
            rec['witness']={str(p.relative_to(d)):digest(p) for pat in ('*/steps.tsv','*/frames.xyz','*/start.xyz') for p in d.glob(pat)}
    return rec


def fit(d):
    rec=load_job(d)
    meta=kv(logs(d,'fit')[0]);rec['model']=verify(d/'model.sha256')
    raw=(d/'model.shl').read_bytes();magic=raw[:4]
    hdr=12 if magic in (b'RQL1',b'RQB1') else 4
    if hdr==12:rec['cap_eV']=struct.unpack_from('<d',raw,4)[0]
    ns,H,mode,a,R,taper,offset=struct.unpack_from('<iii4d',raw,hdr)
    assert magic in (b'RSP1',b'RIN1',b'RQL1',b'RQB1') and ns==2 and mode==meta['mode'] and a==meta['R'] and R==meta['L'] and H==meta['H'] and meta['close_scale']==3
    rec['magic']=magic.decode()
    history=[kv(s) for s in logs(d,'fit') if 'epoch=' in s and ' frames=' in s]
    best=min(history,key=lambda m:m['F'])
    assert history[-1]['steps']==meta['epochs']*540
    rec.update(config=meta,history=history,initial=kv(logs(d,'fit')[1]),best_epoch=best['epoch'],valid=score(d,'valid'),train_close=score(d,'train_close'))
    assert abs(rec['valid']['F']-best['F'])<.005
    return rec


bins=['response','short','inner','event','early','bound','lower','bound-log','lower-log']
result=dict(split=json.loads(Path('stage.json').read_text()),build={b:verify(Path(f'{b}.sha256')) for b in bins},
            fits={},gates={},summary={},units='E meV/atom, F meV/A, S meV/A^3. Timing ns/atom-step, NVE meV/atom. Close projections eV/A.')
result['method']={
    'modes':{0:'short only',1:'shifted p',2:'shifted p + ah',3:'shifted p + ah + kh^2/2',
             4:'report shifted b,p',5:'free scalar-polar radial bilinear'},
    'RSP1':'Short state uses Relay species 8 m/6 v/4 STF Q and learned scalar/vector source. All 64 invariant features are local; no h into p. Two directed species filters per receiver, 16 free controls each on s, implicit three zero controls at cutoff. k starts at zero.',
    'RIN1':'Density only: 16 intervals remapped to squared short distance, same controls at initialization. Bridge unchanged. Not a deletion at fixed physical knots.',
    'RQB1':'b(q)=q/hypot(1,q/C), q=k h²/2, C=.20 eV. RQL1 below uses a one-sided alternative. Both change support from two leaves into a whole scalar star; fixed-X cross-leaf radial Hessian remains separable.',
    'RQL1':'Identity for q>=-.08 eV (all fitted ls342 training sites). Below this: -.08 + (q+.08)/hypot(1,(q+.08)/.08). Both b derivatives flow through mixed gradients; b prime multiplies both k seed and quadratic lambda contribution.',
    'witness':'Trajectory trace2 is a fresh triggered replay of ls342, not the original catastrophic trajectory. RewindNN integrates the first captured damaged frame backward with reversed momenta, then checks closure forward. Recovered starts are approximate, not ground truth or fit data. Diagnostic TSV temperatures use 3N-3 degrees. Replays compare on the same initial conditions, not timing.',
    'objective':'Blocked SOAP + cautious Adam, one geometry per update, shuffled 540, scales E/at 4, F 1, all 9 S 30, close multiplier 3/100. Minimum valid F EMA from epoch 1, multiples of 5 and last. No held-out scores.',
    'nve':'FP64 Verlet positions and momenta, deployed FP32 force, .5 fs, sample each step incl initial. nve: saved validation momenta. thermal: fresh 300 K Maxwell seed 7711 before repeating 2x2x2. Endpoints, absolute peaks and slopes are distinct. Not a pressure or phase qualification.',
    'moving':'Two directed visits per unordered bridge in one central sweep, half E and W, full owner force. Baseline finish/collect traverse union including long-only zero records. Partitioned variant uses short+skin prefix for both during paired CSR fill, same union allocation and full G/C traversal. All timings include integration and list rebuilds after 64 warmups.',
    'timing':'Fresh cache directory per invocation, new engine and graph per leg, direct compiled kernels (no persistent planning). ABBA then BAAB, fixed cell, same initial state. No comparison across different hosts.',
    'reference':'Independent CPU source and Gram receipts in tools/pareto/response_gram. Native dump TSV = frame,atom,species,FP32 force,FP64 force,teacher; .ew = frame,FP32 E,W[9],FP64 E,W[9], in eV excluding constant offset.',
}
result['tool_sha256']={p.name:digest(p) for g in ('*.py','*.sh','*.cuh') for p in Path('.').glob(g)}
for b in result['build']:
    resources=Path(b+'.resources').read_text().splitlines()
    result.setdefault('deploy_census',{})[b]={
        'registers':{u.strip():v.strip() for u,v in zip(resources,resources[1:]) if any(s in u for s in ('centralILi2Eff','momentsILb1','finishIffNS_6Frozen','siteIffLi32','collectIfE'))},
        'instructions':[u for u in Path(b+'.sass').read_text().splitlines() if 'centralILi2Eff' in u],
        'compiler':Path(b+'.compile').read_text().splitlines()[:5]}
groups=defaultdict(dict)
with zipfile.ZipFile('weights.zip','w',zipfile.ZIP_DEFLATED) as out:
    for done in sorted(Path('.').glob('*/done')):
        d=done.parent
        if (d/'model.shl').exists():
            record=fit(d);result['fits'][d.name]=record
            out.write(d/'model.shl')
            c=record['config'];tag=f"{record['magic']}_a{c['R']}_R{c['L']}_epochs{c['epochs']:.0f}"
            groups[tag].setdefault(int(c['mode']),{})[int(c['seed'])]=record
        else:result['gates'][d.name]=load_job(d)
for key,group in groups.items():
    result['summary'][key]={}
    for mode,byseed in group.items():
        seeds=sorted(byseed)
        rows=[byseed[s]['valid'] for s in seeds]
        e={k:stat.mean(r[k] for r in rows) for k in ('E','F','S')}
        e['seeds']=seeds;e['F_values']=[r['F'] for r in rows]
        if mode==3 and key.startswith('RSP1'):
            assert set(seeds)==set(group[2])
            for s in seeds:assert group[2][s]['initial']==byseed[s]['initial']
            e['quad_minus_linear']=[byseed[s]['valid']['F']-group[2][s]['valid']['F'] for s in seeds]
        result['summary'][key][mode]=e
for key,group in result['summary'].items():
    if key.startswith('RIN1'):
        quad=result['summary'][key.replace('RIN1','RSP1')][3]
        assert group[3]['seeds']==quad['seeds']
        group[3]['restricted_minus_full']=[u-v for u,v in zip(group[3]['F_values'],quad['F_values'])]
result['weight_archive_sha256']=digest(Path('weights.zip'))
print(json.dumps(result,indent=2,allow_nan=False))
