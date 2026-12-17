"""Read-only L4 receipt. Run from loupi_fast17: python3 colab.py > colab.json.

Use each model only against the partner in its own mirrored experiment.
The archive's receipt.json pooled repeated names across distinct pairings.
"""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

archive = Path('colab_i6_17')
source = json.loads((archive/'receipt.json').read_text())
report = (archive/'i6_run.out').read_text()
sums = {s.split()[1]:s.split()[0] for s in (archive/'results/SHA256SUMS.txt').read_text().splitlines()}
inputs = source['checkpoint_shas']
binary = Path('multi/obj-sm_80/paired')
pairs = {'fitbase':('base','fit1'), 'fit21':('fit2','fit1'), 'base48':('base','rank48'),
         'wide48':('wide48','rank48'), 'pair50':('wide50p','rank50p'), 'pair16':('iw16','ir16')}
small = {'rank48','rank50p','ir16','fit1'}
CET = timezone(timedelta(hours=1))


def digest(file):
    with file.open('rb') as fp:
        h = sha256()
        for chunk in iter(lambda: fp.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def metadata(path):
    f = archive/path
    return {'sha256':digest(f), 'nfs_mtime':datetime.fromtimestamp(f.stat().st_mtime,CET).isoformat(timespec='milliseconds')}


def records(lines, prefix):
    return [json.loads(s[len(prefix):]) for s in lines if s.startswith(prefix)]


assert report.startswith('NVIDIA L4, 580.82.07\n') and 'I6_DONE\n' in report
assert digest(binary) == source['binary_used']['sha256'] == sums['paired']
assert f"paired sha: {sums['paired']}  paired\npaired: OK\n" in report
assert {p.name for p in (archive/'results').glob('*.log')} == {f'{k}_o{n}.log' for k in pairs for n in (1,2)}
for path, checksum in inputs.items():
    f = Path('../loupt_screen/data/water/valid.xyz' if path=='valid.xyz' else path)
    assert digest(f) == checksum == sums.get(path,checksum), path

out = {
    'source':str(archive.resolve()), 'device':'NVIDIA L4, 580.82.07; sm_80 binary; not A100',
    'scope':'Only full session logs. Excludes probe; means never pool across different comparisons. Positive reduction = PACK16 faster. Corresponding Ada experiments and trained scores: receipt.json.',
    'protocol':'331776 atoms; 1024 steps at 0.5 fs after 100 warmup; 300 K; same-process ABBABAAB then BAABABBA via reversed arguments; distinct LOUP_CACHE_DIR per invocation. Durations derived from whole_md_ns, not rounded status lines.',
    'guards':'Checked per leg: loaded path, order, emitted name, PACK20/16, H2, directedness, dg2 dm1, atom count, graph, no RESPA, dt, T0, skins, positive rebuild counts and >=3 s. All 12 invocation rc=0 and SHA-256 matched.',
    'times':'17 Dec 2026 CET. Session receipt reports full trials 13:02–13:24; individual completion minutes from i6_run.out file listing converted from Colab UTC. NFS mtimes are archive writes, not execution times.',
    'allocation':{k:source['allocation'][k] for k in ('a100_attempts','granted')},
    'archive_metadata':{p:metadata(p) for p in ['receipt.json','i6_run.out','run_i6.sh','results/SHA256SUMS.txt']},
    'verified_inputs':{str(binary):sums['paired'],**inputs}, 'pairs':{}
}
for key, (a,b) in pairs.items():
    series = {a:[], b:[]}
    blocks = []
    for number, first in [(1,a),(2,b)]:
        log = f'{key}_o{number}.log'
        path = 'results/'+log
        meta = metadata(path)
        assert meta['sha256'] == sums[path]
        assert report.splitlines().count(f'{key} order{number} rc=0') == 1
        listing = next(row for row in report.splitlines() if row.endswith(' '+log)).split()
        assert int(listing[4]) == (archive/path).stat().st_size
        dt = datetime.strptime('2026 '+' '.join(listing[5:8]),'%Y %b %d %H:%M')
        lines = (archive/path).read_text().splitlines()
        loads = [row.split()[1] for row in lines if row.startswith('  loaded ')]
        packs = [row.split() for row in lines if row.startswith('I6_WS ')]
        ws = records(lines,'RESULT_WS ')
        md = records(lines,'RESULT_WS_MD ')
        assert len(loads)==len(packs)==len(ws)==len(md)==8
        order = 'ABBABAAB' if first==a else 'BAABABBA'
        for char,load,pack,w,r in zip(order,loads,packs,ws,md):
            name = a if char=='A' else b
            expected_path = 'refs/base.loupt' if name=='base' else f'{name}/{"ws" if name in small else name}.loupt'
            assert load == expected_path and load in inputs and r['name']==w['name']==name
            assert pack[1] == ('PACK16' if name in small else 'PACK20')
            assert pack[2] == f'directed={int(name!="base")}' and pack[5] == ('H2=16' if key=='pair16' else 'H2=0')
            assert w['dg']==2 and w['dm']==1 and r['N']==w['N']==w['Np']==331776
            assert r['graph']==1 and r['steps']==1024 and r['dt']==.5 and r['u1_respa']==0 and r['T0']==300
            assert (r['skin_out'],r['skin_l2'],r['skin_l1'])==(2.5,.85,.4)
            assert min(r['n_outer'],r['n_l2'],r['n_inner'])>0
            assert r['whole_md_ns']*r['N']*r['steps']*1e-9 >= 3
            series[name].append(r['whole_md_ns'])
        ns = [r['whole_md_ns'] for r in md]
        blocks.append(dict(order=order, log=log, **meta,
            source_cet=dt.replace(tzinfo=timezone.utc).astimezone(CET).strftime('%H:%M'),
            whole_md_ns=ns, mean_ns={k:round(mean(v[-4:]),6) for k,v in series.items()},
            min_leg_s=round(min(ns)*331776*1024*1e-9,6),
            rebuilds_outer_l2_inner=[[r['n_outer'],r['n_l2'],r['n_inner']] for r in md]))
    assert all(len(v)==8 for v in series.values())
    out['pairs'][key] = dict(A=a, B=b, mean_ns={k:round(mean(v),7) for k,v in series.items()},
        reduction_pct=round(100*(1-mean(series[b])/mean(series[a])),5), min_leg_s=min(bl['min_leg_s'] for bl in blocks), orders=blocks)
print(json.dumps(out,indent=2, allow_nan=False))
