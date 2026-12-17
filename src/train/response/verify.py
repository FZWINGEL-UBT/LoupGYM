"""Validate the portable RSP1/RIN1 artifacts, without CUDA or data access."""
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import struct
import zipfile


def value(text,key):
    v=float(re.search(r'(?:^|\s)'+key+r'=(\S+)',text)[1]);assert math.isfinite(v)
    return v


result=json.loads(Path('receipt.json').read_text())
weights=Path('weights.zip')
assert result['weight_archive_sha256']==sha256(weights.read_bytes()).hexdigest()
assert result['split']['train_aug']['frames']==540 and result['split']['valid']['frames']==30
fits=result['fits']
with zipfile.ZipFile(weights) as z:
    assert sorted(z.namelist())==sorted(t+'/model.shl' for t in fits)
    for tag,record in fits.items():
        data=z.read(tag+'/model.shl');c=record['config']
        assert sha256(data).hexdigest()==next(iter(record['model'].values()))
        magic=data[:4]
        hdr=12 if magic in (b'RQL1',b'RQB1') else 4
        if hdr==12:assert struct.unpack_from('<d',data,4)[0]==record['cap_eV']
        ns,H,mode,a,R,taper,offset=struct.unpack_from('<iii4d',data,hdr)
        assert magic.decode()==record['magic'] and ns==2 and mode==c['mode'] and (a,R)==(c['R'],c['L'])
        assert magic==(b'RIN1' if tag.startswith('i') else b'RQL1' if tag.startswith('lower') else b'RQB1' if tag.startswith('bound') else b'RSP1')
        stride=143+66*H+1+((mode-1)*H if mode in (2,3) else 0)
        size=2*stride+(64 if mode in (2,3) else 0)+(384 if mode==5 else 192 if mode else 0)
        assert len(data)==hdr+44+4*(size+256)
        assert all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',data[hdr+44:]))
        assert record['valid']['frames']==30 and record['train_close']['frames']==240
        assert record['history'][-1]['steps']==540*c['epochs']
for system,group in result['summary'].items():
    print(system)
    for key in sorted(group):
        r=group[key];assert r['seeds']==[42,44]
        print(key,round(r['F'],5),r['F_values'],r.get('quad_minus_linear',r.get('restricted_minus_full','')))
for name,row in result['gates'].items():
    if 'timing' in row:
        t=row['timing'];legs=t['legs'];assert ''.join(l['model'] for l in legs)=='ABBABAAB'
        for l in legs:
            assert l['wall_s']>=3 and l['graph']==1 and l['n']==331776 and l['rebuilds']>0
            assert abs(1e9*l['wall_s']/l['n']/(l['steps']-l['warmup'])-l['ns_atom_step'])<.0001
            if name.startswith('dispatch-'):
                assert l['partition']==(l['model']=='B') and (l['reverse_edges']<l['initial_edges'])==(l['model']=='B')
            elif 'partition' in l:assert l['partition']==1
        print(name,t['mean'],t['sd'],t['B_over_A'],t['min_s'])
    if 'nve_metrics' in row:
        t=row['nve_metrics'];assert t['steps']==20000 and t['dt_fs']==.5
        print(name,t['drift_meV_atom'],t['max_abs_drift_meV_atom'],t['slope_meV_atom_ps'])
    if 'check' in row:
        text=' '.join(row['check'])
        assert value(text,'max_relative')<=1.e-5 and value(text,'O3')<1.e-11 and value(text,'affine_position')<=1.e-6
        print(name,'mixed',value(text,'max_relative'),'signed',value(text,'signed'))
    if 'train_close' in row:
        print(name,'missed',{k:v['missed_repulsions'] for k,v in row['train_close']['signed_eV_A'].items() if k in ('closest','closest_inter','core')},'dimers',{k:v['failed_sample_runs_A'] for k,v in row['dimer'].items() if v['nonpositive']})
print('verified',len(fits),'models and',len(result['gates']),'jobs')
