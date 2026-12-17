from hashlib import sha256
from pathlib import Path
import json
import math
import struct
import zipfile

report=json.loads(Path('receipt.json').read_text())
assert report['rewind256_start']=='24d0a92ab9138c619f699ef90ce01fd7d980cdb8fd82c4e7c61c2b741f72949b'
for key in ('replay','bent'):
    split=report['split']
    assert split['teacher_receipt']['outputs'][key]['sha256']==split[key]['sha256']
    assert split['teacher_receipt']['train_sha256']==split['prefix_sha256']
assert report['fits'].keys()=={'replay42','bent42','replay44','bent44'}
assert len(report['jobs'])==8
weights=Path('weights.zip')
assert report['weights_sha256']==sha256(weights.read_bytes()).hexdigest()
with zipfile.ZipFile(weights) as z:
    for tag,rec in report['fits'].items():
        data=z.read(tag+'/model.shl')
        assert sha256(data).hexdigest()==rec['sha256']
        assert struct.unpack_from('<4sdiii3d',data)==(b'RQL1',.08,2,32,3,3.45,4.8,.75)
        assert len(data)==56+4*(4896+256)
        assert all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',data[56:]))
        assert rec['history'][-1]['steps']==110*564
        assert rec['binary']=='ed00d025886e34e5196e86fc24b7ad48444c2c654c72ab90cfa20b79741a2e3f'
        assert rec['config']['seed']==int(tag[-2:])
        assert rec['valid']['frames']==30 and rec['train_close']['frames']==240
        if tag.endswith('42'):
            for k in ('nve','thermal','rescue','audit'):
                job=report['jobs'][k+'-'+tag]
                assert rec['sha256'] in job['inputs'].values()
                if 'nve' in job:
                    print(tag,k,*[job['nve'][a] for a in ('drift_meV_atom','max_abs_drift_meV_atom','slope_meV_atom_ps')])
                if 'rescue' in job:print(tag,job['rescue']['frames'][-1])
                if 'train_close' in job:
                    print(tag,job['check'])
                    print(tag,{k:v['missed_repulsions'] for k,v in job['train_close']['signed_eV_A'].items()})
                    print(tag,{k:v['failed_sample_runs_A'] for k,v in job['dimer'].items() if v['nonpositive']})
print(report['summary'])
print('verified',len(report['fits']),'fits',len(report['jobs']),'jobs')
