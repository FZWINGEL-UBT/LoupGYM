"""Collect completed, guarded MD/correctness jobs on leeloo only."""
from pathlib import Path
import hashlib
import json
import statistics
import sys

sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from receipt import kv,logs


def readjob(d):
    info={}
    for line in (d/'input.sha256').read_text().splitlines():
        digest,file=line.split();p=Path(file)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        if p.name=='shell':info['binary']=digest
        if p.name=='model.shl':info[p.parent.name]=digest
    guard=[line for line in logs(d,'guard') if 'NVIDIA RTX' in line]
    assert len(guard)==3 and max(int(line.split(',')[0]) for line in guard)<90
    info.update(guard=guard,host=(d/'host').read_text().strip(),commands=(d/'commands').read_text().splitlines())
    for stem in ('valid','train_close','dimer','invariance'):
        f=d/f'{stem}.json'
        if f.exists():info[stem]=json.loads(f.read_text())
    for stem in ('check','probes','moving','bulk','pair','nve','memcheck','racecheck'):
        f=d/f'{stem}.log'
        if not f.exists():continue
        rows=logs(d,stem)
        info[stem]=rows
        if stem=='pair':
            legs=[kv(line) for line in rows if 'ns_atom_step=' in line]
            assert ''.join(l['model'] for l in legs)=='ABBABAAB'
            assert all(l['n']==331776 and l['graph']==1 and l['packed']==1 and l['wall_s']>=3 and l['rebuilds']>0 for l in legs)
            metrics={}
            for side in 'AB':
                values=[l['ns_atom_step'] for l in legs if l['model']==side]
                metrics[side]=dict(mean=statistics.mean(values),sd=statistics.stdev(values),ns=values)
            metrics['min_s']=min(l['wall_s'] for l in legs)
            metrics['ratios']=[statistics.mean(metrics['B']['ns'][k:k+2])/statistics.mean(metrics['A']['ns'][k:k+2]) for k in (0,2)]
            info['timing']=metrics
        if stem=='moving':
            checks=[kv(line) for line in rows if line.startswith('moving_parity ')]
            assert len(checks)>1
            info['moving_max']={key:max(r[key] for r in checks) for key in ('maxF','dE_atom','dW_atom')}
        if stem=='nve':
            nve=kv(rows[-1]);assert nve['steps']==20000 and nve['dt_fs']==.5 and nve['graph']==1
            info['energy_meV_atom']=[nve['drift_meV_atom'],nve['max_abs_drift_meV_atom']]
        if stem in ('memcheck','racecheck'):
            info['version']=(d/'version').read_text().strip()
            assert any('0 errors' in line or '0 hazards displayed' in line for line in rows)
    return info


if __name__=='__main__':
    markers=sorted(d.parent for d in Path('.').glob('*/done') if (d.parent/'guard.log').exists())
    results={d.name:readjob(d) for d in markers}
    print(json.dumps(results,indent=2,allow_nan=False))
