"""Assemble actual on-disk campaign outputs. Run in shell_water17, output JSON to stdout."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import statistics as stats


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def kv(line):
    out = {}
    for key, value in re.findall(r'([A-Za-z0-9_]+)=([^\s]+)', line):
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


def logs(root, name):
    return (root/(name+'.log')).read_text().strip().splitlines()


def score(d, name):
    return kv(next(s for s in logs(d,name) if ' frames=' in s))


def summary(d):
    binary = digest(d/'shell')
    src = (d/'input.sha256').read_text().splitlines()
    assert binary == src[0].split()[0]
    commands = [shlex.split(s) for s in (d/'commands').read_text().splitlines()]
    call = commands[0]
    info = dict(binary=binary, host=(d/'host').read_text().strip())
    guard = [s for s in logs(d,'guard') if re.match(r'^\d+, \d+, \d+, ',s)]
    assert len(guard)==3 and max(int(s.split(',')[0]) for s in guard)<90
    info['guard'] = guard
    if call[1] == 'fit':
        model = digest(d/'model.shl')
        assert model == (d/'model.sha256').read_text().split()[0]
        meta = kv(logs(d,'fit')[0])
        rec = [kv(s) for s in logs(d,'fit') if 'epoch=' in s and ' frames=' in s]
        best = min(rec, key=lambda a:a['F'])
        assert rec[-1]['epoch']==meta['epochs'] and rec[-1]['steps']==540*meta['epochs']
        with (d/'model.shl').open('rb') as ck:
            magic = ck.read(4).decode('ascii')
        assert magic in ('SHL1','SHW1','SHW2') and (meta['mode']<20 or magic=='SHW2')
        info.update(model=model, magic=magic, command=' '.join(call[1:-2]+['OUT',call[-1]]), best_epoch=best['epoch'],
                    valid=score(d,'valid'), train_close=score(d,'train_close'))
        assert abs(info['valid']['F']-best['F']) < .005
        return 'fits',info
    selected = Path(src[3].split()[1])
    assert digest(selected)==src[3].split()[0]
    info['fit'] = selected.parent.name
    if call[1] == 'check' or call[1]=='score':
        held = call[1]=='score'
        net = 'close' if held else 'check'
        val = 'test' if held else 'check'
        info['test' if held else 'valid'] = score(d,val)
        if held:
            assert (Path('heldout-lock')/'selected.sha256').read_text().splitlines()[1].split()[0] == digest(selected)
            info['close'] = score(d,net)
        for name in (['close'] if held else ['valid','invariance','dimer','train_close']):
            if name=='dimer':
                from contacts import analyze
                info['dimer_probe']=analyze(Path('data/dimer.xyz'),d/'dimer.tsv')
            else:
                info[name+'_probe'] = json.loads((d/(name+'.json')).read_text())
        for line in logs(d,net):
            if line.startswith('FD_abs '):
                info['fd_absolute']=kv(line)
            if line.startswith('gradcheck '):
                info['derivatives']=kv(line)
            if line.startswith('fp32_vs_fp64 '):
                info['parity']=kv(line)
        assert 'derivatives' in info and 'parity' in info
        return 'gates',info
    if call[1] == 'ablate.py':
        info['validation'] = json.loads((d/'ablate.log').read_text())
        assert abs(info['validation']['intact']['F']-score(selected.parent,'valid')['F']) < .005
        return 'frozen',info
    if (d/'moving.log').exists():
        replay = logs(d,'moving')
        rows = [kv(s) for s in replay if s.startswith('moving_parity ')]
        assert len(rows)>1 and min(x['shell'] for x in rows)>0
        info.update(rebuild_checks=len(rows), maxima={key:max(r[key] for r in rows) for key in ('maxF','dE_atom','dW_atom')})
        return 'moving',info
    if call[1] in ('md','compare'):
        mode = next(name for name in ['bulk','pair','nve'] if (d/(name+'.log')).exists())
        legs = [kv(line) for line in logs(d,mode) if 'ns_atom_step=' in line]
        assert all(m['graph']==1 and m['rebuilds']>0 and m['dt_fs']==.5 for m in legs)
        info.update(protocol=mode,legs=legs)
        if mode == 'pair':
            assert digest(Path(call[2])) == src[4].split()[0]
            info['A'] = Path(call[2]).parent.name
            info['B'] = Path(call[3]).parent.name
            assert ''.join(m['model'] for m in legs)=='ABBABAAB'
            for row in legs:
                source = Path(call[2] if row['model']=='A' else call[3])
                assert row['mode'] == kv(logs(source.parent,'fit')[0])['mode']
            assert all(m['n']==331776 and m['wall_s']>=3 and m['packed']==1 for m in legs)
            by_side = {side:[m['ns_atom_step'] for m in legs if m['model']==side] for side in 'AB'}
            for side, v in by_side.items():
                info[side+'_ns'] = dict(mean=stats.mean(v), sd=stats.stdev(v))
            info['B_over_A_by_order']=[stats.mean(by_side['B'][k:k+2])/stats.mean(by_side['A'][k:k+2]) for k in (0,2)]
        elif mode == 'nve':
            assert len(legs)==1 and legs[0]['n']==5184 and legs[0]['steps']==20000
        return 'md',info
    tool = call[call.index('--tool')+1]
    run = logs(d,tool)
    results = [s for s in run if 'SUMMARY:' in s]
    assert len(results)==1 and ('0 errors' in results[0] or '0 hazards displayed' in results[0])
    info.update(tool=tool, version=(d/'version').read_text().strip(), summary=results[0],
                md=kv(next(line for line in run if 'ns_atom_step=' in line)))
    assert info['md']['graph']==int(tool=='memcheck')
    return 'sanitizer',info


def main():
    out = defaultdict(dict)
    out['data']=json.loads(Path('stage.json').read_text())
    out['prior']=json.loads(Path('rational.json').read_text())
    out['protocol']=dict(dataset='loupt_screen/data/water; no heldout scoring; identity audit uses headers, species, position, cell only',
        command='shell CMD; explicit close_scale is relative to 100 for all non-close frames; EMA selected on minimum valid F',
        optimizer='native blocked SOAP+cautious Adam; 540 frame updates per epoch, matched seed and initialization',
        namespace='SHL1 shared; SHW1 fitted core only; SHW2 fitted core with 20=one learned window, 21=long + 3.5. SHL1 modes 20/21 are different axial controls and never receive SHW2 weights.',
        priors='train-only force changes versus parent, fixed pair exclusions and cubic support; folds by training trajectory',
        margins='all pairs inside pair b; closest and closest_inter separately; train_close is TRAINING, not generalization. Dimer spans [0.5b,b) at increments of 0.005b; failing runs are sampled endpoints.',
        deployment='moving graph NVE valid.xyz frame 0, ASE momenta. Short bulk is triage only. Paired timings wall time including integration and rebuilds; SD across legs, not independent samples.',
        frozen='validation-only deletion without retraining; not a measure of retrained marginal utility')
    out['input_sha256']={name:digest(Path('data')/(name+'.xyz')) for name in ('train_aug','valid')}
    for name in ('bands4','bands3','core3','core','bands'):
        manifest = Path(name+'.sha256')
        if not manifest.exists():
            continue
        table = {Path(p).name:sha for sha,p in (s.split() for s in manifest.read_text().splitlines())}
        assert table[name] == digest(Path(name))
        out['builds'][name] = dict(binary=table[name], generator=table['generate.py'],
                                   parent_response=table['response.cuh'], audit=table.get('audit.cuh'))
    out['units']=dict(E='meV/atom',S='meV/A^3',F='meV/A component',signed_eV_A='eV/A pair projection',
                      dimer='eV/A pair projection', aligned_mean='meV/A error multiplied by sign of reference component')
    for marker in sorted(Path('.').glob('*/done')):
        category, info = summary(marker.parent)
        out[category][marker.parent.name]=info
    for gate in out.get('gates',{}).values():
        if 'valid' in gate:
            assert abs(gate['valid']['F']-out['fits'][gate['fit']]['valid']['F']) < .005
        else:
            out['protocol']['dataset']='loupt_screen/data/water; scored locked heldout after validation'
    print(json.dumps(out, indent=2, allow_nan=False, default=int))


if __name__ == '__main__':
    main()
