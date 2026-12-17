"""Assert a byte-identical common prefix and matching parent draws."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from stage import frames,field


def digest(f):
    with f.open('rb') as src:
        h=sha256()
        for chunk in iter(lambda:src.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


binary=Path('binary.sha256')
with binary.open('w') as fout:
    for name in ['lower','lower-log']:
        record=digest(Path(name))
        assert record==Path('../'+name+'.sha256').read_text().split()[0]
        fout.write(record+'  '+name+'\n')
parent=Path('data/train_aug.xyz')
base=digest(parent)
valid=Path('data/valid.xyz')
report=dict(prefix_sha256=base,valid_sha256=digest(valid),binary=binary.read_text().splitlines())
source=Path('/mnt/homes/zwingel/loupr_physics17/bend')
teacher=json.loads((source/'bend.json').read_text())
assert teacher['train_sha256']==base and teacher['selection_sha256']==digest(source/'selection.json')
report['teacher_receipt']=teacher
parents=[]
for arm in ['replay','bent']:
    dest=Path(arm);dest.mkdir(exist_ok=True)
    aug=source/(arm+'.xyz')
    with aug.open('rb') as src:
        assert sha256(src.read(parent.stat().st_size)).hexdigest()==base
    for name,p in [('valid',valid),('train_aug',aug),('train_close',Path('data/train_close.xyz'))]:
        link=dest/(name+'.xyz')
        if not link.is_symlink():link.symlink_to(p.resolve())
        assert link.samefile(p)
    stats=Counter();extra=[];trajectories=[];identities=[]
    for j,(hdr,rows) in enumerate(frames(aug)):
        assert field('split',hdr)=='train' and len(rows)==648
        mode=field('regime',hdr);stats[mode]+=1
        if j>=540:
            assert mode!='close' and 'REF_energy=' in hdr and 'REF_stress=' in hdr and 'REF_forces:' in hdr
            trajectories.append(field('trajectory_id',hdr));identities.append(field('frame_id',hdr))
            extra.append(sha256(''.join(' '.join(row.split()[:4]) for row in rows).encode()).hexdigest())
    assert j==563 and stats['close']==240
    parents.append(trajectories)
    report[arm]=dict(sha256=digest(aug),regimes=stats,trajectories=trajectories,ids=identities,coordinates=extra)
    assert report[arm]['sha256']==teacher['outputs'][arm]['sha256']
assert parents[0]==parents[1]
assert all(a!=b for a,b in zip(report['replay']['coordinates'],report['bent']['coordinates']))
print(json.dumps(report,indent=2))
