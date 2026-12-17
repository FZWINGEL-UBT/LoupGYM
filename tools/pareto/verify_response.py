"""CPU/offline checks for the public Response and Information archive."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile

if not __debug__:
    raise SystemExit('Run without -O: the archived verifiers use assertions')
pareto = Path(__file__).resolve().parent
root = pareto.parents[1]
train = root / 'src/train'
rsp = train / 'response'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def files(base, expected):
    for rel, sha in expected.items():
        assert digest(base / rel) == sha, rel


for folder, verifier, count, log_hash in [
    (rsp, 'verify.py', 44, '81c049c18503c0ddabf4bfdddbb729538267f28784ab17ebc18cb68c383a36c8'),
    (rsp / 'bend', 'check_bend.py', 4, '98fc44345007015457566a9a16ee89651369a0d5f371feb9157172c63237f69a'),
]:
    subprocess.run([sys.executable, '-B', verifier], cwd=folder, check=True)
    record = read(folder / 'receipt.json')
    assert len(record['fits']) == count
    files(folder, record['sources' if count == 4 else 'tool_sha256'])
    manifest = dict(line.split()[::-1] for line in (folder / 'archives.sha256').read_text().splitlines())
    files(folder, {key: manifest[key] for key in ('weights.zip', 'receipt.json')})
    logs = folder / 'metrics.tar.gz'
    assert digest(logs) == log_hash
    with tarfile.open(logs) as tf:
        fitted = set()
        for entry in tf:
            assert entry.isfile() and re.fullmatch(r'[\w-]+/[a-z_]+\.log', entry.name), entry.name
            if entry.name.endswith('/fit.log'):
                fitted.add(entry.name.split('/')[0])
                assert b'epoch=' in tf.extractfile(entry).read()
        assert fitted == record['fits'].keys()

# Exact parent headers and calibration used by the native trainer.
for name, sha in read(rsp / 'receipt.json')['build']['lower'].items():
    if '/shell_exp17/' in name:
        path = root / name.split('/shell_exp17/')[1]
    elif '/shell_water17/' in name:
        path = pareto / 'shell_water' / Path(name).name
    elif name == 'rational.json':
        path = rsp / name
    else:
        continue
    assert digest(path) == sha, path

arms = train / 'arms'
record = read(arms / 'receipt.json')
files(arms, record['code'])
files(arms, {'weights.zip': record['bundle_sha256']})
checkpoints = {m['checkpoint']: m['checkpoint_sha256'] for pair in record['fits'].values() for m in pair.values()}
with zipfile.ZipFile(arms / 'weights.zip') as archive:
    assert len(checkpoints) == len(archive.namelist()) == 24
    for name, sha in checkpoints.items():
        assert sha256(archive.read(name)).hexdigest() == sha, name

info = train / 'information'
record = read(info / 'receipt.json')
for model in ('fit1', 'fit2'):
    files(info / 'weights', record['models'][model]['sha256'])
for name, sha in record['snapshot'].items():
    if name.startswith('pareto/'):
        assert digest(root / 'tools' / name) == sha, name

# Some original manifests also identify data, generated or external files.
for dataset in ('information', 'response_support'):
    base = pareto / dataset
    for index in base.glob('*.sha256'):
        for line in index.read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            if not Path(name).is_absolute() and (base / name).is_file():
                files(base, {name: sha})
print('Verified portable trainer, data-only, ARM1 and I6 artifacts and available panel hashes.')
