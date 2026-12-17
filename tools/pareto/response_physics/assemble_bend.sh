#!/usr/bin/env bash
# NFS/CPU. Copy the two tails, bend.json and selection.json only, not a second training tree.
set -euo pipefail
cd /mnt/homes/zwingel/loupr_physics17/bend
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
../../environments/loupdft/bin/python -c '
from hashlib import sha256
import json
from pathlib import Path
import shutil

def digest(file):
    h=sha256()
    with file.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()

m=json.loads(Path("bend.json").read_text())
base=Path("../../loupt_screen/data/water/train_aug.xyz")
assert digest(base)==m["train_sha256"] and digest(Path("selection.json"))==m["selection_sha256"]
for tag in ("replay","bent"):
    tail=Path(tag+".tail"); rec=m["outputs"][tag]
    assert digest(tail)==rec["tail_sha256"]
    tmp=Path(tag+".partial")
    with tmp.open("wb") as out:
        for path in (base,tail):
            with path.open("rb") as stream: shutil.copyfileobj(stream,out)
    assert digest(tmp)==rec["sha256"]
    with tmp.open("rb") as stream:
        count=close=0
        for k in range(564):
            assert int(stream.readline())==648
            h=stream.readline();assert b"split=train " in h
            close+=b"regime=close " in h
            for _ in range(648):assert stream.readline()
            count+=1
        assert not stream.read() and close==240
    print(tag,rec["sha256"],count,close)
for tag in ("replay","bent"):Path(tag+".partial").replace(tag+".xyz")
'
