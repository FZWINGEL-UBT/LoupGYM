"""Summarize paired42/44 on broad angles only; no extra weight for the FD cluster."""
import json
from math import sqrt
from pathlib import Path
from gram import digest


GRID = [100, 104, 120, 130, 135, 145, 150, 155, 160, 165, 170, 175, 178]


def summarize(data):
    ids = [i for i,t in enumerate(data['angle_deg']) if abs(t-round(t)) < 1e-6 and round(t) in GRID]
    assert [round(data['angle_deg'][i]) for i in ids] == GRID
    start = data['start']
    assert start not in ids and len(ids) == len(data['angle_deg'])-5
    ref = data['off24']['Q']
    result = dict(start_deg=data['angle_deg'][start], teacher_start=ref[start])
    for key in ['replay','bent']:
        q = data[key]['Q']
        result[key] = dict(start=q[start], start_error=q[start]-ref[start],
                           rmse=sqrt(sum((q[j]-ref[j])**2 for j in ids)/len(ids)))
    return result


if __name__ == '__main__':
    paths = [Path(f'paired{s}.json') for s in (42,44)]
    rows = [json.loads(p.read_text()) for p in paths]
    for phase in ('fluid','monomer'):
        assert rows[0][phase]['off24'] == rows[1][phase]['off24']
    output = dict(grid_deg=GRID, units='meV/rad, positive opens; unweighted 13-angle RMSE',
                  sha256={str(p):digest(p) for p in paths+[Path(__file__)]},
                  scores={p.stem:{k:summarize(row[k]) for k in ('fluid','monomer')} for p,row in zip(paths,rows)})
    print(json.dumps(output,indent=2,allow_nan=False))
