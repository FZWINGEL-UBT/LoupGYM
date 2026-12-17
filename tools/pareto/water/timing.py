"""Time a same-process WS plan, sampling the shared GPU outside the MD process."""
import json
from pathlib import Path
import subprocess
import sys


out = Path(sys.argv[1])
plan = (out/'plan').read_text()
with (out/'ws.log').open('w') as log, (out/'gpu.csv').open('w') as samples:
    with subprocess.Popen(['./series'], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                          text=True) as batch:
        batch.stdin.write(plan)
        batch.stdin.close()
        while True:
            subprocess.run(['nvidia-smi', '--query-gpu=timestamp,clocks.sm,power.draw,utilization.gpu,memory.free',
                            '--format=csv,noheader,nounits'], stdout=samples, check=True)
            try:
                rc = batch.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                continue
    if rc:
        raise SystemExit(f'WS exited {rc}; see {log.name}')
lines = (out/'ws.log').read_text().splitlines()
records = [json.loads(row.split(' ', 1)[1]) for row in lines if row.startswith('RESULT_WS_MD ')]
assert [r['name'] for r in records] == [s.split()[0] for s in plan.splitlines()]
for r in records:
    assert r['graph'] and r['n_outer'] and r['dt'] == 0.5 and 0 < r['T_end'] < 1000
    print(r['name'], r['N'], r['steps'], r['whole_md_ns'], r['T_end'], r['dE_mev_pa'])
(out/'md.json').write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
