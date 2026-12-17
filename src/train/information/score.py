"""Score true native (unrounded) checkpoints and packed WS deployments."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

sys.path.insert(0, 'pareto/water')
from gate import closest, frames, targets

out, split, *names = sys.argv[1:]
out = Path(out)
obj = Path(os.getenv('OBJ', 'obj-sm_89'))
source = Path('../loupt_screen/data/water') / (split+'.xyz')
if split == 'dimers':
    source = Path('../loupi_physics17/dimers_teacher.xyz')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '0fbbcb84f987ea99d7d65383213c30fdd34f98dcb26c02ef802512dc44266019'
truth, ene, pos, dist, ids = [], [], [], [], []
for i, (frame, header, rows) in enumerate(frames(source)):
    if split != 'dimers':
        (out / f'f{i}.xyz').write_text(frame)
    else:
        ids.append(re.search(r'frame_id=(\S+)', header)[1])
    e, f, xyz = targets(header, rows)
    truth.append(f)
    ene.append(e)
    pos.append(xyz)
    if split == 'close_test':
        dist.append(closest(header, xyz))
nf, na = len(truth), len(truth[0])
truth, ene = np.asarray(truth), np.asarray(ene)


def run(cmd, log):
    with log.open('w') as f:
        print(*cmd, file=f, flush=True)
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def rms(x):
    return np.sqrt(np.mean(x*x))*1000


def emit(rec):
    print(json.dumps(rec, allow_nan=False), flush=True)


def dimer(name, predicted, force):
    # Native MACE-OFF24 teacher calculated by the independent physics worker.
    # Compare arbitrary-zero-subtracted angular energies and dE/dtheta from
    # the physical torque of the rotating monomer around its oxygen.
    assert (nf, na) == (256, 6)
    u = np.asarray(pos)[:, :3] - np.asarray(pos)[:, :1]
    def torque(f):
        return np.cross(u, f[:, :3])[:, :, 2].sum(axis=1)
    tau, tau_ref = torque(force), torque(truth)
    for i, label in enumerate(('roll_4.1', 'roll_4.55', 'twist_4.1', 'twist_4.55')):
        s = slice(64*i, 64*i+64)
        assert ids[s] == [label+'_'+str(j) for j in range(64)]
        err = predicted[s]-ene[s]
        emit(dict(model=name, scan=label, teacher_ptp=1000*np.ptp(ene[s]), student_ptp=1000*np.ptp(predicted[s]),
                  centered_E=rms(err-err.mean()), torque=rms(tau[s]-tau_ref[s]),
                  swing=1000*(predicted[s][32]-predicted[s][0]), teacher_swing=1000*(ene[s][32]-ene[s][0])))


for name in names:
    ck = Path(name)/(name+'.loupt')
    if not ck.is_file():
        ck = Path('refs')/(name+'.loupt')
    deployed = Path(name)/'ws.loupt'
    if not deployed.is_file():
        deployed = ck
    opts = ['--name', name, '--load']
    fp = out/(name+'.fp64')
    run([obj/'reference', *opts, ck, '--train', source, '--epochs', '0', '--out', out, '--dump-pred', out/name], fp)
    raw = np.fromfile(out/(name+'_train.bin'), '<f8', offset=8+4*nf)
    pred_e = raw[nf:2*nf]
    raw_f, pred_f = raw[2*nf:].reshape(2, nf, na, 3)
    np.testing.assert_allclose(raw_f, truth, rtol=1e-12, atol=1e-13)
    if split == 'dimers':
        dimer(name, pred_e, pred_f)
        continue
    log = out/(name+'.ws')
    run([obj/'paired', '--frames', out/'f', str(nf), *opts, deployed, '--bench', '1,1,1', '--bench-steps', '0', '--q16', '0'], log)
    rows = np.stack([np.fromfile(out/f'f{i}.bin', '<f8') for i in range(nf)])
    ws, native = rows[:, 2:].reshape(nf,2,na,3).transpose(1,0,2,3)
    mode = set(re.findall('I6_WS PACK(\\d+)', log.read_text()))
    assert len(mode) == 1
    rec = dict(model=name, split=split, frames=nf, components=ws.size, pack=int(mode.pop()),
               fp64_F=rms(pred_f-truth), fp64_E=rms((pred_e-ene)/na),
               fp64_S=float(re.search(r'\[train\].* S=(\S+)', fp.read_text())[1]),
               ws_E=rms((rows[:,0]-ene)/na), ws_F=rms(ws-truth), ws_max=1000*np.max(np.abs(ws-truth)),
               ws_fp64_rms=rms(ws-pred_f), ws_fp64_max=1000*np.max(np.abs(ws-pred_f)),
               ws_fp64_signed=1000*np.mean((ws-pred_f)*np.sign(pred_f)),
               ws_fp64_projection=1000*np.mean(np.sum((ws-pred_f)*pred_f, axis=-1)/np.maximum(np.linalg.norm(pred_f,axis=-1),1e-30)),
               ws_native_signed=1000*np.mean((ws-native)*np.sign(pred_f)),
               native_fp64_signed=1000*np.mean((native-pred_f)*np.sign(pred_f)),
               ws_native_rms=rms(ws-native), native_fp64_rms=rms(native-pred_f))
    if dist:
        rec.update(min_A=min(dist), below_1A=sum(d < 1 for d in dist))
    emit(rec)
