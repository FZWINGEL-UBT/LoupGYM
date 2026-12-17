"""Summarize the native I6 water campaign from an isolated NFS run root."""
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(lines, prefix):
    return [json.loads(s[len(prefix):]) for s in lines if s.startswith(prefix)]


def resource_stats(root):
    lines = (root/'resources').read_text().splitlines()
    ldg = {s.split()[0]:int(s.split()[1]) for s in (root/'ldg').read_text().splitlines()}
    mma = {s.split()[0]:int(s.split()[1]) for s in (root/'hmma').read_text().splitlines()}
    entries = {}
    for i, line in enumerate(lines):
        if 'Function ' not in line:
            continue
        fn = line.split()[1].rstrip(':')
        match = re.search('k_(i6|ws_b2r)_(gather|bwd|atom)_f16',fn)
        if match:
            name = match[1]+'_'+match[2]
            if 'bwd' in name and '128ELb1ELb1' not in fn:
                continue
            if 'atom' in name:
                width = re.search('32ELi(0|16)ELb1ELb1',fn)
                if not width:
                    continue
                name += width[1]
        elif 'k_ws_l1_fwd_tc_l2ILi16ELi8ELi8ELi32ELi2ELi0ELb0ELi0ELi0ELi2ELb0ELb1ELi4ELi0ELb0' in fn:
            name = 'L1_HMMA_DG2_4'
        elif 'k_ws_l1_dG_tc_l2ILi16ELi8ELi8ELi32ELi2ELi0ELi0ELi0ELi2ELb0ELi4ELb1ELi0ELb0' in fn:
            name = 'dG_HMMA_DG2_4'
        else:
            continue
        entries[name] = {k:int(v) for k,v in re.findall('(REG|STACK|SHARED|LOCAL):(\\d+)',lines[i+1])}
        if fn in mma:
            entries[name]['HMMA'] = mma[fn]
        if fn in ldg:
            entries[name]['LDG'] = ldg[fn]
    return entries


root = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
manifest = {
    'scope': 'I6 all-site rank-one scalar + dipole water. Not a molecular assignment or an odd-only projection.',
    'engine': 'Native LoupMD-fasttiers LOUPT_WS, fused pair/ZBL, Verlet, graph, DG2. Analytic trainer derivatives; WS mixed precision has a measured numerical defect. No production NPT, phonon or phase qualification.',
    'units': 'F meV/A component RMS, E meV/atom, native S meV/A^3. WS signed = mean((F_WS-F_FP64)*sign(F_FP64)). Dimer ranges/centered RMSE meV/molecule pair; torque meV/rad. Timings ns/atom-step, dE meV/atom.',
    'timing': '331776 water atoms, 0.5 fs, 300 K initial velocities, 100 warmup, graph on. Each entry is one fresh-cache process, ABBABAAB. Screen entries <3s/leg not qualifying. No cross-device inference.',
    'dimer_source': 'Independent physics worker native MACE-OFF24-medium energies and forces; each group k*pi/64. FP64 native energy curves demeaned separately. Not used for model selection.',
    'checks': 'Mixed parameter FD on first two train frames (four indices/slot, loss weights 1,100,120,1,7); cartesian/9-strain FD and reflection on first valid and close_test; proper rotation on valid. NVE sampled separately from timing.',
    'decomposition': 'Signed errors all reference sign(F_FP64) componentwise so native_fp64_signed (rounded trainer minus unrounded FP64) plus ws_native_signed (deployed minus rounded trainer) is ws_fp64_signed. Projection instead averages the dot with unit F_FP64 per atom. FP64 supplied the virial/stress; WS E/F export has no stress.',
    'lock': 'Finalists fit1 and fit2 selected using validation only, then compared with s23n05w base on teacher-test, close_test, and independent scans. fix1/2/3 are post-lock train/valid mechanistic diagnostics; no further model selection.',
    'deployment': 'weights/fit1.loupt is native Cm=1. weights/ws.loupt is its lossless Cm=2 extension for the L1 ABI, which selects physical PACK16 L2 via an exactly zero second Wss column. weights/fit2.loupt is the matched conventional PACK20 control. Both use pressure data from train_aug only.',
    'physics': 'Units: F meV/A; E meV/atom; S native 9-component virial/volume stress RMSE meV/A^3. NVE sampled energy delta meV/atom referenced to post-warmup. Dimer centered errors/ranges meV; torque meV/rad. No WS stress, no NPT or production qualification.',
    'content': 'All sites, no H assignment, rank one across scalar channels, not a projection only on odd H differences. Directed vector-scalar fields keep scalar p-dot-r coupling and vector dipolar term. Matched cutoffs, 4 learned first radial modes of 12 per ordered pair, 12 outer terms and 36 tail. The shorter-ranged baseline differs also in training and radial parameterization, so use fit2 for the compression comparison.',
    'constant_control': 'Post-lock: i6 mask bits select Wx scalar rows zeroed before EMA init, before updates in gradients and after SOAP in weights and EMA. bx remains trainable for H/O. Same warm-start and 70 epoch schedule as wide48; no species-mean compensation added at initialization. No speed claim.',
    'protocol': {'gpu':'murphy','order':'ABBABAAB then BAABABBA via reversed process order with separate LOUP_CACHE_DIR and CUDA_CACHE_PATH; short screens one order only',
                 'NVE':'valid first frame 2x2x2; seed 20261204, isotropic velocity draw, rescale 300K, warm 100 before first energy. One trajectory per model sampled every 100 steps; peak not step-resolved.',
                 'MD':'LOUPT_WS=1 LOUPT_WS_DG=2 LOUPT_WS_LITE=1 LOUPT_WS_MD=1 LOUPT_WS_MD_GRAPH=1 LOUPT_WS_MD_DT=.5 LOUPT_WS_MD_TEMP=300 LOUPT_WS_MD_WARM=100',
                 'guard':'nvidia-smi utilization.gpu, memory.free (MiB), clocks.sm, power.draw, driver_version, name; three consecutive 1s spaced reads below 90%, free >= 5500 MiB before launch'},
    'models': {}, 'scores': {}, 'md': {}, 'fd': {}, 'nve': {}, 'memcheck': {}, 'inputs': {}, 'resources': {}, 'guards': {},
}
for arch in ('sm_89','sm_80'):
    obj = root/('obj-'+arch)
    manifest['resources'][arch] = resource_stats(obj)
    manifest['inputs'][str(obj/'paired')] = digest(obj/'paired')
manifest['snapshot'] = dict((line.split()[1],line.split()[0]) for line in (root/'obj-sm_89/sources').read_text().splitlines() if not line.endswith('.sh'))
for tag in 'base h16 rad4 single rank50 wide50 nrank nwide rank485 wide485 water_radial4_calibrated_table'.split():
    f = Path('refs')/(tag+'.loupt')
    manifest['inputs'][str(f)] = digest(f)
for pat in ['refs/water_radial4_basis.txt','../loupt_screen/data/water/{split}.xyz','../loupi_physics17/dimers_teacher.xyz','obj-sm_89/paired','obj-sm_89/pressure','obj-sm_89/freeze','obj-sm_89/reference','obj-sm_89/conserve','obj-sm_89/gradient','pressure.cu','freeze.py','rank.py','rotate.py','score.py','run.sh']:
    for split in (['train_aug','valid','teacher-test','close_test'] if '{split}' in pat else ['']):
        for file in sorted(Path('.').glob(pat.format(split=split))):
            manifest['inputs'][str(file)] = digest(file)
for cmd in sorted(Path('.').glob('*/command')):
    folder = cmd.parent
    tag = folder.name
    manifest['guards'][tag] = (folder/'guard').read_text().splitlines()
    logs = (folder/'run.log').read_text().splitlines() if (folder/'run.log').exists() else []
    command = cmd.read_text().strip()
    if list(folder.glob('*.loupt')):
        if 'I6_CONSTANT' in command:
            lines = (folder/(tag+'.loupt')).read_text().splitlines()
            offset = next(i+1 for i, row in enumerate(lines) if row.startswith('params '))
            wx = offset+int(next(row.split()[1] for row in lines if row.startswith('Wx ')))
            bx = offset+int(next(row.split()[1] for row in lines if row.startswith('bx ')))
            rms = [statistics.mean(float(x)**2 for x in lines[wx+32*c:wx+32*(c+1)])**.5 for c in range(2)]
            mask = sum((1<<c) for c in range(2) if rms[c]==0)
            assert mask == int(re.search('I6_CONSTANT=(\\d+)',command)[1])
        rec = {'command':command,'sha256':{p.name:digest(p) for p in sorted(folder.glob('*.loupt'))}}
        if 'I6_CONSTANT' in command:
            rec.update(Wx_rms=rms, bx=list(map(float,lines[bx:bx+4])))
        result = read_json(logs, 'RESULT ')
        if result:
            rec['training'] = result[0]
        if (folder/'delta').exists():
            rec['calibration'] = next(s for s in logs if s.startswith('tail:'))
        manifest['models'][tag] = rec
    if (folder/'metrics').exists():
        manifest['scores'][tag] = read_json((folder/'metrics').read_text().splitlines(), '')
    if (folder/'rotation').exists():
        record = {'command':command, 'rotation':json.loads((folder/'rotation').read_text()),
                  'grad':(folder/'gradient').read_text().splitlines()[-1]}
        for split in ('valid','close_test'):
            record[split] = read_json((folder/split).read_text().splitlines(), 'FD ')[0]
        manifest['fd'][tag] = record
    if 'compute-sanitizer' in command:
        manifest['memcheck'][tag] = next(s for s in logs if 'ERROR SUMMARY' in s)
        continue
    records = read_json(logs,'RESULT_WS_MD ')
    if not records:
        continue
    samples = [list(map(float,s.split()[1:])) for s in logs if s.startswith('I6_NVE ')]
    if samples:
        last = records[0]
        assert last['steps'] == samples[-1][0]
        times = [s[0]*last['dt']/1000 for s in samples]
        mean_time = statistics.mean(times)
        slope = sum((t-mean_time)*s[1] for t,s in zip(times,samples))/sum((t-mean_time)**2 for t in times)
        one = [s[1] for t,s in zip(times,samples) if t<=1.]
        manifest['nve'][last['name']] = dict(N=last['N'], steps=last['steps'], dt=last['dt'],
            start=last['T_start'], end=last['T_end'], stride=samples[0][0],
            command=command, step0_rms_mev=last['step0_rms_mev'], pack=next(s for s in logs if s.startswith('I6_WS ')),
            first_ps_delta=one[-1], first_ps_sampled_peak=max(map(abs,one)), slope_per_ps=slope,
            peak_step=max(samples,key=lambda s:abs(s[1]))[0],
            delta_trace=[s[1] for s in samples], kelvin_trace=[s[2] for s in samples],
            endpoint_delta=samples[-1][1], sampled_max_abs=max(abs(s[1]) for s in samples),
            min_delta=min(s[1] for s in samples),max_delta=max(s[1] for s in samples),
            outer=last['n_outer'], l2=last['n_l2'], inner=last['n_inner'])
    else:
        names = [r['name'] for r in records]
        assert len(names)==8 and names == [names[i] for i in [0,1,1,0,1,0,0,1]]
        packs = [int(s.split()[1][4:]) for s in logs if s.startswith('I6_WS ')]
        assert len(packs)==8 and all(r['graph']==1 and r['N']==331776 and r['n_outer']>0 for r in records)
        assert packs == [16 if n in ('rank48','rank50p','ir16','fit1') else 20 for n in names]
        values = [r['whole_md_ns'] for r in records]
        manifest['md'][tag]=dict(command=command, order=names, pack=packs, steps=records[0]['steps'],
            min_leg_s=min(r['whole_md_ns']*r['N']*r['steps']*1.e-9 for r in records),
            mean={k:statistics.mean(v for n,v in zip(names,values) if k==n) for k in sorted(set(names))},
            ns=values, outer=[r['n_outer'] for r in records], end_delta=[r['dE_mev_pa'] for r in records],
            inner=[r['n_inner'] for r in records], l2=[r['n_l2'] for r in records],
            step0_rms_mev=[r['step0_rms_mev'] for r in records])
manifest['comparison'] = {}
for control in ('base','fit2'):
    blocks = [manifest['md'][control+'_'+suffix] for suffix in ('first','last')]
    assert all(r['min_leg_s'] >= 3 for r in blocks)
    assert blocks[0]['order'][:2] == blocks[1]['order'][1::-1]
    a, b = [statistics.mean(r['mean'][k] for r in blocks) for k in (control,'fit1')]
    manifest['comparison'][control] = dict(control_ns=a, fit1_ns=b, time_reduction_pct=100*(1-b/a))
print(json.dumps(manifest, indent=2, allow_nan=False))
