"""Run from the local .stage directory after fetch of guarded NFS results.

cd .stage; python ../receipt.py > ../receipt.json
Only non-timing CPU reads. Raw guards/timing legs come from workstation.py.
"""
from hashlib import sha256
from pathlib import Path
import json
import statistics
import runpy
import zipfile

from probes import load, parent

summary=runpy.run_path(str(parent/'receipt.py'))
kv,score,logs=(summary[name] for name in ('kv','score','logs'))


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def read(file):
    return json.loads(Path(file).read_text())


def experiment(mode,seed,archive):
    d=Path('w'+str(mode) if seed==42 else 's44m'+str(mode))
    ck=d/'model.shl';key=ck.as_posix()
    model=digest(ck);binary='band' if mode>=40 else 'masked'
    assert load(ck)[0]==mode and model==(d/'model.sha256').read_text().split()[0]
    assert digest(binary)==(d/'input.sha256').read_text().split()[0]
    archive.writestr(zipfile.ZipInfo(key),ck.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    fit=logs(d,'fit');status=kv(fit[0]);best=min([kv(s) for s in fit[1:] if 'epoch=' in s],key=lambda s:s['F'])
    assert status['mode']==mode and status['seed']==seed and status['close_scale']==3 and status['epochs']==35
    assert kv(fit[-1])['steps']==35*540
    valid=score(d,'valid');assert abs(valid['F']-best['F'])<.005
    result=dict(binary=binary,checkpoint=key,checkpoint_sha256=model,settings=status,best_epoch=best['epoch'],valid=valid,
                train_close=score(d,'train_close'),curve=[kv(s) for s in fit[1:] if 'epoch=' in s])
    p=load(ck)[2][1]
    if mode in (35,36,39,41):
        a=float(p[130]);result['axis_prefactor']=.0002*a if mode==41 else .002*((1+a*a)**.5+a)
    if seed==42 and mode in (30,33,34,35,36,38,39,40,41):
        result['torque']=read(f'tq{mode}/analysis.log')
        if mode!=30:
            a=read(f'mk{mode}/ablate.log')
            assert abs(a['intact']['F']-valid['F'])<.005
            result['frozen_removal']=a
    return result


def main():
    protocol=dict(title='Water two-arm probes, ordinary joint fits; validation selection only',
        source='Loup-Information.md (17 Dec 2026) §2; isolated private transforms of shell_water SHW2 dual 19-window and its calibrated training-only core. All outputs below are ARM1, not SHW2 checkpoints.',
        home='/mnt/homes/zwingel/loupi_arms17',
        reproduce=['Copy sources here to home above. Use prior shell_exp17/src/train/shell, shell_water17 and border17/engine/loupt pinned by hashes. No other tree is modified.',
                   "On NFS: REFINE=1 ARCHS='80 86 89 120' bash build.sh masked; REFINE=2 ARCHS='80 86 89 120' bash build.sh band",
                   'For each approved workstation fit: SHELL_BIN=$PWD/masked bash run.sh fit TAG MODE 5.15 5.5 35 3 SEED; use band for modes 40–41. run.sh guards each job and rejects repeats.',
                   'Actual fits: WSL .stage populated with masked, band, their .sha256, data/ (resolve symlinks), probes.xyz from probes.py probes fixtures. ARM_BIN=masked bash local.sh TAG fit MODE 35 SEED; use band for modes 40–41. Local GPU queue only; no timing.',
                   'Same WSL invocation with NEWTAG torque TAG or NEWTAG mask TAG. Workstation: put checkpoint at TAG/model.shl then SHELL_BIN=$PWD/masked bash run.sh audit NEWTAG TAG; replace audit by moving, nve, memcheck, racecheck, or pair NEWTAG TAG CONTROL 275.',
                   'Frozen-field diagnostic: copy w38/model.shl to weights/w38.shl; python band.py weights/w38.shl; python capacity.py fit then python capacity.py native (atlas native .npy hashes below). No validation rows used in least squares.',
                   'Local inputs and raw diagnostics staged under .stage; workstation.py produces workstation.json remotely. receipt.py consumes these artifacts and writes the complete checkpoint bundle.'],
        controlled='Native C++/CUDA blocked SOAP + cautious Adam. 540 train_aug updates per epoch, 240 close at 3 vs 100 regular, identical seeds 42/44, H32, local R=5.15, outer L=5.5, 3.5 second bank. Best EMA on 30-frame validation force. Same base and schedules, no teacher-test/close_test scores and no dimer supervision.',
        probe='U_a = sum of bounded packets (q+c p·y)(1−y²/4.8²)_+³ with smooth sender weight, y=h_a−x_j. Common sum ΣwU. Weighted covariances Cov(s,U), Cov(h,U)·P, Cov(U,U) with s=h²−.94. Cov(f,g)=WΣwfg−Σwf Σwg. Quintic covalent gates on squared length, .65→.81, fall 1.10→1.32. All eligible H arms, no IDs. Zero arms gives no probe; one gives common only; third+ recompute identical formula. Gradients through arm/gates/packets/coordinates and strain; Jet differentiates the VJP.',
        axis='C=WΣw hhᵀ−(Σwh)(Σwh)ᵀ. Undirected E=k * [25.81/(9+r²)]^5 * wOO * C_i:C_j. Full k=.002(sqrt(1+θ²)+θ), initial .002. Weak k=.0002θ initialized 0 plus 3.3→3.6 annulus. Retained torque records include exact same-weight plane deletion, no reference energy fitting.',
        diagnostics='Signed closest pair and nearest intermolecular pair reported separately on TRAIN-close only; dimer failures are sampled intervals. FD probes: ordinary, taper, under-, outer gate boundary, plateau, over-, zero arm, 4.8 probe cutoff. First O and H, 9 affine, O(3), mixed force/energy/strain blocks. FP32 signed is mean error multiplied by sign of FP64 component. Movement compares fresh static to skinned graph after rebuilds.',
        validation_fields='Train linear-span diagnostics keyed by order and site/q/p columns give [full-train-subsample maximum cosine, transfer to withheld training frames], not validation. Actual validation uses frozen train coefficients. Common fits have an intercept; odd has none. JVP is one seeded Gaussian direction per validation frame, not full Jacobian. Field accuracy is not force accuracy.',
        units='F meV/Å component RMSE; E meV/atom; S meV/Å³; torque meV; axis prefactor eV/Å⁴; signed close eV/Å. MD 0.5 fs, endpoint and peak meV/atom. Local fits provide no timing credit; timings from leeloo only, whole graph with list rebuilds, SD across legs.')
    modes={30:'dual learned shell; no probe',31:'33 but charge-only extra query',32:'common + matched local stretch/variance/polar-power controls',33:'common plus odd covariance; H-conditioned O packet',34:'33 plus short explicit H (1.32→1.68 and 3.05→3.60)',35:'33 plus positive plane',36:'34 plus positive plane',37:'33 except H moments masked in extra O packet only',38:'33 plus eight-moment gates for four common responses',39:'38 plus positive plane',40:'38 with odd only replaced by 3.3–3.6 switched cubic O+wide H constants +1.7538/−.9282 fitted on training I1 fields',41:'38 plus weak sign-free annular plane'}
    out=dict(protocol=protocol,modes=modes,inputs=read('stage.json'),
             manifest={name:Path(name+'.sha256').read_text().splitlines() for name in ('masked','band','parent','oracle')},
             code={f.name:digest(f) for f in sorted(Path('..').iterdir()) if f.suffix in ('.sh','.py','.cuh')},
             field_samples=read('field_33.json'),training_capacity=read('band_w38.json'),validation_capacity=read('valid_capacity_native.json'),
             workstation=read('workstation.json'))
    assert digest('frozen.json')==out['validation_capacity']['frozen_sha256']
    out['frozen']=read('frozen.json')
    bundle=Path('../weights.zip')
    with zipfile.ZipFile(bundle,'w') as archive:
        fits={seed:{m:experiment(m,seed,archive) for m in modes} for seed in (42,44)}
    out['bundle_sha256']=digest(bundle);out['fits']=fits
    for d,info in out['workstation'].items():
        for k in info:
            if k.startswith('w') and k[1:].isdigit():assert info[k]==fits[42][int(k[1:])]['checkpoint_sha256']
    out['local_checks']={name:logs(Path(name),'check') for name in ('g37','g38','a39')}
    out['local_checks']['coordination_39']=logs(Path('a39'),'probes')
    out['local_checks']['moving_39']=logs(Path('m39'),'moving')
    out['paired_validation_delta_F']={f'{a}_to_{b}':[fits[s][b]['valid']['F']-fits[s][a]['valid']['F'] for s in (42,44)]
             for a,b in [(30,32),(32,33),(31,33),(37,33),(33,34),(33,35),(34,36),(33,38),(38,39),(38,40),(38,41)]}
    out['mean_valid_F']={k:statistics.mean(fits[seed][k]['valid']['F'] for seed in fits) for k in modes}
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':main()
