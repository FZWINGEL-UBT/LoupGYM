"""Trained-weight diagnostics only. None of these fixtures enter optimization."""
from pathlib import Path
import json
import re
import struct
import subprocess as sp
import sys

import numpy as np

parent=Path('/mnt/homes/zwingel/shell_water17')
if not parent.is_dir():
    parent=Path(__file__).resolve().parents[3]/'tools/pareto/shell_water'
sys.path.insert(0, str(parent))
from stage import frames, writeframe


def fixtures(out):
    header, rows = next(frames(Path('data/torque.xyz')))
    x = np.array([s.split()[1:4] for s in rows], float)
    with out.with_suffix('.xyz').open('w') as stream:
        for name, length in [('ordinary', .96), ('taper', 1.20), ('under', 1.43), ('boundary', 1.32),
                             ('plateau', 1.10), ('over', .96), ('zero', 1.48), ('outer', .96)]:
            v = x.copy()
            v[1] = v[0] + (x[1]-x[0])*(length/.96)
            if name == 'over':
                v[4] = v[0]+[0, 1.185, -.16]
            if name == 'zero':
                v[2] = v[0]+(x[2]-x[0])*(length/.96)
            if name == 'outer':
                # Rim of one arm's 4.8-A cubic, the other outside.
                v[3:,0] += np.sqrt(4.8**2-(x[1,2]-x[0,2])**2)+x[1,0]-x[3,0]
            def row(s, a):
                fields=s.split()
                return ' '.join([fields[0],*map(str,a),*fields[4:]])+'\n'
            writeframe(stream, re.sub('frame_id=\\S+', 'frame_id='+name, header),
                       [row(s,a) for s,a in zip(rows,v)])


def load(model):
    contents = model.read_bytes()
    magic, species, width, mode, R, L, taper, offset = struct.unpack_from('<4s3i4d', contents)
    assert magic==b'ARM1' and species==2 and mode in range(30,43)
    stride=120+75+23+66*width+1
    p=np.frombuffer(contents,dtype='<f4',offset=48,count=2*stride).reshape(2,stride)
    return mode, contents, p


def kill_plane(out, model):
    mode, raw, _ = load(model)
    assert mode in (35,36,39,41,42)
    ck = out/'without-plane.shl'
    ck.write_bytes(raw[:12]+struct.pack('<i',38 if mode in (39,41) else mode-2)+raw[16:])
    return ck


def torque(out, model):
    mode, _, p=load(model)
    files={'deployed':out/'torque.tsv'}
    if mode in (35,36,39,41,42):
        files['without_plane']=out/'without-plane.tsv'
        sp.run([out/'shell','dump',kill_plane(out,model),'data/torque.xyz',files['without_plane']], check=True)
    xyz=[]
    cases=['roll_4.1','roll_4.55','twist_4.1','twist_4.55']
    for i,(h,rows) in enumerate(frames(Path('data/torque.xyz'))):
        assert 'frame_id='+cases[i//64]+'_'+str(i%64)+' ' in h
        xyz.append([s.split()[1:4] for s in rows])
    x=np.array(xyz,float)
    def tau(F):
        return 1000*np.cross(x[:,:3]-x[:,:1],F[:,:3]).sum(1)[:,2].reshape(4,64)
    data={}
    for key, file in files.items():
        raw=np.loadtxt(file).reshape(256,6,12)
        data[key]=tau(raw[:,:,3:6]);data['teacher']=tau(raw[:,:,9:])
        if key=='deployed':data['fp64']=tau(raw[:,:,6:9])
    if 'without_plane' in data:
        data['plane_delta']=data['deployed']-data['without_plane']
    phase=np.arange(64)*np.pi/64
    def series(v,t):
        return dict(sin2=v@np.sin(2*phase)/32, sin4=v@np.sin(4*phase)/32,
                    vs_teacher_rms=np.mean((v-t)**2)**.5)
    return {name:{k:series(v[i],data['teacher'][i]) for k,v in data.items()} for i,name in enumerate(cases)}


def mask(out, model):
    mode, raw, p=load(model)
    spec={'intact':model}
    if mode in (35,36,39,41,42):spec['without_plane']=kill_plane(out,model)
    if mode in (34,36):
        ck=out/'without-H.shl'
        ck.write_bytes(raw[:12]+struct.pack('<i',mode-1)+raw[16:]);spec['without_H_sender']=ck
    if mode>=31:
        for name, ix in [('common',[0,1,2,3]), ('contrast',[7,8,9]), ('stretch',[7]), ('direction',[8]), ('square',[9])]:
            if mode==32 and name!='common':continue
            v=p.copy();v[1,np.array(ix)+120]=0
            if mode>=38 and name=='common':v[1,134:166]=0
            ck=out/(name+'.shl');ck.write_bytes(raw[:48]+v.tobytes()+raw[48+v.nbytes:]);spec['without_'+name]=ck
    if mode>=38:
        v=p.copy();v[1,134:166]=0
        ck=out/'fixed-common.shl';ck.write_bytes(raw[:48]+v.tobytes()+raw[48+v.nbytes:])
        spec['without_common_gates']=ck
    results={}
    for name,file in spec.items():
        score=sp.check_output([out/'shell','score',file,'data/valid.xyz'],text=True)
        results[name]={k:float(v) for k,v in re.findall(r'(\w+)=([-.0-9e+]+)',score)}
    results['parameters']=p[1,120:134].tolist()
    if mode in (35,36,39,41,42):
        a=float(p[1,130])
        results['axis_prefactor_eV_A4']=.0002*a if mode>=41 else .002*(np.sqrt(1+a*a)+a)
    return results


if __name__=='__main__':
    out, op=Path(sys.argv[1]),sys.argv[2]
    if op=='fixtures':fixtures(out)
    else:
        result={'torque':torque,'mask':mask}[op](out,Path(sys.argv[3]))
        print(json.dumps(result,indent=2,allow_nan=False))
