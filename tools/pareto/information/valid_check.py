"""Independent kit cross-check of all frozen validation targets, no fitting."""
from multiprocessing import Pool
import sys
import numpy as np
from study import dataset, require
from valid_fields import H

sys.path.insert(0,'../loupi_kit17/kit')
import proxy


def tapered(z,x,L,w):
    i,_,r=proxy.edges(x,L,4.8)
    t=np.clip((np.linalg.norm(r,axis=1)-3.3)/.3,0.,1.)
    win=t**3*(10+t*(-15+6*t))
    f,p,_,_=proxy.eval_model(z,x,L,w,return_fields=True)
    return proxy.put(len(x),i,np.column_stack((f,p))*win[:,None])


def evaluate(args):
    (x,cell,_),v=args
    L=cell[0,0]
    require(np.allclose(cell,L*np.eye(3)), 'external evaluator requires cubic cells')
    w=proxy.params()
    z=np.tile([1,0,0],len(x)//3)
    calc=tapered(z,x,L,w)
    dv=(tapered(z,x+H*v,L,w)-tapered(z,x-H*v,L,w))/(2*H)
    return calc,dv


def main():
    if sys.argv[1]=='external':
        with Pool(8) as pool:
            result=pool.map(evaluate,zip(dataset('valid')[2],np.load('valid_dir.npy')))
        np.save('valid_kit.npy',np.array(result))
        return
    calc,dv=np.load('valid_kit.npy').transpose(1,0,2,3)
    fields=np.load('valid_outer.npy')
    jvp=np.load('valid_outer_jvp.npy')
    primal=abs(calc-fields).max()
    relative=np.linalg.norm(dv-jvp)/np.linalg.norm(jvp)
    print('kit all 30 max_abs_field',primal,'relative JVP L2 vs central',relative)
    require(primal<1.e-9 and relative<1.e-5,'kit field parity failed')


if __name__=='__main__':main()
