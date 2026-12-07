import numpy as np
from scipy.optimize import minimize
from pyscf import gto, scf, fci, mcscf
def geom3(x,s,a): return f'Be 0 0 0; H {x} {1.344+s-a*x} 0; H {x} {-1.344-s-a*x} 0'
def gap(v,nr=3):
    x,s,a=v
    mol=gto.M(atom=geom3(x,s,a),unit='Bohr',basis='6-31g**',verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-10; mf.level_shift=0.3; mf.max_cycle=200; mf.run()
    mc=mcscf.CASCI(mf,12,4); mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0,shift=0.5)
    mc.fcisolver.nroots=nr; mc.fcisolver.conv_tol=1e-12; mc.verbose=0; mc.kernel()
    return mc.e_tot[1]-mc.e_tot[0]
if __name__=='__main__':
    best=None
    for start in ([1.9,-0.2,0.46],[1.9,-0.2,0.3],[1.9,-0.2,0.6],[2.1,0.0,0.2]):
        r=minimize(gap,start,method='Nelder-Mead',options={'xatol':1e-5,'fatol':1e-9,'maxfev':400})
        print('start',start,'-> gap %.5f eV at x=%.4f s=%.4f a=%.4f'%(r.fun*27.2114,*r.x),flush=True)
        if best is None or r.fun<best.fun: best=r
    np.save('seam.npy',best.x)
