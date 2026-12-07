"""BeH2 along the path of Bian et al. (arXiv:2506.15994, Eq. 60): Be (0,0,0); H (x, +-1.344 - 0.46x, 0). Units assumed bohr.
Frozen Be 1s; exact CI of the 4 valence electrons (A' singlets, Cs)."""
import numpy as np, sys
from pyscf import gto, scf, fci, mcscf
BASIS='6-31g**'; NR=4
def geom(x):
    return f'Be 0 0 0; H {x} {1.344-0.46*x} 0; H {x} {-1.344-0.46*x} 0'
def solve(x,basis=BASIS,nr=NR):
    mol=gto.M(atom=geom(x),unit='Bohr',basis=basis,symmetry=False,verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-10; mf.max_cycle=200; mf.level_shift=0.3; mf.run()
    n=mf.mo_coeff.shape[1]
    mc=mcscf.CASCI(mf,n-1,4); mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0,shift=0.5)
    mc.fcisolver.nroots=nr; mc.fcisolver.conv_tol=1e-10; mc.verbose=0; mc.kernel()
    return mol,mf,np.array(mc.e_tot),[np.array(c) for c in mc.ci],mc.mo_coeff
if __name__=='__main__':
    import time
    for x in np.arange(0.0,5.01,0.5):
        t=time.time(); mol,mf,e,c,C=solve(x)
        print(f'{x:4.1f}  E0 {e[0]:.6f}  gaps(eV) '+' '.join(f'{(e[k]-e[0])*27.2114:.3f}' for k in range(1,NR)),f' {time.time()-t:.1f}s',flush=True)
