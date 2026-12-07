import numpy as np
from scipy.optimize import minimize
import beh2, beh2cas
def geom2(x,s): return f'Be 0 0 0; H {x} {1.344+s-0.46*x} 0; H {x} {-1.344-s-0.46*x} 0'
beh2.geom=geom2   # patched below via wrapper
from pyscf import gto, scf, fci, mcscf
def gap(v):
    x,s=v
    mol=gto.M(atom=geom2(x,s),unit='Bohr',basis='6-31g**',verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-10; mf.level_shift=0.3; mf.max_cycle=200; mf.run()
    mc=mcscf.CASCI(mf,12,4); mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0,shift=0.5)
    mc.fcisolver.nroots=3; mc.fcisolver.conv_tol=1e-12; mc.verbose=0; mc.kernel()
    return mc.e_tot[1]-mc.e_tot[0]
for s in (-0.2,-0.1,0.0,0.1,0.2):
    r=minimize(lambda x: gap((x[0],s)),[2.1],method='Nelder-Mead',options={'xatol':1e-4,'fatol':1e-8})
    print(f's={s:+.2f}: min gap {r.fun*27.2114:.4f} eV at x={r.x[0]:.4f}',flush=True)
