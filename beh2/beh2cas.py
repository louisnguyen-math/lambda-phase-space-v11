import numpy as np, time
from pyscf import gto, scf, fci, mcscf
from beh2 import geom
def solve(x,ncas=12,basis='6-31g**',nr=4,mo_guess=None):
    mol=gto.M(atom=geom(x),unit='Bohr',basis=basis,symmetry=False,verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-10; mf.max_cycle=200; mf.level_shift=0.3; mf.run()
    mc=mcscf.CASCI(mf,ncas,4); mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0,shift=0.5)
    mc.fcisolver.nroots=nr; mc.fcisolver.conv_tol=1e-11; mc.verbose=0; mc.kernel()
    return mol,mf,np.array(mc.e_tot),[np.array(c) for c in mc.ci],mc.mo_coeff,ncas
if __name__=='__main__':
    for x in (2.0,2.5):
        t=time.time(); e=solve(x)[2]; print(x,'CAS(4,12) gaps eV',np.round((e[1:]-e[0])*27.2114,3),f'{time.time()-t:.1f}s')
