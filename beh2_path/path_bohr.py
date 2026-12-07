"""Purvis-Bartlett path in bohr (Duston et al. 2025, Eq. 20): Be (0,0,0); H (x, +-(2.540-0.46x), 0).
CAS(4,12)/6-31G** singlets by C2v irrep, Be 1s frozen (same model as v9)."""
import numpy as np, sys
from pyscf import gto, scf, fci, mcscf
def run(x,nr=3):
    y=2.540-0.46*x
    mol=gto.M(atom=f'Be 0 0 0; H {x} {y} 0; H {x} {-y} 0',unit='Bohr',basis='6-31g**',symmetry=True,verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-10; mf.level_shift=0.3; mf.max_cycle=200; mf.run()
    out=[]
    for ir in mol.irrep_name:
        mc=mcscf.CASCI(mf,12,4); mc.fcisolver.wfnsym=ir; mc.fcisolver.nroots=nr
        mc.fcisolver=fci.addons.fix_spin_(mc.fcisolver,ss=0,shift=0.5); mc.verbose=0
        try: e=np.atleast_1d(mc.kernel()[0])
        except Exception as err: continue
        out+= [(float(v),ir) for v in e]
    out.sort(); return out
if __name__=='__main__':
    for x in np.arange(float(sys.argv[1]),float(sys.argv[2])+1e-9,float(sys.argv[3])):
        o=run(x); e0=o[0][0]
        print(f'{x:.3f} '+'  '.join(f'{ir}:{(e-e0)*27.2114:.3f}' for e,ir in o[:5]),flush=True)
