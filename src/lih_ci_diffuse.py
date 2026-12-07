"""LiH, five states with added diffuse functions (outer ionic-Rydberg crossings)."""
import numpy as np, sys, time
from pyscf import gto, scf, fci, mcscf
from pyscf.fci import addons
import lih_ci as lih2
NR=5
def basis():
    b={'Li':gto.basis.load('aug-cc-pvdz','Li')+[[0,[0.0035,1.]],[0,[0.0012,1.]],[1,[0.0030,1.]],[1,[0.0010,1.]]],
       'H': gto.basis.load('aug-cc-pvdz','H')+[[0,[0.009,1.]],[1,[0.02,1.]]]}
    return b
B=basis()
def solve(R):
    mol=gto.M(atom=f'Li 0 0 0; H 0 0 {R}',unit='Bohr',basis=B,symmetry='C2v',verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-11; mf.level_shift=0.2; mf.max_cycle=200; mf.run()
    n=mf.mo_coeff.shape[1]
    mc=mcscf.CASCI(mf,n-1,2); mc.fcisolver=fci.direct_spin0_symm.FCI(mol)
    mc.fcisolver.wfnsym='A1'; mc.fcisolver.nroots=NR; mc.verbose=0; mc.kernel()
    return mol,mf,np.array(mc.e_tot),[np.array(x) for x in mc.ci],mc.mo_coeff
def pair(R,i,j,dR=0.002):
    mol,mf,e,c,C=solve(R); Ca=C[:,1:]; na=Ca.shape[1]
    G=lih2.gam_ops(mol); t=fci.direct_spin1.trans_rdm1(c[i],c[j],na,(1,1))
    g=[np.einsum('pq,qp->',Ca.T@GA@Ca,t) for GA in G]
    d={}
    for cross in (True,False):
        v=[]
        for s in (1,-1):
            molp,mfp,ep,cp,Cp=solve(R+s*dR)
            S=gto.intor_cross('int1e_ovlp',mol,molp) if cross else mol.intor('int1e_ovlp')
            core=(C[:,0]@S@Cp[:,0])**2; Sa=Ca.T@S@Cp[:,1:]
            for k in range(NR):
                if addons.overlap(c[k],cp[k],na,(1,1),Sa)<0: cp[k]=-cp[k]
            v.append(core*addons.overlap(c[i],cp[j],na,(1,1),Sa))
        d[cross]=(v[0]-v[1])/(2*dR)
    return e,g,d[True],d[False]
if __name__=='__main__':
    t=time.time()
    for R in np.arange(8,34.1,1.0):
        mol,mf,e,c,C=solve(R); print(f'{R:5.1f}',' '.join(f'{x:.6f}' for x in e-e[0]), f'{e[0]:.6f}',flush=True)
    print(time.time()-t)
