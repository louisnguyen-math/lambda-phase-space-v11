"""LiH: frozen-core valence CI (aug-cc-pVDZ), translation coupling Gamma', derivative couplings by wavefunction overlaps."""
import numpy as np, time, sys
from pyscf import gto, scf, fci, mcscf
from pyscf.fci import addons
BASIS='aug-cc-pvdz'
NR=3
def solve(R):
    mol=gto.M(atom=f'Li 0 0 0; H 0 0 {R}',unit='Bohr',basis=BASIS,symmetry='C2v',verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-11; mf.run()
    n=mf.mo_coeff.shape[1]
    mc=mcscf.CASCI(mf,n-1,2); mc.fcisolver=fci.direct_spin0_symm.FCI(mol)
    mc.fcisolver.wfnsym='A1'; mc.fcisolver.nroots=NR; mc.verbose=0
    mc.kernel()
    return mol,mf,np.array(mc.e_tot),[np.array(x) for x in mc.ci],mc.mo_coeff
def aolab(mol):
    lab=[]
    for i in range(mol.nbas):
        lab+= [mol.bas_atom(i)]*((2*mol.bas_angular(i)+1)*mol.bas_nctr(i))
    return np.array(lab)
def gam_ops(mol):
    nab=-mol.intor('int1e_ipovlp')[2]; lab=aolab(mol)
    return [-0.5*nab*((lab==A)[:,None]+(lab==A)[None,:]) for A in range(2)]
def scan(Rs,dR=0.005):
    rows=[]
    for R in Rs:
        mol,mf,e,c,C=solve(R); Ca=C[:,1:]; na=Ca.shape[1]
        G=gam_ops(mol); g={}
        for (i,j) in ((0,1),(1,2),(0,2)):
            t=fci.direct_spin1.trans_rdm1(c[i],c[j],na,(1,1))
            g[(i,j)]=[np.einsum('pq,qp->',Ca.T@GA@Ca,t) for GA in G]
        d={}
        for cross in (True,False):
            v={k:[] for k in ((0,1),(1,2),(0,2))}
            for s in (1,-1):
                molp,mfp,ep,cp,Cp=solve(R+s*dR)
                S=gto.intor_cross('int1e_ovlp',mol,molp) if cross else mol.intor('int1e_ovlp')
                core=(C[:,0]@S@Cp[:,0])**2
                Sa=Ca.T@S@Cp[:,1:]
                for k in range(NR):
                    if addons.overlap(c[k],cp[k],na,(1,1),Sa)<0: cp[k]=-cp[k]
                for (i,j) in v: v[(i,j)].append(core*addons.overlap(c[i],cp[j],na,(1,1),Sa))
            for k in v: d[(k,cross)]=(v[k][0]-v[k][1])/(2*dR)
        row=[R,*e]
        for k in ((0,1),(1,2),(0,2)): row+= [*g[k], d[(k,True)], d[(k,False)]]
        rows.append(row)
        print(f'{R:6.2f}',' '.join(f'{x: .5e}' for x in row[1:]),flush=True)
    return np.array(rows)
if __name__=='__main__':
    t=time.time(); r=scan([6.0]); print(time.time()-t)
