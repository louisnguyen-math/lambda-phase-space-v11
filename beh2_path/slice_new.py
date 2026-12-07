"""BeH2 symmetric-seam slice: coordinate q = asymmetric displacement of both H along -y (bohr), Be clamped, M_q = 2 m_H.
Seam (C2v) at x_c, s_c, q=0. Offset ds along s fixes the gap. CAS(4,12)/6-31G**, NR singlets, translation coupling Gamma' only."""
import numpy as np, sys
from pyscf import gto, scf, fci, mcscf
from pyscf.fci import addons
mH=1.007825*1822.888486; MQ=2*mH
import os
XC=float(os.environ.get("XC","2.54150")); YC=float(os.environ.get("YC","1.37091"))
TQ=np.array([0.0,-1.0,0.0])
def geom(q,ds): x=XC; y=YC+ds; return f'Be 0 0 0; H {x} {y-q} 0; H {x} {-y-q} 0'
def solve(q,ds,nr=4):
    mol=gto.M(atom=geom(q,ds),unit='Bohr',basis='6-31g**',verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-11; mf.level_shift=0.3; mf.max_cycle=300; mf.run()
    mc=mcscf.CASCI(mf,12,4); mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0,shift=0.5)
    mc.fcisolver.nroots=nr; mc.fcisolver.conv_tol=1e-12; mc.verbose=0; mc.kernel()
    return mol,np.array(mc.e_tot),[np.array(c) for c in mc.ci],mc.mo_coeff
def aolab(mol):
    lab=[]
    for i in range(mol.nbas): lab+=[mol.bas_atom(i)]*((2*mol.bas_angular(i)+1)*mol.bas_nctr(i))
    return np.array(lab)
def gq(mol):
    nab=-mol.intor('int1e_ipovlp'); lab=aolab(mol); G=0
    for A in (1,2):
        th=(lab==A).astype(float); W=th[:,None]+th[None,:]
        for k in range(3): G=G+TQ[k]*(-0.5*nab[k]*W)
    return G
def smat(C,c,nr,G):
    Ca=C[:,1:13]; M=np.zeros((nr,nr))
    for i in range(nr):
        for j in range(nr):
            if i!=j: M[i,j]=np.einsum('pq,qp->',Ca.T@G@Ca,fci.direct_spin1.trans_rdm1(c[i],c[j],12,(2,2)))
    return M
def point(q,ds,h=1e-4,nr=4):
    mol,e,c,C=solve(q,ds,nr); G=smat(C,c,nr,gq(mol)); D={}; Eg=[];Gg=[]
    for sgn in (1,-1):
        molp,ep,cp,Cp=solve(q+sgn*h,ds,nr)
        for cross in (True,False):
            S=gto.intor_cross('int1e_ovlp',mol,molp) if cross else mol.intor('int1e_ovlp')
            cc=(C[:,0]@S@Cp[:,0])**2; Sa=C[:,1:13].T@S@Cp[:,1:13]
            O=np.array([[cc*addons.overlap(c[i],cp[j],12,(2,2),Sa) for j in range(nr)] for i in range(nr)])
            if cross:
                sg=np.sign(np.diag(O)); sg[sg==0]=1; cpa=[cp[j]*sg[j] for j in range(nr)]
                Eg.append(ep); Gg.append(smat(Cp,cpa,nr,gq(molp)))
            D[(sgn,cross)]=O*sg[None,:]
    return dict(E=e,G=G,Dmov=(D[(1,True)]-D[(-1,True)])/(2*h),Dfix=(D[(1,False)]-D[(-1,False)])/(2*h),
                dE=(Eg[0]-Eg[1])/(2*h),dG=(Gg[0]-Gg[1])/(2*h))
def zeta2(o,k=0,l=1):
    Dl=(o['E'][l]-o['E'][k])/2; return abs(o['G'][k,l]*o['Dmov'][k,l])/(MQ*Dl)
if __name__=='__main__':
    for ds in (0.1,0.03,0.01,0.003,0.001):
        o=point(0.0,ds)
        print(f'ds={ds:7.4f}  gap {(o["E"][1]-o["E"][0])*27.2114:.5f} eV  gamma01 {o["G"][0,1]:+.4f}  d01(mov) {o["Dmov"][0,1]:+.2f} (fix {o["Dfix"][0,1]:+.2f})  zeta2 {zeta2(o):.3e}',flush=True)
