"""Appendix D: all-electron full CI check at R=6 a0 (~1 min)"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, time, sys
from pyscf import gto, scf, fci
from pyscf.fci import addons
BASIS='aug-cc-pvdz'
def build(R):
    return gto.M(atom=f'Li 0 0 0; H 0 0 {R}', unit='Bohr', basis=BASIS, symmetry='C2v', verbose=0)
def solve(R):
    mol=build(R); mf=scf.RHF(mol).run()
    cis=fci.direct_spin0_symm.FCI(mol); cis.wfnsym='A1'; cis.nroots=2
    
    from pyscf import mcscf
    norb=mf.mo_coeff.shape[1]
    h1=mf.mo_coeff.T@mf.get_hcore()@mf.mo_coeff
    from pyscf import ao2mo
    eri=ao2mo.kernel(mol,mf.mo_coeff)
    orbsym=mf.get_orbsym() if hasattr(mf,'get_orbsym') else scf.hf_symm.get_orbsym(mol,mf.mo_coeff)
    e,c=cis.kernel(h1,eri,norb,(2,2),ecore=mol.energy_nuc(),orbsym=orbsym)
    return mol,mf,e,c
def gam_ops(mol):
    ip=mol.intor('int1e_ipovlp')  # <d mu|nu>
    nab=-ip                         # <mu|d nu>
    lab=np.array([mol.bas_atom(i) for i in range(mol.nbas) for _ in range(mol.bas_len_cart(i) if mol.cart else (2*mol.bas_angular(i)+1)*mol.bas_nctr(i))])
    G=[]
    for A in range(2):
        th=(lab==A).astype(float)
        G.append(-0.5*nab[2]*(th[:,None]+th[None,:]))
    return G
def ovl(molA,CA,molB,CB,cross=True):
    S=gto.intor_cross('int1e_ovlp',molA,molB) if cross else molA.intor('int1e_ovlp')
    return CA.T@S@CB
mLi,mH,mD,mT=7.016003,1.007825,2.014102,3.016049
amu=1822.888486
def mu(mA,mB): return mA*mB/(mA+mB)*amu
Rs=np.array([6.0]); dR=0.01
out=[]
for R in Rs:
    t=time.time()
    mol,mf,e,c=solve(R); norb=mf.mo_coeff.shape[1]
    tdm=fci.direct_spin1.trans_rdm1(c[0],c[1],norb,(2,2))   # dm[p,q]=<0|q+ p|1>
    G=gam_ops(mol); C=mf.mo_coeff
    gA=[np.einsum('pq,qp->',C.T@g@C,tdm) for g in G]   # <0|Gamma_A|1>
    ds={}
    for cross in (True,False):
        vals=[]
        for s in (+1,-1):
            molp,mfp,ep,cp=solve(R+s*dR)
            So=ovl(mol,C,molp,mfp.mo_coeff,cross)
            # align phases
            for k in range(2):
                if addons.overlap(c[k],cp[k],norb,(2,2),So)<0: cp[k]=-cp[k]
            vals.append(addons.overlap(c[0],cp[1],norb,(2,2),So))
        ds[cross]=(vals[0]-vals[1])/(2*dR)
    row=[R,e[0],e[1],gA[0],gA[1],ds[True],ds[False]]
    out.append(row); print(' '.join(f'{x: .6e}' for x in row),f'{time.time()-t:.1f}s',flush=True)
print('FCI gap',out[0][2]-out[0][1],'d',out[0][5])
