"""BeH2 path slice: energies, path-projected translation coupling Gamma' (Tao et al. 2024, ETF), derivative couplings.
CAS(4,12)/6-31G**, 4 singlet states, Be clamped; path tangent t=(1,-0.46,0) for both H. Units: bohr, hartree."""
import numpy as np, sys, time
from pyscf import gto, fci
from pyscf.fci import addons
from beh2cas import solve
T=np.array([1.0,-0.46,0.0]); NR=4
def aolab(mol):
    lab=[]
    for i in range(mol.nbas): lab+=[mol.bas_atom(i)]*((2*mol.bas_angular(i)+1)*mol.bas_nctr(i))
    return np.array(lab)
def gamma_path(mol):
    nab=-mol.intor('int1e_ipovlp'); lab=aolab(mol); G=0
    for A in (1,2):                      # the two H atoms move along T; Be (atom 0) clamped
        th=(lab==A).astype(float); W=th[:,None]+th[None,:]
        for a in range(3): G=G+T[a]*(-0.5*nab[a]*W)
    return G                             # AO matrix of t.(Gamma'_H1+Gamma'_H2), real antisymmetric
def state_matrix(Ca,c,na,G):
    M=np.zeros((NR,NR))
    for i in range(NR):
        for j in range(NR):
            if i!=j:
                t=fci.direct_spin1.trans_rdm1(c[i],c[j],na,(2,2)); M[i,j]=np.einsum('pq,qp->',Ca.T@G@Ca,t)
    return M
def point(x,dx=0.005):
    mol,mf,e,c,C,na=solve(x); core=C[:,:1]; Ca=C[:,1:1+na]
    G=state_matrix(Ca,c,na,gamma_path(mol))
    out={'E':e,'G':G}; Dm={}; disp={}
    for s in (1,-1):
        molp,mfp,ep,cp,Cp,_=solve(x+s*dx); Cap=Cp[:,1:1+na]
        for cross in (True,False):
            S=gto.intor_cross('int1e_ovlp',mol,molp) if cross else mol.intor('int1e_ovlp')
            cc=(core[:,0]@S@Cp[:,0])**2; Sa=Ca.T@S@Cap
            O=np.array([[cc*addons.overlap(c[i],cp[j],na,(2,2),Sa) for j in range(NR)] for i in range(NR)])
            if cross:
                sg=np.sign(np.diag(O)); sg[sg==0]=1      # align phases of displaced states to x
                cpa=[cp[j]*sg[j] for j in range(NR)]
                disp[s]=(ep,state_matrix(Cap,cpa,na,gamma_path(molp)),np.abs(np.diag(O)).min())
            Dm[(s,cross)]=O*sg[None,:]
    for cross in (True,False):
        out['D_'+('mov' if cross else 'fix')]=(Dm[(1,cross)]-Dm[(-1,cross)])/(2*dx)
    out['dE']=(disp[1][0]-disp[-1][0])/(2*dx); out['dG']=(disp[1][1]-disp[-1][1])/(2*dx)
    out['minover']=min(disp[1][2],disp[-1][2])
    return out
if __name__=='__main__':
    xs=np.round(np.arange(float(sys.argv[1]),float(sys.argv[2])+1e-9,float(sys.argv[3])),4); res=[]
    for x in xs:
        t=time.time(); o=point(x); res.append((x,o))
        print(f'{x:.3f} gap01 {(o["E"][1]-o["E"][0])*27.2114:.4f} eV  G01 {o["G"][0,1]:+.4f}  Dmov01 {o["D_mov"][0,1]:+.3f}  Dfix01 {o["D_fix"][0,1]:+.3f}  minover {o["minover"]:.3f} {time.time()-t:.1f}s',flush=True)
    np.save(f'scan_{sys.argv[1]}_{sys.argv[2]}.npy',np.array(res,dtype=object),allow_pickle=True)
