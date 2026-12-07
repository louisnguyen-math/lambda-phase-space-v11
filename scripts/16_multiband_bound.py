"""Fig. 4a,b: omitted-state bound, Eq. (Bk): random four-level tests and refitted two-state models."""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "data"))
"""Multiband bound: exact curvature of band k vs pair truncation (k,l) vs refitted two-state model."""
import numpy as np
rng=np.random.default_rng(7)
def herm(n,s=1.0):
    A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); return s*(A+A.conj().T)/2
def curv_terms(H0,HX,HP):
    E,V=np.linalg.eigh(H0); n=len(E)
    X=V.conj().T@HX@V; P=V.conj().T@HP@V
    T=np.zeros((n,n)); A=np.zeros((n,n))
    for k in range(n):
        for j in range(n):
            if j!=k:
                T[k,j]=2*np.imag(X[k,j]*P[j,k])/(E[k]-E[j])**2
                A[k,j]=2*abs(X[k,j])*abs(P[j,k])/(E[k]-E[j])**2
    return E,V,T,A
def proj_curv(Hf,z0,k,h=1e-5):
    # F_k = -i Tr(P[dX P, dP P]) by central differences; z=(X,P)
    def Pk(X,P):
        E,V=np.linalg.eigh(Hf(X,P)); v=V[:,k:k+1]; return v@v.conj().T
    X0,P0=z0; Pc=Pk(X0,P0)
    dX=(Pk(X0+h,P0)-Pk(X0-h,P0))/(2*h); dP=(Pk(X0,P0+h)-Pk(X0,P0-h))/(2*h)
    return np.real(-1j*np.trace(Pc@(dX@dP-dP@dX)))
rows=[]
for trial in range(400):
    n=4; H0=np.diag(np.sort(rng.normal(0,2,n)))+herm(n,0.3)
    HX=herm(n); HP=herm(n)
    # bring a chosen pair close to make it the dominant pair
    E,V,T,A=curv_terms(H0,HX,HP)
    k=1; l=2
    Fex=T[k].sum(); Fpair=T[k,l]; B=sum(A[k,j] for j in range(n) if j not in (k,l))
    # check against projector formula
    Hf=lambda X,P: H0+X*HX+P*HP
    Fpr=proj_curv(Hf,(0.0,0.0),k)
    # refitted two-state model: fixed basis = pair eigenvectors at z0, H_eff(z)=Q^+ H(z) Q
    Q=V[:,[k,l]]; E2,V2,T2,_=curv_terms(Q.conj().T@H0@Q,Q.conj().T@HX@Q,Q.conj().T@HP@Q)
    Frefit=T2[0].sum()
    rows.append([Fex,Fpair,B,Fpr,Frefit,abs(E[k]-E[l]),min(abs(E[k]-E[j]) for j in range(n) if j not in (k,l))])
r=np.array(rows)
print('projector check max |F_spectral - F_projector| =',np.abs(r[:,0]-r[:,3]).max())
err=np.abs(r[:,0]-r[:,1]); print('bound violations:',int(np.sum(err>r[:,2]*(1+1e-12))),'of',len(r))
print('refit: identical to pair truncation in',int(np.sum(np.abs(r[:,4]-r[:,1])<1e-10)),'cases (first order in X,P at z0)')
np.save('bound_random.npy',r)
# sign tests with hbar scaled so that pair term ~ O(1)
hb=0.3; Lp=1+hb*r[:,1]; Bh=hb*r[:,2]; Lex=1+hb*r[:,0]
cls=np.where(Lp-Bh>0,1,np.where(Lp+Bh<0,-1,0))
ok=np.all((cls==1)<= (Lex>0)) and np.all((cls==-1)<=(Lex<0))
print('sign tests (hbar=0.3): certified +',int(np.sum(cls==1)),' certified -',int(np.sum(cls==-1)),' unresolved',int(np.sum(cls==0)),' all certified signs correct:',ok)

# realistic refit: two-state basis fixed at a displaced reference point X1 (diabatic-like), evaluated at z0
rows2=[]
rng2=np.random.default_rng(11)
for trial in range(400):
    n=4; H0=np.diag(np.sort(rng2.normal(0,2,n)))+herm(n,0.3); HX=herm(n); HP=herm(n)
    E,V,T,A=curv_terms(H0,HX,HP); k,l=1,2
    Fex=T[k].sum(); Fpair=T[k,l]; B=sum(A[k,j] for j in range(n) if j not in (k,l))
    X1=0.3; E1,V1=np.linalg.eigh(H0+X1*HX); Q=V1[:,[k,l]]
    Hq=lambda X,P: Q.conj().T@(H0+X*HX+P*HP)@Q
    e2=np.linalg.eigvalsh(Hq(0,0)); kk=0 if abs(e2[0]-E[k])<abs(e2[1]-E[k]) else 1
    Fref=proj_curv(Hq,(0.0,0.0),kk)
    rows2.append([Fex,Fpair,B,Fref])
r2=np.array(rows2); np.save('bound_refit.npy',r2)
e_tr=np.abs(r2[:,0]-r2[:,1]); e_rf=np.abs(r2[:,0]-r2[:,3])
print('refit at displaced basis: error exceeds the truncation bound in',int(np.sum(e_rf>r2[:,2])),'of',len(r2),'cases; median refit/truncation error ratio',np.median(e_rf/np.maximum(e_tr,1e-14)))
