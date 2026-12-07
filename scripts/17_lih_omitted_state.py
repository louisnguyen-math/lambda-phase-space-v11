"""Fig. 4c: omitted-state (C) term vs pair term for the X and A bands of LiH (needs data/lih_scan_adz.npy)."""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "data"))
import numpy as np
amu=1822.888486; mLi,mH=7.016003,1.007825; mu=mLi*mH/(mLi+mH)*amu
a=np.load('lih_scan_adz.npy'); R=a[:,0]; E=a[:,1:4]
pairs={(0,1):4,(1,2):8,(0,2):12}
def geff(i,j):
    c=pairs[(i,j)]; gLi,gH=a[:,c],a[:,c+1]; return (mLi*gH-mH*gLi)/(mLi+mH)
def d(i,j): return a[:,pairs[(i,j)]+2]
# hbar F_k contribution from state j (hbar=1): 2*d_kj*gamma_jk/(mu*(E_k-E_j)), sign conventions: antisymmetric d, gamma
def term(k,j):
    i,jj=min(k,j),max(k,j); s=1 if k<j else -1     # d_kj=-d_jk, gamma_jk=-gamma_kj -> product symmetric; ordering sign
    return 2*d(i,jj)*geff(i,jj)/(mu*(E[:,k]-E[:,j]))
out={}
for k,l,j in ((0,1,2),(1,0,2)):
    tp=term(k,l); tj=term(k,j)
    out[k]=(tp,tj)
    im=np.argmax(np.abs(tp)); 
    print(f'band {k}: at R={R[im]:.1f}  pair term {tp[im]:+.2e}  omitted-state bound {abs(tj[im]):.2e}  ratio {abs(tj[im])/abs(tp[im]):.2f};  sign certified: {abs(tp[im])>abs(tj[im])}')
    m=np.abs(tp)>0.25*np.abs(tp).max()
    print(f'   over the crossing region (|pair|>25% of peak): max bound/pair = {np.max(np.abs(tj[m])/np.abs(tp[m])):.2f}; Lambda_pair-1 in [{tp[m].min():+.1e},{tp[m].max():+.1e}], |Lambda-1|<= {np.max(np.abs(tp[m])+np.abs(tj[m])):.1e}')
np.save('lih_bound.npy',np.vstack([R,out[0][0],out[0][1],out[1][0],out[1][1]]))
