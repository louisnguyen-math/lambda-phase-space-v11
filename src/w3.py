"""Exact torus levels and classical lower-band curvature for the QWZ symbol."""
import numpy as np, sys, io
from torus import ops
sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1.,-1])
def exact_levels(N,m):
    Z,X,w=ops(N); Xd=X.conj().T; Zd=Z.conj().T
    H=np.kron((Xd-X)/2j,sx)+np.kron((Z-Zd)/2j,sy)+np.kron(m*np.eye(N)+(Z+Zd)/2+(X+Xd)/2,sz)
    E=np.linalg.eigvalsh(H); return E[E<0],E[E>0]
def classical(m,n=600):
    q=(np.arange(n)+0.5)/n; Q,P=np.meshgrid(q,q,indexing='ij'); t=2*np.pi
    h=np.stack([np.sin(t*P),np.sin(t*Q),m+np.cos(t*Q)+np.cos(t*P)])
    hq=np.stack([0*Q,t*np.cos(t*Q),-t*np.sin(t*Q)]); hp=np.stack([t*np.cos(t*P),0*P,-t*np.sin(t*P)])
    a=np.linalg.norm(h,axis=0); F=-0.5*np.einsum('ixy,ixy->xy',h,np.cross(hq,hp,axis=0))/a**3   # lower band
    return a,F,1.0/n**2
def compare(N,m,betas):
    lo,up=exact_levels(N,m); a,F,dA=classical(m); hb=1/(2*np.pi*N)
    L=1+hb*F
    print(f"\nN={N} m={m}: exact lower-band states {len(lo)}")
    print(" beta |  rel.err  dXdP   Lambda   Lambda+shift(+)   Lambda+shift(-)")
    for b in betas:
        Zex=np.sum(np.exp(-b*lo))
        cands={'0':N*np.sum(np.exp(b*a))*dA,
               'L':N*np.sum(L*np.exp(b*a))*dA,
               'L+':N*np.sum(L*np.exp(-b*(-a+hb*a*F)))*dA,
               'L-':N*np.sum(L*np.exp(-b*(-a-hb*a*F)))*dA}
        e={k:(v-Zex)/Zex for k,v in cands.items()}
        print(f" {b:4.1f} | {e['0']:+.2e} {e['L']:+.2e}  {e['L+']:+.2e}        {e['L-']:+.2e}")
if __name__=='__main__':
    for N in (41,81):
        compare(N,-1.0,[0,0.5,1,2,4])
