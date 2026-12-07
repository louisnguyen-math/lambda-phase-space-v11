"""Qi-Wu-Zhang symbol on the quantum torus: exact band Wigner density W_Pi vs Lambda."""
import numpy as np
from torus import ops, phase_point_ops
def run(N,m,verbose=True):
    Z,X,w=ops(N); A=phase_point_ops(N); I2=np.eye(2)
    sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1.,-1])
    Xd=X.conj().T; Zd=Z.conj().T
    sinq=(Z-Zd)/2j; cosq=(Z+Zd)/2; sinp=(Xd-X)/2j; cosp=(X+Xd)/2
    H=np.kron(sinp,sx)+np.kron(sinq,sy)+np.kron(m*np.eye(N)+cosq+cosp,sz)
    E,V=np.linalg.eigh(H); low=V[:,E<0]; Pi=low@low.conj().T; nlow=low.shape[1]
    W=np.array([[np.trace(np.kron(A[a,b],I2)@Pi).real for b in range(N)] for a in range(N)])
    # classical: h(q,p) on the same grid points q=a/N, p=b/N, Berry curvature of lower band (analytic derivatives)
    q=np.arange(N)/N; p=np.arange(N)/N; Q,P=np.meshgrid(q,p,indexing='ij'); t=2*np.pi
    h=np.stack([np.sin(t*P),np.sin(t*Q),m+np.cos(t*Q)+np.cos(t*P)])
    hq=np.stack([0*Q,t*np.cos(t*Q),-t*np.sin(t*Q)]); hp=np.stack([t*np.cos(t*P),0*P,-t*np.sin(t*P)])
    F=-0.5*np.einsum('ixy,ixy->xy',h,np.cross(hq,hp,axis=0))/np.linalg.norm(h,axis=0)**3   # n=-h/|h|
    hb=1/(2*np.pi*N); Lp=1+hb*F; Lm=1-hb*F
    Cq=np.sum(F)/N**2/(2*np.pi)
    ep=np.abs(W-Lp).max(); em=np.abs(W-Lm).max()
    Lam=Lp if ep<em else Lm
    if verbose:
        print(f"N={N:3d} m={m}: lower-band states={nlow} (N={N}); classical int(F)/2pi={Cq:+.3f}; "
              f"max|W-Lambda|={min(ep,em):.3e} (other sign {max(ep,em):.2e}); min Lambda={Lam.min():+.3f}, min W={W.min():+.3f}")
    return W,Lam,nlow
if __name__=='__main__':
    for N in (5,7,11,21,41):
        run(N,-1.0)
    print()
    for N in (11,21):
        run(N,-3.0)
