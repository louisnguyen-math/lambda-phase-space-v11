"""Band counts and minima of Lambda / W_Pi near the band-touching masses."""
import numpy as np, sys, io
from torus import ops, phase_point_ops
sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1.,-1])
def analyse(N,m):
    Z,X,w=ops(N); A=phase_point_ops(N); Xd=X.conj().T; Zd=Z.conj().T
    H=np.kron((Xd-X)/2j,sx)+np.kron((Z-Zd)/2j,sy)+np.kron(m*np.eye(N)+(Z+Zd)/2+(X+Xd)/2,sz)
    E,V=np.linalg.eigh(H); nlow=int(np.sum(E<0)); gap=E[nlow]-E[nlow-1]
    up=V[:,E>0]; Pu=up@up.conj().T
    Wu=np.array([[np.trace(np.kron(A[a,b],np.eye(2))@Pu).real for b in range(N)] for a in range(N)])
    t=2*np.pi; Fpk=t**2/(2*(m+2)**2)           # lower-band curvature at (0,0) (C=+1 band), upper band has -F
    Lup_min=1-Fpk/(t*N)
    return nlow,N-nlow+N,gap,Lup_min,Wu.min()
if __name__=='__main__':
    print(" m     N  lower  upper  (N+1/N-1 expected)  quantum gap  min Lambda_upper  min W_upper")
    for m in (-1.8,-1.9):
        for N in (5,7,9,11,13,15,21,31):
            nl,nu,g,Lm,Wm=analyse(N,m)
            print(f"{m:5} {N:3d}  {nl:4d}  {nu:5d}   ({N+1}/{N-1})        {g:8.4f}       {Lm:+8.2f}        {Wm:+.2f}")
