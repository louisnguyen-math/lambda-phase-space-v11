"""Quantum torus: clock/shift operators and Wootters phase-point operators (odd N)."""
import numpy as np
def ops(N):
    w=np.exp(2j*np.pi/N); Z=np.diag(w**np.arange(N)); X=np.roll(np.eye(N),1,axis=0)   # X|j>=|j+1>
    return Z,X,w
def phase_point_ops(N):
    # odd N: A(a,b) = D(a,b) Par D(a,b)^dag, D(a,b)= w^{-ab/2} X^a Z^b  (1/2 = inverse of 2 mod N)
    Z,X,w=ops(N); inv2=pow(2,-1,N); Par=np.zeros((N,N)); 
    for j in range(N): Par[(-j)%N,j]=1
    A={}
    for a in range(N):
        Xa=np.linalg.matrix_power(X,a)
        for b in range(N):
            D=w**(-(a*b*inv2)%N)*Xa@np.linalg.matrix_power(Z,b); A[a,b]=D@Par@D.conj().T
    return A
def weyl(Op,A,N):   # Op on N-dim space
    return np.array([[np.trace(Op@A[a,b]) for b in range(N)] for a in range(N)])
if __name__=='__main__':
    N=7; Z,X,w=ops(N); A=phase_point_ops(N)
    print("sum of phase-point ops = N*I ?", np.allclose(sum(A.values()),N*np.eye(N)))
    WZ=weyl(Z,A,N); WX=weyl(X,A,N)
    print("W[Z] row0:",np.round(WZ[0],3)); print("W[Z] col0:",np.round(WZ[:,0],3))
    print("W[X] row0:",np.round(WX[0],3)); print("W[X] col0:",np.round(WX[:,0],3))
