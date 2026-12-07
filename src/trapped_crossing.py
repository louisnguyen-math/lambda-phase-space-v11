"""Phase-space crossing in a trap (h_y = +hbar*gamma*P/M): exact eigenstates, band projector, classical band quantities."""
import numpy as np
from numpy.linalg import eigh
s0=np.eye(2); sx=np.array([[0,1],[1,0]]); sy=np.array([[0,-1j],[1j,0]]); sz=np.diag([1.,-1])
class Model:
    def __init__(s,hb,gam=1.,D=1.,kap=1.,M=1.,Om=0.3,L=22.,N=600):
        s.hb,s.g,s.D,s.k,s.M,s.Om=hb,gam,D,kap,M,Om
        s.zeta=hb**2*kap*gam/(2*M*D**2)
        x=np.linspace(-L,L,N,endpoint=False); dx=x[1]-x[0]; s.x=x
        p=2*np.pi*hb*np.fft.fftfreq(N,dx)
        F=np.fft.fft(np.eye(N),axis=0)/np.sqrt(N)
        P=(F.conj().T@np.diag(p)@F); P=(P+P.conj().T)/2
        T=(F.conj().T@np.diag(p**2/(2*M))@F); T=(T+T.conj().T)/2
        X=np.diag(x)
        hop=np.kron(sx,D*np.eye(N))+np.kron(sz,kap*X)+np.kron(sy,hb*gam/M*P)
        s.H=np.kron(s0,T+0.5*M*Om**2*X**2)+hop
        s.E,s.V=eigh(s.H)
        eh,vh=eigh(hop); Vp=vh[:,eh>0]
        s.Pi=Vp@Vp.conj().T
        s.w=np.real(np.sum(s.V.conj()*(s.Pi@s.V),axis=0))
        s.Xop=np.kron(s0,X)
    # classical band quantities
    def habs(s,X,P): return np.sqrt(s.D**2+(s.k*X)**2+(s.hb*s.g*P/s.M)**2)
    def Eb(s,X,P,band): return P**2/(2*s.M)+0.5*s.M*s.Om**2*X**2+band*s.habs(X,P)
    def Lam(s,X,P,band): return 1-band*s.zeta*s.D**3/s.habs(X,P)**3
    def dE(s,X,P): return +s.zeta*s.D**3/s.habs(X,P)**2
