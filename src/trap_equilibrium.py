"""Phase-space crossing in a harmonic trap: exact Tr e^{-beta H} vs semiclassical sums (h_y = -hbar*gamma*P/M)."""
# Subotnik-type model in a trap, exact Tr e^{-beta H} vs semiclassical (both phase-space adiabats)
import numpy as np
hb=M=1.0
def exact(W,kap,Dl,g,N=600):
    a=np.diag(np.sqrt(np.arange(1,N)),1); X=np.sqrt(hb/(2*M*W))*(a+a.T); P=1j*np.sqrt(hb*M*W/2)*(a.T-a)
    sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1,-1])
    H=np.kron(P@P/(2*M)+0.5*M*W**2*X@X,np.eye(2))+kap*np.kron(X,sz)+Dl*np.kron(np.eye(N),sx)-(hb*g/M)*np.kron(P,sy)
    return np.linalg.eigvalsh(H)
def sc(W,kap,Dl,g,beta,mode):
    L=12/np.sqrt(W*beta+1e-9)
    x=np.linspace(-L,L,1601); p=np.linspace(-L*W-6*g,L*W+6*g,1601); X,P=np.meshgrid(x,p,indexing='ij'); dA=(x[1]-x[0])*(p[1]-p[0])
    a=np.sqrt(Dl**2+(hb*g*P/M)**2+(kap*X)**2); E0=P**2/(2*M)+0.5*M*W**2*X**2
    F=-hb*kap*g*Dl/(2*M*a**3)                      # lower-band curvature; upper = -F
    if mode=='plain': s=np.exp(-beta*(E0-a))+np.exp(-beta*(E0+a))
    elif mode=='Lam': s=(1+hb*F)*np.exp(-beta*(E0-a))+(1-hb*F)*np.exp(-beta*(E0+a))
    elif mode=='Lam+dE': d=hb*a*F; s=(1+hb*F)*np.exp(-beta*(E0-a+d))+(1-hb*F)*np.exp(-beta*(E0+a+d))
    return np.sum(s)*dA/(2*np.pi*hb)
