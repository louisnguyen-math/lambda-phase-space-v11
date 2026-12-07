"""Exact upper-band thermal density in phase space (Wigner function of the nuclear density matrix) vs bare and corrected."""
import sys, numpy as np
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src')); import trapped_crossing as qd
hb=0.5; gam=float(sys.argv[1]); beta=float(sys.argv[2]); L=12.0; N=480
m=qd.Model(hb,gam=gam,N=N,L=L); up=m.w>0.5
x=m.x; dx=x[1]-x[0]
w=np.exp(-beta*(m.E[up]-m.E[up].min())); V=m.V[:,up]
# nuclear reduced density matrix: trace over electronic index (blocks of size N)
rho=np.zeros((N,N),complex)
for k in range(2):
    Vk=V[k*N:(k+1)*N,:]; rho+= (Vk*w)@Vk.conj().T
Z=np.trace(rho).real
# Wigner function on grid points X_j, using y=2*k*dx
K=N//2
Xs=np.arange(N); W=[]
Pmax=np.pi*hb/(2*dx)
for j in range(N):
    ks=np.arange(-K,K); a=j+ks; b=j-ks; ok=(a>=0)&(a<N)&(b>=0)&(b<N)
    f=np.zeros(2*K,complex); f[ok]=rho[a[ok],b[ok]]
    W.append(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(f))).real)
W=np.array(W)  # shape (X, P)
Ps=np.fft.fftshift(np.fft.fftfreq(2*K,d=2*dx))*2*np.pi*hb
# normalisation: W_density such that sum W dX dP = Z  (per 2 pi hb)
dP=Ps[1]-Ps[0]; W=W/ (W.sum()*dx*dP) * Z
XX,PP=np.meshgrid(x,Ps,indexing='ij')
Eb=m.Eb(XX,PP,1)-m.E[up].min(); bare=np.exp(-beta*Eb)/(2*np.pi*hb); corr=m.Lam(XX,PP,1)*np.exp(-beta*(Eb+m.dE(XX,PP)))/(2*np.pi*hb)
print('zeta',m.zeta,'Z exact',Z,'Z bare',bare.sum()*dx*dP,'Z corr',corr.sum()*dx*dP)
i0=np.argmin(abs(x)); j0=np.argmin(abs(Ps))
print('at origin: exact',W[i0,j0],'bare',bare[i0,j0],'corr',corr[i0,j0])
np.savez(f'dens_g{gam}_b{beta}.npz',x=x,P=Ps,W=W,bare=bare,corr=corr,zeta=m.zeta,Z=Z)
