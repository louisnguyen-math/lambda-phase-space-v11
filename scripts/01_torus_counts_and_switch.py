"""Fig. 4: band counts N+C, W_Pi convergence for m=-0.5, band reorganization at m=-1.8,-1.9"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, sys, io
import w3
from qwz import run
from qwz3 import analyse
# counts for m=+1 (C=-1 expected), m=-0.5, m=-1, m=-3
cnt=[]
for N in (5,7,11,21,41):
    for m in (-0.5,-1.0,1.0,-3.0):
        lo,_=w3.exact_levels(N,m); a,F,dA=w3.classical(m,300); C=round(np.sum(F)*dA/(2*np.pi))
        cnt.append((N,m,len(lo),C))
np.save('counts2.npy',np.array(cnt)); print(cnt[-4:])
# W-Lambda convergence for m=-0.5
def smooth(M,N,s):
    k=np.fft.fftfreq(N)*N; K1,K2=np.meshgrid(k,k,indexing='ij')
    return np.real(np.fft.ifft2(np.fft.fft2(M)*np.exp(-0.5*(2*np.pi*s/N)**2*(K1**2+K2**2))))
out=[]
for N in (11,21,31,41,61):
    W,L,_=run(N,-0.5,verbose=False); s=np.sqrt(N)/2.5
    out.append((N,np.abs(W-L).max(),np.abs(smooth(W,N,s)-smooth(L,N,s)).max()))
np.save('wconv05.npy',np.array(out)); print(out)
# topological switch m=-1.9
Ns2=[5,7,9,11,13,15,21,31]; r19=[analyse(N,-1.9) for N in Ns2]; np.save('sw19.npy',np.array([(N,)+tuple(r) for N,r in zip(Ns2,r19)]))
r18=[analyse(N,-1.8) for N in Ns2]; np.save('sw18.npy',np.array([(N,)+tuple(r) for N,r in zip(Ns2,r18)]))
print("ok")
