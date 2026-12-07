"""Fig. 4b,c: |W_Pi - Lambda| and correlation for m=-1"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, sys, io
from qwz import run
def smooth(M,N,s):
    k=np.fft.fftfreq(N)*N; K1,K2=np.meshgrid(k,k,indexing='ij')
    return np.real(np.fft.ifft2(np.fft.fft2(M)*np.exp(-0.5*(2*np.pi*s/N)**2*(K1**2+K2**2))))
out=[]
for N in (11,21,31,41,61):
    W,L,_=run(N,-1.0,verbose=False); s=np.sqrt(N)/2.5
    raw=np.abs(W-L).max(); sm=np.abs(smooth(W,N,s)-smooth(L,N,s)).max(); r=np.corrcoef((W-1).ravel(),(L-1).ravel())[0,1]
    out.append((N,raw,sm,r)); print(N,f"raw {raw:.3e} smoothed {sm:.3e} corr {r:.3f}")
np.save('wconv.npy',np.array(out))
