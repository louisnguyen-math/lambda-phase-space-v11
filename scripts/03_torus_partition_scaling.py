"""Fig. 6a: partition-function errors vs N (hbar and hbar^2 scaling)"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, sys, io
import w3
from torus import ops, phase_point_ops
res=[]
a,F,dA=w3.classical(-1.0,n=800)
for N in (21,41,81,161,321):
    lo,_=w3.exact_levels(N,-1.0); h=1/(2*np.pi*N); L=1+h*F
    row=[N]
    for b in (1.0,2.0):
        Z=np.sum(np.exp(-b*lo))
        row+= [abs(N*np.sum(np.exp(b*a))*dA/Z-1), abs(N*np.sum(L*np.exp(b*a))*dA/Z-1), abs(N*np.sum(L*np.exp(-b*(-a+h*a*F)))*dA/Z-1)]
    res.append(row); print(N, ["%.2e"%x for x in row[1:]])
res=np.array(res); np.save('scaling.npy',res)
for j,lab in zip(range(1,7),['b1 plain','b1 Lam','b1 Lam+dE','b2 plain','b2 Lam','b2 Lam+dE']):
    s=np.polyfit(np.log(res[:,0]),np.log(res[:,j]),1)[0]; print(f"{lab}: error ~ N^{s:.2f}")
# counts for C=0 (m=-3) and C=1 (m=-1)
cnt=[]
for N in (5,7,11,21,41):
    for m in (-1.0,-3.0):
        lo,_=w3.exact_levels(N,m); cnt.append((N,m,len(lo)))
np.save('counts.npy',np.array(cnt)); print(cnt)
