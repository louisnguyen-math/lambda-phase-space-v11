"""Fig. 4a: exact lower-band counts over the mass m"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np
from w3 import exact_levels
ms=np.round(np.arange(-3.4,3.41,0.1),2); rows=[]
for N in (7,11,21,41):
    for m in ms:
        if np.isclose(abs(m),2) or np.isclose(m,0): continue
        rows.append([N,m,len(exact_levels(N,m)[0])-N])
np.save('cscan.npy',np.array(rows)); print('saved cscan.npy',len(rows))
