"""Fig. 7a,b,d: three-state LiH scan (energies, Gamma', derivative couplings), ~10 min"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, lih_ci
r=lih_ci.scan(np.round(np.arange(2.4,16.51,0.1),3))
np.save('lih_scan_adz.npy',r)
