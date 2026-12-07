"""Fig. 7a: five-state curves with diffuse functions (dots), ~10 min"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, lih_ci_diffuse as l3
with open('lih5root.txt','w') as f:
    for R in np.arange(8,34.1,1.0):
        mol,mf,e,c,C=l3.solve(R); line=f'{R:5.1f} '+' '.join(f'{x:.6f}' for x in e-e[0])+f' {e[0]:.6f}'
        print(line,flush=True); f.write(line+'\n')
