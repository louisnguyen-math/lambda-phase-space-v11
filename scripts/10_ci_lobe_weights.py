"""Fig. 5c: weight of {Lambda_+<0} for Wigner and Boltzmann ensembles (H, D, T)"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np
from ci_lobe import fraction, wigner_fraction
rows=[]
for iso,Ma in (('H',1.007825),('D',2.014102),('T',3.016049)):
    for T in (50,100,200,300,500,1000):
        f,ys,_=fraction(Ma,T); rows.append([Ma,T,f,ys]); print(iso,T,'Boltzmann',f'{f:.4e}',flush=True)
np.save('ci_iso.npy',np.array(rows))
rows=[]
for Ma,iso in ((1.007825,'H'),(2.014102,'D'),(3.016049,'T')):
    for T in [1,50,100,200,300,500,700,1000,1500,2000]:
        rows.append([Ma,T,wigner_fraction(Ma,T)])
    print(iso,'Wigner',[f'{r[2]:.3e}' for r in rows[-10:]])
np.save('ci_wig.npy',np.array(rows))
