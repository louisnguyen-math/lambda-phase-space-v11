"""Table I: locate the two outer crossings and compute Gamma', d there"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np
import lih_ci_diffuse as lih3
from scipy.optimize import minimize_scalar
out={}
for (i,j,a,b) in ((2,3,20.6,22.6),(3,4,32.0,34.5)):
    f=lambda R: (lambda e:e[j]-e[i])(lih3.solve(R)[2])
    r=minimize_scalar(f,bounds=(a,b),method='bounded',options={'xatol':0.02})
    Rc=r.x; e,g,dfull,dfix=lih3.pair(Rc,i,j)
    out[(i,j)]=(Rc,e,g,dfull,dfix); print((i,j),'Rc',Rc,'gap',e[j]-e[i],'g',g,'d',dfull,dfix,flush=True)
import pickle; pickle.dump(out,open('lih_outer.pkl','wb'))
