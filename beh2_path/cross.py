import numpy as np
from scipy.optimize import brentq
from path_bohr import run
def f(x):
    o=run(x,nr=1); d={ir:e for e,ir in o}; return d['A1']-d['B2']
for a,b in ((2.5,2.6),(2.9,3.0)):
    xc=brentq(f,a,b,xtol=1e-6); print(f'crossing x_c = {xc:.5f} a0, y_c = {2.540-0.46*xc:.5f} a0',flush=True)
