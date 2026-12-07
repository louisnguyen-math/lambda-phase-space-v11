"""Fig. 3b: direct quadrature of the negative weight V_-/2 pi hbar"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np
# Lambda = 1 - zeta/(1+u^2+v^2)^{3/2},  dX dP = hbar/(2 zeta) du dv
rows=[]
for z in (1.5,2,3,5,10,30,100,300):
    L=6*z**(1/3); u=np.linspace(-L,L,4001); U,V=np.meshgrid(u,u); lam=1-z/(1+U**2+V**2)**1.5
    Vm=np.sum(np.where(lam<0,-lam,0))*(u[1]-u[0])**2/(2*z)/(2*np.pi)
    exact=(z-1.5*z**(2/3)+0.5)/(2*z); rows.append([z,Vm]); print(f'zeta={z:6g}  quadrature {Vm:.6f}  closed form {exact:.6f}')
np.save('vminus_pts.npy',np.array(rows))
