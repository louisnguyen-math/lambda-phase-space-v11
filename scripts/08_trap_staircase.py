"""Fig. 5b: level-by-level counting offsets at zeta=0.125"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np
import trapped_crossing as qd
X,P=np.meshgrid(np.linspace(-10,10,1601),np.linspace(-10,10,1601),indexing='ij'); dA=(20/1600)**2
m=qd.Model(0.5,N=400,L=20)
Eu=m.E[m.w>0.5][:14]; E0=m.Eb(X,P,1); L=m.Lam(X,P,1); Et=E0+m.dE(X,P)
Es=np.linspace(1.0,Eu[-1]+0.1,300)
f=lambda mask,wt: np.array([np.sum(mask(e)*wt)*dA/(2*np.pi*m.hb) for e in Es])
np.save('stair.npy',dict(Eu=Eu,Es=Es,plain=f(lambda e:E0<e,1.),lam=f(lambda e:E0<e,L),full=f(lambda e:Et<e,L),zeta=m.zeta),allow_pickle=True)
print('zeta',m.zeta,'levels',Eu[:5])
