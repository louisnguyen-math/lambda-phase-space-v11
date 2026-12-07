"""Discrepancy vs zeta: upper-band thermal sum, bare dXdP e^{-beta E} vs Lambda e^{-beta(E+dE)}, against exact."""
import os, sys, numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); sys.path.insert(0, os.path.join(ROOT,'src'))
import trapped_crossing as qd
Xt,Pt=np.meshgrid(np.linspace(-30,30,2401),np.linspace(-12,12,961),indexing='ij'); dAt=(60/2400)*(24/960)
out=[]
for hb in [float(v) for v in sys.argv[1:]]:
    m=qd.Model(hb,N=int(max(500,200/hb)),L=30); up=m.w>0.5
    E0=m.Eb(Xt,Pt,1); L=m.Lam(Xt,Pt,1); dE=m.dE(Xt,Pt)
    for beta in (1.0,2.0):
        Z=np.sum(np.exp(-beta*m.E[up]))
        b=np.sum(np.exp(-beta*E0))*dAt/(2*np.pi*hb); c=np.sum(L*np.exp(-beta*(E0+dE)))*dAt/(2*np.pi*hb)
        lam_only=np.sum(L*np.exp(-beta*E0))*dAt/(2*np.pi*hb)
        out.append((hb,m.zeta,beta,b/Z-1,c/Z-1,lam_only/Z-1,L.min()))
        print(f'hb={hb:.2f} zeta={m.zeta:.3f} beta={beta} bare={100*(b/Z-1):+.2f}% corrected={100*(c/Z-1):+.2f}% Lonly={100*(lam_only/Z-1):+.2f}% minL={L.min():.3f}',flush=True)
np.save('disc_trap_%s.npy'%sys.argv[1],np.array(out))
