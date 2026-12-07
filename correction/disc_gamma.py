"""Fixed hbar, vary gamma: isolates the geometric correction (gamma=0: Lambda=1, dE=0, bare=corrected)."""
import os, sys, numpy as np
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src')); import trapped_crossing as qd
hb=float(sys.argv[1]); gams=[float(v) for v in sys.argv[2:]]
Xt,Pt=np.meshgrid(np.linspace(-30,30,2401),np.linspace(-14,14,1121),indexing='ij'); dAt=(60/2400)*(28/1120)
out=[]
for g in gams:
    m=qd.Model(hb,gam=g,N=int(max(500,200/hb)),L=30); up=m.w>0.5
    E0=m.Eb(Xt,Pt,1); L=m.Lam(Xt,Pt,1); dE=m.dE(Xt,Pt)
    for beta in (1.0,2.0,4.0):
        Z=np.sum(np.exp(-beta*m.E[up]))
        b=np.sum(np.exp(-beta*E0))*dAt/(2*np.pi*hb); c=np.sum(L*np.exp(-beta*(E0+dE)))*dAt/(2*np.pi*hb)
        out.append((hb,g,m.zeta,beta,b/Z-1,c/Z-1,L.min()))
        print(f'gam={g:5.2f} zeta={m.zeta:.4f} beta={beta} bare={100*(b/Z-1):+8.2f}% corrected={100*(c/Z-1):+7.2f}%',flush=True)
np.save(os.environ.get('OUT',f'disc_gamma_hb{hb}.npy'),np.array(out))
