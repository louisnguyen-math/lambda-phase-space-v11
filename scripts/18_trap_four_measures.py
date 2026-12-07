"""Fig. 6a and Table II: four measures (dXdP/Lambda x E/E+dE) vs exact, counting and band-resolved thermal sums."""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "data"))
import numpy as np
import trapped_crossing as qd
BASE=[('dXdP, E',0,0),('Lambda, E',1,0),('dXdP, E+dE',0,1),('Lambda, E+dE',1,1)]
# --- counting (Fig. 6a)
Xc,Pc=np.meshgrid(np.linspace(-10,10,1601),np.linspace(-10,10,1601),indexing='ij'); dAc=(20/1600)**2
cnt=[]
for hb in [0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7]:
    m=qd.Model(hb,N=int(max(400,170/hb)),L=20); Eu=m.E[m.w>0.5][:6]
    E0=m.Eb(Xc,Pc,1); L=m.Lam(Xc,Pc,1); dE=m.dE(Xc,Pc); row=[hb,m.zeta]
    for nm,ul,ud in BASE:
        w=L if ul else 1.0; Et=E0+(dE if ud else 0)
        row.append(np.mean(np.abs([np.sum((Et<e)*w)*dAc/(2*np.pi*hb)-n-0.5 for n,e in enumerate(Eu)])))
    cnt.append(row); print('count',np.round(row,4),flush=True)
np.save('four_count.npy',np.array(cnt))
# --- band-resolved thermal sums (Table II)
Xt,Pt=np.meshgrid(np.linspace(-30,30,3001),np.linspace(-9,9,901),indexing='ij'); dAt=(60/3000)*(18/900)
th=[]
for hb,N in ((0.3,700),(0.5,500)):
    m=qd.Model(hb,N=N,L=30); up=m.w>0.5
    for beta in (0.5,1,2,4):
        Zp=np.sum(np.exp(-beta*m.E[up])); Zm=np.sum(np.exp(-beta*m.E[~up])); row=[hb,m.zeta,beta]
        for nm,ul,ud in BASE:
            sp=np.sum((m.Lam(Xt,Pt,1) if ul else 1)*np.exp(-beta*(m.Eb(Xt,Pt,1)+(m.dE(Xt,Pt) if ud else 0))))*dAt/(2*np.pi*hb)
            sm=np.sum((m.Lam(Xt,Pt,-1) if ul else 1)*np.exp(-beta*(m.Eb(Xt,Pt,-1)+(m.dE(Xt,Pt) if ud else 0))))*dAt/(2*np.pi*hb)
            row+=[sp/Zp-1,sm/Zm-1,(sp+sm)/(Zp+Zm)-1]
        th.append(row); print('thermal',np.round(row,4),flush=True)
np.save('four_thermal.npy',np.array(th))
