"""Fig. 6c: trapped-crossing partition functions at zeta=0.05,0.15,0.30"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
from trap_equilibrium import *
W,kap,Dl=0.3,0.3,1.0
for g in (0.5,1.0,2.0):
    zeta=hb**2*kap*g/(2*M*Dl**2); ev=exact(W,kap,Dl,g)
    print(f"\ng={g}  zeta={zeta:.3f}")
    for beta in (0.5,1,2,4):
        Zex=np.sum(np.exp(-beta*ev))
        r={m:sc(W,kap,Dl,g,beta,m)/Zex-1 for m in ('plain','Lam','Lam+dE')}
        print(f"  beta={beta}: rel.err plain {r['plain']:+.2e}  Lambda {r['Lam']:+.2e}  Lambda+dE {r['Lam+dE']:+.2e}")
print("\n--- softer trap W=0.1 (trap's own hbar^2 correction ~ (beta W)^2/24) ---")
W,kap,Dl=0.1,0.1,1.0
rows=[]
for g in (1.0,3.0,6.0):
    zeta=hb**2*kap*g/(2*M*Dl**2); ev=exact(W,kap,Dl,g,N=900)
    for beta in (0.5,1,2,4):
        Zex=np.sum(np.exp(-beta*ev))
        r={m:sc(W,kap,Dl,g,beta,m)/Zex-1 for m in ('plain','Lam','Lam+dE')}
        rows.append((zeta,beta,r['plain'],r['Lam'],r['Lam+dE']))
        print(f"  zeta={zeta:.2f} beta={beta}: plain {r['plain']:+.2e}  Lambda {r['Lam']:+.2e}  Lambda+dE {r['Lam+dE']:+.2e}   trap hb^2 ~{(beta*W)**2/24:.1e}")
np.save('w3b_rows.npy',np.array(rows))
