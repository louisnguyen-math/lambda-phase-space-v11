import numpy as np, sys
from slice_new import point, MQ
out=[]
for ds in [float(v) for v in sys.argv[1:]]:
    o=point(0.0,ds); Dl=(o['E'][1]-o['E'][0])/2
    zm=abs(o['G'][0,1]*o['Dmov'][0,1])/(MQ*Dl); zf=abs(o['G'][0,1]*o['Dfix'][0,1])/(MQ*Dl)
    out.append((ds,Dl,o['G'][0,1],o['Dmov'][0,1],zm,zf))
    print(f'ds={ds:+.4f} 2D={2*Dl*27.2114:.5f} eV gamma01={o["G"][0,1]:+.4f} d01={o["Dmov"][0,1]:+.3f} zeta_mov={zm:.3e} zeta_fix={zf:.3e}',flush=True)
np.save('zeta_new_%s.npy'%sys.argv[1],np.array(out))
