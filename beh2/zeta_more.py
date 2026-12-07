import numpy as np
from beh2_slice import point, MQ
out=[]
for ds in (0.1,0.05,0.03,0.02,0.01,0.006,0.004,0.003,0.002,0.0015,0.001):
    o=point(0.0,ds); Dl=(o['E'][1]-o['E'][0])/2
    zm=abs(o['G'][0,1]*o['Dmov'][0,1])/(MQ*Dl); zf=abs(o['G'][0,1]*o['Dfix'][0,1])/(MQ*Dl)
    out.append((ds,zm,zf)); print(ds,zm,zf,flush=True)
np.save('zeta_more.npy',np.array(out))
