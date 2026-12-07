import numpy as np, sys
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','beh2'))
import beh2, beh2cas
geom=lambda x: f'Be 0 0 0; H {x} {2.540-0.46*x} 0; H {x} {-(2.540-0.46*x)} 0'
beh2.geom=geom; beh2cas.geom=geom
for x in (2.3,2.8):
    e_f=beh2.solve(x)[2]; e_c=beh2cas.solve(x)[2]
    gf=(e_f[1:]-e_f[0])*27.2114; gc=(e_c[1:]-e_c[0])*27.2114
    print(x,'FCI gaps',np.round(gf,3),'CAS gaps',np.round(gc,3),'diff',np.round(gc-gf,3),flush=True)
