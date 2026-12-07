"""Sec. IV C: zero-crossing times of exact vs classical wavepackets"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np
import trapped_crossing as qd
import _trap_dyn as qd_dyn
res={}
for hb in (0.3,0.5):
    m=qd.Model(hb,N=int(max(400,170/hb)),L=20)
    for X0 in (0.5,0.8,1.2):
        ts,ex,cp,cc=qd_dyn.packet(m,X0,32.,nsamp=8000)
        def zc(y):
            y=y-np.mean(y[:int(len(y)*0.5)]); i=np.where((y[:-1]<0)&(y[1:]>=0)|(y[:-1]>0)&(y[1:]<=0))[0]
            return ts[i]-y[i]*(ts[i+1]-ts[i])/(y[i+1]-y[i])
        z=[zc(y)[:6] for y in (ex,cp,cc)]; k=min(len(a) for a in z)
        res[(hb,X0)]=(ts,ex,cp,cc)
        print(hb,X0,'plain-exact',np.round(z[1][:k]-z[0][:k],3),' corr-exact',np.round(z[2][:k]-z[0][:k],3),flush=True)
np.save('pk2.npy',np.array([[hb,X0,*np.array(v)[1:].ravel()] for (hb,X0),v in res.items()],dtype=object),allow_pickle=True)
import pickle; pickle.dump(res,open('pk2.pkl','wb'))
