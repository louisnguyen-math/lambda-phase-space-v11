"""Table I: zeta for LiH, LiD, LiT at all four crossings"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, pickle
amu=1822.888486; mLi,mH,mD,mT=7.016003,1.007825,2.014102,3.016049; Ha2cm=219474.63
a=np.load('lih_scan_adz.npy'); R=a[:,0]; E=a[:,1:4]
def zeta(mB,gLi,gH,d,Dl):
    mu=mLi*mB/(mLi+mB)*amu; ge=(mLi*gH-mB*gLi)/(mLi+mB); return abs(ge*d)/(mu*Dl)
rows=[]
for k,(i,j) in enumerate(((0,1),(1,2))):
    gLi,gH,df,dx=a[:,4+4*k:8+4*k].T; Dl=(E[:,j]-E[:,i])/2
    z=np.array([zeta(mH,gLi[n],gH[n],df[n],Dl[n]) for n in range(len(R))]); im=np.argmax(z)
    rows.append([R[im],2*Dl[im]*Ha2cm,df[im],*[zeta(m,gLi[im],gH[im],df[im],Dl[im]) for m in (mH,mD,mT)],zeta(mH,gLi[im],gH[im],dx[im],Dl[im])])
for (i,j),(Rc,e,g,df,dx) in pickle.load(open('lih_outer.pkl','rb')).items():
    Dl=(e[j]-e[i])/2
    rows.append([Rc,2*Dl*Ha2cm,df,*[zeta(m,g[0],g[1],df,Dl) for m in (mH,mD,mT)],zeta(mH,g[0],g[1],dx,Dl)])
rows=np.array(rows); np.save('lih_table.npy',rows)
print('Rc   gap/cm-1   d     zeta LiH   LiD      LiT      fixed frame')
for r in rows: print(f'{r[0]:6.2f} {r[1]:9.1f} {r[2]:6.3f}  {r[3]:.2e} {r[4]:.2e} {r[5]:.2e}  {r[6]:.2e}')
s=np.polyfit(np.log(rows[:,1]),np.log(rows[:,3]),1); print('zeta ~ gap^%.2f; zeta=1 at %.3f cm-1'%(s[0],np.exp(-s[1]/s[0])))
