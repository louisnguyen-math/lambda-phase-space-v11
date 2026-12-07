import numpy as np, sys, time
from beh2_slice import point, MQ
def F_bands(o,P,ns,frame='Dmov'):
    E=o['E'][:ns]; G=o['G'][:ns,:ns]; D=o[frame][:ns,:ns]; dE=o['dE'][:ns]; dG=o['dG'][:ns,:ns]
    H=np.diag(E)-1j*P*G/MQ
    dHq=np.diag(dE)-1j*P*dG/MQ+(D@H-H@D)
    dHp=-1j*G/MQ
    w,U=np.linalg.eigh(H); A=U.conj().T@dHq@U; B=U.conj().T@dHp@U
    F=np.zeros(ns)
    for k in range(ns):
        F[k]=sum(2*np.imag(A[k,j]*B[j,k])/(w[k]-w[j])**2 for j in range(ns) if j!=k)
    return w,F
if __name__=='__main__':
    ds=float(sys.argv[1]); h=float(sys.argv[2]) if len(sys.argv)>2 else 1e-4
    qs=np.round(np.linspace(-0.08,0.08,41),5); Ps=np.linspace(-8,8,161)
    pts=[]
    for q in qs:
        o=point(q,ds,h=h); pts.append(o)
    np.save(f'map_ds{ds}_h{h}.npy',np.array([(q,o) for q,o in zip(qs,pts)],dtype=object),allow_pickle=True)
    out={}
    for ns in (2,3,4):
        for fr in ('Dmov','Dfix'):
            L=np.zeros((2,len(qs),len(Ps)))
            for i,o in enumerate(pts):
                for j,P in enumerate(Ps):
                    w,F=F_bands(o,P,ns,fr); L[:,i,j]=1+F[:2]
            out[(ns,fr)]=L
            for b in (0,1):
                neg=(L[b]<0).sum()*(qs[1]-qs[0])*(Ps[1]-Ps[0]); 
                print(f'ds={ds} h={h} states={ns} {fr} band{b}: min Lambda {L[b].min():+.3f}  area(Lambda<0) {neg:.4f} bohr*a.u.  = {neg/(2*np.pi):.4f} Planck cells',flush=True)
    np.save(f'Lmap_ds{ds}_h{h}.npy',dict(qs=qs,Ps=Ps,L={f'{k[0]}_{k[1]}':v for k,v in out.items()}),allow_pickle=True)
