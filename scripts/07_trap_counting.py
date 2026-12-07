"""Fig. 5a: state-counting errors vs zeta (and wavepacket data for Sec. IV C)"""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(os.path.join(ROOT, 'data'))   # all inputs/outputs live in data/
import numpy as np, sys
import trapped_crossing as qd
Xg,Pg=np.meshgrid(np.linspace(-10,10,2001),np.linspace(-10,10,2001),indexing='ij'); dA=(20/2000)**2
def counting(m,nlev=6):
    Eu=m.E[m.w>0.5][:nlev]; E0=m.Eb(Xg,Pg,1); L=m.Lam(Xg,Pg,1); Et=E0+m.dE(Xg,Pg)
    f=lambda mask,wt: np.array([np.sum((mask(e))*wt)*dA/(2*np.pi*m.hb)-n-0.5 for n,e in enumerate(Eu)])
    return f(lambda e:E0<e,1.), f(lambda e:E0<e,L), f(lambda e:Et<e,L)
def flow(m,X,P,corr,tmax,dt=0.005,every=20):
    def rhs(X,P):
        e=1e-5
        if corr:
            Ef=lambda X,P: m.Eb(X,P,1)+m.dE(X,P); L=m.Lam(X,P,1)
        else:
            Ef=lambda X,P: m.Eb(X,P,1); L=1.
        dEdX=(Ef(X+e,P)-Ef(X-e,P))/(2*e); dEdP=(Ef(X,P+e)-Ef(X,P-e))/(2*e)
        return dEdP/L, -dEdX/L
    out=[X.mean()]; n=int(tmax/dt)
    for i in range(n):
        k1=rhs(X,P); k2=rhs(X+dt/2*k1[0],P+dt/2*k1[1]); k3=rhs(X+dt/2*k2[0],P+dt/2*k2[1]); k4=rhs(X+dt*k3[0],P+dt*k3[1])
        X=X+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); P=P+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
        if (i+1)%every==0: out.append(X.mean())
    return np.array(out)
def packet(m,X0,tmax,nsamp=6000,every=20,dt=0.005):
    N=len(m.x); x=m.x
    sx=np.sqrt(m.hb/2)
    g=np.exp(-(x-X0)**2/(4*sx**2)).astype(complex)
    h=np.array([m.D,0,m.k*X0]); n=h/np.linalg.norm(h)
    # upper eigenvector of n.sigma (real, in x-z plane)
    th=np.arctan2(n[0],n[2]); spin=np.array([np.cos(th/2),np.sin(th/2)])
    psi=np.kron(spin,g); psi=m.Pi@psi; psi/=np.linalg.norm(psi)
    c=m.V.conj().T@psi
    Xm=m.V.conj().T@(m.Xop@m.V)
    ts=np.arange(0,int(tmax/dt)+1,every)*dt
    ex=np.array([np.real(np.conj(c*np.exp(-1j*m.E*t/m.hb))@Xm@(c*np.exp(-1j*m.E*t/m.hb))) for t in ts])
    pupper=np.real(np.conj(psi)@(m.Pi@psi))
    # moments of projected state for classical sampling
    Xc=np.real(np.conj(psi)@(m.Xop@psi))
    rng=np.random.default_rng(0)
    Xs=rng.normal(Xc,sx,nsamp); Ps=rng.normal(0,m.hb/(2*sx),nsamp)
    return ts, ex, flow(m,Xs.copy(),Ps.copy(),False,tmax,dt,every), flow(m,Xs.copy(),Ps.copy(),True,tmax,dt,every)
if __name__=='__main__':
    rows=[]
    for hb in [0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7]:
        m=qd.Model(hb,N=int(max(400,170/hb)),L=20)
        a,b,c=counting(m)
        rows.append([hb,m.zeta,np.abs(a).mean(),np.abs(b).mean(),np.abs(c).mean(),m.w[m.w>0.5][:6].min()])
        print(np.round(rows[-1],5),flush=True)
        if hb in (0.3,0.5):
            ts,ex,cp,cc=packet(m,1.5,60.)
            np.save(f'pkt_{hb}.npy',np.array([ts,ex,cp,cc]))
            print('  pkt rms err plain',np.sqrt(np.mean((cp-ex)**2)),'corr',np.sqrt(np.mean((cc-ex)**2)),flush=True)
    np.save('qd_count.npy',np.array(rows))
