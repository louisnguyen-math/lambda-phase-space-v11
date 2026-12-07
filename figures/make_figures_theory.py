"""Figs. 2 (geom), 3 (cross), 4 (torus), 6 (eq)."""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT=os.path.join(ROOT, 'figures', 'output'); os.makedirs(OUT, exist_ok=True)
os.chdir(os.path.join(ROOT, 'data'))
import numpy as np, sys, io, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.linalg import null_space, subspace_angles
from scipy.optimize import brentq
import w3
from qwz import run
plt.rcParams.update({'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'lines.linewidth':1.4,'pdf.fonttype':42,'mathtext.fontset':'stix','font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
div=LinearSegmentedColormap.from_list('d',['#c2352f','#efefef','#257de0'])
B,O,G,Y,M5,K,GR='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#191919','#9c9c9c'
CAT=[B,O,G,Y,M5]
def lab(ax):
    for a,l in zip(ax,'abcd'): a.text(-0.17,1.03,l+')',transform=a.transAxes,fontsize=9.5,fontweight='bold',va='bottom')
def save(fig,name): fig.savefig(os.path.join(OUT,name+'.png'),dpi=300); fig.savefig(os.path.join(OUT,name+'.pdf'))
rng=np.random.default_rng(1)
# ============ Fig 1: geometry + lemma ============
fig,ax=plt.subplots(2,2,figsize=(6.69,5.0),constrained_layout=True); ax=ax.ravel()
sp_b=ax[1].get_subplotspec(); ax[1].remove(); gsb=sp_b.subgridspec(2,1,hspace=0.06,height_ratios=[1,1.25])
bL=fig.add_subplot(gsb[0]); ax[1]=fig.add_subplot(gsb[1],sharex=bL)
m_=0.35
J=np.zeros((4,4)); J[0,1],J[1,0]=1,-1; J[2,3],J[3,2]=0.5,-0.5
def mk(a_):
    def nfield(q,p): h=np.array([a_*p,m_,a_*q]); return -h/np.linalg.norm(h)
    def plane(q,p,d=1e-6):
        n=nfield(q,p); t1=np.cross(n,[0.3,0.5,0.81]); t1/=np.linalg.norm(t1); t2=np.cross(n,t1)
        nq=(nfield(q+d,p)-nfield(q-d,p))/(2*d); np_=(nfield(q,p+d)-nfield(q,p-d))/(2*d)
        return np.column_stack([[1,0,nq@t1,nq@t2],[0,1,np_@t1,np_@t2]])
    return plane
ps=np.linspace(-1.2,1.2,481)
for a_,c in zip((0.6,0.8,1.0),CAT):
    plane=mk(a_); lam=[];ang=[]
    for p in ps:
        A=plane(0,p); lam.append(A[:,0]@J@A[:,1]); ang.append(np.degrees(max(subspace_angles(A,null_space(A.T@J)))))
    ax[1].plot(ps,np.maximum(ang,1e-12),color=c,lw=1.4,label=f'$a={a_}$')
    bL.plot(ps,lam,color=c,lw=1.4,label=f'$a={a_}$')
    f=lambda p:(lambda A:A[:,0]@J@A[:,1])(plane(0,p))
    if f(0)<0:
        for br in ((-1.2,0),(0,1.2)):
            z0=brentq(f,*br,xtol=1e-13); A=plane(0,z0); ax[1].plot(z0,max(np.degrees(max(subspace_angles(A,null_space(A.T@J)))),1e-12),'v',color=c,ms=6)
            bL.plot(z0,0,'o',color=c,ms=4.5,mec='white',mew=0.6,zorder=4)
            for axx in (bL,ax[1]): axx.axvline(z0,color=c,lw=0.6,ls=':',alpha=0.8,zorder=0)
a0=0.8
from matplotlib.patches import Polygon as Poly
from matplotlib import cm as mcm
dv=np.array([0.42,-1.0,0.55]); dv/=np.linalg.norm(dv); up=np.array([0,0,1.0])
ux=np.cross(up,dv); ux/=np.linalg.norm(ux); uy=np.cross(dv,ux)
def prj(v): v=np.atleast_2d(v); return v@ux, v@uy, v@dv
def nimg(q,p): h=np.stack([a0*p,m_+0*q,a0*q]); return (-h/np.linalg.norm(h,axis=0)).T
th=np.linspace(0,2*np.pi,400)
A=ax[0]; A.set_aspect('equal'); A.axis('off'); A.set_xlim(-2.25,1.08); A.set_ylim(-1.12,1.12)
A.add_patch(plt.Circle((0,0),1,fc='#f6f7f9',ec='#9c9c9c',lw=0.9,zorder=0))
def curve(pts,**kw):
    x,y,z=prj(pts); vis=z>=0
    for msk,st in ((vis,kw),(~vis,dict(kw,alpha=0.25,ls=':'))):
        xx=np.where(msk,x,np.nan); yy=np.where(msk,y,np.nan); A.plot(xx,yy,**st)
# reference great circles
curve(np.stack([np.cos(th),0*th,np.sin(th)],1),color='#bdbdbd',lw=0.6,zorder=1)
curve(np.stack([np.cos(th),np.sin(th),0*th],1),color='#bdbdbd',lw=0.6,zorder=1)
# zero set radius in the phase plane and the Lambda<0 cap
r0=np.sqrt(((m_*a0**2/2)**(2/3)-m_**2))/a0
cap=nimg(r0*np.cos(th),r0*np.sin(th)); cx,cy,_=prj(cap)
A.add_patch(Poly(np.c_[cx,cy],closed=True,fc='#c2352f',alpha=0.22,ec='none',zorder=2))
Lr=lambda r:1-0.5*m_*a0**2/(a0**2*r**2+m_**2)**1.5
nrm=TwoSlopeNorm(0,-1.7,1)
for r in (0.08,0.18,0.28,0.55,0.8,1.2,2.0,4.0):
    curve(nimg(r*np.cos(th),r*np.sin(th)),color=div(nrm(Lr(r))),lw=1.1,zorder=3)
for ang in np.linspace(0,2*np.pi,12,endpoint=False):
    rr=np.linspace(0,8,200); curve(nimg(rr*np.cos(ang),rr*np.sin(ang)),color='#8a8a8a',lw=0.5,zorder=2)
curve(cap,color=K,lw=1.6,zorder=4)
px,py,_=prj(nimg(np.array([0.0]),np.array([0.0]))); A.plot(px,py,'o',color=K,ms=3,zorder=5)
A.annotate(r'$z=0$',(px[0],py[0]),(-1.6,-0.75),fontsize=7,arrowprops=dict(arrowstyle='-',lw=0.6,color='#555'))
from matplotlib.patches import Patch
A.legend(handles=[Line2D([],[],color=K,lw=1.6,label=r'$\Lambda=0$ (Lagrangian)'),Patch(fc='#c2352f',alpha=0.22,label=r'$\Lambda<0$'),Line2D([],[],color=div(nrm(-1.2)),lw=1.1,label=r'circles $|z|=r$'),Line2D([],[],color='#8a8a8a',lw=0.6,label='rays')],frameon=False,loc='upper left',bbox_to_anchor=(0.0,0.92),fontsize=6.5,handlelength=1.5)
bL.legend(frameon=False,fontsize=6.5,loc='upper center',ncol=3,columnspacing=0.9,handlelength=1.4,bbox_to_anchor=(0.5,1.22))
bL.axhline(0,color=GR,lw=0.8); bL.set_ylabel(r'$\Lambda(0,p)$'); bL.set_ylim(-3.4,1.6); bL.set_yticks([-3,-2,-1,0,1]); plt.setp(bL.get_xticklabels(),visible=False)
ax[1].set_yscale('log'); ax[1].set_xlabel(r'$p$'); ax[1].set_ylabel(r'$\angle(T\Gamma_\rho,T\Gamma_\rho^{\Omega})$ (deg)')
ax[1].set_ylim(1e-12,3e3); ax[1].set_yticks([1e-10,1e-6,1e-2,1e2])
def model(seed,gs):
    r=np.random.default_rng(seed); c=r.normal(size=6)
    def n(zv):
        R,Pp=zv[:2],zv[2:]; gam=gs*np.array([1.0+c[4]*R[1],0.5*np.tanh(R[0])+c[5]])
        h=np.array([0.3+c[0]*R[0]+c[1]*np.sin(R[1])+0.4*R[0]*R[1],gam@Pp/3.0,c[2]*R[1]+c[3]*np.cos(R[0])-0.2*R[0]**2]); return -h/np.linalg.norm(h)
    return n
pf=lambda A:A[0,1]*A[2,3]-A[0,2]*A[1,3]+A[0,3]*A[1,2]
J4=np.zeros((4,4)); J4[0,2]=J4[1,3]=1; J4[2,0]=J4[3,1]=-1
def Fmat(n,zv,d=1e-5):
    D=[]
    for i in range(4):
        e=np.zeros(4); e[i]=d; D.append((n(zv+e)-n(zv-e))/(2*d))
    v=n(zv); return np.array([[0.5*v@np.cross(D[i],D[j]) for j in range(4)] for i in range(4)])
res_ok=[]; res_rr=[]
for gs in (0.5,1.0,2.0):
    for sd in range(150):
        n=model(sd,gs); zv=rng.normal(size=4)*np.array([1,1,2,2])
        Fm=Fmat(n,zv); dt=np.linalg.det(np.eye(2)+Fm[:2,2:]); L=pf(J4+Fm)/pf(J4)
        F2=Fm.copy(); F2[0,1]+=50; F2[1,0]-=50
        res_ok.append(abs(L-dt)); res_rr.append(abs(pf(J4+F2)/pf(J4)-L))
r2=np.random.default_rng(7); res_cn=[]
for sd in range(150):
    c6=r2.normal(size=8)
    def n(zv,c6=c6):
        R,Pp=zv[:2],zv[2:]
        h=np.array([0.3+c6[0]*R[0]+c6[1]*np.sin(R[1])+np.array([c6[6],c6[7]])@Pp/1.5,(np.array([1.0,0.5])+c6[4:6])@Pp/1.5,c6[2]*R[1]+c6[3]*np.cos(R[0])]); return -h/np.linalg.norm(h)
    zv=r2.normal(size=4)*np.array([1,1,2,2]); Fm=Fmat(n,zv); dt=np.linalg.det(np.eye(2)+Fm[:2,2:]); res_cn.append(abs(pf(J4+Fm)/pf(J4)-dt))
C2=ax[2]; nmod=model(37,2.0)
Xg=np.linspace(-1.1,1.4,151); Pg=np.linspace(-1.7,1.0,151); Lg=np.zeros((151,151)); Dg=np.zeros_like(Lg); FRg=np.zeros_like(Lg)
for i_,x_ in enumerate(Xg):
    for j_,p_ in enumerate(Pg):
        F_=Fmat(nmod,np.array([x_,0.3,p_,0.5])); Lg[i_,j_]=pf(J4+F_)/pf(J4); Dg[i_,j_]=np.linalg.det(np.eye(2)+F_[:2,2:]); FRg[i_,j_]=F_[0,1]
XX,PP=np.meshgrid(Xg,Pg,indexing='ij')
levs=np.arange(-4,1.51,0.5)
cf=C2.contourf(XX,PP,np.clip(Lg,-4,1.5),levels=levs,cmap=div,norm=TwoSlopeNorm(0,-4,1.5))
C2.contour(XX,PP,FRg,levels=[-3,-2,-1,-0.5,0.5,1,2,3],colors='#444',linewidths=0.6,alpha=0.7,linestyles='solid')
C2.contour(XX,PP,Dg,levels=[-3,-2,-1,0.5],colors=K,linewidths=0.9,linestyles='--')
C2.contour(XX,PP,Lg,[0],colors=K,linewidths=1.6)
cb2=fig.colorbar(cf,ax=C2,shrink=0.9,pad=0.02,ticks=[-4,-3,-2,-1,0,1]); cb2.set_label(r'$\Lambda$, full Pfaffian'); cb2.outline.set_visible(False)
C2.set_xlabel(r'$X_1$'); C2.set_ylabel(r'$P_1$')
C2.legend(handles=[Line2D([],[],color=K,ls='--',lw=0.8,label=r'$\det(I+\hbar F_{RP})$'),Line2D([],[],color='#555',lw=0.6,label=r'$F_{RR}$ (Berry force)'),Line2D([],[],color=K,lw=1.6,label=r'$\Lambda=0$')],frameon=True,framealpha=0.85,edgecolor='none',fontsize=6.3,loc='lower left',handlelength=1.6)
print('map: max |Pf-det| on slice',np.abs(Lg-Dg).max(),'F_RR range',FRg.min(),FRg.max(),'corr',np.corrcoef(Lg.ravel(),FRg.ravel())[0,1])
print('max ok',max(res_ok),'max rr',max(res_rr),'control median',np.median(res_cn),'max',max(res_cn))
Dl=2e-3; kap2=0.02; M2=2000.0
prof={'constant':lambda X:1+0*X,'Lorentzian':lambda X:1/(1+(X/0.05)**2),'Gaussian':lambda X:np.exp(-(X/0.2)**2),'step':lambda X:1+np.tanh(X/0.1),'two-centre':lambda X:np.exp(-((X-0.08)/0.06)**2)+np.exp(-((X+0.08)/0.06)**2)}
Xs=np.linspace(-0.25,0.25,601)
ax[3].axhspan(-1,0,color='#c2352f',alpha=0.06,lw=0); ax[3].axhline(1,color=K,lw=0.8,ls=':')
for (nm,f),c in zip(prof.items(),CAT):
    def nn(X,P): h=np.array([Dl+0*X,f(X)*P/M2,kap2*X]); return h/np.linalg.norm(h,axis=0)
    P0=0.0; d=1e-7; nX=(nn(Xs+d,P0)-nn(Xs-d,P0))/(2*d); nP=(nn(Xs,P0+1e-4)-nn(Xs,P0-1e-4))/2e-4
    Ln=1+0.5*np.einsum('i...,i...->...',nn(Xs,P0),np.cross(nX,nP,axis=0))
    ax[3].plot(Xs,Ln,color=c,lw=1.4,label=nm); ax[3].plot(Xs,2-Ln,color=c,lw=1.0,ls='--')
    Lf=1-kap2*f(Xs)*Dl/(2*M2*np.sqrt(Dl**2+(kap2*Xs)**2)**3)
    ax[3].plot(Xs[::40],Lf[::40],'o',ms=3,mfc='white',mec=c,mew=0.9); ax[3].plot(Xs[20::40],2-Lf[20::40],'o',ms=3,mfc='white',mec=c,mew=0.9)
ax[3].axhline(0,color=GR,lw=1); ax[3].set_xlabel(r'$X$ ($a_0$)'); ax[3].set_ylabel(r'$\Lambda_\pm(X,0)$'); ax[3].set_ylim(-0.6,3.7); ax[3].set_yticks([-0.5,0,0.5,1,1.5,2,2.5,3])
ax[3].legend(handles=[Line2D([],[],color=c,lw=1.4,label=nm) for nm,c in zip(prof,CAT)],frameon=False,fontsize=6.5,loc='upper left',ncol=3,columnspacing=0.8,handlelength=1.6)
ax[3].text(0.98,0.83,'solid/dashed:\nupper/lower band\ncircles: local formula',transform=ax[3].transAxes,color='#555',fontsize=6.5,ha='right',va='top',linespacing=1.35)
lab([ax[0],bL,ax[2],ax[3]]); save(fig,'Fig_geom')
# ============ Fig 2: crossings ============
fig,ax=plt.subplots(2,2,figsize=(6.69,5.0),constrained_layout=True); ax=ax.ravel()
rr,zl=np.meshgrid(np.linspace(0,3,400),np.linspace(-1,2,400)); ZZ=10**zl
Lr=1-ZZ/(1+rr**2)**1.5
im=ax[0].pcolormesh(rr,ZZ,np.clip(Lr,-5,1),cmap=div,norm=TwoSlopeNorm(0,-5,1),shading='auto',rasterized=True)
cs=ax[0].contour(rr,ZZ,Lr,[-3,-1,0.5,0.9],colors='#444',linewidths=0.6,linestyles=':'); ax[0].clabel(cs,fmt=lambda v:f'{v:g}',fontsize=6)
z_=np.logspace(0,2,200); ax[0].plot(np.sqrt(z_**(2/3)-1),z_,color=K,lw=1.3); ax[0].text(1.25,3.3,r'$\Lambda=0$',fontsize=7,rotation=30)
ax[0].set_yscale('log'); ax[0].set_xlabel(r'$\varrho=\sqrt{(\kappa X/\Delta)^2+(\hbar\gamma P/M\Delta)^2}$'); ax[0].set_ylabel(r'$\zeta$')
cb=fig.colorbar(im,ax=ax[0],shrink=0.85,pad=0.02); cb.set_label(r'$\Lambda$ (clipped at $-5$)'); cb.outline.set_visible(False)
zz=np.logspace(-1,3,400); Vn=np.where(zz>1,(zz-1.5*zz**(2/3)+0.5)/(2*zz),0); rad=np.where(zz>1,np.sqrt(np.maximum(zz**(2/3)-1,0)),0)
ax[1].plot(zz,Vn,color=B,lw=1.4,label=r'$V_-/2\pi\hbar$, closed form')
pts=np.load('vminus_pts.npy'); ax[1].plot(pts[:,0],pts[:,1],'o',ms=5,mfc='white',mec=B,label='numerical')
ax[1].plot(zz,np.where(zz>1,zz**(2/3)-1,0)/(2*zz)*np.pi/np.pi*0+np.where(zz>1,(np.pi*(zz**(2/3)-1)/(2*zz))/(2*np.pi),0),color=O,lw=1.4,ls='--',label=r'area$(\Lambda<0)/2\pi\hbar$')
ax[1].axhline(0.5,color=GR,lw=1,ls=':'); ax[1].axvline(1,color=GR,lw=1,ls=':')
ax[1].set_xscale('log'); ax[1].set_ylim(0,0.62); ax[1].set_xlabel(r'$\zeta$'); ax[1].set_ylabel('phase-space weight'); ax[1].legend(frameon=False,fontsize=6.8,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,columnspacing=1.0,handlelength=1.6,borderaxespad=0.2)
hb=1; kap,M=0.05,1837.0
yy=np.linspace(0.0015,0.15,600)
for gam,c in zip((0.1,0.25,0.5,1.0),CAT):
    A=hb**2*kap**2*gam/(2*M); L=1-A*yy/np.maximum(np.abs(kap*yy),1e-12)**3
    ax[2].plot(yy,np.clip(L,-6,2),color=c,lw=1.4,label=fr'$\gamma={gam}$')
    ys=hb*np.sqrt(gam/(2*M*kap)); ax[2].plot(ys,0,'|',color=c,ms=12,mew=2)
ax[2].axhline(0,color=GR,lw=1); ax[2].set_ylim(-6,1.5); ax[2].set_xlim(0,0.15); ax[2].set_xlabel(r'$y$ ($a_0$),  $x=p_x=0$'); ax[2].set_ylabel(r'$\Lambda$ (clipped)')
ax[2].legend(frameon=False,fontsize=7,loc='lower right'); ax[2].text(0.58,0.45,r'ticks: $y_*=\hbar\sqrt{\gamma/2M\kappa}$',transform=ax[2].transAxes,color='#555',fontsize=7,ha='center')
g=np.logspace(-2,0.5,200); me=1822.89
for (l,Mm,c) in zip(('H','D','T','C','O'),(1.008,2.014,3.016,12.0,15.995),CAT):
    Dc=np.sqrt(0.02*g/(2*Mm*me))*219474.6; ax[3].plot(g,Dc,color=c,lw=1.4); ax[3].text(g[-1]*1.06,Dc[-1]*(0.82 if l=='O' else 1.0),l,color='#333',va='center')
ax[3].set_xscale('log'); ax[3].set_yscale('log'); ax[3].set_xlim(1e-2,6)
ax[3].set_xlabel(r'$\gamma(X_c)$ ($a_0^{-1}$)'); ax[3].set_ylabel(r'$\Delta_c$ (cm$^{-1}$)')
ax[3].text(0.012,500,r'$\zeta<1$',color='#555'); ax[3].text(0.5,12,r'$\zeta>1$',color='#555')
lab(ax); save(fig,'Fig_cross')
# ============ Fig 3: density of states ============
fig,ax=plt.subplots(2,2,figsize=(6.69,5.0),constrained_layout=True); ax=ax.ravel()
cs_=np.load('cscan.npy'); mm=np.linspace(-3.5,3.5,1401)
Cm=np.where((mm>-2)&(mm<0),1,np.where((mm>0)&(mm<2),-1,0))
ax[0].axvspan(-2,0,color=B,alpha=0.07,lw=0); ax[0].axvspan(0,2,color='#c2352f',alpha=0.07,lw=0)
ax[0].plot(mm,Cm,color=K,lw=1.2,label=r'$\int\Lambda\,dq\,dp/2\pi\hbar-N=C$',zorder=3)
for (N,c,mk_,dy) in ((7,M5,'D',0.18),(11,G,'^',0.06),(21,O,'s',-0.06),(41,B,'o',-0.18)):
    s=cs_[cs_[:,0]==N]; ax[0].plot(s[:,1],s[:,2]+dy,mk_,color=c,ms=3.2,mec='white',mew=0.4,ls='none',label=f'exact, $N={N}$')
for x_,t_ in ((-1,r'$C=+1$'),(1,r'$C=-1$'),(-2.9,r'$C=0$'),(2.9,r'$C=0$')): ax[0].text(x_,1.55 if abs(x_)<2 else 0.45,t_,ha='center',fontsize=7,color='#333')
ax[0].set_xlim(-3.5,3.5); ax[0].set_ylim(-1.6,3.3); ax[0].set_yticks([-1,0,1])
ax[0].set_xlabel(r'mass $m$'); ax[0].set_ylabel(r'states in lower band $-N$')
ax[0].legend(frameon=False,fontsize=6.3,ncol=2,loc='upper center',bbox_to_anchor=(0.5,1.02),columnspacing=0.8,handletextpad=0.3)
for m,c in ((-1.0,B),):
    W,Lm,_=run(41,m,verbose=False); ax[1].plot(Lm.ravel(),W.ravel(),'o',ms=2.5,color=c,alpha=0.5,mec='none',label=fr'$m={m:g}$')
l0,h0=0.97,1.12; ax[1].plot([l0,h0],[l0,h0],color=GR,lw=1); ax[1].set_xlabel(r'$\Lambda=1+\hbar F$'); ax[1].set_ylabel(r'$W_{\Pi}$ (exact)'); ax[1].text(0.05,0.9,r'$N=41$, $m=-1$, corr $=0.95$',transform=ax[1].transAxes,color='#555',fontsize=7)
for f_,c,l in (('wconv.npy',B,'m=-1'),('wconv05.npy',G,'m=-0.5')):
    w=np.load(f_); ax[2].plot(w[:,0],w[:,1],'-o',color=c,lw=1.4,ms=4,label=fr'max, ${l}$'); ax[2].plot(w[:,0],w[:,2],'--s',color=c,lw=1.5,ms=4,label=fr'Planck avg, ${l}$')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xticks([11,21,41,61]); ax[2].set_xticklabels(['11','21','41','61']); ax[2].minorticks_off()
ax[2].set_xlabel(r'$N$'); ax[2].set_ylabel(r'$|W_\Pi-\Lambda|$'); ax[2].set_ylim(4e-3,1.5); ax[2].legend(frameon=False,fontsize=7,loc='lower left',ncol=2)
for f_,c,l,lim in (('sw18.npy',O,'-1.8',18),('sw19.npy',M5,'-1.9',26)):
    s=np.load(f_)
    ax[3].plot(s[:,0],s[:,4],'-o',color=c,lw=1.4,ms=4,label=fr'min $\Lambda$, $m={l}$')
    ax[3].plot(s[:,0],s[:,5],'--o',color=c,lw=1.5,ms=4,mfc='white',label=fr'min $W_\Pi$, $m={l}$')
    topo=s[:,1]!=s[:,0]
    ax[3].plot(s[~topo,0],np.full((~topo).sum(),2.6 if l=='-1.8' else 3.4),'x',color=c,ms=6)
ax[3].axhline(0,color=GR,lw=1); ax[3].set_ylim(-30,4.5); ax[3].set_xlabel(r'$N$'); ax[3].set_ylabel('density, upper band'); ax[3].legend(frameon=False,fontsize=7,loc='lower right')
ax[3].text(0.45,0.6,r'$\times$: counts $(N,N)$',transform=ax[3].transAxes,color='#555',fontsize=7)
lab(ax); save(fig,'Fig_torus')
# ============ Fig 4: equilibrium ============
fig=plt.figure(figsize=(6.69,5.2),constrained_layout=True); gs=fig.add_gridspec(2,3,height_ratios=[1.15,1])
ax=[fig.add_subplot(gs[1,0]),fig.add_subplot(gs[0,:]),fig.add_subplot(gs[1,1]),fig.add_subplot(gs[1,2])]
betas=np.array([0.25,0.5,1,1.5,2,3,4]); a,F,dA=w3.classical(-1.0)
for N,ls in ((41,'-'),(81,'--')):
    lo,_=w3.exact_levels(N,-1.0); h=1/(2*np.pi*N); L=1+h*F; E=[]
    for b in betas:
        Z=np.sum(np.exp(-b*lo)); E.append([abs(N*np.sum(w*np.exp(-b*e))*dA/Z-1) for (w,e) in ((1,-a),(L,-a),(L,-a+h*a*F))])
    E=np.array(E)
    for k,c in enumerate((O,GR,B)): ax[0].plot(betas,E[:,k],ls,marker='o',color=c,lw=1.4 if ls=='-' else 1.1,ms=3.5)
from matplotlib.lines import Line2D
hd=[Line2D([],[],color=O,lw=1.4,label=r'$dq\,dp$'),Line2D([],[],color=GR,lw=1.4,label=r'$\Lambda\,dq\,dp$'),Line2D([],[],color=B,lw=1.4,label=r'$\Lambda e^{-\beta\delta E}$'),Line2D([],[],color=K,lw=1.4,label='$N=41$'),Line2D([],[],color=K,lw=1.5,ls='--',label='$N=81$')]
ax[0].legend(handles=hd[3:],frameon=False,fontsize=6.5,loc='lower right'); ax[0].set_yscale('log'); ax[0].set_xlabel(r'$\beta$'); ax[0].set_ylabel(r'rel. error of $Z_-$')
S=np.load('scaling.npy')
for (j,c,ls) in ((1,O,'--'),(3,B,'--'),(4,O,'-'),(6,B,'-'),(2,GR,'--'),(5,GR,'-')): ax[1].plot(S[:,0],S[:,j],ls,marker='o',color=c,lw=1.4 if ls=='-' else 1.1,ms=3.5)
ax[1].plot(S[:,0],0.9/S[:,0],':',color=K,lw=1); ax[1].plot(S[:,0],0.7/S[:,0]**2,':',color=K,lw=1)
ax[1].text(150,9e-3,r'$\propto\hbar$',color='#555'); ax[1].text(60,6e-6,r'$\propto\hbar^2$',color='#555')
hd=[Line2D([],[],color=O,lw=1.4,label=r'$dq\,dp$'),Line2D([],[],color=GR,lw=1.4,label=r'$\Lambda\,dq\,dp$'),Line2D([],[],color=B,lw=1.4,label=r'$\Lambda e^{-\beta\delta E}$'),Line2D([],[],color=K,lw=1.4,label=r'$\beta=2$'),Line2D([],[],color=K,lw=1.5,ls='--',label=r'$\beta=1$')]
ax[1].legend(handles=hd,frameon=False,fontsize=7,ncol=1,loc='lower left')
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xticks([21,41,81,161,321]); ax[1].set_xticklabels(['21','41','81','161','321']); ax[1].minorticks_off()
ax[1].set_xlabel(r'$N=1/(2\pi\hbar)$'); ax[1].set_ylabel('rel. error')
R=np.load('w3b_rows.npy')
for z,ls in ((0.05,'-'),(0.15,'--'),(0.30,':')):
    r_=R[np.isclose(R[:,0],z)]
    ax[2].plot(r_[:,1],np.abs(r_[:,2]),ls,marker='o',color=O,lw=1.4 if ls=='-' else 1.1,ms=3.5)
    ax[2].plot(r_[:,1],np.abs(r_[:,4]),ls,marker='o',color=B,lw=1.4 if ls=='-' else 1.1,ms=3.5)
bb=np.linspace(0.5,4,50); ax[2].plot(bb,(bb*0.1)**2/24,color=GR,lw=1,label=r'trap $O(\hbar^2)$')
hd=[Line2D([],[],color=O,lw=1.4,label=r'$dX\,dP$'),Line2D([],[],color=B,lw=1.4,label=r'$\Lambda e^{-\beta\delta E}$'),Line2D([],[],color=GR,lw=1,label=r'trap $O(\hbar^2)$'),Line2D([],[],color=K,lw=1.4,label=r'$\zeta=0.05$'),Line2D([],[],color=K,lw=1.5,ls='--',label=r'$\zeta=0.15$'),Line2D([],[],color=K,lw=1.5,ls=':',label=r'$\zeta=0.30$')]
ax[2].legend(handles=hd[2:],frameon=False,fontsize=6.5,loc='upper left',bbox_to_anchor=(0,1.04)); ax[2].set_yscale('log'); ax[2].set_ylim(1e-5,0.6); ax[2].set_xlabel(r'$\beta$ ($\hbar=M=1$)'); ax[2].set_ylabel(r'rel. error of $Z$')
P=np.linspace(-1.5,1.5,600)
for gg,c in zip((0.5,1.0,2.0,4.0),CAT):
    kp=0.1; Dl=1.0; aa=np.sqrt(Dl**2+(gg*P)**2); dE=-kp*gg*Dl/(2*aa**2)
    ax[3].plot(P,dE/Dl,color=c,lw=1.4,label=fr'$\gamma={gg:g}$, $\zeta={kp*gg/2:.2f}$')
ax[3].axhline(0,color=GR,lw=1); ax[3].set_xlabel(r'$P$ at $X=0$'); ax[3].set_ylabel(r'$\delta E/\Delta$'); ax[3].set_ylim(-0.33,0.012); ax[3].set_yticks([0,-0.05,-0.1,-0.15,-0.2]); ax[3].legend(frameon=False,fontsize=6.2,loc='lower center',ncol=2,columnspacing=0.6,handlelength=1.2,borderaxespad=0.1)
lab([ax[1],ax[0],ax[2],ax[3]]); ax[1].texts[-1].set_x(-0.07); save(fig,'Fig_eq'); print('done')
