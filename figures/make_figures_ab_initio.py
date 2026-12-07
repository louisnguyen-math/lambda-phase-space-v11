"""Figs. 1 (hero), 5 (count), 7 (LiH)."""
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT=os.path.join(ROOT, 'figures', 'output'); os.makedirs(OUT, exist_ok=True)
os.chdir(os.path.join(ROOT, 'data'))
import numpy as np, pickle, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'lines.linewidth':1.4,'pdf.fonttype':42,'mathtext.fontset':'stix','font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
div=LinearSegmentedColormap.from_list('d',['#c2352f','#efefef','#257de0'])
B,O,G,Y,M5,K,GR='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#191919','#9c9c9c'
J=''
def lab(ax,x=-0.17):
    for a,l in zip(ax,'abcdef'): (a.text2D if hasattr(a,'text2D') else a.text)(x,1.03,l+')',transform=a.transAxes,fontsize=9.5,fontweight='bold',va='bottom')
def save(fig,name): fig.savefig(os.path.join(OUT,name+'.png'),dpi=300); fig.savefig(os.path.join(OUT,name+'.pdf'))
amu=1822.888486; mLi,mH,mD,mT=7.016003,1.007825,2.014102,3.016049; Ha2cm=219474.63; Ha2eV=27.211386
# ---------------- hero ----------------
fig=plt.figure(figsize=(6.69,3.0),constrained_layout=True); gsh=fig.add_gridspec(1,2,width_ratios=[1,1.25],wspace=0.08)
ax=[fig.add_subplot(gsh[0],projection='3d',computed_zorder=False),fig.add_subplot(gsh[1])]
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
A3=ax[0]; z=3.0; Rm=2.8; prof=lambda r_,zz:1-zz/(1+r_**2)**1.5
rr=np.linspace(0,Rm,90); th=np.linspace(0,2*np.pi,140); RR,TH=np.meshgrid(rr,th); XX=RR*np.cos(TH); PP=RR*np.sin(TH); LL=prof(RR,z)
nrm=TwoSlopeNorm(0,-2,1); tt=np.linspace(0,2*np.pi,240)
A3.add_collection3d(Poly3DCollection([list(zip(Rm*1.08*np.cos(tt),Rm*1.08*np.sin(tt),0*tt))],facecolor='#8c8c8c',alpha=0.14,edgecolor='#a0a0a0',lw=0.6),zs=0)
A3.plot_surface(XX,PP,LL,facecolors=div(nrm(LL)),rstride=1,cstride=1,linewidth=0,antialiased=False,shade=False,zorder=2)
r0=np.sqrt(z**(2/3)-1); A3.plot(r0*np.cos(tt),r0*np.sin(tt),0*tt,color=K,lw=2.0,zorder=7)
A3.plot(Rm*np.cos(tt),Rm*np.sin(tt),prof(Rm,z)+0*tt,color='#174f8f',lw=0.7,zorder=7)
A3.plot([0,0],[0,0],[1,1-z],color='#555',lw=0.7,ls=':',zorder=8)
A3.text(0.18,0.0,1-z-0.1,r'$1-\zeta$',fontsize=8,zorder=9)
from mpl_toolkits.mplot3d import proj3d
def _ann(txt,pt,xyt,col):
    x2,y2,_=proj3d.proj_transform(*pt,A3.get_proj())
    A3.annotate(txt,xy=(x2,y2),xycoords='data',xytext=xyt,textcoords='axes fraction',fontsize=7,color=col,va='center',
                arrowprops=dict(arrowstyle='-',lw=0.6,color=col,shrinkA=1,shrinkB=1))
A3.grid(False)
for ax_ in (A3.xaxis,A3.yaxis,A3.zaxis): ax_.pane.set_alpha(0); ax_.pane.set_edgecolor('none')
A3.set_box_aspect(None,zoom=1.04); A3.set_zlim(-2.1,1.15); A3.set_xlim(-Rm,Rm); A3.set_ylim(-Rm,Rm); A3.view_init(elev=24,azim=-58)
A3.set_xlabel(r'$\kappa X/\Delta$',labelpad=-7); A3.set_ylabel(r'$\hbar\gamma P/M\Delta$',labelpad=-7); A3.set_zlabel(r'$\Lambda$',labelpad=-12)
A3.tick_params(pad=-3,labelsize=6.5); A3.set_xticks([-2,0,2]); A3.set_yticks([-2,0,2]); A3.set_zticks([-2,-1,0,1])
_ann(r'$\Lambda\to1$: Born–Oppenheimer limit',(Rm*np.cos(0.9),Rm*np.sin(0.9),prof(Rm,z)),(0.46,0.97),'#174f8f')
_ann(r'$\Lambda>0$: symplectic, preserved',(-1.55,-0.55,prof(1.65,z)),(-0.02,0.86),'#174f8f')
_ann(r'$\Lambda=0$: Lagrangian',(-r0,0.0,0.0),(-0.02,0.50),K)
_ann(r'$\Lambda<0$: symplectic, reversed',(-0.5,0.0,prof(0.5,z)),(-0.02,0.26),'#a52a25')
T=np.load(J+'lih_table.npy')
gx=np.logspace(-2,4.6,400); gy=np.logspace(-0.3,3.6,400); GX,GY=np.meshgrid(gx,gy)
lz=2*np.log10(GY/GX)
im2=ax[1].pcolormesh(GX,GY,np.clip(lz,-6,4),cmap=div.reversed(),norm=TwoSlopeNorm(0,-6,4),shading='auto',alpha=0.55,rasterized=True)
for e in range(-6,5,2):
    if e==0: continue
    yy=gx*10**(e/2); ax[1].plot(gx,yy,color='#777',lw=0.5,ls=':')
    (yl:={-2:1.2,-4:1.2,-6:6.0}[e],xl:=yl/10**(e/2)) if e<0 else (xl:=10**(0.4),yl:=10**(0.4+e/2))
    if 0.6<yl<3e3 and 1.2e-2<xl<3e4: ax[1].text(xl,yl*1.15,fr'$10^{{{e}}}$',fontsize=6,color='#555',rotation=33,ha='center',va='bottom')
ax[1].plot(gx,gx,color=K,lw=1.4); ax[1].text(9,11.5,r'$\zeta=1$: $\Lambda=0$ frontier',fontsize=7,rotation=33,ha='center',va='bottom')
# conical intersections: horizontal lines (gap = 2 kappa |y| shrinks at the seam)
kap,gam=0.05,0.5
for Ma,c,nm in ((mH,B,'H'),(mD,O,'D'),(mT,G,'T')):
    gc=2*np.sqrt(kap*gam/(2*Ma*amu))*Ha2cm
    ax[1].plot([1.5e-2,3e4],[gc,gc],color=c,lw=1.0,ls='--')
    ax[1].plot(gc,gc,'o',ms=4,mfc='white',mec=c,mew=1)
names=['X–A','A–C','3s','3p']
for i,nm in enumerate(names):
    g=T[i,1]; zs=T[i,3:6]; ys=g*np.sqrt(zs)
    ax[1].plot([g]*3,ys,color='#555',lw=0.6)
    for y_,c,mk in zip(ys,(B,O,G),('o','s','^')): ax[1].plot(g,y_,mk,color=c,ms=4.5,mec='white',mew=0.5)
    ax[1].text(g*1.2,ys[0],nm,fontsize=6.5,va='center')
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlim(1e-2,4e4); ax[1].set_ylim(0.5,4e3)
ax[1].set_xlabel(r'gap $2\Delta$ (cm$^{-1}$)'); ax[1].set_ylabel(r'critical gap $2\Delta_c=2\hbar\sqrt{\kappa\gamma/2\mu}$ (cm$^{-1}$)')
ax[1].text(2.0e-2,1.45e3,r'conical intersections (H, D, T top to bottom)',fontsize=6.5,color='#333',va='bottom')
ax[1].text(0.03,0.97,r'$\zeta>1$: negative lobe',transform=ax[1].transAxes,fontsize=7,va='top',color='#8a1f1a')
ax[1].text(0.97,0.04,r'$\zeta<1$: $\Lambda>0$ everywhere',transform=ax[1].transAxes,fontsize=7,ha='right',color='#174f8f')
hd=[Line2D([],[],marker='o',color=B,ls='none',ms=4.5,label='LiH'),Line2D([],[],marker='s',color=O,ls='none',ms=4.5,label='LiD'),Line2D([],[],marker='^',color=G,ls='none',ms=4.5,label='LiT'),Line2D([],[],color=K,ls='--',lw=1,label='conical intersection')]
ax[1].legend(handles=hd,frameon=False,loc='upper left',bbox_to_anchor=(0.0,0.80),fontsize=6.5)
lab(ax,-0.2); save(fig,'Fig_hero')
# ---------------- LiH ----------------
a=np.load(J+'lih_scan_adz.npy'); R=a[:,0]; E=a[:,1:4]
L5=np.array([[float(v) for v in l.split()] for l in open(J+'lih5root.txt') if l.strip() and l.split()[0].replace('.','').isdigit() and len(l.split())==7])
Easy=L5[-1,6]  # Li(2s)+H asymptote
fig=plt.figure(figsize=(6.69,4.6),constrained_layout=True); gs=fig.add_gridspec(2,3,width_ratios=[1.15,1,1])
ax=[fig.add_subplot(gs[:,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[:,2]),fig.add_subplot(gs[1,1])]
for k,(c,nm) in enumerate(((B,r'X$^1\Sigma^+$'),(O,r'A$^1\Sigma^+$'),(G,r'C$^1\Sigma^+$'))):
    ax[0].plot(R,(E[:,k]-Easy)*Ha2eV,color=c,label=nm)
for k,c in zip(range(5),(B,O,G,Y,M5)):
    ax[0].plot(L5[:,0],(L5[:,1+k]+L5[:,6]-Easy)*Ha2eV,'o',ms=2.2,color=c if k<3 else c,mec='none',alpha=0.9)
ion=np.linspace(4,34,300); ax[0].plot(ion,((5.3917-0.7542)/Ha2eV-1/ion)*Ha2eV,color=K,ls='--',lw=0.9,label=r'Li$^+$H$^-$, $-1/R$')
for Rc in T[:,0]: ax[0].axvline(Rc,color=GR,lw=0.6,ls=':')
ax[0].set_ylim(-2.6,4.4); ax[0].set_xlim(2,35); ax[0].set_xlabel(r'$R$ ($a_0$)'); ax[0].set_ylabel(r'$E-E_{\rm Li(2s)+H}$ (eV)')
ax[0].legend(frameon=False,loc='lower right',ncol=2); ax[0].text(30,3.05,'Li(3s)',fontsize=7,color='#555'); ax[0].text(30,4.05,'Li(3p)',fontsize=7,color='#555'); ax[0].text(30,2.0,'Li(2p)',fontsize=7,color='#555'); ax[0].text(30,0.15,'Li(2s)',fontsize=7,color='#555')
def zR(mB,k,frame=0):
    gLi,gH,df,dx=a[:,4+4*k:8+4*k].T; Dl=(E[:,k+1]-E[:,k])/2
    mu=mLi*mB/(mLi+mB)*amu; ge=(mLi*gH-mB*gLi)/(mLi+mB)
    return np.abs(ge*(dx if frame else df))/(mu*Dl)
for k,ls in ((0,'-'),(1,'--')):
    for mB,c in ((mH,B),(mD,O),(mT,G)): ax[1].plot(R,zR(mB,k),ls,color=c)
for j,(mB,c,mk) in enumerate(((mH,B,'o'),(mD,O,'s'),(mT,G,'^'))): ax[1].plot(T[2:,0],T[2:,3+j],mk,color=c,ms=4.5,mec='white',mew=0.6)
ax[1].set_yscale('log'); ax[1].set_ylim(1e-7,1e-2); ax[1].set_xlim(2,35); ax[1].set_xlabel(r'$R$ ($a_0$)'); ax[1].set_ylabel(r'$\zeta(R)$')
hd=[Line2D([],[],color=B,label='LiH'),Line2D([],[],color=O,label='LiD'),Line2D([],[],color=G,label='LiT'),Line2D([],[],color=K,label='X–A'),Line2D([],[],color=K,ls='--',label='A–C'),Line2D([],[],color=K,marker='o',ls='none',ms=4,label='outer crossings')]
ax[1].legend(handles=hd[3:],frameon=False,loc='upper left',fontsize=6.3)
gap=T[:,1]
for j,(c,mk,nm) in enumerate(((B,'o','LiH'),(O,'s','LiD'),(G,'^','LiT'))):
    ax[2].plot(gap,T[:,3+j],mk,color=c,ms=5,mec='white',mew=0.6,label=nm)
    s=np.polyfit(np.log(gap),np.log(T[:,3+j]),1); gg=np.logspace(-2,4.2,50); ax[2].plot(gg,np.exp(np.polyval(s,np.log(gg))),color=c,lw=0.9,ls=':')
ax[2].axhline(1,color=GR,lw=0.8); ax[2].text(2e3,1.4,r'$\zeta=1$',fontsize=7,color='#555')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel(r'gap $2\Delta$ (cm$^{-1}$)'); ax[2].set_ylabel(r'$\zeta$ at crossing'); ax[2].legend(frameon=False,loc='upper right',bbox_to_anchor=(1,0.85))
ax[2].text(0.03,0.06,r'fit: $\zeta\propto(2\Delta)^{-0.77}$ (LiH)',transform=ax[2].transAxes,fontsize=7,color='#555')
D=ax[3]; xi=np.arange(4); zm=T[:,3]; zf=T[:,6]
for i in xi:
    D.plot([i,i],[zm[i],zf[i]],color='#b9b9b9',lw=2.4,solid_capstyle='round',zorder=1)
D.plot(xi,zm,'o',color=B,ms=6.5,mec='white',mew=0.8,zorder=3,label='moving frame')
D.plot(xi,zf,'o',color=O,ms=6.5,mfc='white',mew=1.4,zorder=2,label='fixed frame')
for i in xi:
    D.text(i,max(zm[i],zf[i])*1.9,rf'$\times{zf[i]/zm[i]:.2f}$',ha='center',fontsize=7,color='#333')
D.axvspan(-0.5,1.5,color=O,alpha=0.06,lw=0); D.axvspan(1.5,3.5,color=B,alpha=0.05,lw=0)
D.text(0.5,4.2e-5,'inner',ha='center',fontsize=7,color='#a3501d'); D.text(2.5,4.2e-5,'outer',ha='center',fontsize=7,color='#174f8f')
D.set_yscale('log'); D.set_ylim(3e-5,2e-2); D.set_xlim(-0.5,3.5)
D.set_xticks(xi); D.set_xticklabels([f'{a}/{b}\n{g:,.0f}'.replace(',', r'$\,$') for (a,b),g in zip(((1,2),(2,3),(3,4),(4,5)),T[:,1])],fontsize=6.8)
D.set_xlabel(r'crossing (states) and gap $2\Delta$ (cm$^{-1}$)'); D.set_ylabel(r'$\zeta$ at crossing, LiH')
D.legend(frameon=False,loc='upper left',fontsize=6.5,handletextpad=0.3)
lab(ax); save(fig,'Fig_lih')
# ---------------- counting + CI Wigner ----------------
fig,ax=plt.subplots(2,2,figsize=(6.69,5.0),constrained_layout=True); ax=ax.ravel()
C=np.load(J+'qd_count.npy')
C=np.load(J+'four_count.npy'); xb=np.arange(len(C)); wb=0.2
for k,(j,c,nm) in enumerate(((2,O,r'(i) $dX\,dP$, $E$'),(3,GR,r'(ii) $\Lambda$, $E$'),(4,Y,r'(iii) $dX\,dP$, $E+\delta E$'),(5,B,r'(iv) $\Lambda$, $E+\delta E$'))):
    ax[0].bar(xb+(k-1.5)*wb,C[:,j],width=wb*0.92,color=c,label=nm,edgecolor='white',linewidth=0.3)
for x_,(a_,b_) in zip(xb,C[:,[2,5]]): ax[0].text(x_+1.5*wb,b_*1.12,f'{a_/b_:.0f}$\\times$',ha='center',va='bottom',fontsize=5.8,color='#174f8f')
ax[0].set_xticks(xb); ax[0].set_xticklabels([f'{z:.3f}'.rstrip('0') for z in C[:,1]],rotation=45,fontsize=6.5)
ax[0].set_yscale('log'); ax[0].set_ylim(5e-3,2.5); ax[0].set_xlabel(r'$\zeta$'); ax[0].set_ylabel('mean |counting error| (states)'); ax[0].legend(frameon=False,loc='upper left',ncol=2,fontsize=6.0,columnspacing=0.8,handlelength=1.2)
S=np.load(J+'stair.npy',allow_pickle=True).item()
Eu=S['Eu']; n=np.arange(len(Eu))
for k,c,mk,nm in (('plain',O,'o',r'$dX\,dP$'),('lam',GR,'s',r'$\Lambda\,dX\,dP$'),('full',B,'^',r'$\Lambda\,dX\,dP$, $E+\delta E$')):
    ax[1].plot(n,np.interp(Eu,S['Es'],S[k])-n-0.5,'-'+mk,color=c,ms=4,label=nm)
ax[1].axhline(0,color=GR,lw=0.8); ax[1].set_xlabel(r'upper-band level $n$ ($\zeta=0.125$)'); ax[1].set_ylabel(r'$N_{\rm sc}(E_n)-(n+\frac{1}{2})$'); ax[1].legend(frameon=False,loc='upper left'); ax[1].set_ylim(-0.05,0.55)
W=np.load(J+'ci_wig.npy'); Cb=np.load(J+'ci_iso.npy')
for Ma,c,mk,nm in ((mH,B,'o','H'),(mD,O,'s','D'),(mT,G,'^','T')):
    w=W[np.isclose(W[:,0],Ma)]; ax[2].plot(np.maximum(w[:,1],1),w[:,2],'-'+mk,color=c,ms=3.5,label=f'{nm}, Wigner')
    cb_=Cb[np.isclose(Cb[:,0],Ma)]; ax[2].plot(cb_[:,1],cb_[:,2],'--'+mk,color=c,ms=3.5,mfc='white',lw=1.0,label=f'{nm}, Boltzmann')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlim(30,2500); ax[2].set_xlabel(r'$T$ (K)'); ax[2].set_ylabel(r'weight in $\{\Lambda_+<0\}$'); ax[2].legend(frameon=False,ncol=2,loc='lower left',fontsize=6.5)
ax[2].set_ylim(1e-4,2)
# lobe slice x=0 in (y,px), H, Wigner contours
kap,gam,M=0.05,0.5,mH*amu; w=1000*4.556335e-6
y=np.linspace(-0.12,0.06,500); px=np.linspace(-15,15,500); Yg,Pg=np.meshgrid(y,px)
h=np.sqrt((kap*Yg)**2+(gam*Pg/M)**2); Lp=1+kap**2*gam*Yg/(2*M*np.maximum(h,1e-14)**3)
im=ax[3].pcolormesh(Yg,Pg,np.clip(Lp,-3,3),cmap=div,norm=TwoSlopeNorm(0,-3,3),shading='auto',rasterized=True)
ax[3].contour(Yg,Pg,Lp,[0],colors=K,linewidths=1.0)
Wg=np.exp(-Yg**2*M*w-Pg**2/(M*w)); ax[3].contour(Yg,Pg,Wg,[np.exp(-2),np.exp(-0.5)],colors=GR,linewidths=0.8,linestyles=['--','-'])
ax[3].set_xlabel(r'$y$ ($a_0$), $x=0$'); ax[3].set_ylabel(r'$p_x$ (a.u.)'); cb=fig.colorbar(im,ax=ax[3],shrink=0.85,pad=0.02); cb.set_label(r'$\Lambda_+$ (clipped)'); cb.outline.set_visible(False)
ax[3].text(0.03,0.92,'grey: Wigner 1$\\sigma$, 2$\\sigma$ (H)',transform=ax[3].transAxes,fontsize=7,color='#333')
lab(ax); save(fig,'Fig_count')
print('ok')
