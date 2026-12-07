"""v11 Fig. 3: crossings. a) weight of the negative region (half-Planck-cell bound); b) conical-intersection lobe; c) certified sign test."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,'figures','output'); os.makedirs(OUT,exist_ok=True); os.chdir(os.path.join(ROOT,'data'))
plt.rcParams.update({'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'lines.linewidth':1.4,'pdf.fonttype':42,'mathtext.fontset':'stix','font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
B,O,G,Y,M5,K,GR='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#191919','#9c9c9c'; CAT=[B,O,G,Y,M5]
fig,ax=plt.subplots(1,3,figsize=(6.69,2.55),constrained_layout=True)
# a) weight of the negative region
zz=np.logspace(-1,3,400); Vn=np.where(zz>1,(zz-1.5*zz**(2/3)+0.5)/(2*zz),0)
A=ax[0]; A.plot(zz,Vn,color=B,lw=1.5,label=r'$V_-/2\pi\hbar$')
pts=np.load('vminus_pts.npy'); A.plot(pts[:,0],pts[:,1],'o',ms=4,mfc='white',mec=B,label='numerical')
A.plot(zz,np.where(zz>1,(zz**(2/3)-1)/(4*zz),0),color=O,lw=1.4,ls='--',label=r'area$(\Lambda<0)/2\pi\hbar$')
A.axhline(0.5,color=GR,lw=0.9,ls=':'); A.axvline(1,color=GR,lw=0.9,ls=':')
A.text(0.12,0.465,r'half a Planck cell',fontsize=6.5,color='#555'); A.text(0.13,0.03,r'$\Lambda>0$',fontsize=7,color=B)
A.set_xscale('log'); A.set_ylim(0,0.8); A.set_xlim(0.1,1e3); A.set_xlabel(r'$\zeta$'); A.set_ylabel('phase-space weight')
A.legend(frameon=False,fontsize=6.3,loc='upper right',handlelength=1.5,borderaxespad=0.1)
# b) conical-intersection lobe along x=p_x=0
C=ax[1]; hb=1; kap,M=0.05,1837.0; yy=np.linspace(0.0015,0.15,600)
for gam,c in zip((0.1,0.25,0.5,1.0),CAT):
    Ac=hb**2*kap**2*gam/(2*M); L=1-Ac*yy/np.maximum(np.abs(kap*yy),1e-12)**3
    C.plot(yy,np.clip(L,-6,2),color=c,lw=1.4,label=fr'${gam}$')
    ys=hb*np.sqrt(gam/(2*M*kap)); C.plot(ys,0,'|',color=c,ms=10,mew=2)
C.axhline(0,color=GR,lw=0.9); C.set_ylim(-6,1.5); C.set_xlim(0,0.15); C.set_xlabel(r'distance from the seam $y$ ($a_0$)'); C.set_ylabel(r'$\Lambda$ at $x=p_x=0$')
C.legend(frameon=False,fontsize=6.5,loc='lower right',title=r'$\gamma$ ($a_0^{-1}$), ticks: $y_*$',title_fontsize=6.3)
r=np.load('bound_random.npy'); hb=0.3; Lp=1+hb*r[:,1]; Bh=hb*r[:,2]; Lex=1+hb*r[:,0]
cls=np.where(Lp-Bh>0,1,np.where(Lp+Bh<0,-1,0))
cats=[(cls==1).sum(),(cls==0).sum(),(cls==-1).sum()]
CC={1:B,0:GR,-1:'#c2352f'}
a1=ax[2]
a1.set_xscale('symlog',linthresh=1,linscale=0.8); a1.set_yscale('symlog',linthresh=1,linscale=0.8)
lo,hi=-200,200
a1.fill_between([0,hi],lo,0,color='#c2352f',alpha=0.07,lw=0); a1.fill_between([lo,0],0,hi,color='#c2352f',alpha=0.07,lw=0)
ytop=3e4
order=np.argsort(Bh)[::-1]
for i in order:
    c=CC[cls[i]]; a1.plot([Lp[i]-Bh[i],Lp[i]+Bh[i]],[Lex[i],Lex[i]],color=c,lw=0.6,alpha=0.45 if cls[i]==0 else 0.7)
for k in (1,0,-1):
    m=cls==k; a1.plot(Lp[m],Lex[m],'o',ms=2.2,color=CC[k],mec='none',zorder=5)
a1.plot([lo,hi],[lo,hi],color=K,lw=0.7,ls=':')
a1.axhline(0,color='#777',lw=0.6); a1.axvline(0,color='#777',lw=0.6)
a1.set_xlim(lo,hi); a1.set_ylim(lo,ytop); a1.axhline(hi,color='#c8c8c8',lw=0.5)
a1.set_xlabel(r'pair estimate $\Lambda_{\rm pair}\pm B_k$'); a1.set_ylabel(r'exact $\Lambda$ ($\hbar=0.3$)')
a1.legend(handles=[Line2D([],[],color=B,marker='o',ms=3,lw=0.8,label=f'certified $\\Lambda>0$: {cats[0]}'),Line2D([],[],color=GR,marker='o',ms=3,lw=0.8,label=f'unresolved: {cats[1]}'),Line2D([],[],color='#c2352f',marker='o',ms=3,lw=0.8,label=f'certified $\\Lambda<0$: {cats[2]}')],frameon=False,loc='upper left',fontsize=5.8,handlelength=1.3,borderaxespad=0.1)
a1.set_xticks([-100,-10,-1,0,1,10,100]); a1.set_yticks([-100,-10,-1,0,1,10,100])
from matplotlib.ticker import NullLocator; a1.yaxis.set_minor_locator(NullLocator()); a1.xaxis.set_minor_locator(NullLocator())

ax[2].set_ylabel(r'exact $\Lambda$')
tl=['$-100$','$-10$','$-1$','0','1','10','100']; ax[2].set_xticklabels(tl); ax[2].set_yticklabels(tl)
for a,l in zip(ax,'abc'): a.text(-0.2,1.03,l+')',transform=a.transAxes,fontsize=9.5,fontweight='bold',va='bottom')
fig.savefig(os.path.join(OUT,'Fig_crossings.png'),dpi=300); fig.savefig(os.path.join(OUT,'Fig_crossings.pdf'))
print('ok')
