"""Fig. 3: omitted-state bound."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,'figures','output'); os.makedirs(OUT,exist_ok=True); os.chdir(os.path.join(ROOT,'data'))
plt.rcParams.update({'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'lines.linewidth':1.4,'pdf.fonttype':42,'mathtext.fontset':'stix','font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
B,O,G,Y,M5,K,GR='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#191919','#9c9c9c'
r=np.load('bound_random.npy'); r2=np.load('bound_refit.npy'); lb=np.load('lih_bound.npy')
fig,ax=plt.subplots(1,3,figsize=(6.69,2.45),constrained_layout=True)
e=np.abs(r[:,0]-r[:,1]); e2=np.abs(r2[:,0]-r2[:,3])
ax[0].loglog(r[:,2],e,'o',ms=2.5,color=B,mec='none',alpha=0.8,label='spectral truncation')
ax[0].loglog(r2[:,2],e2,'^',ms=2.5,color=O,mec='none',alpha=0.8,label='refitted two-state model')
lim=[1e-4,1e3]; ax[0].plot(lim,lim,color=K,lw=0.9); ax[0].set_xlim(lim); ax[0].set_ylim(1e-6,1e3)
ax[0].text(2e-4,40,'error = bound',fontsize=6.5,rotation=38,color='#333')
ax[0].set_xlabel(r'bound $B_k/\hbar$'); ax[0].set_ylabel(r'$|F_k-F_{kl}|$'); ax[0].legend(frameon=False,loc='lower right',fontsize=6.3)
hb=0.3; Lp=1+hb*r[:,1]; Bh=hb*r[:,2]; Lex=1+hb*r[:,0]
cls=np.where(Lp-Bh>0,1,np.where(Lp+Bh<0,-1,0))
cats=[(cls==1).sum(),(cls==0).sum(),(cls==-1).sum()]
CC={1:B,0:GR,-1:'#c2352f'}
a1=ax[1]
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
a1.set_xticklabels(['$-10^2$','$-10$','$-1$','0','1','10','$10^2$'],fontsize=6.5); a1.set_yticklabels(['$-10^2$','$-10$','$-1$','0','1','10','$10^2$'],fontsize=6.5)
R=lb[0]
for (tp,tj,c,nm) in ((lb[1],lb[2],B,'X'),(lb[3],lb[4],O,'A')):
    ax[2].plot(R,np.abs(tp),color=c,label=f'{nm}: pair term')
    ax[2].plot(R,np.abs(tj),color=c,ls='--',lw=1.0,label=f'{nm}: omitted state')
ax[2].set_yscale('log'); ax[2].set_ylim(1e-8,1e-3); ax[2].set_xlim(2.4,12)
ax[2].set_xlabel(r'$R$ ($a_0$)'); ax[2].set_ylabel(r'$|\hbar F|$ contribution, LiH'); ax[2].legend(frameon=False,fontsize=6.2,ncol=2,loc='upper right')
for a,l in zip(ax,'abc'): a.text(-0.2,1.03,l+')',transform=a.transAxes,fontsize=9.5,fontweight='bold',va='bottom')
fig.savefig(os.path.join(OUT,'Fig_bound.png'),dpi=300); fig.savefig(os.path.join(OUT,'Fig_bound.pdf'))
