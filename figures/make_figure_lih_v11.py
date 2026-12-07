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

# ---------------- LiH ----------------
T=np.load(J+'lih_table.npy')
a=np.load(J+'lih_scan_adz.npy'); R=a[:,0]; E=a[:,1:4]
L5=np.array([[float(v) for v in l.split()] for l in open(J+'lih5root.txt') if l.strip() and l.split()[0].replace('.','').isdigit() and len(l.split())==7])
Easy=L5[-1,6]  # Li(2s)+H asymptote
fig=plt.figure(figsize=(6.69,2.75),constrained_layout=True); gs=fig.add_gridspec(1,3,width_ratios=[1.15,1,1.05])
fdum=plt.figure(); ax=[fig.add_subplot(gs[0]),fdum.add_subplot(111),fig.add_subplot(gs[1]),fig.add_subplot(gs[2])]
for k,(c,nm) in enumerate(((B,r'X$^1\Sigma^+$'),(O,r'A$^1\Sigma^+$'),(G,r'C$^1\Sigma^+$'))):
    ax[0].plot(R,(E[:,k]-Easy)*Ha2eV,color=c,label=nm)
for k,c in zip(range(5),(B,O,G,Y,M5)):
    ax[0].plot(L5[:,0],(L5[:,1+k]+L5[:,6]-Easy)*Ha2eV,'o',ms=2.2,color=c if k<3 else c,mec='none',alpha=0.9)
ion=np.linspace(4,34,300); ax[0].plot(ion,((5.3917-0.7542)/Ha2eV-1/ion)*Ha2eV,color=K,ls='--',lw=0.9,label=r'Li$^+$H$^-$, $-1/R$')
for Rc in T[:,0]: ax[0].axvline(Rc,color=GR,lw=0.6,ls=':')
ax[0].set_ylim(-2.6,4.4); ax[0].set_xlim(2,35); ax[0].set_xlabel(r'$R$ ($a_0$)'); ax[0].set_ylabel(r'$E-E_{\rm Li(2s)+H}$ (eV)')
ax[0].legend(frameon=False,loc='lower right',ncol=2,fontsize=6.5,columnspacing=0.8,handlelength=1.4); ax[0].text(30,3.05,'Li(3s)',fontsize=7,color='#555'); ax[0].text(30,4.05,'Li(3p)',fontsize=7,color='#555'); ax[0].text(30,2.0,'Li(2p)',fontsize=7,color='#555'); ax[0].text(30,0.15,'Li(2s)',fontsize=7,color='#555')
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
D.set_xlabel(r'crossing and gap $2\Delta$ (cm$^{-1}$)'); D.set_ylabel(r'$\zeta$ at crossing, LiH')
D.legend(frameon=False,loc='upper left',fontsize=6.5,handletextpad=0.3)

lab([ax[0],ax[2],ax[3]]); save(fig,'Fig_lih_v11')
print('ok')
