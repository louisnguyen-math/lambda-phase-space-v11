import os
H=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(H,'..','figures','output'); os.makedirs(OUT,exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'lines.linewidth':1.4,'mathtext.fontset':'stix','font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
B='#257de0'; O='#f26b2a'; K='#191919'; GR='#9c9c9c'
cm=LinearSegmentedColormap.from_list('s',['#ffffff','#dbe8f7','#7fb0e8','#257de0','#163f8a','#0b1f45'])
D=np.load(os.path.join(H,'dens_g4.0_b1.0.npz')); x,P=D['x'],D['P']; sel_x=(x>-6)&(x<6); sel_p=(P>-3.2)&(P<3.2)
maps=[D['W'],D['bare'],D['corr']]; vmax=max(m[np.ix_(sel_x,sel_p)].max() for m in maps)
fig=plt.figure(figsize=(6.69,4.6),constrained_layout=True)
gs=fig.add_gridspec(2,3,height_ratios=[1.05,1])
axs=[fig.add_subplot(gs[0,i]) for i in range(3)]
labs=['exact quantum','bare, $e^{-\\beta E}$','corrected, $\\Lambda e^{-\\beta(E+\\delta E)}$']
for a,mp,lb in zip(axs,maps,labs):
    im=a.pcolormesh(x[sel_x],P[sel_p],mp[np.ix_(sel_x,sel_p)].T,cmap=cm,vmin=0,vmax=vmax,shading='auto',rasterized=True)
    a.contour(x[sel_x],P[sel_p],D['W'][np.ix_(sel_x,sel_p)].T,levels=[0.1,0.2,0.3],colors='#f2b705',linewidths=0.6)
    a.set_xlabel(r'$X$'); a.text(0.03,0.96,lb,transform=a.transAxes,fontsize=7,va='top',color=K,bbox=dict(fc='white',ec='none',alpha=0.8,pad=1.2))
axs[0].set_ylabel(r'$P$')
for a in axs[1:]: a.set_yticklabels([])
cb=fig.colorbar(im,ax=axs,shrink=0.85,pad=0.01); cb.set_label('upper-band density'); cb.outline.set_visible(False)
d=fig.add_subplot(gs[1,0:2]); j0=np.argmin(abs(P)); i0=np.argmin(abs(x))
d.plot(x,D['W'][:,j0],color=K,lw=1.8,label='exact'); d.plot(x,D['bare'][:,j0],color=O,ls='--',label='bare'); d.plot(x,D['corr'][:,j0],color=B,label='corrected')
d.set_xlim(-6,6); d.set_xlabel(r'$X$ at $P=0$'); d.set_ylabel('density'); d.legend(frameon=False,loc='upper right')
e=fig.add_subplot(gs[1,2]); dd=np.vstack([np.load(os.path.join(H,'disc_gamma_hb0.5_main.npy')),np.load(os.path.join(H,'disc_gamma_hb0.5_small.npy'))])
r=dd[(dd[:,3]==1.0)]; r=r[np.argsort(r[:,2])]
e.plot(r[:,2],100*np.abs(r[:,4]),'o-',ms=3,color=O,label='bare'); e.plot(r[:,2],100*np.abs(r[:,5]),'o-',ms=3,color=B,label='corrected')
e.set_xscale('log'); e.set_yscale('log'); e.set_xlabel(r'$\zeta$'); e.set_ylabel('error of $Z_+$ (%)'); e.set_ylim(1,150); e.legend(frameon=False,loc='upper left')
for a,l in zip(axs+[d,e],'abcde'): a.text(-0.12 if a in axs else -0.1,1.03,l+')',transform=a.transAxes,fontsize=9.5,fontweight='bold',va='bottom')
fig.savefig(os.path.join(OUT,'Fig_correction.png'),dpi=300); fig.savefig(os.path.join(OUT,'Fig_correction.pdf'))
