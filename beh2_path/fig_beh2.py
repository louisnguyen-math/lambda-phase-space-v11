import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
plt.rcParams.update({'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'lines.linewidth':1.4,'mathtext.fontset':'stix','font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','xtick.color':'#555','ytick.color':'#555'})
B,O,G,Y,K,GR,R='#257de0','#f47230','#00b894','#f2a600','#191919','#9c9c9c','#c2352f'
MAPS=(0.002,0.004,0.006,0.008,0.01); CM=dict(zip(MAPS,['#2c3e9e',B,'#00a5c7',O,R]))
ystar=0.0073
def load(ds): return np.load(f'Lmap_ds{ds}_h0.0001.npy',allow_pickle=True).item()
fig,ax=plt.subplots(2,2,figsize=(6.69,5.1),constrained_layout=True); ax=ax.ravel()
# ---- a) zeta against offset, regimes, molecule inset
a=ax[0]; zr=np.load('zeta_new_0.1.npy'); zr=zr[zr[:,0]>0]; zm=zr[:,[0,4,5]]
a.axvspan(5e-4,ystar,color=R,alpha=0.08,lw=0); a.axvspan(ystar,0.15,color=B,alpha=0.06,lw=0)
dd=np.logspace(np.log10(6e-4),-1,100); a.loglog(dd,(ystar/dd)**2,color=K,lw=1,ls='--')
a.loglog(zm[:,0],zm[:,1],'o',color=B,ms=5,mec='white',zorder=5); a.loglog(zm[:,0],zm[:,2],'s',color=G,ms=3,mfc='none',mew=0.8,zorder=6)
for ds in MAPS:
    z=1-load(ds)['L']['4_Dmov'][1].min(); a.loglog(ds,z,'D',ms=6.5,mfc='none',mec=CM[ds],mew=1.2,zorder=7)
a.axhline(1,color=GR,lw=0.8)
a.text(7e-4,1.6e-3,'on the C$_{2v}$ path itself $\\zeta=0$ (symmetry)',fontsize=6.5,color=O)
a.text(6.5e-4,1.25,r'$\zeta=1$',fontsize=7,color='#555')
a.text(2.3e-3,0.0135,'$\\Lambda<0$\nregion exists',fontsize=7,color=R,ha='center',va='center')
a.text(0.028,0.22,'$\\Lambda>0$\neverywhere',fontsize=7,color=B,ha='center')
a.set_xlim(6e-4,0.12); a.set_ylim(1e-3,60)
a.set_xlabel(r'offset from the seam $\delta s$ ($a_0$)'); a.set_ylabel(r'phase-space adiabaticity number $\zeta$')
a.legend(handles=[Line2D([],[],marker='o',ls='',color=B,mec='white',ms=5,label='moving frame'),Line2D([],[],marker='s',ls='',mfc='none',mec=G,ms=3.5,label='fixed frame'),Line2D([],[],marker='D',ls='',mfc='none',mec=K,ms=5,label=r'$1-\min\Lambda$, maps'),Line2D([],[],color=K,ls='--',lw=1,label=r'$(y_*/\delta s)^2$')],frameon=False,loc='center left',bbox_to_anchor=(0.0,0.45),fontsize=6.3,handlelength=1.4)
# molecule inset
ins=a.inset_axes([0.60,0.60,0.40,0.40]); ins.set_xlim(-0.6,3.5); ins.set_ylim(-2.2,2.2); ins.set_aspect('equal'); ins.axis('off')
H=[(2.54,1.37),(2.54,-1.37)]
for h in H: ins.plot([0,h[0]],[0,h[1]],color='#bbb',lw=1.5,zorder=1)
ins.add_patch(Circle((0,0),0.42,fc='#7a8fa6',ec='white',lw=0.8,zorder=3)); ins.text(0,0,'Be',ha='center',va='center',fontsize=6.5,color='white',zorder=4)
for h in H: ins.add_patch(Circle(h,0.27,fc='#e8e8e8',ec='#888',lw=0.8,zorder=3)); ins.text(*h,'H',ha='center',va='center',fontsize=6,zorder=4)
for h,sg in zip(H,(1,-1)):
    ins.add_patch(FancyArrowPatch((h[0]+0.42,h[1]),(h[0]+0.42,h[1]+0.6*sg),arrowstyle='-|>',mutation_scale=6,color=R,lw=1))
    ins.add_patch(FancyArrowPatch((h[0]-0.42,h[1]),(h[0]-0.42,h[1]-0.6),arrowstyle='-|>',mutation_scale=6,color=B,lw=1))
ins.text(3.05,0.0,r'$\delta s$',color=R,fontsize=7,va='center'); ins.text(1.55,0.0,r'$q$',color=B,fontsize=7,va='center')
# ---- b) Lambda map at ds=0.002 with level contours
b=ax[1]; d=load(0.002); qs,Ps=d['qs'],d['Ps']; Q,P=np.meshgrid(qs,Ps,indexing='ij'); L4=d['L']['4_Dmov'][1]
lev=[-12.5,-10,-8,-6,-4,-2,-1,0,0.25,0.5,0.75,1,1.25,1.5]
cm=LinearSegmentedColormap.from_list('d',[R,'#f4f4f4',B]); norm=TwoSlopeNorm(0,-12.5,1.5)
cf=b.contourf(Q,P,np.clip(L4,-12.49,1.49),levels=lev,cmap=cm,norm=norm)
b.contour(Q,P,L4,[-10,-6,-2,-1],colors='white',linewidths=0.5,alpha=0.8)
b.contour(Q,P,L4,[0],colors=K,linewidths=1.5); b.contour(Q,P,d['L']['2_Dmov'][1],[0],colors=Y,linewidths=1.1,linestyles='--'); b.contour(Q,P,d['L']['4_Dfix'][1],[0],colors=G,linewidths=0.9,linestyles=':')
j=np.unravel_index(L4.argmin(),L4.shape); b.plot(qs[j[0]],Ps[j[1]],'x',color='white',ms=5,mew=1.2)
b.annotate(rf'$\min\Lambda={L4.min():.2f}$',(qs[j[0]],Ps[j[1]]),(0.033,-6.9),fontsize=7,color=K,arrowprops=dict(arrowstyle='-',color='#555',lw=0.6))
cb=fig.colorbar(cf,ax=b,shrink=0.9,pad=0.02,ticks=[-12,-8,-4,-1,0,1]); cb.set_label(r'$\Lambda$, second band'); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
b.set_xlabel(r'coupling coordinate $q$ ($a_0$)'); b.set_ylabel(r'momentum $P_q$ (a.u.)')
b.text(0.03,0.95,r'$\delta s=0.002\,a_0$',transform=b.transAxes,fontsize=7.5,va='top',bbox=dict(fc='white',ec='none',alpha=0.8,pad=1))
b.legend(handles=[Line2D([],[],color=K,lw=1.5,label='4 states'),Line2D([],[],color=Y,ls='--',label='2 states'),Line2D([],[],color=G,ls=':',label='fixed frame')],title=r'$\Lambda=0$',title_fontsize=6.5,frameon=True,framealpha=0.85,edgecolor='none',loc='upper right',fontsize=6.2,handlelength=1.6)
# ---- c) nested zero contours, shrinking lobe
c=ax[2]
for ds in MAPS:
    dd_=load(ds); L=dd_['L']['4_Dmov'][1]; QQ,PP=np.meshgrid(dd_['qs'],dd_['Ps'],indexing='ij')
    if L.min()<0:
        import matplotlib.colors as mc
        lc=np.array(mc.to_rgb(CM[ds])); lc=1-(1-lc)*{0.002:0.55,0.004:0.38,0.006:0.25}[ds]
        c.contourf(QQ,PP,L,levels=[L.min()-1,0],colors=[lc],zorder={0.002:1,0.004:2,0.006:3}[ds])
        c.contour(QQ,PP,L,[0],colors=[CM[ds]],linewidths=1.5,zorder=4)
c.plot(0,0,'x',color=K,ms=5,mew=1.1,zorder=6); c.text(-0.077,-7.6,r'$\min\Lambda$ ($\times$):'+'\n'+r'$-12.24$, $-2.32$, $-0.48$',fontsize=6.3,va='bottom',linespacing=1.3,zorder=6)
c.set_xlim(-0.08,0.08); c.set_ylim(-8,14.5); c.set_yticks([-5,0,5])
c.set_xlabel(r'coupling coordinate $q$ ($a_0$)'); c.set_ylabel(r'momentum $P_q$ (a.u.)')
ARE={}
for v in (0.002,0.004,0.006):
    _d=load(v); ARE[v]=(_d['L']['4_Dmov'][1]<0).sum()*(_d['qs'][1]-_d['qs'][0])*(_d['Ps'][1]-_d['Ps'][0])/(2*np.pi)
hs=[Line2D([],[],color=CM[v],lw=1.5,label=rf'$\delta s={v}\,a_0$, {ARE[v]:.3f} cells') for v in (0.002,0.004,0.006)]+[Line2D([],[],color=CM[v],lw=1.5,ls=':',label=rf'$\delta s={v}\,a_0$, none') for v in (0.008,0.01)]
c.legend(handles=hs,title=r'$\Lambda=0$ contour and area of $\{\Lambda<0\}$',title_fontsize=6.5,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.04),ncol=2,fontsize=6.0,handlelength=1.3,columnspacing=0.8)
# ---- d) depth and area against offset, stacked
sp=ax[3].get_subplotspec(); ax[3].remove()
gs=sp.subgridspec(2,1,hspace=0.06,height_ratios=[1.1,1])
e1=fig.add_subplot(gs[0]); e2=fig.add_subplot(gs[1],sharex=e1); ax[3]=e1
areas={'4_Dmov':[],'2_Dmov':[],'4_Dfix':[]}; mins={'4_Dmov':[],'2_Dmov':[],'4_Dfix':[]}
for ds in MAPS:
    dd_=load(ds); dq=dd_['qs'][1]-dd_['qs'][0]; dP=dd_['Ps'][1]-dd_['Ps'][0]
    for k in areas: areas[k].append((dd_['L'][k][1]<0).sum()*dq*dP/(2*np.pi)); mins[k].append(dd_['L'][k][1].min())
x=np.array(MAPS)*1e3; xx=np.linspace(1.75,10.6,300)
sty={'4_Dmov':dict(color=K,marker='o',ms=5,lw=1.3,ls='-',label='4 states, moving frame'),'2_Dmov':dict(color=Y,marker='s',ms=4,lw=0,mfc='none',mew=1,label='2 states'),'4_Dfix':dict(color=G,marker='^',ms=4,lw=0,mfc='none',mew=1,label='4 states, fixed frame')}
for e in (e1,e2): e.axvspan(1.5,ystar*1e3,color=R,alpha=0.07,lw=0); e.axvline(ystar*1e3,color=K,lw=0.8,ls='--')
e1.plot(xx,1-(ystar*1e3/xx)**2,color=GR,lw=1.0,ls='--',label=r'$1-(y_*/\delta s)^2$')
for k,st in sty.items(): e1.plot(x,mins[k],**st)
for xi,m,ds in zip(x,mins['4_Dmov'],MAPS): e1.plot(xi,m,'o',ms=7,mfc='none',mec=CM[ds],mew=1.3)
e1.axhline(0,color='#777',lw=0.8); e1.set_ylim(-13,1.5); e1.set_ylabel(r'$\min\Lambda$')
e1.text(ystar*1e3-0.25,-12,r'$y_*$',fontsize=7.5,ha='right')
e1.legend(frameon=False,loc='lower right',fontsize=6.2,handlelength=1.6)
plt.setp(e1.get_xticklabels(),visible=False)
for k,st in sty.items():
    st2=dict(st); st2.update(ls='none') if k=='4_Dmov' else None; e2.plot(x,areas[k],**st2)
A4=areas['4_Dmov']; e2.plot(x[:3],A4[:3],color=K,lw=1.3); e2.plot([x[2],ystar*1e3],[A4[2],0],color=K,lw=1.0,ls=':'); e2.plot([ystar*1e3,10.6],[0,0],color=K,lw=1.3)
for xi,ar,ds in zip(x,areas['4_Dmov'],MAPS): e2.plot(xi,ar,'o',ms=7,mfc='none',mec=CM[ds],mew=1.3)
e2.text(9.0,0.035,'no negative\nregion',ha='center',fontsize=7,color=B)
e2.text(3.6,0.03,'negative\nlobe',ha='center',fontsize=7,color=R)
e2.set_ylim(-0.01,0.13); e2.set_xlim(1.5,10.6); e2.set_xticks(x); e2.set_xticklabels([f'{v:g}' for v in x])
e2.set_ylabel(r'area of $\{\Lambda<0\}$'+'\n(Planck cells)'); e2.set_xlabel(r'offset from the seam $\delta s$ ($10^{-3}\,a_0$)')
for aa,l in zip(ax,'abcd'): aa.text(-0.16,1.02,l+')',transform=aa.transAxes,fontsize=9.5,fontweight='bold',va='bottom')
import os
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','figures','output'); os.makedirs(out,exist_ok=True)
fig.savefig(os.path.join(out,'Fig_beh2.png'),dpi=300); fig.savefig(os.path.join(out,'Fig_beh2.pdf'))

