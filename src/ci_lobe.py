"""Conical intersection: weight of {Lambda_+ < 0} for thermal Wigner and Boltzmann ensembles."""
# Upper cone of CI h=(kap*y, -hb*gam*px/M, kap*x) in a harmonic well; Lambda_+ = 1 + kap^2 gam y/(2M|h|^3) (hbar=1, a.u.)
# thermal fraction of the upper-cone phase-space weight lying in {Lambda_+<0}  (lobe: y<0, rho^3 < y*^2 |y|)
import numpy as np
amu=1822.888486; cm=4.556335e-6; kB=3.166812e-6
def fraction(Mamu,T,kap=0.05,gam=0.5,wcm=1000.,n=161):
    M=Mamu*amu; w=wcm*cm; b=1/(kB*T)
    ys=np.sqrt(gam/(2*M*kap)); c=M*kap/gam          # p_x = c*u
    E=lambda x,y,u: (c*u)**2/(2*M)+0.5*M*w**2*(x*x+y*y)+kap*np.sqrt(x*x+y*y+u*u)
    # numerator: lobe in scaled coords
    g=np.linspace(-1,1,n); x,y,u=np.meshgrid(g,np.linspace(-1,0,n),g,indexing='ij')
    rho=np.sqrt(x*x+y*y+u*u); inside=(rho**3< -y)
    dv=(g[1]-g[0])*(1/(n-1))*(g[1]-g[0])*ys**3*c
    num=np.sum(np.exp(-b*E(ys*x,ys*y,ys*u))*inside)*dv
    # denominator: spherical coordinates in (x,y,u) are not natural; use adaptive box
    sx=np.sqrt(1/(b*M*w**2)); su=np.sqrt(M/b)/c
    L=[min(8*sx,8/(b*kap)+8*sx)]*2; Lu=min(8*su,8/(b*kap))
    m=241; gx=np.linspace(-L[0],L[0],m); gu=np.linspace(-Lu,Lu,m)
    X,Y,U=np.meshgrid(gx,gx,gu,indexing='ij')
    den=np.sum(np.exp(-b*E(X,Y,U)))*(gx[1]-gx[0])**2*(gu[1]-gu[0])*c
    return num/den, ys, num/den/1
def lobe_volume_planck(Mamu,kap=0.05,gam=0.5,n=201):
    M=Mamu*amu; ys=np.sqrt(gam/(2*M*kap)); c=M*kap/gam
    g=np.linspace(-1,1,n); x,y,u=np.meshgrid(g,np.linspace(-1,0,n),g,indexing='ij')
    inside=(np.sqrt(x*x+y*y+u*u)**3<-y)
    return inside.mean()*2*1*2, ys  # dimensionless volume in units of y*^3
def wigner_fraction(Mamu,T,kap=0.05,gam=0.5,wcm_H=1000.,n=201):
    """Wigner (thermal harmonic) initial distribution centred on the CI, promoted to the upper cone.
    Force constant fixed across isotopes: w = wH*sqrt(M_H/M)."""
    M=Mamu*amu; w=wcm_H*cm*np.sqrt(1.007825/Mamu)
    th=1/np.tanh(w/(2*kB*T)) if T>0 else 1.0
    sx2=th/(2*M*w); sp2=th*M*w/2
    ys=np.sqrt(gam/(2*M*kap)); c=M*kap/gam
    g=np.linspace(-1,1,n); x,y,u=np.meshgrid(g,np.linspace(-1,0,n),g,indexing='ij')
    inside=(np.sqrt(x*x+y*y+u*u)**3< -y)
    W=np.exp(-(ys*x)**2/(2*sx2)-(ys*y)**2/(2*sx2)-(c*ys*u)**2/(2*sp2))/((2*np.pi)**1.5*sx2*np.sqrt(sp2))
    dv=(g[1]-g[0])**2/(n-1)*ys**3*c
    return np.sum(W*inside)*dv
