from section_force_box import *; from section_force_box import setup
def study(V,fade,rho,theta,p=None):
    p=p or setup(V); R=relax(p); C=R.cases[0]; pl=R.evaluate([F.Fade(0,1,1.)],1).value; ref=C.reference.copy(); FF=abs(C.force).sum()
    ev=lambda f,n=3:(lambda b:None if b is None else 100*(b.value/pl-1))(R.evaluate([f],n))
    fo=F.Fade(.42,round(.8*p.ny),.88); o=ev(fo,3); c0=C.c.copy(); print(f'V{V} open +{o:.2f} c0/F',np.round(c0/FF,4),flush=True)
    # centre
    b=-.5/np.tan(theta/2); P=2*abs(fade.kappa)*b; r1,r2=rho[0]*FF,rho[1]*FF
    C.c0=c0; C.theta=theta; C.extra=-P*(fade.alpha*r2**2+r1**2/fade.alpha); x=np.arange(p.nx)+.5; q=ref.copy(); end=np.where((x<p.nx/2)[:,None],c0,c0+C.T-C.B); q+=np.linspace(0,1,p.ny+1)[:,None,None]*(end-q[-1]); C.reference=q; R.density=None
    print('  centre +%.2f (penalty %.2f%%) c'%(ev(fade,4),100*C.extra/pl),np.round(C.c/FF,4),flush=True)
    C.c0=None; C.theta=np.pi
    for n,r in (((1,0),r1),((-1,0),r1),((0,1),r2),((0,-1),r2)):
        n=np.array(n,float); t=n@c0+r; best=-9; mu=.5*pl/FF*.05
        def val(m):
            C.mu=m*n; C.extra=m*t; C.reference=ref.copy(); R.density=None; v=ev(fo,3); return -v
        z=so.minimize_scalar(val,bounds=(0,pl/FF*.6),method='bounded',options=dict(maxiter=12)); print('  outside',n,'+%.2f'%-z.fun,'mu %.3g'%(z.x*FF/pl),flush=True)
    C.mu=np.zeros(2)
import scipy.optimize as so
if __name__=='__main__':
    study(.5,F.Fade(.455,round(.45*30),.77),(.2,.05),1.7*np.pi)
    study(.3,F.Fade(.45,round(.4*30),.74),(.2,.05),1.7*np.pi)
