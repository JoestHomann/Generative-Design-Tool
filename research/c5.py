from clamp import *; from c2h import load; import time
from scipy.optimize import minimize
nx,ny=60,30
for V in(.4,.6):
    c=Clamp(nx,ny,V,.33,[(1,load(nx,ny))]); b0,P=c.run(np.zeros(nx+1),1.,1); st=[P]; T=time.time(); knots=np.array([0,3,6,10,15,22,32,45,60])
    def f(z):
        dk=np.maximum(z[:-1],0); kn=np.interp(np.arange(nx+1),knots,np.r_[0,np.cumsum(dk)]); 
        if kn[-1]>.66: return 0
        v,Q=c.run(kn,float(np.exp(z[-1])),2,st[0]); 
        if v>0 and -v<f.b: f.b=-v; st[0]=Q
        return -v
    f.b=0; r=minimize(f,[.1,.1,.12,.12,.08,.02,.0,.0,np.log(.6)],method='Nelder-Mead',options=dict(maxfev=260,initial_simplex=None,adaptive=True))
    z=r.x; print(V,'%+.2f%%'%(100*(-r.fun/b0-1)),'kappa',np.round(np.r_[0,np.cumsum(np.maximum(z[:-1],0))],3),'alpha %.2f %.0fs'%(np.exp(z[-1]),time.time()-T),flush=True)
