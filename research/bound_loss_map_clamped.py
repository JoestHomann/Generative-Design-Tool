# pointwise loss for faded cases, from the relaxed solution with plain nu
from laminate_starts import *; from dataclasses import replace; from gdt import faded_bound as F
for k,V in (('ends',.5),('clamped',.5),('clamped',.3)):
    p=replace(case(k,V,240 if k!='clamped' else 160),thickness=1.); b=sb.best_faded_bound(p,sb.boundary(p)); nu=p.material.poissons_ratio; st=b.stretch; fr=b.fades[0]
    kc=fr.profile(p.nx,st); kc=(kc[1:]+kc[:-1])/2; lam_=b.level; us,x=sb._relaxed_solution(p,[nu]); u=us[0]; D=fem.element_dofs(p.nx,p.ny)
    B=np.array([[-.5,0,.5,0,.5,0,-.5,0],[0,-.5,0,-.5,0,.5,0,.5],[-.5,-.5,-.5,.5,.5,.5,.5,-.5]]); C=np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu*nu); s=(u[D]@B.T@C)*x[:,None]
    def f(k_):
        k_=np.broadcast_to(k_,(p.ny,p.nx)).ravel(); v=nu+k_; a=np.maximum(s[:,0]**2+s[:,1]**2-2*v*s[:,0]*s[:,1]+2*(1+v)*s[:,2]**2,0); return (np.where(a>=lam_,a+lam_,2*np.sqrt(lam_*a))+2*k_*(s[:,0]*s[:,1]-s[:,2]**2)).reshape(p.ny,p.nx)
    K=np.linspace(-1-nu+1e-6,1-nu-1e-6,100); G=np.array([f(q) for q in K]); col=G.sum(1); o=f(kc)
    print(k,V,fr,'loss vs kappa(x,y) %.2f%%, vs kappa(x) %.2f%%'%(100*(G.max(0).sum()-o.sum())/b.value,100*(col.max(0).sum()-o.sum())/b.value)); print('  best kappa(x)',K[col.argmax(0)][p.nx//24::p.nx//12].round(2)); print('  loss by x twelfth',(100*(G.max(0)-o)/b.value).sum(0).reshape(12,-1).sum(1).round(2) if p.nx%12==0 else (100*(G.max(0)-o)/b.value).sum(0).reshape(10,-1).sum(1).round(2),flush=True)
