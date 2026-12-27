from laminate_starts import *; from dataclasses import replace
V=float(sys.argv[1]); k=sys.argv[2]; p=replace(case(k,V,240),thickness=1.); nu=p.material.poissons_ratio
b,pl=sb.best_lower_bound(p,sb.boundary(p)); kap=b.nu[0]-nu; lam_=b.level
us,x=sb._relaxed_solution(p,b.nu); u=us[0]; D=fem.element_dofs(p.nx,p.ny); B=np.array([[-.5,0,.5,0,.5,0,-.5,0],[0,-.5,0,-.5,0,.5,0,.5],[-.5,-.5,-.5,.5,.5,.5,.5,-.5]])
n=b.nu[0]; C=np.array([[1,n,0],[n,1,0],[0,0,(1-n)/2]])/(1-n*n); s=(u[D]@B.T@C)*x[:,None]
def f(s,k,lam):
    v=nu+k; a=s[:,0]**2+s[:,1]**2-2*v*s[:,0]*s[:,1]+2*(1+v)*s[:,2]**2; a=np.maximum(a,0); det=s[:,0]*s[:,1]-s[:,2]**2
    return np.where(a>=lam,a+lam,2*np.sqrt(lam*a))+2*k*det
K=np.linspace(-1-nu+1e-6,1-nu-1e-6,120); F=np.array([f(s,k_,lam_) for k_ in K]); best=F.max(0); own=f(s,kap,lam_); los=best-own; tot=b.scaled_value
print(k,V,'kappa %.3f nu %.3f level %.3g'%(kap,n,lam_),'pointwise loss %.2f%% of LB'%(100*los.sum()/tot),'range kappa opt',np.percentile(K[F.argmax(0)],[5,25,50,75,95]).round(2))
L=los.reshape(p.ny,p.nx)/tot*100; print('loss by x tenth',L.reshape(p.ny,10,-1).sum((0,2)).round(2)); q=p.ny//10; print('by y tenth (bottom first)',L.reshape(10,q,p.nx).sum((1,2)).round(2))
G=F.reshape(len(K),p.ny,p.nx)
print('best kappa per x tenth',[round(K[G[:,:,i*p.nx//10:(i+1)*p.nx//10].sum((1,2)).argmax()],2) for i in range(10)],'gain %.2f'%(100*(sum(G[:,:,i*p.nx//10:(i+1)*p.nx//10].sum((1,2)).max() for i in range(10))-own.sum())/tot))
print('best kappa per y tenth',[round(K[G[:,i*q:(i+1)*q].sum((1,2)).argmax()],2) for i in range(10)],'gain %.2f'%(100*(sum(G[:,i*q:(i+1)*q].sum((1,2)).max() for i in range(10))-own.sum())/tot))
