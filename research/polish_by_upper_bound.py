from laminate_starts import *; from scipy.ndimage import gaussian_filter
from gdt import topology
def airy_e(p,d):
    nu=p.material.poissons_ratio; ke=sb.airy_stiffness(nu); e=np.zeros(p.n_elements); so=np.flatnonzero(d); n0=so//p.nx*(p.nx+1)+so%p.nx; nd=np.stack([n0,n0+1,n0+p.nx+2,n0+p.nx+1],1); aff=np.vstack([sb._affine(i,j) for i,j in((0,0),(1,0),(1,1),(0,1))])
    for lc,ed in zip(p.load_cases,sb.boundary(p)):
        phi=sb.equilibrated_airy(p,d,ed,nu); l=phi[(4*nd[:,:,None]+np.arange(4)).reshape(so.size,16)]; l=l-l[:,:3]@aff.T; e[so]+=lc.weight*np.einsum('ei,ij,ej->e',l,ke,l)
    return e
def polish(p,d,L,tau,sig,iters,log=True):
    ny,nx=p.ny,p.nx; V=int(d.sum()); e=airy_e(p,d); best=(e.sum(),d.copy(),e); hist=[100*(e.sum()/L-1)]; fails=0
    for it in range(iters):
        _,d0,e=best; D=d0.reshape(ny,nx).astype(float); E=e.reshape(ny,nx)
        w=gaussian_filter(E,sig)/np.maximum(gaussian_filter(D,sig),1e-3)   # energy density of the nearby material, extends a little into the void
        band=(gaussian_filter(D,1.0)>.02)
        lam_=np.median(w[(D>0)&(gaussian_filter(D,1.0)<.9)])
        psi=gaussian_filter(D,.8)+tau*np.clip(np.log(np.maximum(w,1e-9)/lam_),-1,1)*band
        psi[~band]=-9; psi=psi.ravel(); psi[p.preserved]=99; psi[p.keep_out]=-99
        o=np.argsort(-psi,kind='stable'); c=np.zeros(p.n_elements,bool); c[o[:V]]=True
        m=None; c=binarize._without_corner_contacts(p,c,psi); b=binarize.clean(p,c)
        if not b.feasible: tau/=2; hist.append('inf'); continue
        try: e1=airy_e(p,b.design)
        except Exception as x: tau/=2; hist.append(type(x).__name__); continue
        hist.append(round(100*(e1.sum()/L-1),3))
        if e1.sum()<best[0]: best=(e1.sum(),b.design,e1); tau*=1.2
        else: tau/=2
        if tau<.005: break
    return best,hist
if __name__=='__main__':
    p=case('rollers',.3,960); d=np.load('new_rollers_0.3_960.npy').astype(bool)
    for tau,sig in ((.1,1.5),(.3,1.5),(.1,3.)):
        t=time.time(); b,h=polish(p,d,8.52466e8,tau,sig,14); np.save(f'pol_{tau}_{sig}.npy',b[1]); print(tau,sig,h,'%.0fs'%(time.time()-t),flush=True)
