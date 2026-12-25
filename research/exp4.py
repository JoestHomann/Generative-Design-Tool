import sys,numpy as np,time,ctypes
sys.argv=sys.argv
from exp1 import *
import exp2
from scipy.ndimage import convolve
import pypardiso
def solver(nx,ny,F,fixed,nu=.33):
    ke=element_stiffness(nu,1.); D=element_dofs(nx,ny); n=2*(nx+1)*(ny+1); fr=-np.ones(n,int); fi=np.flatnonzero(~fixed); fr[fi]=np.arange(len(fi))
    iu=np.triu_indices(8); a=fr[D[:,iu[0]]]; b=fr[D[:,iu[1]]]; k=ke[iu]; val=np.broadcast_to(k,(nx*ny,36))
    lo=np.minimum(a,b).ravel(); hi=np.maximum(a,b).ravel(); ok=lo>=0; e=np.repeat(np.arange(nx*ny),36)[ok]; v=val.ravel()[ok]
    # duplicates off-diagonal with a==b impossible except diag
    key=lo[ok].astype(np.int64)*len(fi)+hi[ok]; uq,inv=np.unique(key,return_inverse=True)
    r=uq//len(fi); c=uq%len(fi); ptr=np.searchsorted(r,np.arange(len(fi)+1))
    ps=pypardiso.PyPardisoSolver(mtype=2); first=[True]
    def sol(E):
        d=np.bincount(inv,weights=v*E[e],minlength=len(uq)); A=sp.csr_matrix((d,c.astype(np.int32),ptr.astype(np.int32)),shape=(len(fi),)*2)
        ps.factorized_A=sp.csr_matrix((0,0)); 
        if first[0]: ps.set_phase(11); ps._call_pardiso(A,np.zeros((len(fi),1))); first[0]=False
        ps.set_phase(23); x=ps._call_pardiso(A,np.asfortranarray(F[fi].reshape(-1,1)))
        u=np.zeros(n); u[fi]=x.ravel(); ue=u[D]; return F@u,np.einsum('ij,jk,ik->i',ue,ke,ue)
    return sol
def simp(nx,ny,V,F,fixed,rmin,x0,ps,betas,its,sol=None,log=False):
    sol=sol or solver(nx,ny,F,fixed); R=int(np.ceil(rmin))-1; g=np.arange(-R,R+1); W=np.maximum(0,rmin-np.hypot(*np.meshgrid(g,g)))
    fl=lambda a: convolve(a.reshape(ny,nx),W,mode='constant').ravel(); hs=fl(np.ones(nx*ny)); x=x0.copy(); t=time.time()
    for p,b in zip(ps,betas):
        P=lambda t:(np.tanh(b*.5)+np.tanh(b*(t-.5)))/(2*np.tanh(b*.5))
        for k in range(its):
            xt=fl(x)/hs; xp=P(xt); C,e=sol(1e-6+xp**p); dp=b*(1-np.tanh(b*(xt-.5))**2)/(2*np.tanh(b*.5))
            dc=np.maximum(fl(p*xp**(p-1)*e*dp/hs),0); dv=np.maximum(fl(dp/hs),1e-12); lo,hi=0,1e9
            while hi-lo>1e-4*(hi+lo):
                l=.5*(lo+hi); y=np.clip(x*np.sqrt(dc/dv/l),np.maximum(0,x-.2),np.minimum(1,x+.2))
                if P(fl(y)/hs).mean()>V: lo=l
                else: hi=l
            ch=abs(y-x).max(); x=y
            if ch<.02: break
        if log: print('  p%.2f b%g C %.2f %.0fs'%(p,b,C,time.time()-t),flush=True)
    xp=P(fl(x)/hs); o=np.argsort(-xp,kind='stable'); d=np.zeros(nx*ny); d[o[:int(V*nx*ny)]]=1
    return d,C,sol(1e-6+d)[0],x
if __name__=='__main__':
    nx=int(sys.argv[1]); V=float(sys.argv[2]); rm=float(sys.argv[3]); ny=nx//3; F,fx=mbb(nx,ny)
    ps=[1,1.25,1.5,1.75,2,2.5,3,3,3,3]; bs=[1,1,1,1,1,1,1,2,4,8]; bs+= [16,32]; ps+=[3,3]
    t=time.time(); d,C,cb,x=simp(nx,ny,V,F,fx,rm,np.full(nx*ny,V),ps,bs,int(sys.argv[4]),log=True)
    c2=None
    F2,f2=mbb(2*nx,2*ny); d2=np.kron(d.reshape(ny,nx),np.ones((2,2))).ravel(); c2=solver(2*nx,2*ny,F2,f2)(1e-6+d2)[0]
    print(nx,V,rm,'bin %.2f refined-mesh %.2f  %.0fs'%(cb,c2,time.time()-t)); np.save(f'e{nx}_{V}_{rm}.npy',d)
