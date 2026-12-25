# homogenized optimum with laminate parameters constant on 2x2 (or 4x4) element patches: no checkerboards; compliance on progressively finer displacement mesh
from clamp import *; import exp3h, inspect; from c2h import load,K,fe
def homogP(nx,ny,V,F,fixed,p,nu=.33,it=150):
    D=element_dofs(nx,ny);n=len(F);r=np.repeat(D,8,1).ravel();c=np.tile(D,(1,8)).ravel();fr=np.flatnonzero(~fixed)
    B=[Bm(x,y) for x,y in GP];S0=np.array([[1,-nu,0],[-nu,1,0],[0,0,2*(1+nu)]]);px,py=nx//p,ny//p;N=px*py
    pid=(np.repeat(np.repeat(np.arange(N).reshape(py,px),p,0),p,1)).ravel();C=np.broadcast_to(np.linalg.inv(S0)*V,(N,3,3)).copy();best=1e9
    for k in range(it):
        kp=sum(np.einsum('ki,nkl,lj->nij',b,C,b) for b in B)/4
        A=sp.csr_matrix((kp[pid].ravel(),(r,c)),shape=(n,n))[fr][:,fr]; u=np.zeros(n);ps=pypardiso.PyPardisoSolver(mtype=2);u[fr]=ps.solve(sp.triu(A,format='csr'),F[fr]);ps.free_memory(everything=True)
        val=F@u; best=min(best,val)
        # patch mean of sigma⊗sigma would be ideal; use mean stress + keep energy scale by rms
        s=sum(np.einsum('nij,jk,nk->ni',C[pid],b,u[D]) for b in B)/4; s=np.stack([np.bincount(pid,s[:,q])/p**2 for q in range(3)],1)
        m=(s[:,0]+s[:,1])/2;d=np.hypot((s[:,0]-s[:,1])/2,s[:,2]);s1,s2=m+d,m-d;th=.5*np.arctan2(2*s[:,2],s[:,0]-s[:,1]);b=abs(s1)+abs(s2);lo,hi=0,b.max()*1e3
        while hi-lo>1e-9*hi:
            l=.5*(lo+hi)
            if np.clip(b/l,1e-3,1).sum()>V*N: lo=l
            else: hi=l
        rho=np.clip(b/hi,1e-3,1);a=np.clip(abs(s1)/b,.01,.99);q=(1-rho)/rho;S=np.zeros((N,3,3));S[:]=S0;S[:,0,0]+=q/a;S[:,1,1]+=q/(1-a);S[:,2,2]+=q*50
        co,si=np.cos(th),np.sin(th);T=np.zeros((N,3,3));T[:,0]=np.stack([co**2,si**2,2*co*si],1);T[:,1]=np.stack([si**2,co**2,-2*co*si],1);T[:,2]=np.stack([-co*si,co*si,co**2-si**2],1)
        C=np.linalg.inv(np.einsum('nki,nkl,nlj->nij',T,S,T))
    return val,best
from gdt_el import element_dofs
