# half MBB, statically determinate rollers. c in units of E=1,t=1,F=1
import sys, numpy as np, time
sys.path[:0]=['engine/src','tests/engine']
from gdt.fem import element_stiffness, element_dofs
import scipy.sparse as sp, scipy.sparse.linalg as spla
def vts(nx,ny,V,nu,F,fixed,it=300,tol=2e-3):
    ke=element_stiffness(nu,1.); D=element_dofs(nx,ny); n=2*(nx+1)*(ny+1)
    r=np.repeat(D,8,1).ravel(); c=np.tile(D,(1,8)).ravel(); fr=np.flatnonzero(~fixed)
    x=np.full(nx*ny,V); room=V*nx*ny; best=-1e99
    for k in range(it):
        K=sp.csc_matrix(((ke.ravel()[None]*x[:,None]).ravel(),(r,c)),shape=(n,n))[fr][:,fr]
        u=np.zeros(n); u[fr]=spla.splu(K.tocsc(),permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,options=dict(SymmetricMode=True)).solve(F[fr])
        ue=u[D]; e=np.einsum('ij,jk,ik->i',ue,ke,ue); C=F@u
        s=np.sort(e)[::-1]; m=int(room); lb=2*C-s[:m].sum()-(room-m)*s[m]
        best=max(best,lb)
        if C-best<tol*best: break
        lo,hi=0,e.max()*1e6
        while hi-lo>1e-9*(hi+lo):
            l=.5*(lo+hi); y=np.clip(x*np.sqrt(e/l),np.maximum(1e-4,x-.3),np.minimum(1,x+.3))
            if y.sum()>room: lo=l
            else: hi=l
        x=y
    return best,C,x,u,k
def mbb(nx,ny,w=0.1):
    # load & roller spread over w*H as traction/uniform nodal
    n=2*(nx+1)*(ny+1); F=np.zeros(n); fixed=np.zeros(n,bool); N=lambda i,j:j*(nx+1)+i
    for j in range(ny+1): fixed[2*N(0,j)]=True
    m=max(1,round(w*ny)); wt=np.ones(m+1); wt[[0,-1]]=.5; wt/=wt.sum()
    for i in range(m+1):
        F[2*N(i,ny)+1]-=wt[i]
        fixed[2*N(nx-i,0)+1]=True
    return F,fixed
if __name__=='__main__':
    for nx in (60,120):
        ny=nx//3; F,fx=mbb(nx,ny)
        for V in (.3,.5):
            for nu in (.33,.0,.7,.9,.98,-.5,-.95):
                t=time.time(); lb,C,x,u,k=vts(nx,ny,V,nu,F,fx); print(nx,V,nu,'LB %.2f C %.2f it %d %.1fs'%(lb,C,k,time.time()-t),flush=True)
