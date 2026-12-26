from profile_search import *
def runpt(R,f,c,G,n,every,pw=.8):
    ny,nx=c.ny,c.nx; g=np.linspace(0,1,G); w1=np.full(G,1/(G-1)); w1[[0,-1]]/=2; pts=[(a,b,w1[a]*w1[b]) for a in range(G) for b in range(G)]
    m=c.m; B={(a,b):F._strain_matrix(g[a],g[b]) for a,b,_ in pts}
    def Cx(a):
        nu=c.nu; kb=f[0].kappa; v=nu+kb[:-1]*(1-g[a])+kb[1:]*g[a]; r=np.zeros((nx,3,3)); al=f[0].alpha; r[:,0,0]=1-m.strength*al; r[:,1,1]=1; r[:,0,1]=r[:,1,0]=-v; r[:,2,2]=2*(1+v)-m.strength/al; return np.linalg.inv(r)
    Cs=[Cx(a) for a in range(G)]
    act=(R.active&R.usable)[...,None]; W=np.array([w for *_,w in pts]); x=np.broadcast_to(np.where(R.active,R.problem.budget,0.)[...,None],(ny,nx,G*G)).copy()
    K=np.stack([np.einsum('ka,cki,ib->cab',B[a,b],Cs[a],B[a,b]) for a,b,_ in pts],1)   # col,pt,8,8
    E=[c.lower*(1-g[b])+c.upper*g[b] for a,b,_ in pts]; L=np.stack([np.einsum('cij,rcj->rci',Cs[a],E[i])@B[a,b] for i,(a,b,_) in enumerate(pts)],2); S_=np.stack([np.einsum('rci,cij,rcj->rc',E[i],Cs[a],E[i]) for i,(a,b,_) in enumerate(pts)],2)
    i8,j8=np.triu_indices(8); mod=c.model; p=mod._structure(np.ones(nx*ny,bool)); import scipy.sparse as sp; out=[]; t=time.time()
    for it in range(n):
        xw=x*W; ent=np.einsum('rcp,cpk->rck',xw,K[:,:,i8,j8]).reshape(-1,i8.size); d=np.bincount(p.slot,weights=ent.ravel()[p.kept],minlength=p.indices.size)
        A=sp.csr_matrix((d,p.indices,p.indptr),shape=(p.free.size,)*2); rhs=c.force+np.bincount(c.dofs.ravel(),weights=np.einsum('rcp,rcpk->rck',xw,L).ravel(),minlength=c.force.size)
        u=np.zeros(c.force.size); u[p.free]=p.solver.solve(A,rhs[p.free][:,None]).ravel(); c.u=u
        if it%every==0 or it==n-1: out.append(round(R._bound(f).value/7.9e8,6))
        ue=u[c.dofs]; e=np.stack([np.einsum('rci,cij,rcj->rc',ue,K[:,q],ue) for q in range(len(pts))],2)-2*np.einsum('rci,rcpi->rcp',ue,L)+S_; e=np.maximum(e,1e-300)
        lo,hi=0.,e.max()*1e6
        while hi-lo>1e-9*(hi+lo):
            mm=(lo+hi)/2; y=np.clip(x*(e/mm)**pw,np.maximum(1e-5,x-.3),np.minimum(1.,x+.3))*act; lo,hi=(mm,hi) if (y*W).sum()>R.room else (lo,mm)
        x=y
    print(ny,'pt',G,out,'%.1fs'%(time.time()-t),flush=True)
if __name__=='__main__':
  for nx in (60,120,240):
    p=replace(case('rollers',.3,nx),thickness=1.); R=sb._faded_relaxation(p,F.Stretch('left',0,nx,True,True)); g=[F.Fade(np.full(nx+1,.44),.45)]; R.evaluate(g,1); c=R.cases[0]; c.reference=c.field(R.density)
    k=nx//60; f=[F.Fade(np.interp(np.arange(nx+1),np.array([0,2,20,54,60])*k,[.3,.3,.5,.5,.3]),.47)]; c.prepare(f[0])
    for G in (3,5): runpt(R,f,c,G,100,20)
