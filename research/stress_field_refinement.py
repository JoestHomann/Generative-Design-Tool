from laminate_starts import *; import resource
pk=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
def prolong_phi(phi,nx,ny):
    """same C1 bicubic function on halved elements; dofs in units of the finer element width"""
    d=phi.reshape(ny+1,nx+1,4).copy()
    H=lambda x:sb._hermite(x)
    def refine(a,axis):  # a: (...,2) value/slope along axis
        a=np.moveaxis(a,axis,0); n=a.shape[0]-1; out=np.empty((2*n+1,*a.shape[1:])); out[::2]=a; h,g,_=H(.5)
        out[1::2,...,0]=h[0]*a[:-1,...,0]+h[1]*a[:-1,...,1]+h[2]*a[1:,...,0]+h[3]*a[1:,...,1]
        out[1::2,...,1]=g[0]*a[:-1,...,0]+g[1]*a[:-1,...,1]+g[2]*a[1:,...,0]+g[3]*a[1:,...,1]
        out[...,1]*=.5; return np.moveaxis(out,0,axis)
    f=d.reshape(ny+1,nx+1,2,2)            # [y-der][x-der] : phi,phix ; phiy,phixy
    f=refine(f,1)                         # along x: last index = x derivative
    f=np.swapaxes(refine(np.swapaxes(f,2,3),0),2,3)
    return 2*f.reshape(-1)
def cg_airy(p,d,e,phi0,nu,its,log=10):
    s=sb._AirySpace(p,d,e); ke=sb.airy_stiffness(nu); D=s.element_dofs.astype(np.int32); n=s.offset.size; B=s.basis.tocsr(); BT=B.T.tocsr()
    chunks=np.array_split(np.arange(len(D)),max(1,len(D)//100000))
    def K(v):
        out=np.zeros(n)
        for c in chunks: out+=np.bincount(D[c].ravel(),weights=(v[D[c]]@ke).ravel(),minlength=n)
        return out
    dg=np.bincount(D.ravel(),weights=np.tile(np.diag(ke),len(D)),minlength=n); m=B.shape[1]; mg=s.null.shape[2]
    diag=np.asarray(BT.multiply(BT)@dg).ravel(); 
    # start: least squares is trivial for nodal unknowns; group unknowns from boundary values
    un=np.zeros(m); r_,c_=B.nonzero(); 
    Bn=B[:,mg:].tocoo(); un[mg+Bn.col]=phi0[Bn.row]
    G=B[:,:mg]; rows=np.unique(G.nonzero()[0]); un[:mg]=np.linalg.lstsq(G[rows].toarray(),phi0[rows]-s.offset[rows],rcond=None)[0]
    chk=abs(s.offset+B@un-phi0)[np.unique(D)].max()/abs(phi0).max(); print('   start mismatch %.1e'%chk)
    y=un; f=lambda v:s.offset+B@v; g=BT@K(f(y)); z=-g/diag; pdir=z.copy(); rz=-g@z; hist=[]
    for k in range(its):
        q=BT@K(B@pdir); a=rz/(pdir@q); y=y+a*pdir; g=g+a*q
        z=-g/diag; new=-g@z; pdir=z+new/rz*pdir; rz=new
        if (k+1)%log==0: hist.append(sb.airy_energy(p,d,s.field(y),nu))
    return s.field(y),hist
if __name__=='__main__':
    p=case('rollers',.3,960); d=np.load('new_rollers_0.3_960.npy').astype(bool); nu=p.material.poissons_ratio; L=8.52466e8
    phi=sb.equilibrated_airy(p,d,sb.boundary(p)[0],nu); print('h: %.3f'%(100*(sb.airy_energy(p,d,phi,nu)/L-1)))
    q=case('rollers',.3,1920); dq=up(d,320,960); f0=prolong_phi(phi,960,320); print('prolonged %.3f'%(100*(sb.airy_energy(q,dq,f0,nu)/L-1)))
    t=time.time(); _,h=cg_airy(q,dq,sb.boundary(q)[0],f0,nu,100); print('cg',[round(100*(x/L-1),3) for x in h],'%.0fs %.1fGB (exact 6.98)'%(time.time()-t,pk()))
