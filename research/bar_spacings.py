from laminate_starts import *; from scipy.ndimage import binary_dilation
k,V,L=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); pc=case(k,V,120)
def step(p,x,band=8,st=optimizer.STAGES_REFINE):
    c=up(x,p.ny//2,p.nx//2); act=binary_dilation(c.reshape(p.ny,p.nx)>.5,np.ones((3,3)),iterations=band).ravel(); m=fem.Model(p); o=optimizer.run(p,m,None,st,ml._softened(c,p),act); return binarize.binarize(p,m,o.density)
for a in sys.argv[4].split(','):
    f,n0=a.split('@'); f=float(f); n0=int(n0); t=time.time(); p=case(k,V,n0); m=fem.Model(p); d=lam.starts(p,pc,[f*p.ny])[0]
    o=optimizer.run(p,m,stages=optimizer.STAGES_REFINE,start=ml._softened(d,p)); b=binarize.binarize(p,m,o.density); s='%d: FE %.2f Airy %.2f'%(n0,100*(b.compliance*Et(p)/L-1),100*(ub(p,b.design)/L-1)); m.release()
    while p.nx<960:
        p=case(k,V,2*p.nx); b=step(p,b.design.astype(float)); s+=' | %d: FE %.2f Airy %.2f'%(p.nx,100*(b.compliance*Et(p)/L-1),100*(ub(p,b.design)/L-1))
    np.save(f'sp6_{k}_{V}_{f}_{n0}.npy',b.design); print(f,s,'%.0fs'%(time.time()-t),flush=True)
