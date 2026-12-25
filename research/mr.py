from beam_common import *
# usage: mr.py nx0 levels V sched
nx,lev,V,name=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
SCH={'A':((2.0,2.0),(2.0,4.0),(2.0,8.0),(2.0,16.0),(3.0,16.0),(3.0,32.0)),
     'B':((3.0,2.0),(3.0,4.0),(3.0,8.0),(3.0,16.0),(3.0,32.0)),
     'C':((1.6,1.0),(1.8,1.0),(2.0,1.0),(2.0,2.0),(2.0,4.0),(2.0,8.0),(2.0,16.0),(3.0,16.0),(3.0,32.0))}
# coarse level stops grey (C start), so that finer levels can still split members
G=optimizer.STAGES[:7]
from scipy.ndimage import gaussian_filter
t=time.time(); x=None
for l in range(lev+1):
    n=nx*2**l; p=beam(n,V); m=fem.Model(p); last=l==lev
    st=(optimizer.STAGES if l==0 else SCH[name])
    if name=='C' and not last: st=G if l==0 else SCH['C'][:4]
    if x is not None: x=np.clip(up(x,p.ny//2,p.nx//2),.02,.98) if name=='C' else np.clip(gaussian_filter(up(x,p.ny//2,p.nx//2).reshape(p.ny,p.nx),1.2),.02,.98).ravel()
    o=optimizer.run(p,m,stages=st,start=x); x=o.density
    print(' level',n,'it',o.iterations,'c %.5g'%(o.compliance*Et(p)),'%.0fs'%(time.time()-t),flush=True)
b=binarize.binarize(p,m,x); L=float(sys.argv[5]); np.save(f'mr{n}_{V}_{name}.npy',b.design)
print(name,n,V,'FE +%.2f'%(100*(b.compliance*Et(p)/L-1)),'Airy +%.2f'%(100*(ub(p,b.design)/L-1)),'%.0fs'%(time.time()-t),flush=True)
