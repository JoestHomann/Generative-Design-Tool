from gap_shares import *; from dataclasses import replace
k=sys.argv[1]; V=.3; L={'rollers':8.48775e8,'clamped':8.71781e7}[k]
p1=case(k,V,480); m1=fem.Model(p1)
slow=tuple((a,b) for a,b in optimizer.STAGES for _ in (0,1))
low=tuple((1+i*.1,1.) for i in range(16))+((2.5,1.),(3.,1.),(3.,2.),(3.,4.),(3.,8.),(3.,16.),(3.,32.))
for sn,st in (('std',optimizer.STAGES),('pfirst',optimizer.STAGES_PENALTY_FIRST),('slow',slow),('low',low)):
    for r in (1.5,2.,2.5,3.5):
        t=time.time(); p0=case(k,V,240); p0=replace(p0,min_member_size=r*p0.h); m0=fem.Model(p0); o=optimizer.run(p0,m0,stages=st); b0=binarize.binarize(p0,m0,o.density)
        o1=optimizer.run(p1,m1,stages=optimizer.STAGES_REFINE,start=ml._softened(ml._refined(o.density,p1),p1)); b1=binarize.binarize(p1,m1,o1.density); np.save(f'ms_{k}_{sn}_{r}.npy',b1.design)
        print(k,sn,r,'240: grey %.2f bin %.2f  | 480: grey %.2f bin %.2f'%tuple(100*(v*Et(p1)/L-1) for v in (o.compliance,b0.compliance,o1.compliance,b1.compliance)),'%.0fs'%(time.time()-t),flush=True)
