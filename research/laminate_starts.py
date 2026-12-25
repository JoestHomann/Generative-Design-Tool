from gap_shares import *; from gdt import laminate as lam; from dataclasses import replace
def lev(k,V,n): p=case(k,V,n); return p
R={'rollers':{.3:8.48775e8,.5:5.7916e8},'clamped':{.3:8.71781e7,.5:5.65325e7},'pads':{.3:7.71704e6}}
if __name__=='__main__':
  for arg in sys.argv[1:]:
    k,V=arg.split(':'); V=float(V); L=R[k][V]
    p0=replace(case(k,V,240),min_member_size=2.5*case(k,V,240).h); m0=fem.Model(p0); pc=case(k,V,120); p1=case(k,V,480); m1=fem.Model(p1); g=lambda b,p:100*(b.compliance*Et(p)/L-1)
    def finish(x,tag,t):
        o1=optimizer.run(p1,m1,stages=optimizer.STAGES_REFINE,start=ml._softened(ml._refined(x,p1),p1)); b1=binarize.binarize(p1,m1,o1.density); print('   ->480 %.2f'%g(b1,p1),'%.0fs'%(time.time()-t),flush=True)
    t=time.time(); o=optimizer.run(p0,m0); print(k,V,'std 240: %.2f'%g(binarize.binarize(p0,m0,o.density),p0),end=''); finish(o.density,'',t)
    for f in (.15,.22,.3,.4):
        t=time.time(); d=lam.start(p0,pc,f*p0.ny)
        o=optimizer.run(p0,m0,stages=optimizer.STAGES_REFINE,start=ml._softened(d,p0)); print(k,V,'lam',f,'240: %.2f'%g(binarize.binarize(p0,m0,o.density),p0),end=''); finish(o.density,'',t)
