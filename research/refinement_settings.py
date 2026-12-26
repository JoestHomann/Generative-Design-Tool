from laminate_starts import *; import setups; from gdt import faded_bound as F, refine as Rf
def T(name): return {'r60':(lambda:S.parse(setups.rolling_beam(60,20,.3),LIB),2),'l40':(lambda:S.parse(setups.clamped_panel_on('left'),LIB),2),'r480':(lambda:case('rollers',.3,480),1)}[name]
_s=F.Relaxation.search; memo={}
def s(self,st):
    k=(self.problem.nx,self.problem.budget,self.stretch.side)
    if k not in memo: memo[k]=_s(self,st)
    return memo[k]
F.Relaxation.search=s
if __name__=="__main__":
  for name in sys.argv[1].split(","):
    mk,h=T(name); p=mk(); cs=sb.boundary(p); nus,_=sb.constant_translations(p); sb.best_bound(p,cs,nus,0)
    for pt,di,ro,st in ((6000,60000,10,15),(6000,60000,20,15),(6000,60000,10,40),(6000,60000,20,40)):
        F.POINT_ELEMENTS,sb.DIRECT_ELEMENTS,Rf.ROUNDS,Rf.STEPS=pt,di,ro,st; t=time.time(); b=sb.best_bound(p,cs,nus,h); print(name,pt,di,ro,st,'%.6g'%b.value,'%.0fs'%(time.time()-t),flush=True)
