from profile_search import *
p=case('rollers',.3,60); p=replace(p,thickness=1.); st=F.Stretch('left',0,60,True,True); R=sb._faded_relaxation(p,st)
f=[F.Fade(np.full(61,.44),.45)]; R.evaluate(f,1); R.cases[0].reference=R.cases[0].field(R.density)
kap=np.interp(np.arange(61),[0,2,20,54,60],[.3,.3,.5,.5,.3]); f=[F.Fade(kap,.47)]
c=R.cases[0]; c.prepare(f[0])
def run(power,mv,n,every):
    free=R.active&R.usable; x=np.where(R.active,1.,0.); x[free]=min(1.,R.room/free.sum()); out=[]; t=time.time()
    for it in range(n):
        e=np.maximum(c.solve(x),1e-300)
        if it%every==0 or it==n-1: out.append(round(R._bound(f).value/7.9e8,6))
        lo,hi=0.,e[free].max()*1e6
        while hi-lo>1e-10*(hi+lo):
            m=(lo+hi)/2; y=np.clip(x[free]*(e[free]/m)**power,np.maximum(1e-5,x[free]-mv),np.minimum(1.,x[free]+mv)); lo,hi=(m,hi) if y.sum()>R.room else (lo,m)
        x=x.copy(); x[free]=y
    print(power,mv,out,'%.1fs'%(time.time()-t),flush=True)
for pw,mv in ((.5,.3),(.8,.3),(1.,.3),(.3,.3)): run(pw,mv,400,50)
