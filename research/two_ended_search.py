from two_ended_fade import *; import scipy.optimize as so
if __name__=='__main__': p=setup(1.,nx=180,ny=60,f=(700.,400.),span=(35,40)); R=relax(p); t=R.evaluate([F.Fade(0,1,1.)],1).value; print('refined check',[round(R.evaluate([F.Fade(k,60,.6)],3).value/t,4) for k in (.5,.6)])
def best(p,log=''):
    R=relax(p); pl=R.evaluate([F.Fade(0,1,1.)],1).value; ref=R.cases[0].reference.copy(); H=p.ny
    def f(z,n=3):
        ra=round(z[1]*H)
        if not(abs(z[0])<1.3 and 2<=ra<=R.lim and .1<z[2]<3): return 1e9
        R.cases[0].reference=ref.copy(); R.density=None; b=R.evaluate([F.Fade(z[0],ra,z[2])],n); return 1e9 if b is None else -b.value
    R.lim=min(min(min(e.a[0],e.b[0]) for e in R.cases[0].edges if e.force.any()), p.nx-max(max(e.a[0],e.b[0]) for e in R.cases[0].edges if e.force.any())); bb=None
    for k in (.3,.5,-.4,-.8):
        for r in (.7,1.2):
            z=(k,min(r,R.lim/H),.7); v=f(z,2)
            if bb is None or v<bb[0]: bb=(v,z)
    z0=bb[1]; o=so.minimize(f,z0,method='Nelder-Mead',options=dict(maxfev=45,initial_simplex=[z0,(z0[0]*1.15,z0[1],z0[2]),(z0[0],z0[1]*.8,z0[2]),(z0[0],z0[1],z0[2]*1.3)]))
    print(log,'plain %.4g best +%.2f%%'%(pl,100*(-o.fun/pl-1)),np.round(o.x,3),'start',bb[1],flush=True)
if __name__=='__main__':
  for V in (.3,.5,.7):
    best(setup(V),f'clamped-clamped 3:1 top V{V}')
  best(setup(.5,load='bottom'),'bottom load V.5')
  best(setup(.5,f=(-1000.,0.)),'axial load V.5')
