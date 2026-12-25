from beam_common import *; import setups; from gdt import faded_bound as F; from dataclasses import replace
import scipy.optimize as so
def prob(V,nx=60):
    r=setups.clamped_panel_on('left',V); r['mesh']={'nx':nx,'ny':nx//2}; return replace(S.parse(r,LIB),thickness=1.)
if __name__=='__main__':
    for V in (.3,.5,.7):
        p=prob(V); R=sb._faded_relaxation(p); plain=R.evaluate([F.Fade(0,1,1.)],1).value
        def f(z,n=4):
            if not(0<z[0]<.67 and .05<z[1]<=2 and .1<z[2]<3): return 1e9
            R.cases[0].reference=R.cases[0]._straight(); b=R.evaluate([F.Fade(z[0],max(1,round(z[1]*p.ny)),z[2])],n); return 1e9 if b is None else -b.value
        for z0 in ((.5,.5,.55),(.55,.25,.8)):
            o=so.minimize(f,z0,method='Nelder-Mead',options=dict(maxfev=70,initial_simplex=[z0,(z0[0]+.06,z0[1],z0[2]),(z0[0],z0[1]+.15,z0[2]),(z0[0],z0[1],z0[2]+.25)]))
            print(V,'plain %.3f best %.3f  +%.2f%%'%(plain,-o.fun,100*(-o.fun/plain-1)),np.round(o.x,3),flush=True)
