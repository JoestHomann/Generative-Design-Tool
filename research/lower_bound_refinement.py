from profile_search import *
n0=int(sys.argv[1]); V=.3
p=replace(case('rollers',V,n0),thickness=1.); low=.83
import gdt.shape_bounds as sb2
saved={}
_ad=F.Relaxation.adopt
def grab(self,coarse,fades): saved.update(R=self,C=coarse,f=fades); return _ad(self,coarse,fades)
F.Relaxation.adopt=grab; sb.SOLVE_ELEMENTS=n0*n0//3-1
t=time.time(); b=sb.best_faded_bound(p,sb.boundary(p),[low]); R=saved['R']; f=saved['f']; c=R.cases[0]; base=b.value; print('coarse solve + adopt %.6g'%base,'%.0fs'%(time.time()-t),flush=True)
c.prepare(f[0]); ny,nx=c.ny,c.nx; D=c.dofs; free=~p.fixed; w=c.weights
def apply(v,x):
    out=np.zeros(v.size)
    for r in np.array_split(np.arange(ny),max(1,ny*nx//100000)): 
        ve=v[D[r]]; out+=np.bincount(D[r].ravel(),weights=(np.einsum('rci,cij->rcj',ve,c.ke[:,0])*x[r]).ravel(),minlength=v.size)
    return out*free
x=R.density.copy(); fr=(R.active&R.usable)
def energy():
    ue=c.u[D]; return np.maximum(np.einsum('rci,cij,rcj->rc',ue,c.ke[:,0],ue)-2*np.sum(ue*c.load[:,:,0],-1)+c.self_energy[:,:,0],1e-300)
def oc(x):
    e=energy()[fr]; lo,hi=0,e.max()*1e6; y0=x[...,0][fr]
    while hi-lo>1e-9*(hi+lo):
        m=(lo+hi)/2; y=np.clip(y0*(e/m)**.8,np.maximum(1e-5,y0-.3),np.minimum(1,y0+.3)); lo,hi=(m,hi) if y.sum()>R.room else (lo,m)
    x=x.copy(); x[...,0][fr]=y; return x
t=time.time(); out=[]
for rnd in range(int(sys.argv[2])):
    if rnd or len(sys.argv)>4: x=oc(x)
    rhs=(c.force+np.bincount(D.ravel(),weights=(c.load[:,:,0]*x).ravel(),minlength=c.force.size))*free
    dg=np.zeros(c.force.size); np.add.at(dg,D.ravel(),(np.einsum('cii->ci',c.ke[:,0])[None]*x).ravel()); dg=np.where(free,dg,1.)
    r=rhs-apply(c.u,x); z=r/dg; q=z.copy(); rz=r@z
    for k in range(int(sys.argv[3])):
        Aq=apply(q,x); a=rz/(q@Aq); c.u=c.u+a*q; r=r-a*Aq; z=r/dg; n=r@z; q=z+n/rz*q; rz=n
    out.append('%+.3f%%'%(100*(R._bound(f).value/base-1)))
print(out,'%.0fs'%(time.time()-t),flush=True)
