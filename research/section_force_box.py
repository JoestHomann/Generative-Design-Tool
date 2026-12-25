# prototype: kappa fades to zero at both ends (supports left and right), open-curve constant H/pi
from beam_common import *; from dataclasses import replace
from gdt import faded_bound as F
import setups
class Two(F._Case):
    def __init__(s,problem,index,edges):
        s.edges=edges; H=problem.ny
        def sweep(side):
            g=np.zeros(2); a=0.
            for e in side:
                if e.force.any():
                    for x,w in zip(sb._G,sb._W):
                        p,t=g+sb._cumulative(e,x),sb._traction(e,x); a+=w*float(p[0]*t[1]-p[1]*t[0])
                    g=g+e.force
            return g,a
        bot=[e for e in edges if e.a[1]==e.b[1]==0]; top=[e for e in edges if e.a[1]==e.b[1]==H]
        gb,ab=sweep(bot); gt,at=sweep(top)
        s.B=np.array([-gb[1],gb[0]]); s.T=np.array([gt[1],-gt[0]]); s.K=ab+at+float(s.B[0]*s.T[1]-s.B[1]*s.T[0])
        s.theta=np.pi; s.mu=np.zeros(2); s.c0=None; s.extra=0.
        super().__init__(problem,index,np.zeros(2),s.K)
    def prepare(s,f):
        nx,ny=s.nx,s.ny; x=np.arange(nx+1); border=f.kappa*np.minimum(np.minimum(x,nx-x)/f.ramp,1.)
        slope=np.diff(border); st=np.abs(slope)*ny/s.theta; out=[]
        for t in F._GRID:
            v=s.nu+border[:-1]*(1-t)+border[1:]*t; r=np.zeros((nx,3,3)); r[:,0,0]=1-st*f.alpha; r[:,1,1]=1; r[:,0,1]=r[:,1,0]=-v; r[:,2,2]=2*(1+v)-st/f.alpha
            if np.linalg.eigvalsh(r)[:,0].min()<1e-3: return False
            out.append(np.linalg.inv(r))
        m=F._Materials(slope,st,out); s.fade,s.m=f,m; q=s.reference
        _,_,s.constant=F._prestrain(q,m,f.alpha); s.lower,s.upper,_=F._prestrain(q-q[-1]/2,m,f.alpha)
        s.constant+=s.extra; D=s.T+s.B; n=f.ramp
        for e in (s.lower,s.upper): e[:,:n,0]+=f.kappa*D[0]/(2*n); e[:,:n,2]+=f.kappa*D[1]/(2*n); e[:,:n,0]-=s.mu[1]/(2*n); e[:,:n,2]+=s.mu[0]/(2*n)
        s.ke=np.zeros((nx,8,8)); s.load=np.zeros((ny,nx,8)); s.self_energy=np.zeros((ny,nx)); c=m.stiffness[F._CENTRE]
        for a,b_ in F._GAUSS:
            b=F._strain_matrix(a,b_); e=s.lower*(1-b_)+s.upper*b_; ce=np.einsum('cij,rcj->rci',c,e)
            s.ke+=.25*np.einsum('ka,cki,ib->cab',b,c,b); s.load+=.25*ce@b; s.self_energy+=.25*np.sum(e*ce,axis=-1)
        return True
    def update_reference(s,density):
        d=s.u[s.dofs]@F._strain_matrix(.5,.5).T-(s.lower+s.upper)/2; S_=np.einsum('cij,rcj->rci',s.m.stiffness[F._CENTRE],d)*density[...,None]
        q=np.zeros((s.ny+1,s.nx,2)); q[1:,:,0],q[1:,:,1]=-np.cumsum(S_[...,2],axis=0),np.cumsum(S_[...,0],axis=0)
        s.c=q[-1,:s.fade.ramp].mean(axis=0)
        if s.c0 is not None:
            x=np.arange(s.nx)+.5; end=np.where((x<s.nx/2)[:,None],s.c0,s.c0+s.T-s.B); q+=np.linspace(0,1,s.ny+1)[:,None,None]*(end-q[-1]); q[-1]=end
        s.reference=q
def relax(p):
    p=replace(p,thickness=1.); cs=sb.boundary(p)
    R=F.Relaxation(p,[np.zeros(2)]*len(cs),[0.]*len(cs),lambda k,u:sb.external_work(p,cs[k],u),p.nx//2)
    R.cases=[Two(p,k,cs[k]) for k in range(len(cs))]; return R
def setup(V,nx=90,ny=30,load='top',f=(0.,-1000.),span=(40,50)):
    r=setups.clamped_panel_on('left',V); W=3*40.; r['envelope'].update(width_mm=W,height_mm=40.); r['mesh']={'nx':nx,'ny':ny}; r['min_member_size_mm']=2*W/nx
    r['supports']=[{"x_mm":x,"y_mm":0.,"width_mm":0.,"height_mm":40.,"fix":"xy"} for x in (0.,W)]
    r['load_cases'][0]['loads']=[{"type":"edge","edge":load,"from_mm":span[0]*W/90,"to_mm":span[1]*W/90,"fx_N":f[0],"fy_N":f[1]}]; return S.parse(r,LIB)
if __name__=='__main__':
    for load,f,span in (('top',(0.,-1000.),(40,50)),('bottom',(300.,-1000.),(32,46)),('top',(700.,400.),(35,40))):
        p=setup(1.,load=load,f=f,span=span); R=relax(p); true=R.evaluate([F.Fade(0,1,1.)],1).value; ref=R.cases[0].reference.copy()
        print(load,f,'solid value %.6g'%true)
        for k,ra,al in ((.3,30,.7),(-.5,30,.7),(.5,30,.6),(.6,30,.6)):
            R.cases[0].reference=ref.copy(); a=[]
            for n in range(6):
                b=R.evaluate([F.Fade(k,ra,al)],1); a.append(None if b is None else round(b.value/true,5))
            print('  kappa',k,a)
