"""Clamped-left translated bound, prototype. E=t=1, unit elements."""
import numpy as np, scipy.sparse as sp, pypardiso
from numpy.linalg import inv
def Bm(x,y):
    b=np.zeros((3,8)); dx=np.array([y-1,1-y,y,-y]); dy=np.array([x-1,-x,x,1-x])
    b[0,0::2]=dx;b[1,1::2]=dy;b[2,0::2]=dy;b[2,1::2]=dx; return b
g=.5/np.sqrt(3); GP=[(.5+a*g,.5+b*g) for a in(-1,1) for b in(-1,1)]
class Clamp:
    def __init__(s,nx,ny,V,nu,loads,mask1=None,mask0=None,clampmask=None):
        # loads: list of (weight, traction on right edge (ny,2)) uniform per edge; clampmask: bool per left edge element
        s.nx,s.ny,s.V,s.nu,s.loads=nx,ny,V,nu,loads; s.one=np.zeros((ny,nx),bool) if mask1 is None else mask1; s.zero=np.zeros((ny,nx),bool) if mask0 is None else mask0
        J,I=np.mgrid[:ny,:nx]; n0=(J*(nx+1)+I); s.ND=np.stack([n0,n0+1,n0+nx+2,n0+nx+1],-1); s.D=np.stack([2*s.ND,2*s.ND+1],-1).reshape(ny,nx,8)
        cm=np.ones(ny,bool) if clampmask is None else clampmask; fx=np.zeros(2*(nx+1)*(ny+1),bool)
        for j in np.flatnonzero(cm):
            for q in(j,j+1): fx[2*q*(nx+1):2*q*(nx+1)+2]=1
        s.free=np.flatnonzero(~fx); s.n=len(fx)
        s.F=[]
        for w,t in loads:
            f=np.zeros(s.n)
            for j in range(ny):
                for q in(j,j+1): f[2*(q*(nx+1)+nx):][:2]+=t[j]/2
            s.F.append(f)
        D=s.D.reshape(-1,8); num=-np.ones(s.n,int); num[s.free]=np.arange(len(s.free)); s.iu=np.triu_indices(8); N=len(s.free)
        a=num[D[:,s.iu[0]]];b=num[D[:,s.iu[1]]];lo=np.minimum(a,b).ravel();hi=np.maximum(a,b).ravel();s.keep=lo>=0
        key,s.slot=np.unique(lo[s.keep]*N+hi[s.keep],return_inverse=True); s.ind=(key%N).astype(np.int32);s.ptr=np.searchsorted(key//N,np.arange(N+1)).astype(np.int32); s.ps=None;s.N=N
    def fac(s,ke,x):
        v=(ke[:,s.iu[0],s.iu[1]][None]*x[...,None]).reshape(-1)[s.keep]
        A=sp.csr_matrix((np.bincount(s.slot,weights=v,minlength=len(s.ind)),s.ind,s.ptr),shape=(s.N,s.N))
        if s.ps is None: s.ps=pypardiso.PyPardisoSolver(mtype=2); s.ps.set_phase(11); s.ps._call_pardiso(A,np.zeros((s.N,len(s.loads)),order='F'))
        return A
    def setkappa(s,kn,al):
        """kn: kappa at column borders (nx+1), kn[0]=0"""
        s.kn=np.array(kn);s.dk=np.diff(s.kn);s.al=al; H=s.ny; s.m=abs(s.dk)*H/np.pi
        s.Rl=[s.form(k,m) for k,m in zip(s.kn[:-1],s.m)]; s.Rr=[s.form(k,m) for k,m in zip(s.kn[1:],s.m)]
        ok=all(np.linalg.eigvalsh(R)[0]>1e-6 for R in s.Rl+s.Rr); s.Cm=np.array([inv((a+b)/2) for a,b in zip(s.Rl,s.Rr)]) if ok else None; s.Cl=np.array([inv(a) for a in s.Rl]) if ok else None;s.Cr=np.array([inv(a) for a in s.Rr]) if ok else None
        return ok
    def form(s,k,m):
        v=s.nu+k; return np.array([[1-m*s.al,-v,0],[-v,1,0],[0,0,2*(1+v)-m/s.al]])
    def prestrain(s,P):
        """P: (ny+1,nx,2) phat nodal in y per column. returns e at bottom/top of element (ny,nx,3), const"""
        sxx=np.diff(P[:,:,1],axis=0); sxy=-np.diff(P[:,:,0],axis=0); m=s.m; dk=s.dk
        e=[]
        for q in (P[:-1],P[1:]):
            e.append(np.stack([-dk*q[:,:,0]+m*s.al*sxx,0*sxx,-dk*q[:,:,1]+m/s.al*sxy],-1))
        a,b=P[:-1],P[1:]; cross=a[...,0]*b[...,1]-a[...,1]*b[...,0]
        const=(dk*cross).sum()-(m*(s.al*sxx**2+sxy**2/s.al)).sum()
        return e,const
    def bound(s,P,it=40,tol=1e-3):
        ny,nx=s.ny,s.nx; K=len(s.loads); pre=[s.prestrain(p) for p in P]; el=~s.zero
        ke=np.stack([sum(Bm(x,y).T@C@Bm(x,y) for x,y in GP)/4 for C in s.Cm]) # per column
        KE=np.broadcast_to(ke,(ny,nx,8,8)); x=np.where(el,1.,0.); fr=s.one==False; fr&=el; room=s.V*nx*ny-s.one.sum(); x[fr]=min(1,room/fr.sum())
        # element load of prestrain and self energy
        fe=[];ee=[]
        for (e,_) in pre:
            f=0;q=0
            for (px,py) in GP:
                ex=e[0]*(1-py)+e[1]*py; ce=np.einsum('cij,rcj->rci',s.Cm,ex); f=f+np.einsum('ka,rck->rca',Bm(px,py),ce)/4; q=q+(ex*ce).sum(-1)/4
            fe.append(f);ee.append(q)
        for k in range(it):
            A=s.fac(ke,x); U=[];w=0;val=0
            B=np.stack([(F+np.bincount(s.D.ravel(),weights=(f*x[...,None]).ravel(),minlength=s.n))[s.free] for F,f in zip(s.F,fe)],1)
            s.ps.set_phase(23); X=s.ps._call_pardiso(A,np.asfortranarray(B)).reshape(B.shape)
            for k_,((wt,_),F,f,q) in enumerate(zip(s.loads,s.F,fe,ee)):
                u=np.zeros(s.n); u[s.free]=X[:,k_]; U.append(u); ue=u[s.D]
                w=w+wt*(np.einsum('rci,cij,rcj->rc',ue,ke,ue)-2*(ue*f).sum(-1)+q); val+=wt*2*F@u
            w=np.maximum(w,1e-300); cur=val-(w*x).sum(); srt=np.sort(w[fr])[::-1]; best=val-w[s.one].sum()-srt[:int(room)].sum()
            if cur-best<tol*abs(cur): break
            lo,hi=0,w[fr].max()*1e6
            while hi-lo>1e-8*(hi+lo):
                l=.5*(lo+hi); y=np.clip(x[fr]*np.sqrt(w[fr]/l),np.maximum(1e-5,x[fr]-.3),np.minimum(1,x[fr]+.3))
                if y.sum()>room: lo=l
                else: hi=l
            x=x.copy();x[fr]=y
        # rigorous evaluation: 3x3 trapezoid of convex density
        S=np.zeros((ny,nx,3,3)); work=0;con=0
        for (wt,t),u,(e,c) in zip(s.loads,U,pre):
            ue=u[s.D]
            for a,px in enumerate((0,.5,1)):
                C=[s.Cl,s.Cm,s.Cr][a]
                for b,py in enumerate((0,.5,1)):
                    d=np.einsum('ka,rca->rck',Bm(px,py),ue)-(e[0]*(1-py)+e[1]*py); S[:,:,a,b]+=wt*np.einsum('rci,cij,rcj->rc',d,C,d)
            ur=u.reshape(ny+1,nx+1,2)[:,nx]; work+=wt*(t*(ur[:-1]+ur[1:])/2).sum()
            G=np.vstack([[0,0],np.cumsum(t,0)]); Bk=s.kn[-1]*(G[:-1,0]*G[1:,1]-G[:-1,1]*G[1:,0]).sum(); con+=wt*(c+Bk)
        W=np.outer([.25,.5,.25],[.25,.5,.25]); from scipy.optimize import minimize_scalar
        f=lambda l:l*room+(np.maximum(S[fr]-l,0)*W).sum()+(S[s.one]*W).sum(); r=minimize_scalar(f,bounds=(0,S.max()),method='bounded',options=dict(xatol=1e-9*S.max()))
        # new phat from stress
        Pn=[]
        for (wt,t),u,(e,c) in zip(s.loads,U,pre):
            d=np.einsum('ka,rca->rck',Bm(.5,.5),u[s.D])-(e[0]+e[1])/2; sg=np.einsum('cij,rcj->rci',s.Cm,d)*x[...,None]
            p=np.zeros((ny+1,nx,2)); p[1:,:,1]=np.cumsum(sg[...,0],0); p[1:,:,0]=-np.cumsum(sg[...,2],0)
            F=t.sum(0); end=np.array([-F[1],F[0]]); yy=np.linspace(0,1,ny+1)[:,None,None]; p+=yy*(end-p[-1]); Pn.append(p)
        return 2*work+con-r.fun,Pn,x
    def run(s,kn,al,n=6,P=None,verbose=False):
        if not s.setkappa(kn,al): return -1,None
        if P is None: P=[np.linspace(0,1,s.ny+1)[:,None,None]*np.array([-t.sum(0)[1],t.sum(0)[0]])*np.ones((1,s.nx,1)) for _,t in s.loads]
        h=[]
        for i in range(n):
            v,P,x=s.bound(P); h.append(v)
        if verbose: print(['%.3f'%q for q in h])
        return max(h),P
