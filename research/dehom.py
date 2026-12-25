from exp4 import *
from exp3h import homog as _h
import heapq
from scipy.ndimage import zoom,gaussian_filter
def homog_fields(nx,ny,V,F,fx,it=200):
    # reuse homog, but also return tensor angle: patched copy returning th
    import inspect,exp3h
    src=inspect.getsource(exp3h.homog).replace("return hist[-1],rho,(s1,s2)","return hist[-1],rho,s1,s2,th")
    ns=dict(vars(exp3h)); exec(src,ns); return ns['homog'](nx,ny,V,F,fx,.33,it)
def comb(vx,vy,w):
    ny,nx=vx.shape; sg=np.zeros((ny,nx),int); s=np.unravel_index(np.argmax(w),w.shape); sg[s]=1; h=[(-w[s],s)]
    done=np.zeros((ny,nx),bool)
    while h:
        _,(j,i)=heapq.heappop(h)
        if done[j,i]: continue
        done[j,i]=True
        for dj,di in((0,1),(1,0),(0,-1),(-1,0)):
            a,b=j+dj,i+di
            if 0<=a<ny and 0<=b<nx and not done[a,b]:
                d=(vx[j,i]*vx[a,b]+vy[j,i]*vy[a,b])*sg[j,i]
                if sg[a,b]==0 : sg[a,b]=1 if d>=0 else -1
                heapq.heappush(h,(-w[a,b]*abs(d),(a,b)))
    return vx*sg,vy*sg
def phase(gx,gy,w,iters=6):
    ny,nx=gx.shape; N=lambda j,i:j*nx+i; J,I=np.mgrid[:ny,:nx]
    s=np.ones_like(gx)
    a=N(J[:,:-1],I[:,:-1]).ravel();b=a+1; c=N(J[:-1],I[:-1]).ravel(); d=c+nx; m1,m2=len(a),len(c)
    G=sp.csr_matrix((np.r_[-np.ones(m1),np.ones(m1),-np.ones(m2),np.ones(m2)],(np.r_[np.arange(m1),np.arange(m1),m1+np.arange(m2),m1+np.arange(m2)],np.r_[a,b,c,d])),shape=(m1+m2,nx*ny))
    A=lambda f:np.r_[((f[:,:-1]+f[:,1:])/2).ravel(),((f[:-1]+f[1:])/2).ravel()]
    ww=A(w); x=None
    for k in range(iters): # allow slowly varying stretch s so that phase aligns with direction
        rhs=np.r_[A(gx*s)[:m1],A(gy*s)[m1:]]
        x=spla.spsolve((G.T@sp.diags(ww)@G+1e-9*sp.eye(nx*ny)).tocsc(),G.T@(ww*rhs)); f=x.reshape(ny,nx)
        fy,fx_=np.gradient(f); s=np.clip(gaussian_filter(fx_*gx+fy*gy,3),.4,2.5); s/=np.average(s,weights=w)
    return f
def dehom(nx,ny,nc,V,F,fx,period,hom=None):
    q=nx//nc; mc=ny//q; Fc,fc=hom[0],hom[1]
    C,rho,s1,s2,th=homog_fields(nc,mc,V,Fc,fc); print('hom C %.2f'%C)
    R=lambda a:a.reshape(mc,nc); s1,s2,th,rho=map(R,(s1,s2,th,rho)); b=abs(s1)+abs(s2)+1e-12
    a1,a2=abs(s1)/b,abs(s2)/b; k=np.where(a1*a2>1e-6,(1-np.sqrt(np.maximum(0,1-4*a1*a2*rho)))/(2*a1*a2+1e-12),rho); t1,t2=np.minimum(k*a1,1),np.minimum(k*a2,1)
    e1=(np.cos(th),np.sin(th)); e2=(-np.sin(th),np.cos(th)); mid=rho*(1-rho)*4
    w=np.clip(mid,1e-2,None)
    out=[]
    for (gx,gy),t,wt in((e2,t1,w),(e1,t2,w)):
        gx,gy=comb(gx,gy,wt); f=phase(gx,gy,wt*np.where((t>.02)&(t<.98),1,.05))
        Z=lambda A:zoom(A,q,order=1,mode='nearest',grid_mode=True)
        ph=Z(f)*q/period; tri=2*abs(ph-np.floor(ph)-.5); T=Z(t)
        out.append((T-tri))   # >0 inside bar, width fraction T
    lev=np.maximum(*out); o=np.argsort(-lev.ravel(),kind='stable'); d=np.zeros(nx*ny); d[o[:int(V*nx*ny)]]=1; return d,C
if __name__=='__main__':
    nx=int(sys.argv[1]);V=float(sys.argv[2]);ny=nx//3; F,fx=mbb(nx,ny);sol=solver(nx,ny,F,fx);hom=mbb(120,40)
    ref=lambda d:0 if nx>500 else mkref()(d)
    for per in map(float,sys.argv[3].split(',')):
        t=time.time(); d,C=dehom(nx,ny,120,V,F,fx,per,hom); c0=sol(1e-6+d)[0]
        rm=float(sys.argv[4]); d1,_,cb,x=simp(nx,ny,V,F,fx,rm,.5*V+.5*d if 0 else np.clip(d*.8+.1,0,1),[2,2.5,3,3,3,3],[1,1,2,4,8,24],15,sol)
        print(nx,V,'period',per,'raw %.2f polished %.2f ref %.2f %.0fs'%(c0,cb,ref(d1),time.time()-t),flush=True); np.save(f'g{nx}_{V}_{per}.npy',d1); np.save(f'graw{nx}_{V}_{per}.npy',d)
