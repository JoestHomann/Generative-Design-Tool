# homogenized (rank-2 laminate) optimum for the same MBB
import sys,numpy as np,time
from exp1 import *
def homog(nx,ny,V,F,fixed,nu=.33,it=250):
    D=element_dofs(nx,ny); n=2*(nx+1)*(ny+1); r=np.repeat(D,8,1).ravel(); c=np.tile(D,(1,8)).ravel(); fr=np.flatnonzero(~fixed)
    g=1/np.sqrt(3); cor=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float); Bs=[]
    def Bm(xi,et):
        b=np.zeros((3,8)); dx=cor[:,0]*(1+cor[:,1]*et)/2; dy=cor[:,1]*(1+cor[:,0]*xi)/2
        b[0,0::2]=dx;b[1,1::2]=dy;b[2,0::2]=dy;b[2,1::2]=dx; return b
    Bs=[Bm(a,b) for a in(-g,g) for b in(-g,g)]; B0=Bm(0,0)
    S0=np.array([[1,-nu,0],[-nu,1,0],[0,0,2*(1+nu)]])
    N=nx*ny; C=np.broadcast_to(np.linalg.inv(S0)*V,(N,3,3)).copy(); hist=[]
    for k in range(it):
        ke=sum(np.einsum('ki,nkl,lj->nij',b,C,b) for b in Bs)*.25
        K=sp.csc_matrix((ke.reshape(N,-1).ravel(),(r,c)),shape=(n,n))[fr][:,fr].tocsc()
        u=np.zeros(n); u[fr]=spla.splu(K,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,options=dict(SymmetricMode=True)).solve(F[fr])
        s=np.einsum('nij,jk,nk->ni',C,B0,u[D])
        m=(s[:,0]+s[:,1])/2; d=np.hypot((s[:,0]-s[:,1])/2,s[:,2]); s1,s2=m+d,m-d; th=.5*np.arctan2(2*s[:,2],s[:,0]-s[:,1])
        b=abs(s1)+abs(s2); lo,hi=0,b.max()*1e3
        while hi-lo>1e-9*hi:
            l=.5*(lo+hi)
            if np.clip(b/l,1e-3,1).sum()>V*N: lo=l
            else: hi=l
        rho=np.clip(b/hi,1e-3,1); a=np.clip(abs(s1)/b,.005,.995)
        q=(1-rho)/rho
        S=np.zeros((N,3,3)); S[:]=S0; S[:,0,0]+=q/a; S[:,1,1]+=q/(1-a); S[:,2,2]+=q*200
        co,si=np.cos(th),np.sin(th)
        T=np.zeros((N,3,3)) # stress global->local
        T[:,0]=np.stack([co**2,si**2,2*co*si],1);T[:,1]=np.stack([si**2,co**2,-2*co*si],1);T[:,2]=np.stack([-co*si,co*si,co**2-si**2],1)
        Sg=np.einsum('nki,nkl,nlj->nij',T,S,T); C=np.linalg.inv(Sg); hist.append(F@u)
    return hist[-1],rho,(s1,s2)
