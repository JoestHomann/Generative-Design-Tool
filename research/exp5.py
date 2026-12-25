import sys
from exp4 import *
from exp3h import homog
nx=int(sys.argv[1]);V=float(sys.argv[2]);rm=float(sys.argv[3]);its=int(sys.argv[4]);mode=sys.argv[5];ny=nx//3;F,fx=mbb(nx,ny);sol=solver(nx,ny,F,fx)
x0=np.full(nx*ny,V); t=time.time()
if mode=='slow': ps=list(np.arange(1,3.01,.125))+[3]*6; bs=[1]*17+[1.5,2,4,8,16,32]
if mode=='multi': # large filter first, then shrink the filter: bars split hierarchically
    ps=[1,1.5,2,2.5,3];bs=[1]*5
    for f in (4,2.8,2,1.4): _,_,_,x0=simp(nx,ny,V,F,fx,rm*f,x0,ps,bs,its,sol); ps=[2,2.5,3];bs=[1]*3
    ps=[3]*6;bs=[1,2,4,8,16,32]
if mode=='low': ps=[1,1.2,1.4,1.6,1.8,2,2,2,2,2,3,3]; bs=[1,1,1,1,1,1,2,4,8,16,16,32]
d,C,cb,x=simp(nx,ny,V,F,fx,rm,x0,ps,bs,its,sol)
c2=0
print(nx,V,rm,mode,'bin %.2f ref %.2f %.0fs'%(cb,c2,time.time()-t),flush=True); np.save(f'f{nx}_{V}_{rm}_{mode}.npy',d)
