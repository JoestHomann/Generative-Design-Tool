# geometric nested dissection ordering vs MMD: fill of SuperLU on a full grid
import sys,time,numpy as np,scipy.sparse as sp,scipy.sparse.linalg as spla,resource
sys.path[:0]=['engine/src']
from gdt.fem import element_stiffness,element_dofs
nx=int(sys.argv[1]);ny=nx//2;how=sys.argv[2]
D=element_dofs(nx,ny).astype(np.int32);ke=element_stiffness(.33,1.)
n=2*(nx+1)*(ny+1)
k=sp.csc_matrix((np.tile(ke.ravel(),nx*ny),(np.repeat(D,8,axis=1).ravel(),np.tile(D,(1,8)).ravel())),shape=(n,n))
def nd(i0,i1,j0,j1,out):
    # nodes i0..i1-1, j0..j1-1
    w,h=i1-i0,j1-j0
    if w<=0 or h<=0: return
    if w*h<=16: out.append((np.arange(j0,j1)[:,None]*(nx+1)+np.arange(i0,i1)).ravel()); return
    if w>=h:
        m=(i0+i1)//2; nd(i0,m,j0,j1,out); nd(m+1,i1,j0,j1,out); out.append(np.arange(j0,j1)*(nx+1)+m)
    else:
        m=(j0+j1)//2; nd(i0,i1,j0,m,out); nd(i0,i1,m+1,j1,out); out.append(m*(nx+1)+np.arange(i0,i1))
o=[]; nd(0,nx+1,0,ny+1,o); o=np.concatenate(o); p=np.stack([2*o,2*o+1],1).ravel(); fixed=np.zeros(n,bool); J=np.arange(ny+1)*(nx+1); fixed[np.r_[2*J,2*J+1]]=True
if how!='nd': p=np.arange(n)
p=p[~fixed[p]]; a=k[p][:,p].tocsc(); del k; t=time.time()
lu=spla.splu(a,permc_spec='NATURAL' if how=='nd' else 'MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
print(nx,how,'%.1fs nnz %.3g'%(time.time()-t,lu.nnz),'%.2f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6))
