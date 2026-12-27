"""Welded strips from 5 mm plate: cheapest part by mixed-integer programming, with a proven bound.

Exploration for docs/specs/fabrication-mode.md. Needs highspy.
    python research/strip_parts.py front   # four weightings of material against labour
    python research/strip_parts.py tree    # own branch-and-bound tree, as a checker would need it
Bracket 400 x 200 mm, hole r = 25 mm in the middle, left edge held, 10 kN down or 6 kN outward
at the right edge. The rates in build() are assumptions, not measurements.
"""
import heapq
import itertools
import sys
import time

import numpy as np

import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
E=210e3; fy=235.; SF=1.5; t=5.; rho=7.85e-6
cx=lambda a,b:a[0]*b[1]-a[1]*b[0]
W,H=400.,200.
def build(nx,ny,widths,layers,price,rate,umax=None,holes=((200,100,25),)):
    P=np.array([(x,y) for y in np.linspace(0,H,ny) for x in np.linspace(0,W,nx)])
    load=int(np.argmin(np.hypot(P[:,0]-W,P[:,1]-H/2)))
    sup=[i for i,p in enumerate(P) if p[0]==0]
    mem=[]
    for a,b in itertools.combinations(range(len(P)),2):
        d=P[b]-P[a];L=np.hypot(*d)
        if a in sup and b in sup: continue
        bad=False
        for x,y,r in holes:
            c=np.array([x,y]);s=np.clip((c-P[a])@d/L**2,0,1)
            if np.hypot(*(P[a]+s*d-c))<r+max(widths)/2: bad=True
        if not bad: mem.append((a,b,L))
    var=[(m,w,n) for m in range(len(mem)) for w in widths for n in layers]
    F=[np.array([0,-10e3]),np.array([6e3,0.]),None]
    ang=np.random.default_rng(1).uniform(0,2*np.pi,len(P))
    nv=len(var);K=len(F);N=len(P)
    # vars: y(nv), z(N), q(nv*K), e(nv*K) energies
    ntot=nv+N+nv*K*2
    c=np.zeros(ntot);mins=np.zeros(ntot);kg=np.zeros(ntot);A=np.zeros(nv);cc=np.zeros(nv);ct=np.zeros(nv);Ls=np.zeros(nv)
    for v,(m,w,n) in enumerate(var):
        L=mem[m][2];Ls[v]=L;A[v]=w*n*t
        I=w*(n*t)**3/12;ct[v]=A[v]*fy/SF;cc[v]=min(ct[v],np.pi**2*E*I/L**2/SF)
        cut=2*(L+w)/1000*n
        weld=(2*2*w*n+(n>1)*(n-1)*2*0.3*L)/1000   # m of a3 weld at ends; stitched layers 30 %
        mins[v]=n*(0.5+0.3)+cut*(1/2.0+1.0)+1.0*2+weld*0.3258*9*1.3
        kg[v]=A[v]*L*rho*1.15
    mins[nv:nv+N]=1.0
    c=price*kg+rate/60*mins
    R=[];lo=[];hi=[]
    def add(ix,co,l,h): R.append((ix,co));lo.append(l);hi.append(h)
    for m in range(len(mem)):
        ix=[v for v in range(nv) if var[v][0]==m]
        for nd in mem[m][:2]: add(ix+[nv+nd],[1]*len(ix)+[-1],-np.inf,0)
    q=lambda v,k:nv+N+k*nv+v
    e=lambda v,k:nv+N+K*nv+k*nv+v
    for k in range(K):
        for v in range(nv):
            add([q(v,k),v],[1,-ct[v]/1e3],-np.inf,0); add([q(v,k),v],[-1,-cc[v]/1e3],-np.inf,0)
        for nd in range(N):
            if nd in sup: continue
            for ax in (0,1):
                ix=[];co=[]
                for v,(m,w,n) in enumerate(var):
                    a,b,L=mem[m]
                    if nd in(a,b):
                        d=(P[b]-P[a])/L*(1 if nd==a else -1); ix.append(q(v,k));co.append(d[ax])
                if F[k] is None:
                    add(ix+[nv+nd],co+[0.1*(np.cos,np.sin)[ax](ang[nd])],0,0); continue
                r=-F[k][ax]/1e3 if nd==load else 0
                add(ix,co,r,r)
    # crossings without node
    def cr(p,q_,r,s): return (cx(q_-p,r-p)*cx(q_-p,s-p)<-1e-6) and (cx(s-r,p-r)*cx(s-r,q_-r)<-1e-6)
    for i,j in itertools.combinations(range(len(mem)),2):
        if cr(P[mem[i][0]],P[mem[i][1]],P[mem[j][0]],P[mem[j][1]]):
            ix=[v for v in range(nv) if var[v][0] in(i,j)]; add(ix,[1]*len(ix),-np.inf,1)
    for i,(a,b,L) in enumerate(mem):
        d=P[b]-P[a]
        for k in range(N):
            if k not in(a,b) and abs(cx(d,P[k]-P[a]))<1e-6 and 0<(P[k]-P[a])@d<L*L:
                ix=[v for v in range(nv) if var[v][0]==i]; add(ix+[nv+k],[1]*(len(ix)+1),-np.inf,1)
    # at least 2 members at every used free node
    for nd in range(N):
        if nd in sup: continue
        ix=[v for v in range(nv) if nd in mem[var[v][0]][:2]]
        add(ix+[nv+nd],[1]*len(ix)+[-2],0,np.inf)
    lb=np.zeros(ntot);ub=np.full(ntot,np.inf);ub[:nv+N]=1;lb[nv+N:nv+N+K*nv]=-np.inf;lb[nv+load]=1
    return dict(P=P,mem=mem,var=var,c=c,R=R,lo=lo,hi=hi,lb=lb,ub=ub,nv=nv,N=N,K=K,mins=mins,kg=kg,A=A,Ls=Ls,q=q,e=e,F=F,ntot=ntot)
def mat(R,n):
    r=np.concatenate([[i]*len(x[0]) for i,x in enumerate(R)]);return sp.csr_matrix((np.concatenate([x[1] for x in R]),(r,np.concatenate([x[0] for x in R]).astype(int))),shape=(len(R),n))
def solve(M,umax=None,gap=1e-3,tl=300,rounds=12):
    """umax: tip deflection limit (compliance F*u) for load case 0"""
    nv,q,e=M['nv'],M['q'],M['e'];R=list(M['R']);lo=list(M['lo']);hi=list(M['hi'])
    integ=np.zeros(M['ntot']);integ[:nv+M['N']]=1;T=time.time()
    if umax:
        R.append(([e(v,0) for v in range(nv)],[1.]*nv));lo.append(-np.inf);hi.append(10e3*umax/1e3)
    fl=M['Ls']/(E*M['A'])*1e3   # J per kN^2
    def cut(v,q0):
        R.append(([e(v,0),q(v,0),v],[1.,-2*fl[v]*q0,fl[v]*q0*q0]));lo.append(0);hi.append(np.inf)
    if umax:
        for v in range(nv):
            for q0 in(-10,10,-20,20): cut(v,q0)
    for r in range(rounds):
        s=milp(M['c'],constraints=LinearConstraint(mat(R,M['ntot']),lo,hi),bounds=Bounds(M['lb'],M['ub']),integrality=integ,options=dict(mip_rel_gap=gap,time_limit=tl))
        if s.x is None: return s,None,time.time()-T,r
        on=[v for v in range(nv) if s.x[v]>.5]
        en=sum(fl[v]*s.x[q(v,0)]**2 for v in on)*1e3/10e3
        if not umax or en<=umax*1.001: break
        for v in on:
            for q0 in {round(s.x[q(v,0)],3)}: 
                for u in range(nv):
                    if M['var'][u][0]==M['var'][v][0]: cut(u,q0)
    return s,on,time.time()-T,(r+1,en)
def show(M,s,on,T,ex,tag):
    print(f"{tag:26s} cost {s.fun:6.2f} bound {s.mip_dual_bound:6.2f} | {M['mins']@s.x:5.1f} min {M['kg']@s.x:5.2f} kg | parts {sum(M['var'][v][2] for v in on)} | {T:5.1f}s nodes {s.mip_node_count} rounds/deflection {ex}",[(tuple(M['P'][M['mem'][M['var'][v][0]][0]]),tuple(M['P'][M['mem'][M['var'][v][0]][1]]))+M['var'][v][1:] for v in on],flush=True)

if __name__ == "__main__":
    job = sys.argv[1]
    if job == "front":
        for price, rate in ((2, 0.01), (20, 60), (5, 60), (2, 60)):
            M = build(5, 3, (15, 20, 30, 40), (1, 2, 3), price, rate)
            x, on, T, ex = solve(M, tl=25)
            show(M, x, on, T, ex, f"{price} EUR/kg {rate} EUR/h")
    if job == "tree":
        M = build(5, 3, (15, 20, 30, 40), (1, 2, 3), 2.0, 60.0)
        x, on, T, ex = solve(M, tl=25)
        show(M, x, on, T, ex, "optimum")
        A=mat(M['R'],M['ntot']);
        import highspy
        h=highspy.Highs();h.setOptionValue('output_flag',False)
        lp=highspy.HighsLp();lp.num_col_=M['ntot'];lp.num_row_=A.shape[0];lp.col_cost_=M['c'];lp.col_lower_=M['lb'];lp.col_upper_=M['ub'];lp.row_lower_=np.array(M['lo'],float);lp.row_upper_=np.array(M['hi'],float)
        lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise;lp.a_matrix_.start_=A.indptr;lp.a_matrix_.index_=A.indices;lp.a_matrix_.value_=A.data;h.passModel(lp)
        nb=M['nv']+M['N'];inc=x.fun;T0=time.time()
        for target in(.05,):
            heap=[(-1,0,{})];leaves=0;n=0;first=None;cnt=0;done=[]
            while heap and time.time()-T0<60:
                _,_,fx=heapq.heappop(heap);n+=1
                lo_=M['lb'][:nb].copy();up=M['ub'][:nb].copy()
                for i,v in fx.items(): lo_[i]=up[i]=v
                h.changeColsBounds(nb,np.arange(nb,dtype=np.int32),lo_,up);h.run()
                st=h.getModelStatus()
                if st!=highspy.HighsModelStatus.kOptimal: leaves+=1;continue
                o=h.getInfo().objective_function_value;first=first or o
                if o>=inc*(1-target): leaves+=1;continue
                y=np.array(h.getSolution().col_value)[:nb];f=np.minimum(y,1-y)
                if f.max()<1e-6: leaves+=1;continue
                i=int(np.argmax(f*(1+M['c'][:nb])))
                for v in(0,1): cnt+=1;heapq.heappush(heap,(o,cnt,{**fx,i:v}))
            print('root LP bound',first,'incumbent',inc,'own tree nodes',n,'leaves',leaves,'open',len(heap),'global bound',heap[0][0] if heap else inc*(1-target),'s',time.time()-T0)
