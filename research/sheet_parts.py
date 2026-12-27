"""One-piece parts cut from 5 mm plate: cheapest first, until one is strong enough.

Exploration for docs/specs/fabrication-mode.md. Same bracket as strip_parts.py, outline a
quadrilateral. No buckling check. The rates are assumptions, not measurements.
"""
import itertools
import time

import numpy as np
from gdt import setup,materials,fem
lib=materials.load_library()
raw=dict(schema_version=1,envelope=dict(width_mm=400.,height_mm=200.,thickness_mm=5.),mesh=dict(nx=40,ny=20),material=dict(custom=dict(name='S235',youngs_modulus_GPa=210,poissons_ratio=.3,density_kg_m3=7850)),material_budget=1.,min_member_size_mm=0,keep_out_regions=[dict(shape='circle',cx_mm=200,cy_mm=100,r_mm=25)],supports=[dict(x_mm=0,y_mm=0,width_mm=0,height_mm=200,fix='xy')],load_cases=[dict(name='a',weight=1.,loads=[dict(type='edge',edge='right',from_mm=80,to_mm=120,fx_N=0,fy_N=-10000)]),dict(name='b',weight=1.,loads=[dict(type='edge',edge='right',from_mm=80,to_mm=120,fx_N=6000,fy_N=0)])])
p=setup.parse(raw,lib);m=fem.Model(p);h=10.
X,Y=np.meshgrid((np.arange(40)+.5)*h,(np.arange(20)+.5)*h);hole=p.keep_out.reshape(20,40)
D=210e3/(1-.09)*np.array([[1,.3,0],[.3,1,0],[0,0,.35]])
a=.5/h;B=np.array([[-a,0,a,0,a,0,-a,0],[0,-a,0,-a,0,a,0,a],[-a,-a,-a,a,a,a,a,-a]])
c=[]
for l0,l1,r0,r1,n in itertools.product(range(0,100,20),range(120,201,20),range(0,81,20),range(120,201,20),(1,2,3)):
    if (l1+r1)/2-100-25<15 or 100-25-(l0+r0)/2<15: continue
    area=400*((l1-l0)+(r1-r0))/2-np.pi*625
    per=(l1-l0)+(r1-r0)+np.hypot(400,r0-l0)+np.hypot(400,r1-l1)+2*np.pi*25
    kg=area*5*n*7.85e-6*1.15;mi=n*(.8+per/1000*1.5+.3)+(n>1)*(1+(n-1)*2*.3*.4*.3258*9*1.3)
    c.append((2*kg+mi,mi,kg,l0,l1,r0,r1,n))
c.sort();T=time.time();fails=0
for k in c:
    _,mi,kg,l0,l1,r0,r1,n=k
    s=((Y>l0+(r0-l0)*X/400)&(Y<l1+(r1-l1)*X/400)&~hole).ravel()
    sol=m.solve(s*210e3);vm=0
    for u in sol.displacements:
        sg=u[m.dofs]@B.T@D.T/n;vm=max(vm,np.sqrt(sg[s,0]**2+sg[s,1]**2-sg[s,0]*sg[s,1]+3*sg[s,2]**2).max())
    d=m.forces[0]@sol.displacements[0]/1e4/n
    if fails<3 or vm<=235/1.5: print([round(float(v),2) for v in k],'vm',round(vm),'defl',round(float(d),2),'res',sol.max_relative_residual)
    if vm<=235/1.5: break
    fails+=1
print('catalogue',len(c),'cheaper ones rejected',fails,'best',k,'vm',vm,'defl',m.forces[0]@sol.displacements[0]/1e4/n,'s',time.time()-T)
