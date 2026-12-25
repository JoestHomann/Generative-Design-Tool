import sys,time,json,numpy as np
sys.path[:0]=['engine/src','tests/engine']
from gdt import setup as S, fem, shape_bounds as sb, optimizer, binarize, materials
LIB=materials.load_library(None)
def beam(nx,V,r=2.0):
    raw=json.load(open('examples/beam.json')); raw['mesh']={'nx':nx,'ny':nx//3}; raw['material_budget']=V
    raw['min_member_size_mm']=r*960/nx; return S.parse(raw,LIB)
def ub(p,d):
    nu=p.material.poissons_ratio
    return sum(lc.weight*sb.airy_energy(p,d,sb.equilibrated_airy(p,d,e,nu),nu) for lc,e in zip(p.load_cases,sb.boundary(p)))
def up(a,ny,nx,k=2): return np.kron(a.reshape(ny,nx),np.ones((k,k),a.dtype)).ravel()
Et=lambda p:p.material.youngs_modulus_MPa*p.thickness
