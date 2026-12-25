from beam_common import *; import setups; from gdt import multilevel as ml
def bound(p):
    cs=sb.boundary(p); b=sb.best_lower_bound(p,cs)[0].scaled_value; f=sb.best_faded_bound(p,cs); return max(b,f.value if f else 0)
def case(k,V,nx):
    if k=='rollers': return beam(nx,V)
    if k=='clamped':
        r=json.load(open('examples/clamped_half.json')); r['material_budget']=V; r['mesh']={'nx':nx,'ny':nx//2}; r['min_member_size_mm']=160/nx
    else: r=setups.bridge(k,V,nx,nx//3)
    return S.parse(r,LIB)
if __name__=='__main__':
    V=float(sys.argv[1])
    for k,nx in (('rollers',480),('pads',480),('clamped',480)):
        p=case(k,V,nx); t=time.time(); L=bound(p); m=fem.Model(p); o,b=ml.design(p,m); np.save(f'd30_{k}_{nx}.npy',b.design); g=lambda v:100*(v/L-1)
        q=case(k,V,2*nx); d=up(b.design,p.ny,p.nx); mq=fem.Model(q); a=ub(p,b.design); fe2=mq.compliance(mq.solve(d*q.material.youngs_modulus_MPa))*Et(q); del mq; a2=ub(q,d)
        print(k,V,'LB %.6g'%L,'FE %.2f FE/2 %.2f Airy/2 %.2f Airy %.2f'%(g(b.compliance*Et(p)),g(fe2),g(a2),g(a)),'%.0fs'%(time.time()-t),flush=True)
