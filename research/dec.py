from beam_common import *
nx=int(sys.argv[1]);V=float(sys.argv[2]); p=beam(nx,V); m=fem.Model(p); t=time.time()
o=optimizer.run(p,m); b=binarize.binarize(p,m,o.density); print('opt %.0fs it %d'%(time.time()-t,o.iterations),flush=True)
np.save(f'opt{nx}_{V}.npy',o.density); np.save(f'bin{nx}_{V}.npy',b.design)
lb,_=sb.best_lower_bound(p,sb.boundary(p)); L=lb.scaled_value; print('LB %.1f'%L)
pr=lambda s,v:print('%-28s %.1f  +%.2f%%'%(s,v,100*(v/L-1)),flush=True)
pr('FE Q4 same mesh',b.compliance*Et(p)); pr('Airy same mesh',ub(p,b.design))
q=beam(2*nx,V); d=up(b.design,p.ny,p.nx); mq=fem.Model(q)
pr('FE Q4 mesh/2',mq.compliance(mq.solve(d*q.material.youngs_modulus_MPa))*Et(q)); pr('Airy mesh/2',ub(q,d)); print(time.time()-t)
