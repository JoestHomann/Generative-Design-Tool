from member_sizes import *; from gdt import members; from scipy.ndimage import gaussian_filter; LB=certLB('beam_half')
for mm in (12.,16.,24.):
    d=np.load(f'mm2_{mm}_0.65.npy'); raw=json.load(open('examples/beam_half.json')); raw['mesh']={'nx':480,'ny':160}; raw['min_member_size_mm']=mm; p=S.parse(raw,LIB); m=fem.Model(p)
    print(mm,'start thin %.2f gap %.2f'%(100*members.too_thin(p,d).sum()/d.sum(),100*(ub(p,d)/Et(p)/LB-1)))
    for eta,st in ((.5,((3.,8.),(3.,32.))),(.5,((3.,32.),)),(.55,((3.,8.),(3.,32.))),(.6,((3.,8.),(3.,32.)))):
        for sig in (1.2,mm/p.h/4):
            optimizer.ETA_ERODED=eta; t=time.time(); x0=np.clip(gaussian_filter(d.reshape(p.ny,p.nx).astype(float),sig),.02,.98).ravel(); o=optimizer.run(p,m,None,st,x0); b=binarize.binarize(p,m,o.density); print('  eta',eta,len(st),'sig %.1f'%sig,'it',o.iterations,'thin %.2f gap %.2f'%(100*members.too_thin(p,b.design).sum()/b.design.sum(),100*(ub(p,b.design)/Et(p)/LB-1)),'%.0fs'%(time.time()-t),flush=True)
