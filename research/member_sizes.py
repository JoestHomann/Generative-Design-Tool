from laminate_starts import *; from scipy.ndimage import distance_transform_edt as edt
def opening(d,dia):
    """solid that a disc of diameter dia (elements) can cover; outside of the envelope counts as solid (a member may lie on the border)"""
    pad=int(dia)+2; D=np.pad(d,pad,mode='edge'); r=dia/2
    core=edt(D)>=r-1e-9 ; out=edt(~core)<r+.0 ; return (D&out)[pad:-pad,pad:-pad]
def thin(p,d,mm):
    D=d.reshape(p.ny,p.nx); dia=mm/p.h; o=opening(D,dia); return (D&~o).sum()/D.sum()
def meas(p,d):
    return {w:round(100*thin(p,d,w),2) for w in (1.5,2,3,4,6,8,12,16,20)}
def certLB(n): c=json.load(open(f'f6_{n}/certificate.json')); return c['shape_bounds']['lower_bound_Nmm']
if __name__=='__main__':
    LB=certLB('beam_half'); print('LB',LB)
    for nx,mms in ((480,(12,16,24,32)),(960,(2,8,16))):
        for mm in mms:
            raw=json.load(open('examples/beam_half.json')); raw['mesh']={'nx':nx,'ny':nx//3}; raw['min_member_size_mm']=float(mm); p=S.parse(raw,LIB); m=fem.Model(p); t=time.time()
            o,b=ml.design(p,m); m.release(); u=ub(p,b.design)/Et(p); np.save(f'mm_{nx}_{mm}.npy',b.design); print(nx,'min',mm,'mm gap %.2f'%(100*(u/LB-1)),'%.0fs'%(time.time()-t),'% of material thinner than w:',meas(p,b.design),flush=True)
