from beam_common import *; from gdt import multilevel as ml; from dataclasses import replace
raw=json.load(open('examples/clamped_half.json')); nx=int(sys.argv[1]); raw['mesh']={'nx':nx,'ny':nx//2}; L=5.65054e7
A=optimizer.STAGES_REFINE
S_={'A':A,'soft':((1.5,1.),(1.75,1.),(2.,1.))+A,'slowp':((2.,1.),(2.,2.),(2.,4.),(2.5,4.),(2.5,8.),(3.,8.),(3.,16.),(3.,32.)),'p3':((3.,1.),(3.,2.),(3.,4.),(3.,8.),(3.,16.),(3.,32.))}
orig=optimizer.run
for r,s,blur in ((2,'A',1.2),(1.5,'A',1.2),(1.5,'soft',1.2),(1.5,'slowp',1.2),(1.5,'p3',1.2),(1.5,'A',2.5),(2,'soft',2.5)):
    raw['min_member_size_mm']=r*80/nx; p=S.parse(raw,LIB); optimizer.STAGES_REFINE=S_[s]; ml.START_BLUR=blur; t=time.time(); m=fem.Model(p); o,b=ml.design(p,m)
    print(nx,r,s,blur,'it',o.iterations,'FE +%.2f Airy +%.2f'%(100*(b.compliance*Et(p)/L-1),100*(ub(p,b.design)/L-1)),'%.0fs'%(time.time()-t),flush=True)
