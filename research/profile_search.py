from laminate_starts import *; from gdt import faded_bound as F; from dataclasses import replace
np.set_printoptions(linewidth=200,precision=2,suppress=True)
def go(tag,p):
    cs=sb.boundary(p); low,pl=sb.best_lower_bound(p,cs); t=time.time(); b=sb.best_faded_bound(p,cs,low.nu)
    print(tag,'plain %.5g const +%.2f%% profile +%.2f%%'%(pl,100*(low.scaled_value/pl-1),100*(b.value/pl-1)),b.stretch,'alpha %.2f'%b.fades[0].alpha,'%.0fs'%(time.time()-t)); print('   ',b.fades[0].kappa[::max(1,(b.fades[0].kappa.size-1)//20)],flush=True)
if __name__=='__main__':
    for V in (.3,.5): go(f'rollers {V}',case('rollers',V,120))
    for k in ('ends','pads'): go(k+' .5',case(k,.5,120))
    go('clamped .5',case('clamped',.5,80)); go('clamped .3',case('clamped',.3,80))
