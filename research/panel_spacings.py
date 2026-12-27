"""Bar spacings of the starting designs for the clamped panel at 30 %: proven compliance."""
import json, sys, time
sys.path[:0] = ['engine/src']
from gdt import fem, materials, multilevel as ml, setup as S, shape_bounds as sb
nx, base, V = int(sys.argv[1]), int(sys.argv[2]), .3
r = json.load(open('examples/clamped_half.json')); r['mesh'] = {'nx': nx, 'ny': nx // 2}; r['material_budget'] = V; r['min_member_size_mm'] = 160 / nx
p = S.parse(r, materials.load_library(None)); ml.BASE_ELEMENTS = base
run = ml.optimizer.run
def without_uniform(level, model, progress, stages, start=None, active=None, **more):
    """A uniform start is cut short, so that the start under test goes on."""
    return run(level, model, progress, stages if start is not None else ((1.0, 1.0),), start, active, **more)
ml.optimizer.run = without_uniform
for s in map(float, sys.argv[3].split(',')):
    t = time.time(); ml.SPACINGS = (s,); ml.PROMISING = 1.0001
    o, b = ml.design(p, fem.Model(p))
    print(nx, base, s, 'FE %.5g' % (b.compliance * p.material.youngs_modulus_MPa * p.thickness / 1e6), 'proven %.5g' % (sb.proven_compliance(p, b.design) / 1e6), '%.0fs' % (time.time() - t), flush=True)
