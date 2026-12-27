# 0008: Prove the bound for every section force between supports

Date: 2026-12-27 · Status: accepted · Extends ADR 0003 and 0005

## Context

Between supports, the force that a stretch passes on is unknown (thrust and shear for one load case). ADR 0003 pays for that with the constant H/π instead of H/(2π), which halves the gain of the translation. Entry 20 of the research log sketched a case split into boxes, with about 0.7 points to win.

## Decision

For a given force c the first-order field is known at both ends of every line, so H/(2π) applies. The condition on c enters with a multiplier. A finite number of such proofs is combined to one for every c:

1. **Between points.** Take proofs at forces c_i with the same translation and use the weighted mean of all their fields for the weighted mean of the forces. Everything that is integrated over the material is convex in the fields, and the works and loads are linear. Only one term is quadratic, C(q, t, c), and for a quadratic form the error of the mean is known exactly. So

       bound(sum w_i c_i) >= sum w_i b_i - sum_(i<j) w_i w_j C(difference of i and j).

   No grid has to be fine enough for this to be valid. A coarse one only gives a lower value.
2. **Outside a box.** If one component of c lies beyond a limit, the plain relaxation with this condition is already good enough, because such a detour costs stiffness in every shape.

The engine finds the most favourable force with Newton's method (the derivative of the bound is −2 t plus that of the known boundary terms), places the box, a ring of points and the corners, and divides the triangles with the lowest values further. The proof at the most favourable force uses the finest mesh. Of the others only those that decide the minimum are carried to finer meshes.

The checker recomputes every point and every limit. It checks that the triangles cover the box: none is flat, and every edge lies on the border of the box or belongs to exactly two triangles on opposite sides.

## Results

Beam with both ends clamped, 50 % material:

| Mesh | Certified gap with ADR 0003 | Now |
| --- | --- | --- |
| 960 × 320 | 6.53 % | 5.43 % (new lower bound with the earlier design) |
| 1920 × 640 | not run | **4.53 %** (certified and checked) |

The value for every force lies only 0.1 % below the proof for the most favourable force alone. About 20 points suffice.

## Consequences

- One load case only. Two load cases have four unknown force components. The prototype gained 2.7 % instead of 2.2 % there, too little for the many more points; ADR 0003 stays in use for them.
- Certificates of such parts have the method `translation for every section force` with `points`, `cells` and `outside`. Older certificates keep their form.
- The lower bound for 960 × 320 takes about 8 minutes on four cores. The whole run on 1920 × 640 took 50 minutes with other work alongside. Its certificate has 161 MB, because every point stores its fields. The checker needs 1.5 minutes for it.
