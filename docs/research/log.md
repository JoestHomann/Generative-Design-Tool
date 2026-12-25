# Research log: proving a gap of 5 % or less

Goal: a certified gap of at most 5 % against every shape, for all typical setups. Each entry has a question, a test and a result. Negative results stay in.

## Status

| Case | Material | Best certified gap | Target |
| --- | --- | --- | --- |
| Beam on rollers | 70 % | 3.5 % (480 × 160) | met |
| Beam on rollers | 50 % | 4.9 % (960 × 320) | met |
| Beam on rollers | 30 % | 12.4 % (480 × 160, experiment) | open |
| Clamped panel | 70 % | 4.3 % (480 × 240) | met |
| Clamped panel | 50 % | 7.0 % (640 × 320) | open |

## Entries

**1. Is the gap the bound's fault or the design's?** Both. For the beam with 50 % material the best micro-structured part lies about 1.5 % above the translated bound. The designs lie a further 4 to 6 % above that.

**2. Does a checkerboard-free reference change entry 1?** Yes. With laminate parameters free in every element, the reference came out up to 3 % too low and once even below the proven bound. With parameters constant on 2 × 2 or 4 × 4 patches this disappears. Use only the patched version (`research/c3h.py`).

**3. Can the translation be extended to clamped supports?** Yes, see ADR 0002. Gain for the clamped panel: 4.1 % at 40 % material, 2.4 % at 60 % (60 × 30 mesh).

**4. Does a freely shaped ramp help?** No. 260 evaluations improved the bound by less than 0.1 points.

**5. Do starting designs from the micro-structured optimum help?** Beam, 50 %, 480 × 160: 152.8 against 152.8 with slow continuation, so no gain at that resolution. At 960 × 320 they led to the best design so far.

**6. Where does the gap at 50 % come from?** Beam, 480 × 160, gap 7.28 %. Evaluating the same design's upper bound on a mesh twice as fine gives 6.96 %, and the finite-element value on that mesh is 6.03 %. So the stress field accounts for 0.3 to 1.2 points. The rest is the design (its shape and resolution) and about 1.5 points of slack in the lower bound.

**7. Is it better to settle the design on a coarse mesh and refine it?** Yes. Beam, 50 %, 480 × 160, with a start at 240 × 80: 6.6 % instead of 7.3 %, in 56 s instead of 87 s. Three schedules for the finer mesh differed by less than 0.1 points. Starting even coarser (120 × 40) was worse for the beam and slightly better for the clamped panel.

**8. How large must members be on the coarse meshes?** With the smallest filter (1.5 elements) most of the gain from entry 7 was lost (7.2 %). Member size in elements of the coarse mesh against the gap:

| Case | 2.0 | 2.5 | 3.0 |
| --- | --- | --- | --- |
| Beam, 50 %, 480 × 160 | 6.59 % | **6.51 %** | 6.85 % |
| Beam, 30 %, 480 × 160 | 12.49 % | **12.44 %** | not run |
| Clamped panel, 50 %, 320 × 160 | 9.19 % | **8.78 %** | 8.86 % |

The engine uses 2.5. The differences between 2.0 and 2.5 are small in two of three cases.

**9. Certified run at 50 %.** `examples/beam_half.json` (960 × 320): 4.86 %, 435 s on two cores, confirmed by the checker. The first attempt gave 4.98 %, but the checker rejected the certificate: on this mesh the two solvers differ by 7e-9 in compliance, more than the margin of 1e-9 for the bound on the mesh. The engine now uses 1e-7, and the checker also requires the margin to cover the difference it sees. The bound against every shape was not affected.

**10. Do more sample points sharpen the lower bound?** Yes, for free. 5 × 5 instead of 3 × 3 points per element: 0.12 points.

## Open questions

- 30 % material, and the clamped panel at 50 %: finer meshes, or a better bound? At 30 % the bound alone leaves about 2.5 points.
- Supports on two or more sides (for example a beam clamped at both ends).
- Evaluating the upper bound on a refined mesh would gain up to 0.3 points (entry 6). Is that worth the larger certificate?
