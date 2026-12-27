# Research log: proving a gap of 5 % or less

Goal: a certified gap of at most 5 % against every shape, for all typical setups. Each entry has a question, a test and a result. Negative results stay in.

## Status

| Case | Material | Best certified gap | Target |
| --- | --- | --- | --- |
| Beam on rollers | 70 % | 3.0 % (480 × 160) | met |
| Beam on rollers | 50 % | 4.1 % (960 × 320) | met |
| Beam on rollers, members of at least 12 mm | 50 % | 4.7 % (960 × 320) | met |
| Beam on rollers | 30 % | 4.96 % (1920 × 640) | met, just |
| Clamped panel | 70 % | 4.3 % (480 × 240) | met |
| Clamped panel | 50 % | 4.4 % (1280 × 640) | met |
| Clamped panel | 30 % | 10.0 % (960 × 480, experiment) | open |
| Beam on two clamped feet | 50 % | 2.4 % (480 × 160) | met |
| Beam on two clamped feet | 30 % | 2.3 % (480 × 160, experiment) | met, not yet certified |
| Beam, clamped end and foot | 50 % | 4.2 % (960 × 320) | met |
| Beam, both ends clamped | 70 % | 4.7 % (480 × 160) | met |
| Beam, both ends clamped | 50 % | 4.5 % (1920 × 640) | met |
| Clamped panel, two load cases | 50 % | 9.3 % (640 × 320) | open |
| Beam on two clamped feet, two load cases | 50 % | 8.9 % (480 × 160) | open |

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

**11. Is the estimate inside the ramp (ADR 0002) as tight as it can be?** No, it was too coarse by a factor of 2. The deviation from the reference is zero at both ends of each line, so it is a closed curve and H/(2π) holds instead of H/π. 4000 random curves stay below it and an ellipse reaches it. Gain over the plain bound on 60 × 30 with the best parameters:

| Material | H/π | H/(2π) |
| --- | --- | --- |
| 30 % | 4.6 % | 6.5 % |
| 50 % | 3.1 % | 4.1 % |
| 70 % | 1.4 % | 1.8 % |

The certified gap of the unchanged 640 × 320 design fell from 7.0 % to 5.6 %, together with a finer search over the parameters.

**12. Does another ramp shape help now?** No. Exponents from 0.8 to 1.6 stay within 0.12 points; the linear ramp is within 0.02 of the best.

**13. Would it help to subtract the estimate only from the slowly varying part of the stress?** No, by a calculation on paper, not tested numerically: the best multipliers convexify each cell, and that gives back the present relaxation.

**14. Do other restart schedules or thinner members give better designs?** No. Seven variants on 320 × 160 lie between 7.2 % and 7.5 %; the present one is among the best. Resolution matters: 7.2 % on 320 × 160, 5.6 % on 640 × 320, 4.7 % on 1280 × 640.

**15. Why did the optimizer's last stage waste steps?** On 1280 × 640 it jumped between a good design (106.9) and a bad one (116.3) for 50 steps and stopped on the bad one. It now returns the stiffest of the last 10 designs and stops when jumping brings no progress. A first version that took the best design of the whole stage was worse on small meshes (60 × 20 beam: 20.8 % instead of 16.3 % on the mesh) and was dropped.

**16. Cheaper bounds and checks.** Solving the relaxations mesh by mesh gives the same or slightly better bounds: 56 s instead of 232 s for the clamped panel on 640 × 320. In the checker a nested-dissection order halves the factorization; before that, it ran out of 8 GB on 1280 × 640. Now it needs 58 s and 5.2 GB.

Certified and checked with the final code of this cycle: `clamped_half.json` 4.71 % (19 min), `beam_half.json` 4.86 % (5.5 min), `beam.json` 3.46 % (1.5 min), on two cores.

**17. Can the translation be used between supports?** Yes, see ADR 0003. It fades out at both ends; the unknown section force makes the curves open and the constant H/π. On solid parts the bound stays below the finite-element value for every sign and load direction and reaches it within 1.5 %, which checks all terms.

**18. Why did the gain vanish on fine meshes at first?** The repeated update of the reference field diverged: +1.4 % on 60 × 20 turned into −1.1 % on 480 × 160. The bound is concave in the reference, but full steps overshoot in the horizontal thrust, which is soft. Steps that do not help are now taken back and halved. The gain is then 1.4 % on every mesh.

**19. How much more would a known section force give?** With H/(2π) the gain would be 2.8 % instead of 1.5 % (50 % material) and 3.0 % instead of 1.4 % (30 %), on 90 × 30.

**20. Can that be reached by a case split?** Partly, prototype only (`research/section_force_split.py`). Either the force lies in a small box around the expected value, or outside, where the detour costs stiffness. The shear force is stiff: outside a box of ±20 % of the load the bound rises by more than 10 %, so the box can be much smaller. The thrust is soft: ±5 % gains almost nothing, so several boxes are needed. Estimate: about 7 convex problems for 0.7 points at 50 %. Not built in yet.

**21. Can the unknown end value be paid for in the middle of the stretch?** No, by a calculation on paper: near H/π the price there is about 2.5 times the saving in the ramps.

Certified and checked with the final code of this cycle: `bridge.json` 2.87 %, `beam.json` 3.46 %, `beam_half.json` 4.86 %, `clamped_half.json` 4.73 %.

**22. Where does the gap at 30 % come from?** Mostly from the design. Gap on 480 × 160 (panel: 480 × 240), measured with four values for the same design:

| Case | Finite elements | on a mesh twice as fine | Stress field, twice as fine | Stress field |
| --- | --- | --- | --- | --- |
| Beam on rollers | 9.0 % | 10.2 % | 11.6 % | 12.2 % |
| Clamped panel | 11.5 % | 12.2 % | 12.9 % | 13.2 % |
| Two clamped feet | 0.8 % | 1.3 % | 2.0 % | 2.3 % |

**23. Do more starts on the coarse mesh help?** No. 14 combinations of schedule and member size gave 8.7 % to 10.3 % (finite elements). A finer mesh alone does not help much either: 8.2 % on 960 × 320, because the layout of the members stays the same.

**24. Do starts from the best micro-structured part help?** Yes, clearly at 30 %. They give regular trusses with many members, close to Michell's solutions. Beam on rollers at 960 × 320: 7.7 % instead of 9.7 %, and 7.3 % with the lower bound from the same mesh. The best bar spacing differs from case to case (0.15 to 0.3 of the height), so three spacings and the uniform start compete, and the stiffest goes on. Now part of the engine (`laminate.py`), for one load case and up to 60 % material.

This corrects entry 5, which saw no gain at 50 % on 480 × 160.

| Example | Before | Now | Time before | Time now |
| --- | --- | --- | --- | --- |
| `beam_half.json` | 4.86 % | 4.62 % | 6 min | 10 min |
| `clamped_half.json` | 4.73 % | 4.63 % | 19 min | 26 min |
| `bridge.json` | 2.87 % | 2.88 % | 1.6 min | 4.4 min |
| `beam_third.json` (30 %) | – | 7.27 % | – | 10 min |

At 70 % the new starts gave the same design in three times the time, so they are off there.

**25. Is the finite-element value a good guide for thin members?** No. On 480 × 160 the new design looks 2.0 points better in finite elements, but only 1.0 points better in the certified upper bound: members a few elements wide have stepped borders that the coarse elements treat as too stiff. On 960 × 320 the gain is real.

**26. A crash on fine meshes.** With 30 % material on 960 × 320 the solver reached a relative residual of 1.006e-10 instead of 1e-10, and the engine crashed. One step of iterative refinement did not lower it; it is the limit of double precision for such meshes. The limit is now 1e-9 (NFR-04). The margin of the bounds (1e-7) covers this, and an inaccurate solve is reported instead of crashing.

**27. Does 1920 × 640 fit into 8 GB?** Yes, after two changes. Nodes inside holes no longer enter the equations of the stress field (960 × 320: 1.3 GB instead of 3.3 GB, setup in under 1 s instead of 16 s). On fine meshes the optimizer only solves within 8 elements of the previous design. With 30 % material the gap fell from 7.3 % to 5.9 % (with the old lower bound).

**28. Is a closer bar spacing better on fine meshes?** No. Judged by the certified upper bound on 960 × 320: 0.22 of the height gives 7.3 %, all others between 0.15 and 0.32 give 7.9 % to 9.4 %.

**29. Where does the lower bound lose accuracy?** For the beam on rollers mostly under the load: 1.7 of 3.2 points at 30 % material lie in the first tenth of the length. For clamped parts the loss is small (1.4 points at 30 %).

**30. Does a translation that varies along the part help?** Yes on rollers, see ADR 0004: 0.3 to 0.4 points on fine meshes. The map promised up to 2.2 points; the cost of changing the translation takes most of that. No on clamped parts.

**31. Densities on 2 × 2 blocks against checkerboards?** No, much worse (the bound falls by 5 % to 12 %).

**32. Densities at sample points inside each element?** Yes. The relaxed problem then maximizes exactly what is certified: +1.2 % on 60 × 20, +0.5 % on 120 × 40, +0.2 % on 240 × 80. Used on small meshes. On finer meshes with one density per element, too many iterations make the bound worse, so they stop early.

**33. Which method finds the profile?** A quasi-Newton method failed on the kinks. A proximal bundle method works, but only with accurate inner solutions (entry 32).

**34. What the checker found.** The new checker derives the boundary terms from the stress field alone. It rejected the first roller certificates: the engine let the translation vary beside the roller, because the load on the opposite side had overwritten the mark. Fixed.

Certified and checked with the code of this cycle: `beam.json` 3.28 %, `bridge.json` 2.83 %, `beam_half.json` 4.29 %, `clamped_half.json` 4.61 %, `beam_third.json` 5.34 % (22 min, 6.2 GB).

**35. Can the finished design be improved directly by the certified upper bound?** No. Moving material from weakly to strongly stressed borders gained 0.01 points on 960 × 320. The shape is already optimal for its layout.

**36. Is an exact solution needed for finer proof fields?** No, see ADR 0005. For the 960 × 320 beam at 30 % the upper bound falls from 7.27 % to 7.00 % after ten conjugate gradient steps on the halved elements; the exact solution gives 6.98 %. A second halving gives 6.88 %. The steps need 1.2 GB instead of more than 4 GB.

**37. The same for the lower bound?** Yes. On 960 × 320 it reaches what direct solutions gave before, in a third of the time. The mean of the last rounds is better than the best single round (+0.03 %), as concavity suggests.

**38. A mistake in between.** A faster way to distribute the material budget stopped too early and made the lower bound 2 % worse. The values were still valid bounds, so the checker could not notice; the comparison with the results of the day before did. The function now has its own tests.

Certified and checked with the code of this cycle: `beam_third.json` 4.99 % (24 min), `beam_half.json` 4.05 %, `clamped_half.json` 4.41 %, `beam.json` 2.98 %, `bridge.json` 2.37 %.

**39. Does the design keep the minimum member size?** Not before this cycle, see ADR 0006. The filter alone left up to 10 % of the material too thin.

**40. How much does a minimum size cost?** Surprisingly little. With the filter alone the gap grows from 5.7 % (4 mm) to 6.2 % (24 mm, 7.5 % of the height). Keeping the size strictly costs about half a point at 12 mm. With 12 mm the certified gap is 4.73 % on 960 × 320.

**41. Is it best to optimize the thinned part to the end?** No. A finish with the actual part gains 0.5 to 1.5 points, but makes 1 % to 3 % of the material too thin again. Thickening those places costs little. Adding layers of elements left ragged borders, and discs around the wrong middle points left lumps; discs along the middle line of the whole part work. Repeating the finish once gained another 0.35 points.

**42. Two faster steps.** Large filters use the FFT, and the search for the volume needs about 8 filter calls instead of 50.

Certified and checked with the code of this cycle: `beam_half_12mm.json` 4.73 %, `beam_third.json` 4.96 %, `beam.json` 2.97 %, `bridge.json` 2.37 %, `beam_half.json` 4.05 %, `clamped_half.json` 4.47 %.

**43. Where is the gap with several load cases?** Mostly in the bound. At 50 % material it was 12.0 % (clamped panel, two load cases) and 9.2 % (bridge, two load positions). The optimum of the relaxed problem with layered materials lies 11.9 % and 8.1 % above the bound, so a better design could only win a small part.

**44. Does a better translation per load case help?** Hardly: 1.7 % to 3.2 %, even if every point could choose its own. Coupling two cases by their mixed determinant added nothing.

**45. Do antisymmetric couplings help?** Yes, see ADR 0007. In single points the bound rises from 0.956 to 0.987 of the layered optimum. A simplex search had first suggested that they bring nothing: it started at zero, where the bound is level by symmetry. A proper convex solution showed the gain.

**46. How much of it remains with supports?** A small part. A coupling that is constant over the whole panel would raise the plain bound by 11 %, but it has to fade out towards the supports. Compared with separate translations the bound rises by 1.5 % to 2.2 % on fine meshes, and the gap falls to 9.6 % and 7.6 %.

**47. Two mistakes in between.** The prototype first used weighted loads together with a weighted energy, which gave a wrong value. And the first comparison with the old code loaded the new engine by accident; it was repeated with a check of the loaded path.

Certified and checked with the code of this cycle: `clamped_two_loads.json` 9.34 %, `bridge_two_loads.json` 8.91 %, `beam_half.json` 4.03 %. The other examples were not run again.

**48. Should the certified upper bound choose between starts?** Only on the mesh of the certificate. On 120 × 40 with 30 % material two designs differ by 0.05 % in finite elements, but by 2.7 % in the certified upper bound. Rounding, and with it the number of threads, decided which one won: a gap of 23 % or 26 %. On that mesh the certified bound now decides, which costs about 0.05 s per design there. On coarser meshes the finite elements still decide: choosing by the certified bound there gave 4.31 % for `beam_half.json` (4.03 % with the old rule, on the same machine), because thin members look bad on a coarse mesh and good on the next one.

**49. Can the unknown section force be split into cases without a fine grid?** Yes, see ADR 0008. Proofs for a few given forces combine to one for every force in between, with an error that is known exactly. For the beam with both ends clamped at 50 % the lower bound rises by 2.6 % instead of 1.4 % over the plain one (120 × 40).

**50. Three mistakes on the way.** All of them cost sharpness, not validity, so no check failed. First, the search for the most favourable force left out that the known boundary terms also depend on it, and ended beside the minimum. It showed when the bound was plotted against its supposed derivative. Second, points near the minimum took full steps in their reference fields. These overshoot (7.178, then 7.150 and 7.171). A quarter step gives 7.183 at once, and two rounds are enough. Third, the points near the minimum stayed on too coarse a mesh. Together the gap on 960 × 320 fell from 5.9 % to 5.4 %.

**51. How much does the mesh of the lower bound matter here?** The proof for the most favourable force gives 7.175 (million N²) on 240 × 80, 7.211 on 480 × 160, 7.226 on 960 × 320 and 7.232 on 1920 × 640. Solving on a mesh or only improving the fields of the coarser one makes no difference.

**52. Do the same steps help with two load cases?** Little. With four unknown force components the prototype raised the bound by 2.7 % instead of 2.2 % (60 × 20). Not built in.

Certified and checked with the code of this cycle: `both_ends_half.json` 4.53 % (50 min, with other work alongside).

## Open questions

- More margin at 30 % material, for example by a second halving where memory allows.
- Several load cases: still 9 %. The cost of fading out the coupling at the supports takes most of the gain. Can it depend on y as well, or can the supports be treated better?
- Couplings on rollers (ADR 0007)?
- Minimum member sizes at 30 % material, and a minimum size for holes.
- Starts for several load cases.
