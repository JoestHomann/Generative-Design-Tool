# Research log: proving a gap of 5 % or less

Goal: a certified gap of at most 5 % against every shape, for all typical setups. Each entry has a question, a test and a result. Negative results stay in.

## Status

| Case | Material | Best certified gap | Target |
| --- | --- | --- | --- |
| Beam on rollers | 70 % | 3.9 % (480 × 160) | met |
| Beam on rollers | 50 % | 7.3 % (480 × 160); 5.3 % in an experiment at 960 × 320 | open |
| Beam on rollers | 30 % | 14.6 % (experiment) | open |
| Clamped panel | 70 % | 4.3 % (480 × 240) | met |
| Clamped panel | 50 % | 10.1 % (320 × 160) | open |

## Entries

**1. Is the gap the bound's fault or the design's?** Both. For the beam with 50 % material the best micro-structured part lies about 1.5 % above the translated bound. The designs lie a further 4 to 6 % above that.

**2. Does a checkerboard-free reference change entry 1?** Yes. With laminate parameters free in every element, the reference came out up to 3 % too low and once even below the proven bound. With parameters constant on 2 × 2 or 4 × 4 patches this disappears. Use only the patched version (`research/c3h.py`).

**3. Can the translation be extended to clamped supports?** Yes, see ADR 0002. Gain for the clamped panel: 4.1 % at 40 % material, 2.4 % at 60 % (60 × 30 mesh).

**4. Does a freely shaped ramp help?** No. 260 evaluations improved the bound by less than 0.1 points.

**5. Do starting designs from the micro-structured optimum help?** Beam, 50 %, 480 × 160: 152.8 against 152.8 with slow continuation, so no gain at that resolution. At 960 × 320 they led to the best design so far.

## Open questions

- Designs at 50 % material and below: which start and which continuation get close to the micro-structured optimum at an affordable resolution?
- Supports on two or more sides (for example a beam clamped at both ends).
- How much of the upper bound is lost to the stepped element borders?
