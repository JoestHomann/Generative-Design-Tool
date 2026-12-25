# 0003: Fade the translation out at both ends between supports

Date: 2026-12-25 · Status: accepted · Extends ADR 0002

## Context

ADR 0002 needs all supports on one side of the envelope. A beam clamped at both ends, or a part on two feet, still used the plain relaxation.

## Decision

Look for a stretch of the envelope, along either axis, whose two long sides are free of supports. The translation is constant in the middle of the stretch and falls to zero at both ends. Outside the stretch it is zero, so any supports are allowed there. If the stretch reaches a free side, ADR 0002 applies to it unchanged.

Between supports, the section force that the stretch passes on is unknown. On each line across the stretch, the accumulated force therefore starts at a known value but ends at an unknown one. Its deviation from the reference is an open curve. Together with a copy rotated by 180° about the middle of its chord it forms a closed curve of twice the length and twice the area. This gives the estimate of ADR 0002 with H/π instead of H/(2π). All other terms with the unknown force are linear in the stress and enter as a prestrain. No assumption about the force is needed.

The engine tries up to three stretches on a coarse mesh and keeps the best. The derivation is in step 6 of the docstring of `engine/src/gdt/faded_bound.py`.

## Results

Beam 3:1, load in the middle of the upper side, certified gaps:

| Supports | Material | Mesh | Plain bound | This bound |
| --- | --- | --- | --- | --- |
| Two clamped feet | 50 % | 480 × 160 | 3.1 % | **2.9 %** |
| Clamped end and foot | 50 % | 480 × 160 | 5.7 % | 5.1 % |
| Clamped end and foot | 50 % | 960 × 320 | 4.8 % | **4.2 %** |
| Both ends clamped | 70 % | 480 × 160 | 5.5 % | **4.7 %** |
| Both ends clamped | 50 % | 480 × 160 | 9.5 % | 8.0 % |
| Both ends clamped | 50 % | 960 × 320 | 8.3 % | 6.8 % |

## Consequences

- The gain is about half of what a known section force would allow. Slender beams gain more (3.1 % at 5:1, 0.5 % at 2:1, 50 % material).
- Loads must keep clear of both ramps.
- If no stretch is free of supports, the plain bound remains.
- The certificate names the stretch (`left_side`, `first_column`, `last_column`, `free_end`) instead of `supported_side`. Older certificates with a faded translation need to be created again.
