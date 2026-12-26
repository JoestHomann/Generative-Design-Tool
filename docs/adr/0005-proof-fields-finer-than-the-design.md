# 0005: Proof fields on a finer mesh than the design

Date: 2026-12-26 · Status: accepted · Extends ADR 0001 to 0004

## Context

Both bounds lose accuracy because their fields live on the design's mesh: the stress field cannot follow the peaks at the corners of the stepped borders, and the displacement field is too stiff. Solving on a finer mesh would need four times the memory.

## Decision

Every equilibrated stress field and every displacement field gives a valid bound, solved or not. So the solved fields are carried over to a mesh with half the element size, where they are the same functions, and improved by a few conjugate gradient steps without any matrix. The missing part is local, so few steps are enough. For the lower bound the densities are updated in between; the rounds swing around the optimum, and because the bound is concave, the mean of the last rounds is used as well.

Elements are halved once, or twice for meshes of up to 25 000 elements, as long as the finer mesh stays below 5.2 million elements.

The checker divides every element of the design in the same way and then checks the fields as before. It needs no information on how they were found.

## Results

| Example | Material | Before | Now |
| --- | --- | --- | --- |
| Beam on rollers, 1920 × 640 | 30 % | 5.34 % | **4.99 %** |
| Clamped panel, 1280 × 640 | 50 % | 4.61 % | 4.41 % |
| Beam on rollers, 960 × 320 | 50 % | 4.29 % | 4.05 % |
| Beam on rollers, 480 × 160 | 70 % | 3.28 % | 2.98 % |
| Bridge on two feet, 480 × 160 | 50 % | 2.83 % | 2.37 % |

## Consequences

- The constant translation of ADR 0001 is now a special case of the profile. Its separate path is gone from engine and checker.
- The certificate states `refinement` and stores numbers with bytes grouped by significance. Fields that may be chosen freely are rounded. Certificates still grow: 96 MB for the 1920 × 640 beam. Older certificates need to be created again.
