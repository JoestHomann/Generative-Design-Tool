# 0006: Keep the minimum member size

Date: 2026-12-26 · Status: accepted

## Context

FR-08 asks for a minimum member size, enforced by the density filter. A measurement showed that the filter alone does not keep it: with 12 mm asked for, 1.3 % of the material was thinner, with 24 mm 10 %.

## Decision

If the minimum size spans at least three elements:

1. The optimizer computes the stiffness of a thinned part (projection threshold 0.65 instead of 0.5) and counts the material of the actual one. Members below the minimum size vanish in the thinned part and are not worth their material.
2. A short finish optimizes the actual part from there. Places that became slightly too thin get discs of the minimum size along their middle line; the material comes from the surface of thicker places. This is repeated while the design gets stiffer.

The engine measures the result: the share of material that no disc of the minimum size reaches inside the part. Certificate and report state it. It is not part of the proof.

## Results

Beam on rollers, 50 % material, envelope 960 × 320 mm:

| Minimum size | Mesh | Filter alone: gap, too thin | Now: gap, too thin |
| --- | --- | --- | --- |
| 12 mm | 480 × 160 | 5.8 %, 1.3 % | 6.3 %, 0.0 % |
| 16 mm | 480 × 160 | 6.0 %, 3.9 % | 6.2 %, 0.0 % |
| 24 mm | 480 × 160 | 6.2 %, 10.2 % | 7.3 %, 0.0 % |
| 12 mm | 960 × 320 | – | **4.73 %, 0.0 %** (certified) |

The values on 480 × 160 were measured before the finish was repeated and use the lower bound of the 960 × 320 run.

## Consequences

- The lower bound still allows members of any size. So the gap contains the true cost of the minimum size and says at most how much stiffer any part could be, even one that cannot be made.
- Sizes below three elements are only filtered, as before. The report shows if members are too thin.
- The minimum size of holes is not controlled.
