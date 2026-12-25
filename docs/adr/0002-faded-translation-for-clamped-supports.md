# 0002: Fade the translation out towards clamped supports

Date: 2026-12-25 · Status: accepted · Extends ADR 0001

## Context

The translation in ADR 0001 needs the integral of det σ over the envelope. That is known only if the supports are statically determinate rollers. Most real parts are bolted or clamped, and there the reactions are unknown. The bound then fell back to the plain relaxation.

## Decision

If all supports lie on one side of the envelope, use a translation κ(x) that is zero at the supported side and rises linearly to its full value over a ramp. The unknown reactions are multiplied by κ(0) = 0 and drop out. In exchange, a term appears inside the ramp that is quadratic in the accumulated section forces and has no definite sign. On every line parallel to the supported side, these forces are known at both ends of the line. Wirtinger's inequality therefore bounds the term by a small multiple of the stress energy, which is subtracted from the material's energy. What remains is a convex relaxation with a slightly modified material and a prestrain.

The full derivation is in the docstring of `engine/src/gdt/faded_bound.py`. It is valid for any number and position of supports on that side, including statically indeterminate ones, and for several load cases with separate translations.

## Results

Panel 2:1, clamped on one side, sheared on the opposite side:

| Material budget | Mesh | Plain bound | Faded translation |
| --- | --- | --- | --- |
| 70 % | 160 × 80 | 8.4 % | 6.6 % |
| 70 % | 320 × 160 | 7.0 % | 5.1 % |
| 70 % | 480 × 240 | 6.1 % | **4.3 %** |
| 50 % | 320 × 160 | 13.8 % | 10.1 % |

A free search over the ramp's shape improved the bound by less than 0.1 points, so the linear ramp stays.

## Consequences

- Loads on the two neighbouring sides must keep clear of the ramp. Loads on the supported side are not covered.
- Supports on two or more sides still use the plain bound, unless ADR 0001 applies.
- The checker transforms the setup itself, recomputes every term and needs no equation solver.
