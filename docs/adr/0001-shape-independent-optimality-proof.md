# 0001: Prove optimality against every shape, not against mesh patterns

Date: 2026-12-25 · Status: accepted

## Context

The phase 1 certificate compares a design with every on/off pattern of its mesh. On the phase 1 benchmarks it reported gaps of 12 % to 32 %. The bound behind that claim cannot be tightened much, and the claim itself is weaker than it sounds:

- **Checkerboards.** In the bilinear finite-element model, a checkerboard with 50 % material has exactly half the stiffness of solid material (checked numerically for tension, biaxial load and shear). That is the ideal value the relaxation assumes. The mesh patterns therefore include designs that come close to the bound, although a real checkerboard touches only at points and carries no load.
- **Mesh-dependent compliance.** The compliance on the mesh is lower than the exact one, and the claim says nothing about shapes the mesh cannot represent.

Part of the gap was also the design: measured against the best possible micro-structured part, coarse single-scale designs lose 5 % to 15 %.

## Decision

The certificate carries a second, stronger claim, and the 5 % target refers to it: **no shape of any kind** inside the envelope, with the same material budget, supports and loads, has a lower exact compliance than the stated lower bound, and the design's exact compliance is at most the stated upper bound.

**Upper bound.** By the principle of minimum complementary energy, every stress field in equilibrium with the loads gives an energy at or above the exact compliance. The engine computes the best such field from a C1 bicubic Airy stress function. Equilibrium then holds exactly, so mesh error can only raise the bound.

**Lower bound.** For plane stress, with a(ν) the stress energy density times E·t,

    a(ν) = a(ν') + 2 (ν' − ν) det σ.

The integral of det σ over the envelope depends only on the boundary forces. If the supports are one straight roller in x and one in y, it is a known number B, so every shape satisfies

    c(ν) = c(ν') + 2 (ν' − ν) B / (E t).

This is the invariance found by Cherkaev, Lurie and Milton (1992). The convex relaxation applied to c(ν') is still a valid bound, and it is much tighter for a well-chosen ν' (about 0.7 to 0.9 for beams in bending). The relaxation is evaluated with one explicit displacement field, so any numerical error in that field weakens the bound but cannot make it wrong.

The checker evaluates both fields itself and solves no equations for this proof. It obtains B by integrating det σ directly instead of from the boundary forces.

## Results

Half of a three-point-bending beam, aspect ratio 3:1:

| Material budget | Mesh | Gap to every mesh pattern | Gap to every shape |
| --- | --- | --- | --- |
| 70 % | 480 × 160 | 3.5 % | 3.9 % |
| 50 % | 240 × 80 | 8.3 % | 10.2 % |
| 50 % | 480 × 160 | 7.8 % | 7.3 % |
| 50 % | 960 × 320 (experiment, not reproducible with the engine yet) | – | 5.3 % |
| 30 % | 480 × 160 (experiment) | – | 14.6 % |

The best micro-structured part, computed without checkerboards, lies about 1 % (70 % material), 1.5 % (50 %) and 2.5 % (30 %) above the lower bound. The larger share of each remaining gap is therefore the design, not the bound. (An earlier version said "within 1 %" for 50 %; that reference value was too low because of checkerboards.)

## Consequences

- Loads need a length (edge loads) and supports must be segments of the envelope's boundary. A point load deflects a real part infinitely, so no exact compliance exists. Other setups keep only the mesh claim, and the certificate says why.
- Tangential edge loads ramp to zero across their first and last element, because shear stress must vanish at a free corner.
- Clamped supports, or more than two rollers, leave B unknown. If all supports lie on one side of the envelope, ADR 0002 applies, and ADR 0003 for most other layouts. Otherwise the proof uses ν' = ν and the bound is weaker.
- Small gaps need fine meshes and many thin members. With little material the last few percent are expensive.
- The proof is two-dimensional. In 3D there is no equally simple invariance.
