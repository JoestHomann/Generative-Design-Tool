# 0004: Let the translation vary along the part

Date: 2026-12-26 · Status: accepted · Extends ADR 0001 to 0003

## Context

On statically determinate rollers the translation was constant (ADR 0001). A map of the loss showed that about half of it sits under the load, in the first tenth of the beam. There the material is compressed in both directions, and the best translation has the opposite sign.

## Decision

The translation may be any function of the position along the part that is linear on every element column and constant beside loads and supports. The derivation of ADR 0002 holds on each line across the part. On statically determinate rollers the accumulated force is known at both ends of every such line, so the constant H/(2π) applies and the translation need not vanish anywhere.

The bound is concave in the profile, so its best shape is found by ascent. The engine uses a proximal bundle method, because the bound has kinks where the profile is flat. Next to clamped supports the cost of the ramp dominates and free profiles bring nothing; there the simple ramp stays.

The checker does not repeat the engine's account of loads and reactions. The integral identity behind the proof holds for every admissible stress field, so the checker reads all boundary terms off the stress field that proves the upper bound.

## Results

Beam on rollers:

| Material | Mesh | Before | Now |
| --- | --- | --- | --- |
| 70 % | 480 × 160 | 3.46 % | 3.28 % |
| 50 % | 960 × 320 | 4.62 % | 4.29 % |
| 30 % | 960 × 320 | 7.27 % | 6.79 % |
| 30 % | 1920 × 640 | – | 5.34 % |

These numbers also contain the denser sampling of the relaxed problem and the design changes described in the research log (entries 27 to 34).

## Consequences

- The certificate stores the translation at every column border (`kappa`) instead of a ramp length. Older certificates with a faded translation need to be created again.
- The search costs about one to two minutes per problem, independent of the mesh.
