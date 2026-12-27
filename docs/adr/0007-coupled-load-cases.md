# 0007: One translation for all load cases together

Date: 2026-12-26 · Status: accepted · Extends ADR 0001 to 0005

## Context

With several load cases every case had its own translation. On fine meshes the gap stayed at 9 % to 13 %, and most of it was in the lower bound: the optimum of the relaxed problem with layered materials lies 8 % to 12 % above the bound.

## Decision

Put the first-order stress functions of all K load cases into one vector P with 2K entries. For any two entries, dP_a/dx · dP_b/dy − dP_a/dy · dP_b/dx integrates to boundary terms, also if they belong to different load cases. So the translation may be any antisymmetric matrix W(x) with 2K rows. A single load case has one free entry (the former κ), two have 6, three have 15.

- **Cost of fading out.** The step that bounds the area of a curve now needs the matrix absolute value |W′|, taken with free positive scales D. The constants H/2π (closed curve) and H/π (open curve) stay.
- **Equations.** The displacements of all load cases are solved together, because W couples them.
- **Search.** The bound does not change to first order when a coupling is switched on from zero. So each pair of load cases is first tried with a finite coupling of either sign; then the bundle method of ADR 0004 improves all entries and D.
- **Rollers.** Along a roller the normal reactions of two load cases are both unknown, and the boundary term with both of them cannot be computed. There the load cases stay uncoupled, and the checker rejects a coupling.

The checker again takes the boundary terms from the stress fields of the upper bound only.

## Results

Finite-element value of the same design against the lower bound, 50 % material:

| Setup | Mesh | Before | Now |
| --- | --- | --- | --- |
| Clamped panel, shear and pull | 320 × 160 | 12.0 % | 9.6 % |
| Clamped panel, three load cases | 320 × 160 | 11.8 % | 9.7 % |
| Bridge, two load positions | 480 × 160 | 9.2 % | 7.6 % |

Certified gap, checked: `clamped_two_loads.json` (640 × 320) 9.34 %, `bridge_two_loads.json` (480 × 160) 8.91 %. **The target of 5 % is not met for several load cases.**

A solid part must get back its own value for any W. Random couplings of two and three load cases gave 98 % to 100 % of it, never more.

## Consequences

- One load case is the special case K = 1; its bounds changed by at most 0.1 % through a slightly different search. `beam_half.json` stays at 4.03 %.
- The certificate stores `translation` and `scales` instead of `kappa` and `alpha`. Older certificates need to be created again.
- The equations grow with the number of load cases, so solving directly stops at 60 000 / K² elements. Finer meshes use the steps of ADR 0005.
