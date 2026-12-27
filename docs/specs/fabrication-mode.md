# Spec: fabrication mode (material and labour)

Status: implemented on the command line and in the desktop app; the trade-off is a table of up to three parts so far · 2026-12-27 · Extends `docs/requirements.md`; the desktop app has its own spec

## Problem

Topology optimization answers "what is the stiffest shape for this amount of material?". In a workshop the question is often a different one: "I have 5 mm steel plate. What is the least material and work that gives a part that holds?" The answer has to consist of pieces that can be cut from that plate, and it needs an estimate of the work steps and their duration.

## Solution

A second mode next to topology optimization. The user defines the available stock, the allowed processes and what the part must withstand. The tool returns:

- the part as a list of pieces to cut and joints to make,
- the work steps in order, each with its quantity and estimated minutes,
- material used, including offcut allowance, and total labour,
- a proven statement of how much cheaper any other part in the searched catalogue could be.

| | Topology mode (today) | Fabrication mode |
| --- | --- | --- |
| Given | Material budget | Required strength, optional deflection limit |
| Minimized | Compliance | Cost = labour time × hourly rate + material × price |
| Thickness | One free number | Whole layers of the available plates |
| Compared with | Every shape in the envelope | Every part in a stated catalogue |

## Scope of the first version

Flat parts loaded in their plane, as in the topology mode. A part has one or more layers of plate. Two kinds of construction compete:

1. **One piece:** an outline cut from plate, with cut-outs, in one or more identical layers.
2. **Joined strips:** straight strips of plate, welded where they meet. Bolted joints come later.

Later: folded parts, parts with plates in several planes (ribs, box sections), bar and tube stock, nesting on real sheets, curved outlines.

**Decision (Joest Homann, 2026-12-27):** flat parts come first, because the solver, checker and app are two-dimensional. Folded and three-dimensional welded parts need a shell model, which is a separate and much larger step.

## Input

### Stock

A small stock library ships with the engine (`gdt/fabrication/data/stock.json`). A setup lists the stock it may use, by name or with its own entries.

| Field | Meaning |
| --- | --- |
| `id`, `name` | For example `s235-plate-5` |
| `material` | Entry of the material library, or a custom material |
| `form` | `plate` in the first version |
| `thickness_mm` | Plate thickness |
| `sheet_mm` | Optional sheet size; no piece may be larger |
| `price_EUR_per_kg` | Used in the cost |
| `max_layers` | Optional limit on stacked layers |

A part uses one entry of the stock. With several entries, each is solved separately and the cheapest part wins, so no mixed-material welds are proposed. Mixed thicknesses in one part can come later.

The material library has S235JR and S355J2 with the minimum strengths of EN 10025-2 for 3 to 16 mm, and the correlation factors for fillet welds of EN 1993-1-8. Materials without weld data are only offered in one piece.

### Processes and time model

Every work step takes

    minutes = fixed time per job + time per piece × pieces + time per unit × quantity

The user switches off processes they do not have and can overwrite every rate. A part that needs a missing process is not in the catalogue.

| Step | Quantity | Default rate | Origin |
| --- | --- | --- | --- |
| Cut | m of cut edge, inner and outer | 3.0 min per piece, 1.4 min/m | Speed: GYS table. Per piece: derived, see below |
| Deburr | m of cut edge | 1.0 min per piece, 0.4 min/m | Derived from Farkas and Jármai, see below |
| Position and tack | Strip ends, used joints | 1.0 min each | Checked against Farkas and Jármai, see below |
| Weld, 3 mm fillet | m of weld | 0.3258 · a² min/m plus 30 %, a in mm: 3.8 min/m | Jármai, Farkas and Markó (2001) |
| Drill, bolt, straighten, coat | Holes, bolts, pieces, m² | Not modelled yet | To be added |

The defaults are typical values for a small steel workshop in Germany with hand-guided tools. They come from published figures, researched on 2026-12-27. Only the welding formula and the cutting speed are quoted directly; the others are derived:

- **Cutting, 1.4 min/m.** Oxy-fuel cuts 3 to 10 mm steel at 0.80 to 0.70 m/min, which is 1.25 to 1.43 min/m. Hand-guided plasma is faster, about 0.3 min/m at 5 mm by the same table. Laser cutting by a service provider follows other costs altogether.
- **Cutting and deburring, per m.** Farkas and Jármai give 1.14 · t^0.25 min/m for cutting and edge grinding together: 1.5 min/m at 3 mm, 1.7 at 5 mm, 2.0 at 10 mm. The defaults add up to 1.8 min/m, which leaves 0.4 min/m for deburring.
- **Per piece, 3 + 1 min.** For marking, fetching, clamping and putting down. A US benchmark for steel fabrication gives 6 min for flame cutting and deburring one piece, handling included. A strip with 1 m of edge takes 5.8 min here. How the 4 min split between the two steps is a guess; no German figure was found.
- **Tacking, 1 min per strip end.** Farkas and Jármai give Θ · √(pieces × kg) min for assembly and tacking. For the frame below that is 15 min at difficulty Θ = 2 and 22 min at Θ = 3; the default gives 17 min.

Drawing, setup and transport per job are not included; `per_job_min` takes them. The report and the app mark every step that still uses a default. Measured times for a few real parts remain the most useful calibration.

### Requirements on the part

- **Strength:** yield at limit load and ultimate at ultimate load, with the existing factor of safety and fitting factor.
- **Buckling:** at ultimate load, see below.
- **Deflection:** optional limit at the loads.
- Envelope, keep-out regions, supports and load cases as today. The envelope's thickness becomes the largest allowed depth.

### Weighting material against labour

The objective is one cost: labour at an hourly rate plus material at a price per kg. The two extremes, least material and least labour, are the same calculation with one term switched off. The result shows the trade-off between them as a small set of parts, so the user can choose without knowing exact rates.

**Defaults (A2):** 65 EUR/h, 2.30 EUR/kg for S235 and 2.45 EUR/kg for S355, net of VAT, all editable. The hourly rate is what small metal workshops in Germany charge: price portals name 45 to 88 EUR/h for skilled workers, and more for certified welding. No official statistic was found. The plate price is for one or two sheets (50 to 100 kg) from an online steel trader. Wholesale is cheaper, 1.51 EUR/kg from 80 kg and 1.07 above 500 kg; small cut-to-size pieces cost 4 EUR/kg or more. Wholesale lists S355J2 0.13 EUR/kg above S235. Material counts as the area of the pieces plus 15 % offcut. For a one-piece part, an inner cut-out therefore saves material on paper. If the cut-out is scrap in practice, a setting counts the full outline.

## How the search works

**One piece.** The outlines form a finite list. Material and work of each follow from its geometry without a stress analysis. The list is sorted by cost and tested from the cheapest upwards. The first part that meets every requirement is the best one in the list, because all cheaper ones were tested and failed.

**Joined strips.** All candidate strips between points of a grid, each with a width and number of layers, form a mixed-integer linear program. Choosing a strip and using a joint are yes/no variables with their material and minutes as costs. The strips have to meet these rules:

- They alone carry every load case as tension and compression, within the strength of strip and end welds and below the buckling load of a strip with hinged ends. End welds are fillets on both sides of 0.7 times the plate thickness, at least 3 mm.
- They also carry a sideways force of 1 % of the largest load at every used joint, so no joint can fold.
- They form a stable frame of hinged joints. At least as many strips meet at a joint as it has free directions; the same holds for any two joined joints and for all joints together.
- No two strips cross, or meet at less than 15°.

A branch-and-bound search returns the best part and a lower bound for all others. The idea of a layout optimization with yes/no choices follows work on trusses (Fairclough and Gilbert, 2020).

The rules treat a strip as a hinged bar. The whole welded part then has to pass the same stress, deflection and buckling analysis as a one-piece part. A part that fails is excluded and the search continues.

The cheaper of the two is the result, and the smaller of the two lower bounds applies to both.

## What the proof covers

**Claim:** *under the stated rates, this part costs at most x % more than the cheapest part in the stated catalogue that meets the stated requirements.* The gap is `(cost − lower bound) / lower bound`, as in the topology mode. The catalogue is named in the certificate: stock, layers, outlines, strip widths, grid and processes.

It does **not** claim:

- **Every shape.** The proof of ADR 0001 rests on a fixed amount of material and on stiffness. It does not carry over to labour and strength. A finer catalogue can contain a cheaper part.
- **True minutes.** The proof is only as good as the rates. If all rates are off by the same factor, the ranking by labour alone stays; if they are off relative to each other, another part may be better.
- **Strength of the real part.** Strength comes from the same kind of stress analysis as today's stress check. For one-piece parts, rejecting a cheaper outline also depends on that analysis, so the certificate names mesh and method.

The 5 % target can apply here too, with this narrower meaning. The app must never show the two kinds of gap under the same heading.

### Independent check

- **One piece:** the checker lists the catalogue itself, recomputes the costs and confirms that every cheaper outline fails.
- **Joined strips:** the engine stores its search tree. For each end of the tree it stores one multiplier per constraint. The checker writes down strips, costs and constraints itself. It computes a valid lower bound from the multipliers with plain arithmetic, without an optimizer, confirms that the ends cover all cases, and confirms that every excluded part really fails. General MILP certificates work on the same principle (VIPR: Cheung, Gleixner and Steffy, 2017).

HiGHS does not export its tree, so the engine has its own branch-and-bound around the linear programs.

## Experiment

Bracket 400 × 200 mm from 5 mm S235 plate, 25 mm radius keep-out in the middle, held on the left, 10 kN down or 6 kN outward on the right. Factor 1.5 on yield, which is stricter than the tool's rule. These experiments used earlier placeholder rates: 60 EUR/h, 2 EUR/kg, cutting 0.5 min per piece and 0.5 min/m, deburring 0.3 min per piece and 1.0 min/m. Scripts: `research/sheet_parts.py`, `research/strip_parts.py`.

| Part | Labour | Material | Proven |
| --- | --- | --- | --- |
| One tapered piece, 200 mm high on the left and 100 mm on the right | 3.0 min | 2.6 kg | Best of 1,452 outlines by stress; 400 cheaper ones failed, 2 s |
| Two strips, lower one doubled, least cost | 16.1 min | 2.05 kg | Best in the catalogue, 10 s |
| Strips, 20 EUR/kg instead of 2 | 18.7 min | 1.67 kg | Gap 35 % after 25 s |
| Strips, almost only material counted | 24.1 min | 1.14 kg | Gap 15 % after 25 s |

What this shows:

1. **The trade-off is large.** Among the strip parts, the least material takes about 50 % more labour, and the least labour about 80 % more material.
2. **One-piece parts must compete.** With these rates the single cut piece needs a fifth of the labour of the best welded part. A tool that only offered welded frames would give poor advice.
3. **Buckling decides.** The table's one-piece part was not checked for buckling. A textbook estimate for a plain 200 mm high, 5 mm thick cantilever plate gives a critical load of about 13.6 kN, below the 15 kN needed at ultimate load. Thin plate therefore needs a buckling check of the whole part before any result is shown, or the tool will recommend parts that fold sideways.
4. **Joints must be stable.** Equilibrium alone allowed two strips in line that would buckle at their shared joint. A small sideways force at every used joint rules this out, and is included in the figures above.
5. **An independent check is feasible.** For the 20.2 EUR strip part, a plain search tree with 56 ends proves a gap of 5.3 % in 24 s.
6. **Size is the limit.** A 5 × 3 grid solves in seconds to minutes. A 5 × 5 grid (2,161 choices) still had a 40 % gap after 100 s. The first version needs stronger constraints or coarse-to-fine grids before it offers fine ones.

### Result with the implemented mode

`examples/plate_bracket.json` is the same bracket, now with the buckling check and the tool's own strength rule (yield at limit load, ultimate at 1.5 times that):

| | |
| --- | --- |
| Part | One 5 mm plate, 200 mm high on the left and 160 mm on the right |
| Labour and material | 6.4 min, 3.2 kg, 14.17 EUR |
| Buckling factor | 1.53, needed 1.5 |
| Cheaper parts tested | 1,358, of which 127 fail only by buckling |
| Time | 41 s to search, 24 s to check independently (one core) |

Buckling sets the size of this part: stress reaches only 127 of 235 MPa. The best welded part found for the same task takes 76 min and 4.3 kg, 92.72 EUR instead of 14.17 EUR. No welded part of the catalogue costs less than 55.20 EUR.

`examples/welded_frame.json` has to reach 900 mm with 10 mm offcuts of 700 × 300 mm, so no single piece fits. It carries 8 kN:

| | |
| --- | --- |
| Part | Six strips, 40 mm wide, 7 mm end welds |
| Labour and material | 72 min, 10.6 kg, 102.70 EUR |
| Gap within the catalogue | 1.7 % |
| Stress and buckling | 81 of 235 MPa; factor 1.82, needed 1.5 |
| Time | 2.4 s to search (one core) |

The stable-frame rule matters most for the bound. Without it as a constraint of its own, the search stops at its limit of 200 nodes with a gap of 250 %.

## Technical decisions

1. **Own setup kind.** A fabrication setup has `"mode": "fabrication"` and `schema_version` 2. Files without `mode` stay topology setups in version 1, unchanged.
2. **Shared parts.** Envelope, keep-out regions, supports, loads and materials use the same format and the same drawing tools in both modes.
3. **Own modules.** `gdt.fabrication` in the engine and a separate verifier in the checker. The checker still never imports the engine.
4. **Own certificate kind.** It carries `"kind": "fabrication"`, the catalogue, rates, pieces, joints, work steps and proof data.
5. **Whole-part buckling** uses a plate-bending model in both engine and checker. Layers are only stitched together, so they are not counted as one thick plate. The checker decides buckling in a different way from the engine: by the signs of the pivots, not by an eigenvalue.

## In the desktop app

The goal is chosen at the top of the setup: "Stiffest shape for a given mass" or "Cheapest part from my plate". Outline, regions, supports and loads stay when the goal changes, and each goal keeps its own fields. The plate library can be ticked and extended with own plates (material, thickness, price, sheet size). Rates that are still guesses are named in the setup and marked in the result. A run can be stopped early; the certificate then holds the best part so far and the gap proven by then. Sideways supports other than the default can only be set in the file.

- Setup: replaces material budget, minimum member size and mesh by stock, processes with rates, requirements and weighting.
- Result: the part with its pieces, a cutting list, the work steps with minutes, material and labour, the trade-off, and the gap with the words "within this catalogue".

## Build order

1. Stock, processes and time model with the work-step list. Structural steels in the library.
2. One-piece parts with strength and whole-part buckling. Usable from here on, from the command line.
3. Checker for one-piece parts.
4. Joined strips with own search tree, and their checker.
5. Trade-off between material and labour.
6. App integration.

## Acceptance

- For the bracket above, the tool returns a part from 5 mm plate, its cutting list and its work steps, and the checker confirms the claim.
- Small catalogues solved by trying every part give the same optimum. Tested for welded strips; the one-piece search tries every cheaper part anyway.
- Removing a process never returns a part that needs it.
- Every reported part passes strength and buckling when re-analysed on a finer mesh.
- Sheet stock of 5 mm never leads to a thickness that is not a multiple of 5 mm.

## Open questions

1. **Calibration:** how far are the typical values from measured times for a few real parts?

## Sources

Times and prices, all read on 2026-12-27:

- GYS cutting speeds for plasma and oxy-fuel: brochure at wulf-kfz.de
- Farkas, Jármai: Optimum design and cost of welded structures (2000), cutting and grinding, assembly and tacking: https://real.mtak.hu/84597/6/optimum_design_jarmai_2000.pdf
- The Fabricator, December 2009, benchmark times per operation: https://files.engineering.com/files/81494730-99c3-4bae-afb3-c3fa69bbaedf/Time_analysis_to_measure_shop_floor_efficiency_03.pdf
- Hourly rates: https://werkflow.de/metallbau-stundensatz, https://werkflow.de/schlosser-stundensatz, https://jobaushilfe.de/kosten/metallbau
- Plate prices: Jücker price list 08/2025 (stahlhandel-juecker.de), https://stahlshop.de, layer-grosshandel.de, traegerwerk.com

Method:

- Jármai, Farkas, Markó: Economy of a high power welding technology, IIW Doc. XV-1095-01 (2001), welding time formula: https://core.ac.uk/download/163098758.pdf
- Fairclough, Gilbert: Layout optimization of simplified trusses using mixed integer linear programming with runtime generation of constraints (2020): https://doi.org/10.1007/s00158-019-02449-7
- Cheung, Gleixner, Steffy: Verifying integer programming results (2017): https://arxiv.org/abs/1611.08832
