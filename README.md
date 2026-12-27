# Generative Design Tool

2D topology optimization for aerospace parts (titanium, aluminium, steel) with a **certified optimality gap**: every result comes with a proof of how far, at most, its stiffness is from the best possible shape, plus a standalone checker that re-verifies that proof. How the proof works: [`docs/adr/0001`](docs/adr/0001-shape-independent-optimality-proof.md).

Requirements and decisions: [`docs/requirements.md`](docs/requirements.md). Material data: [`data/materials.json`](data/materials.json).

## Install

Python 3.11 or newer.

```
pip install -e engine -e checker -e app
```

Leave out `-e app` if you only need the command line.

## Desktop app

```
gdt-app
```

Draw the part under **Setup**, press **Run optimization**, and judge it under **Result**. `gdt-app examples/bracket.json` opens a setup directly. Setups and results are the same files as on the command line. What the app does and why: [`docs/specs/desktop-app.md`](docs/specs/desktop-app.md).

## Command line

```
gdt examples/beam.json --out runs/beam
gdt-check runs/beam/certificate.json --materials data/materials.json
```

`gdt` validates the setup, optimizes, and writes to the output folder:

| File | Content |
| --- | --- |
| `certificate.json` | Setup, material, binary design, bounds, gap, numerics, stress check |
| `report.md` | Readable summary with the image, gap, target status and stress check |
| `design.png` | The design with preserved regions, keep-out regions, supports and loads |
| `design_grid.txt` | One line per element row (top row first), `1` = material |

`gdt-check` reads only the certificate (plus, optionally, the material library to verify the material values). It shares no code with the engine, and it exits with code 0 only if every claim is confirmed.

The certificate makes two claims. The main one holds against **every shape** in the envelope. It needs edge loads instead of point loads, and supports that have a length on the envelope's boundary; it is tightest with one roller in x and one in y, with all supports on one side, or with a long stretch free of supports (see `examples/beam.json` with 70 % material, `examples/bridge.json` with 50 % and `examples/beam_half.json` and `examples/clamped_half.json` with 50 %: gap below 5 %; the last two take several minutes, and the clamped one needs about 6 GB of memory. `examples/beam_half_12mm.json` keeps members of at least 12 mm at 4.7 %. `examples/beam_third.json` with 30 % reaches 4.96 % in about 25 minutes). With several load cases the gap is still about 9 % (`examples/clamped_two_loads.json`, `examples/bridge_two_loads.json`). The weaker one compares the design only with on/off patterns of its mesh and works for every setup (`examples/bracket.json`).

## Setup file

JSON, units mm / N / MPa. Origin bottom-left, y up. See [`examples/bracket.json`](examples/bracket.json).

| Field | Meaning |
| --- | --- |
| `envelope` | `width_mm`, `height_mm`, `thickness_mm` |
| `mesh` | `nx`, `ny` (elements must be square) |
| `material` | `{"id": "ti-6al-4v"}` from the library, optional `"allowable": {"product_form": "sheet", "basis": "B"}`; or `{"custom": {"name", "youngs_modulus_GPa", "poissons_ratio", "density_kg_m3", "yield_MPa"?, "ultimate_MPa"?}}` |
| `material_budget` | Maximum volume fraction (0, 1] |
| `min_member_size_mm` | Smallest width of members. It is kept if it spans at least 3 elements; the report states how much material is thinner |
| `preserved_regions` | Rectangles that must stay solid (connections) |
| `keep_out_regions` | Rectangles or circles that must stay empty |
| `supports` | Rectangles (zero width/height for lines or points); `fix`: `x`, `y` or `xy`. Nodes that touch only keep-out space are not supported; a support entirely inside keep-out regions is an error |
| `load_cases` | `name`, `weight`, `loads` (limit loads): `point` (`x_mm`, `y_mm`, `fx_N`, `fy_N`) or `edge` (`edge`, `from_mm`, `to_mm`, total `fx_N`, `fy_N`) |
| `settings` | Optional: `max_iterations` (per mesh; large problems start on coarser meshes), `tolerance`, `factor_of_safety` (1.5), `fitting_factor` (1.15) |

## Tests

```
pip install pytest pytest-qt mypy
pytest            # fast suite
pytest -m slow    # 200 x 100 performance benchmark
mypy
```
