# Spec: desktop app

Status: approved and built (first version) · 2026-12-27 · Follows the phase 1 spec (issue #1)

## Problem

The engine and the checker work, but only from the command line. A design engineer has to write coordinates into a JSON file by hand, sees the part only after the run, and has to open several files to judge the result.

## Solution

A Windows desktop app (PySide6) in which the engineer draws the setup, runs the optimization, watches the design evolve, and sees the part with its proven gap. A reviewer can open any certificate in the same app and re-check it with the standalone checker.

The app adds no mathematics of its own. Every number it shows comes from the engine's certificate or the checker's report.

## Scope

| In the first version | Later |
| --- | --- |
| Draw and edit a setup, with undo | STL and STEP export (FR-26) |
| Open and save the existing setup format | Machine learning (FR-12 to FR-17) |
| Live validation | Comparing several runs side by side |
| Run, stop early, cancel | Queue of runs |
| Result, stress check, certificate, checker | Installer (`.exe`); the first version starts from Python |

This covers the user stories A1 to A9, B1 to B4, D1 to D4, D7, D8, E1 and E3 of `docs/requirements.md` as far as they concern the interface.

## The window

One window with three modes along the top: **Setup**, **Run**, **Result**. The drawing of the part stays in the centre in all three.

### Setup

- **Canvas (centre):** the envelope to scale with a mm grid, zoom and pan. Preserved regions, keep-out regions, supports and loads use the colours of `design.png`.
- **Tools (left):** select, preserved rectangle, keep-out rectangle, keep-out circle, support, edge load, point load. Shapes are drawn with the mouse, can be moved and resized, and snap to the mesh.
- **Properties (right):** exact values in mm and N for the selected item. Without a selection: envelope, thickness, material, material budget, minimum member size, element size, load cases and their weights.
- **Element size instead of nx and ny.** The user enters one length. The app derives nx and ny, and suggests the nearest valid sizes if the elements would not be square.
- **Materials:** the library with density, E and strengths, and a form for a custom material. The MIL-HDBK-5J warning is shown next to the strengths.
- **Problems (bottom):** the engine's validation messages, updated after each edit. Clicking a message selects the item it names. Run is disabled while there are problems.
- **Proof hint:** the setup page says before the run whether the proof against every shape can apply, and if not, why. Point loads rule it out, so the edge load is the default load tool.

### Run

- Shows the current design, the compliance over the iterations, the mesh level, the phase (optimizing, proving, stress check) and the elapsed time.
- No percentage or remaining time: the number of iterations is not known in advance.
- **Stop and certify** ends the optimization and certifies the best design so far. The proof still has to run, and the app says so.
- **Cancel** ends the run at once and keeps nothing.
- The setup is locked during a run. One run at a time.

### Result

- **Headline:** the gap against every shape and whether it meets 5 %. If that proof does not apply, the app shows the reason, then the gap on the mesh, clearly labelled as the weaker claim. The two are never mixed up.
- Mass, compliance, lower bound, volume fraction and iterations.
- **Stress check** in a separate panel labelled "not part of the certificate", with the margins of safety for each load case. Negative margins are marked with text as well as colour.
- **Check independently** runs the checker and lists every check with pass or fail. Until it has run, the result says "not yet independently checked".
- **Save results** writes the same files as the command line. **Open certificate** shows a certificate from someone else, with its setup.
- Editing the setup after a run marks the result as outdated.

### Second goal: cheapest part from plate

Added on 2026-12-27, see [`fabrication-mode.md`](fabrication-mode.md#in-the-desktop-app). Its gap compares the part with a catalogue of parts. The app says "in the catalogue" wherever it shows that number and never uses the headline of the proof against every shape.

## Technical decisions

1. **New package `app/`** next to `engine/` and `checker/`, started with `gdt-app`. It depends on PySide6, the engine and the checker. Neither of them may depend on it, and the checker still never imports the engine.
2. **The engine and the checker each run in their own process.** Runs take from seconds to 26 minutes and up to about 6 GB. A separate process keeps the window responsive, makes Cancel reliable on Windows and returns the memory afterwards. It also keeps an engine crash from taking the app down.
3. **Setup format unchanged.** The app reads and writes schema version 1, and version 2 for parts from plate, so files work in both directions with the command line. A file with unknown fields is rejected with the engine's message, never silently changed.
4. **Validation stays in the engine.** The app calls it and holds no copy of the rules.
5. **Autosave:** the current setup is saved in the user's app data folder and offered again after a crash.
6. **Language:** English in the first version, with all texts translatable.

### Changes needed in the engine

| Change | Why |
| --- | --- |
| `validate(setup)` returning the problems and whether the shape proof can apply | Today validation runs only as part of `optimize()` |
| Each problem carries the path of its item, such as `supports[1]` | Clicking a message has to select the item |
| Progress events with phase, mesh level and, a few times per second at most, the density field | Today's callback gives four numbers and no design, and is silent during the proof |
| A stop request that works from another process | Today it relies on Ctrl+C |

The command line and the certificate format stay as they are.

Left for the installer: the material library is found through the repository, so the app has to be installed with `pip install -e` for now.

### Measured on two cloud cores

| Example | Optimization | Proof and checks afterwards |
| --- | --- | --- |
| `beam.json` | 64 s | 22 s |
| `beam.json`, stopped after 30 iterations | 5 s | 20 s, gap 61 % |
| `bracket.json` | 10 s | 1 s, proof against every shape not applicable |

This is why the proof needs its own phase in the display, and why Stop cannot be instant.

## Tests

- **Seam 1, app model:** the setup editor without a window. Edits, undo and redo, and loading and saving every file in `examples/` without changing its meaning.
- **Seam 2, run process:** start, progress, stop and cancel on a small part. A stopped run still gives a certificate the checker accepts. A cancelled run leaves no process and no files.
- **Window:** a few `pytest-qt` tests without a display: draw a part, run it, check it, save it. The saved certificate has to match the command line's apart from the timestamp.
- **Honesty:** a certificate without the shape proof never shows a gap under that headline, and a tampered certificate shows a failed check.

## Build order

1. Engine changes: `validate()`, progress events, stop request.
2. App that opens a setup, runs it and shows the result, with no editing yet. Usable from here on.
3. Drawing and editing the setup.
4. Checker, opening foreign certificates, stress check panel.
5. Autosave, material form, finishing.

## Acceptance

- Someone who has never seen the setup format builds the bracket from `examples/bracket.json` from an empty window and gets a certified result without touching a file.
- The window reacts within 100 ms during a run on 1280 × 640 elements.
- For the same setup, app and command line give the same design and the same bounds.

## Decision: no STL in the first version

The requirements list STL export as "should". It is left out because smoothing moves the boundary, so the certificate would no longer describe the exported part exactly. That needs its own decision.
