Prototypes behind the research log (`docs/research/log.md`). Quick experiments, not tested or
type-checked. Run them from the repository root with `PYTHONPATH=research:engine/src`.

| File | Purpose |
| --- | --- |
| `exp4.py`, `exp5.py` | Fast SIMP with different continuation schedules |
| `exp3h.py`, `c3h.py` | Best micro-structured part; `c3h.py` avoids checkerboards and is the one to trust |
| `dehom.py` | Starting designs from the micro-structured optimum |
| `clamp.py`, `c5.py` | Faded translation for clamped supports and search over its profile |
| `dec.py` | Splits the gap into the shares of design, mesh and bound |
| `mr.py`, `beam_common.py` | Coarse-to-fine optimization with different schedules |
| `fade_search.py` | Best parameters of the faded translation |
| `restart_variants.py` | Member sizes and schedules on the finer meshes |
| `ordering.py` | Fill-in of two matrix orderings |
| `two_ended_fade.py`, `two_ended_search.py` | Translation between supports, and its best parameters |
| `section_force_box.py`, `section_force_split.py` | Case split over the unknown section force |
| `gap_shares.py` | Shares of the gap for three kinds of supports |
| `many_starts.py`, `laminate_starts.py` | Many uniform starts, and starts from the micro-structured part |
| `bar_spacings.py` | Bar spacings judged by the certified upper bound |
| `bound_loss_map.py`, `bound_loss_map_clamped.py` | Where the lower bound loses accuracy |
| `densities_at_points.py`, `inner_solver.py`, `profile_search.py` | Solving the relaxation, and the translation's profile |
| `polish_by_upper_bound.py` | Improving a design by the certified upper bound |
| `stress_field_refinement.py`, `lower_bound_refinement.py`, `refinement_settings.py` | Proof fields on finer meshes |
| `member_sizes.py`, `finish_schedules.py` | Gap and true member widths for minimum sizes; ways to finish a design |
| `pic.py` | Pictures of designs |
| `strip_parts.py`, `sheet_parts.py` | Fabrication mode: cheapest part from 5 mm plate, welded from strips or cut in one piece |
| `known_force.py` | Lower bound for given section forces, the prototype of ADR 0008 |
| `panel_spacings.py` | Bar spacings and first meshes for the clamped panel with 30 % |
