# Research notes: candidate molecule pool generation (8–9 November 2026)

The four research tracks behind [the report](../../reports/Candidate%20molecule%20pool%20generation.md) and the
[per-query formula enumeration design](../../../pipeline/docs/per-query-formula-enumeration.md):

| file | scope | scripts |
|---|---|---|
| `formula_generation.md` | mass decomposition, plausibility rules, formula priors, formula novelty | `scripts/formula/` |
| `enumeration_combinatorial.md` | exhaustive isomer enumeration, class templates, fragment assembly | `scripts/enumeration/` |
| `empirical_bounds.md` | the measured chemical bounds, computed on this repository's own populations | `scripts/bounds/`, outputs in `out/` |
| `competition_rules_budget.md` | the rules, host rulings, deadlines, notebook limits and compute arithmetic | `scripts/rules/` |

**Two tracks were planned and never ran**: deep generative models, and biosynthesis/reaction-rule generators
(MINE, Pickaxe, BioTransformer). Both were stopped by model safeguards. The report marks those gaps rather than
filling them, and nothing here covers them.

## Scripts and outputs

43 measurement scripts (296 KB) and the 27 output tables the notes cite (396 KB) are committed here, so every
"own measurement" in the notes and the report resolves to the code that produced it. The notes' 120 script and
output links were repointed from their original session-scratchpad paths to these copies.

| directory | contents |
|---|---|
| `scripts/bounds/` | 22 scripts: population building (`build_pops.py`, `common.py`), bound derivation (`derive_bounds.py`, `rules.py`), evaluation (`bounds_eval.py`, `tables.py`) and the question-specific measurements (`novelty.py`, `novelty_misses.py`, `formula_space.py`, `crowding.py`, `pathways.py`, the `inspect_*.py` spot checks) |
| `scripts/formula/` | 11 scripts for the formula-generation track, including its own `enum.c` mass decomposer and `fg_sets.py` / `fg_analyze.py` |
| `scripts/enumeration/` | 7 COCONUT and throughput measurements behind the enumeration track's "local" numbers |
| `scripts/rules/` | 3 one-off checks: metric-key equivalences, train's element census, spectrum encoding sizes |
| `out/` | the 27 CSV, JSON and Markdown tables the notes and report cite by name |

**Caveats on this code.** It was written by the research agents that produced these notes, for one-off measurement,
and it is committed as evidence rather than as maintained repository code. It is not imported by anything, has no
tests, and hard-codes absolute input paths and a session output directory, so it will not run unmodified. Its
derived intermediates (five Parquet files, one `.npy`, and the formula track's binary dumps — about 1.2 GB) were
**not** committed, so re-running it means regenerating those first. The one tool promoted into the repository
proper, with tests, is the formula enumerator at [`pipeline/formula/`](../../../pipeline/formula/README.md).

**Integrity.** The bounds scripts honour the project's exclusions: `common.py` and `check0.py` drop
`benchmark/frozen/final_slice_t1.txt` molecules before any statistic, and `build_pops.py` and `common.py` filter the
absent and temporal panels to their dev splits. One lapse is recorded in `formula_generation.md`: while inspecting
the absent cohort's columns, a single confirmation-split row was printed to a terminal. It entered no count.
