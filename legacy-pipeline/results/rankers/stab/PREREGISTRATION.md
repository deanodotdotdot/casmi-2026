# en-stability: pre-registration (stage 1 and the stage-2 condition)

Written and committed on branch `lab/en-stability` (base `2b4bbd3`) before any energy of a pilot structure was computed
and before any reading of the energies. The common brief and the track brief are `build/lab/task.md`. The pilot's
molecule list and structures already exist (`rankers/stab/sample.py`); they use no energy. One candidate is read
once. The fallback runs only under its stated condition.

## Hypothesis

The user's hypothesis: among candidates of the same molecular formula, the true structure tends to be the more
thermodynamically stable one. A relative ground-state energy would then help the re-ranker choose between isomers.
The manager's prior is that the effect is weak or absent and that what it carries overlaps `poolstruct`. This record
measures the effect in either direction.

## The energy model: GFN2-xTB (xtb 6.7.1), single points on MMFF geometries unless optimisation is affordable

**Why GFN2-xTB.**

- **Comparable between isomers.** It gives a total electronic energy of the nuclei and electrons, so constitutional
  isomers of one formula and charge are directly comparable. Force-field energies (MMFF, UFF) compare only conformers.
- **Coverage.** It covers every element up to radon and any net charge or spin.
- **Determinism and cost.** It is deterministic with one thread. A single point on a drug-sized molecule takes well
  under a second.
- **Provenance.** It is open source (LGPL-3.0-or-later, OSI-approved, no commercial restriction): a static binary
  with a provider checksum and a published parameter file. There is no training-data question. Provenance and
  eligibility are in `provenance.json`.

**The alternative and the fallback.** Machine-learned potentials trained on DFT, such as AIMNet2 (ωB97M-D3 level),
would likely give better isomerisation energies than GFN2. They bring a training-data and model-file eligibility
check, AIMNet2 needs TorchScript files, and ANI-2x lacks P, Br, I and charged species.

- **Fallback:** AIMNet2 (MIT licence; elements H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I; charges), used only if
  its training data is verified public at the time of use. Otherwise ANI-2x (MIT; data public; H, C, N, O, F, S, Cl;
  neutral species only).
- **Fallback condition:** xtb cannot be installed or run, or it gives no energy for more than 20 % of the pilot's
  structures.

**The structure scored** (`predict/scorers/stab.py`, `structure`). Each candidate's SMILES is used with:

- **Tautomer:** canonicalised by RDKit's `TautomerEnumerator` with default settings. This is the canonicaliser the
  metric key uses (`benchmark/scorer.py`). It removes tautomer-convention differences between the pool's sources, and
  it is the same for every candidate.
- **Stereochemistry:** as the SMILES gives it, or what the canonicaliser keeps of it. Unspecified centres take what
  the seeded embedding gives them.

NaN (with its status) is given for:

- a SMILES RDKit cannot parse (`parse`);
- more than one fragment (`fragments`; a salt's gas-phase energy is meaningless);
- an element beyond radon or a dummy atom (`element`);
- more than 100 heavy atoms (`size`);
- no embedding (`embed`);
- no GFN2 energy on any conformer (`xtb`: an SCC failure, a crash, a timeout, or a changed connectivity after an
  optimisation).

**Conformers and geometry.**

- 10 ETKDGv3 embeddings (seed 61453, one thread, one retry with random coordinates), each optimised with MMFF94
  (UFF when MMFF lacks parameters).
- **`sp`:** GFN2-xTB single points (gas phase, `--gfn 2 --chrg q --uhf u`) on the 3 lowest force-field conformers;
  the energy is the lowest.
- **`opt`:** a GFN2-xTB optimisation (`--opt normal`) of the lowest force-field conformer.
- The energy is in kcal/mol (1 Eh = 627.5094740631 kcal/mol). It is electronic only, with no zero-point, thermal or
  entropy terms and no solvent.

**The cost rule** (`rankers/stab/pilot.py geometry`, before any pilot energy):

- On the geometry check's 50 structures (5 tier-2 molecules outside the pilot, each the first 10 members of its
  largest formula group among S4's first 100 at 300 to 600 Da; answers not read), measure the seconds per structure
  of `sp` and `opt` with 4 workers of one thread each.
- **`opt` is used** if the pilot's 4,222 distinct structures would take at most 3,600 s of wall time with it on the 4
  CPUs; otherwise `sp`.
- The same record gives how much the choice moves the within-group order: the Spearman correlation of `sp` against
  `opt` energies in each group, the share of discordant pairs, whether the most stable member is the same, and the
  mean absolute difference of relative energies.
- The RDKit step alone already costs 0.51 s per structure on one core (`rdkit_cost.json`), so `opt` would need about
  3 s per structure. `sp` is the expected outcome of the rule.

## The columns (`predict/scorers/stab.py`)

**Scope.** Every candidate among S4's first 100 keys (`Context.extra["stab_top_positions"]`, default 100, as GLACIER
is restricted in the champion) belongs to a group: the candidates with the same formula label among those 100. The
label is RDKit's `CalcMolFormula`: every element with its hydrogens, and the net charge as a trailing +/−. Groups of
one, and candidates outside the scope, give NaN in every column.

The columns, over the group's members with a finite energy E (they need at least two such members, else NaN):

| column | definition |
|---|---|
| `stab_rel` | E − min E over the group, in kcal/mol (≥ 0). **Primary column; lower = more stable.** |
| `stab_rank` | 1 + the number of members with a strictly lower E (1 = most stable). |
| `stab_z` | (E − mean) / standard deviation over the group (ddof 0). NaN when the deviation is 0. |
| `stab_gap` | E − the lowest E among the other members, in kcal/mol. Negative only for the most stable member. |
| `stab_group_n` | The group's size, failures included. NaN for a singleton. |

## The molecules (`rankers/stab/sample.py`, `sample.json`, `pilot_molecules.txt`)

The pool is tier 2, class 2 (`build/merge/rerank_t2.parquet`, S4's first 100).

- **Eligible:** the answer is among the 100, and at least one non-answer candidate there has the answer's formula
  label. That is 3,017 of 3,038 molecules.
- **Draw:** seed 0 draws 400 from the sorted eligible ids (`pilot_molecules.txt`, md5
  `cb146470a5979b3e6a30601be71f96a1`).
- **Structures per molecule:**
  - every answer row with the answer's label (387 molecules have one, 9 have two, 4 have three);
  - the first 10 rivals in S4's order.
- **The cap's effect is large.** The answer's group holds on average 72.6 rivals among the 100. The cap truncates
  376 of the 400 groups and drops 25,157 rival rows.
- **Size:** 4,290 structures, 4,222 distinct SMILES.

The energies are computed from the SMILES alone (`pilot.py energies` never reads `is_answer`). The relative columns
are computed within each molecule's capped group.

## The readings (`rankers/stab/pilot.py read` → `stage1.json`)

**Primary.**

- **Measure:** `auc_within` of the primary column, read as lower `stab_rel` = better. That is
  `rankers/frag2/explore.py`'s `auc_within` on −`stab_rel`, with the formula label as the group: per molecule, the
  chance that the answer beats a random same-formula rival; ties count half. NaN against a value counts as the worse,
  and NaN against NaN counts half, as `explore.py` defines it. With several answer rows, the most stable one is used.
- **Interval:** 95 % percentile interval from 2,000 bootstrap resamples of the molecules (seed 0).

**The gate.** It passes if the interval excludes 0.5 **and** the point estimate is ≥ 0.55 or ≤ 0.45. Either
direction counts (the trees can use either), and the direction is reported. Otherwise the result is a null.

**Reported beside the primary, without a gate:**

- **Complete pairs:** the same AUC over pairs in which both energies exist.
- **Splits** of the primary:
  - by the capped group size (1 rival, 2–5, 6–9, 10 = the cap);
  - by the answer's exact mass (below / at or above 348 Da);
  - by whether the answer's key is a COCONUT molecule (`in_coconut` in the pool). 396 of the 400 are, so this split
    cannot inform.
- **Chemistry:** the complete-pair AUC over pairs whose aromatic ring count (`poolstruct_arom_rings`) differs, and
  over pairs whose count is the same.
- **Distributions:**
  - the answer's and the rivals' `stab_rel`, with quantiles;
  - the answer's `stab_gap`;
  - the answer's `stab_rank`;
  - the share of molecules whose answer is the most stable, against the chance expectation, the mean of
    1 / (members with an energy).
- **Same information?** The mean within-group Spearman correlation of E with `poolstruct_np` (NP-likeness) and with
  `poolstruct_sa` (SA score), from `build/rankers/poolstruct/scores_t2_top300.parquet` (class 2). Also the
  `auc_within` of those two columns on the same groups.
- **Failures and cost:** the NaN share overall, for answers and for rivals, by status, and the seconds per structure.

## Stage 2: the condition, decided now

Stage 2 runs only if the gate passes **and** the full tables fit the budget on these 4 CPUs. The tables would be:

- tier 2's plain and regrouped tables and tier 1's top-300 tables;
- for each, the multi-member formula groups among S4's first 100.

**They cannot fit.** The tables hold 456,908 distinct candidate keys in multi-member groups (`scope.json`; about 96
of each molecule's first 100). The RDKit step alone costs 0.51 s per structure (`rdkit_cost.json`). That is at least
about 456,908 × 0.51 / 4 ≈ 58,000 s ≈ 16 h of wall time before any GFN2 time, against the round's 4 hours.

**So stage 2 will not run in this round, whatever the gate says.** As the brief says, the record will give the
projection, and the manager can decide on the compute.

**The Kaggle projection** follows the same arithmetic. About 96 structures per molecule × 0.51 s ≈ 49 CPU-s per
molecule for the RDKit step alone. The budget for the whole scorer is 2,500 s × 4 CPUs / 400 molecules = 25 CPU-s per
molecule.

If a later round gives stage 2 the compute, its rule is the brief's, fixed here. **Worth a follow-up** means the
expected board delta at a tier-B share of 0.2 (`rankers/realistic.py`) is positive, with its interval's lower limit
at or above 0, in the paired `lab evaluate --suite dev-v2-top300` comparison of the champion's recipe with and without
the five `stab_` columns (GLACIER-clean tier-2 training, GLACIER-clean dev read).

## Amendment 1 (6 November 2026): a wall-clock limit on the RDKit step

This amendment was written before any pilot energy existed and before any reading. Nothing below used an energy or a
label.

**What happened.** The manager's first `pilot.py energies` run stalled. After the first 200 of its first 400
structures there was no progress for 9 minutes. Seven workers were idle, and the eighth was at 93 % CPU inside Python
with no xtb process. The manager stopped the run, and nothing was saved. The RDKit step had no time limit of its own;
xtb calls already had theirs (300 s for a single point, 1,800 s for an optimisation).

**What it was.** `pilot.py scan` ran the RDKit step alone on all 4,222 pilot structures: no xtb, 8 workers, and a
probe limit of 300 s each (`rdkit_scan.json`, `build/rankers/stab/rdkit_scan.parquet`). It read only the SMILES.

- **The stalled structure** was sorted index 271, inside the first chunk:
  `C1CCC(C1)CCCNC(=O)CCOCCOCCOCCOCCN(C(=O)OC2CCC/C=C/CC2)N`, a trans-cyclooctene.
  - Tautomer canonicalisation takes 0.01 s.
  - The ETKDG pass finds no conformer in 39.5 s (10 requested) and 4.7 s (1 requested).
  - The random-coordinate retry finds none in 90.7 s for a single conformer. At that rate, ten would take about 15
    minutes before the "embed" failure.
- **Five more structures** were still in their RDKit step at 300 s (sorted indices 607, 1717, 2935, 3610 and 3611).
- **Two structures** ended as "embed" failures after 160 s and 290 s.
- **The slowest structures that do embed** took 108 s and 91 s: two morphinans with 23 heavy atoms each. The next
  slowest took 24 s.
- **The rest:** of the 4,216 that finished, the median is 0.48 s and the 90th percentile 2.7 s.

**The change.**

- **The limit.** `predict/scorers/stab.py` gives each structure's RDKit step (tautomer, embeddings with their retry,
  force field) **300 s of wall time**, `RDKIT_LIMIT`.
  - Past the limit, the structure's energy is NaN with status `rdkit-timeout`.
  - A structure whose process dies without a record is NaN with status `crash`.
  - Each structure runs in a forked child process that the parent kills at the limit. xtb keeps its own limits.
- **Saving.** `pilot.py energies` now saves finished structures as they arrive (every 50, or every 60 s), so one slow
  structure cannot hold a chunk.
- **Unchanged:** the energy model, the geometry, the conformers, the columns, the molecules, the readings and the
  gate.

A timeout is a failure like the others. It is NaN, and in the primary measure a NaN against a value counts as the
worse, as before. The `failures` readings list `rdkit-timeout` among the statuses.

**Why 300 s.**

- The limit was first set at 120 s, before the scan: more than 100 times the slowest structure measured in
  `rdkit_cost.json` (0.88 s).
- The scan then showed a structure that embeds in 108 s. That is too close to 120 s for a wall-clock limit to give the
  same NaNs on a busier machine.
- 300 s, the scan's probe, keeps a margin of about 2.8 times over it. It also bounds a stuck structure to 5 minutes of
  one worker.
- On this machine, both values give NaN to the same 8 structures: the 6 timeouts and the 2 embedding failures. The
  290 s failure may end either as "embed" or as `rdkit-timeout`, which is NaN either way.
- The scan's record still shows the first value: its `scorer_rdkit_limit_s` (120) and
  `finished_between_limit_and_probe` (2) refer to 120 s.

**Limits of the measure.** A wall-clock limit depends on the machine and its load, and only a structure near the limit
could change. The scan's timings are on 8 workers, the energies run's load.

**The cache signature** records the limit (`…|taut-canon|rdkit-limit300s`), so energies computed under another limit
are not mixed with these.
