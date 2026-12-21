# Wave 15 MA-0D: measured parents for seed-derived Reach candidates

This experiment tests whether measured parent evidence improves the existing
`w14_full` ranking stack. Both fixed arms are **DROP**: Enveda+TIMS Joint MRR
falls and the incremental board confidence intervals cross zero. It uses local
CPUs only (0.0 CU). Both production options remain default OFF. Ranking readings,
complete DD exports and the exhaustive all-adduct audit are
finished. **MA1B_COVERAGE_GATE: FAIL** also holds when all reference adducts are
counted. All verification is complete; fresh Fable/Astra reviews are pending.

The initial Condition-B audit reproduces the reported missing parent counts.
Enveda natural products has 4,073/5,030 blank parent keys in `noref_v3`, including
52/141 answer rows; 31/141 answers have zero parent modified cosine. Its live
pool has 2,412/4,268 blank keys, including 42/135 answers; 22/135 answers have zero
parent modified cosine. Public natural products `v3` has 20,691/25,368 blank keys,
including 236/544 answers; 144/544 answers have zero parent modified cosine.
See `initial_inventory.json` and the script that produces it.

## Locked design, before the nested ranking reading

The three arms are fixed: Arm 0 is `w14_full`, Arm 1 adds same-adduct measured
parent grounding, and Arm 2 adds cross-adduct parent access. Both treatments use
the existing v3 Specialist feature schema. Novel W13-C1 scoring is the separate
MA-0C experiment and is absent here. There is no weight or threshold search.
The scored base retains stdR=1.0, zero prior shrinkage, frozen database and
literature priors, nonnegative evidence weights and `strip_stereo=False`.

The baseline and treatment use the same five cluster folds. Each outer test fold
is absent from every upstream fit. The outer allocator receives inner-four-fold
OOF Specialist probabilities from the other four folds. The allocator receives
zero `p_shipped`; it caps novel insertions at three and protects promoted library
hits. Truth-absent queries stay in all denominators. Intervals use 10,000 paired
bootstrap draws. Board intervals resample structural clusters; dev04 intervals
resample paired molecules and do not account for correlation within a cluster.
These are development estimates, not public-board forecasts. Queries with empty
candidate pools receive reciprocal rank zero in both A/B denominators.

The primary shipping gates are positive lower confidence bounds for incremental
`dev_2_3 m6_sub1_calibrated` and Enveda+TIMS joint MRR, non-degrading `H_top1`, and
zero unrounded Condition-A Enveda/TIMS regressions. Results must report both
incremental differences against `w14_full` and cumulative differences against
the historical scored `0.492` pipeline. A cumulative gain cannot substitute for
an incremental gain.

For the deferred MA-1B model, measured-parent coverage must reach 65% across all
required dataset/pool slices. The denominator is every pool row, including decoys.
A blank parent key and zero cosine are distinct from measured-spectrum absence.
The tables below describe the implemented matching scope: singly charged monomer
query views and supported parent carrier transformations. This scope **FAILS**:
TIMS Bench `noref_v3` reaches only 241/426 (56.57%)
after cross-adduct retrieval, although all 12 answer rows have measured parents.
The separate all-adduct availability audit also checks dimers and multiple
charges. Its physical availability counts do not claim DD support or ranking lift.

| Condition-B pool | Before | Same adduct | Cross adduct | All rows |
|---|---:|---:|---:|---:|
| Enveda live | 1,694 | 3,357 | 3,422 | 4,268 |
| Enveda v3 | 866 | 3,387 | 3,466 | 5,030 |
| TIMS Bench live | 102 | 217 | 220 | 330 |
| TIMS Bench v3 | 51 | 237 | 241 | 426 |
| Public NP live | 7,543 | 16,303 | 16,652 | 20,641 |
| Public NP v3 | 4,146 | 17,676 | 18,154 | 25,368 |
| dev_2_3 live | 5,276 | 13,634 | 13,915 | 23,491 |
| dev_2_3 v3 | 2,664 | 15,865 | 16,269 | 34,074 |

Live `noref` and `twins` Condition-B pools have identical counts. Full pool-wide
and answer-row counts are in `coverage_dev04.json` and `coverage_dev_2_3.json`.

| Condition-B pool | Answer parents before / same / cross | All answer rows | Cross-only pool rows / answers |
|---|---:|---:|---:|
| Enveda live | 93 / 134 / 134 | 135 | 65 / 0 |
| Enveda v3 | 89 / 139 / 139 | 141 | 79 / 0 |
| TIMS Bench live | 8 / 13 / 13 | 13 | 3 / 0 |
| TIMS Bench v3 | 8 / 12 / 12 | 12 | 4 / 0 |
| Public NP live | 325 / 521 / 523 | 531 | 349 / 2 |
| Public NP v3 | 300 / 532 / 534 | 544 | 478 / 2 |
| dev_2_3 live | 206 / 426 / 429 | 467 | 281 / 3 |
| dev_2_3 v3 | 193 / 460 / 464 | 515 | 404 / 4 |

Cross-only counts mean no same-adduct measured parent was available, but a
permitted parent under another adduct or polarity was available. The optional
`opposite_polarity_only_*` counters in the coverage JSONs describe the selected
parent's polarity being absent from the query views, among cross-only rows.
They do not prove that every possible alternative parent has opposite polarity.
The mandatory gate concerns all raw Condition-B rows, including decoys, across
`noref_live`, `twins_live` and `noref_v3`; coordinator post #133 confirms this scope.

<!-- ALL_ADDUCT_AVAILABILITY -->
## Exhaustive all-adduct measured availability

**MA1B_COVERAGE_GATE: FAIL** across all required pools.
This audit includes all reference adducts, including dimers and multiple charges.
Those additional forms were not scored in the fixed matching arms. Each cell
gives the all-row count followed by the answer-row count in parentheses.

| Condition-B pool | Before | Same adduct | Any adduct | Total rows | Cross-only | Additional unscored availability |
|---|---:|---:|---:|---:|---:|---:|
| Enveda live | 1694 (93) | 3357 (134) | 3422 (134) | 4268 (135) | 65 (0) | 0 (0) |
| Enveda v3 | 866 (89) | 3387 (139) | 3466 (139) | 5030 (141) | 79 (0) | 0 (0) |
| TIMS Bench live | 102 (8) | 217 (13) | 220 (13) | 330 (13) | 3 (0) | 0 (0) |
| TIMS Bench v3 | 51 (8) | 237 (12) | 241 (12) | 426 (12) | 4 (0) | 0 (0) |
| Public NP live | 7543 (325) | 16303 (521) | 16653 (523) | 20641 (531) | 350 (2) | 1 (0) |
| Public NP v3 | 4146 (300) | 17676 (532) | 18156 (534) | 25368 (544) | 480 (2) | 2 (0) |
| dev_2_3 live | 5276 (206) | 13634 (426) | 13921 (429) | 23491 (467) | 287 (3) | 6 (0) |
| dev_2_3 v3 | 2664 (193) | 15865 (460) | 16277 (464) | 34074 (515) | 412 (4) | 8 (0) |

Live noref/twins counts are identical. Full per-dataset dev_2_3 counts and
exact fractions are in `all_adduct_availability.json`. The implemented
matching scope is reported separately above; availability does not establish DD lift.
<!-- END_ALL_ADDUCT_AVAILABILITY -->

## Implementation and evidence contract

Old caches do not retain exact generating-seed keys. The recovery therefore uses
the nearest permitted measured structural analogue (Morgan-2048 Tanimoto >=0.50)
and labels that origin honestly. Seed rank alone never establishes seed identity.
New regio generation preserves every exact generating-seed key, including merged
paired-swap routes. Existing parent
identities and exact seed identities take precedence over structural fallback.

Parent lookup uses the measured reference library plus permitted MetaSci and T27
overlays. E180 keys, accepted query answer keys and condition exclusions are
removed. A candidate cannot supply its own measured spectrum. Up to 25 visible,
nonempty spectra per parent/adduct are compared, matching the existing parent
shift stage's bounded search. Cross-adduct comparisons distinguish the precursor
shift from possible fragment carriers. Dehydrated precursors retain protonated
or deprotonated fragment carriers; ammonia, alkali and anion adducts also test
explicit carrier-exchange hypotheses. This is tested separately from same-adduct
evidence.

Every enabled row records `parent_exclusion_hash`, `selected_parent_key`,
`selected_parent_adduct`, and the selected measured spectrum index. DD features
are cleared when grounding changes and are recomputed from that exact measured
spectrum. Condition filtering fails closed if a stale row cannot be recomputed.
Generating-parent/seed provenance remains separate from the selected evidence,
so added evidence cannot bypass Tier 3B generation exclusions. New rows with
explicit seed identities are removed if any recorded generating seed is excluded,
even when another measured evidence parent remains permitted. Reusable measured
cosines still require the selected key to pass each condition's exclusions; the
provenance hash remains specific to that condition.

`deep_reach_seed_parent_grounding` and `deep_reach_cross_adduct_parent` default to
false. The latter requires the former; grounding requires deep Reach, the shift
Specialist and E180 exclusion. `stage.py` is unchanged at 896 lines; `config.py`
is 988 lines. Notebook defaults match the option registry.

Both full feature exports are complete: 378,187 same-adduct rows and 378,378
cross-adduct rows. Their path, size and SHA-256 are in the parent-feature records.
The full artifact manifest records 793 files (596,103,126 bytes), including fitted
models, ranked lists, simulations, cache snapshots and completed execution logs.
`audit_simulation_outputs.json` inventories 117,664 experiment-owned simulation
entries. Four outputs are empty: two structures in both polarities. They supply
zero DD evidence wherever reused. The original exceptions were not logged, so
the audit does not infer a cause. Measured-parent availability is counted separately.

## Evaluation locks and manifest migration

The corrected read guard pushes validated fold-0..4 query IDs into path and named
file-handle reads, including pandas' local file handles. Cube base and channel
tables use dataset-specific dev-ID predicates. It records read row counts and
observed non-development row indicators. The old board manifest lacks split columns;
coordinator board post #14 explicitly sanctions its deterministic in-memory split
migration followed immediately by `filter_manifest_by_split(..., "dev_2_3")`.
Only that selected split is scored. `file_handle_guard_verification.json` records
13 corrected catalog/bootstrap/spectra reads, 3,370 development molecules, and zero
observed non-development row indicators.
Run `.venv/bin/python -I pipeline/results/w15_ma0d_seed_parent/verify_runtime.py --resume`
to reproduce that receipt and a real 25-row cached-pool resume check. The saved
DD values match exactly, and resuming the pool loads zero simulation models.

**Historical guard gap:** the original wrapper guarded string paths but passed
file handles through unchanged. pandas therefore loaded full population and
answer tables in the historical T35 universe loader before it selected the dev04
IDs. These tables contain external-check rows, so this session cannot claim zero
external-check reads. The exact extra row count was not measured by that wrapper.
The completed infrastructure smoke has been marked as historical with an invalid
original read receipt. No treatment ranking result had been read when the active
run was stopped. See `historical_guard_gap.json`. The coverage audits used direct
Arrow reads with explicit ID/fold predicates. Saved episode/feature caches are
checked against development IDs and cluster/exclusion/spectrum provenance before
the corrected evaluation reuses them. No CASMI path or sealed evaluation metric
was read.

## Reproduction

Run the inventory and grounding audit with `.venv/bin/python -I`, under
`nice -n 10`, and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
`audit_parent_coverage.py --scope dev04` and `--scope dev_2_3` reproduce the missing
parent inventory. `run_grounding_audit.py --scope dev04 --workers 4` covers Enveda,
TIMS Bench and Public NP. For `--scope dev_2_3`, also pass
`--datasets enveda_natural_products timsbench_plant_standards gnps_timstof_stress`;
these are the datasets represented in the permitted primary board pool.
`collect_coverage.py` reproduces the committed counts and aggregate coverage gate
from those experiment-owned outputs and checks existing pool readings exactly.

`run_fixed_arms.py --resume` runs the two fixed treatments sequentially in fresh
interpreters; it applies the thread and niceness limits itself. A completed arm
is reused only after its report and feature SHA check. The controller finishes
with `combine_arms.py`, which asserts exact common-baseline reproduction and
computes Arm 2 minus Arm 1 paired intervals. After both exports finish, run
`audit_all_adduct_availability.py --workers 4`, then rerun the combiner to include
the exhaustive availability gate. Next run `audit_parent_identity.py`,
`audit_simulation_outputs.py`, `collect_artifacts.py`
and `render_metrics.py`, each with the isolated interpreter. The identity audit
uses one CPU under `nice -n 10`. `artifact_manifest.json` records private output
paths, sizes and SHA-256 values for read-only review; nothing is installed in main.

## Validation

Focused repo/MA-0D tests pass: 46 passed, exit 0, 4.01 s. The final serial fast
suite passes: 1,466 passed, 16 skipped, exit 0, 517.48 s, with no outer niceness
wrapper. Final branch preflight with invariance passes at `ee1f25d5`, exit 0.
The saved `preflight_final.json` checks current source; the historical read gap
remains disclosed above. Earlier parallel runs had only an existing wall-time failure:
the MetaSci overlay took 9.13 s and 7.92 s under contention (limit 5 s). Its
isolated rerun passed in a 1.91 s test run.

One evaluator smoke run exceeded the RAM budget after an exclusion set was
copied into every episode. It was terminated immediately at about 37 GB RSS.
Episode records now store only condition-specific exclusions. The fixed E180
set remains enforced by the grounder. The corrected smoke held about 2 GB RSS;
the original full driver enforced an 18 GiB RSS stop. Coordinator post #98 later
authorized 12 CPU threads and about 24 GB RSS after the other heavy workers
finished. The fixed 64-molecule benchmark took 1.3697 s at 12 threads versus
2.6644 s at six; the restarted controller uses 12 threads and a 24 GiB stop.

The complete `audit_parent_identity.py` check resolves query and selected-parent
plain, normalized and competition identity aliases. It covers both full feature
caches, the original coverage exports and the exhaustive all-adduct availability
outputs: 34,784 query-parent pairs and 13,479 selected identities. It finds zero
query identity overlaps, zero E180 alias overlaps, zero identity failures and zero
tautomer failures. Both `final_caches_complete` and `all_adduct_audit_complete` are
true. All five guarded reads are development-only.

<!-- GENERATED_METRICS -->
## Saved nested readings

Generated by `render_metrics.py` from the saved reports. Values below use
the JSON float representation. Each interval uses 10,000 paired draws.

Incremental readings compare each treatment with the common nested `w14_full`.
Cumulative readings compare with the historical scored `0.492` pipeline;
its baseline values come from rescoring the same development queries.
These development readings are not forecasts of a public-board score.

| Arm | Comparison | Board preset | ΔMRR [95% CI] |
|---|---|---|---|
| same | incremental vs w14_full | default | -0.00013918279271895475 [-0.0025308205412946016, 0.003063548111396519] |
| same | incremental vs w14_full | m6_joint | -0.00038140424719191354 [-0.0025159221082890057, 0.0024307733442030135] |
| same | incremental vs w14_full | m6_sub1_calibrated | -0.00032495413532461395 [-0.002467482390127541, 0.0025369793724792605] |
| same | cumulative vs 0.492 | default | 0.006566697255651296 [0.0025378639239053108, 0.017306295143246102] |
| same | cumulative vs 0.492 | m6_joint | 0.005665278294707685 [0.0020784003747767697, 0.015499030324360933] |
| same | cumulative vs 0.492 | m6_sub1_calibrated | 0.005794616287543712 [0.0021480407294579614, 0.01573394029305751] |
| cross | incremental vs w14_full | default | -0.0006919054173165619 [-0.002769959272364854, 0.0019144870078928826] |
| cross | incremental vs w14_full | m6_joint | -0.0007717827832391862 [-0.0026395979372138586, 0.0015340496227680604] |
| cross | incremental vs w14_full | m6_sub1_calibrated | -0.0007465365986945639 [-0.002626176635181625, 0.0015924011674955385] |
| cross | cumulative vs 0.492 | default | 0.0060139746310536885 [0.0020522826701188427, 0.016569844845799233] |
| cross | cumulative vs 0.492 | m6_joint | 0.005274899758660413 [0.0017436279974768637, 0.01493571825107137] |
| cross | cumulative vs 0.492 | m6_sub1_calibrated | 0.005373033824173762 [0.0017747562740886179, 0.015083082661735943] |

| Cross minus same | Paired ΔMRR [95% CI] |
|---|---|
| dev_2_3 default | -0.000552722624597607 [-0.002304086418720652, 0.000749253777189855] |
| dev_2_3 m6_joint | -0.0003903785360472728 [-0.0018375925289907434, 0.0007345735595905246] |
| dev_2_3 m6_sub1_calibrated | -0.0004215824633699499 [-0.001909881087279998, 0.0007193709119988574] |
| noref Enveda+TIMS Joint | -0.00022387387387387382 [-0.004587299174174175, 0.005017233483483483] |
| twins Enveda+TIMS Joint | -0.0019400900900900901 [-0.005420332207207207, 0.0015346715465465444] |

| Arm | Board condition | Incremental ΔMRR [95% CI] |
|---|---|---|
| same | C1 | 0.00023761828449342381 [0.0, 0.0005740913976414775] |
| same | C2A | 0.0003515581640580745 [-0.00010104651832251195, 0.0009650037433272991] |
| same | C2B | 0.003521167200854769 [-0.0023121586031505975, 0.011842211478881518] |
| same | C3A | -0.002741648051287633 [-0.007982868348124577, 0.005637614084678078] |
| same | C3B | -0.0022513575605680944 [-0.012020055430465642, 0.004803214747700097] |
| same | H_top1 (higher is better) | 0.0026209677419354836 [-0.0006667000668002671, 0.006868024694793459] |
| cross | C1 | 0.00023761828449342381 [0.0, 0.0005740913976414775] |
| cross | C2A | 0.00032337454212449934 [-0.00012061057633569401, 0.0009362534926041338] |
| cross | C2B | 0.0017181195540571514 [-0.003290980668902111, 0.008332369681801587] |
| cross | C3A | -0.0032042515709563707 [-0.007112335196713445, 0.004190297086567834] |
| cross | C3B | -0.0027814501531606764 [-0.012769752225180682, 0.003243318973529534] |
| cross | H_top1 (higher is better) | 0.0016129032258064514 [-0.00087787205682751, 0.004651207877580096] |

| Arm | Mode | Dataset | Exact Cond-A ΔMRR | Joint ΔMRR [95% CI] |
|---|---|---|---|---|
| same | noref | enveda_0_4 | -0.0001554232804232804 | -0.007698063758331615 [-0.015767262575800522, 0.00014502047473029519] |
| same | noref | timsbench | -0.029411764705882353 | -0.017066176470588237 [-0.05602941176470588, 0.004830882352941177] |
| same | noref | enveda_0_4+timsbench | -0.0028438438438438437 | -0.008558917358917359 [-0.016796843195468193, -0.0008346251267501287] |
| same | twins | enveda_0_4 | 8.267195767195771e-05 | -0.0075468732821411385 [-0.015610538650750704, 0.0002639061641070576] |
| same | twins | timsbench | 0.0 | 0.001610294117647059 [0.0, 0.004830882352941177] |
| same | twins | enveda_0_4+timsbench | 7.507507507507511e-05 | -0.006705403845403845 [-0.014087754840879842, 0.0004607955715455699] |
| cross | noref | enveda_0_4 | -0.0001554232804232804 | -0.009369773414416272 [-0.01672005088083213, -0.0023237653211537154] |
| cross | noref | timsbench | 0.0 | -0.002982026143790849 [-0.016102941176470584, 0.00894607843137255] |
| cross | noref | enveda_0_4+timsbench | -0.0001411411411411411 | -0.00878279123279123 [-0.015582650681525683, -0.002423638659763662] |
| cross | twins | enveda_0_4 | 8.267195767195771e-05 | -0.009218582938225795 [-0.016575146238103827, -0.002172574844963239] |
| cross | twins | timsbench | 0.0 | -0.002982026143790849 [-0.016102941176470584, 0.00894607843137255] |
| cross | twins | enveda_0_4+timsbench | 7.507507507507511e-05 | -0.008645493935493935 [-0.015452835717210714, -0.0023143966693966703] |

| Arm | Mode | Cumulative Enveda+TIMS Joint ΔMRR vs 0.492 pipeline [95% CI] |
|---|---|---|
| same | noref | 0.03709369566354861 [0.027160238290734613, 0.04776660532625606] |
| same | twins | 0.038809911879764826 [0.028665205505830505, 0.0496438231121687] |
| cross | noref | 0.03686982178967473 [0.02663205750203912, 0.04771112315739153] |
| cross | twins | 0.03686982178967473 [0.02663205750203912, 0.04771112315739153] |

All required Public NP, annotation, PubChem-only, noref and twins slices are
in each `nested_oof_report_<arm>.json`. Each mode retains 3,370 development
queries, including the 12 candidate-empty queries. The reports preserve
all 185 unrounded Enveda/TIMS molecule-level readings, including ties;
`anchor_differences.csv` gives the same readings in a compact table.

- same/noref: 2 exact Cond-A anchor regressions; official incremental judge **DROP**.
  - `enveda_natural_products/ev-083fcd23cc8c93a5`: 0.04 → 0.0, difference -0.04.
  - `timsbench_plant_standards/ev-24df19549f14a8ca`: 1.0 → 0.5, difference -0.5.
- same/twins: 0 exact Cond-A anchor regressions; official incremental judge **DROP**.
- cross/noref: 1 exact Cond-A anchor regressions; official incremental judge **DROP**.
  - `enveda_natural_products/ev-083fcd23cc8c93a5`: 0.04 → 0.0, difference -0.04.
- cross/twins: 0 exact Cond-A anchor regressions; official incremental judge **DROP**.

Arm 2 minus Arm 1 paired intervals are in `nested_oof_report.json`; the combiner requires exact baseline reproduction.
<!-- END_GENERATED_METRICS -->

## Proposed integration graveyard entry

The branch appends this exact nine-key entry to `pipeline/docs/graveyard.jsonl`.

```json
{"id": "w15-ma0d-seed-parent-06dec", "date": "2026-12-06", "track": "track2", "idea": "Restore permitted measured seed/analogue parent attribution, provenance and DD evidence; compare same-adduct and cross-adduct retrieval in fixed nested T15+T35 OOF", "verdict": "DROP", "evidence": "0.0 CU CPU only. same: dev_2_3 m6_sub1 delta -0.00032495413532461395 CI [-0.002467482390127541, 0.0025369793724792605]; noref Enveda+TIMS Joint -0.008558917358917359 CI [-0.016796843195468193, -0.0008346251267501287]; cross: dev_2_3 m6_sub1 delta -0.0007465365986945639 CI [-0.002626176635181625, 0.0015924011674955385]; noref Enveda+TIMS Joint -0.00878279123279123 CI [-0.015582650681525683, -0.002423638659763662]. All four official incremental judges DROP. Matching-supported coverage: TIMS v3 241/426, dev_2_3 live 13915/23491, v3 16269/34074. Exhaustive all-adduct availability: TIMS v3 241/426, dev_2_3 live 13921/23491, v3 16277/34074; the gate still FAILS and no additional answers are covered. Corrected full-run read receipts are development-only; historical file-handle catalog guard gap is disclosed in the result.", "why_failed": "Measured-parent coverage rises but neither fixed treatment improves incremental board MRR, both lower Enveda+TIMS Joint MRR, and required pool-wide coverage remains below 65%.", "rule": "Keep both options OFF; do not start DiffPair-MV from this coverage. Require the measured-parent coverage gate and positive incremental paired readings over w14_full before adoption.", "ref": "pipeline/results/w15_ma0d_seed_parent/README.md"}
```
