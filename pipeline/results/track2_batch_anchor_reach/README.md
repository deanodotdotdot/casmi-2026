# Test-batch-anchored reach (Deep Research Idea #23, `exp-w5-batch-anchor-reach`)

**Status: stopped at Phase 0. Not kept.** The batch anchors produce the answer for 41 molecules of `np_0_4` with the
answer's own reference spectra hidden (`noref`) and for 71 with only the twins hidden (`twins`). But the shipped
Reach v2 Stage-1 pool already holds the answer for every one of them: 0 molecules are new, in both modes, for every
anchor rule and spectral-link threshold tried, and on Enveda natural products too. The early-stop rule (fewer than 12
new molecules on `np_0_4` in `noref`) applies, so no method was built. No judge run was made. 0 compute units, CPU
only (4 processes under `nice -n 10`); no CASMI file was read.

## 1. The idea and the hypothesis

The shipped one-step generators take their parents from the static reference library: `vnp1`
(`pipeline/formula_to_isomer/virtual_np_grounded.py`, curated biosynthetic SMIRKS) and `mmp_edit` Mode B
(`pipeline/formula_to_isomer/mmp_edit_gen.py`, COCONUT-mined edits with an exact formula difference). A parent
qualifies when the query's spectrum matches the parent's reference spectrum (modified cosine). The idea, from the
research report: after the ranking stage has run on the isolated test batch, also use the batch's own confident
molecules ("anchors") as parents. An anchor's structure is its predicted first candidate, and its parent spectrum is
its own query spectrum. The target is a congener whose parent is in the same extract but has no public library
spectrum. Every generated candidate would take `prior = 0.0` and enter through the existing placement (at most 2 per
molecule, never above place 4). The report forecast `+0.004` to `+0.010`; the coordinator forecast 5 to 20 new answers
on `np_0_4` and at most `+0.001` on `np_annotated` Net@25%.

The hypothesis tested here: label-free batch anchors give the generators at least 12 answers on `np_0_4` (`noref`)
that the shipped Reach v2 Stage-1 pool does not hold.

## 2. What was measured

`phase0_headroom.py` wrote `phase0_headroom.json` and `phase0_rescues.csv` (one row per rescue and anchor);
`phase0_checks.py` wrote `phase0_checks.json`. The script and its stop rule were committed before the run
(`3e974ccd`).

- **Molecules.** Folds 0 to 4 of the dev04 cube: Enveda natural products 168, TIMS Bench plant standards 17, Public
  natural products 844, GNPS timsTOF stress 2,341. `np_0_4` is the first three (1,029), as in
  `pipeline/evaluation/judge.py`. The evaluation build already keeps the held-out list (`final_slice_t1.txt`) out of
  these datasets.
- **Batches.** The merged Track 1C term's rule (`batch_delta_net._dev_batch_ids`, over all cube molecules of the
  dataset): Enveda natural products one batch, TIMS Bench plant standards one batch, Public natural products one batch
  per `source_studies` value (23 batches of 1 to 307 molecules), GNPS timsTOF stress 6 random batches of at most 400
  (seed 0). The 32 members of fold `external_check` (3 Enveda, 23 Public NP, 6 GNPS) are then dropped from every
  batch: they are neither query nor anchor, and nothing of them is read beyond their id.
- **Anchors, chosen without labels.** The anchor's structure is the first candidate (rank 1) of the frozen
  `wave_d_s4_t1a` ranked table of the mode (`build/frozen_baselines/wave_d_s4_t1a/`). `p90`: the library-off
  posterior of that candidate (softmax of `score` over the molecule's rows) is at least 0.90. `lib_or_p90` (the
  idea's rule): the first candidate is library-promoted in the mode, or `p90`. A query is never its own anchor.
- **Spectral link.** The highest modified cosine between a query spectrum and an anchor's query spectrum of the same
  or compatible adduct (`library_match.COMPATIBLE_ADDUCTS`), shifted by the mass of the formula difference, at least
  2 matched peaks (the shipped shrinkage below 2). The rule is 0.55; 0.45 is reported as a sensitivity only.
- **Generators.** The shipped functions on the anchor's structure, towards each of the query's two first formulas
  (the shipped target formulas): `vnp1` when the formula difference has a curated reaction; `mmp_edit` Mode B when it
  is one of the 120 most frequent nonzero mined differences (16 products per parent at most, the function's default).
- **Condition B.** The query's answer is deleted from the index (exempt from the de-duplication). An anchor whose
  predicted structure carries one of the query's answer keys (metric key or plain InChIKey first block, of the key
  column or recomputed from its SMILES) is excluded for that query.
- **Static parent.** A structure is a static parent for a query when it is a `RefParentIndex` parent (an index row
  `in_library` with a reference spectrum) with at least one reference spectrum that the mode's hide list leaves
  visible to that query (any adduct).
- **Reach v2 pool.** The provisional rebuilt Reach v2 Stage-1 pools (composition `live`: wide base + `glyco_live` +
  `mmp_live`) of worktree `exp-w5-reach-v3-placement`, Condition B rows, read only. They are not installed on main
  yet, and GNPS timsTOF stress has none. Their SHA-256 values are in `phase0_headroom.json` (`inputs.reach_v2_pools`)
  and match that worktree's `pools_manifest.json`. **Re-check (d) against the installed copy** (section 6).
- Labels (the answers' keys and, for the oracle, their structures) are read only to count. They never choose an
  anchor, a parent or a link.

## 3. Results (folds 0 to 4)

### (a) Anchors and their place-1 precision

| Dataset (batches) | `noref` `p90` | `noref` `lib_or_p90` | `twins` `p90` | `twins` `lib_or_p90` |
|---|---:|---:|---:|---:|
| Enveda natural products (1) | 57, 98.2% | 89, 62.9% | 61, 100% | 138, 94.2% |
| TIMS Bench plant standards (1) | 6, 100% | 8, 75.0% | 6, 100% | 14, 100% |
| Public natural products (23) | 192, 93.8% | 345, 52.2% | 193, 94.8% | 505, 77.4% |
| GNPS timsTOF stress (6) | 887, 92.8% | 1,182, 69.6% | 891, 93.4% | 1,417, 78.1% |

Each cell: anchors, then the share whose first candidate is the answer (folds 0 to 4 members only). Public natural
products has 0 to 71 `p90` anchors per batch in `noref` (median 2). In `noref` every anchor that the library rule adds
to `p90` is wrong, by construction: the mode hides the answer's own reference spectra, so the library can only promote
a look-alike. The report's "93 to 97% precision" holds for `p90` alone.

### (b) The oracle upper bound, with true structures

A query counts when its true answer is a `vnp1` or `mmp_edit` Mode B product of the true structure of another member
of its batch (no spectral link required). The counts are the same in both modes.

| Slice | Molecules | Oracle hits | of which the member is a static parent | not a static parent | with a link >= 0.55 | answer not in the Reach v2 pool |
|---|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 1,029 | 141 | 141 | **0** | 83 | 15 (1 with a link >= 0.55) |
| `enveda_0_4` | 168 | 30 | 30 | **0** | 26 | 0 |
| `timsbench` | 17 | 2 | 2 | **0** | 2 | 0 |
| `public_np_0_4` | 844 | 109 | 109 | **0** | 55 | 15 (1) |
| `gnps_0_4` | 2,341 | 266 | 266 | 5 | 153 | no pool |

Every oracle hit on the natural-product sets comes from a member whose structure the shipped generators can already
use. The reason is in the data: 1,028 of the 1,029 `np_0_4` answers are `RefParentIndex` parents (`phase0_checks.json`).
The dev sets are built from library spectra, so each member's own reference spectra stay visible to the other
queries; `noref` hides only the query's own answer.

### (c) The realistic ceiling and (d) what is new against Reach v2

Queries for which the generators, run on label-free anchors with a link to the query, produce the answer in
Condition B; and, of those, the queries whose answer the Reach v2 pool does not hold.

| Slice | Mode | `p90`, 0.55: (c) / (d) | `lib_or_p90`, 0.55: (c) / (d) | `lib_or_p90`, 0.45: (c) / (d) |
|---|---|---:|---:|---:|
| `np_0_4` | `noref` | 19 / 0 | **41 / 0** | 46 / 0 |
| `np_0_4` | `twins` | 21 / 0 | 71 / 0 | 78 / 0 |
| `enveda_0_4` | `noref` | 7 / 0 | 13 / 0 | 13 / 0 |
| `enveda_0_4` | `twins` | 7 / 0 | 23 / 0 | 24 / 0 |
| `timsbench` | `noref` | 0 / 0 | 0 / 0 | 0 / 0 |
| `timsbench` | `twins` | 0 / 0 | 2 / 0 | 2 / 0 |
| `public_np_0_4` | `noref` | 12 / 0 | 28 / 0 | 33 / 0 |
| `public_np_0_4` | `twins` | 14 / 0 | 46 / 0 | 52 / 0 |
| `gnps_0_4` | `noref` | 21 / no pool | 74 / no pool | 82 / no pool |
| `gnps_0_4` | `twins` | 22 / no pool | 78 / no pool | 86 / no pool |

- **The stop rule:** (d) on `np_0_4`, `noref`, `lib_or_p90`, link 0.55 is **0**, under 12.
- No rescue comes from an anchor whose structure is not a static parent.
- `phase0_checks.json`, check 2: the answer of all 41 (`noref`) and all 71 (`twins`) rescued queries is in the Reach
  v2 pool. Its row names `vnp_1step` among its sources for 40 of 41 (68 of 71), and the pool's best parent is the
  same structure as the batch anchor for 19 of 41 (32 of 71). The batch only adds a second spectral route (the
  anchor's query spectrum) to parents that the static generators already ground on reference spectra.
- **By batch type.** Single-study batches (Public natural products) do not concentrate the rescues: 28 in `noref`,
  13 of them in one batch (CEMBIO, 29 members). The one Enveda batch, the set closest to the hidden test, has 13. The
  random GNPS batches have 74. None is new on the three sets that have a pool.

### (e) The load in Condition A (answer present), before any pre-filter

| Slice | Mode | `lib_or_p90`, 0.55: new candidates per molecule (mean; share of molecules with any; max) | `p90`, 0.55: mean |
|---|---|---|---:|
| `np_0_4` | `noref` | 0.96; 10.0%; 48 (0.81 not already in the Reach v2 pool) | 0.15 |
| `np_0_4` | `twins` | 1.21; 14.0%; 43 | 0.16 |
| `enveda_0_4` | `noref` | 1.29; 14.3%; 34 | 0.32 |
| `enveda_0_4` | `twins` | 1.86; 20.8%; 29 | 0.33 |
| `gnps_0_4` | `noref` | 1.76; 12.2%; 74 | 0.34 |

The whole audit (oracle included, 4 processes) ran in 96 seconds.

## 4. Why it stops, and the case the dev sets cannot show

On the dev sets the idea adds nothing that Reach v2 does not already reach: (d) is 0 everywhere a pool exists. The
early-stop rule applies.

The dev sets cannot show the idea's own target case, a confident batch member whose structure has no library
spectrum: nearly every dev molecule has one. An upper bound for that case, outside the stop rule: suppose no member
had a library spectrum. Then the library could not promote a member's true structure, so only `p90` anchors would
remain, and the static generators would lose those parents. The `p90` rescues are 19 on `np_0_4` (7 Enveda, 12 Public
NP, 0 TIMS Bench) in `noref`. If all 19 were new answers and each reached place 4, the best place a generated
candidate may take, the gain would be at most `19 × 0.25 / 1,029 = 0.0046` in Condition B, and Net@25% at most
`+0.0012` on `np_0_4` (`+0.0026` on `enveda_0_4`, 7 molecules). Track 2's gate needs more than `+0.005` on
`np_annotated`. So even this generous bound cannot pass the gate. (The bound assumes that hiding the members'
reference spectra leaves the library-off posteriors unchanged; the `analogue` term reads reference spectra, so they
would move a little.)

## 5. Proposed graveyard line (the graveyard file is the integrator's)

```json
{"id": "batch-anchor-reach-02dec", "date": "2026-12-02", "track": "track2", "idea": "Test-batch-anchored vnp1 + mmp_edit Mode B generation: label-free batch anchors (library-promoted or p1 >= 0.90; predicted first candidate, own query spectrum) as extra parents for congeners of other molecules of the same batch, modified cosine >= 0.55 (Deep Research Idea #23)", "verdict": "DEAD", "evidence": "Phase 0 on folds 0-4 (wave_d_s4_t1a frozen tables, Condition B, Track 1C batches): realistic rescues np_0_4 41 (noref) / 71 (twins), Enveda 13 / 23, but 0 outside the provisional Reach v2 Stage-1 pool in every mode, anchor rule and link (0.45 too); oracle with true structures 141 on np_0_4, all from members that are already reference-library parents (1,028/1,029 np_0_4 answers are RefParentIndex parents); bound with p90 anchors only, as if no member had a library spectrum: 19 np_0_4 / 7 Enveda, Net@25% <= +0.0012 / +0.0026 at place 4. No method built, no judge run, 0 CU", "why_failed": "Every dev batch member's structure already has a visible reference spectrum, so the shipped vnp1/mmp_edit already use it as a parent and Reach v2 already holds every answer the batch anchors produce; the target case (a confident member without a library spectrum) is too rare to pass the Track 2 gate even at its ceiling", "rule": "Do not add batch members as generator parents while Reach v2 grounds on the reference library; a batch-parent idea needs a ceiling above +0.005 Net@25% under a batch-wide hide of the members' reference spectra before anything is built", "ref": "pipeline/results/track2_batch_anchor_reach/README.md"}
```

## 6. Limits and what to re-check

- **The Reach v2 pools are provisional** (another worktree's rebuild, not installed on main). Every one of the 41
  (`noref`) and 71 (`twins`) rescued `np_0_4` queries has its answer in them. A change in the installed copy is
  unlikely to make 12 of them new, but re-check (d) against it: set `POOL_DIR` in `phase0_headroom.py` and run both
  scripts again.
- **The anchors come from `wave_d_s4_t1a`**, the only profile with frozen tables. The current best profile
  (`wave_d_s4_t1a_v2_t1c_reach_v2`) adds Track 1A v2's stricter library rule and the Track 1C term; that would change
  the promoted anchors a little, not the static-parent finding.
- **GNPS timsTOF stress has no Reach v2 pool**, so (d) is not measured there.

## 7. Files

- `phase0_headroom.py`, `phase0_headroom.json`, `phase0_rescues.csv`: the audit, its record, the rescue rows.
- `phase0_checks.py`, `phase0_checks.json`: the checks of section 3.
- Caches outside git (this worktree's `build/track2_batch_anchor_reach/phase0/`, about 10 MB; `main` reads none of
  them; they may be deleted with the worktree).

```bash
NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track2_batch_anchor_reach/phase0_headroom.py --processes 4
NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track2_batch_anchor_reach/phase0_checks.py
```
