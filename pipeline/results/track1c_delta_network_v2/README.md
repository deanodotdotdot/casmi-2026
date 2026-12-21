# Track 1C v2: library anchors, conjugate links and a second pass (Deep Research Idea #26, `exp-w5-delta-net-v2`)

**Status: not kept. The judge says `INCONCLUSIVE` against v1:** "NP04 noref -0.0002 CI [-0.0016, +0.0013] within
noise (guards passed)". The ablation on folds 0 to 4 keeps none of the three components on its own. Library anchors
lower the natural-product folds in `noref` and in `twins`. Conjugate links and the second pass move no answer of the
natural-product folds. 0 compute units, CPU only (at most 4 processes, `nice -n 10`); no CASMI file was read.

## 1. The idea and the hypothesis

v1 (`batch_delta_net.RECOMMENDED_CONFIG`, merged and shipped in the current profiles as `batch_delta_net: true`)
links molecules of one test batch whose spectra are alike (modified cosine at least 0.50, at least 4 matched peaks,
same polarity, neutral masses within 200 Da). Confident molecules ("anchors": library-off `p1 >= 0.70`, margin at
least 1.0) raise candidates of their linked neighbours that are structurally close to the anchor's first candidate
(squared Morgan Tanimoto, doubled when the formula difference is an exact biosynthetic delta). Queries with
`p1 > 0.90` are left alone (the place-1 guard).

The research report proposed three upgrades and forecast `+0.003` to `+0.006`:

- **(a) Library anchors.** Turn on the stubbed `anchor_mode = "lib_agree_or_conf"`: a library-promoted molecule whose
  promoted candidate is in its first 3 (library off) becomes an anchor on that candidate, with weight 1.0.
- **(b) Conjugate links.** Allow links of 200 to 360 Da when the mass difference is an exact curated conjugate:
  acetyl-hexose (204.06), malonyl-hexose (248.05), pentosyl-hexose (294.10), deoxyhexosyl-hexose (308.11), coumaroyl-hexose
  (308.09), galloyl-hexose (314.06), dihexose (324.11), caffeoyl-hexose (324.08), feruloyl-hexose (338.10), both signs.
  The list was fixed before any measurement (`batch_delta_net.CONJUGATE_DELTAS`). Such a link raises only candidates
  whose formula is exactly the anchor's plus the conjugate, by the same squared Tanimoto, doubled as v1 doubles an
  exact delta.
- **(c) A second pass.** Molecules that pass the anchor gate only after v1's pass ("rescued at hop 1") become anchors
  in a second pass, with weight `alpha * p1`, `alpha = 0.5`. A query never receives a second-pass vote from a
  molecule it voted for in the first pass (no loop through two hops). First-pass anchors stay as they were; the
  place-1 guard uses the original `p1`.

Hypothesis: on top of v1, the three components raise `np_0_4` (`noref`) without lowering Enveda natural products or
TIMS Bench plant standards. The coordinator's forecast before the run: `+0.0005` to `+0.0020` over v1, about a 30%
chance of `KEEP`.

## 2. What was measured, and how

- **Data.** The dev04 cube's `wave_d_s4_t1a` contexts (the main checkout's `build/dev04_cube`, read-only), folds 0 to 4.
  The cube holds no preset of the newer `wave_d_s4_t1a_v2` stack (Track 1A phase 2 library rule), so library anchors
  were measured with the phase-1 rule (`cutoff 0.75`, `min_matched 4`, `polarity_blend 0.75`); no preset was built.
- **Batches.** v1's, unchanged (`_dev_batch_ids`): Enveda natural products 1 batch, TIMS Bench plant standards 1,
  Public natural products 23 (by `source_studies`), GNPS timsTOF stress 6 of at most 400 (seed 0). As in v1, each
  batch also holds the dataset's `external_check` molecules as unlabelled members.
- **Baseline.** v1, not "no batch term": every number below is the paired difference per molecule of v2 against the
  same stack with v1. The judge has no option for a hook in its baseline, so v1 was frozen as a named baseline with
  the judge's own command in a writable copy of the cube in this worktree's `build/` (section 6).
- **Labels.** The method never reads `is_answer`. The record scripts read it only to count. The cube hook reads it for
  one thing only, with a library anchor mode: to hide library evidence that the evaluation mode removes (next item).
- **A guard that the evaluation needed: the mode-consistent library view.** The cube's `noref` and `twins` library
  columns hide, for each molecule, only its own answer's reference spectra (or twins). Inside a batch, molecule B can
  then be promoted by the reference spectra of another molecule A's answer, and pass that answer to A as an anchor:
  evidence that the mode removes for A. `evaluation_anchor_library_view` hides the library value of every row whose
  key is the answer of another molecule of the same batch (251 rows of the natural-product folds, 644 in all). It only
  removes values. **Without it, library anchors read `+0.0003` on `np_0_4` (`noref`); with it, `-0.0003`.** The
  apparent gain was a leak.
- **Settings.** One fixed value per component (the conjugate list above, `alpha = 0.5`, library anchor weight 1.0 as
  stubbed); v1's weights unchanged (`w_tan = 1.0`); no prior refit; the spectral-to-prior ratio untouched. Every
  new weight is at least 0 (`hop2_alpha >= 0`, `delta_boost >= 0` are checked). Every configuration tried is listed
  in section 4 and in `ablations_and_oof.json`.

## 3. Phase 0: the headroom of each component (`phase0_headroom.json`)

On folds 0 to 4, with v1's batches and links. "Queries" are molecules with `p1 <= 0.90` (the only ones the method may
move); the place is the answer's place under the stack with v1. `np_0_4` here counts 1,028 molecules (one molecule
has no candidate row in the cube; the judge counts it as 1,029 with a score of 0 in both arms).

| | `noref` | `twins` | `nolib` |
|---|---:|---:|---:|
| v1 anchors on the natural-product folds (place-1 precision) | 446 (413 right) | 446 (413) | 446 (413) |
| (a) extra library anchors (place-1 precision) | **94 (0 right)** | 232 (169 right) | 0 |
| (a) anchors whose row the library replaces (right after / right before) | **24 (0 / 23)** | 18 (9 / 9) | 0 |
| (a) Enveda: extra anchors (right) | 16 (0) | 53 (47) | 0 |
| (a) `np_0_4` queries with a new library-anchor link: answer at places 2-25 / at place 1 | 122 / 77 | 104 / 184 | 0 / 0 |
| (b) `np_0_4` queries with a conjugate link: places 2-25 / place 1 | 2 / 2 | 1 / 4 | 0 / 2 |
| (b) of those, a candidate at the exact formula (actionable) | 2 | 4 | 1 |
| (b) for comparison: queries with any link of 200-360 Da to an anchor, conjugate delta or not | 93 | 112 | 71 |
| (c) molecules rescued at hop 1 on the natural-product folds (right) | 5 (2) | 5 (2) | 5 (2) |
| (c) `np_0_4` queries with a hop-2 link: places 2-25 / place 1 | 6 / 4 | 4 / 6 | 3 / 7 |
| (c) `np_0_4` queries reachable only at hop 2 | **0** | 0 | 0 |
| (d) ceiling on `np_0_4`: a new link and the answer at places 2-25 | **125** | 105 | 3 |
| (d) population at risk on `np_0_4`: a new link and the answer at place 1 | 79 | 185 | 9 |
| (d) ceiling / at risk on `enveda_0_4` | 19 / 18 | 8 / 49 | 0 / 2 |

The early-stop rule (a ceiling under 15 on `np_0_4`, `noref`) did not apply: the ceiling is 125. But it is almost all
(a), and in `noref` **no library anchor is right** (0 of 94 extra, 0 of 24 replaced rows). This follows from the mode:
`noref` hides the answer's own reference spectra, so a library promotion is never the answer. Components (b) and (c)
reach 2 and 6 molecules, and no molecule is reachable only at hop 2.

## 4. Phase 1: ablations against v1 (`ablations_and_oof.json`, `run_ablations.py`)

Paired difference against v1, with the 95% bootstrap interval (10,000 resamples, the judge's seed) and the counts of
molecules that gain and lose (`+a/-b`). `noref` unless named.

| Configuration | `np_0_4` | `enveda_0_4` | `timsbench` | `np_cho` | `dev_pubchem_only` | `dev_0_4` | `np_0_4` `twins` | `enveda_0_4` `twins` |
|---|---|---|---|---|---|---|---|---|
| (a) `lib_agree_or_conf` | `-0.0003` [-0.0019, +0.0012] (+6/-11) | `+0.0000` (+1/-0) | `0` | `-0.0005` (+6/-11) | `-0.0001` (+2/-1) | `+0.0002` (+31/-25) | `-0.0008` (+3/-10) | `-0.0005` (+0/-1) |
| (a') `conf_or_lib_agree` (library only adds anchors) | `-0.0007` [-0.0019, +0.0003] (+5/-10) | `+0.0000` (+1/-0) | `0` | `-0.0010` (+5/-10) | `-0.0001` (+2/-1) | `+0.0003` (+30/-22) | `-0.0013` [-0.0029, -0.0000] (+2/-10) | `-0.0005` (+0/-1) |
| (b) conjugate links | `0` (+0/-0) | `0` | `0` | `0` | `0` | `0` (+0/-0) | `0` | `0` |
| (c) second pass, `alpha 0.5` | `0` (+0/-0) | `0` | `0` | `0` | `0` | `-0.0001` (+1/-2) | `0` | `0` |
| (b) + (c) | `0` (+0/-0) | `0` | `0` | `0` | `0` | `-0.0001` (+1/-2) | `0` | `0` |
| (a) + (b) + (c), the idea as stated | `-0.0002` [-0.0016, +0.0013] (+6/-10) | `+0.0000` (+1/-0) | `0` | `-0.0003` (+6/-10) | `-0.0001` (+2/-1) | `+0.0003` (+30/-23) | `-0.0003` (+3/-9) | `-0.0005` (+0/-1) |
| (a') + (b) + (c) | `-0.0007` (+5/-10) | `+0.0000` (+1/-0) | `0` | `-0.0010` (+5/-10) | `-0.0001` (+2/-1) | `+0.0003` (+29/-21) | `-0.0008` (+2/-9) | `-0.0005` (+0/-1) |
| audit only: (a) without the mode-consistent view (leaky) | `+0.0003` [-0.0006, +0.0016] (+6/-9) | `+0.0000` (+1/-0) | `0` | `+0.0004` | `-0.0001` | `+0.0007` | `+0.0002` | `-0.0005` |

In `nolib` the library components do nothing (there is no library), and (b) and (c) read as above (`np_0_4` 0,
`dev_0_4` `-0.0001`). The small gains of (a) are on GNPS timsTOF stress (`+0.0005` to `+0.0007`), the GNPS-heavy
folds the rules say not to choose on.

**Why (b) and (c) move nothing** (`diagnose_b_c.json`): conjugate links change the scores of 2 molecules of the
folds (both Public natural products); one reorders its first 25, and its answer stays at place 2. The second pass
changes the scores of 10 natural-product molecules and the first-25 order of 7, but no answer's place; on GNPS
timsTOF stress it changes 130 molecules' scores and 3 answers' places (+1/-2). **Molecules that change only because
of hop 2:** on all four datasets, 140 queries get a different hop-2 term (`n_hop2_queries_changed`, `noref`); 3
answers move, all on GNPS timsTOF stress.

**Out-of-fold choice (5 folds on `np_0_4`, as v1):** for each held-out fold, the configuration with the best mean
on the other four. v1 is chosen in 4 of 5 folds; fold 1 chooses (a) and loses `-0.0025` on it. The out-of-fold
reading against v1 is `-0.0005` [-0.0017, +0.0003] (+2/-4), the same whether the candidates are v1 and each
component alone, or every configuration above.

**Component decision:** none adds anything on its own; (a) adds risk on the natural-product folds in both library
modes. All three are left off. The "chosen" v2 is therefore v1 itself. So that the idea has an official record, the
judge was run on the idea as stated, (a) + (b) + (c) (`RECOMMENDED_CONFIG_V2`).

## 5. The judge

```bash
# v1 frozen as a baseline in a writable copy of the cube (this worktree's build/)
cp -r /home/dean/mass-spec/build/dev04_cube build/dev04_cube && chmod -R u+w build/dev04_cube
.venv/bin/python -I pipeline/evaluation/judge.py freeze-baseline --cube build/dev04_cube --name wave_d_s4_t1a_bdn_v1 \
  --preset wave_d_s4_t1a --hook pipeline.isomer_rank.batch_delta_net:cube_hook_recommended
# the verdict (logged)
.venv/bin/python -I pipeline/evaluation/judge.py cube --cube build/dev04_cube --tier dev04 \
  --baseline wave_d_s4_t1a_bdn_v1 --preset wave_d_s4_t1a \
  --hook pipeline.isomer_rank.batch_delta_net:cube_hook_recommended_v2 \
  --out-json pipeline/results/track1c_delta_network_v2/judge_cube_dev04_vs_v1.json --branch exp-w5-delta-net-v2 --track track1
# context only, not logged: against the stack with no batch term
.venv/bin/python -I pipeline/evaluation/judge.py cube --cube build/dev04_cube --tier dev04 --baseline wave_d_s4_t1a \
  --preset wave_d_s4_t1a --hook pipeline.isomer_rank.batch_delta_net:cube_hook_recommended_v2 \
  --out-json pipeline/results/track1c_delta_network_v2/judge_cube_dev04_vs_no_batch_term.json --no-log
```

The frozen v1 baseline reads `np_0_4` (`noref`) `0.7053`, which is the cube baseline's `0.7025` plus v1's recorded
`+0.0028`: it is v1. The JSON's `candidate` field says `wave_d_s4_t1a` because the judge names the preset, not the hook.

**Verdict against v1: `INCONCLUSIVE`** — "NP04 noref -0.0002 CI [-0.0016, +0.0013] within noise (guards passed)"
([`judge_cube_dev04_vs_v1.json`](judge_cube_dev04_vs_v1.json)):

| Slice | N | `noref` | `twins` | `nolib` |
|---|---:|---|---|---|
| `np_0_4` | 1,029 | `-0.0002` [-0.0016, +0.0013] (+6/-10) | `-0.0003` [-0.0018, +0.0012] (+3/-9) | `+0.0000` (+0/-0) |
| `enveda_0_4` | 168 | `+0.0000` [+0.0000, +0.0000] (+1/-0) | `-0.0005` [-0.0015, +0.0000] (+0/-1) | `+0.0000` (+0/-0) |
| `timsbench` | 17 | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) |
| `np_cho` | 717 | `-0.0003` [-0.0024, +0.0019] (+6/-10) | `-0.0005` [-0.0026, +0.0017] (+3/-9) | `+0.0000` (+0/-0) |
| `dev_pubchem_only` | 501 | `-0.0001` [-0.0005, +0.0001] (+2/-1) | `-0.0001` [-0.0005, +0.0001] (+2/-1) | `+0.0000` (+0/-0) |
| `dev_0_4` | 3,370 | `+0.0003` [-0.0004, +0.0011] (+30/-23) | `+0.0003` [-0.0005, +0.0011] (+28/-21) | `-0.0002` [-0.0005, +0.0000] (+1/-2) |

In `twins`, `np_heavy_gt348` reads `-0.0017` [-0.0040, -0.0003] (+0/-6) and `np_cho_heavy_gt348` `-0.0024`
[-0.0056, -0.0003] (+0/-6): the library anchors' losses sit on heavy CHO molecules. Place 1 does not change on any
natural-product slice (`np_0_4` 601 -> 601 in `noref`).

**Context, against the stack with no batch term** ([`judge_cube_dev04_vs_no_batch_term.json`](judge_cube_dev04_vs_no_batch_term.json),
not logged): `np_0_4` `noref` `+0.0027` [-0.0004, +0.0059] (+19/-13), `enveda_0_4` `+0.0022`, `dev_0_4` `+0.0028`
[+0.0014, +0.0044]; v1 alone read `+0.0028`, `+0.0022` and `+0.0025` on the same slices. The judge prints `KEEP` for
this comparison because it measures v1's own gain; it is not the verdict on v2.

## 6. Code, tests and runtime

- `pipeline/isomer_rank/batch_delta_net.py`: every change is opt-in. New config fields `conjugate_deltas`, `hop2`,
  `hop2_alpha` (defaults off) and the anchor mode `conf_or_lib_agree`; `apply_batch_delta_network` gains
  `anchor_lib_sim` (library values used only to choose library anchors; default `lib_sim`) and
  `precomputed_wide_pairs`; `evaluation_anchor_library_view` (cube hook only); `RECOMMENDED_CONFIG_V2` and
  `cube_hook_recommended_v2` (the idea as stated; not to be wired). The anchor rule moved into `_batch_anchors` with
  the same arithmetic.
- **v1 is bit-exact.** `bitexact_v1.py` runs `main`'s module (commit `9a561843`, read from git) and this branch's
  `cube_hook_recommended` on all 396,292 cube rows of the four datasets in `noref`, `twins` and `nolib`: the largest
  difference is exactly 0.0 in every one of the 12 cases ([`bitexact_v1.json`](bitexact_v1.json)). The tests repeat
  the check on fixtures and on the real rows of Enveda natural products and TIMS Bench plant standards.
- `pipeline/tests/test_batch_delta_net_v2.py` (14 tests): v1 bit-exact against `main` (fixtures and real cube rows);
  batch isolation with all components; no label read by the method and the hook running without `is_answer`;
  permutation invariance of molecules and rows; no self-vote through two hops (with a control showing that without
  the exclusion the second pass would move the molecule); non-negative weights; the place-1 guard; a worked example
  each for library anchors, the evaluation library view, a rutinoside conjugate link (quercetin -> rutin, 308.11 Da),
  the exact-formula requirement of a conjugate link, and a three-molecule chain that only hop 2 reaches.
  `pipeline/tests/test_batch_delta_net.py` is unchanged and passes.
- **Runtime on one batch of 400** (cold, one thread, the first 400 molecules of Public natural products, as v1's
  record): v1 `1.50 s`; conjugate links `1.92 s`; second pass `1.60 s`; both `2.03 s`; all three
  (`conf_or_lib_agree` anchors) `2.36 s` (`run_ablations.py`).

## 7. Where documents disagree with what is on the box

1. **The judge cannot take v1 as its baseline directly.** `judge.py cube` scores the baseline without a hook, and the
   cube's frozen baselines (`wave_d_s4`, `wave_d_s4_t1a`, `v31_r6_fl31B_v2_t2q_zref`) hold no batch term, although
   every current profile ships v1 (`batch_delta_net: true`). The judge's own `freeze-baseline --hook` into a writable
   cube copy works; `cp -r` keeps the installed cube's read-only modes, so the copy needs `chmod -R u+w`.
2. **The cube has no preset of the shipped library rule.** The current profiles use Track 1A phase 2
   (`library_min_linear_cosine 0.50`, `library_light_cutoff 0.80`); the cube's `wave_d_s4_t1a` uses phase 1. Library
   anchors were measured with phase 1's promotions.
3. **The idea's library anchors are wrong by construction in `noref`.** The research report treats
   `lib_agree_or_conf` as "library-verified anchors"; in `noref` every library promotion is wrong (0 of 118), and the
   cube's per-molecule library columns let a batch neighbour leak an answer unless the evaluation hides it (section 2).
4. **v1's one-step delta catalog is one-signed for acyl groups.** `virtual_np_grounded.UNIQUE_DELTAS` holds the
   removal of coumaroyl, caffeoyl, feruloyl, galloyl and benzoyl only (negative deltas), because the catalog is
   generative. A batch link is symmetric, so a query that is the acylated form of its anchor gets no exact-delta boost
   in v1. Not changed here (out of scope).
5. **The current best model is named differently.** `AGENTS.md` names Wave D + S4 + Track 1A (`0.486`);
   `pipeline/CURRENT.md` names Unified Reach v2 on the order stack (`0.491`, profile
   `wave_d_s4_t1a_v2_t1c_reach_v2`), which ships v1.
6. **`np_0_4` is 1,029 molecules in the judge and 1,028 in these scripts**: one molecule has no candidate row in the
   cube, so the hook never sees it (score 0 in both arms).

## 8. Files

| File | What it is |
|---|---|
| `v2_common.py` | shared helpers (cube contexts, places, batches, pairs) |
| `phase0_headroom.py`, `phase0_headroom.json` | Phase 0 audit |
| `bitexact_v1.py`, `bitexact_v1.json` | v1 against `main`'s module on every cube row |
| `run_ablations.py`, `ablations_and_oof.json` | ablations, out-of-fold choice, runtime on 400 |
| `diagnose_b_c.py`, `diagnose_b_c.json` | why (b) and (c) move nothing |
| `judge_cube_dev04_vs_v1.json` | the judge's record against v1 (the verdict) |
| `judge_cube_dev04_vs_no_batch_term.json` | the judge's record against the stack without a batch term (context) |
| `summary.json` | the registry record |

Outside git, in this worktree's `build/` (`main` reads none of them):

| Path | Bytes | SHA-256 |
|---|---:|---|
| `build/dev04_cube/` (a copy of the main checkout's cube, with the v1 baseline added to its `manifest.json`) | 219 MB | not recorded (made again by `cp -r` and the freeze command, about 1 minute) |
| `build/dev04_cube/baselines/wave_d_s4_t1a_bdn_v1.json` | 3,693 | `5cf75681059aa4970db682030b4104146af32b6829aa2db4b9331512ba270d7f` |
| `build/dev04_cube/baselines/wave_d_s4_t1a_bdn_v1_per_mol.parquet` | 48,275 | `5cc99e3e8e5159cd95a276a09e8fc812d2952a02c95c4687a5ab433983ad9235` |
| `build/track1c_delta_network_v2/main_v1_module/batch_delta_net_main_v1.py` | the text of `main`'s module at `9a561843` | made again by `bitexact_v1.py` |

## 9. Proposed graveyard line (the integrator's file)

```json
{"id":"delta-net-v2-02dec","date":"2026-12-02","track":"track1","idea":"batch_delta_net v2: library anchors (lib_agree_or_conf), curated 200-360 Da conjugate links (glycoside / acyl-hexose, exact formula plus T^2) and a damped second pass (alpha 0.5, no self-vote) on top of v1 (Deep Research Idea #26)","verdict":"INCONCLUSIVE","evidence":"judge.py cube --tier dev04 vs a frozen v1 baseline (wave_d_s4_t1a + v1): np_0_4 noref -0.0002 [-0.0016, +0.0013] (+6/-10), twins -0.0003, enveda_0_4 +0.0000 noref / -0.0005 twins, timsbench 0. Ablation: library anchors -0.0003 noref (+6/-11) and -0.0008 twins; conjugate links and the second pass move no natural-product answer (2 and 10 molecules change scores, 0 places). 5-fold OOF keeps v1 in 4/5 folds (-0.0005). v1 bit-exact.","why_failed":"In noref every library promotion is wrong (0/118 anchors right), so library anchors only add noise; with the batch-level hiding of other members' answers removed they read +0.0003, a leak. Conjugate and two-hop links reach 2 and 6 molecules of np_0_4 (Phase 0) and no molecule only at hop 2.","rule":"Do not use library hits as batch anchors; evaluate any batch use of the library with every batch member's answer hidden. Batch links beyond v1 (wider windows, more hops) have no headroom on the natural-product folds","ref":"pipeline/results/track1c_delta_network_v2/README.md"}
```

## 10. Proposed changes for the integrator

- No option for `pipeline/config.py`: nothing was kept. `RECOMMENDED_CONFIG_V2` must not be wired.
- If later Track 1C work is planned, freezing `wave_d_s4_t1a_bdn_v1` in the main checkout's cube (the command in
  section 5) would let the judge measure against the stack as shipped; that is the integrator's choice.
