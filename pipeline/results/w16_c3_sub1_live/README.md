# W16 Submission #1: live C3Placer wiring (one-hop Reach + live two-hop)

This branch puts the W16 Big 1C Class 3 placer (the `C3Placer` set model) into the production pipeline, on top of the
0.494 anchor `w15_0492_anacross`. It is off by default. With the option unset, the pipeline's output is bit-exact
(checked below on a live 5-molecule run against `main`). All work was on CPU: 0 compute units, no Kaggle upload, no
submission, no CASMI or external-check read.

**Submission #1 candidate (coordinator ruling, board post #273):** profile `w16_sub1_c3_placer_twohop`, which is
`w15_0492_anacross` plus one option, `c3_placer_config =`
[`c3_placer_sub1_twohop_rank13.json`](c3_placer_sub1_twohop_rank13.json):

- checkpoint `c3_placer_gpu_p2_twohop_v2.pt`, SHA-256 `5218e474791ada6af652b71c01de455a8d5c3b372a291d3fce14adabb44689ce`
  (Big 1C, policy grid v2, commit `f6d8e611`);
- policy `rank13_cal` (theta 0.20, gamma 1.5, theta1 0.85, gamma1 1.5, kmax 2), read from the checkpoint's
  `deploy_policies` and checked against the values pinned in the config;
- candidate rows: the deep-reach stage's one-hop Reach pool and live condition-symmetric two-hop rows.

The safer alternative, [`c3_placer_sub1_twohop.json`](c3_placer_sub1_twohop.json), is the same with the
`rank23_strict` policy (slot 1 never moves). The one-hop-only config is
[`c3_placer_sub1_reach.json`](c3_placer_sub1_reach.json) (profile `w16_sub1_c3_placer`, p2_reach v2
checkpoint `c3_placer_gpu_p2_reach_v2.pt`, `fa206361…`, `rank23_strict`).

## What the Big 1C record says about the two policies (offline, nested OOF, `boardsim_ac dev_2_3`)

| Policy | `m6_sub1` difference [95% CI] | held-out `H_top1` | Enveda A / B / 3B / Joint | TIMS Bench A / B / 3B / Joint |
|---|---|---|---|---|
| `rank23_strict` | +0.0178 [0.0132, 0.0227] | 0 | −0.0019 / +0.1235 / +0.0936 / +0.0608 | 0 / +0.0782 / +0.0910 / +0.0391 |
| `rank13_cal` | +0.0330 [0.0240, 0.0425] | 0.0040 (14 of 3,525) | −0.0067 / +0.2664 / +0.2126 / +0.1299 | 0 / +0.1167 / +0.0910 / +0.0583 |

Two cautions from Big 1C (post #274). First, `rank13_cal`'s held-out rate of lost rank-1 answers is 0.0040, twice its
0.002 design cap; the 0.0020 in the checkpoint metadata is in-sample. Second, simulator gains have reached the board at
0.26 to 0.57 of their size, so the board forecast is about +0.009 to +0.019 for `rank13_cal` and +0.005 to +0.010 for
`rank23_strict`, both below the 0.03 board noise level. Both policies lower Enveda Cond A slightly; the coordinator
ruled that the Joint reading governs for this Class 3 change, with Cond A bounds (TIMS Bench 0, Enveda ≥ −0.01).
AGENTS.md says never to ship a change that lowers either set; the integrator should note this ruling.

## How it works

- `pipeline/c3_placer/live_stage.py` runs after the deep-reach post-stage, on its final list. This is the list the
  placer was trained on (the offline base was the replayed list after the one-hop specialist). Per molecule it builds
  one episode with the offline builder (`episodes.build_episode`): the top 5 known rows with their live channel
  scores, up to 12 one-hop Reach rows ordered by `sp_neural`, and up to 12 generator rows. It scores every row with
  W13-C1 v2 (T07 flags) and the 2-seed AnaCross potential, runs the model, and calls `placement.place`. Library-promoted
  rows never move. The stage fails open: an error leaves the deep-reach list unchanged. Narrower failures stay
  narrow: a spectrum with no usable precursor m/z or peaks is skipped (a missing adduct is kept: the scorers infer it); a two-hop molecule whose H1 encode,
  beam or MA-1A pre-rank fails gets no two-hop rows (`generator_info.twohop.molecules_skipped`); a generator that
  fails as a whole drops only its rows (`generator_info.<name>.failed`). Retrieval scores at most 48 query spectra
  per matrix product, and the parent pool is freed in a `finally`. Check on the hardened code: a live rerun of TIMS Bench Cond
  B gives final lists, score columns and placer probabilities equal to the reviewed run (difference 0.0), no
  molecule skipped, 175 two-hop rows, W13-C1 coverage 1.00 (692 s, peak RSS 17.8 GB, 6 processes).
- `pipeline/c3_placer/live_twohop.py` is the Big 1B-SYM two-hop generator on the live run's inputs. It builds the
  parent pool at run time (513,366 parents, the same count as the neural-editor pool) from files already shipped
  (`coconut_glacier_parents.parquet`, the reference, the index, `e180_only_keys.npy`). It then retrieves 25 parents
  per molecule with the hybrid score, runs the beam (`twohop_prm.py`, a verified copy of the archived PRM), pre-ranks
  with W13 H1 within each formula plus the formula LLR, and re-ranks the top 100 with MA-1A Head 2 (0.45 H1 + 0.55 H2
  z-scores plus the formula term). The top 25 rows are scored by the live Stage-2 stack like any other row. MA-1A is
  used only for this pre-ranking; `combiner_v2` is unchanged. The pool is freed after retrieval.
- Hooks outside `pipeline/c3_placer/`: `config.py` +1 line (option `c3_placer_config`, 995 lines); `stage.py` +0
  (898); `fusion.py` one guarded block; `deep_reach_stage.py` a read-only `capture` of its state;
  `subformula_ranker/scorer.py` one line that keeps the `combiner_v2` sp before the W13-C1 blend (read only by the
  placer); `kaggle_upload.py` ships the config and every file it names; `notebook.py` the constant `C3_PLACER_CONFIG`.
  `flare_v1_last.pt` and `combiner_v2.json` are unchanged; `stdR == 1.0`; 0% prior shrinkage.

## Live-versus-offline parity (5 Enveda `dev_2_3` molecules, Cond A, two-hop config)

Live debug tables against `cands_p2_twohop_scored.parquet` (Big 1C) and `twohop_sym_pools_dev23.parquet` (Big 1B-SYM),
rows matched on (molecule, key). Script: [`parity.py`](parity.py).

- **Two-hop generator: exact.** For every molecule the live top 25 equals the offline top 25 in the same order, and
  all 8 placer fields (formula LLR, `gen_h1_z`, `gen_h2`, `parent_modcos`, `parent_n_matched`, `n_routes`,
  `min_parent_rank`, `edit_hops`) have a maximum absolute difference of 0.0.
- **Model code path: exact.** The live model on the offline features gives exactly `train.predict`'s output (0.0).
- **Channel scores:** W13-C1 Head 2 and Head 1 ≤ 3e-5, FLARE v1 and v2 ≤ 3e-6, contrastive ranker ≤ 2e-6, formula
  LLR 0; GLACIER ≤ 1.2e-3 (88% within 1e-4; its known CPU versus GPU tolerance).
- **Not exact, and why:**
  - `sp_neural` differs by a near-constant offset per molecule (median 0.015, max 0.048). The model sees it mainly
    through within-episode z-scores and differences to the rank-1 row, which a constant offset does not change.
  - AnaCross potential (median 0.09): offline, the contexts and relatives were built from the full candidate set,
    including the de novo rows, which do not exist live.
  - The known top 5 differs in 4 of 5 molecules: the live base ranks with the anchor's AnaCross blend (w = 0.25) and
    the offline replay did not. The model therefore sees a slightly different set of known rows live (train-versus-serve
    shift, not a code fault).
  - The prior column is not comparable in the dev trees, which hold only the cube's rows.
  - `log_neutral_mass` is missing in the dev trees (the query table reads `formula/molecules.parquet`, which a
    candidates-only tree does not have); it is present in the full pipeline.
  - On episodes with the same row set, live `p_novel` is within 0.004 of the value computed on the offline features.

Faults found and fixed on the way: the old evaluation-run candidates carry the legacy formula LLR, so the dev trees now
take the cube's Fix 3 value (what the production formula stage writes); offline W13-C1 read the up-to-16-spectra view,
so parity runs feed the same file (`w13c1_spectra_file`, parity only); and live known `sp_neural` included the W13-C1
blend, so the live stage now reads the `combiner_v2` sp before the blend (the scorer.py line).

Parity-only config fields (never in a shipped config; a test checks): `debug_dir`, `emulate_file` (the offline
condition's exclusions for the AnaCross relatives and the two-hop parents), `w13c1_spectra_file`.

## Live verification against the anchor (TIMS Bench 17, Enveda 20; Cond A and Cond B)

Trees ([`make_dev_subset.py`](make_dev_subset.py), tag `v1`): all 17 TIMS Bench plant standards (13 from the offline
`dev_2_3` episodes; 4 more with the answer from the dataset's answers table) and 20 Enveda natural products drawn
with a fixed seed: the two named by the coordinator (ev-4c9bc182f9ef91ea, ev-ff19722b6c496772), 9 with the answer
among the offline generated rows in Cond B, 9 others. Folds 0 to 4 only; 0 held-out molecules. Cond A (`A_noref`):
reference spectra hidden, the answer in the database. Cond B (`B_tier3a`): the answer deleted from the candidates.
Each tree ran once, live, with the two-hop `rank13_cal` config. [`verify_live.py`](verify_live.py) then applies
all four variants to the same live episode tables. The one-hop model (p2_reach v2) sees each episode without its
two-hop rows, which is exactly the offline `p2_reach` episode (the offline query tables differ only in `n_novel`,
which `collate` recomputes). The base is the live list before the placer, which is the `w15_0492_anacross` output
for the tree. Checks: rescoring the run's own model reproduces the live probabilities (max 1.2e-7); the shipped
policy reproduces the run's final lists, and the written `ranked.parquet` top equals them.

Paired MRR difference against the base (the live list before the placer), with a 95% paired cluster bootstrap interval. Joint = (Cond A + Cond B) / 2 per molecule. Enveda Cond B is the clean rerun of the committed code (`sp_pre_w13c1` shift 7e-15, peak RSS 18.1 GB with 6 processes); its numbers equal the first run's. Rows: model (one-hop `reach` = p2_reach v2, `twohop` = p2_twohop v2) and policy.

| Variant | TIMS A | TIMS B | TIMS Joint | Enveda A | Enveda B | Enveda Joint |
|---|---|---|---|---|---|---|
| Base MRR (anchor list) | 0.941 | 0.000 | 0.471 | 0.800 | 0.000 | 0.400 |
| reach rank13_cal | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | -0.0250 [-0.075, +0.000] (rank 1: −1 / +0) | +0.0000 [+0.000, +0.000] | -0.0125 [-0.037, +0.000] |
| reach rank23_strict | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] |
| twohop rank13_cal | +0.0000 [+0.000, +0.000] | +0.1765 [+0.029, +0.353] (rank 1: −0 / +2) | +0.0882 [+0.015, +0.176] | -0.0083 [-0.025, +0.000] | +0.2250 [+0.100, +0.375] (rank 1: −0 / +2) | +0.1083 [+0.042, +0.188] |
| twohop rank23_strict | +0.0000 [+0.000, +0.000] | +0.1176 [+0.029, +0.235] | +0.0588 [+0.015, +0.118] | -0.0083 [-0.025, +0.000] | +0.1750 [+0.075, +0.275] | +0.0833 [+0.029, +0.138] |

**Limit of the live Cond B harness for one-hop rows.** The one-hop generators drop every product that is in the
isomer index, except keys passed as `deleted_keys` (the offline Condition B emulation). The production deep-reach
stage never passes them, and the Cond B trees delete the answer only from the candidates, so live one-hop rows can
never contain the answer here (offline they did for 11 of 20 Enveda and 10 of 13 TIMS Bench molecules). The two-hop
generator does get the emulation (`emulate_file`, parity only). So live Cond B measures two-hop only; for one-hop
Class 3 the evidence is the offline nested OOF. On the hidden test a new answer is not in the index, so production is
not affected. Cond A is a valid live reading for all four variants.

Reading. In Cond A (the answer in the database), `rank23_strict` on one-hop rows changes nothing; `rank13_cal` on
one-hop rows loses one rank-1 answer (ev-4c9bc182f9ef91ea, 1 -> 2); both two-hop variants move ev-ff19722b6c496772
from 2 to 3. TIMS Bench Cond A is 0 for every variant. In Cond B the two-hop rows hold the answer for 8 of 20 Enveda
and 11 of 17 TIMS Bench molecules. With `rank13_cal` the placer puts 7 of the 8 Enveda answers at rank 1 or 2
(2 at rank 1) and 4 of the 11 TIMS Bench answers at rank 1 or 2 (2 at rank 1); the others stay outside the top 25.


## Option off: bit-exact

On the 5-molecule smoke (`smoke_5mol.parquet`, profile `w15_0492_anacross`, CPU, 3 processes), this branch's code
run from a fresh worktree (empty `build/`) and `main` (`f089e9cb`, fresh worktree) give an identical
`submission.csv` and identical stage tables (every column except the timing column `seconds`; NaN equal to NaN). [`bitexact_off_fresh.json`](bitexact_off_fresh.json)
names the branch state as `d13ff12d` plus the uncommitted `C3_KEEP_SP_BASE` flag edit; that edit was committed
unchanged as `a020ce56`, and later commits do not touch the option-off path:
`isomer_rank/ranked.parquet` score and spectral max difference 0.0. Two runs of `main` agree with each other exactly.

A first comparison read 4.3e-6 on `score` because this checkout's own `build/` (left by earlier runs; FLARE
cache and other outputs) differs from a fresh one; the same code from a fresh worktree reads 0.0. With the option
off, no extra array is kept alive either: `fusion.validate_fusion_options` sets `C3_KEEP_SP_BASE` from the option on
every run, and the W13-C1 scorer keeps the pre-blend sp only when it is set. Side finding:
`--set flare_cache=off` did not turn the FLARE cache off in `submission.py` (both runs still read 100% cache hits).


## Kaggle staging (local prepare only, nothing uploaded)

`kaggle_upload.py prepare --profile w16_sub1_c3_placer_twohop` exits 0 and stages 3 new files in the ranker dataset
with exact SHA-256: `c3_placer_sub1_twohop_rank13.json`, `c3_placer_gpu_p2_twohop_v2.pt` (5.5 MB, `5218e474…`) and
`w15_ma1a_joint_rxn_ema.pt` (107.5 MB, `0a2d11eb…`). No new multi-GB dataset is needed. In the notebook the config is
copied to `/tmp/c3_placer/`, so its `$INPUTS/...` names do not resolve beside it there: they resolve through the
unique file-name search under `/kaggle/input` (`live_stage.resolve_file`). This needs exactly one attached dataset
to hold each name; the ranker dataset holds them.

**Install on merge:** `build/w16_c3_sub1_live/c3_placer_gpu_p2_twohop_v2.pt` (5,528,389 bytes, SHA-256 above) into the
main checkout's `build/w16_c3_sub1_live/`, read-only. Also, for the one-hop configs, `c3_placer_gpu_p2_reach_v2.pt`
(5,528,296 bytes, SHA-256 `fa206361ff82b836b5a64648a9b660f84d01385ca0898bd4eed95ed2501bd017`).

## Runtime and memory

Local CPU readings (32-core machine shared with other workers, load 40 to 70; `nice -n 10`, `OMP_NUM_THREADS=1`):

| Run | Parent pool | Retrieval | Beam (workers) | MA-1A pre-rank | Placer step in all | Peak RSS |
|---|---|---|---|---|---|---|
| 5 Enveda, two-hop | 59 to 82 s | 0.7 s | 22 to 24 s (4) | 2 s | 133 to 159 s | 18.1 GB (before the pool was freed) |
| 20 Enveda Cond A, two-hop | 96 s | 3.8 s | 18 s (3) | 6 s | 354 s | 13.7 GB |
| 17 TIMS Bench Cond A, two-hop | 113 s | 4.0 s | 13 s (3) | 17 s | 425 s | 16.0 GB |
| 5 molecules, one-hop only (smoke) | | | | | 15 s | 15.3 GB |

The anchor's live Kaggle commit smoke ran 350.7 s for 10 molecules on 2x T4. Projection for the placer on Kaggle
(4 vCPU, 2x T4; estimates, not measured on Kaggle): one-hop only, about +2 min for 400 molecules and +6 min for
1,000. Two-hop adds the pool build (about 2 min, once), the beam (about 1 to 3 CPU-seconds per molecule: about
2 to 5 min for 400 and 5 to 12 min for 1,000 on 4 workers), the MA-1A pre-rank (on CPU, like the W13-C1 H1 encode: 2 to 17 s for 5 to 20 molecules here, so about 5 to 17 min for
1,000) and Stage-2
scoring of up to 25 more rows per molecule; in all about +10 to +20 min for 400 and +25 to +45 min for 1,000. Peak
RSS stays under about 18 GB of Kaggle's 29 GB. The first Kaggle commit smoke should confirm these numbers.


## Files

- [`make_dev_subset.py`](make_dev_subset.py): builds dev trees (Cond A `A_noref`, Cond B `B_tier3a`) from the
  evaluation runs, restricted to the dev04 cube's rows with the cube's Fix 3 LLR. Folds 0 to 4 only; no held-out
  molecule (checked against `final_slice_t1.txt`: 0 overlap).
- [`run_dev_live.py`](run_dev_live.py): runs the live ranking stage on each tree with a debug config.
- [`parity.py`](parity.py): live versus offline features, sets and the two-hop pool.
- [`verify_live.py`](verify_live.py): both policies applied to the same live predictions, against the base list.
- `verify_v1.json`, `parity_*.json`: the readings.
