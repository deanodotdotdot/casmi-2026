# Kaggle runs and submissions

One folder per kernel version pushed with `python -m deploy.kaggle push`: the dataset manifest it ran with (`manifest.json`), the stage timings (`timing.json`), the kernel log without the notebook boilerplate (`log.txt`) and the `submission.csv` it wrote. Leaderboard scores come from `python -m deploy.kaggle submissions` and are added to the table when a submission has been scored.

| version | pushed (UTC) | code | dataset | input | run | output | submission |
|---|---|---|---|---|---|---|---|
| v1 | 2026-10-23 13:30 | `39eb0da` plus the uncommitted `deploy/` | `mass-spec-pipeline` v1 (549 MB) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 162 s on 4 CPUs (103 s of it building the library index), 2.9 GB peak RSS | 400 molecules, 2–25 guesses each; equal to `python -m ms.submit` run locally on the same file | submitted from the website (the API's `competitions submit` returned 403); **public score 0.219**, submission 57563032 (`submissions.csv`); the best team scored 0.504 that day |
| v2 | 2026-10-27 03:00 | `fec3ca9` (`predict.run --method cosine_padded`: exact cosine library search over the 2,231,189 cleaned spectra, 5 ppm formula fill) | `mass-spec-pipeline` v2 (1,452 MB: `library.parquet` 1,318 MB, `pool.parquet`, `code/`, RDKit wheels) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 3,018 s on 4 CPUs, of which 2,987 s loading the library through the input mount (4 s locally) and 15 s searching | 400 molecules, 1–25 guesses each (mean 23.7); MRR 1.0 on the placeholder's answer key, as locally | `competitions submit` from the CLI worked; submission 57688042, **public score 0.169** |
| v3 | 2026-10-27 03:53 | `fec3ca9` (`predict.run --method router`: `cosine_padded` when the best cosine reaches 0.7, otherwise the 5 ppm formula window first); the notebook now copies the parquet files to local disk before reading | `mass-spec-pipeline` v2, unchanged | the same placeholder | 88 s on 4 CPUs: 29 s copying the library, 23 s loading and indexing it, 16 s searching | 400 molecules, 1–25 guesses each (mean 23.7); MRR 1.0 on the placeholder's answer key | submission 57688156, **public score 0.160** |
| v4 | 2026-10-30 00:52 | `85ab34b` (`predict.run --method merge`, S0: library hits with a mean cosine of at least 0.7 first, then `final30`'s 5 ppm window over tiers A and B by the adduct-weighted mean of its cosines with tier B times 0.6, then the other hits, a 10 ppm fill) | `mass-spec-pipeline` v3 (6,408 MB: `library.parquet` 1,320 MB, `pool.parquet` tiers A and B 2,169 MB, `pool_A_embeddings.npy` 2,336 MB, `ranker.pt` 425 MB, `pool_A.parquet`, the key index, `code.zip`, RDKit wheels) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 1,380 s on 4 CPUs: 75 s copying 6.3 GB to `/tmp`, 31 s loading the library, 192 s embedding the query spectra, 1,034 s for the windows (511 s fingerprinting 2,793,335 tier-B rows on 4 processes, 490 s of the structure encoder), 17 s for the lists | 400 molecules, 25 guesses each; MRR 1.0 on the placeholder's answer key | submission 57788227, **public score 0.243** |
| v5 | 2026-10-30 01:21 | `85ab34b` (`--method merge_tierA`, S1: S0 on tier A only) | v3, unchanged | the same placeholder | 416 s: 125 s copying, 20 s loading the library, 225 s embedding the query spectra, 1 s for the windows, 15 s for the lists | 400 molecules, 5–25 guesses each (mean 24.6); MRR 1.0 | submission 57788782, **public score 0.233** |
| v6 | 2026-10-30 01:33 | `85ab34b` (`--method merge_nolib`, S3: S0 without the library) | v3, unchanged | the same placeholder | 1,523 s: 124 s copying, 241 s embedding the query spectra, 1,119 s for the windows (511 s fingerprints, 575 s encoder) | 400 molecules, 25 guesses each; MRR 0.900 on the placeholder (no library) | submission 57789112, **public score 0.225** |
| v7 | 2026-10-30 02:01 | `85ab34b` (`--method merge_random`, S2: S1 with the window in a seeded random order) | v3, unchanged | the same placeholder | 315 s: 60 s copying, 19 s loading the library, 193 s embedding the query spectra (computed, not used by the random order), 15 s for the lists | 400 molecules, 5–25 guesses each (mean 24.6); MRR 1.0 | submission 57789610, **public score 0.104** |
| v8 | 2026-10-30 03:28 | `d3840a0` (`--method merge_prior`, S4: S0 with the window, tier A within 10 ppm and tier B within 5 ppm, ordered by z(score) + 0.15 · pop, pop = log1p(PubMed articles) + log1p(patents) of the candidate's pool row) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v1 (24 MB: `code.zip`, `merge_params.json`, `pool_counts.parquet`; the kernel reads the code, the parameters and the counts from it) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 1,592 s on 4 CPUs: 157 s copying 6.3 GB to `/tmp`, 20 s loading the library, 240 s embedding the query spectra, 1,137 s for the windows (556 s fingerprinting 2,793,335 tier-B rows, 546 s of the structure encoder, 5.5 s for the prior's order), 17 s for the lists | 400 molecules, 25 guesses each; MRR 1.0 on the placeholder's answer key (the first guess as S0's for all 400) | submission 57791784, **public score 0.253** |
| v9 | 2026-10-31 12:49 | `bbbb5f3` (`--method merge_rerank`, S5: S4's order with its first 100 candidates re-ranked by XGBoost `rank:ndcg` trees over the candidate features, a MetFrag-style fragmentation feature among them; `docs/merges/merge_reranker.md`) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v2 (`code.zip` with `fragments.py`, `rerank.py` and the model JSON, `merge_params.json`, `pool_counts.parquet` with `n_taxa`) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 1,009 s on 4 CPUs (`v9/log.txt`): the stages as S4's, then 39,408 candidates fragmented in 20 s on 4 processes and the trees in 1.2 s | 400 molecules, 25 guesses each; MRR 0.9975 on the placeholder's answer key (hit@1 0.995: two leaders at cosine 1.0 moved to second place, as in the dry run) | submission 57839390, **public score 0.280** |
| v10 | 2026-11-02 05:20 | `b25d359` (`--method merge_rerank_frag2`: S5 with the frag2 scorer's 22 same-formula fragment features appended to the re-ranker, refit as S5 was; `results/rankers/frag2/README.md`) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v3 (`code.zip` with `predict/scorers/frag2.py`, `frag2_losses.json` and `rerank_model_frag2.json`) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 1,751 s on 4 CPUs (`v10/log.txt`; `predict.run` 1,582 s, of which 1,179 s the windows): frag2 fragmented the 39,408 candidates in 37 s and scored them in 50 s | 400 molecules, 25 guesses each; MRR 0.99625 on the placeholder's answer key (hit@1 0.9925), as in the dry run | submission 57897146, **public score 0.325** |
| v11 | 2026-11-02 06:16 | `b0ebc60` (`--method merge_rerank_analogue`: S5 with the analogue scorer's 12 columns in the re-ranker, analogue propagation through a shift-aware library search; `results/rankers/analogue/README.md`) | `mass-spec-pipeline` v3, unchanged, `mass-spec-code` v4 (`code.zip` with `predict/scorers/analogue.py` and `rerank_model_analogue.json`), plus `mass-spec-analogue` v1 (18.5 MB: `analogue_structures.parquet`, the library molecules' Morgan fingerprints) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 1,679 s on 4 CPUs (`v11/log.txt`), on a slower machine than v9's (the library index 34.4 s against 12.7 s, the windows 1,087 s against 724 s); 132.9 s of it in the analogue scorer (`v11/timing.json`) | 400 molecules, 25 guesses each; MRR 0.99875 on the placeholder's answer key (hit@1 0.9975), as in the dry run | submission 57898764, **public score 0.320** |
| v12 | 2026-11-02 07:20 | `629e081` (`--method merge_rerank_mist`: S5 with the mist scorer's 10 columns in the re-ranker, MIST 2026 `mist_msg_aug` fingerprint predictions per candidate formula; trees trained on the leakage-clean molecules; `results/rankers/mist/README.md`) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v5 (`code.zip` with `predict/scorers/mist/` and `rerank_model_mist.json`) and the private `mass-spec-mist` v1 (`mist_msg_aug.ckpt`, 289 MB) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 1,654 s on 4 CPUs (`v12/log.txt`): S5's stages, plus 113.8 s in the mist scorer (21.4 s in the dry run on this laptop at 4 CPUs) | 400 molecules, 25 guesses each; MRR 0.995 on the placeholder's answer key (hit@1 0.99, as in the dry run) | submission 57900406, **public score 0.285** |
| v13 | 2026-11-02 08:29 | `692a099` (`--method merge_rerank_frag2_glacier`: S5 with frag2's 22 features and GLACIER's simulated-spectrum cosines (the MassSpecGym release checkpoint, same-formula candidates among S4's first 40, 35 eV) appended to the re-ranker, the trees trained on GLACIER-leakage-clean molecules; `results/rankers/glacier/README.md`; v11 and v12 are the sibling branches' kernels) | `mass-spec-pipeline` v3, unchanged, `mass-spec-code` v6 and `mass-spec-glacier` v1 (the 54 MB checkpoint) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 3,513 s on 4 CPUs (`v13/log.txt`; `predict.run` 3,445 s: 1,127 s the windows, 1,935 s GLACIER for 14,921 simulations at 129 ms each, 49 s frag2) | 400 molecules, 25 guesses each; MRR 0.99125 on the placeholder's answer key (hit@1 0.9825), as in the dry run | submission 57903641, **public score 0.342** |
| v14 | 2026-11-02 16:44 | `ff1fb63` (`--method merge_rerank_combined3`: S5 with frag2's 22, GLACIER's 7 and analogue's 12 columns (analogue scorer version 2, the rows taken as cleaned) in one re-ranker, 70 features, trained on GLACIER's 699 clean tier-2 molecules; `results/rankers/combined3/stack.md`) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v7, `mass-spec-glacier` and `mass-spec-analogue` | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 3,334 s on 4 CPUs (`v14/log.txt`): GLACIER 1,732 s, analogue 134 s, frag2 45 s | 400 molecules, 25 guesses each; MRR 1.0 on the placeholder's answer key | submission 57916895, **public score 0.359** |
| v15 | 2026-11-03 09:29 | `90baba1` (`--method merge_rerank_combined3_regroup_top300`: combined3's re-ranker trained with tier 2's regrouped lists as extra class-2 queries at 20 % of the class-2 weight, counts resampled, on S4's first 300 keys (keep 350), GLACIER on the same-formula groups among the first 100, one guess per metric key; S1 of `results/rankers/scope/README.md`; the code is main's `be8f73e`, the commit adds the pre-push records) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v8 (`results/rankers/combined3_regroup_top300/upload_code.log`), `mass-spec-glacier` v1 and `mass-spec-analogue` v1, unchanged | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 5,857 s on 4 CPUs (`v15/log.txt`; `predict.run` 5,779 s): 51 s copying, 194 s embedding the query spectra, 967 s the windows, GLACIER 4,083 s for 37,565 simulations at 108.0 ms each, analogue 169 s, frag2 130 s, fragments 99 s | 400 molecules, 25 guesses each; MRR 1.0 on the placeholder's answer key, as in the dry run; the first guess equals the dry run's for all 400, and 158 lists differ from it below rank 1 (`results/rankers/combined3_regroup_top300/kernel_vs_dry_run.json`) | submission 57945146, **public score 0.387** |
| v16 | 2026-11-04 03:59 | `e5f7cf6` (`--method merge_rerank_combined3_regroup_top300_poolstruct`: S1's recipe (v15) with the 22 `poolstruct` structure-prior columns appended to the re-ranker, NP-likeness with its rank, z and gap, the SA score, counts and ratios of the candidate's own structure; the trees `rerank_model_combined3_regroup_top300_poolstruct.json`, md5 `e6096eb05176ecee6cea62aab70e0080`; `results/rankers/poolprior/README.md`; the commit adds a log line naming the Contrib models' paths, nothing else of `predict/` differs from main's `c3324c9`) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v9 (`results/kaggle/poolstruct_attempts/upload_code.log`), `mass-spec-glacier` v1 and `mass-spec-analogue` v1, unchanged | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 5,870 s on 4 CPUs (`v16/log.txt`; `predict.run` 5,790 s): 200 s embedding the query spectra, 965 s the windows, GLACIER 4,062 s for 37,565 simulations at 107.5 ms each, analogue 136 s, frag2 123 s, fragments 99 s, poolstruct 64 s, the trees 92 s | 400 molecules, 25 guesses each; MRR 1.0 on the placeholder's answer key; no local dry run (the kernel was the dry run, the user's decision after two local attempts: `poolstruct_attempts/`) | submission 57972932, **public score 0.404** |
| v17 | 2026-11-04 23:40 | `25e777a` (`--method merge_rerank_combined3_regroup_top300_poolstruct_tierc`: P (v16) unchanged plus tier C, the GNPS multiplex synthesis libraries' 72,256 structures in no pool row added to the 5 ppm window at factor 1.0, embedded on the fly, read by the trees as undocumented tier-A rows (`predict/merge.py` step 4b); a probe of the hidden test's class 3, `results/rankers/tierc/README.md`) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v10 (`tierc_attempts/upload_code.log`), `mass-spec-glacier` v1, `mass-spec-analogue` v1 and the new `mass-spec-tierc` v1 (`tierc.parquet`, 1.9 MB, md5 `26433c32eb24fd6fc1210c778a20252d`) | placeholder `test.parquet`: 1,213 spectra, 400 molecules | 7,008 s on 4 CPUs by the notebook's timer (`v17/log.txt`; 7,019 s on Kaggle's log stamps, `v17/log_records.json`; `predict.run` 6,941 s): 243 s embedding the query spectra, 1,122 s the windows (1,361 tier-C rows in 1.3 s), GLACIER 4,948 s for 37,563 simulations at 131.7 ms each, analogue 143 s, frag2 137 s, fragments 107 s, poolstruct 71 s, the trees 90 s | 400 molecules, 25 guesses each; MRR 1.0 on the placeholder's answer key; the local dry run (MRR 1.0, 1,078 s) has the same first guess for all 400 and the same list for 253 (`tierc_attempts/kernel_vs_dry_run.json`) | submission 58005366, **public score 0.401** |
| v20 | 2026-11-06 16:40 | `750272f` (`--method merge_rerank_combined3_regroup_top300_poolstruct_t1`: P (v16) with one thing changed, the trees `rerank_model_combined3_regroup_top300_poolstruct_t1.json` (sha256 `b3b0619b…d5f42f`), gap-crossfit2's recipe with no fold held out, fitted on tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules; `results/gap/final/README.md`; the variant was registered for the submission by commit `5b38ff5` on the branch `lab/gap-final`, from the worktree `/home/dean/mass-spec-gap-final`; both are gone since 7 November 2026 and the variant is registered on `main` in `predict/merge_params.json`; the branch `lab/gap-final` was closed on 7 November 2026 and its tip kept as the tag `archive/lab-gap-final` (`results/lab/worktree_cleanup_2026-11-07.md`)) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v13 (`gap_final_attempts/upload_code.log`), `mass-spec-glacier` v1 and `mass-spec-analogue` v1, unchanged | placeholder `test.parquet`, its 40-molecule subset predicted (130 spectra), the other 360 padded | 635 s on 4 CPUs by the notebook's timer (`v20/log.txt`; `predict.run` 560 s): 70 s copying, 20 s embedding the query spectra, 109 s the windows | 400 molecules, valid format; 25 guesses for each of the 40 predicted, MRR 1.0 on their answers (hit@1 1.0); no dev reading of its own, no local dry run | submission 58064031, **public score 0.420** |
| v21 | 2026-11-06 21:35 | `d4604aa` (`--method merge_rerank_combined3_regroup_top300_poolstruct_t1_rollup`: the champion's variant (v20) with the trees `rerank_model_combined3_regroup_top300_poolstruct_t1_rollup.json` (sha256 `127ba647…310691`): gap-final's recipe on the 92 columns plus glacier2's 17, isdb's 7 and adductfit's 23, monotone constraints on 78 columns, five seeds averaged (3,600 trees); the scorers glacier2, isdb and adductfit in the variant's `extra` list; `results/rollup/README.md`; registered on branch `lab/rollup` only) | `mass-spec-pipeline` v3, unchanged, plus `mass-spec-code` v14 (`rollup_attempts/upload_code.log`), `mass-spec-glacier` v1, `mass-spec-analogue` v1 and the new `mass-spec-isdb` v1 (242.6 MB: ISDB's CFM-ID 4 predictions for the pool's LOTUS tier-A rows, `rollup_attempts/upload_isdb.log`) | the placeholder's 40-molecule subset (130 spectra; the other 360 molecules get the fallback row) | 734.1 s by the notebook's timer on CPU (`predict.run` 668.2 s): features 474.5 s, GLACIER 332.6 s (4,159 simulations at 78.9 ms, plus glacier2's 100 at 73.9 ms), analogue 40.4 s, isdb 64.1 s (the index read through the input mount), glacier2 9.5 s, adductfit 4.9 s, poolstruct 9.0 s, the 3,600 trees 10.3 s | valid rows for all 400 molecules, 25 guesses for each of the 40 predicted ones; MRR 1.0 (hit@1 1.0) on their answers | submission 58070105 at 21:50:40 UTC, the user's authorised submission of 6 November 2026; **public 0.418** (COMPLETE at the 23:51:52 UTC poll): −0.002 against the champion's 0.420, inside the board's 0.03 noise floor; the champion and the finals are unchanged |
| v22 | 2026-11-07 04:40 | `962229d` (`--method merge_rerank_combined3_regroup_top300_poolstruct_t1_class3_mass_feasible`: the champion (v20) plus the frozen class-3 channel with precursor-compatible references (20 from depth 1,000, cap 300, threshold 0.02, insertion slots 2/5/10); `results/c3_followups/README.md`; submitted by the Codex session, `v22/README.md`) | `mass-spec-code` v15, the other datasets unchanged (`v22/code_manifest.json`) | the placeholder's 40-molecule subset | `v22/timing.json`, `v22/log.txt` | valid rows for all 400 molecules; MRR 1.0 on the 40 (`v22/placeholder_gate.json`) | submission 58079714 at 04:53:22 UTC, the user's authorised submission of 7 November 2026; **public 0.414**: −0.006 against the champion's 0.420, inside the noise floor; the champion unchanged |

Environment of the v1 run (`v1/log.txt`): Python 3.13.15, numpy 2.1.3, pandas 2.3.3, pyarrow 23.0.1, scipy 1.16.3, torch 2.11.0 (CPU), no RDKit in the image, so RDKit 2026.03.3 was installed from the dataset's wheel. Inputs were mounted at `/kaggle/input/competitions/<slug>/` and `/kaggle/input/datasets/<user>/<slug>/`.

## What v2 and v3 say about the hidden test

The two methods differ only on molecules whose best library cosine is below 0.7, and the benchmark gives their
per-class scores (tier 1, `results/benchmark/*_t1_*.per_molecule.csv`): on class-1 molecules with at least one
reference `cosine_padded` 0.887 and `router` 0.840; on class 2 (the answer hidden from the library, in the pool for
61 %) 0.104 and 0.171. Writing the public score as p1 × (class-1 score) + p2 × (class-2 score), the two leaderboard
numbers give p1 about 0.19 and p2 about 0, with a difference of 0.009 that is within the noise of a public subset,
so p2 is anywhere from 0 to about 0.3 and p1 from 0.16 to 0.19. What is robust:

- **About one test molecule in six is found by library search at all.** Everything the first pipeline's library
  component and these two submissions score comes from those molecules.
- **The 5 ppm formula window over COCONUT plus the library adds nothing measurable.** The hidden molecules are
  either outside that pool (in PubChem only, or in nothing) or lost in its windows. The pool has to grow to PubChem's
  natural-product-like part before any class-2 method can be measured on the leaderboard.
- **The first pipeline's 0.219 against 0.169 here** is its fingerprint MLP: about 0.05 of score from the five
  sixths of molecules the library misses, roughly 0.06 per such molecule. A weak ranker, but more than the fill.
- A library-search ceiling: with p1 about 0.19 and a perfect class-1 method, the library side can add at most about
  0.02 to the public score. The score is in class 2 and class 3.

Caveats: the public score may be computed on a subset of the test; class-1 molecules whose references are too
sparse or too different in condition to reach 0.7 are counted in p2 here, so p1 is a lower bound on "has public
spectra"; the per-class numbers are tier-1 benchmark values, not the test's.

The v2 run (`v2/log.txt`) saw the same image plus numba 0.61.2, so the matching loop compiled; RDKit was installed from the wheel again. Kaggle extracts `code.zip` into a `code/` directory on upload, and the notebook copies it to `/kaggle/working` before importing. The 50-minute library load is the one thing to fix in this packaging: the kernel from v3 on copies the parquet files to local disk before reading them, and the record of that run says whether the mount was the cause.

The v4 to v7 runs (`v4/log.txt` to `v7/log.txt`) saw Python 3.13.15, numpy 2.1.3, pandas 2.3.3, pyarrow 23.0.1, scipy
1.16.3, numba 0.61.2 and torch 2.11.0+cpu, and no RDKit, so the wheel was installed again. Kaggle's 4 CPUs are 10 to 20
times slower than the laptop's dry run on this work (`results/kaggle/dry_run.json`: merge 154.8 s, merge_nolib 72.7 s),
mostly in the tier-B fingerprints and the structure encoder; the slowest kernel, 1,523 s, is far inside the 9 hours. The
kernels copy the data to `/tmp` (1,126 GB free there), so the outputs hold only the submission, the timing and the code.
The four submissions were made in the authorised order (S0, S1, S3, S2), each once; the next kernel was pushed while the
previous submission was being scored, and each `submit` named its kernel version.

## The readings of 29 October 2026

The four public scores (`submissions.csv`): S0 `merge` **0.243**, S1 `merge_tierA` **0.233**, S3 `merge_nolib` **0.225**,
S2 `merge_random` **0.104**. S0 is the best public score of the project (the first pipeline 0.219, `cosine_padded` 0.169,
`router` 0.160), and the ranker alone (S3) already beats every earlier submission. Differences below about 0.03 are not
legible on the public subset (the two earlier probes differed by 0.009, and that was noise). The benchmark's expectation
of each difference is from `results/merge/build.json` (`results/merge/README.md`, "The method end to end": the paired
differences per class, and "What the leaderboard readings should show"), written with the test's shares p1 (class 1), p2A
(class 2, answer in tier A), p2B (class 2, answer only in tier B), class 3 at 0; tier 1's value first, tier 2's in brackets.

| reading | leaderboard | benchmark: the 20/40/40 mix at a tier-B share of 0 | benchmark, per class | legible |
|---|---|---|---|---|
| S0 − S1 (the tier-B share) | **+0.010** | −0.007 (−0.002) | −0.013 (−0.004) × p1 − 0.004 (−0.004) × p2A + 0.148 × p2B | no |
| S1 − S2 (the ranker over a random order, tier A) | **+0.129** | +0.185 (+0.170) | +0.165 (+0.055) × p1 + 0.378 (+0.394) × p2A | yes |
| S0 − S3 (the library's net value) | **+0.018** | +0.014 (+0.049) | +0.104 (+0.315) × p1 − 0.017 (−0.034) × (p2A + p2B) | no |

What each says, by the table of `docs/merges/merge_build.md` section 0:

- **S0 − S1 = +0.010: the tier-B share is not legible, and tier B costs nothing visible.** The benchmark at a share of 0
  expects −0.007 (tier 1) to −0.002 (tier 2); the reading is on the positive side, as a test with some tier-B class-2
  molecules would make it ((0.010 + about 0.004 of the prior's cost at p1 0.19 and p2A 0.28) / 0.148 suggests p2B near
  0.1), but the noise floor of 0.03 covers p2B from 0 to about 0.3. The prior's cost did not show; S0 stays the candidate.
- **S1 − S2 = +0.129: the ranker works on the hidden test.** With p1 about 0.19 (the earlier probes), the class-1 part is
  about +0.03 (tier 1) or +0.01 (tier 2), which leaves +0.10 to +0.12 for class 2: p2A about 0.26 to 0.30 at the
  benchmark's per-molecule gain of 0.38 to 0.39, and more if the gain on the test is smaller. So roughly a quarter to a
  third of the test is class 2 with its answer in tier A, where the ranker's order is worth several times a random
  one. S2 itself (0.104) is below `cosine_padded`'s 0.169: the random order wastes the tier-A window, and the library's
  hits below the cutoff go behind it, where `cosine_padded` listed every hit first.
- **S0 − S3 = +0.018: the library's net value is small and positive, not legible.** It sits on tier 1's expectation
  (+0.014; with p1 about 0.19 and class 2 about 0.4, +0.104 × 0.19 − 0.017 × 0.4 is about +0.013), below tier 2's
  (+0.049), as the probes' "one test molecule in six found by the library" implies. It is not near zero either, so it
  gives no reason to raise the cutoff; a higher cutoff trades class 1 for class 2 and the reading cannot say which way
  pays.

The finals to keep on Kaggle are S0 and S1, as decided. The caveats of the earlier readings hold: the public score may be
a subset of the test, and the per-class benchmark values are tier-1 and tier-2 numbers, not the test's.

## The reading of 30 October 2026 (S4, `docs/merges/merge_prior.md`)

The public score of S4 `merge_prior` is **0.253** (`submissions.csv`), the project's best: S4 − S0 = **+0.010**. The
benchmark's expectation is in `results/merge/README.md`, "S4 `merge_prior` end to end" (from `results/merge/prior.json`):
paired over the same molecules, S4 − S0 is +0.043 on tier 1's 20/40/40 mix and +0.044 on tier 2's at a tier-B share
of 0, and per class +0.037 (+0.022) × p1 + 0.085 (0.097) × p2A + g × p2B (tier 1 first, tier 2 in brackets; g, the
prior's effect where the answer is a tier-B structure, unmeasured). With p1 about 0.19 and p2A about 0.26 to 0.30 (the
readings above) that is about +0.03, and +0.08 to +0.09 with the np slice's per-class gains (+0.076 on class 1,
+0.257 on class 2).

| reading | leaderboard | benchmark: 20/40/40 mix at a tier-B share of 0 | benchmark, per class, at p1 0.19 and p2A 0.26 to 0.30 | legible |
|---|---|---|---|---|
| S4 − S0 (the documentation prior and tier A at 10 ppm) | **+0.010** | +0.043 (+0.044) | about +0.03 (tiers 1 and 2), +0.08 to +0.09 (the np slice) | no |

What it says:

- **The prior is not legible on the public subset, and it gained less than every benchmark reading predicts.** +0.010
  is below the 0.03 noise floor, so the reading is consistent with anything from a small loss to about +0.04; it sits
  at or below the low end of the expectation (+0.03 from the tiers' per-class gains) and well below the np slice's
  +0.08 to +0.09 and the public pipeline's +0.098 for the same step (0.358 to 0.456, `docs/merges/merge_prior.md`). With
  class 1's part about +0.007 (+0.037 × 0.19), the class-2 part is about +0.003: at p2A 0.26 to 0.30 a per-molecule
  gain near 0.01, against the benchmark's 0.085 to 0.097, although the noise allows up to about 0.1.
- **Why the benchmark can overstate it**: the benchmark's answers are library molecules, documented by construction
  (the brief's caveat); the test's class-2 answers are structures without public spectra, often less documented, and
  a tier-B answer (p2B, unmeasured) is pushed down by documented decoys. Our pop also differs from the public
  pipeline's: PubMed articles plus PubChemLite's patents, where theirs counts PubChem substance records, which every
  depositing natural-product database adds to and patents do not.
- S4 is the best public score and its benchmark reading is positive on every condition of both tiers; which two
  submissions to keep as finals stays the user's decision (S0 and S1 by `docs/merges/merge_build.md`). Exactly one
  submission was made for S4, and it did not error.

## The reading of 31 October 2026 (S5, `docs/merges/merge_reranker.md`)

The public score of S5 `merge_rerank` is **0.280** (`submissions.csv`), the project's best: S5 − S4 = **+0.027**, S5 − S0 =
**+0.037**. The benchmark's expectation is in `results/merge/README.md`, "The tree re-ranker and the fragmentation
feature" (from `results/merge/reranker.json`): paired over the same molecules, S5 − S4 is +0.018 [+0.015, +0.022] on
tier 1's 20/40/40 mix (end to end +0.019) and +0.042 [+0.038, +0.045] on tier 2 out of fold; per class on tier 1
−0.011 × p1 + 0.051 × p2A + 0.025 × p2B (class 1, class 2 in tier A, the re-tiered would-be-B gain), +0.109 on tier 2's
class 2 out of fold, and +0.068 on the np slice's mix. With p1 about 0.19 and p2A about 0.26 to 0.30 that is about
+0.01 to +0.03 on the board, up to +0.05 with the np slice's per-class gains. The expectation rule of
`docs/merges/merge_reranker.md` section 4 held on every item before the submission, and the review of the build found no
defect that would change a reading (`results/merge/README.md`, choices 81 to 83).

| reading | leaderboard | benchmark: 20/40/40 mix | benchmark, per class, at p1 0.19 and p2A 0.26 to 0.30 | legible |
|---|---|---|---|---|
| S5 − S4 (the re-ranker and the fragmentation feature) | **+0.027** | +0.018 (tier 1), +0.042 (tier 2 out of fold) | +0.01 to +0.03 (the tiers), up to +0.05 (the np slice) | just under the 0.03 floor |
| S5 − S0 | **+0.037** | +0.060 (tier 1) | | yes |

What it says:

- **The re-ranker transferred.** +0.027 sits at the top of the per-class expectation and above tier 1's paired
  reading, unlike the prior (+0.043 on the benchmark, +0.010 on the board). With class 1's part about −0.002 (−0.011 ×
  0.19), the class-2 part is about +0.03: at p2A 0.26 to 0.30 a per-molecule gain near 0.1, between tier 1's +0.051 and
  tier 2's +0.109. The difference against S0, +0.037, is above the noise floor.
- **What carried it**, from the benchmark's permutation importances: S4's own rank first, then the PubMed term of the
  prior and the ranker score, then the library rank and the fragmentation features; the fragmentation feature alone is
  worth about +0.005 out of fold. The membership features were excluded by design, and the re-tiered groups gained
  (+0.097 would-be A, +0.025 would-be B), so this gain is not the benchmark's library-molecule artefact.
- **Class 1 gives a little back** (tier 1 −0.011, the np slice −0.045, two placeholder leaders at cosine 1.0 moved to
  second place): the brief's 2:1 class weighting chose this. A guard keeping very high-cosine leaders first, and a
  tier-blind model, are the two fixes recorded for a later round.
- Exactly one submission was made for S5, after the review, and it did not error. The finals to keep stay the
  user's decision; S5 is the best public score.

## The reading of 2 November 2026 (submission 1 of the isomer rankers: S5 + frag2, `results/rankers/frag2/README.md`)

The public score of `merge_rerank_frag2` (S5 with frag2's features) is **0.325** (`submissions.csv`, submission 57897146),
against S5's 0.280: **+0.045**, the project's best and above the 0.03 noise floor. It was submitted whatever the
benchmark said (the user's decision); the benchmark said (`results/rankers/frag2/stack.md`, paired against S5 shipped on
tier 1): class 1 +0.009 [+0.005, +0.014], class 2 +0.017 [+0.013, +0.023] (would-be A +0.015, would-be B +0.040), the
regrouped would-be-B class 2 +0.076 [+0.059, +0.093], the 20/40/40 mix +0.009 [+0.006, +0.012]; tier 2 out of fold +0.007.

| reading | leaderboard | benchmark per class, at p1 0.19, p2A 0.26 to 0.30 | legible |
|---|---|---|---|
| S5 + frag2 − S5 | **+0.045** | +0.006 + 0.076 × p2B (about +0.01 to +0.03 for p2B 0.1 to 0.3) | yes, just |

What it says:

- **The fragment evidence transferred, and more than the benchmark expected.** Class 1 and class 2 in tier A explain
  about +0.006; the rest needs either a large tier-B share (p2B near 0.5, against the earlier readings' 0 to 0.3) or a
  larger per-molecule gain on the hidden test's timsTOF natural products than on the benchmark's library molecules. The
  regrouped would-be-B reading (+0.076), where the documentation prior no longer carries the answer, is the closest
  benchmark analogue of the hidden test's undocumented molecules, and fragments help most there.
- The kernel took 1,751 s, frag2 under 90 s of it; the placeholder's MRR equals the dry run's (0.99625).

## The reading of 2 November 2026 (S5 + the analogue scorer, `results/rankers/analogue/README.md`)

The public score of `merge_rerank_analogue` is **0.320** (`submissions.csv`, submission 57898764): **+0.040 over S5**
(0.280). The benchmark's expectation is in `results/rankers/analogue/stack.md` (the stacked test, paired against the
shipped S5 over the same molecules): tier 1's 20/40/40 mix +0.029 [+0.025, +0.033], class 1 +0.056, class 2 (tier A)
+0.045, the regrouped would-be-B molecules +0.077 [+0.058, +0.101]; tier 2 out of fold +0.023 over the base refit.
Per class, with S5's reading's p1 about 0.19 and p2A about 0.26 to 0.30, that is 0.056 × 0.19 + 0.045 × (0.26 to 0.30) =
+0.022 to +0.024, plus 0.077 × p2B for the tier-B answers.

| reading | leaderboard | benchmark: 20/40/40 mix | benchmark, per class, at p1 0.19 and p2A 0.26 to 0.30 | legible |
|---|---|---|---|---|
| (S5 + analogue) − S5 | **+0.040** | +0.029 (tier 1), +0.023 (tier 2 out of fold) | +0.022 to +0.024, plus 0.077 × p2B | yes |

What it says:

- **The analogue evidence transferred, and above the tables' mix.** If the per-class readings hold, the board's +0.040
  asks for p2B near 0.2 (0.016 to 0.018 / 0.077): about a fifth of the hidden molecules with answers in tier B, where
  the documentation prior and the tier-B factor bury the answer and the analogue terms do not depend on documentation
  (alone, `analogue_ap` has MRR 0.397 on the regrouped would-be-B molecules against S5's 0.177: `report.md`).
- **What carries it**: the candidate's standing among its rivals, `analogue_gap` and `analogue_rank`, the second and
  fourth features of the re-ranker by permutation after `s4_rank` (`results/rankers/analogue/stack_importances.json`).
- The same day the sibling branch `ranker-isomer` submitted `merge_rerank_frag2` (S5 + same-formula fragment features)
  at 0.325 (`submissions.csv`, 57897146). The two scorers' columns have not been stacked together; whether they add is
  the next measurement.
- Exactly one submission was made for this scorer, as the brief required; it did not error.

## The reading of 2 November 2026 (S5 + mist, `results/rankers/mist/README.md`)

The public score of `merge_rerank_mist` (S5's re-ranker retrained with the mist scorer's columns, MIST 2026 `msg_aug`)
is **0.285** (`submissions.csv`): new − S5 = **+0.005**. The benchmark's expectation (`results/rankers/mist/stack.md`,
read on the 1,477 tier-1 molecules MIST never saw, the trees trained on the 622 clean tier-2 ones): stacked − S5 shipped
+0.0063 [+0.0028, +0.0097] at 20/40/40, class 2 +0.0103 [+0.0041, +0.0165], the regrouped would-be-B molecules +0.0257
[+0.0125, +0.0395]; tier 2's out-of-fold stacked − base −0.0038 [−0.0094, +0.0016].

| reading | leaderboard | benchmark: 20/40/40 mix (tier 1, clean) | legible |
|---|---|---|---|
| new − S5 (the mist columns in the re-ranker) | **+0.005** | +0.006 | no (below the 0.03 floor) |

What it says:

- **It moved the board as little as the benchmark said it would.** +0.005 matches the clean tier-1 reading (+0.006) and
  is far inside the noise floor; it is no evidence for or against MIST beyond "small".
- **The kernel fed the scorer raw spectra.** Kernel v12 ran before the harness fix 9aa8e66: on Kaggle the extra scorers
  got test.parquet's raw rows, while the benchmark tables (and so the trees) used cleaned query rows. The mist scorer
  uses the rows as given and applies only MIST's own featurization (top 60 peaks, square-root intensities, subformula
  assignment), so on the hidden test it read differently prepared spectra than in training. How much that cost is not
  measured.
- The other scorers submitted the same day read 0.325 (frag2) and 0.320 (analogue) on their own branches.

## The reading of 2 November 2026 (submission 2 of the isomer rankers: S5 + frag2 + GLACIER, `results/rankers/glacier/README.md`)

The public score of `merge_rerank_frag2_glacier` is **0.342** (`submissions.csv`, submission 57903641), against
submission 1's 0.325 (S5 + frag2): **+0.017**, and against S5's 0.280: +0.062. It was submitted whatever the benchmark
said (the user's decision).

The benchmark said, on the 1,875 tier-1 molecules GLACIER cannot have seen (the trees trained on tier 2's 699 clean
molecules; `results/rankers/glacier/stack.md`):
- frag2 + glacier − S5 shipped: class 1 +0.060, class 2 +0.072 [+0.062, +0.082], 20/40/40 +0.041;
- frag2 + glacier − frag2 alone on the same molecules: class 1 +0.050, class 2 +0.056, 20/40/40 +0.033;
- tier 2 out of fold, frag2 + glacier − frag2 alone: +0.006.

| reading | leaderboard | benchmark (clean tier 1), per class at p1 0.19, p2A 0.26 to 0.30 | legible |
|---|---|---|---|
| (S5 + frag2 + GLACIER) − (S5 + frag2) | **+0.017** | about +0.025 (0.050 × p1 + 0.056 × p2 for p2 0.26 to 0.30), more with tier B | no (below 0.03) |
| (S5 + frag2 + GLACIER) − S5 | **+0.062** | about +0.03 to +0.04 | yes |

What it says:

- **GLACIER added on top of frag2, in the expected direction, by less than clean tier 1 predicts.**
  - Clean tier 1 predicts +0.025 or more; the board gave +0.017.
  - The +0.017 is under the 0.03 floor, so on its own it is not legible.
  - Tier 2's out-of-fold gain was only +0.006: GLACIER helps the timsTOF tier more than the other instruments.
- **Against S5 the two isomer scorers together are legible, +0.062.**
  - Most of it was frag2's (+0.045 in submission 1).
  - The placeholder's MRR fell to 0.99125 (S5 0.9975, frag2 0.99625): GLACIER's cosines move a few library leaders at
    cosine 1.0 to second place. The class-1 guard recorded for S5 would cover that.
- **Cost:** the kernel took 3,513 s on CPU, with GLACIER 1,935 s of it (129 ms per simulation, 6 times the laptop). It
  stays far inside the 9 hours; no GPU was needed.

## The reading of 2 November 2026 (S5 + frag2 + GLACIER + analogue, `results/rankers/combined/compare.md`)

The public score of `merge_rerank_combined3` (kernel version 14, submission 57916895) is **0.359**: +0.079 over S5's
0.280 and +0.017 over `merge_rerank_frag2_glacier`'s 0.342 (`submissions.csv`).

- **The choice.** Two candidates were built (`results/rankers/combined{3,4}/stack.md`): combined3 (frag2, GLACIER and
  analogue, trained on GLACIER's 699 clean tier-2 molecules) and combined4 (the same plus MIST, trained on the 486
  molecules clean for both MIST and GLACIER). The rule fixed before the runs: the higher tier-1 20/40/40 MRR on the
  1,428 tier-1 molecules clean for both wins. combined3 0.3623 against combined4 0.3574, paired +0.0049 [+0.0014,
  +0.0087] (`results/rankers/combined/compare.md`): MIST does not pay for the 213 training molecules it costs.
- **The benchmark's expectation.** On those 1,428 molecules combined3 reads +0.023 over `merge_rerank_frag2_glacier`
  (0.3623 against 0.3391) and +0.067 over S5 (0.2952). The board's +0.017 over v13 is below the 0.03 noise floor and
  consistent with the benchmark; the +0.079 over S5 is above it.
- **The checks.** The end-to-end tier-1 run equals the tables in all five conditions (0 molecules differing,
  `results/rankers/combined3/skew_t1.json`); the dry run and the kernel both read MRR 1.0 on the placeholder (no
  library leader at cosine 1.0 left rank 1, where v13 read 0.99125).
- **Cost:** the kernel took 3,334 s on CPU (GLACIER 1,732 s, analogue 134 s, frag2 45 s), far inside the 9 hours.
- Exactly one submission was made for this variant, the fifth of 2 November (UTC); it did not error.

## The reading of 3 November 2026 (combined3 with regrouped training at TOP 300, `results/rankers/scope/README.md`)

The public score of `merge_rerank_combined3_regroup_top300` (kernel version 15, submission 57945146) is **0.387**:
**+0.028** over combined3's 0.359 (v14, submission 57916895) and **+0.107** over S5's 0.280 (`submissions.csv`). It is
the best public score of the project.

- **What it is.** S1 of the scope branch: combined3's recipe (frag2, GLACIER and analogue in one re-ranker, trained on
  GLACIER's 699 clean tier-2 molecules) plus tier 2's regrouped lists as extra class-2 queries at 20 % of the class-2
  weight, counts resampled, an 800-round cap. It re-ranks S4's first 300 keys instead of 100, and GLACIER simulates the
  same-formula groups among the first 100 instead of 40. One guess per metric key.
- **The benchmark's expectation.** From `results/rankers/scope/candidates_vs_combined3.md`: S1 − combined3 on the
  GLACIER-clean dev set (tier 1 without the final slice).
  - Class 1 (refs >= 1, n 485): −0.0065 [−0.0166, +0.0042].
  - Would-be A (n 379): −0.0156 [−0.0309, +0.0000].
  - Regrouped would-be B (n 220): +0.2024 [+0.1693, +0.2398] with the counts kept, +0.2156 [+0.1806, +0.2543] resampled.
  - Expected board delta (p1 0.19, p2A 0.28, the regrouped term the mean of the two): −0.0056, +0.0153, +0.0362 and
    +0.0571 at tier-B shares p2B of 0, 0.1, 0.2 and 0.3.

| reading | leaderboard | benchmark: expected board delta at p2B 0 / 0.1 / 0.2 / 0.3 | legible |
|---|---|---|---|
| S1 − combined3 | **+0.028** | −0.0056 / +0.0153 / +0.0362 / +0.0571 | no (below 0.03) |
| S1 − S5 | **+0.107** | not computed (`candidates_vs_combined3.md` pairs against combined3 only); combined3 − S5 read +0.079 on the board | yes |

What it says:

- **The board moved the way the benchmark predicts.**
  - The benchmark expects S1 to lose a little where the answer is in tier A or in the library (−0.0056 at p2B 0) and
    to gain in proportion to the tier-B share.
  - The board's +0.028 is on the gaining side, between the expectations at shares 0.1 (+0.0153) and 0.2 (+0.0362).
  - It is under the 0.03 noise floor, so on its own it does not rank S1 above combined3. Under the finals rule the
    board is a sanity check, and it does not contradict the dev-set reading.
- **What it says about the tier-B share.**
  - The expected delta is −0.0056 + 0.209 × p2B (0.209 is the mean of the two regrouped differences).
  - Solved for +0.028, that gives p2B of about 0.16.
  - The noise floor of about 0.03 covers p2B from about 0.02 to 0.30. A share of 0 would need the board to sit 0.034
    above its expectation, just outside the floor.
  - The 29 October reading (S0 − S1, +0.010) pointed near 0.1 and covered 0 to about 0.3.
  - Neither reading is legible alone. Both point to a tier-B share of about 0.1 to 0.2, not 0.
  - The caveats are the earlier ones. The per-class gains are dev-set numbers, not the test's. The regrouped gain is
    measured on would-be-B molecules with their answer moved to tier B. Class 3 is 0 for both. The public score may
    cover only a subset of the test.
- **Against S5 it is legible, +0.107.** combined3 had +0.079 of it (v14).
- **The checks.**
  - Skew: on main's tree the end-to-end tier-1 run equals the tables, with 0 molecules differing in all five
    conditions. GLACIER made no simulations; all 401,016 were cached
    (`results/rankers/combined3_regroup_top300/pre_push.json`).
  - Dry run at 4 CPUs: MRR 1.0 in 1,009.6 s (`dry_run.json`), with an empty GLACIER cache as on Kaggle: 37,565
    simulations at 21.4 ms each (`results/rankers/combined3_regroup_top300/dry_run.log`).
  - Kernel: MRR 1.0 on the placeholder.
  - Kernel against dry run: the first guess is the same for all 400 molecules, but 158 of the 400 lists differ below
    it, 132 only in order and 26 with one or two other SMILES. The kernel also fragmented one candidate more
    (118,038 against 118,037; `kernel_vs_dry_run.json`). That is drift between this laptop (macOS arm64) and Kaggle
    (Linux x86-64) somewhere on the prediction path. It was not traced. No earlier dry run's submission was kept, so
    whether v14 drifted the same way is unknown.
- **Cost.**
  - On the placeholder the kernel took 5,857 s (1.63 h) on CPU: GLACIER 4,083 s for 37,565 simulations at 108.0 ms
    each, the windows 967 s, analogue 169 s, frag2 130 s. That is inside the scope's projection of 5,583 to 6,615 s
    (`results/rankers/scope/kernel_projection.json`).
  - The scoring run on the hidden test, Kaggle's queue included, took between 2.8 and 3.5 hours: submitted at 11:10:31
    UTC, still pending at 13:57:12, scored by 14:42:37 (`results/rankers/combined3_regroup_top300/submit.log`). That
    is longer than the projection's 1.6 to 2.3 hours but inside the 9.
  - `submit --wait 3600` timed out before the score came. The score was read later with `deploy.kaggle submissions`.
- Exactly one submission was made for this variant, the first of 3 November (UTC). It did not error.

## The reading of 4 November 2026 (S1 with the structure priors, `results/rankers/poolprior/README.md`)

**The expectation, written before the push** (commit named in the table's row once the kernel has run). The user decided on
3 November 2026 to submit `merge_rerank_combined3_regroup_top300_poolstruct` once: a platform sanity check of the
structure-prior scorer path on Kaggle's image and a candidate for the finals, read as a sanity check and not as a
selector (the finals rule of `rankers/README.md`: differences under 0.03 on the board are not ranked).

- **What it is.** S1's recipe (kernel v15, public 0.387) with the 22 `poolstruct` columns appended to the trees:
  Ertl NP-likeness with its within-list rank, z and gap, the synthetic-accessibility score, and counts and ratios of the
  candidate's own structure (`predict/scorers/poolstruct.py`), computed from each candidate's SMILES at serving time; the
  NP-likeness and SA models are read from RDKit's own Contrib directory, which the RDKit wheel ships. No new Kaggle
  dataset; S1's `mass-spec-glacier` and `mass-spec-analogue`. The trees are
  `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`), trained on
  branch `rankers-poolprior` with S1's procedure and the GLACIER-clean molecules, on `main` since the merge `c3324c9`.
- **The benchmark's expectation.** `results/rankers/poolprior/compare_s1.md` and `verdict.json`, paired against S1 on the
  GLACIER-clean dev set (tier 1 without the final slice):
  - Class 1 (refs >= 1, n 485): −0.0046 [−0.0130, +0.0045].
  - Would-be A (n 379): +0.0097 [−0.0024, +0.0226].
  - Regrouped would-be B (n 220): +0.0285 [+0.0115, +0.0461] with the counts kept, +0.0417 [+0.0252, +0.0614] resampled.
  - Expected board delta (p1 0.19, p2A 0.28, the regrouped term the mean of the two): +0.0018, +0.0053, **+0.0089
    [+0.0035, +0.0146]** and +0.0124 at tier-B shares p2B of 0, 0.1, 0.2 and 0.3.
- **The held-out expectation.** `results/benchmark/casmi2022/poolprior_reads.md`: on CASMI 2022's 392 molecules outside
  the cleaned table (391 MassSpecGym-clean; not selected by database membership), paired against S1's served read:
  **+0.0311 [+0.0169, +0.0454]** (0.362 against 0.331); would-be A (n 202) +0.0172 [−0.0031, +0.0386]; would-be B (n
  182) +0.0480 [+0.0291, +0.0683]; the 29 eMolecules synthetics +0.0219 [−0.0094, +0.0650]; the 105 in-table molecules
  served as class 1 −0.0231 [−0.0509, +0.0019]. At the probes' shares (p1 0.19, p2A 0.28, p2B about 0.16) those give about
  +0.01 on the board.

| reading | leaderboard | benchmark: expected board delta at p2B 0 / 0.1 / 0.2 / 0.3 | CASMI held-out, new molecules | legible |
|---|---|---|---|---|
| poolstruct − S1 | (after scoring) | +0.0018 / +0.0053 / +0.0089 / +0.0124 | +0.0311 [+0.0169, +0.0454] | no: every expectation is under the 0.03 noise floor |

**What the board can say.** With an expected difference of about +0.01 against a noise floor of about 0.03, the public
score cannot rank this variant against S1 either way; a score between about 0.36 and 0.42 is consistent with every
reading above. What it can say is whether the serving path works on Kaggle's Linux image with the new scorer and its
RDKit Contrib dependency, and whether the kernel's time stays inside the budget. The finals stay S1 and combined3 until
the finals rule chooses otherwise.

**The checks before the push.**

- Skew: the variant's end-to-end tier-1 run equals its tables with 0 molecules differing in all five conditions
  (`results/rankers/combined3_regroup_top300_poolstruct/skew_t1.json`, run on the branch). The reviewer of the merge
  (`c3324c9`, review commit `a319e07`) verified that `main`'s tree equals the branch's except one appended line of
  `results/benchmark/casmi2022/reads.log`, re-read the skew record's inputs, and reproduced through `predict/run.py` that
  S1's and combined3's lists are unchanged on `main`; the end-to-end run was not repeated for this submission (12 GB and
  an hour on the laptop).
- Dry run and kernel: the local dry run was replaced by the kernel on the user's decision, after the two local
  attempts below; the kernel's checks are in "The reading" at the end of this section.

**The dry-run attempts of 4 November 2026 (UTC), neither completed** (`results/kaggle/poolstruct_attempts/`):

- *Attempt 1*, 03:37Z, `PYTHON_CPU_COUNT=4`, the code dataset of commit `748ef58` (`dry_run1.log`): the windows stage in
  92.9 s (2,793,335 tier-B rows within 5 ppm, 4 fingerprint processes), 118,037 candidates fragmented in 10.4 s; a
  snapshot at 240 s showed the `predict.run` process at 11.25 GB with 92 % of memory free; the laptop crashed at about
  03:44Z, in frag2 or GLACIER's first simulations (no stage line after the fragments'), its second crash of the day
  after a kernel watchdog panic under memory starvation earlier. Nothing was uploaded, pushed or submitted.
- *Attempt 2*, 03:50Z, after the reboot with nothing else running, `PYTHON_CPU_COUNT=4 OMP_NUM_THREADS=4
  MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4`, under `rankers/poolprior/memory_watchdog.py` (every 20 s the process
  tree's and all python processes' resident set; the tree killed above 24 GB or 8 python processes; `dry_run2_memory.log`,
  `dry_run2.log`): the main process 12.0 GB after the library and pool loaded, 9.9 to 10.8 GB during the fingerprinting
  (8 python processes: the notebook, `predict.run`, 4 workers and the resource tracker, within the cap), then 20.0 GB
  at 03:51:50Z as the windows stage ended and 22.97 GB at 03:52:10Z as the fragment stage's workers started, 24.06 GB of
  python in all; the watchdog killed the tree there, 120 s in. Attempt 1's 11.25 GB at 240 s, after the fragments, says
  the climb is a transient of the windows-to-fragments boundary (the 2.79 M tier-B window rows' fingerprints and
  embeddings in the main process) that falls back once the window is scored; whether the later stages climb again was
  never observed on this variant. The Kaggle lock was released after the kill; no upload, push or submission.

**The reading** (kernel version 16, pushed 03:59 UTC, run 5,870 s; submission 57972932). The public score of
`merge_rerank_combined3_regroup_top300_poolstruct` is **0.404**: **+0.017** against S1's 0.387 (v15, submission 57945146).

| reading | leaderboard | benchmark: expected board delta at p2B 0 / 0.1 / 0.2 / 0.3 | CASMI held-out, new molecules | legible |
|---|---|---|---|---|
| poolstruct − S1 | **+0.017** | +0.0018 / +0.0053 / +0.0089 / +0.0124 | +0.0311 [+0.0169, +0.0454] | no: under the 0.03 noise floor, as expected |

What it says:

- **The serving path works on Kaggle with the new scorer.** The kernel's log names the models it loaded:
  `/usr/local/lib/python3.13/dist-packages/rdkit/Contrib/NP_Score/publicnp.model.gz` and the SA scorer beside it, from
  the RDKit 2026.03.3 wheel the kernel installs; the poolstruct scorer took 64.4 s for the 400 molecules; the
  submission is valid, 25 guesses each, MRR 1.0 on the placeholder's answer key.
- **The board cannot rank it against S1, and was not asked to.** The difference, +0.017, is inside the 0.03 noise
  floor, as every expectation above said it would be; the finals rule reads it as a sanity check. The dev set and the
  CASMI held-out set remain the readings that order the two variants. The finals stay S1 and combined3 until the rule
  chooses otherwise.
- **The checks.**
  - Skew: as stated above, the recorded skew check at 0 on the branch and the reviewer's verification on `main`.
  - Dry run: none locally. The two attempts of the night (`poolstruct_attempts/`): the first crashed the laptop in frag2
    or GLACIER's first simulations, the second was killed by the memory watchdog at 24.06 GB of python 120 s in; the
    user then decided that the kernel is this submission's dry run. The kernel-against-dry-run comparison of the first
    guesses that v15's record made cannot be made for v16, and nothing is substituted for it.
  - Kernel: MRR 1.0 on the placeholder; `timing.json` and `log.txt` under `v16/`.
- **Cost.** 5,870 s (1.63 h) on CPU, S1's 5,857 s plus the poolstruct scorer's 64 s: GLACIER 4,062 s for 37,565
  simulations at 107.5 ms each (v15: 108.0 ms), the windows 965 s, analogue 136 s, frag2 123 s, the trees 92 s.
- Exactly one submission was made for this variant, the first of 4 November (UTC). It did not error. The code commit
  `e5f7cf6` differs from `main`'s `c3324c9` under `predict/` by one log line in `predict/scorers/poolprior.py`
  (the Contrib models' paths) and by the variant's `submission` string; `rankers/` and `results/` carry the records.

**Review (4 November 2026, `kaggle-poolstruct (review)`).** Appended by the branch's reviewer; the text above is unchanged.
Checked against the files: the stage timings (`timing.json`), the submission (400 molecules, 25 guesses each, valid;
MRR 1.0 and hit@1 1.0 on the placeholder's answer key, reproduced with `deploy.kaggle.score_placeholder`), the row of
`submissions.csv`, the expectation's numbers against their records, and its commit before the push. What needs saying:

- **The run time.** The 5,870 s of the row, of "The reading" and of "Cost" is not in `v16/log.txt`: it is the time
  Kaggle's raw log stamps on the notebook's `[5859.7 s] done` line, 5,870.5 s after the kernel started (the notebook's
  own timer starts 10.8 s in). That log, as `push` downloaded it (`build/kaggle/output/mass-spec-submit.log`, md5
  `30fe02d5c22e521506eed408be41c2c9`), is now committed as `v16/log_records.json`; `log.txt` is its text without the
  times. The rows of v13 to v15 give the notebook's timer (v15's 5,857 s is its `[5857.4 s] done`): on that timer v16
  took 5,860 s, 2 s more than S1, and `predict.run` 5,790 s against 5,779 s. "S1's 5,857 s plus the poolstruct scorer's
  64 s" does not add up: the scorer's 64 s was offset by the analogue (136 s against 169 s), GLACIER (4,062 s against
  4,083 s) and frag2 (123 s against 130 s) stages.
- **Attempt 1's start at 03:37Z, its snapshot at 240 s (11.25 GB, 92 % of memory free) and its crash at about 03:44Z
  are in no committed file.** They are observations of the session; `dry_run1.log` is the run's own output, without
  time stamps or memory readings (the code dataset it read was built at 03:36:49Z). The crash time agrees with the
  macOS report `shutdown_stall_2026-11-03-224433` in `/Library/Logs/DiagnosticReports/` (22:44:33 local, 03:44:33Z),
  not committed. The reading that the climb is a transient of the windows-to-fragments boundary rests on that unlogged
  snapshot; attempt 2's trace (`dry_run2_memory.log`) ends at the kill.
- **Smaller corrections.**
  - The row's "nothing else of `predict/` differs from main's `c3324c9`" leaves out the variant's `submission` string
    in `predict/merge_params.json` (the last bullet above names both). The "log line" is a block of `prepare()` that
    also loads both Contrib models once in the main process; the workers still load their own, and no value changes
    (`tests/test_poolprior.py` runs it through `prepare()` on `poolprior` and `poolstruct`).
  - Attempt 2's 8 python processes are the watched root (pid 1728), the notebook, `predict.run`, 4 workers and the
    resource tracker; the list above names 7.
  - The placeholder's MRR 1.0 is `push`'s check of the downloaded output (`poolstruct_attempts/push.log`, its last
    lines), not a line of `log.txt`: the kernel holds no answer key.
  - `submit --wait 3600` timed out before the score came (`submit.log`, exit 1 at 06:42:33Z); the score was read by
    polling every 10 minutes (`poll.log`, COMPLETE 0.404 at 08:23:12Z). The submission itself did not error.
  - The expectation's commit is `748ef58` (03:36:36Z), 23 minutes before the push started (03:59:19Z, `push.log`); the
    row names the code commit `e5f7cf6`, which carries it.
  - At the pushed commit `e5f7cf6` the suite had one failing test, the registration test still asserting the
    registration's label; `d722c44`, committed 46 s after the push started, corrects it. The test reads only the
    `submission` string, so the submitted files are unaffected.

## The reading of 4 November 2026 (P + tier C, a probe of the hidden test's class 3, `results/rankers/tierc/README.md`)

**The expectation, written before the push** (the commit is named in the table's row once the kernel has run). On 4
November 2026 the user decided to submit `merge_rerank_combined3_regroup_top300_poolstruct_tierc` once, as a probe of
the hidden test's class 3, unless a cost breached the bar of `results/rankers/tierc/README.md` (none did). It is not a
finals candidate.

- **What it is.** P (kernel v16, public 0.404) unchanged, with the same trees, scorers and scope, plus tier C. Tier C
  is the 72,256 structures of the GNPS multiplex synthesis libraries' FILTERED partitions that lie in the test's range in
  no pool row (`tierc.parquet`, md5 `26433c32eb24fd6fc1210c778a20252d`, the new private dataset `mass-spec-tierc`, 1.9 MB).
  - Its rows join the 5 ppm window at factor 1.0 and are embedded on the fly.
  - The trees read them as undocumented tier-A rows (`predict/merge.py` step 4b).
  - They are mostly bile-acid esters and amides and other conjugates of the multiplex reverse-metabolomics program.
- **The benchmark's class-3 reading, an upper bound.** On the dev set (`results/rankers/tierc/read.json`), class 3 rises
  from 0 to 0.1202 (+0.1202 [+0.1086, +0.1320]). On the 1,010 would-be-3 molecules it is +0.2555 [+0.2352, +0.2768]:
  521 answers within 25, 163 first. The class-3 proxy is the multiplex program's own products measured on timsTOF, and
  tier C is the program's own structure list, so this is how much the program's list holds of its own chemistry. It is
  not an estimate for the hidden test, and nothing outside the program is covered: 0 of CASMI's 392 new molecules.
- **The costs.**
  - Class 1 (refs >= 1) -0.0009, would-be A -0.0015, would-be B -0.0147.
  - Regrouped would-be B -0.0109 with the counts kept, -0.0108 resampled.
  - CASMI 2022's new molecules -0.0017 [-0.0052, +0.0008] (`results/rankers/tierc/casmi.json`).
  - Without any class-3 gain, the costs alone put the board at 0.19 x -0.0009 + 0.28 x -0.0015 + 0.2 x -0.0109 (the mean
    of kept and resampled, -0.01085) = **-0.0028** at p2B 0.2. That is P's 0.404 minus about 0.003.
- **The extended board.** At p3 0.3 and p2B 0.2: **+0.0333 [+0.0290, +0.0370]** with class 3 over the dev set, and
  +0.0739 [+0.0671, +0.0815] with the would-be-3 term, if the test's class 3 were all multiplex-like.

| reading | leaderboard | benchmark: board at p3 0.3, p2B 0.2 (class 3 over the dev set / the would-be 3) | costs only (no class-3 gain) | CASMI held-out, new molecules |
|---|---|---|---|---|
| P + C − P | (after scoring) | +0.0333 / +0.0739 (upper bounds) | -0.0028 | -0.0017 [-0.0052, +0.0008] |

**What the board can say: a question about the test, not a ranking.**
- **Above P by more than the 0.03 noise floor** (above about 0.434): the hidden test's class 3 holds the multiplex
  program's products or close conjugates in numbers. Tier C, or the ALL partitions next, would then be worth keeping.
- **Within the floor of P** (about 0.374 to 0.434), as the costs alone predict (0.404 - 0.003): the test does not hold
  them in numbers the board can see. Tier C is then a cost of about 0.003 and is not kept.
- **Below 0.374**: a failure of the path on Kaggle, not a reading, since no reading predicts a loss that large.

**The checks before the push.**
- The skew check over the dev set (P + C end to end against its tables, classes 1, 2 and 3).
- The local dry run (placeholder MRR at or above 0.99).
- Both are named in "The reading" below once done.

**The reading** (kernel version 17, pushed 23:40:16 UTC; submission 58005366, scored at the 04:22 UTC poll of 5
November). The public score of `merge_rerank_combined3_regroup_top300_poolstruct_tierc` is **0.401**: **-0.003** against
P's 0.404 (v16, submission 57972932).

| reading | leaderboard | benchmark: board at p3 0.3, p2B 0.2 (class 3 over the dev set / the would-be 3) | costs only (no class-3 gain) | CASMI held-out, new molecules |
|---|---|---|---|---|
| P + C − P | **-0.003** | +0.0333 / +0.0739 (upper bounds) | -0.0028 | -0.0017 [-0.0052, +0.0008] |

What it says:

- **The board answered the question it was asked: the hidden test does not hold the multiplex program's products in
  numbers the board can see.** P + C reads 0.401 against P's 0.404. That is within the 0.03 floor and is the costs-only
  expectation to three decimals (-0.0028). If the test's class 3 resembled the dev set's would-be 3, the board would
  have gained about +0.03 (+0.07 if all of class 3 were such conjugates); it gained nothing.
- What the probe can and cannot rule out:
  - The test is scored on part of its molecules, and the floor is 0.03. A class 3 holding a few multiplex conjugates (a
    gain under about 0.01) is not ruled out.
  - A class 3 of the program's chemistry at the proxy's share is ruled out.
- **Tier C is not kept.** It costs about 0.003 on the board, as its benchmark costs said. The ALL partitions, the
  probe's second candidate, are not worth building. The class-3 question goes back to the other generators of class-3
  hypotheses (`results/rankers/class3/README.md`), whose proxy is now known not to stand for the test.
- **The path works on Kaggle.**
  - The kernel found the new dataset at `/kaggle/input/mass-spec-tierc/tierc.parquet` and read 1,361 tier-C rows into the
    400 placeholder molecules' windows in 1.3 s.
  - The submission was valid: 400 molecules, 25 guesses each, MRR 1.0 on the placeholder's answer key.
  - Its first guesses equal the local dry run's for all 400 molecules.
- **Cost.** 7,008 s (1.95 h), against v16's 5,860 s on the same timer. Tier C itself took 1.3 s and added no simulation
  to the placeholder (37,563 simulations against v16's 37,565). The difference is the machine: GLACIER ran at
  131.7 ms per simulation against 107.5 ms, and the windows took 1,122 s against 965 s.
- **The checks.**
  - The skew check over the dev set: 0 molecules differing under classes 1, 2 and 3
    (`results/rankers/tierc/skew.json`).
  - The local dry run passed (`results/kaggle/dry_run.json`): MRR 1.0, 1,078 s on 4 CPUs, peak 19.8 GB.
  - Exactly one submission was made for this variant, after the kernel's log showed the valid 400-molecule submission.
    It did not error.
  - `deploy/kaggle.py submit` ran without `--wait`. The score was read by polling `submissions` every 10 minutes
    (`tierc_attempts/poll.log`: PENDING from 01:52 to 04:12, COMPLETE 0.401 at 04:22).

## The reading of 6 November 2026 (P + the class-3 channel with GLACIER features and ISDB relatives, `results/rankers/class3_ab/README.md`)

**No expectation was written and no dev reading made** (the scope the user set on 6 November 2026; POLICY.md, "Before a
Kaggle submission"). The user authorised one submission of `merge_rerank_combined3_regroup_top300_poolstruct_class3_ab`.

- **What it is.** P (kernel v16, public 0.404) unchanged, plus the class-3 channel (`predict/class3/`): candidates edited
  from the analogue search's library relatives, inserted at slots 2, 5 and 10 when the channel's P reaches 0.02. The
  channel has two additions, each read on CPU the same day under the class-3 reporting rule
  ([class-3 evaluation](../../docs/evaluation/class3-evaluation.md)):
  - A, GLACIER simulated-spectrum features of the candidates: board about +0.0003;
  - B, ISDB (CFM-ID 4, LOTUS) relatives beside the measured ones: board about +0.0007.
- **What the board could say.** Both effects are far below the 0.03 noise floor, so only a failure of the path (a score
  well below P's) was readable.

**The reading** (kernel version 19, pushed 04:12:57 UTC; submission 58047325 at 05:44:05 UTC, COMPLETE at the 08:04:50
UTC poll). The public score is **0.399**: **-0.005** against P's 0.404 (v16) and -0.002 against tier C's 0.401 (v17).

- **Inside the floor: the board cannot tell A+B from P.** The code is merged as tooling; the variant is not kept and not
  registered on main (`rankers/class3_ab/register.py` writes it in a private worktree).
- **The path works on Kaggle.**
  - The kernel found the new dataset `mass-spec-isdbref`. Version 18 had failed at start-up because that dataset shipped
    a second `manifest.json` under `/kaggle/input`; commit `3d04039` renamed it `isdbref_manifest.json`.
  - The submission was valid: 400 molecules, 25 guesses each, MRR 1.0 on the placeholder's answer key.
  - The channel scored 4,282 candidates and inserted 282 in 500 s. 151 of the 400 lists differ from v16's, none at the
    first guess.
- **Cost.** 5,294 s (`predict.run` 5,220 s) against v16's 5,860 s (5,790 s). GLACIER ran at 81.6 ms per simulation
  against v16's 107.5 ms (the machine). The scoring run took at most 2.3 hours.
- **The record.** `results/kaggle/v19/`. `deploy/kaggle.py record` stopped at the big dataset's manifest, which the
  submitting worktree did not hold; `manifest.json` is v17's, the same build (29 October 2026, commit `85ab34b`) that
  the kernel log names, as `push.json` notes.

## The reading of 6 November 2026 (the experiment-8 model: P with trees fitted on tier 2 plus the 609 GLACIER-clean dev molecules, `results/gap/final/README.md`)

**The expectation, written before the push** (the kernel version and commit are named in the table's row once the
kernel has run). On 6 November 2026 the user authorised one submission of
`merge_rerank_combined3_regroup_top300_poolstruct_t1` ("cool, spawn an opus 5.5 medium agent to submit it and babysit
the submission"). It is made from the worktree `/home/dean/mass-spec-gap-final` (branch `lab/gap-final`), where the
variant is registered by commit `5b38ff5`; it is not registered on main. **Since 7 November 2026** the variant is registered on `main` in `predict/merge_params.json`; the branch `lab/gap-final` was closed on 7 November 2026 and its tip kept as the tag `archive/lab-gap-final` (`results/lab/worktree_cleanup_2026-11-07.md`).

- **What it is.** P (`merge_rerank_combined3_regroup_top300_poolstruct`, kernel v16, public 0.404) with one thing
  changed, the trees: `predict/rerank_model_combined3_regroup_top300_poolstruct_t1.json` (sha256 `b3b0619b…d5f42f`),
  gap-crossfit2's recipe with no fold held out. Same 92 columns and setting as P, fitted on tier 2 (699 molecules) plus
  the 609 GLACIER-clean would-be A and B tier-1 dev molecules, the regrouped lists at 0.2 of the class-2 weight, 720
  rounds. Same scorers and datasets as P (`mass-spec-pipeline`, `mass-spec-glacier`, `mass-spec-analogue`), CPU.
- **No dev reading of its own.** It trained on the dev molecules, so any dev number for it would be in-sample
  (POLICY.md, before a Kaggle submission: a submission without a dev reading says so). The final slice has not been
  read.
- **Its estimate is the cross-fit** of `results/gap/crossfit2/` (each dev molecule read by a model that had not seen
  it; `results/gap/final/README.md`, "What it is expected to do"): class 1 +0.028 [+0.017, +0.039], class 2 would-be A
  +0.042 [+0.026, +0.058], regrouped would-be B -0.000 and -0.003, **expected board +0.017 [+0.010, +0.024]** over P
  at p2B 0.2. The transfer reading on the Enveda natural-product slice (`results/gap/transfer/README.md`; GLACIER-free
  arms, no natural-product molecule in training): class 1 +0.051 [+0.030, +0.078], class 2 would-be A +0.016
  [-0.006, +0.038].
- **What the board can say.** The expected gain is under the board's 0.03 noise floor. Three cases:
  1. a public score from about **0.374 to 0.434**: cannot be told from P's 0.404 (consistent with the estimate and
     with no gain alike);
  2. **well below 0.374**: the path fails on the hidden test;
  3. **above about 0.434**: the board says more than the estimate.
- **The finals stay as they are until the user decides.** This submission changes no champion record.

**The reading** (kernel version 20, pushed 16:40:20 UTC from commit `750272f`; submission 58064031 at 16:53:35 UTC,
PENDING at the 18:29:05 UTC poll and COMPLETE at the 18:38:36 UTC poll, so scored in 1.6 to 1.75 hours;
`gap_final_attempts/poll.log`). The public score is **0.420**: **+0.016** against P's 0.404 (v16).

- **Case 1: inside the floor.** 0.420 lies between 0.374 and 0.434, so the board cannot tell this model from P. The
  difference is close to the cross-fit's expected +0.017, but the board cannot confirm the estimate either. The path
  does not fail on the hidden test.
- **The kernel.** 635 s by the notebook's timer (`predict.run` 560 s) on the placeholder's 40-molecule subset: valid
  rows for all 400 molecules, 25 guesses for each of the 40 predicted ones, MRR 1.0 (hit@1 1.0) on their answers. It
  ran on the first push; there were no retries.
- **Exactly one submission** of this variant was made. It has no dev reading of its own, and the final slice has not
  been read.
- **The record.** `results/kaggle/v20/`. `deploy/kaggle.py record` stopped at the big dataset's manifest, which this
  worktree does not hold; `manifest.json` is v19's (the same build, 29 October 2026, commit `85ab34b`, that the kernel
  log names), as `push.json` notes. The logs of the test suite, `build-code`, `upload --code`, `push`, `submit` and the
  polls are in `gap_final_attempts/`.
- The finals and `champion.json` are unchanged; they stay as they are until the user decides.

**After the reading (6 November 2026, the manager; the text above is unchanged).** The user then set the rule that
whatever our best submission on Kaggle is, is the champion ([POLICY.md](../../POLICY.md)). Kernel v20's 0.420 is the
best public score, so `merge_rerank_combined3_regroup_top300_poolstruct_t1` is the champion: the variant is registered
on `main` (commit `8ed679b`) and `champion.json` names it (commit `b38480f`, written by `labtools.champion
--kaggle-version 20 --submission 58064031`). Its difference from v16 stays inside the board's 0.03 noise floor, as the
reading says; the rule does not ask for more. Which two submissions are kept as finals on Kaggle is selected on the
website and stays the user's action.


## The reading of 6 November 2026 (the rollup: the champion plus every column family and training setting with a positive dev board delta, `results/rollup/README.md`)

**The expectation, written before the push** (the kernel version and commit are named in the table's row once the
kernel has run). On 6 November 2026 the user asked to "roll everything with a positive dev board delta up into a
submission and submit on kaggle"; this authorises one submission of
`merge_rerank_combined3_regroup_top300_poolstruct_t1_rollup`, made from branch `lab/rollup` in the primary checkout.

- **What it is.** The champion (kernel v20, public 0.420) with the trees
  `predict/rerank_model_combined3_regroup_top300_poolstruct_t1_rollup.json` (sha256 `127ba647…310691`): gap-final's
  recipe (tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules, the regrouped lists at 0.2 of the class-2
  weight, 720 rounds, 8 threads) on the champion's 92 columns plus glacier2's 17, isdb's 7 and adductfit's 23, monotone
  constraints on 78 columns, five seeds averaged (3,600 trees). The scorers `glacier2`, `isdb` and `adductfit` join the
  variant's `extra` list; the private dataset `mass-spec-isdb` (242.6 MB: ISDB's CFM-ID 4 predictions for the pool's
  LOTUS tier-A rows) joins its kaggle block. Everything else as v20: `mass-spec-pipeline`, `mass-spec-glacier`,
  `mass-spec-analogue`, CPU.
- **No dev reading of its own.** It trained on the dev molecules, so any dev number for it would be in-sample. The final
  slice has not been read.
- **Its estimate is the cross-fit** of `results/rollup/crossfit.json`: the same recipe cross-fitted on gap-crossfit2's
  folds and paired, molecule by molecule, with gap-crossfit2's own folds (the champion's recipe). Rollup minus the
  champion's recipe: **expected board +0.0019 [−0.0031, +0.0067]** at p2B 0.2, test-like board +0.0067 [−0.0075,
  +0.0229]; class 1 +0.0014, would-be A +0.0024, would-be B +0.0134 [−0.0039, +0.0298], regrouped +0.0166 (kept) and
  −0.0068 (resampled). Against the quick screen's base the rollup reads +0.0187 [+0.0110, +0.0262] where gap-crossfit2
  read +0.0168 [+0.0099, +0.0238]. The bag is not in the estimate (gap-bag: +0.002 [−0.001, +0.005]).
- **What the board can say.** The expected gain is about a fifteenth of the board's 0.03 noise floor, and the
  cross-fit's interval includes zero. Three cases:
  1. a public score from about **0.39 to 0.45**: cannot be told from the champion's 0.420 (consistent with the estimate
     and with no gain alike); by the champion rule a score above 0.420 makes it the champion all the same;
  2. **well below 0.39**: the path fails on the hidden test (the new scorers' serving, or the bagged model);
  3. **above about 0.45**: the board says more than the estimate.
- **Cost.** glacier2 adds the [M+K]+ simulations and the [M+H]+ 35 eV simulations of molecules with only negative
  spectra (its record projected 1.69 to 1.93 h for S1 plus glacier2 on the full placeholder against S1's 1.63 h);
  isdb about 19 s and adductfit about 69 s on Kaggle's CPUs by their records; 3,600 trees instead of 720 score in
  seconds. The scoring run should stay near two hours.

**The checks before the push** (`results/rollup/README.md`, "The checks before the push"): the champion's lists on the
40-molecule placeholder subset byte-identical to the v20 record from this checkout (sha256 `6cf45127…`), the new
variant's subset run as its crash check, the test suite once on the submission commit. The finals and `champion.json`
stay as they are until the board has read it.

**The reading** (kernel version 21, pushed 21:35:12 UTC from commit `d4604aa`; submission 58070105 at 21:50:40 UTC,
PENDING at the 23:41:51 UTC poll and COMPLETE at the 23:51:52 UTC poll, so scored in 1.85 to 2.0 hours;
`rollup_attempts/poll.log`). The public score is **0.418**: **−0.002** against the champion's 0.420 (v20).

- **Case 1: inside the floor.** 0.418 lies between 0.39 and 0.45, so the board cannot tell the rollup from the
  champion. The difference is of the same size as the cross-fit's expected +0.0019 and of the opposite sign; both are
  far inside the board's noise, and the board confirms neither the estimate nor its absence. The path does not fail on
  the hidden test: the three new scorers' serving and the bagged model ran on the full placeholder.
- **The champion rule.** 0.418 is below 0.420, so by the rule of [POLICY.md](../../POLICY.md) the champion stays
  `merge_rerank_combined3_regroup_top300_poolstruct_t1` (kernel v20) and `champion.json` is unchanged. The rollup
  variant stays registered on branch `lab/rollup` only; nothing is registered on `main`.
- **What this does and does not say about the three column families.** The rollup's dev evidence was the sum of three
  readings each inside the noise (glacier2 +0.0040 on S1, isdb +0.0021 on P, adductfit +0.0013 on the champion's refit,
  the monotone constraints +0.004 and the bag +0.002 on their own baselines) and a cross-fit of +0.0019 [−0.0031,
  +0.0067] against the champion's recipe. A board reading
  of −0.002 is consistent with all of that and with a true delta anywhere in the interval. It does not show that any
  family hurts; it shows that the hidden test cannot resolve them, as the expectation said. A board reading can only
  separate changes of about 0.03 or more.
- **The kernel.** 734.1 s by the notebook's timer (`predict.run` 668.2 s) on the placeholder's 40-molecule subset, 99 s
  more than v20's 635 s on the same subset (isdb's index read through the input mount 64 s, glacier2's extra
  simulations 10 s, adductfit 5 s, the 3,600 trees 10 s against 720). It ran on the first push; there were no retries.
  The scoring run's length is not logged by Kaggle; the time to the score (1.85 to 2.0 h) is between v20's 1.6 to
  1.75 h and the expectation's "near two hours".
- **Exactly one submission** of this variant was made. It has no dev reading of its own, and the final slice has not
  been read.
- **The record.** `results/kaggle/v21/` (completed by hand as v20's was; `push.json` says how), the logs of the isdb
  upload, `build-code`, `upload --code`, `push`, `submit`, `record` and the polls in `rollup_attempts/`, and
  `submissions.csv` refreshed from Kaggle at the last poll. The build is in `results/rollup/`.
- The finals and `champion.json` are unchanged.
