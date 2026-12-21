# W16 Big Swing 1B: unfiltered-parent, blind-formula two-hop beam

<!-- BEGIN RESULTS -->
**Verdict: INCONCLUSIVE.** The spectral-parent beam has useful generation headroom, especially on the anchors. No scored admission path or end-to-end gain is established. The initial shared context read extra dev04 cube rows, including board-sealed clusters, before query selection. The final query-only replay reproduces every baseline/routing field exactly. This is a disclosed protocol exception; this archive does **not** claim zero sealed-cluster row reads.

| Parent arm | Dataset | N | Blind Rank-1 Hit25 / 50 / 100 | Blind Top-3 Hit25 / 50 / 100 | One-hop → union Hit100 | Net-new pp [95% cluster CI] | Eligible new hits |
|---|---|---:|---|---|---|---|---|
| h1 | boardsim dev_2_3 | 1175 | 34 / 34 / 35 | 34 / 34 / 35 | 272 → 289 | 1.45 [0.81, 2.24] | 10/17 |
| h1 | Enveda natural products | 168 | 32 / 32 / 32 | 32 / 32 / 32 | 76 → 89 | 7.74 [4.17, 11.91] | 8/13 |
| h1 | TIMS Bench plant standards | 17 | 1 / 1 / 1 | 1 / 1 / 1 | 8 → 9 | 5.88 [0.00, 17.65] | 1/1 |
| spectral | boardsim dev_2_3 | 1175 | 160 / 168 / 170 | 177 / 185 / 187 | 272 → 348 | 6.47 [5.03, 8.27] | 34/76 |
| spectral | Enveda natural products | 168 | 73 / 75 / 76 | 78 / 80 / 81 | 76 → 103 | 16.07 [10.53, 22.02] | 16/27 |
| spectral | TIMS Bench plant standards | 17 | 10 / 10 / 10 | 10 / 10 / 10 | 8 → 14 | 35.29 [11.76, 58.82] | 4/6 |

On boardsim, the spectral arm alone has 187/1,175 Hit100 answers (15.91%). The union with one-hop Reach is 348/1,175 (29.62%). It clears the **25% total-generation floor**, falls short of **30% total generation**, and adds **6.47 pp**, below the **10 pp net-new** target. The weak-margin trigger covers **34/76 (44.74%)** net-new hits. The union's zero losses are mechanical because existing candidates are retained; they are not evidence of harmless ranked placement.

The one-hop answer-out (Class 3A) and strict cluster-out (Class 3B) controls, all Hit25/50/100 values, H1-only pruning diagnostics, parent-rank retention, per-query candidates, and paired cluster intervals are in the full JSON/JSONL records. The same strongly cluster-out-filtered search is used for the Class 3A diagnostic; no looser-parent Class 3A search was run.

The spectral parent arm reaches T≥0.60 parents at Top25 for 40.51% of boardsim queries, 69.05% of Enveda and 52.94% of TIMS Bench. The H1 Morgan-4096 arm reaches 8.00%, 26.19% and 5.88%. Full P=5/10/20/25 tables at T≥0.50 and T≥0.60 are in `parent_recall.json` and `spectral_parent_recall.json`. These are actual ranked retrievals. M1’s earlier virtual ranks used a structurally selected closest parent on a restricted miss cohort and are not a like-for-like baseline.

The final placement diagnostic freshly scores the surviving known Top-1 after Tier 3B deletion and compares it with the new slate using the same installed MA-1A checkpoint and the same formula-LLR term. The old known-score cache failed CPU parity and is not used. `placement_design_full.json` forces the isolated insertion on the actual full in-database base orders: all 1,242 retain their original first row. This establishes the structural Rank-1 guard, not a scored admission policy. No new candidate is sent through the active one-hop specialist.

Runtime is a planning projection, not a measured Kaggle result. The spectral beam averages 1.28 worker seconds/query; H2/pruning averages 0.68 CPU seconds/query. With three CPU generation workers, one second/query reserved for blind-formula H1 encodings, the actual retained Top25 pair counts, and the historical T20 0.045-second Stage-2 pair estimate, the 2×T4 planning range is **15–29 minutes for 400 molecules** and **46–87 minutes for 1,200**. The slow bound allows 2× slower CPU work and no H2 GPU speedup. Cold startup and the existing baseline are extra. The measured generation/retrieval/H2 components alone project to about 4–5 and 13–15 minutes. See `generation_spectral_report.json` for each assumption.

The two source records describe a fixed generic two-cut bridge catalog plus COCONUT one-cut MMP edit pairs. This run does not establish a newly mined two-cut COCONUT library or training-source congener independence. It should not be used to reject a broader editor or to authorize a production change.

**Next step:** retain spectral parent retrieval and the strong anchor headroom for the neural-editor workstream. A dedicated novel-versus-in-DB admission head and a clean end-to-end dev-only evaluation are needed before any shipping decision. No board forecast or submission score is assigned.
<!-- END RESULTS -->

This is a CPU-only generation audit, incremental over the cached `0.492` one-hop Reach live pools. It changes no production code, profile, model, prior, specialist pool or submission. Generation measurements are not a `judge.py` end-to-end result or a board forecast.

The pre-run prediction was 15–25% blind Top-3 Hit@100, with less than 10 percentage points of new exact hits unless unfiltered parent retrieval helped materially. The strategy's fast gate is 25–30% cluster-out generation recall or at least 10 percentage points of exact hits missed by one-hop Reach. The complete audit records distinguish measured generation from untested admission.

## Inputs and comparison

- `audit.py retrieve` builds a complete parent-pool H1 arm. The pool has 512,878 unique parents after `e180` and `identity.load_protected()` exclusions. It combines measured-reference structures and `coconut_glacier_parents.parquet`. There is no mass or one-step formula-delta gate. The ranking is cosine between the query's W13-C1 H1 sigmoid probabilities and parent Morgan-4096 bits. Query encoding uses the blind Rank-1 surviving predicted formula.
- The independent neural-editor worker supplies a complementary spectral arm: binned fragment and neutral-loss prefilter, exact modified cosine, then hybrid ranking. It retains a `|deltaMW| <= 200 Da` filter. Its protected-clean, Tier 3B Top-25 table is copied into this directory and rechecked before generation.
- There are 1,175 `boardsim_ac dev_2_3` primary queries plus 67 additional explicitly requested anchor queries. Enveda natural products (`enveda_0_4`) has 168 queries; TIMS Bench plant standards (`timsbench`) has 17. Every development parquet payload read carries a dev04 row predicate, or an exact molecule allowlist derived from `is_dev04 == True` and folds 0–4.
- The input board manifest is an unsplit dev04 structure manifest. The standard deterministic congener clustering assigns its split before candidate or spectrum evaluation. No sealed-board episode is evaluated. The explicit dev04 anchor readings are independent of board-split membership. The JSON read receipts distinguish this from a claim that no unsplit manifest was read.
- The one-hop control is the cached finite-scored live pool, with exact `boardsim_ac` seed-rank handling and strict parent/seed exclusion. This measures 272/1,175 cluster-out hits, rather than assuming the strategy's 12–16% number for a different board population. It does not include every later isolated fallback generator.

For both retrieval arms, `boardsim_ac_data.compute_congener_exclusions(..., regime="tier3b", tau_cluster=0.72)` removes query identities and parents at Morgan-2048 Tanimoto >= 0.72. Parent retrieval also excludes the known shortlist. A lazy score-ordered prefetch in the H1 arm extends until it contains 25 eligible parents, which gives the same Top-25 as deleting excluded parents from the full ranking. Truth similarity is used only for exclusions and diagnostic recall; it never scores a parent or a product.

## Search and scoring

`search.py` receives only blind surviving Top-1 or Top-3 formulas, their formula LLRs, retrieved parents, spectrum-derived H1 logits, index keys and a deletion set. The generator receives no answer key or answer SMILES.

The exact-delta meet-in-the-middle search combines the curated biosynthetic catalog and the top 64 frozen COCONUT one-cut MMP formula deltas. Both edit orders are allowed. The fast CPU beam keeps two delta-pair paths per parent/formula, two H1-ranked intermediates per path and two products per reaction. It also retains direct edits as a grounded one-hop control and the fixed two-cut NP bridge swaps from T20. The bridge catalog is generic; this run does not mine a new empirical two-cut COCONUT library. MMP training-source congener independence is not established by this parent-exclusion audit.

Every product is sanitized and checked against the exact target formula. Canonical competition keys deduplicate products. Known keys are removed except for the deleted answer/congener set; same-formula cluster congeners remain honest competitors, including index entries truncated before the cached candidate table. Final pruning uses W13-C1 H1 FP5286 sparse logit sums and MA-1A Joint H2. H1 is standardized per formula, H2 per isolated candidate slate, and both arms include the same frozen formula-LLR weight. Spectral weights are nonnegative (`0.45`, `0.55`). No database or literature prior is fitted or shrunk.

H1 prunes to 100 before H2 reranking. Therefore Hit@100 is H1 retention; H2 can change Hit@25 and Hit@50. The Top-3 slate is ranked jointly. The same fast beam is used for both parent arms. The earlier broad ten-query pilot used 12 delta-pair paths, four intermediates and four products: mean 27.68 CPU seconds/query. The fast ten-query pilot used 4.09 CPU seconds/query and retained the same three hits and one net-new hit. This is a timing pilot on the first ten anchors, not a population estimate.

## Isolated placement design

The primary predeclared trigger is `!promoted` and known spectral Top-1 minus Top-2 margin `< 0.5`. The old weak-parent proxy (`max_1hop_modcos < 0.65`) is retained separately for comparison. The trigger never depends on `n_live == 0`. The promoted check is conservative: any surviving library score >= 0.75 closes the path.

`placement.py` keeps admission off by default. A future dedicated admission head must approve the separately scored new slate. New candidates are never passed to the live one-hop specialist. Its structural insertion check keeps the original first candidate fixed and preserves the original rows' relative order. Forced-insertion checks on actual cached base orders establish a structural `H_top1 == 0`; they are not a scored end-to-end placement experiment. `comparable_score` requires both known and new candidates to include formula LLR on the same spectral scale. No novel-versus-in-DB posterior is trained here.

## Reproduction

Run from this worktree with at most four processes and single-thread math:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/audit.py retrieve
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/search.py --arm h1 --prepare-only
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/search.py --arm spectral
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/search.py --arm h1
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/report.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I -m pytest -q pipeline/results/w16_big1_unfilt_2hop/test_audit.py -p no:cacheprovider --basetemp=/tmp/w16-big1b-tests
```

`archived_prm.py` is an unmodified copy of the archived T20 helper from git commit `8ded5074`. Only its curated delta catalog and two-cut bridge helper are used. The production T20 module is absent on current main. All outputs stay in this directory; `cache/` is disposable worktree-local scratch. Both frozen neural checkpoints passed `pipeline/model_health.py` on their saved JSON records before full evaluation. No GPU was allocated and no external-check dataset was opened.

## Read-boundary exception and final verification

The initial `BoardSimContext` reads were dev04-filtered, but the development allowlist contained all 3,370 cube molecules. The context loaded candidate/channel rows for those molecules before selecting this audit's 1,242 targets. The extra 2,128 molecule IDs include board-sealed clusters. No sealed-board outcome, CASMI dataset, or external-check fold was evaluated; nevertheless, **zero sealed-cluster row materialization is not claimed**. The initial raw receipts are retained. The guard receipt's `sealed_1_3_read: false` is a path-lock measurement, not a row-membership certificate.

`audit.context` now restricts the delegated reader to the exact requested IDs. `verify_query_context.py` rebuilt the control and compared answer-out hits, cluster-out hits, live-pool size, parent cosine, promotion, deletion sets, base order and the actual weak-spectral margin. All 1,242 queries match exactly, with maximum margin difference `0.0`. See `context_query_only_parity.json` and `context_query_only_read_guard.json`. The generators themselves received only the requested query spectra, blind formulas and exclusion sets throughout. This archive records the protocol exception rather than presenting it as a pristine sealed-zero run.

The first saved known-score parity diagnostic compared the full in-database Top-1; it is retained as `placement_conda_diagnostic.json`. The primary placement files use the known Top-1 **after** answer/congener deletion (`known_surv_top1_live.parquet`). Both sides are freshly scored with the same installed MA-1A checkpoint and T07 options. This separates the Class 3 comparison from the in-database Rank-1 guard check.

The final checks are eight focused tests, both checkpoint-health checks, query-only control parity, and `scripts/preflight_branch.py`. No production code is changed, so no production profile or live output needs rebuilding. No `judge.py` receipt is claimed: this phase produces generation/routing diagnostics and never installs a ranked-output policy.

To reproduce the final evidence after the generation commands above:

```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/placement_audit.py --arm spectral
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/placement_audit.py --arm h1
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/verify_query_context.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/finalize_records.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/report.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_unfilt_2hop/render_record.py
.venv/bin/python -I scripts/preflight_branch.py
```

The actual spectral run used sequential chunks `--start 0 --count 300 --workers 2`, `--start 300 --count 800 --workers 2`, and `--start 1100 --workers 2`, allowing one shared-preparation or verification process alongside it. The H1 run used two generator workers. The scripts append gzip members for nonzero `--start`; the final records contain exactly one row for each of the 1,242 queries. The three-worker runtime figures are projections from measured worker times, not a claim that the full run used three generation workers.

## Integrator proposals

Keep this as an INCONCLUSIVE generation archive. No `CURRENT.md` model/default change is proposed. A history/roadmap note can record the 29.62% one-hop-plus-spectral-beam generation union, the strong anchor headroom, the untested admission head and the disclosed read-boundary exception. The `0.494` AnaCross board result announced during this audit is a different submitted pipeline; no score is assigned to this experiment.

Proposed graveyard line (scope: this bounded companion and its untested placement, not the broader neural-editor idea):

```json
{"id":"w16-big1-unfiltered-twohop-fast-companion-07dec","date":"2026-12-07","track":"track2","idea":"Protected-clean unfiltered H1/spectral parents plus blind-formula curated and one-cut MMP two-edit beam with generic two-cut bridges; isolated placement design","verdict":"INCONCLUSIVE","evidence":"0 CU. Spectral blind Top3 Hit100 187/1175; one-hop union272->348 (29.62%, +6.47pp cluster CI[5.03,8.27]);76 net-new,34 eligible. Enveda adds27/168 and TIMS adds6/17. H1 adds17/1175. Initial shared context materialized extra dev04 rows including board-sealed clusters; final query-only replay has zero baseline/routing differences. No end-to-end admission or board result.","why_failed":"Generation clears the 25% union floor but not 30% or 10 pp net-new. Weak-margin eligibility covers only 44.7% of new hits, a calibrated novel-versus-inDB head is absent, the empirical two-cut library is not built, and the initial read-boundary exception prevents an unqualified sealed-zero claim.","rule":"Use spectral parents and strictly blind formulas for broader editor tests; keep new candidates outside live specialist pools, verify known/new formula LLR on the same score scale, and restrict shared context payloads to exact query IDs before any read. Do not equate generation recall with safe placement.","ref":"pipeline/results/w16_big1_unfilt_2hop/README.md"}
```
