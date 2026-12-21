# The public-comparison round: common brief (manager session of 7 November 2026)

You are one experimenter in a round of ten short experiments. The manager reviews your branch afterwards and decides
what to merge. Your own task is in the section "Your experiment" at the end. Read `POLICY.md` and
`docs/agents/independent.md` first, then this brief, then your section.

## Where things stand

The champion is kernel v20, `merge_rerank_combined3_regroup_top300_poolstruct_t1`, public 0.420 (P, kernel v16, with its
trees refitted on tier 2 plus the 609 GLACIER-clean timsTOF dev molecules). Two submissions since read inside the
board's 0.03 noise floor and changed nothing: v21 (more columns, monotone constraints, a five-seed bag) 0.418 and v22
(a class-3 generation channel) 0.414. The leader has 0.537; public notebooks score 0.48.

**This round comes from one piece of evidence: a public 0.482 notebook (Roman Rozen's) was run on Kaggle on our own 609
dev molecules, and its real lists were compared with ours molecule by molecule.** Read, in this order (fifteen
minutes): `results/public_compare/README.md` (the comparison and its per-molecule table), `results/rankers/window/README.md`
(three experiments on the precursor mass, all null, and the one durable finding), and `results/gap/public/README.md`
(the run and its limits). What you need from them:

- "Ours" in those comparisons is **P** (`merge_rerank_combined3_regroup_top300_poolstruct`, kernel v16, public
  0.404): its trees were fitted on tier 2 only, so its class-2 reading on the 609 is out of sample (MRR 0.813). The
  champion's trees trained on these molecules and cannot be read on them. Theirs is optimistic (their models trained on
  Kaggle's train.parquet, which holds these spectra): 0.734 on the same molecules. The comparison is about *which*
  molecules differ, not the levels.
- **The battleground is same-formula isomers.** Where they are first and we are not (52 molecules), our first guess has
  the answer's composition in 85 % and the answer sits at our rank 2 to 5 in 35 of 52; the answers we miss there are
  undocumented (pop 0) and our first guess is often a much more documented isomer. Where we are first and they are
  not (123), their first guess is a structurally distant isomer of the same formula (Tanimoto 0.27) and the answer is
  documented. Our documentation prior is our edge and our loss at once.
- **With few peaks they come closest** (under 25 peaks per spectrum: −0.035 against −0.10 elsewhere): with little
  fragment evidence our prior decides.
- **The lists share little** (7 of 25 overlap); their first guess is outside our 300-candidate scope for 95 of 609.
  Fusion does not help (oracle 0.882, reciprocal-rank fusion below ours).
- **The precursor mass of timsTOF spectra reads high by about +2 ppm**, on the competition's test spectra as on dev;
  the tail beyond 5 ppm is the dev set's alone. A wider window, a calibration read with P's trees, and the [M+Na]+
  weight were all null (`results/rankers/window/`).
- Earlier rounds (`results/gap/README.md`, `results/gap2/README.md`): documentation columns of every kind, seed bags,
  routed experts, monotone constraints and COCONUT fields were null or cost; timsTOF training lists paid (+0.017,
  now in the champion); the trees lean on `s4_rank` (gain share 0.51) and, on refs-0 molecules, on the analogue
  columns.

Vocabulary: "refs 0" is a dev molecule with no other public reference spectrum; "regrouped" lists are would-be-B
molecules' lists with the answer moved to tier B ("kept": its own documentation counts, "resampled": a donor's);
"expected board delta" is `0.19 x class 1 + 0.28 x class 2 would-be A + p2B x regrouped`; "test-like board delta"
is the same with the refs-0 subsets at p2B 0.16. A candidate list is S4's first 300 of the mass window; `composition`
in the tables is the candidate's heavy-atom composition (same composition = same-formula isomer).

## Tools (all on `main`, in your worktree)

- `rankers/quickscreen.py` (read its docstring): `fit` fits the champion's recipe once on tier 2 (720 rounds, the base
  arm's; 8 threads; `--drop`, `--seed`, `--molecule-weights`, `--train-ids`, blocks of new columns with `--t2`), `read`
  reads candidate minus base with the standard dev reader (`--t1` blocks). A fit takes a few minutes, a read one or
  two. The shared base arm is `/home/dean/mass-spec/build/quickscreen/base` (seed 0, 720 rounds, 8 threads); the
  noise control is `/home/dean/mass-spec/build/quickscreen/null_random_r720/screen.md`. The quick-screen section
  below says how to build column blocks.
- The tables: tier-1 ordinary `/home/dean/mass-spec/build/merge/rerank_t1_top300.parquet` (classes 1 and 2 are
  read), kept `rerank_t1_retier_top300.parquet`, resampled `rerank_t1_retier_resample_top300.parquet`; tier 2 in the
  bundle `/home/dean/mass-spec/build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df/`
  (`candidates_t2_ordinary/candidates.parquet`, `candidates_t2_resampled/candidates.parquet`; the scorer blocks
  `features_*`). The candidates tables hold the first-stage columns (`order_score`, `s4_rank`, `ranker_*`, `pop`,
  `pop_pmid`, `pop_patent`, `n_taxa`, `lib_*`, `frag_*`, `n_spectra`, `composition`, `tier_b`, `is_answer`).
- The 609 GLACIER-clean would-be A and B dev molecules: the keys of `fold` in `results/gap/crossfit/folds.json`
  (379 A, 230 B, 129 refs 0). The query spectra: `/home/dean/mass-spec/build/benchmark/tier1_queries.parquet` and
  `tier2_queries.parquet` (`ms2_mzs`, `ms2_normalized_intensities`, `precursor_mz`, `adduct`, …).
- P's lists and record: the prediction table
  `/home/dean/mass-spec/build/lab/stage-store/objects/03d13249cc90836f966f22ebd87322824533e889093e66722b592cb84358013d/outputs/predictions.parquet`
  (`condition`, `molecule_id`, `candidate_key`, `stage_order`: sort by `stage_order` descending, ties by position,
  metric-key deduplication) and its evaluation record
  `/home/dean/mass-spec/build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/outputs/evaluation/result.json`
  (`per_molecule`, groups `class1_refs`, `class2_A`, `class2_B`, `regrouped_kept`, `regrouped_resampled`;
  `candidate_rank` 0 = beyond 25 or absent). P's trees: `predict/rerank_model_combined3_regroup_top300_poolstruct.json`.
  `rankers/window/read.py` shows how to score a (tagged) table with P's trees through `labtools.evaluate.score_frame`
  and pair it with P's record.
- The public notebook's per-molecule table: `results/gap/public/per_molecule.csv` (their rank, our rank, their first
  SMILES) and `results/public_compare/per_molecule.csv` (groups, compositions, pop of the answer and of our first
  guess, S4 ranks, precursor errors, peaks, adducts, …).
- The cross-fit of the champion's recipe: `rankers/gap_crossfit/crossfit.py` and `rankers/gap_crossfit2/crossfit2.py`
  (frames, five folds over the 609, `Reweighted` at the 0.2 share, the per-fold read); its fold models and per-fold
  per-molecule readings are in `/home/dean/mass-spec-gap-crossfit2/build/gap_crossfit2/fold{0..4}/` (`model.json`,
  `fit.json`, `evaluation/result.json`; read-only, another assignment's files).
  `rankers/gap_anatomy/anatomy.py`: where a model loses, list by list. Reuse these from your own module; do not edit them.
- **The noise floor** (`results/gap/bag/README.md`): changing only the seed moves a dev group by up to 0.017, a refs-0
  subset by up to 0.032, the expected board delta by 0.0013 and the test-like board delta by 0.003. The
  molecule-bootstrap intervals do not contain that noise. Read the two board deltas first, and call a group's
  difference real only beyond that floor.

## Rules (POLICY.md governs; then these)

- **Time box.** Aim to finish in 30 minutes of wall-clock time; at 45 minutes stop, write up what you have, and
  finish (your section may set a longer box). A clean null or a partial answer with its limits stated is a good
  result. Do not polish.
- **One question, one candidate.** What your experiment section fixes is the design: no tuning, no second variant "to
  see", no fallback unless that section names one. Count or diagnose first where the section says so, and record
  the counts.
- **Base and ownership.** Your worktree, branch `lab/<name>`, base revision and owned paths are in
  `build/lab/assignment.json`. Write only your owned paths. Do not edit shared code, `predict/`, `labtools/`,
  `benchmark/`, `rankers/` outside your own directory, `suites/`, `champion.json`, `POLICY.md`, `pyproject.toml` or
  `uv.lock`. Import shared code freely.
- **No Kaggle (no CLI calls at all), no Modal, no GPU, no git push, no merge to `main`.** Commit on your branch only.
- **Inputs are read-only** in the primary checkout `/home/dean/mass-spec` (set
  `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`). Write outputs under your worktree's `build/` and your owned
  `results/pc/<name>/` directory. Never symlink a whole `build/` or `.venv`.
- **Interpreter:** `/home/dean/mass-spec/.venv/bin/python -I` for everything. The environment is frozen: install
  nothing. Use 8 XGBoost threads everywhere (a numeric: both arms must share it). You are pinned to 3 CPUs; the
  scripts' defaults use exactly those, so pass no process counts.
- **Memory.** Never run two XGBoost fits side by side (two cross-fits once exhausted the machine's 124 GB). Fit folds
  one after another.
- **Other people's work is off limits.** Another manager's round runs beside yours on CPUs 0 to 14 in the worktrees
  `/home/dean/mass-spec-dn15-*`; the other `/home/dean/mass-spec-*` worktrees belong to finished experiments; another
  user's processes share the machine. Read what your section names, touch nothing, stop nothing.
- **Disk:** about 230 GB free; no downloads. Delete the joined tables a read leaves behind (`tables*`,
  `base_tables*`, `evaluation*` under your fit directories) once your record is written.
- **Scientific integrity (never waived for speed).**
  - Never read the final slice's molecules (`benchmark/frozen/final_slice_t1.txt`; `rankers.realistic.dev_mask`).
    Do not use CASMI 2022. Read no answers except through the tables' `is_answer` labels for scoring, and, where your
    section says so, to define training weights on tier 2 only.
  - Tier 2 is for fitting, tier-1 dev for reading, unless your section says cross-fit; then no molecule is read by a
    model that trained on it, and you assert that. Bootstrap over molecules, 2,000 resamples, seed 0.
  - Paired comparisons use the same molecules and the same fitting procedure in both arms.
  - A new column must not depend on the order of the rows or on `is_answer`, and in the "resampled" tables a
    documentation-derived column must inherit the donor rule (the quick-screen section).
  - Never overwrite completed evidence.
- **Do not write or edit `.py` or `.json` files in your worktree while a read is running:** `labtools.evaluate`
  hashes the working source before and after and stops if it changed.
- **Evidence, kept short.** `results/pc/<name>/README.md` (question, method in a few lines, the readings with
  intervals beside the noise floor, limits, your recommendation) with a JSON record beside it that every number
  comes from; the candidate decision `results/pc/<name>/candidate.md` (the template `docs/agents/templates/candidate.md`,
  written before the first comparative read; for a discovery assignment, the diagnosis instead); and the experiment
  note `experiments/<name>.md` (hypothesis, outcome, evidence, revisit condition). Scripts go in your owned code
  directory. Every multiprocessing script needs an `if __name__ == "__main__":` guard.
- **Tests.** You add scripts only, so do not run the full test suite; the manager runs it on the integrated tree.
- **Nobody answers questions while you work.** Do not use AskUserQuestion. Decide, and record the decision with its
  reason. If you are truly blocked, write `build/lab/BLOCKED.md` saying why, and stop.
- **Never go idle before DONE.** Do not end your turn, and do not hand a job to the background and wait for its
  notification, before `build/lab/DONE` is written: an idle session can be stopped by a settings dialog that nobody
  is there to answer. Run long jobs in the foreground (a Bash call can run for up to ten minutes; split longer work
  into several calls), or wait for a job in the foreground with a loop on its output files.
- **Finish, in this order:** commit; `/home/dean/mass-spec/.venv/bin/python lab finish --outcome '...' --revisit '...'
  --evidence FILE` (repeat `--evidence`) and commit its receipts; then write `build/lab/DONE` containing the final
  commit hash and your report; then stop.
- **The report** (in `build/lab/DONE` and as your last message), at most 40 lines: the question; what you did; the
  readings with intervals and n, beside the noise floor; what it means for the gap; your recommendation (adopt,
  follow up with what, or drop); anything that did not work or was not checked; wall-clock minutes used.
