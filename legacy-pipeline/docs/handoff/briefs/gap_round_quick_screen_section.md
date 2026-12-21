
## The quick screen (the tool every column experiment of this round uses)

`rankers/quickscreen.py` (in your worktree; read its docstring) fits the champion's recipe once with your columns
appended and reads candidate minus base on the dev set. A fit takes about 2.5 minutes at 8 threads and a read about
1 minute. The base arm is already fitted: `/home/dean/mass-spec/build/quickscreen/base` (8 threads, 720 rounds).
Use `--threads 8` (the default) so both arms share their numerics.

```sh
export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec
PY="/home/dean/mass-spec/.venv/bin/python -I"
$PY rankers/quickscreen.py fit  --out build/quickscreen/<name> --t2 ordinary=<t2_ordinary.parquet> resampled=<t2_resampled.parquet>
$PY rankers/quickscreen.py read --out build/quickscreen/<name> --t1 ordinary=<...> kept=<...> resampled=<...>
```

It writes `fit.json` (rounds, your columns' share of the trees' gain), `screen.json` and `screen.md`: the five
required groups, the same paired differences on the test-like molecules (`refs == "0"`), the expected board delta
and a "test-like board delta". Copy `fit.json`, `screen.json` and `screen.md` into your results directory.

**Blocks.** A block is a parquet file with `condition`, `molecule_id`, `candidate_key` and one float column per new
feature (NaN where no value exists, never infinity). You need five, one per table, each covering every row the tool
reads from that table:

| block | rows of |
|---|---|
| tier 2 ordinary | `/home/dean/mass-spec/build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df/candidates_t2_ordinary/candidates.parquet` |
| tier 2 resampled | the same bundle's `candidates_t2_resampled/candidates.parquet` |
| tier 1 ordinary | `/home/dean/mass-spec/build/merge/rerank_t1_top300.parquet` (only `class1` and `class2` rows are read) |
| tier 1 kept | `/home/dean/mass-spec/build/merge/rerank_t1_retier_top300.parquet` |
| tier 1 resampled | `/home/dean/mass-spec/build/merge/rerank_t1_retier_resample_top300.parquet` |

`candidate_key` is the 14-character InChIKey connectivity block of the candidate (the pool's `molecule_key`). A list
is one `(condition, molecule_id)`; within-list features (ranks, z-scores, gaps) are computed per list over the rows
of the table, and must not depend on the order of the rows or on `is_answer`.

**The resampled tables' rule for documentation columns.** In the two "resampled" tables every retiered answer (rows
with `is_answer` and `tier_b == 1`) already carries a donor's PubMed, patent and taxon counts instead of its own, so
that the trees meet an undocumented tier-B answer, as a PubChem-only test answer would be. A new documentation column
must do the same there, or it hands the trees the answer's true documentation in exactly the lists built to hide
it: give each such row the raw values of one donor row, a tier-B non-answer row of the same list drawn with
`rankers.regroup.donor(molecule_id, keys)` (keep the row's own values if the list has none), and compute any
within-list features after the substitution. In the "ordinary" and "kept" tables every row keeps its own values.
State in your record that the donor is drawn from the list's rows (the tables' own donor was drawn from the whole
5 ppm window and is not recorded).

**How to read a screen.** The dev benchmark's answers are library molecules, so documentation features are flattered
on it; "kept" is the optimistic reading and "resampled" the conservative one. A random column, fitted the same way,
gives the screen's noise (the manager's control: `/home/dean/mass-spec/build/quickscreen/null_random/screen.md`,
written a few minutes after you start; quote it beside your reading). Report what you see; the manager decides.
