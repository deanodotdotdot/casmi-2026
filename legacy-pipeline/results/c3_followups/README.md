# High-priority class-3 follow-ups — 7 November 2026

Mass-compatible retrieval is persisted as an opt-in serving candidate. The expanded
follow-ups favor **conjugate exchange as the next development priority**: it helps
the harder would-be-3 population and adds no measured rank cost over the original
channel. Mass-compatible retrieval retains the largest overall class-3 gain, with
additional insertion costs on class-2 B and regrouped lists.

All numbers below come from [readings.json](readings.json); [tables.md](tables.md)
contains confidence intervals and the original/additional-panel breakdowns.

## Results and decisions

Class-3 MRR differences against the frozen original channel, independently for
each candidate. All DEV has 2,146 molecules; the harder would-be-3 proxy has 1,010.
These are adaptive development readings, not independent confirmation.

| Candidate | All DEV Δ exact / radius 0.7 | Would-be-3 Δ exact / radius 0.7 | Extra class-1/2 cost vs original channel | Decision |
|---|---|---|---|---|
| Mass-compatible retrieval | +0.0062 / +0.0052 | +0.0014 / +0.0011; both intervals include zero | Class2_B −0.0036; regrouped kept −0.0047, resampled −0.0045 | Persisted; retain as an experimental candidate and address insertion costs |
| Conjugate exchange | +0.0028 / +0.0028 | +0.0027 / +0.0029; both lower limits positive | Exactly zero rank difference in all five cost groups | First priority for the next serving implementation |
| Conjugate + core | +0.0021 / +0.0021 | +0.0008 / +0.0008; both intervals include zero | Class2_B −0.0030; regrouped kept/resampled −0.0023 | Lower priority; generation gains do not justify its extra costs yet |

The full-population gains have positive lower 95% limits for all three candidates
in both conditions. All three also improve on the additional 1,546 DEV molecules
outside the original screen. The latter remains development evidence.

Conjugate exchange improves six harder-proxy molecules and loses none under exact
class 3; under radius 0.7 it improves seven and loses none. Its absolute harder-proxy
MRR remains low: 0.0078 exact and 0.0036 radius. Its apparent advantage over the
other candidates is a reason to prioritize it, not a tested pairwise superiority claim.

**No extra cost is not zero total cost.** Relative to the pool-only cross-fit that
follows v20's recipe, conjugate exchange and the original channel both cost 0.0022
on class1_refs, 0.0051 on class2_A, 0.0036 on class2_B, and 0.0108/0.0106 on
regrouped kept/resampled. Mass-compatible retrieval costs 0.0032, 0.0053, 0.0072,
and 0.0154/0.0151 respectively. Cost groups overlap; do not sum them.

The [nn_lib distributions](novelty.md) accompany every population and condition.
For all DEV, the median is 0.6267 exact and 0.6104 radius; for would-be 3 it is
0.6190 and 0.6154. Full bin shares and the two panel partitions are recorded there.

## Persisted candidate

Method: `merge_rerank_combined3_regroup_top300_poolstruct_t1_class3_mass_feasible`.
The [fixed recipe](../../rankers/class3_followups/mass_feasible.json) and
[registration script](../../rankers/class3_followups/register.py) extend the v20
poolstruct method with the shared class-3 channel:

- First 20 precursor-compatible references from a depth-1,000 spectral search;
  original spectral ranks are preserved.
- Up to 300 generated candidates, frozen `channel_c3.json`, threshold 0.02,
  insertion slots 2/5/10, no library gate.
- Standard first-100 feature references plus deeper references that generated
  retained candidates. Default retrieval and default serving behavior are preserved.

The champion was not changed and no Kaggle submission was made. There is no board
projection: the public-board noise floor is 0.03, and a smaller public-score
difference would not establish an improvement.

## Protocol and limits

[DECISIONS.md](DECISIONS.md) was committed before the reads. All three candidates
use their original chemical definitions and the same frozen channel/ranker;
there was no combination, retraining or threshold sweep. Class 3 uses exact
masking and the existing depth-1,000 radius post-filter approximation. The
generator and features receive spectra, precursor mass and visible references;
answer structures are confined to evaluation labels and condition masks.

Costs use 609 DEV A/B IDs with gap-crossfit2's held-out fold predictions; their
class1_refs subset has 480 molecules. The cross-fit omits each scored fold and
follows the v20 recipe, avoiding an in-sample reading of the full v20 fit. Class 1
gets its own library/twin mask and fresh deep retrieval; class 2 keeps pool answers
visible. Shared pool-row exclusion and metric-key deduplication determine actual
insertions, which shift the saved cross-fitted answer ranks. This measures channel
effects on a frozen base, not an end-to-end refit. No final slice or CASMI set was read.

[panel.json](panel.json) pins the inputs and cross-fit files;
[generation.json](generation.json), [ranking_run.json](ranking_run.json), and
[pool_lengths.json](pool_lengths.json) record the run and slot-length check.
Per-molecule evidence is in [class3_per_molecule.csv](class3_per_molecule.csv),
[cost_per_molecule.csv](cost_per_molecule.csv), and [generation.csv](generation.csv).
Private candidate features, probabilities and failure logs remain under
`build/c3_followups/` rather than in Git.

## Validation and reproduction

[validation.json](validation.json) records:

- Original screen parity: all 4,800 generator rows match counts and reach;
  all 23,303 previously ranked candidate probabilities match exactly; all 2,400
  previous reciprocal ranks match.
- The v20 base's 40-molecule serving output is byte-identical before/after. The
  new candidate writes 40 valid lists of 25 guesses with unique metric keys.
- Targeted checks: 77 passed, one skipped. Full available suite: 985 passed,
  26 skipped; two collection errors are the absent raw MoNA archives covered by
  POLICY.md. An initial registration-ordering failure was corrected and the suite
  rerun. One serving attempt exited 137 during preprocessing; its preserved log
  is hashed, and an unchanged retry passed. Kernel logs were unavailable.

On the remote, with the recorded inputs present, run each stage once in a fresh
results/build namespace; completed readings are protected from overwrite:
for a separate rerun, point `BUILD` and `RESULTS` in `run.py` at new private paths
while preserving `ROOT` and the original-screen inputs.

```sh
export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec
/home/dean/mass-spec/.venv/bin/python -I rankers/class3_followups/register.py
/home/dean/mass-spec/.venv/bin/python -I rankers/class3_followups/run.py prepare
/home/dean/mass-spec/.venv/bin/python -I rankers/class3_followups/run.py generate
/home/dean/mass-spec/.venv/bin/python -I rankers/class3_followups/run.py rank
/home/dean/mass-spec/.venv/bin/python -I rankers/class3_followups/run.py read
/home/dean/mass-spec/.venv/bin/python -I rankers/class3_followups/report.py
```

Generation uses all 32 CPUs; ranking pins torch to four threads for numerical
parity. Serving checks use all 32 CPUs, torch four, GLACIER 8x4 and separate empty
simulation caches. [verify.py](../../rankers/class3_followups/verify.py) consumes
the saved original-screen, serving and test outputs to reproduce validation.
