# Selection-only fingerprint calibration audit

**Track C F3-BayesFP-Regio: NO-GO for Stage 1 promotion on this evidence.** The
calibration and error-covariance arms do not establish incremental explanatory
power beyond the existing full basis. New targets are spectrally predictable,
but exact fingerprint collisions are already rare in the selected evaluation
population. This is a CPU audit; no model was trained or installed.

The audit includes 2,339 selected molecules and 2,052 same-formula choice sets
(155,856 candidates): 105 Enveda natural products, 572 Public natural products,
1,365 GNPS timsTOF stress and 10 TIMS Bench plant standards. The exact global
component hash selects the 70% split; the eight inspected Enveda identities are
excluded. No confirmation outcomes or locked external datasets were read.

Both query tiers are retained. The core cube uses at most 3 spectra, whereas
the saved T07 H1/H2 channels use at most 16. T07 reconstruction on 16 spectra
has mean absolute error 1.174e-5 and maximum 1.300e-4; all 155,856 rows agree
within 1e-3. Candidate-specific neutral formulas require 2,902 encodings.

Every entry uses nested five-fold out-of-fold (OOF) fitting. Positive
differences improve negative log-likelihood (NLL). NP_eq is the equal-weight
mean of Enveda natural products and Public natural products.
B_full includes all ten existing channels and an unchanged prior offset.
The main comparison includes both the linear basis and nested HGB/MLP basis
scores. The JSON also retains separate linear references, rank-normal scores,
per-dataset readings, 2,000-replicate scaffold intervals and 20-knockoff controls.

| Query tier | Arm | Standalone NP_eq ΔNLL | Increment over B_full | Increment over B_spec | H1 replacement |
|---|---|---:|---:|---:|---:|
| 16 | arm0 | +0.355165 | -0.000001 | -0.000002 | +0.000000 |
| 16 | arm1_platt | +0.355896 | +0.000295 | -0.000003 | +0.000225 |
| 16 | arm2_error_tree | +0.404945 | +0.000000 | +0.000005 | +0.000333 |
| 16 | arm3_error_lowrank | +0.445383 | -0.000001 | -0.000005 | +0.000333 |
| 3 | arm0 | +0.348089 | +0.000155 | +0.000004 | -0.000355 |
| 3 | arm1_platt | +0.348649 | +0.000090 | -0.000445 | -0.000431 |
| 3 | arm2_error_tree | +0.393715 | +0.000000 | +0.000006 | +0.000333 |
| 3 | arm3_error_lowrank | +0.434255 | -0.000001 | +0.000002 | +0.000333 |

Stage 0 requires at least +0.003 nats over B_full and +0.008 over B_spec,
with a positive lower interval bound. The 16-spectrum error-tree B_full
interval is [-0.000001,+0.000001]; Platt's is [-0.001093,+0.001579].
No arm reaches the signal thresholds.

Pooled Platt fitting uses ten training-prevalence deciles and support shrinkage,
with roughly 3,300–3,450 active bits in four-fold fits (exact counts are in the
record). The Gaussian tree and low-rank models fit **prediction errors y−p**,
not structure-label covariance. The fixed CPU cap is 1,024 eligible bits; the
low-rank model keeps 16 directions with 0.25 shrinkage.

For error precision Q, the conditional score is the anchored likelihood
`ell(y,p)−ell(y,p_empty) = y^T Q(p−p_empty) − 0.5*(p^TQp−p_empty^TQp_empty)`.
The candidate-only quadratic term cancels algebraically.
The empty probabilities come from real encoder forwards with empty peak lists
and identical acquisition metadata. Outside the covariance block, the score
uses the full independent Bernoulli likelihood ratio. This is exactly zero on
the empty forward. Formula-key collisions can join different neutral formulas,
so both Gaussian and Bernoulli formula-specific normalization terms are retained.

Twin-Swap uses one shared fit excluding both twins' folds. The spectrum-blind
control uses actual empty encoder outputs. Raw and Platt H1 fail that control;
the anchored covariance scores pass. Compatible-donor P1 was not run and is
explicitly unchecked. The final promotion gate therefore remains closed even
independently of the insufficient NLL evidence. The report reapplies the final
fail-closed gate to the saved numerical results; no fitted scores change.

Negative-only H1/H2 pair AUC is 0.756497/0.870597 on 83 selected choice sets,
so the historical 0.165 gap does not transfer directly to this population.
On the 4096-bit close-isomer subset, 71 negative-only choice sets give
H1/H2 AUC 0.697302/0.788402. These population definitions must stay explicit.
Negative logit magnitude is 5.979 (positive-only 5.686), calibration slope 0.840
(positive 0.891), and assigned intensity coverage 0.896 (positive 0.868).
There is no sign of logit collapse or a negative-tokenizer failure. The real
pack is 27.63% negative; simulations are 50%. Candidate-only effects are
measurable: empty-encoder H1 AUC is 0.640655 and negative bit count alone gives
0.608702. Empty subtraction raises H1 only to 0.765606. The remaining gap fits
an independent-bit versus contrastive-objective limitation; causality would
require a separate training ablation and is not established by this audit.
A positive global temperature cannot change pairwise AUC, so temperature
calibration alone cannot account for this discrimination gap.

On 13,928 tautomer-clean selected close-isomer pairs, the existing fingerprint
collides only 4 times (Enveda 0, TIMS 0, Public NP 3, GNPS 1). Both additions
separate all 4. On 20,430 unique unbanned training pairs from the S0-2 audit,
1,900 collide: r4 separates 1,057, heteroatom Atom-Pair 1,885, and their union
1,892. The selected structural audit uses Morgan-r2 **4,096** bits for the 0.50
distance cut; the inherited training pool and shared scorecard's AUC use
**2,048** bits. These counts must not be presented as the same estimand.

The 96 added bits that separate the four selected collisions are also tested
on 2,188 selected molecules with observed spectra. Their OOF bit AUC is 0.59188
for 27 r4 bits and 0.75529 for 69 heteroatom Atom-Pair bits. Across 266 measured
close-isomer pairs, added-bit distance versus observed peak/loss difference,
after controlling existing-bit distance, has partial Spearman 0.00486/0.18607.
These are descriptive results with possible acquisition confounding; structural
separation alone is not a conditional-signal gate pass.

The reproducible entry point is `audit_s0_fp.py`, run with the repository
interpreter, `-I`, `nice -n 10` and all three BLAS/OpenMP environment limits
set to 1. Run `extract`, `historical-parity`, then `empty-logits`, `fit-arms`
and `scorecard` for each `--tier 16` and `--tier 3`; the option uses a space
(`--tier 16`). Run `diagnostic`, `polarity-decomposition`, `new-bits`,
`novel-bit-predictability`, `self-test`, and finally `package`. The shared
scorecard is required; `--scorecard-module PATH` supports a pinned snapshot.
Raw/Platt scorecards used S0-0 commit `df55e22b`; normalized covariance and
final gates use `94224bfe`.
Training pairs can be supplied with `--training-pairs PATH`; their exact source
and hashes are in the opened-path manifest. All scratch files stay under this
worktree's `build/orth_s0_fp/`. No files are installed in the main checkout.
