# DN15 spectra — final research status

Updated 2026-11-07T21:45:40+00:00. All three predeclared experiments, conditional frozen scoring and 609-ID held-out costs are complete. Evidence verification passed; full-suite limitations are recorded. Assignment CLOSED by lab finish; all11 linked evidence hashes verified against the committed receipt.

[Full report](README.md) · [decisions](DECISIONS.md) · [verification](verification.json) · [validation](validation.json) · [counts and budgets](candidate_counts.csv).

| Trial | Added capped reach exact/radius | Added hard reach exact/radius | Full Δ MRR exact/radius | Hard Δ MRR exact/radius |
|---|---:|---:|---:|---:|
| S1 complement | 23/22 | 2/2 | +.001864/+.001631 | +.000495/+.000495 |
| S2 loss_paths | 74/67 | 21/15 | +.000839/+.000513 | +.000792/+.000792 |
| S3 consensus_core | 22/20 | 2/1 | −.002144/−.001864 | +.000198/0 |

- All baseline answers and candidate provenance are retained. Raw reach equals capped for S1; S2 raw gains75/68, S3 raw22/21. Two S2 A condition rows and one S3 B-radius raw-only hit lose at the cap and lack full stored traces. Their identity/composition and visible donor/anchor audit scope is explicit; every stored capped-positive trace was reconstructed.
- S2 is the hard-coverage lead, but full/hard MRR intervals include zero and A scores regress. S3 reduces overall score; exact full interval[−.004334,−.000186], radius[−.003961,+.000093]. Only1/0 new hard S3 answers score. S1 has a smaller coverage gain and cost tradeoff. No promotion claim.
- S3 hard eligibility is195/1010 with>=2 distinct usable spectra,122 with supported cores in each mask,46/48 receiving new candidates. These are full-run counts, not a selected subset reading.

Incremental cost deltas versus frozen mass_feasible (five overlapping groups; do not sum):

| Trial | class1_refs | class2_A | class2_B | regrouped_kept | regrouped_resampled |
|---|---:|---:|---:|---:|---:|
| S1 | −.000694 | −.001099 | −.001553 | −.000828 | −.000277 |
| S2 | −.000036 | −.000258 | +.002184 | +.002895 | +.002756 |
| S3 | +.000466 | +.001325 | +.003147 | +.003572 | +.003399 |

Every pool-relative cost remains negative. Expanded lists change candidate-count and within-list rank/z/gap features even under frozen weights; positive incremental cost can mean fewer insertions and smaller penalties, not better candidate precision. Published threshold.02, slots2/5/10 and torch numerical pin4 are unchanged.

All results are adaptive DEV, 2146 molecules/1010 hard, exact and radius.7. Paired bootstrap4000/seed20261107 is descriptive and unadjusted for15 arms. Hard proxy includes synthetic conjugates. Depth1000 post-filter limitation and full A/B/hard nn_lib distributions are in the report. Historical encoder alias exposure qualifies ranking; all scored arms also report the preregistered2125-ID screen, retaining all hard IDs. Generation uses no learned encoder or hidden structures.

Validation and resources:

- Control parity:4901 counts/reach,1680 feature tables,154642 probabilities (max difference0),4292 ranks and1549 cost rows/609 IDs. Original CSV-roundoff note preserved; arm costs use canonical reciprocal ranks.
- Final verifier passed17 input pins,5 crossfit sources,all12876 condition rows,231 added-positive rows and300 reconstructed traces. All model/source/thread pins, retained baselines and score/cost arithmetic passed. Optimized audit selection reproduced all188 completed S1/S2 audit objects exactly. Manager independently reviewed all three trials' coverage and scoring.
- Targeted tests13 passed; lab check10 passed. Full suite once:1068 passed,26 skipped,11 warnings,1 pre-existing fixture failure,2 absent-MoNA collection errors. The fixture assumes changing inherited OMP=3 to3 changes identity; manager fix f6413aa applies to integration. Shared tests were not edited. This is not a clean full-suite pass.
- Doctor36 checks passed, exit1 for pre-existing champion parameter-hash drift, plus revision warning. No hashes reblessed. Historical input disappearance was recovered path-only from original SHA256 matches; all output evidence remains immutable.
- CPU affinity9–11, default3 workers, sequential full pools after the recorded scheduling correction. S3's original process tree was paused8719.882s after my concurrent-pool launch, then resumed unchanged. Generation minutes S1/S2/S3:31.73/133.39/89.47 excluding that pause (S3 original234.81). Cost-generation minutes:6.88/18.29/20.01. Original per-job worker-wall times include paused tasks and are not CPU-time estimates. GPU spend$0; no new data, weights, training, shared serving changes, pushes, or Kaggle submissions.

Commits: pre-read decisions/source d11e6bd; S1 score/cost e4cb4bf; S2 score/cost466f9a9; S3 coverage de12bdc and score/cost7e760e4; path recovery4709a31/3bba2bc; audit parity890175f; S3 resume0989c04. Final source/report/validation commit **5e50b62**; completion receipt commit **d248ce3**. [Committed lab receipt](../../../experiments/dn15-spectra.result.json) records state completed and the three coverage/score results. Working branch lab/dn15-spectra; manager integration remains after review.

Recommendation: retain neutral-loss assembly as a coverage research lead, and require a new preregistration with clean grouped calibration and independent evidence before changing ranking or budgets. A serving trial needs a manager-owned cleaned-spectrum/adduct adapter for Channel.candidates/Generator.generate, an independent new-key budget, and truthful multi-piece provenance. No shared interface was changed.
