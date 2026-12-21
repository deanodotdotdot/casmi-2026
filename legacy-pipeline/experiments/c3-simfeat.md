# c3-simfeat

State: **completed**. The pre-registered bar is met narrowly; the code is tooling and evidence, not a serving change.

## Hypothesis

Adding GLACIER simulated-spectrum evidence for each class-3 channel candidate to the channel tree model raises the
channel's class-3 MRR and rank given reach on GLACIER-clean tier-1 dev molecules, under both the exact and the r0.7
radius condition, without a GPU. This is the free CPU control for a later GPU fine-tune of the ranker on synthetic
spectra.

The candidate (arm 1) is the channel's 34 features plus five GLACIER columns: `gl_cos`, `gl_cos_max`, and `gl_rank`,
`gl_z` and `gl_gap` among the candidates. Each comes from an [M+H]+ simulation at 35 eV, QTOF, compared with the
molecule's [M+H]+-family spectra by the glacier scorer's cosine. The control (arm 0) is the 34 features alone. Both are
refitted by `rankers/class3/fit.py`'s procedure on the 699 GLACIER-clean tier-2 molecules, with the same folds, and read
on the 1,619 GLACIER-clean tier-1 dev molecules.

## Outcome

**Worth a follow-up by the committed rule, but by a hair and on a handful of molecules.**

- **Class-3 MRR, arm 1 minus arm 0, over all clean dev molecules:** exact +0.0009 [−0.0002, +0.0023]; r0.7 +0.0011
  [+0.0001, +0.0022]. The bar was positive at both conditions with the r0.7 lower limit above 0.
- **The groups:**
  - would-be A: +0.0050 at exact, +0.0045 at r0.7, both intervals above 0;
  - would-be B: 0 at both conditions;
  - would-be 3: −0.0004 at exact, 0 at r0.7.
- **The molecules behind it:** at r0.7, 6 gain and 1 loses; at exact, 6 gain and 4 lose. Every gainer is would-be A.
  Part of the gain is the answer's P crossing the rule's 0.02 threshold.
- **Rank given reach:** +0.008 at exact and +0.031 at r0.7, both intervals including 0. Only 69 molecules are reached
  at exact and 40 at r0.7.
- **Training tier, out of fold:** the answer is ranked first for 108 against 92 of 223 reached molecules. The GLACIER
  columns take 10.4 % of arm 1's gain.
- **Cost proxy:** the share of molecules taking candidates under the class-1 mask is unchanged (−0.0006 [−0.0130,
  +0.0124]), and arm 1 inserts fewer candidates (584 against 645).
- **Reproduction check:** the registered model through these tables equals the radius record in all 3,238 (molecule,
  condition) pairs.
- **Cost of the run:** 52,979 simulations in 894 s on 16 CPUs.

**Recommendation.**
- Merge the package as tooling and evidence.
- Do not register a GLACIER channel model: about +0.001 class-3 MRR is a hundredth of the board's noise floor.
- This gives the GPU fine-tune only weak support (right direction, tiny size). It needs its own pre-registered case.

## Evidence

- **Branch `lab/c3-simfeat`:**
  - pre-registration `343739d`, before any arm was fitted or read;
  - reproduction check `4695054`;
  - the single read `ff4b04c`;
  - the README and memory `373cd0d`; the receipts after it.
- **Records** in `results/rankers/class3_simfeat/`: `README.md`, `PREREGISTRATION.md`, `readings.json`,
  `per_molecule.parquet`, `check.json`, `fit.json`, `jobs.json`.
- **Code** `rankers/class3_simfeat/`, tests `tests/test_class3_simfeat.py`.
- **`lab finish` receipt** `experiments/c3-simfeat.result.json` (result commit `373cd0d`), with the evidence's SHA256:
  - `results/rankers/class3_simfeat/readings.json` — SHA256 `f1fc4aa64e392ad2f46016db19a765d4d9a0edb0512db812b5b3c6ad2ad54b5d`
  - `results/rankers/class3_simfeat/check.json` — SHA256 `f72f5cd10862db721ed199294ec3bffc8e58785278d250970259e2247c8e6f6a`
  - `results/rankers/class3_simfeat/fit.json` — SHA256 `6236c53a84728c6f54d7cfe2dc985a5f96238c23df9b2ae58ddae09903729244`
  - `results/rankers/class3_simfeat/PREREGISTRATION.md` — SHA256 `5075238f6da1d7c3c73cf201250328b55e15463287347bb6624e897e74a754b4`
  - `results/rankers/class3_simfeat/README.md` — SHA256 `843d418f6cbc135d19a5a94be5c5cc375037cce3170968a7516da5ca84cf947d`
  - `results/rankers/class3_simfeat/per_molecule.parquet` — SHA256 `a8dc5699ae8fb171d514ab7973f31c677aa8ff3f1621db5d9d7a8e730fe4f161`
  - `results/rankers/class3_simfeat/jobs.json` — SHA256 `9e5bbb2f89c39bf9a42ee19a6d61fa6407516ff6be91e68ad09411ea9f0f138c`

## Revisit when

- There is a class-3 set with several hundred reached molecules, so that rank given reach can be resolved.
- The ranker is fine-tuned on simulated spectra: refit arm 1 with its rk_ columns and read the same way.
- A leak-free or timsTOF-tuned simulator exists, or GLACIER is extended to [M+Na]+ and negative spectra.
