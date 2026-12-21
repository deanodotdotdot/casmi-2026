# en-adduct

State: **completed**, not kept. Tooling and evidence only.

## Hypothesis

A candidate that cannot plausibly form the adducts observed for its molecule is less likely to be the answer. Examples:
no acidic site for `[M-H]-`, no hydroxyl for a water loss, no chelating oxygens for a metal adduct, or a site above
ammonia's proton affinity under `[M+NH4]+`. Adduct-plausibility columns should therefore separate same-formula
isomers and add to the champion re-ranker.

The candidate, fixed before any read, is `predict/scorers/adductfit.py` version 1: 23 columns built from 27 SMARTS
groups. They are per-adduct capability levels from proton-affinity and acidity classes, their minimum (the primary)
and mean over the molecule's adducts, a naive-Bayes likelihood version fitted on tier 2, and within-formula rank, z
and gap.

## Outcome

**Stage 1 passed; stage 2 is a null by the pre-registered rule.**

- **Stage 1** (tier 2 class 2, 3,017 molecules): the primary `cap_min` reads auc_within 0.5531 [0.5468, 0.5594], with
  a discriminating share of 0.7336. Elsewhere:
  - `llr_spec` reads 0.5860;
  - the signal sits in the negative and minor adducts: `[M+CH2O2-H]-` 0.588, `[M-H]-` 0.570, `[M-H2O+H]+` 0.576;
  - `[M+H]+` gives almost nothing (`cap_h` 0.5087; strong-base rate 0.38 for answers against 0.37 for rivals);
  - the ranker already orders 96.4 % of the pairs the rule favours.
- **Stage 2** (refit by the champion's procedure, dev-v2-top300 policy): the expected board delta at p2B 0.2 is
  - candidate − champion +0.0013 [−0.0041, +0.0068];
  - candidate − base refit +0.0039 [−0.0008, +0.0083].

  Neither lower limit is at or above 0, so the columns are not worth a follow-up. Other readings:
  - the only clear group gain, columns only, is regrouped would-be B resampled, +0.0173 [+0.0044, +0.0312];
  - tier-2 out of fold, class 2 reads −0.0066 [−0.0182, +0.0050];
  - the trees give the 23 columns 1.46 % of their gain.
- **Why:** tier-1 dev, like the test it stands for, is 96.6 % `[M+H]+`, where the rules carry no information. The
  contrastive ranker already captures what the negative-mode rules know.
- **Cost:** none to speak of, about 69 s projected on Kaggle for the placeholder.

## Evidence

- Pre-registrations: `results/rankers/adductfit/PREREGISTRATION.md` (commit `dd3efcd`) and `PREREGISTRATION_STAGE2.md`
  (`73641bd`).
- Readings: stage 1 `stage1.json` (`206b37f`); stage 2 `stage2.json`, `cost.json`; the description `describe.json`. The
  README is `results/rankers/adductfit/README.md`.
- Lab runs:
  - `build/lab/en-adduct/pipeline-41cb47048806418898d830801efa922a/run.json` (candidate − champion);
  - `build/lab/en-adduct-base/pipeline-01a1663553f74edebc4b041f051529b0/run.json` (base − champion);
  - `build/rankers/adductfit/cross/evaluation/result.json` (candidate − base).
- Shared-interface notes, including that `stack_fit.run` refuses the current bundle: the README's last section.

## Revisit when

- A computed proton affinity or acidity model is available and the hidden test's adduct mix is known to hold a
  substantial negative-mode share. Stage 1's negative-mode signal (auc_within 0.57 to 0.59) has no room on an
  `[M+H]+`-only dev set.
- Or evidence appears that the contrastive ranker ignores the adduct token.

## Completion receipt

Recorded by `lab finish` at commit `12240e9cbfdc0ae85010738b5a2edd69146f1472` (`experiments/en-adduct.result.json`).

- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/README.md` — SHA256 `6f0550e6f409ee5594f1804d46d2ae36c01847b10ced08a65fe4213f11b0c734`
- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/PREREGISTRATION.md` — SHA256 `9b98c69e4504b01400d1dc1d80f59d120a958f7efca3e64b9157b2a0e11aca79`
- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/PREREGISTRATION_STAGE2.md` — SHA256 `3be0f46b6fc7e292b596a8b458352a9e10a92fc84bdb55f8efb0ae13ab468a6c`
- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/stage1.json` — SHA256 `e36bdb492c0ac564369e37bec76e41cf75fbc13a7f55caed5e096a261d5102e8`
- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/stage2.json` — SHA256 `ec33f403a10f86c1159f17186b6b1ae49b707c02bea26215faebe898a5ce0c1c`
- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/cost.json` — SHA256 `0b62af5c1bc838c8d10bd6073408d81ed69a1e161299d9a09dae216a2bb8684c`
- `/home/dean/mass-spec-en-adduct/results/rankers/adductfit/describe.json` — SHA256 `1cedef5e3e7314db6092eb954fa8f310dbf5c03053104a98f9010fdacffb1e29`
- `/home/dean/mass-spec-en-adduct/build/rankers/adductfit/cross/evaluation/result.json` — SHA256 `31b108ef32b5b7278b2490c9f2cf9e9820b21d196f4ef97bf1236faf5690ca53`
