# gap-npdoc

## Hypothesis

Read with GLACIER-free arms over all dev molecules, the COCONUT and substance-count columns help on the Enveda natural-product slice although they do not on the gnps slice.

## Outcome

Not supported; both dropped (6 November 2026). Three quick-screen fits without GLACIER's seven columns at 720 rounds
(`base_ng`, `coco_ng`, `sid_ng`), read over the 2,146 tier-1 dev molecules outside the final slice.

- COCONUT columns: negative on both slices and worse on the natural-product one. class1_refs np -0.0813
  [-0.1163, -0.0469] (n 171) against gnps -0.0168 [-0.0265, -0.0074] (n 823), difference -0.0645 [-0.1001, -0.0291];
  class2_A np -0.0742 [-0.1068, -0.0440] against gnps -0.0411 [-0.0557, -0.0276] (n 706), difference -0.0331
  [-0.0676, +0.0025]. Expected board delta -0.013 to -0.019.
- Substance-count columns: no effect shown on either slice. class1_refs np -0.0009 [-0.0256, +0.0234], gnps -0.0074
  [-0.0160, +0.0006]; class2_A np +0.0162 [-0.0046, +0.0387], gnps +0.0022 [-0.0102, +0.0135], difference +0.0140
  [-0.0107, +0.0398]. Expected board delta -0.0002 to +0.0013.
- A random column at the same rounds moves a group by up to about 0.01 (the manager's control).
- Without any fit: 0.953 of the np answers are in COCONUT but so is a median of 22 rivals per list, and the answer is
  the best-documented by `coco_doc` in 0.568 of the np lists against 0.633 by our `pop`.
- Limits: the np examples all have other reference spectra and are would-be A; would-be-B and regrouped groups hold no
  np molecule; the arms are GLACIER-free.

## Evidence

[results/gap/npdoc/README.md](../results/gap/npdoc/README.md) with `record.json`, `blocks.json`, `membership.json`,
the two arms' `*_fit.json` and `*_screen_all.{json,md}`, `base_ng_fit.json` and the control's copies beside it; code
in `rankers/gap_npdoc/` (`build.py`, `collect.py`, `membership.py`).

## Revisit when

A dev set of natural products without other public reference spectra exists (class 2 as the hidden test has it, with
tier-B answers among them), large enough to resolve 0.01 to 0.02; the 171 organisers' examples cannot read that case.

## Completion receipt

Recorded by `lab finish` at commit `7aaba1152e28fe483250b774c57f0e43cd8bb42f` (`experiments/gap-npdoc.result.json`).

- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/README.md` — SHA256 `9069f9e4a13d98a4b1c084d804ec6183e94fcfb744f89c089e320eea164f352e`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/record.json` — SHA256 `3c68caa0685a36cadce2b66180db758ee2786f75c348c67b9b829968b9b7657e`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/blocks.json` — SHA256 `55dd2f525ac91a4ed87ec943c2aff8a500a736059088a2dc72dc0e3606653430`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/membership.json` — SHA256 `c1f0b1ed2bf09087c296b0f4028dad315d010c793dba23175eb46ddb1b19dde1`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/coco_ng_screen_all.json` — SHA256 `bf6d4e3faa8bffecd3ed9b708c5231dd99ecea5260d68aee5e916a26ee243ed1`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/sid_ng_screen_all.json` — SHA256 `6d83aae154430c9904a7182fd6fd317a847644568c7e8680b0a94a4a04ebc346`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/coco_ng_fit.json` — SHA256 `9c6cfa4fa6e959c2229ad90b6258fcbfac26c6c61c39e943d523dc5882cd0204`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/sid_ng_fit.json` — SHA256 `9c6b99e3056594639dd24569b3457359e38818b19f3e3572bdfb4b0bdf9555c4`
- `/home/dean/mass-spec-gap-npdoc/results/gap/npdoc/base_ng_fit.json` — SHA256 `e6d5787429c65577bb54724d249d8606ee590c90f8a5f5bdbb72c157a335fbe8`
