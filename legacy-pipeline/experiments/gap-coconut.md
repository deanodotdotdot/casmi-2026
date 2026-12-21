# gap-coconut

## Hypothesis

COCONUT per-structure documentation (collections, organisms, DOIs, synonyms, annotation level) adds to the champion trees on would-be-A molecules without other public reference spectra.

## Outcome

Not supported; dropped (6 November 2026). Ten columns (`coco_in`, three counts, `coco_synonyms`, `coco_annotation`,
`coco_has_cas`, `coco_doc`, its within-list rank and gap), one quick-screen fit against the shared base:

- class2_A -0.0228 [-0.0382, -0.0060] (n 379), class2_B -0.0263 [-0.0458, -0.0068] (n 230), regrouped kept -0.0112
  [-0.0274, +0.0047], regrouped resampled -0.0044 [-0.0225, +0.0128], class1_refs +0.0013 [-0.0079, +0.0101].
- Test-like (`refs == "0"`): class2_A -0.0390 [-0.1057, +0.0184] (n 51); test-like board delta -0.0095
  [-0.0277, +0.0073]. Expected board delta -0.0061 to -0.0085.
- The random-column control moves single groups by up to 0.02, so this is "no gain", not a measured loss.
- Before any fit: ordering a would-be-A list by `coco_doc` alone gives MRR 0.068 (refs 0) and 0.133 (refs >= 1) against
  0.405 and 0.596 for `pop` alone; 0.40 to 0.46 of would-be-A answers are in COCONUT (rivals 0.07), no would-be-B answer.
- The columns took 3.9 % of the gain and improved the inner tier-2 validation (0.8245 against 0.8143): tier-2 answers
  are 0.90 in COCONUT, the dev would-be-A answers under half, so the trees learn a membership prior that does not carry.
- The permitted fallback (without `coco_in`) was not run; its condition (a clearly positive first screen) did not occur.

## Evidence

[results/gap/coconut/README.md](../results/gap/coconut/README.md) with `blocks.json`, `fit.json`, `screen.json`,
`screen.md` and the null control's copies beside it; code in `rankers/gap_coconut/build.py`.

## Revisit when

A training set exists whose answers' COCONUT share matches the test-like dev molecules' (tier 2's is 0.90 against 0.40
to 0.46), or board evidence shows that the hidden class-2 answers are mostly COCONUT structures.

## Completion receipt

Recorded by `lab finish` at commit `ba8e181bdaaad32b3bc79753b8103e89301897ee` (`experiments/gap-coconut.result.json`).

- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/README.md` — SHA256 `ae94bc3aa36b0a3fcb41e354ed0d12f7924a4c3ae6bac59f2c85cd871287a856`
- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/blocks.json` — SHA256 `c6ad7ab428a2da71acd29e8751f0665532cb040c0d8ce0dfa5762369a4779191`
- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/fit.json` — SHA256 `eb8b34b3b03d20811af0523f8f0d599a0e2991797b39a98961faa899f061ed9b`
- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/screen.json` — SHA256 `48832827c1e729be3f70608ef40c4f4009f7e6de5e74527e2ffa375d7ca3e3f5`
- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/screen.md` — SHA256 `cb46bbb1097e31e89562c786627b3a5c38efa64947941e869a4aed2d08a2b1e2`
- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/null_random_screen.json` — SHA256 `c40d3d208a510ebe7db63e7aa0c79c7a5576ccb39afdd8a17ca0c8d2a9c42bf9`
- `/home/dean/mass-spec-gap-coconut/results/gap/coconut/null_random_fit.json` — SHA256 `2f766a321653a6d5f0f52f44314bef43043353e4fad659f946180c5696b81564`
