# gap-ablate

## Hypothesis

At least one family of the champion columns is over-trusted by trees fitted on tier 2 and costs reciprocal rank on refs-0 dev molecules; the families the refs-0 molecules depend on differ from those of molecules with references.

## Outcome

First part not supported, second part supported as a lead (quick screen, 6 November 2026; eight single-family
ablations at the base arm's 720 rounds, ablated minus base). No family's removal raises the test-like board delta
beyond the random-column control (+0.003 [-0.007, +0.014]): seven of eight are losses, and the one gain, the ranker
family's +0.010 [-0.003, +0.024], is not resolved. The refs-0 molecules depend most on the analogue columns
(test-like board -0.024 [-0.042, -0.007]; regrouped refs-0 lists -0.101 kept, -0.095 resampled), then documentation
(-0.017 [-0.035, +0.001]) and poolstruct (-0.016 [-0.033, +0.001]). GLACIER carries the dev headline (expected board
-0.023 [-0.032, -0.014] at p2B 0.2) but mostly through molecules with references: regrouped lists -0.112
[-0.156, -0.070] with references against -0.025 [-0.069, +0.016] at refs 0; analogue is the reverse (-0.025 against
-0.098). The contrast was read off the intervals, not tested as an interaction. Nothing adopted or removed.

## Evidence

- [results/gap/ablate/README.md](../results/gap/ablate/README.md) with [record.json](../results/gap/ablate/record.json)
  and [table.md](../results/gap/ablate/table.md); each family's `fit.json`, `screen.json` and `screen.md` in
  `results/gap/ablate/<family>/`, the random-column control in `results/gap/ablate/null_random_r720/`.
- Code: `rankers/gap_ablate/run.py` (the eight arms), `rankers/gap_ablate/record.py` (the record and the
  with-references split); screens by `rankers/quickscreen.py` at base revision `0da49d6`.

## Revisit when

A refs-0 dev set several times larger than 51 would-be A and 78 would-be B molecules exists (it could resolve the
ranker family's +0.010 and the GLACIER and analogue contrasts); or the champion's columns change; or a combined
ablation (families that can stand in for each other) is wanted.

## Completion receipt

Recorded by `lab finish` at commit `2770abd5fde2c366063a91bbb088ea012a596e68` (`experiments/gap-ablate.result.json`).

- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/README.md` — SHA256 `d0d4396500ccc926fdd4db6112227720697b59d12cf3ebac397b4c5008736fc2`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/record.json` — SHA256 `4d5d92ee21aa0fdc388745cf0e3cd79f14275170c999a43daaf7f3cb78c41653`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/table.md` — SHA256 `f6f5866a7bec94c691ab3b91ee78ebf1e9fa344fc4fb1d2bdcb7bcdd62e5e1f4`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/documentation/screen.json` — SHA256 `1567a637f52d87db02ca33b2775f7057fb2fbb7cf3b73542bd26e9b2344e4f41`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/tier/screen.json` — SHA256 `b08b20daa0ec02178883c700bca6e303324d07c9a22fa69fbf643676a93f0c0a`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/ranker/screen.json` — SHA256 `07898f5beaf55832c74d34fb6bdeccb18e91e621e786346ccec5094e644d6de0`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/mass_window/screen.json` — SHA256 `d20eea32fed5f1f29c428fd6e23672b1e17e05473f7c58bdd59e06bdc1af05eb`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/fragments/screen.json` — SHA256 `d4ad085b56f0f6c82c9bd04de888ad9ca8b38d0977dfda6802f216d5dd5e7c64`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/glacier/screen.json` — SHA256 `3f3e1f57138917bba4bde2ad967e1bab742fb6a1a951ebaa7e2b48a9ccf03042`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/analogue/screen.json` — SHA256 `15a689a587360b89f5b24dd1cb7eed924312eb06ee1d8b221180142c1edfd4ff`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/poolstruct/screen.json` — SHA256 `3c9aae27a857d6d7fee9c4e1f4688e449422fec1da68aa2dec2a697fbb7f5fca`
- `/home/dean/mass-spec-gap-ablate/results/gap/ablate/null_random_r720/screen.json` — SHA256 `a30eff3b833e54e4971e4ecbe24cd81eeb8c30a8376a7093a407f5acade328b0`
