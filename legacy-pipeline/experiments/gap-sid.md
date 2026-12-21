# gap-sid

## Hypothesis

PubChem substance-record counts (the public pipeline documentation prior) add to the champion trees, most on molecules without other public reference spectra.

## Outcome

Not supported (quick screen, 6 November 2026). Nine columns from the public dataset
`prvsiyan/pubchem-popularity-counts` took 6.6 % of the trees' gain but moved no headline dev group beyond what one
random column moves (about 0.02): class1 -0.004, class2 A -0.001, regrouped kept +0.001, regrouped resampled +0.003,
all intervals spanning zero. Expected board delta -0.0005 [-0.0071, +0.0060] at p2B 0.2; test-like board delta
-0.0072 [-0.0265, +0.0138]. One required group fell: class2 B on refs 0, -0.068 [-0.112, -0.029] (cause not
examined). Before any fit, the public prior alone ordered would-be A lists worse than our `pop` alone (-0.07 to
-0.08) and test-like regrouped lists no better (+0.008 [-0.029, +0.043]). Not adopted.

## Evidence

- [results/gap/sid/README.md](../results/gap/sid/README.md) with [record.json](../results/gap/sid/record.json):
  the screen ([screen.json](../results/gap/sid/screen.json), [fit.json](../results/gap/sid/fit.json)), the
  random-column control ([null_random_screen.json](../results/gap/sid/null_random_screen.json)), the pre-fit table
  ([step1.json](../results/gap/sid/step1.json)), the blocks ([blocks.json](../results/gap/sid/blocks.json)) and the
  download's checksums and licence ([sources.json](../results/gap/sid/sources.json)).
- Code: `rankers/gap_sid/build.py` (blocks and pre-fit table), `rankers/gap_sid/record.py`; screen by
  `rankers/quickscreen.py` at base revision `2e0b2c7`.

## Revisit when

A source separates PubChem depositors, so spectral-library deposits can be removed from the counts; or a
documentation prior is wanted at the retrieval stage (before the first 300 candidates) rather than as re-ranker
columns.

## Completion receipt

Recorded by `lab finish` at commit `71ac5d126c70d49461a50227ea73c85afb9c5a21` (`experiments/gap-sid.result.json`).

- `/home/dean/mass-spec-gap-sid/results/gap/sid/README.md` — SHA256 `95d8e75abb751e3ef0dbe9fb43593e81c2dada480e1e939711a711c9b577a934`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/record.json` — SHA256 `f10e444faa6594d2c97a82262f3ab0e7241c6eed9f25411bf2ae7d6c402aa589`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/screen.json` — SHA256 `1f4cc0bd0cfffdfcea5a07cff53e0ce6a64ac18887658b0a7b8e95be4fdf372c`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/fit.json` — SHA256 `461dfd2a6911698dd5d3e0863708373e547e40cef982bbc0a867ba51cc8df417`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/step1.json` — SHA256 `faa9816aaf39e05564ff87491b7101261847f37f2bbe9e4feda99e9459149397`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/blocks.json` — SHA256 `270e79a2a6a6b8fda8ef54dccb14ecd9da87b1bf44f6af07a31f9c095733e040`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/sources.json` — SHA256 `8d06025c127a72b2cd6f011f8a36ad3ce1729b81952b27eacb0359048d810977`
- `/home/dean/mass-spec-gap-sid/results/gap/sid/null_random_screen.json` — SHA256 `c40d3d208a510ebe7db63e7aa0c79c7a5576ccb39afdd8a17ca0c8d2a9c42bf9`
