# gap-transfer

## Hypothesis

Trees fitted on tier 2 plus the gnps-slice timsTOF dev lists read better on the Enveda natural-product slice than trees fitted on tier 2 alone (GLACIER-free arms).

## Outcome

Supported for class 1, not established for class 2 would-be A, no reversal. Two quick-screen fits without GLACIER's
columns (85 features, 720 rounds, 8 threads): base_ng on tier 2, gnps_ng on tier 2 plus the 948 gnps-slice dev
would-be A and B molecules (706 + 242). Read on the `np` (171) and `tb` (17) dev molecules, none of which is in
either arm's training rows or shares an answer with a training molecule; paired bootstrap, 2,000 resamples, seed 0.

- `np`: class1_refs +0.051 [+0.030, +0.078] (26 better, 1 worse); class2_A +0.016 [-0.006, +0.038] (16 / 7).
- `tb`: class1_refs +0.088 [-0.029, +0.216] (4 / 1); class2_A +0.074 [+0.000, +0.172] (3 / 0).
- Beside it, gap-crossfit on the gnps-heavy clean set: class1_refs +0.029, class2_A +0.043; the null control moves
  these groups by +0.004 and +0.005.
- Not readable here: regrouped would-be-B lists (no natural-product would-be-B molecule), molecules without public
  spectra (all 188 have references), arms with GLACIER.

## Evidence

- [results/gap/transfer/README.md](../results/gap/transfer/README.md), record
  [transfer.json](../results/gap/transfer/transfer.json), table [screen_np.md](../results/gap/transfer/screen_np.md),
  fit records [fit_gnps_ng.json](../results/gap/transfer/fit_gnps_ng.json) and
  [fit_base_ng.json](../results/gap/transfer/fit_base_ng.json); script `rankers/gap_transfer/transfer.py`.

## Revisit when

gap-crossfit's follow-up (regrouped lists for tier-1 would-be-A molecules, or the regrouped share restored) has a
candidate: fit it once more without the `np` and `tb` molecules and read them the same way, to confirm that the
class-1 gain stays and that class 2 would-be A does not turn negative on natural products.

## Completion receipt

Recorded by `lab finish` at commit `ddae1abbf7ab138406f0f6d457e0179b15d45115` (`experiments/gap-transfer.result.json`).

- `/home/dean/mass-spec-gap-transfer/results/gap/transfer/README.md` — SHA256 `a9d6edbc676489d77eba6a48be7a88fc3f650369b7785b89a8f3c769f6d79438`
- `/home/dean/mass-spec-gap-transfer/results/gap/transfer/transfer.json` — SHA256 `f57523a63a978925335b324ab9e2cc20885b4b0f0ba99246b57365ad22716ce1`
- `/home/dean/mass-spec-gap-transfer/results/gap/transfer/screen_np.md` — SHA256 `716917896a2ffb627880f70ac827a5a13eb9efecec72c75067aa172966374ded`
- `/home/dean/mass-spec-gap-transfer/results/gap/transfer/fit_gnps_ng.json` — SHA256 `aaa8bef43c074231beb9c0821361ab33bfc53dfab80a11b14e9b8a4a28e045fa`
- `/home/dean/mass-spec-gap-transfer/results/gap/transfer/fit_base_ng.json` — SHA256 `9ce779dbe034fda1112f9363782370976e5693a458b8b29b658d85a3e127f9d4`
- `/home/dean/mass-spec-gap-transfer/rankers/gap_transfer/transfer.py` — SHA256 `31eeecf4c4af3067d1545ada62af428d243ae6c5063fd67aaba58912639ed611`
