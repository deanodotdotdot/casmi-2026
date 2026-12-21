# gap2-masked

## Hypothesis

The non-clean dev molecules' lists with GLACIER's columns blanked can be added to the experiment-8 cross-fit without
cost on the 609 clean molecules.

## Outcome

Not shown, and no help (6 November 2026). With 527 molecules' lists added (515 would-be A, 12 would-be B; 157
natural-product), GLACIER's seven columns all NaN, no group moved beyond the seed noise and every paired interval
against experiment 8 includes zero, but both board deltas read lower by more than a reseed moves them: expected
board -0.0018 [-0.0063, +0.0027] (seed 0.0013), test-like board -0.0091 [-0.0240, +0.0035] (seed 0.003). The lean
is on would-be-A lists: class2_A -0.0089 [-0.0201, +0.0021], its refs-0 subset -0.0320 [-0.0818, +0.0063] (n 51).
GLACIER's share of the trees' gain fell from 0.051 to 0.041 (base 0.036). Not adopted.

## Evidence

- [results/gap2/masked/README.md](../results/gap2/masked/README.md), [masked.json](../results/gap2/masked/masked.json),
  [screen.md](../results/gap2/masked/screen.md)
- Script: `rankers/gap2_masked/masked.py`. Base revision `e127f52`.

## Revisit when

`gap2-npfit` (or any reading on the natural-product slice) shows that training on the non-clean natural-product
lists gains more than about 0.01 on the test-like board: then read this cross-fit on that slice with a second seed.
The 609 clean molecules hold 14 natural-product molecules, so this experiment says nothing about that gain.

## Completion receipt

Recorded by `lab finish` at commit `d2a4453ce5c25caef5002c50eedae520db7fcb42` (`experiments/gap2-masked.result.json`).

- `/home/dean/mass-spec-gap2-masked/results/gap2/masked/masked.json` — SHA256 `3051d5ddff14f2514097ba5f6ab11981f92d04ff064a7a1ac3d7c7b2eace37a1`
- `/home/dean/mass-spec-gap2-masked/results/gap2/masked/README.md` — SHA256 `222bfc28e949d1aaf4f3baa09843be242246eecf50f401eeeda5c1cd180b07c1`
- `/home/dean/mass-spec-gap2-masked/results/gap2/masked/screen.md` — SHA256 `c883ff1accc3b7953438d8a4c68c72c2583431106d23e5636b9dae18ab5fc74a`
- `/home/dean/mass-spec-gap2-masked/rankers/gap2_masked/masked.py` — SHA256 `f63ded92d5f031abfd9dd786c631688ce72ed2c8829a201c81d70c706cbc419d`
