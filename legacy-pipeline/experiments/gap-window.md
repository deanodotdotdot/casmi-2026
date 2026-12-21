# gap-window

## Hypothesis

Most mass-window misses on refs-0 dev molecules are properties of those dev records (labels) rather than of the method; the rest are recoverable by a 10 ppm or recentred tier-B window.

## Outcome

Half right (6 November 2026; diagnosis only, nothing fitted). The misses are a property of the dev records, but not
of their labels: no dev record is beyond 20 ppm (the cleaning limit) and no miss matches under another adduct. The
refs-0 records, all from the `gnps` slice and 78% with one spectrum, have noisy precursor m/z: 24% beyond 5 ppm and
12% beyond 10 ppm, against 2.3% and 0% on the Enveda slice (centred at -1.48 ppm [-1.63, -1.25]). Of the 29
GLACIER-clean refs-0 misses, 14 are at 5 to 10 ppm and 15 at 10 to 20 ppm. A 10 ppm tier-B window reaches 7 of T-B's
17 absent answers (at most +0.090 of its MRR) for 1.66 times the tier-B rows; a +/-5 ppm window recentred on the slice
median adds 1 T-B and 3 Enveda answers for 0.98 times the rows. Without the 15 refs-0 molecules beyond 10 ppm the
champion reads 0.712 (T-A, n 46) and 0.464 / 0.438 (T-B kept / resampled, n 68) instead of 0.642 and 0.404 / 0.382,
and the brief's board arithmetic reads 0.44 to 0.45 instead of 0.415. Recommendation: keep the 5 ppm tier-B window;
read the refs-0 subset with and without the listed molecules.

## Evidence

- [results/gap/window/README.md](../results/gap/window/README.md), record
  [window.json](../results/gap/window/window.json) (the 15 ids: `artefact_ids.glacier_clean_refs0_10_to_50ppm`).
- Script: `rankers/gap_window/window.py`, run on base `e59409a`.

## Revisit when

A wider or recentred window is proposed for the serving path (measure S4's first 300 and MRR on a rebuilt table: the
cost here is counted in pool rows only), or evidence appears on the precision of the hidden test's precursors.

## Completion receipt

Recorded by `lab finish` at commit `baba5d67e8916fb8af9cdde48a7b1fa0d8461b31` (`experiments/gap-window.result.json`).

- `/home/dean/mass-spec-gap-window/results/gap/window/README.md` — SHA256 `864493e4f1a5eec48e82e668f020357bc2ccf2c395983057a0729363624c9f75`
- `/home/dean/mass-spec-gap-window/results/gap/window/window.json` — SHA256 `f40f46e3fc08344b0a629a066df835c05419b1ccef7d5795adabb90652991433`
- `/home/dean/mass-spec-gap-window/rankers/gap_window/window.py` — SHA256 `2d8d9a9a398312499f78abf5fcbcca33523df41377f953668531bf97e5384866`
- `/home/dean/mass-spec-gap-window/experiments/gap-window.md` — SHA256 `af13e14d29769a60dd383744de3f573381ec26040163be5178cd5ec4f0e53381`
