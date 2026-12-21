# gap2-npfit

## Hypothesis

With GLACIER-free arms, natural-product training lists add to held-out natural products over tier 2 plus gnps lists.

## Outcome

Supported, small. Cross-fitted over the 188 `np` and `tb` dev molecules (five folds; 85 columns, 720 rounds, the
regrouped lists at 0.2 of the class-2 weight), adding the other folds' natural-product lists to tier 2 plus the 948
gnps dev molecules reads on `np` (n 171): class 1 with references +0.0114 [+0.0016, +0.0244] (7 better, 1 worse),
class 2 would-be A +0.0220 [+0.0078, +0.0380] (10 better, 2 worse), the board's two ordinary terms +0.0083
[+0.0039, +0.0135]; positive in every fold. `tb` (n 17) agrees in sign. The gnps lists over tier 2 alone gave
+0.0106 on the same two terms at the same weighting. Not adopted: GLACIER-free arms only, popular and heavily
referenced molecules only, no regrouped reading possible on this slice.

## Evidence

- `results/gap2/npfit/README.md`, `results/gap2/npfit/npfit.json`, `results/gap2/npfit/screen.md`
- `rankers/gap2_npfit/npfit.py`, `rankers/gap2_npfit/run_fits.sh`

## Revisit when

A way to give the natural-product dev molecules GLACIER columns that GLACIER did not train on exists (then repeat
with the real model's 92 columns), or natural-product lists with poorly documented answers become available.

## Completion receipt

Recorded by `lab finish` at commit `f88b4345fb482051d24f0980155866e0c241f663` (`experiments/gap2-npfit.result.json`).

- `/home/dean/mass-spec-gap2-npfit/results/gap2/npfit/npfit.json` — SHA256 `56e87a9e6c04e6191311afc1fba7e86887536ea32cf20d1a5e47b2ac58063640`
- `/home/dean/mass-spec-gap2-npfit/results/gap2/npfit/README.md` — SHA256 `c0717f4384ea199a0b8ea96ff80a3c9e746d3a703cdcb907e02754ffd9f07ee0`
- `/home/dean/mass-spec-gap2-npfit/results/gap2/npfit/screen.md` — SHA256 `d66d80804164cdcb77f6cd44b84d0644001a2e50c97bfa0c37230ed7f8b79053`
