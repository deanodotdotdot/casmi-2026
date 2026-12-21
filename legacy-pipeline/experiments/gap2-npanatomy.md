# gap2-npanatomy

## Hypothesis

On the Enveda natural-product slice the recipe loses reciprocal rank to identifiable causes in each class, and the loss is uneven across adducts, polarities and spectrum counts.

## Outcome

Half confirmed (6 November 2026; a diagnosis with the GLACIER-free recipe, a lower bound on the champion; 171 np dev
molecules beside 706 gnps would-be A).

- Causes, identified: both classes lose 0.12 (MRR 0.877 class 1, 0.878 class 2), nearly all to same-formula isomers
  (32 of 32 and 29 of 30 leaders; 0.117 and 0.107 at stake); the first stage costs at most 0.012.
- New: the visible references buy the model nothing on np (class 1 minus class 2 -0.001 [-0.044, +0.043]; gnps
  +0.041 [+0.020, +0.064]), while ordering by `lib_best_cosine` alone reads 0.952 in class 1: the model is 0.075
  [0.044, 0.110] below its own column (29 molecules worse, 4 better), at molecules with more than 50 reference
  spectra on np and gnps alike (-0.084 both). In class 2 a third of the leaders are library-hit isomers.
- Unevenness, not established: no interpretable adduct, polarity or spectrum-count cell differs from the rest beyond
  its interval (no `[M+H]+`, n 29: -0.064 and -0.088; one spectrum, n 23: -0.06; negative only is 13 molecules).

Nothing to adopt; two no-fit readings recommended (the top library hit's cosine and margin against whether it is the
answer, class 1 beside class 2; gap-transfer's arm against the `lib_best_cosine` order on np class 1).

## Evidence

- [results/gap2/npanatomy/README.md](../results/gap2/npanatomy/README.md), every number in
  [npanatomy.json](../results/gap2/npanatomy/npanatomy.json); all tables in
  [tables.md](../results/gap2/npanatomy/tables.md); the fit and its check read in `fit.json` and `screen_all.json` there.
- Script: `rankers/gap2_npanatomy/npanatomy.py` (rank check against the quick-screen read: 825 and 877 molecules agree).

## Revisit when

A GLACIER whose training excludes the np molecules exists (the champion can then be read on all 171), or a class-1
candidate (a gated library-leader rule, a cosine-margin column, trees trained on timsTOF np lists) needs its stake:
0.075 on np class 1, 0.014 at the board's class-1 share.

## Completion receipt

Recorded by `lab finish` at commit `43afcba9f9119a87f35050566c8ddbcca32d41e0` (`experiments/gap2-npanatomy.result.json`).

- `/home/dean/mass-spec-gap2-npanatomy/results/gap2/npanatomy/README.md` — SHA256 `ca1062582cdb5b2633795df2a5045d1461d7bddec13d097b1191f3812cd7ec7c`
- `/home/dean/mass-spec-gap2-npanatomy/results/gap2/npanatomy/npanatomy.json` — SHA256 `72c843978144ba9165bb6066e55d61ea8e682b43975b710e1d80a36a8a25d92c`
- `/home/dean/mass-spec-gap2-npanatomy/results/gap2/npanatomy/tables.md` — SHA256 `a51539143d779f763ddd52327baf3fe2671193ee7f4cc7c6741ab9eefba2c6c5`
- `/home/dean/mass-spec-gap2-npanatomy/results/gap2/npanatomy/fit.json` — SHA256 `be925b92ea604e9763dc9b5603d40fda374e2770cd6f4a95dc36318e7a3b9e8f`
- `/home/dean/mass-spec-gap2-npanatomy/results/gap2/npanatomy/screen_all.json` — SHA256 `eb753a9b7d6f27b0d8f493bb94b2cca07623fa66dbaf729bac97b46e87953de7`
