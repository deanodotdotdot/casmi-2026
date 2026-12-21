# The gap round: why we are behind the public leaderboard, and ten short experiments (6 November 2026)

The manager's record of one session. The user asked why our best public score, 0.404 (kernel v16), is behind the
leaderboard (leader 0.537, the open public notebooks 0.48; [snapshot](manager/leaderboard_2026-11-06.txt)), and for
short experiments to close the gap. Ten experiments ran, up to three at a time, each in its own worktree and each
merged here as evidence and tooling only. Nothing is registered, no serving code changed, nothing was pushed to
Kaggle, and the champion is unchanged. Every number below is in the experiment's own record, linked from its row.

## What the investigation found before the experiments

- **The dev benchmark overstates us by about 0.10.** The champion reads 0.914 (class 1), 0.847 (class 2 would-be A)
  and 0.56 to 0.58 (regrouped would-be B) on the GLACIER-clean dev set
  ([remote baseline](../bootstrap/2026-11-05_remote_baseline.json)). At the board's shares (p1 0.19, p2A 0.28,
  p2B 0.16; [Kaggle readings](../kaggle/README.md)) that is about 0.50. The board says 0.404.
- **The training tier does not look like the test.** The trees are fitted on tier 2 only: 699 molecules measured on
  Orbitrap and QTOF, every one with other reference spectra and every one in COCONUT. The hidden test is timsTOF and
  its class 2 has no public spectra.
- **What the public pipeline is** (read from six public notebooks, never run;
  [list](manager/public_notebooks.json)): one shared lineage, a main engine over training structures plus COCONUT
  (710,701 candidates) scored by fingerprint models trained on all of train, a gated PubChem channel ordered by
  `z(fingerprint score) + 0.15 * pop` with `pop = ln(1 + substance records) + ln(1 + PubMed articles)`, a second
  engine with analogue propagation, GLACIER and ICEBERG re-ordering within a formula, and a neural fusion that
  leaves rank 1 alone. Its own version table shows the later documentation refinements (spectral-library and
  natural-product bonuses, LOTUS references, synonym counts) moving its board score by 0.000 to 0.001. The step that
  mattered was the prior that made PubChem-only candidates rankable at all, which our tier B with regrouped training
  already does another way.

## The quick screen

`rankers/quickscreen.py` (new, on `main`) fits the champion's recipe once, without its five-fold cross-validation,
and reads candidate minus base with the standard dev reader. About four minutes per candidate against 47 for a full
refit. Controls the manager ran ([manager/](manager/)):

- A random extra column moved dev groups by up to 0.02 when each arm chose its own rounds (363 against 720). Every
  screen of the round therefore uses the base arm's 720 rounds.
- At fixed rounds the same random column moves a group by up to about 0.01. Changing only the seed moves a group by
  up to 0.017, a refs-0 subset by up to 0.032, the expected board delta by 0.0013 and the test-like board delta by
  0.003 ([gap-bag](bag/README.md)). The molecule-bootstrap intervals do not contain this noise.
- The manager refitted the two documentation candidates at fixed rounds from the experimenters' blocks; both read as
  the experimenters reported.

"refs 0" below means dev molecules with no other public reference spectrum, the closest thing dev has to the test's
class 2. "Test-like board delta" is `0.19 x class 1 + 0.28 x would-be A (refs 0) + 0.16 x regrouped (refs 0)`.

## The ten experiments

| # | experiment | question | outcome |
|---|---|---|---|
| 1 | [gap-anatomy](anatomy/README.md) | Where does the champion lose on refs-0 molecules? | Would-be A 0.642 (n 51), regrouped would-be B 0.40 (n 78). A same-formula isomer leads in 16 of 18 and 28 of 30 losing lists, worth 0.20 and 0.24; the ranker, GLACIER and the analogue score prefer the wrong isomer in 60 to 83 % of them. 17 of 78 would-be-B answers are outside the mass window. |
| 2 | [gap-sid](sid/README.md) | Do PubChem substance-record counts add to the trees? | Null. Expected board delta -0.000 [-0.007, +0.006] at fixed rounds; alone, the public `pop` orders would-be-A lists worse than ours (0.33 against 0.41). |
| 3 | [gap-coconut](coconut/README.md) | Do COCONUT's own documentation fields add? | Negative. Class 2 would-be A -0.060 [-0.082, -0.039] at fixed rounds: the trees learn a COCONUT-membership habit on tier 2 that dev does not share. |
| 4 | [gap-window](window/README.md) | Are the mass-window misses the method's or the dev records'? | The records'. Refs-0 gnps uploads are within 5 ppm for 76 % of molecules, the Enveda slice for 98 %; no label errors. Without the 15 molecules beyond 10 ppm the champion reads 0.712 and 0.464. The Enveda centre is -1.48 ppm; the 5 ppm tier-B window stays. |
| 5 | [gap-crossfit](crossfit/README.md) | Does training the trees on the timsTOF tier too help (five-fold cross-fitted)? | Yes on the ordinary groups: class 1 +0.029 [+0.017, +0.041], would-be A +0.043 [+0.027, +0.059]; regrouped -0.011 and -0.020, because the added rows cut the regrouped lists' weight share from 0.196 to 0.153. Expected board +0.014 [+0.007, +0.022]. |
| 6 | [gap-ablate](ablate/README.md) | Does any family of the champion's columns hurt the refs-0 molecules? | No. Refs-0 lists lean on the analogue columns (regrouped refs 0: -0.10 without them) and little on GLACIER (-0.025 against -0.112 for molecules with references). |
| 7 | [gap-bag](bag/README.md) | What is the seed noise, and does a five-seed bag help? | The noise floor above. The bag reads +0.002 [-0.001, +0.005] at 6.5 times the scoring time: dropped. |
| 8 | [gap-crossfit2](crossfit2/README.md) | The cross-fit with the regrouped share held at the recipe's 0.2. | Keeps the gains and stops the loss: class 1 +0.028 [+0.017, +0.039], would-be A +0.042 [+0.026, +0.058], regrouped -0.000 and -0.003, would-be A refs 0 +0.065 [+0.018, +0.119]. Expected board **+0.017 [+0.010, +0.024]**, test-like board +0.021 [+0.006, +0.037]. |
| 9 | [gap-transfer](transfer/README.md) | Does training on gnps timsTOF lists transfer to the Enveda natural-product slice? | For class 1, yes: +0.051 [+0.030, +0.078] (n 171, 26 better, 1 worse). For class 2 would-be A it is positive but not established: +0.016 [-0.006, +0.038]. It does not reverse. |
| 10 | [gap-npdoc](npdoc/README.md) | Do the documentation columns of 2 and 3 read differently on the natural-product slice? | No. COCONUT loses more there (-0.074 [-0.107, -0.044]); substance counts show nothing. Both dropped, COCONUT for good. |

## What it says about the gap

1. **No single missing feature explains it.** The obvious candidate, the public pipeline's documentation prior, adds
   nothing as re-ranker columns on dev, on the natural-product slice or, by the public lineage's own version table,
   in its later forms on the board.
2. **The loss on test-like molecules is isomer ranking.** Once the precursor-noise records are set aside, what is
   left is same-formula isomers ranked above the answer, where our spectral evidence prefers the wrong isomer and
   only the analogue columns carry weight. No column tried this round, or in the earlier energy and physics rounds,
   moves that.
3. **One thing does help: the re-ranker never trained on the test's instrument.** Adding the timsTOF dev lists to the
   trees' training rows, with the regrouped share held at 0.2, is worth about +0.017 on the expected board. That is
   ten times the seed noise of that estimate and about a fifth of the distance to the public notebooks; it is below
   the board's 0.03 noise floor, so the board alone will not confirm it.
4. **Dev still overstates us after all of this.** With the refs-0 subset cleaned of precursor noise the board
   arithmetic reads 0.44 to 0.45, against 0.404; the Enveda natural-product slice reads 0.88 on class 2 without
   GLACIER. The hidden test's class 2 is harder than any slice we hold, so offline gains of this size cannot be
   promised on the board.

## What the manager recommended, and what was done since

- **The final model of experiment 8 is built** (the user's instruction after the round; [gap-final](final/README.md)):
  tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules, the regrouped share held at 0.2, fitted exactly
  as experiment 8 measured it (720 rounds, 8 threads; not the champion's round selection, as that record explains).
  Its fit code reproduces experiment 8's fold-0 model tree for tree, the champion's lists are unchanged on the
  40-molecule placeholder subset and the new variant runs there.
- **It was submitted once and is now the champion.** Kernel v20, submission 58064031, public **0.420**, +0.016 over
  v16's 0.404 (the cross-fit expected +0.017; the difference is inside the board's 0.03 noise floor). By the user's
  rule of the same day, the best-scoring Kaggle submission is the champion ([POLICY.md](../../POLICY.md)), and
  `champion.json` names it. Still open: the one final-slice read, and selecting the finals on Kaggle.
- **The larger levers need the user's decision**: retraining the contrastive ranker without the benchmark hold-out
  for the final model (its training excludes the 5,806 benchmark molecules, among them every Enveda
  natural-product example; `ranker/README.md`), which needs a GPU; isomer-level spectral evidence fitted to timsTOF;
  or running the public pipeline as a second engine and fusing the two lists.
- **Small and free**: recentre the tier-B window by -1.5 ppm when the window code is next touched (3 Enveda answers
  in 171).

## Housekeeping

- The ten worktrees `/home/dean/mass-spec-gap-*` are left in place with their assignments closed; `gap-sid`'s
  `build/gap_sid/raw` holds the 2.2 GB substance-count download (CC0; hashes in [sid/sources.json](sid/sources.json)).
- The Kaggle CLI answered "Authentication required" from about 15:47 UTC; it needs a login before any submission.
- A session that goes idle while waiting on a background job can stop behind a settings dialog; the round's later
  briefs tell experimenters to wait in the foreground.
