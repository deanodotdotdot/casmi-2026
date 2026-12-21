# The second gap round: five short experiments (6 November 2026)

The manager's record. After the [first round](../gap/README.md) the user asked for five more short experiments on
things not tried before. They ran up to three at a time, each in its own worktree, each merged here as evidence and
tooling only. Nothing was registered and no serving code changed by this round. All five read against the
quick screen's base arm (the tier-2-only recipe of the champion at the time, kernel v16) or against experiment 8's
cross-fit; the champion changed during the round for another reason (kernel v20 scored 0.420 and the user ruled that
the best Kaggle submission is the champion; [Kaggle record](../kaggle/README.md)).

Read every difference against the noise floor of the first round ([gap-bag](../gap/bag/README.md)): a reseed moves a
dev group by up to 0.017, a refs-0 subset by up to 0.032, the expected board delta by 0.0013 and the test-like board
delta by 0.003.

| # | experiment | question | outcome |
|---|---|---|---|
| 1 | [gap2-experts](experts/README.md) | Do two sets of trees, one for lists with a library hit above the cutoff and one for lists without, beat the single model? | No. Routing moves reciprocal rank between groups: class 1 +0.011, class 2 would-be A -0.014, regrouped resampled +0.020; expected board +0.000 [-0.005, +0.006], test-like board -0.007 [-0.022, +0.008]. Dropped. |
| 2 | [gap2-npfit](npfit/README.md) | With GLACIER-free arms, do natural-product training lists add to held-out natural products over tier 2 plus gnps lists? | Yes. On the 171 natural-product dev molecules, cross-fitted: class 1 +0.011 [+0.002, +0.024], class 2 would-be A +0.022 [+0.008, +0.038], every fold positive. About 150 natural-product molecules add as much there as 948 gnps molecules did. |
| 3 | [gap2-masked](masked/README.md) | Can the 527 non-clean dev molecules train the real model with GLACIER's columns blanked, at no cost on the 609 clean ones? | Not shown to be free. Against experiment 8's cross-fit, paired: no group beyond the noise, expected board -0.002 [-0.006, +0.003], test-like board -0.009 [-0.024, +0.004], class 2 would-be A lower in four of five folds. It cannot say what the rows do for natural products (14 of them among the 609). Not adopted. |
| 4 | [gap2-monotone](monotone/README.md) | Do trees constrained to use each piece of evidence in its known direction read better? | Slightly, inside the noise: 45 columns constrained (list fixed on tier 2 before the read); expected board +0.004 [-0.002, +0.010], test-like board +0.004 [-0.009, +0.016]; class 2 would-be B +0.028 beyond its floor, regrouped resampled -0.017. Not adopted on its own. |
| 5 | [gap2-npanatomy](npanatomy/README.md) | Where does the recipe lose on the Enveda natural-product slice, by class and by what the query looks like? | Isomers again (the leader is a same-formula isomer in 32 of 32 and 29 of 30 losing lists) and almost nothing before re-ranking. New: in class 1 the trees read 0.877 where ordering by the library cosine alone reads 0.952 (29 molecules worse, 4 better), at molecules with more than 50 reference spectra. Nothing established by adduct, polarity or spectrum count. |

## What the round says

1. **Model-structure changes do not move the board estimate.** Routing by the library hit nets nothing; monotone
   constraints are worth at most a few thousandths. With the first round's bagging, three ways of reshaping the same
   trees on the same rows have now read as nulls.
2. **In-domain training lists are the lever that keeps paying.** The first round's gain came from timsTOF lists;
   this round shows natural-product lists add again on natural products, most in class 2, which gnps lists barely
   moved. The obstacle is GLACIER: most natural-product dev molecules were in its training set, and blanking its
   columns on those rows is not free on the molecules where we can measure.
3. **A new, specific loss in class 1 on natural products.** With the references visible, the trees are 0.075 below
   the plain library-cosine order on the natural-product slice, 0.014 at the board's class-1 share if the test's
   class 1 looks like that slice. The first round's transfer reading (+0.051 on the same slice from timsTOF training)
   is most plausibly part of the same item, so the champion may already hold some of it. An earlier class-1 guard
   was read on the gnps-dominated clean set, where this loss does not show.

## What the manager would look at next (not done)

- A library-leader rule or margin column for class 1, read on the natural-product slice beside its class-2 cost
  (10 of the 30 class-2 leaders there are isomers that are library hits themselves), for the champion's recipe.
- Natural-product lists in the real model by a route that does not blank GLACIER: a GLACIER-free second model for
  those rows, or GLACIER refitted without them (a GPU job).
- The monotone arm inside experiment 8's cross-fit, if a cheap extra is wanted.

## Housekeeping

- Two cross-fits (experiments 2 and 3) ran side by side with five fits each and exhausted the machine's memory; the
  kernel killed several of their fits and both experimenters reran them. The briefs allowed folds in parallel; later
  rounds should not run two cross-fits at once. The kernel log is not readable from this account, so whether any
  other user's short-lived process was hit is not known; their long-running services stayed up.
- The five worktrees `/home/dean/mass-spec-gap2-*` are left in place with their assignments closed.
