# gap-final

State: **built**, not submitted, final slice not read. The model and tooling are on `main`; the variant is registered
only in the worktree `/home/dean/mass-spec-gap-final`.

**Closed 7 November 2026.** The model was submitted on 6 November (kernel v20, submission 58064031, public 0.420) and is
the champion; the variant is registered on `main`, and the final slice is still unread. The assignment's worktree and its
branch were removed, the branch's tip kept as the tag `archive/lab-gap-final`; nothing of it was unmerged in content
([the cleanup record](../results/lab/worktree_cleanup_2026-11-07.md)). The receipt below names paths in the removed
worktree: its files are the ones committed under `results/gap/final/`, with the same hashes.

## Hypothesis

The experiment-8 recipe fitted on tier 2 plus all 609 GLACIER-clean would-be A and B dev molecules is a servable
model; the cross-fit of gap-crossfit2 is its estimate (expected board +0.017 [+0.010, +0.024]).

## Outcome

`predict/rerank_model_combined3_regroup_top300_poolstruct_t1.json` (720 trees, sha256 `b3b0619b…d5f42f`): the
champion's 92 columns fitted on 1,308 molecules, the regrouped lists at 0.2000 of the class-2 weight, 720 rounds, 8
threads. The fit code reproduces gap-crossfit2's fold-0 model tree for tree. On the 40-molecule placeholder subset the
champion's file is byte-identical to the record of 6 November and the new variant writes valid lists (25 guesses
each, placeholder MRR 1.0 over the 40, no first guess changed). It has no dev reading of its own.

## Evidence

- `results/gap/final/README.md`, `fit.json`, `check_fold0.json`, `subset.json`.
- Scripts: `rankers/gap_final/fit.py`, `register.py`, `subset.py`, `subset_run.sh`; test `tests/test_gap_final.py`.
- The estimate: `results/gap/crossfit2/README.md`; the transfer reading: `results/gap/transfer/README.md`.

## Revisit when

- The user authorizes a submission or the final-slice read (one read, logged; never a selector).
- The champion changes: the model is the champion's variant with other trees, and must be rebuilt on a new champion.

## Completion receipt

Recorded by `lab finish` at commit `feb08657579084891d4f98b50cdd2babfefe1624` (`experiments/gap-final.result.json`).

- `/home/dean/mass-spec-gap-final/results/gap/final/README.md` — SHA256 `0583702e3bc782b61c7670736f4078e49649b87ef2612569ad001cdd3ec89335`
- `/home/dean/mass-spec-gap-final/results/gap/final/fit.json` — SHA256 `aee0663ba0a501eea55ca3fc135eac64962d1ca5ee412bc77d5fc0b9c742c874`
- `/home/dean/mass-spec-gap-final/results/gap/final/check_fold0.json` — SHA256 `1aa1a1dc10aa8f1ef79474f3abe6a2cda535c56c23dd6e7fe12753be2f67dc1d`
- `/home/dean/mass-spec-gap-final/results/gap/final/subset.json` — SHA256 `429ec9ed3f38fc9c515c4fb2b203c45337e976d0c9721629edff790d7c090aa3`

## After the build (6 November 2026)

Submitted once on the user's authorization: kernel v20, submission 58064031, public 0.420 (+0.016 over v16). By the
user's rule that the best Kaggle submission is the champion, the variant is registered on `main` and `champion.json`
names it. See `results/gap/final/README.md`, "Since then".

