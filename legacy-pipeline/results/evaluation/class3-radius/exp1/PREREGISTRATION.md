# Experiment 1 pre-registration: the novelty-radius class-3 condition on tier 1's dev set

Committed before any outcome of the radius conditions is computed or read (assignment `c3-radius`, task brief
`build/lab/task.md`, base `3f3b285`). Nothing below is tuned on a reading; each condition is read once.

## What was done before this commit (no outcome read)

- `benchmark/class3_radius/structures.py`: fingerprint and scaffold tables (`build/radius/structures.json`: 274,785
  library molecules, 274,634 fingerprints from the analogue scorer's shipped table and 151 computed; 1,140,414 tier-A
  pool rows).
- `benchmark/class3_radius/dump.py`: the served analogue search (`AnalogueScorer.find`) once for the 2,146 dev molecules
  under the standard class-3 mask, 1,000 deep (`build/radius/dump.json`: 46 s; 1,809 molecules reach the depth, 82 have
  no analogue). Checks, which read no answer and no outcome:
  - **prefix**: a second search at the standard 100 equals the deep list's first 100 for 100 of 100 sampled molecules;
  - **post-filter against the real search** under each of 60 sampled molecules' own radius masks: the first 20
    analogues (the channel's relatives) are identical in 180 of 180 (molecule, condition) pairs at r0.7, r0.5 and the
    scaffold variant; the full 100 in 60, 58 and 57 of 60. The differences are rows that enter the real search's
    10,000-row exact stage (`EXACT_K`) once hidden rows leave it, which post-filtering cannot see. They touch only the
    features computed over all 100 analogues (`ap`, `ap_ent`, `tan_max`, `n50`, `top_sim`), for about 3 % of molecules
    at the widest conditions. Accepted as a documented approximation.
- `tests/test_class3_radius.py`: the exact condition reproduces the channel's choice on a synthetic fixture, and on six
  real dev molecules the standard search's analogues, relatives, candidates and P (without the ranker columns, which
  take the same candidates); a wider radius hides a superset.

## The conditions

Per dev molecule, the standard class-3 hidden set (`benchmark.conditions`: every tier-1 molecule and its aliases, in
the library and the pool) plus:

| condition | also hidden |
|---|---|
| `exact` | nothing (the standard condition) |
| `r0.9`, `r0.8`, `r0.7`, `r0.6`, `r0.5` | every library structure and pool row with Morgan (radius 2, 2,048 bits) Tanimoto to the answer >= t |
| `scaffold` | every library structure and pool row with the answer's generic Murcko scaffold (an acyclic answer: nothing more) |

How each reaches the channel (`predict/class3/`), everything else unchanged (model `predict/class3/channel_c3.json`,
rule slots 2, 5 and 10 with P >= 0.02 and no library gate, the edit table, 20 relatives, 300 candidates, pairs on):
- **library**: the analogue list is the deep list without the hidden keys, cut at 100 (`core.filter_analogues`): the
  relatives (the first 20 with a SMILES) and every analogue feature come from it;
- **pool**: a candidate that is a pool row (tiers A and B, its metric key or InChIKey block, at its own mass within 1
  ppm) is left to the pool only when that row is visible; a row the condition hides no longer removes it
  (`core.select_radius`). The pool's own list never holds the answer under class 3 (poolstruct reads 0.0000), so the
  channel's reciprocal rank is 1/slot of the first chosen candidate the competition's scorer accepts
  (`core.reciprocal_rank`); this needs the pool's list to hold at least 9 keys before slot 10, which `read1.py
  --stage exact` checks (the visible pool keys within the merge's 5 ppm window).

**Truncation**: a (molecule, condition) is truncated when its deep list is at the 1,000 depth and fewer than 20
relatives (or 100 analogues) remain. The rate is reported per condition and group.

## The set and groups

Tier 1's dev set only: 2,146 molecules (`rankers.realistic.dev_mask`; the final slice is never read). Groups
(`rankers.realistic.group_masks`): would-be A (894), would-be B (242), would-be 3 (1,010), and all. Tier 2 (the
channel's training tier) is not read.

## The readings, for each condition and group

1. The shared novelty diagnostics (`novelty.py`, spec `t1class3`): `nn_lib`, `nn_poolA`, `scaffold_seen`; the bin
   shares over [0, 0.3), [0.3, 0.5), [0.5, 0.7), [0.7, 0.85), [0.85, 1.0] and the median.
2. Oracle reach (`oracle.py`: `rankers/class3/oracle.py`'s definition, the relatives drawn from the radius-visible
   library).
3. Real reach: the answer among the channel's candidates (the table's `is_answer`).
4. Rank given reach: over the reached molecules, the mean of 1/(the answer's rank by P among the candidates) and the
   share ranked first.
5. The channel's class-3 MRR under its registered rule, with the share of molecules taking candidates and the answer's
   slots.
6. Paired against `exact`: the difference of 1, 3, 4 and 5 with a 95 % percentile bootstrap interval (2,000 resamples
   of molecules, seed 0, the same resamples for every condition, so each molecule's readings stay paired: clustered by
   molecule), and the share of the exact MRR retained (ratio, same bootstrap).
7. Edit families (`predict/class3/edits.json`'s `family`; a pair counts for both): the reached molecules per family
   and condition, and the share kept against exact.

## The exact check comes first (`read1.py --stage exact`)

The exact condition must reproduce the recorded read (`results/rankers/class3/read_c3.json`, `yields.json`), within:

| reading | recorded | tolerance |
|---|---|---|
| class-3 MRR, dev set | 0.0446 | +-0.0010 |
| would-be A | 0.0943 | +-0.0020 |
| would-be B | 0.0256 | +-0.0025 |
| would-be 3 | 0.0051 | +-0.0010 |
| reach (molecules) | 235 (A 205, B 15, 3 15) | +-3 molecules each |

The tolerances allow a few molecules to change (one would-be-B answer at slot 2 is 0.0021): the recorded tables were
built on the laptop, these on the remote, and the ranker's query and structure embeddings and the analogue search's
floating point may differ at the last digits. `read1.py --stage all` refuses to run until the check passes. **Fallback,
only if it fails**: find out why (the analogue lists, the candidates, P, the pool-row check, the slots) and report the
discrepancy as experiment 1's result; no other condition is read.

## What would change a decision

- **The share of the exact MRR retained at `r0.7` on would-be A** (the group behind the +0.0943) decides how the
  class-3 reading is reported. Upper 95 % limit below 0.5: the reading is mostly analogue proximity, the exact
  condition alone overstates class 3, and every class-3 reading should carry a radius reading beside it (experiment 2
  sets which). Lower limit at or above 0.8: proximity explains little, and the exact condition stays the reference.
  In between: report both and let experiment 2's calibration weigh them.
- The same read on all dev molecules and on the scaffold variant is reported beside it as information.
- Edit families, truncation and the novelty diagnostics are information.

## Exposure

The tier-1 molecules are excluded from the contrastive ranker's training (`benchmark/frozen/exclude_keys.txt`); the
channel's model was fitted on tier 2; the analogue search reads library spectra only. Tier 1's dev readings are
therefore free of the ranker's training exposure. The diagnostics read structures only.
