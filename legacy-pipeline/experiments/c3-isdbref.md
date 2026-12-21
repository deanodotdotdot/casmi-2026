# c3-isdbref

State: **completed**. Tooling and evidence only; the served channel is unchanged.

## Hypothesis

Adding ISDB (CFM-ID 4 simulated spectra of LOTUS natural products) as extra analogue-search references lets the class-3
channel find relatives that have no measured spectrum. That should raise its reach and class-3 MRR on tier-1 dev under
both the exact and the r0.7 radius condition.

The candidate, fixed before any read, is arm 1:
- the channel's 20 measured relatives plus the best 10 ISDB structures not among the molecule's measured analogues;
- their similarities in the channel's own features, and one `isdb_only` flag;
- refitted on tier 2 by `rankers/class3/fit.py`'s procedure;
- the cap and the rule unchanged.

Arm 0 is the channel refitted on measured relatives only.

## Outcome

**The pre-registered bar is met, but the effect is small and confined to natural products.**

- **Reproduction.** Arm 0's tier-1 tables under the registered model reproduce the radius tool molecule for molecule
  (0.0446 / 0.0248). Arm 0's refit reads 0.0451 / 0.0249, within the stated tolerance.
- **Class-3 MRR, arm 1 minus arm 0, dev (2,146 molecules):**
  - exact: +0.0023 [+0.0005, +0.0043];
  - r0.7: +0.0022 [+0.0009, +0.0037].
- **Reach.** Real reach goes from 235 to 250 (exact) and from 152 to 167 (r0.7), with none lost. Every gained molecule is
  reached through ISDB relatives only, mostly structures without a measured spectrum. Oracle reach goes from 444 to 506
  and from 345 to 416.
- **The gain is all would-be A:**
  - would-be A: +0.0058 (exact) and +0.0053 (r0.7);
  - would-be B and would-be 3: no reach gain, MRR -0.0008 to 0.
- **The cost.** Arm 1 takes candidates for about 2 points more molecules in every class, including +2.05 [+0.89, +3.31]
  points under the class-1 mask.
- **Exposure.** The answers' own ISDB spectra are hidden (0 audit violations; tested). CFM-ID's METLIN training may still
  flatter the relatives' simulated spectra for METLIN chemotypes, which cannot be measured here.

On the board this is about +0.0007 at a class-3 share of 0.3. That is unresolvable, so the served channel is not changed
and no GPU follow-up is justified.

## Evidence

- **Records.** `results/rankers/class3_isdbref/`:
  - [README.md](../results/rankers/class3_isdbref/README.md);
  - `PREREGISTRATION.md` (commit `ed5e4d2`);
  - `repro_check.json`, `fit.json`, `readings.json`, `per_molecule.parquet`, `class1.json`, `gained.json`,
    `references.json` and `jobs/` (the search audits, table, embedding and oracle records).
- **Code.** `rankers/class3_isdbref/`; tests `tests/test_class3_isdbref.py`.
- **Private outputs.** `build/isdbref/`: `isdb_refs.parquet` md5 `c9635b8c158940d02ae6ecb250f7b9d5`; models
  `channel_arm0.json` `5de4d60b…` and `channel_arm1.json` `079c31fe…`.

## Revisit when

- ISDB's Wikidata set (about a million structures), or simulated spectra of non-LOTUS structures, is available. That would
  test whether a wider simulated library reaches would-be B or would-be 3.
- Or a class-3 gate cuts the channel's class-1 and class-2 cost, so that a gain of this size could matter.

`lab finish` (receipt `experiments/c3-isdbref.result.json`, result commit `f014cf4`) hashed the README, `readings.json`,
`repro_check.json`, `fit.json`, `class1.json` and `PREREGISTRATION.md`.
