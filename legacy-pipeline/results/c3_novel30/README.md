# Thirty new class-3 generation experiments

All 30 fixed experiments completed. Source: [readings.json](readings.json), [summary.csv](summary.csv), [decision record](DECISIONS.md). Every arm extends mass-compatible retrieval independently, preserves its candidates, and uses the same frozen model and insertion rule. No parameter or chemistry was selected after the read.

The 2,146 development molecules were measured under exact class 3 and radius 0.7. These are adaptive exploratory readings. Intervals in [tables.md](tables.md) are unadjusted for 30 comparisons and do not establish independent superiority. [Novelty distributions](novelty.md) apply to every arm. The radius search uses the prior depth-1000 post-filter approximation.

Baseline exact/radius MRR: **0.05079 / 0.03001**. The pool-only champion has structurally zero class-3 MRR under these masks. Costs use the prior 609 held-out cross-fit molecules, not the full v20 fit on its training rows.

**Harder class-3 proxy:** none of the 30 arms changes answer coverage or MRR
on the 1,010 would-be-3 molecules. The small gains below occur in would-be A/B.
See the group readings in [tables.md](tables.md). Preserve these as exploratory
leads; keep the submitted method in production.

| Experiment | Δ exact MRR | Δ radius MRR | New reach exact / radius | Worst incremental cost | Recommendation |
|---|---:|---:|---:|---:|---|
| halogenation | +0.00168 | +0.00051 | 14 / 7 | -0.00145 | Mixed; inspect ranking/cost tradeoff |
| cyclopropanation | +0.00051 | +0.00023 | 1 / 1 | +0.00000 | Prioritize independent follow-up |
| n_oxide | +0.00014 | +0.00023 | 1 / 1 | +0.00000 | Prioritize independent follow-up |
| ether_thioether | +0.00009 | +0.00009 | 2 / 1 | +0.00000 | Prioritize independent follow-up |
| alkyne_redox | +0.00005 | +0.00005 | 0 / 0 | -0.00002 | Mixed; inspect ranking/cost tradeoff |
| phosphorylation | +0.00093 | +0.00000 | 4 / 0 | -0.00022 | Mixed; inspect ranking/cost tradeoff |
| sulfamoylation | +0.00023 | +0.00000 | 1 / 0 | -0.00036 | Mixed; inspect ranking/cost tradeoff |
| double_bond_migration | +0.00019 | +0.00000 | 1 / 0 | -0.00036 | Mixed; inspect ranking/cost tradeoff |
| thionation | +0.00000 | +0.00000 | 0 / 0 | -0.00044 | No observed benefit |
| imine | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| nitrile_hydration | +0.00000 | +0.00000 | 0 / 0 | -0.00014 | No observed benefit |
| nitro_redox | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| carbonyl_difluoride | +0.00000 | +0.00000 | 0 / 0 | -0.00044 | No observed benefit |
| aryl_amination | +0.00000 | +0.00000 | 0 / 0 | -0.00035 | No observed benefit |
| halogen_exchange | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| nitration | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| formylation | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| methylenedioxy | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| beckmann | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| aziridination | +0.00000 | +0.00000 | 0 / 0 | -0.00069 | No observed benefit |
| thiolation | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| amide_reversal | +0.00000 | +0.00000 | 0 / 0 | -0.00105 | No observed benefit |
| lactonization | +0.00000 | +0.00000 | 1 / 1 | +0.00000 | Coverage only; frozen ranking failed |
| lactamization | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| disulfide_closure | +0.00000 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| cyanation | -0.00014 | +0.00000 | 0 / 0 | +0.00000 | No observed benefit |
| carbamoylation | -0.00023 | -0.00005 | 0 / 0 | +0.00000 | No observed benefit |
| baeyer_villiger | -0.00023 | -0.00005 | 2 / 2 | -0.00035 | Coverage only; frozen ranking failed |
| branch_relocation | +0.00042 | -0.00023 | 3 / 2 | -0.00038 | Mixed; inspect ranking/cost tradeoff |
| oxime | -0.00023 | -0.00023 | 0 / 0 | -0.00017 | No observed benefit |

Incremental costs are relative to the mass-compatible channel; zero does not mean zero cost relative to pool-only. The five cost groups overlap and must not be added. Coverage is judged before final selection; an additional generated answer need not appear in the submitted list. Missing insertion counts on unreachable non-cost jobs mean inference was unnecessary for their structurally zero MRR.

Every mechanism passed synthetic transformation checks. Generation reproduced the baseline candidate counts and reach on all 4,901 molecule-condition jobs. See [validation.json](validation.json) and [verification.json](verification.json). No final-slice or CASMI evaluation was performed. No board projection is made. The public-board noise floor is 0.03; a smaller public-score difference does not establish superiority.
