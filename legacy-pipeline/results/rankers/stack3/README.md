# stack3: the three CASMI gains in one recipe (4 November 2026)

Branch `rankers-stack3`, from `main` at `952f01f` (main merged in at `b13300d` after the reads). Three gains read positive
against S1 on the CASMI 2022 new molecules, each with its interval above zero, and are of different kinds
(`results/rankers/casmidiag/README.md`): the structure prior (P, `merge_rerank_combined3_regroup_top300_poolstruct`,
+0.031, public 0.404), the b75 ranker (S1's recipe on the `final30B75` tables, +0.0245) and glacier2 (+0.0124). This
branch built the one candidate that holds all three, **C** = `combined3_regroup_top300_b75_poolstruct_glacier2` (S1's
recipe on the b75-tagged tables with glacier2 and poolstruct appended), and read it once on the dev set under a rule
committed first and once on CASMI. Every number on this page comes from a file in this directory or a file it names.

**In short.** The three gains do not add. On the dev set C reads like P: the expected board delta against P at p2B 0.2
is **−0.0014 [−0.0080, +0.0047]**, so **the rule fails and C is not adopted**; nothing is registered, no dataset is
built, no skew check or serving run was made. On CASMI C reads **0.3523** on the 392 new molecules: **+0.0212 [+0.0097,
+0.0339] over S1**, **−0.0099 [−0.0235, +0.0044] against P** (would-be B −0.0272 [−0.0463, −0.0098]) and −0.0033
[−0.0173, +0.0104] against the plain b75 recipe; the three single gains over S1 sum to +0.068. Stacked together, the b75
ranker's scores and the structure prior take each other's place on the tier-B answers instead of adding: C's regrouped
dev readings and its CASMI would-be-B reading are below P's and below the b75 recipe's, while class 1 gains a little
and would-be A holds. P stays the best of the family on both sets.

## The rule (`rule.md`, committed at `56d0a3d` before any stacked run, tier-1 read or CASMI read)

One stacked run (the command below); `rankers/scope.py compare` of C on the b75 tables against P's export
(`predict/rerank_model_combined3_regroup_top300_poolstruct.json`, md5 `e6096eb05176ecee6cea62aab70e0080`) on S1's
`_top300` tables, paired over the GLACIER-clean dev molecules (`build/rankers/regroup/dev_glacier_clean.txt`, md5
`61f6f58958d7c6341cf75db6212c9f22`; the final slice, md5 `17a8b76f9649527754297aaee448260f`, never read). **Adopted if**
the expected board delta at p2B 0.2 (0.19 class 1 refs >= 1, 0.28 would-be A, 0.2 the per-molecule mean of the kept and
resampled regrouped tables; joint bootstrap, 1,000 resamples, seed 0) is above zero with its interval above zero, and
would-be A and class 1 are each >= −0.03. The CASMI read: once, whatever the dev rule said, information only.

## The tables (`score_tables.json`, `rankers/stack3/stack3.py tables`)

The b75-tagged candidate tables of branch `ranker-b75` (`results/rankers/b75/README.md`; the same rows as S1's) and the
CASMI table built with that checkpoint (branch `casmi-diagnostics`):

| table | md5 | rows | molecules |
|---|---|---|---|
| `build/merge/rerank_t1_top300_b75.parquet` | `2f3d3d0a33c2a01debacbfe274ea1ef3` | 3,858,335 | 2,634 |
| `rerank_t1_retier_top300_b75.parquet` (regrouped, counts kept) | `189b5fed76bba686cc00b782cbcd8df2` | 98,908 | 334 |
| `rerank_t1_retier_resample_top300_b75.parquet` (counts resampled) | `146935d5854cbdc1008ab27bd3376583` | 98,908 | 334 |
| `rerank_t2_top300_b75.parquet` | `9f4c276b91b61dde82cb5e1d03ce3d9e` | 4,639,949 | 3,172 |
| `rerank_t2_retier_resample_top300_b75.parquet` | `2aec63e4b049b189109e02132418621b` | 901,835 | 3,077 |
| `build/rankers/casmidiag/rerank_casmi_top300_b75.parquet` | `1e17ac73abca5905504373697f5d93db` | 109,379 | 391 |

**The new score tables** (`rankers/score.py --scorer <s> --tier ... --top 300 --tag b75`, and `--external casmi_b75`;
`rankers/stack3/pipeline.sh` stages `poolstruct poolstruct_casmi glacier2 glacier2_casmi`). poolstruct on every row at
16 processes, each list's tier passed from the table (`MoleculeInput.tier_b`); glacier2 at G 100 on its 4 threads, tier 2
restricted to the 699 GLACIER-clean molecules as glacier's and glacier2's tier-2 tables are. Seconds are the manifests'
scoring time; the value share is the share of rows with a cosine (`glacier2_cos` is the [M+H]+ family, `_neg_cos`
negative mode, `_k_cos` [M+K]+):

| scorer | table | md5 | rows | molecules | seconds | value share |
|---|---|---|---|---|---|---|
| poolstruct | t1 | `822fe92b6860299086a56855d997bc0f` | 3,858,335 | 2,634 | 98.8 | every row (634,190 structures) |
| poolstruct | t1_retier | `fc14cb846257b10983af2e3e222ebc56` | 98,908 | 334 | 11.8 | every row |
| poolstruct | t1_retier_resample | `3c708d490347294b4576201aa1c92194` | 98,908 | 334 | 12.5 | every row |
| poolstruct | t2 | `4014bec5e83b4c490d92aa49981e9894` | 4,639,949 | 3,172 | 92.3 | every row |
| poolstruct | t2_retier_resample | `cb0300b05c9c4ce88d0f2a2a54254b42` | 901,835 | 3,077 | 81.2 | every row |
| poolstruct | casmi_b75 | `f4edd5d444314050606d233131f8a7d7` | 109,379 | 391 | 16.0 | every row |
| glacier2 | t1 | `78044296885ad13642becdfe1d08e7c3` | 3,858,335 | 2,634 | 81.6 | cos 0.3231, neg 0.0188, K 0.0062 |
| glacier2 | t1_retier | `667b4c01a80d4c904192e3795b0d02f9` | 98,908 | 334 | 24.2 | cos 0.3231, neg 0, K 0.0107 |
| glacier2 | t1_retier_resample | `6c172dc36abcbeb7bcff305df27f4929` | 98,908 | 334 | 24.9 | cos 0.3231, neg 0, K 0.0107 |
| glacier2 | t2 (699 clean) | `0e560a82c9d419f7bdbec4a31ab2c99c` | 996,532 | 699 | 32.2 | cos 0.2117, neg 0.2073, K 0.0417 |
| glacier2 | t2_retier_resample (682) | `567d8a5e6d6ff093c9a9321a9a8c2a3d` | 194,849 | 682 | 35.7 | cos 0.2115, neg 0.2088, K 0.0426 |
| glacier2 | casmi_b75 | `e4c96b1e6284d212a4040bb91fdc94eb` | 109,379 | 391 | 130.6 | cos 0.1475, neg 0.1401, K 0 |

The row counts are S1's and the b75 recipe's; the glacier2 coverage on the b75 tables matches glacier2's on final30's
(`results/rankers/glacier2/README.md`: 32.3 % of tier-1 and 21.2 % of tier-2 rows for the [M+H]+ family). No poolstruct
structure lacked a value. frag2 (with its fold tables), glacier and analogue on the b75 tables and on the CASMI b75 table
were reused from branches `ranker-b75` and `casmi-diagnostics`.

**glacier2's new simulations: 5,249, in 135 s of simulation.** Before the dev tables, `rankers/glacier2/presimulate.py
--tag b75 --top 300 --glacier-top 100 --tables t1_retier t1_retier_resample t2_retier_resample t2 t1 --molecules
build/rankers/regroup/dev_glacier_clean.txt --processes 4 --threads 4` (`build/rankers/stack3/presimulate.json`, the
summary in `score_tables.json`): 332,176 (SMILES, adduct, energy) pairs, 328,131 already in GLACIER's default cache,
**4,045 simulated** (1,758 [M+K]+, 2,287 [M+H]+ at 35 eV for candidates of molecules whose only comparable spectra are
negative) in 37.3 s on 4 workers of 4 threads (9.2 ms wall each), appended as `part-00285`; 150 cached simulations of
five labels recomputed first, identical (0.0). The five dev score tables then made 0 simulations. The CASMI b75 table
simulated inline (score.py on 4 threads): **1,204** [M+H]+ simulations in 97.4 s (850 at 91.2 ms and 354 at 56.0 ms, two
chunks; `logs/glacier2_casmi.log`, a copy of the job's log), appended as `part-00286` and `part-00287`. GLACIER's default
cache went from 285 parts to 288.

## The stacked run (`results/rankers/combined3_regroup_top300_b75_poolstruct_glacier2/stack.{json,md}`)

`rankers/stack.py --scorers frag2 glacier glacier2 analogue poolstruct --keep-ids build/rankers/regroup/dev_glacier_clean.txt
--top 300 --tag b75 --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --label
combined3_regroup_top300_b75_poolstruct_glacier2 --oof-dir build/rankers/stack3 --export`: 109 features (29 + frag2 22,
glacier 7, glacier2 17, analogue 12, poolstruct 22), the 699 GLACIER-clean tier-2 molecules with their 682 regrouped
lists at query weight 0.5, frag2's per-fold loss tables for the out-of-fold rows; 465 s. No fit reached the 800-round cap.
The export agrees with XGBoost's margins exactly (0.0); unregistered, it was moved to
`build/rankers/stack3/models/rerank_model_combined3_regroup_top300_b75_poolstruct_glacier2.json` (md5
`5be44889a83923c3dbe775b3d0f65fa2`; `.xgb.json` `e73a5bbba113443f37b9228c966526e6`).

| run | tables | tier-2 out of fold 20/40/40, stacked (base) | regrouped lists out of fold, class 2 | refit rounds |
|---|---|---|---|---|
| **C** (this branch) | b75 | 0.4561 (0.4143) | 0.3719 | 364 (folds 785, 465, 708, 333, 274) |
| P (`results/rankers/poolprior/README.md`) | final30 | 0.4540 (0.4178) | 0.3790 | 601 |
| b75 recipe (`results/rankers/b75/README.md`) | b75 | 0.4536 (0.4143) | 0.3551 | 674 |
| glacier2 (`results/rankers/glacier2/README.md`) | final30 | 0.4519 | 0.3553 | 339 |
| S1 | final30 | 0.4565 (0.4178) | 0.3509 | 328 |

## The dev read (`compare.{json,md}`, `decision.{json,md}`)

`sh rankers/stack3/pipeline.sh compare` (the command in full is in `compare.md`), then `rankers/stack3/stack3.py decide`;
the GLACIER-clean dev molecules (485 with a reference spectrum, 379 would-be A, 230 would-be B, 220 regrouped), both
sides read with the b75 tag's metric-key file (it layers the b75 tables' keys on the scope's), so the
one-guess-per-metric-key rule holds on both sides; P's and S1's levels reproduce their records.

| MRR@25 | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| C | 0.9292 | 0.8441 | 0.7793 | 0.5951 | 0.5581 |
| P | 0.9148 | 0.8470 | 0.7589 | 0.6052 | 0.5817 |
| **C − P** [95 %] | **+0.0144 [+0.0038, +0.0247]** | −0.0029 [−0.0168, +0.0103] | +0.0204 [−0.0005, +0.0410] | −0.0101 [−0.0315, +0.0106] | **−0.0236 [−0.0460, −0.0032]** |

Tier 2 out of fold (each run's stacked model on its own folds, the same molecules and folds; paired by molecule): plain
rows 20/40/40 +0.0021 [−0.0036, +0.0080], class 1 −0.0010 [−0.0102, +0.0084], class 2 +0.0059 [−0.0067, +0.0185]
(n 699); the regrouped lists' class 2 −0.0071 [−0.0193, +0.0052] (n 682).

**The expected board delta, C − P** (joint bootstrap):

| regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| **mean of kept and resampled (the rule's)** | +0.0019 [−0.0032, +0.0068] | +0.0002 [−0.0052, +0.0055] | **−0.0014 [−0.0080, +0.0047]** | −0.0031 [−0.0111, +0.0048] |
| kept | +0.0019 [−0.0032, +0.0068] | +0.0009 [−0.0046, +0.0063] | −0.0001 [−0.0067, +0.0062] | −0.0011 [−0.0090, +0.0066] |
| resampled | +0.0019 [−0.0032, +0.0068] | −0.0004 [−0.0061, +0.0048] | −0.0028 [−0.0095, +0.0038] | −0.0052 [−0.0137, +0.0032] |

**The rule, evaluated** (`decision.md`; compare's `rule_amended` block agrees): the board at p2B 0.2 is −0.0014 with its
interval [−0.0080, +0.0047]: **condition 1 fails**; would-be A −0.0029 (>= −0.03, holds); class 1 +0.0144 (holds).
**C is not adopted.**

**For the record, the same compare** (outside the rule):

| pair | class 1, refs >= 1 | would-be A | would-be B (plain) | regrouped, kept | regrouped, resampled | board p2B 0.2 |
|---|---|---|---|---|---|---|
| C − S1 | +0.0097 [+0.0010, +0.0201] | +0.0068 [−0.0035, +0.0173] | +0.0001 [−0.0215, +0.0210] | +0.0183 [−0.0044, +0.0417] | +0.0181 [−0.0036, +0.0414] | +0.0074 [+0.0016, +0.0131] |
| C − b75 recipe | +0.0091 [+0.0025, +0.0171] | +0.0226 [+0.0090, +0.0362] | +0.0102 [−0.0085, +0.0285] | −0.0212 [−0.0407, −0.0041] | −0.0293 [−0.0494, −0.0111] | +0.0030 [−0.0028, +0.0084] |

Tier 2 out of fold, the regrouped lists' class 2: C − S1 +0.0210 [+0.0089, +0.0339], C − b75 recipe +0.0168 [+0.0055,
+0.0283].

**The dev set's additivity**, against S1 (the singles from their READMEs, read the same way):

| against S1 | class 1 | would-be A | would-be B | regrouped, kept | regrouped, resampled | board p2B 0.2 |
|---|---|---|---|---|---|---|
| P | −0.0046 | +0.0097 | −0.0203 | +0.0285 | +0.0417 | +0.0089 |
| b75 recipe | +0.0006 | −0.0158 | −0.0101 | +0.0396 | +0.0474 | +0.0044 |
| glacier2 | +0.0095 | +0.0016 | +0.0018 | +0.0151 | +0.0020 | +0.0040 |
| sum of the three | +0.0055 | −0.0045 | −0.0286 | +0.0832 | +0.0911 | +0.0173 |
| **C** | +0.0097 | +0.0068 | +0.0001 | +0.0183 | +0.0181 | +0.0074 |

## The CASMI read (`results/benchmark/casmi2022/stack3_read.{json,md}`, logged in `reads.log` at 21:25:37Z, commit `f9eea31`)

`sh rankers/stack3/pipeline.sh casmi_read`: `rankers/casmidiag/read_casmi.py --external casmi_b75 --models
combined3_regroup_top300_b75_poolstruct_glacier2 --model ...=build/rankers/stack3/models/... --name stack3_read
--recorded ...`, C's order on the b75 CASMI table with the one-guess-per-metric-key rule, paired against S1's and P's
recorded served reads, and (the new `--recorded` option, no new read of either model) against the per-molecule files of
the b75 recipe's and glacier2's recorded table reads (`b75_read_combined3_regroup_top300_b75.rr.csv`,
`glacier2_read_merge_rerank_combined3_regroup_top300_glacier2.rr.csv`). Once; it decides nothing.

| group | n | C | minus S1 (served) | minus P (served) | minus b75 recipe (recorded) | minus glacier2 (recorded) |
|---|---|---|---|---|---|---|
| new | 392 | 0.3523 [0.3166, 0.3905] | **+0.0212 [+0.0097, +0.0339]** | −0.0099 [−0.0235, +0.0044] | −0.0033 [−0.0173, +0.0104] | +0.0088 [−0.0038, +0.0209] |
| would-be A | 202 | 0.4720 [0.4204, 0.5286] | +0.0224 [+0.0043, +0.0406] | +0.0053 [−0.0133, +0.0261] | +0.0035 [−0.0140, +0.0230] | +0.0062 [−0.0115, +0.0249] |
| would-be B | 182 | 0.2349 [0.1881, 0.2856] | +0.0208 [+0.0072, +0.0364] | **−0.0272 [−0.0463, −0.0098]** | −0.0111 [−0.0294, +0.0063] | +0.0120 [−0.0031, +0.0274] |
| eMolecules | 29 | 0.5906 [0.4205, 0.7430] | +0.0220 [−0.0087, +0.0660] | +0.0001 [−0.0200, +0.0230] | +0.0120 [−0.0426, +0.0758] | +0.0389 [−0.0046, +0.0945] |

**The CASMI additivity**, against S1's served read (the singles from `tables_check.json`, `b75_read.json`,
`glacier2_read.json`):

| against S1 | new (392) | would-be A (202) | would-be B (182) |
|---|---|---|---|
| P | +0.0311 [+0.0169, +0.0454] | +0.0172 [−0.0031, +0.0386] | +0.0480 [+0.0291, +0.0683] |
| b75 recipe | +0.0245 [+0.0112, +0.0384] | +0.0189 [−0.0035, +0.0400] | +0.0319 [+0.0146, +0.0508] |
| glacier2 | +0.0124 [+0.0024, +0.0234] | +0.0163 [+0.0006, +0.0326] | +0.0087 [−0.0042, +0.0239] |
| sum of the three | +0.0680 | +0.0524 | +0.0886 |
| **C** | +0.0212 [+0.0097, +0.0339] | +0.0224 [+0.0043, +0.0406] | +0.0208 [+0.0072, +0.0364] |

MRR@25 on the new molecules: S1 0.3311, glacier2 0.3435, C 0.3523, b75 recipe 0.3556, P 0.3622.

## What the reads say

- **The gains are substitutes, not complements, on the tier-B answers.** The b75 ranker and the structure prior each
  lift a tier-B answer over its tier-B rivals (the ranker by scoring it, the prior by separating natural-product answers
  from synthetic decoys). Stacked, the trees keep about one of the two: C's regrouped dev readings (+0.018 kept and
  resampled over S1) are below P's (+0.029, +0.042) and the b75 recipe's (+0.040, +0.047), and on CASMI's would-be B C
  reads +0.021 over S1 against P's +0.048 and the b75 recipe's +0.032. The same pattern shows in tier 2's regrouped lists
  out of fold (C 0.3719 between the b75 recipe's 0.3551 and P's 0.3790).
- **On the tier-A side they combine a little.** C is the best of the family on class 1 (dev +0.0097 over S1 and
  +0.0144 [+0.0038, +0.0247] over P; the CASMI new molecules have no class 1). On would-be A it is at P's level (dev
  −0.0029 against P, CASMI +0.0053), and the b75 recipe's would-be-A loss on the dev set (−0.016 against S1) is gone
  (+0.0226 [+0.0090, +0.0362] against the b75 recipe). At the board's weights the class-1 gain over P is paid back by the
  regrouped loss against P at a tier-B share of 0.2, so the board term is flat (−0.0014).
- **Both sets agree**, which neither single read could show: the dev set has C ≈ P (+0.0019 at p2B 0, −0.0014 at 0.2),
  and CASMI has C between S1 and P (−0.0099 against P on the new molecules, interval across zero; −0.027 on would-be B,
  interval below zero). The one stacked run's tree variance is not in these intervals; the conclusion that the three do
  not add is carried by the size of the shortfall (C's +0.021 over S1 on CASMI against a sum of +0.068 and P's +0.031
  alone), not by one interval.

## What was not done, because the rule failed

Nothing was registered: no variant in `predict/merge_params.json`, no `ranker` block, no export in `predict/`, no
`build/rankers/stack3/kaggle_dataset/`, no skew check, no serving run, no unchanged check. `rankers/stack3/stack3.py`
holds `dataset`, `register` and `unchanged` for that path (written before the read; not run) and
`tests/test_stack3.py::test_the_registered_variant_is_p_with_the_b75_ranker_and_glacier2` skips while nothing is
registered. **S1's and P's served lists cannot have changed**: this branch changes no file under `predict/`,
`benchmark/`, `ranker/`, `deploy/`, `clean/` or `pool/` (`git diff main -- predict benchmark ranker deploy clean pool` is
empty); its code changes are `rankers/glacier2/presimulate.py` (`--tag`), `rankers/casmidiag/read_casmi.py`
(`--recorded`), both additive with every default unchanged, and the new `rankers/stack3/`.

**What a registration would have cost on Kaggle, for the record** (`kernel_projection.json`, `rankers/stack3/stack3.py
projection`, from records, no probe run): the kernel re-embeds the query spectra and the tier-B windows with whatever
checkpoint the variant's ranker block names, exactly as with final30 (the same architecture), so the time is P's measured
kernel plus glacier2's extra work: P's v16 5,870.5 s (`results/kaggle/v16/log_records.json`, GLACIER 37,565 simulations at
107.5 ms, `v16/log.txt`) plus glacier2's 2,719 simulations and its comparisons (22.8 s at 6 x the laptop) from its
placeholder probe (`results/rankers/glacier2/kernel_projection.json`): **6,186 s, 1.72 h** at v16's rate; 7,052 s, 1.96 h
if every simulation took 129 ms; far under the 9 h. Two things this projection does not cover: the b75 lists change
which candidates GLACIER simulates (the count was measured with final30's lists), and a ranker block's files are read
from the attached dataset under `/kaggle/input`, while `deploy/notebook.py` copies only the pipeline dataset's files to
local disk (its comment: reading through the input mount took 50 minutes in kernel version 2); the tier-A embeddings
are memory-mapped (`ranker/embed.py`), so a variant with a ranker block would read 2.34 GB through the mount unless the
notebook copied it. The dataset would have held the checkpoint (424,531,099 bytes) and the tier-A embeddings
(2,335,555,712 bytes; `results/rankers/b75/inputs.json`) and their key file, about 2.78 GB.

## Memory and time (`jobs.json`, `rankers/stack3/stack3.py jobs`; the traces, `pipeline.log` and the two GLACIER jobs' logs copied to `logs/`)

Every job through `rankers/stack3/run.sh`: the memory logger in log-only mode (`rankers/poolprior/memory_watchdog.py
--limit-gb 100000`, 5 s samples, never a kill). The tree peak is the job's own process tree; the all-python peak is every
python process on the machine, other sessions' jobs included. The poolstruct and glacier2 chains ran side by side.

| job | seconds | peak, own tree | peak, all python |
|---|---|---|---|
| presimulate (4 x 4 threads) | 56 | 4.4 GB | 8.5 GB |
| poolstruct t1 / t1_retier / t1_retier_resample / t2 / t2_retier_resample (16 processes) | 112 / 17 / 15 / 106 / 86 | 6.6 / 4.6 / 4.5 / 6.6 / 5.0 GB | 15.9 / 7.6 / 9.1 / 15.7 / 12.3 GB |
| glacier2 t1 / t1_retier / t1_retier_resample / t2 / t2_retier_resample (4 threads) | 103 / 31 / 31 / 40 / 41 | 5.1 / 3.4 / 3.5 / 3.9 / 3.6 GB | 15.8 / 9.1 / 12.3 / 11.0 / 10.8 GB |
| poolstruct CASMI / glacier2 CASMI (1,204 simulations) | 20 / 137 | 4.4 / 3.8 GB | 18.3 / 18.5 GB |
| the stacked run (12 XGBoost threads) | 465 | 14.7 GB | 18.2 GB |
| the compare (three pairs) | 398 | 10.4 GB | 19.4 GB |
| the CASMI read | 10 | 1.3 GB | 1.5 GB |

## Writes to the shared build/

Outside `build/rankers/stack3/`: the tagged score tables and manifests `build/rankers/poolstruct/scores_*_top300_b75.*`
and `build/rankers/glacier2/scores_*_top300_b75.*` (five each) and `scores_casmi_top300_b75.*` (one each), all new
names; GLACIER's default cache `part-00285` to `part-00287`. Nothing else under the shared `build/` changed (the key
SMILES of the b75 tables were read from `build/rankers/b75/`, never written). In the repository the CASMI read appended
one line to `results/benchmark/casmi2022/reads.log`.

## Deviations, choices and notes

- **The rule failed, so item 3 was not run** (registration, dataset, ranker block, skew check, the unchanged check by a
  serving run). The Kaggle projection above is arithmetic on committed records, given as information.
- **The stacked run's and the compare's commit stamp is `097997a-dirty`**: at that time the only uncommitted change to a
  tracked file was `tests/test_stack3.py` (a test), with `rankers/stack3/stack3.py` untracked; neither is imported by
  `rankers/stack.py` or `rankers/scope.py`. Both were committed in `f9eea31` with the records, before the CASMI read
  (which ran at a clean `f9eea31`).
- **The extra pairs of the compare** (C against S1 and against the b75 recipe) were named in the rule, for the record; they
  read the same dev molecules as the rule's pair and decide nothing.
- **The CASMI pairing against the b75 recipe and glacier2** pairs C's per-molecule reciprocal ranks with the recorded
  files of their reads (the reader's new `--recorded` option), so neither model was read on CASMI again.
- **No smoke runs**: poolstruct and glacier2 had scored these table layouts before; the tagged path is the one frag2,
  glacier and analogue took on branch `ranker-b75`.
- **Scorers ran at 16 processes** (poolstruct) and on 4 threads (glacier2, its reproducibility setting); the stacked run
  at S1's 12 XGBoost threads, so that the recipe is S1's exactly.
- **Main merged in** at `b13300d` after the reads (the merge commit `21b29c8`'s message says `507e1fb`; its second
  parent is `b13300d`, main's head once `rankers-class3` was merged, and the nine lines are `b13300d`'s): one conflict,
  `results/benchmark/casmi2022/reads.log`, both sides kept in append order (main's nine lines, 15:32Z to 20:18Z, then
  this branch's read at 21:25Z). Suite after the merge: 551 passed, 7 skipped.
- **A scratch file outside the scratchpad**: during the merge one `git show` wrote `/tmp/ours_unused`, removed at once.
- **The final slice** was never read; no `--final`.

## What is left, and what the user may want to decide

- **Nothing here to submit.** P stays the family's best on both sets (dev: C − P −0.0014 at p2B 0.2; CASMI: −0.0099 on the
  new molecules, −0.027 on would-be B).
- **If a combination is still wanted**, the reads point at the tier-A side only: C's one clear gain over P is class 1
  on the dev set (+0.0144 [+0.0038, +0.0247]), and glacier2 alone had read +0.0095 [+0.0012, +0.0182] there against S1.
  A candidate that keeps P's tier-B behaviour (final30's tables) and adds glacier2 alone (P + glacier2) would test whether
  that is glacier2's; it is a new candidate needing its own rule and read, not run here (one candidate per read), and
  the hypothesis that the class-1 gain is glacier2's is mine, not a reading.
- **Before any variant with a `ranker` block is submitted**, `deploy/notebook.py` would need to copy the block's dataset
  files to local disk as it copies the pipeline's (above); untested.
