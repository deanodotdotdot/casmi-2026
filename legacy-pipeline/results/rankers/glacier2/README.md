# glacier2: GLACIER at the spectrum's measured conditions and for the adducts glacier skips (3 November 2026)

Branch `glacier-conditions`, from `main` at `b887801`. The scorer is `predict/scorers/glacier2/` (it reuses the vendored
model, its loader and `simulate` of `predict/scorers/glacier/`, unchanged); the scripts are in `rankers/glacier2/`, the
tests in `tests/test_glacier2.py`, the large outputs in `build/rankers/glacier2/`. New simulations are appended to
GLACIER's default cache `build/rankers/glacier/sim_cache/` (new part files only).

**Not a submission candidate.** `merge_rerank_combined3_regroup_top300_glacier2` stays registered because its
pre-registered rule adopted it, but do not submit it, and its `submission` string in `predict/merge_params.json` says so
first (the review of 3 November 2026). Three reasons, each below: the gain is noise-sized (+0.0040 [+0.0001, +0.0083] at
p2B 0.2, about a seventh of the board's 0.03 noise floor, and all of it on dev molecules whose spectra glacier2 reads
exactly as glacier does, `where_i.json`); tier 2's out-of-fold class 2, the only reading that sees the negative spectra,
falls -0.0123 [-0.0246, +0.0000] (`oof_tier2.json`); and its [M+K]+ column runs the [M+K]+ adduct conditioning the
checkpoint never trained (AUC 0.57 alone; negative mode avoids the untrained inputs by the -2 proton shift). The finals stay
S1 and combined3 (`docs/handoff/session_handoff_2026-11-03.md`).

**In short.** The checkpoint was trained on [M+H]+ and [M+Na]+ only: every other adduct of its vocabulary, [M-H]- and
[M+K]+ included, enters through weights still at their initial random draw. Negative mode is possible and carries signal
(within-group AUC 0.70 on 419 clean tier-2 molecules, as the [M+H]+ simulation moved by -2 protons, chosen over the direct
[M-H]- simulation by the rule; the timsTOF np molecules prefer the direct one). The energy policy stays at glacier's fixed
35 eV: no eligible policy beat it with an interval above zero, and matching each spectrum's energies gains at most +0.01
AUC at 2.4 x the simulations. Stacked beside glacier on S1's recipe, glacier2 is **adopted by the committed rule** with an
expected board delta of +0.0040 [+0.0001, +0.0083] at a tier-B share of 0.2 (would-be A +0.0016, class 1 +0.0095), but
the gain comes from molecules where glacier2 adds nothing new, and tier 2's out-of-fold class 2 drops by 0.012: a
marginal, noise-sized adoption. Registered as `merge_rerank_combined3_regroup_top300_glacier2`; skew check 0 molecules
differing; S1's lists unchanged on all of tier 1; projected Kaggle time 1.69 to 1.93 h (GLACIER 1.22 to 1.46 h).

## What the checkpoint supports (`capability.json`, `rankers/glacier2/capability.py`; nothing simulated)

- **Training data** (`build/rankers/glacier/downloads/msg_all_extracted/data/msg_all/labels.tsv`, MassSpecGym as ms-pred
  ships it): 231,104 spectra, **[M+H]+ 195,237 and [M+Na]+ 35,867, nothing else**; Orbitrap 177,281 and QTOF 53,823; one
  energy per spectrum. QTOF energies are eV. Orbitrap energies mix NCE-like settings (43.1 % at the standard values 10, 15,
  ..., 100, uncorrelated with the precursor m/z) with values correlated with m/z (r 0.44), consistent with ms-pred's eV
  conversion nce x m/z / 500 used when it imputed MassSpecGym's missing energies.
- **The model's inputs.** The adduct, energy and instrument are fixed embeddings concatenated to the atom features before
  the Graphormer's atom encoder (a Linear of 179 inputs, initialised normal(0, 0.02)); training used `weight_decay` 0.
  The adduct embedding is a 14-class one-hot plus 8 "multi-hot" bits; the energy is sin/cos of the raw number over
  denominators 1 to 7,499 (no unit conversion; NaN gives a zero "merged" vector); the instrument a 4-class one-hot.
- **What training exercised.** A column whose input was always 0 never received a gradient and still holds its initial
  draw (weights' SD near 0.02, sampling SD about 0.0009, no correlation with the bias); an always-on input moves exactly as
  the bias does. Measured:
  - adduct one-hots: [M+H]+ SD 0.0292 and [M+Na]+ 0.0956 trained; the other twelve 0.0188 to 0.0212 (**untrained**),
    including [M+K]+ 0.0195, [M-H]- 0.0192, [M+Cl]- 0.0203, [M+CHO2]- 0.0206, [M-H2O-H]- 0.0188, [M+NH4]+ 0.0199;
  - bits: "+Na or +K" 0.0972 and "+H" 0.0286 trained; "positive mode" 0.0198 but correlation 0.264 with the bias (always
    on in training: trained as the bias); "negative mode", "-H", "+Cl", "-H2O", "-CO2" untrained;
  - instruments: Orbitrap and QTOF trained, IT-FT and Unknown untrained.
- **The ten test adducts.**

| adduct | in the vocabulary | embedding trained | glacier | glacier2 |
|---|---|---|---|---|
| [M+H]+ | yes | yes | simulated | simulated |
| [M+NH4]+ | yes | no | [M+H]+ proxy | [M+H]+ proxy (kept: the direct one is untrained) |
| [M-H2O+H]+, [M-2H2O+H]+ | yes (as [M+H-H2O]+, [M+H-2H2O]+) | no | [M+H]+ proxy | [M+H]+ proxy (kept) |
| [M+Na]+ | yes | yes | simulated, own column | simulated, own column and pooled |
| [M+K]+ | yes | no (shares the trained "+Na or +K" bit) | no value | direct, or the [M+Na]+ embedding with [M+K]+ masses (the rule below) |
| [M-H]- | yes | no | no value | direct, or the [M+H]+ simulation moved by -2 protons (the rule below) |
| [M+CH2O2-H]-, [M+Cl]-, [M-H2O-H]- | yes | no | no value | compared with the [M-H]- simulation below the [M-H]- ion (as NH4 with [M+H]+) |

  **Negative mode is possible**: [M-H]- is in the vocabulary and the model computes negative-ion masses for it (mode 0:
  fragment + k H - H + e). But every input that tells the model "negative" or "[M-H]-" is an untrained random draw, so a
  "direct" [M-H]- simulation is the positive-mode network run with the trained [M+H]+ condition removed and random
  columns added. As the brief says, it is simulated (`predict/scorers/glacier2/_sim.py`, `simulate_as`), and whether it
  carries any signal is measured below, against a proxy that needs no untrained input.

## The cost of an energy policy (`cost.json`, `rankers/glacier2/cost.py`; nothing simulated)

A unit is one molecule's candidates simulated at one adduct and one energy. S1's kernel made 37,565 simulations for the
placeholder's 384 units ([M+H]+ family and [M+Na]+ at 35 eV; results/kaggle/v15), 97.8 candidates per unit. With
[M+K]+ and the negative family added, the placeholder needs 509 units at one energy per molecule and adduct:

| policy | units | per (candidate, adduct) | glacier2's simulations | hours at 129 ms | glacier beside it (variant i): hours |
|---|---|---|---|---|---|
| fixed 20 / 35 / 40 / 50 / 60 eV | 509 | 1.00 | 49,793 | 1.78 | 1.78 at 35 eV (shared), 3.13 otherwise |
| mol_mean (one energy per molecule and adduct) | 509 | 1.00 | 49,793 | 1.78 | 3.10 |
| spec_mean (each spectrum's list mean) | 992 | 1.95 | 97,043 | 3.48 | 4.82 |
| each listed energy (each_mean, each_max, each_sum) | 1,227 | 2.41 | 120,032 | 4.30 | 5.65 |

The brief's two bounds disagree at S1's scope: "at most 3 per (candidate, adduct)" admits the per-spectrum policies (2.41),
but "the GLACIER time under about 2.5 hours at 129 ms" does not (4.30 h). The placeholder's energies are (20), (40),
(60) and (20, 40, 60), so each molecule needs 2.6 energies on average for the [M+H]+ family. **Both bounds are applied**,
so only the one-energy-per-(molecule, adduct) policies are eligible; the per-spectrum ones are read for information
(what matching each spectrum's energies would buy, and at what cost).

## The rules (written and committed before any policy read or stacked run)

### The energy policy (`rankers/glacier2/policy.py --stage energy`)

- **Candidates** (`predict/scorers/glacier2/_scorer.py`, `POLICIES`; energies rounded to 5 eV, 35 eV where a spectrum lists
  none): fixed20, fixed35 (glacier's), fixed40, fixed50, fixed60, mol_mean (the mean of the molecule's spectra's list
  means, one energy per molecule and adduct), and for information spec_mean, each_mean, each_max, each_sum (each listed
  energy simulated; cosines averaged, maxed, or the simulations summed and compared once).
- **Sets.** (a) the GLACIER-clean tier-2 molecules (`build/rankers/regroup/dev_glacier_clean.txt`); (b) every tier-1 dev
  molecule (`build/rankers/regroup/dev_all.txt`, the final slice excluded and never read), unclean ones included: only the
  np slice lists energies, so (b) is the dev np molecules. (b) is leaky in level (most of these
  molecules are in MassSpecGym) but not in the contrast: every setting is the same model on the same spectra and candidates.
- **Read.** Each molecule's class-2 list of the `_top300` table, the first 100 (S1's G): the answer (in the first 100,
  with at least one same-composition rival there) and its first 9 rivals in S4's order. The read spectra are the [M+H]+
  family and [M+Na]+ spectra that list an energy. Per setting the molecule's value is the mean cosine over them, read as
  the answer's within-group AUC (and top-1); molecules are paired across settings; 2,000 bootstrap resamples, seed 0.
- **Eligible:** a policy within both bounds above (fixed20 to fixed60 and mol_mean).
- **Choice on (a):** the eligible policy with the highest mean AUC replaces fixed35 only if its paired AUC difference
  against fixed35 has a 95 % interval above zero; otherwise fixed35 stays.
- **"(b) disagrees strongly"** means: on (b), the best eligible policy beats the policy chosen on (a) by more than 0.03
  mean AUC with the paired 95 % interval above zero. Then (b)'s best is chosen instead.
- Reported, not deciding: the information-only policies, the [M+H]+ family alone, (a) by instrument class, top-1.

### The adducts (`rankers/glacier2/policy.py --stage adducts --policy <chosen>`)

At the chosen energy policy, on (a) (reported on (b) too), over every comparable spectrum of the family:

- **Negative family** ([M-H]-, formate, chloride, [M-H2O-H]-): N_direct (GLACIER's [M-H]- embedding) is the default;
  N_shift (the [M+H]+ simulation moved by -2 protons) replaces it only if its mean AUC is higher by at least 0.02 with the
  paired interval above zero. The negative columns are kept if the chosen variant's mean AUC has its 95 % interval above
  0.5; otherwise negative mode stops there (no negative simulation, the columns stay NaN).
- **[M+K]+:** K_direct is the default; K_na (the [M+Na]+ embedding with [M+K]+ masses) replaces it under the same
  condition; kept if the chosen variant's interval is above 0.5, otherwise no value, as glacier.
- The 17 columns stay as declared whatever the outcome (a family turned off leaves its columns NaN).

### The stacked test (step 5), on the submitted recipe S1

S1 is `merge_rerank_combined3_regroup_top300` (results/rankers/scope/README.md): `rankers/stack.py --scorers frag2 glacier
analogue --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300 --max-rounds 800 --retier-train resample
--retier-weight-share 0.20` with GLACIER's G 100 in the score tables, on 12 XGBoost threads. Here, with the same options on
6 threads (the cap) and `--oof-dir build/rankers/glacier2`:

- **(i), the primary**: `--scorers frag2 glacier analogue glacier2`, label `combined3_regroup_top300_glacier2`;
- **(ii)**: `--scorers frag2 glacier2 analogue` (glacier2 in glacier's place), label `combined3_regroup_top300_glacier2r`;
- **control, information only**: S1's scorers retrained here on 6 threads, label `combined3_regroup_top300_t6` (how much
  of a difference against S1's export is the thread count).

Read with `rankers/scope.py`'s `compare` (through `rankers/glacier2/compare.py`, which writes here) against S1's exported
model on the GLACIER-clean dev molecules: class 1 (refs >= 1), would-be A, would-be B, regrouped kept and resampled, and
the expected board delta at p2B 0, 0.1, 0.2 and 0.3 (p1 0.19, p2A 0.28, the regrouped term the per-molecule mean of the
two tables' differences, joint bootstrap).

**Adopt (i) if its expected board delta at p2B 0.2 is above zero with the 95 % interval above zero, and would-be A and
class 1 (refs >= 1) are each within 0.03 of S1 (difference >= -0.03).** (ii) and the control are reported beside it.
Contingency: if the energy rule chooses a policy other than fixed35, (i) needs glacier's 35 eV simulations and glacier2's
at the other energy (3.1 h on Kaggle, over the 2.5 h bound); the primary is then (ii) under the same rule, and (i) is
reported.

If adopted: registered as `merge_rerank_combined3_regroup_top300_glacier2` (or `..._glacier2r` under the contingency)
with S1's kaggle block, `top` 300, `keep` 350 and `scorer_extra.glacier_top_positions` 100; the skew check
(`benchmark/baselines.py ... --tiers 1 --processes 6`, then `rankers/skew.py`, 0 molecules differing, a consistency check);
and the Kaggle time projected from a `predict/run.py` pass on the placeholder at `PYTHON_CPU_COUNT=4` with an empty
simulation cache.

## The energy read (`policy_energy.json` and `.md`; 980 s, 26,124 new simulations, 1 process of 4 threads)

(a): 660 GLACIER-clean tier-2 molecules have the answer in a simulated group, 239 of them a positive spectrum that lists an
energy (196 with Orbitrap spectra, 67 with QTOF ones). (b): 1,891 dev molecules have the answer in a simulated group, 155
of them a spectrum with an energy: all np molecules (14 of the 171 dev np molecules are GLACIER-clean). Mean within-group
AUC of the answer [95 %], and the paired difference against fixed35:

| policy | (a) AUC | (a) - fixed35 | (b) AUC | (b) - fixed35 | eligible |
|---|---|---|---|---|---|
| fixed35 (glacier's) | 0.7745 [0.7427, 0.8056] | | 0.8882 [0.8588, 0.9147] | | yes |
| fixed20 | 0.7959 | +0.0215 [-0.0018, +0.0446] | 0.8839 | -0.0043 [-0.0258, +0.0186] | yes |
| fixed40 | 0.7574 | -0.0171 [-0.0405, +0.0057] | 0.8674 | -0.0208 [-0.0423, +0.0007] | yes |
| fixed50 | 0.7453 | -0.0291 [-0.0593, +0.0000] | 0.8516 | -0.0366 [-0.0602, -0.0115] | yes |
| fixed60 | 0.7289 | -0.0456 [-0.0791, -0.0132] | 0.8373 | -0.0509 [-0.0789, -0.0236] | yes |
| mol_mean | 0.7833 | +0.0088 [-0.0147, +0.0320] | 0.8824 | -0.0057 [-0.0208, +0.0100] | yes |
| spec_mean | 0.7866 | +0.0121 [-0.0091, +0.0339] | 0.8953 | +0.0072 [-0.0072, +0.0215] | no (3.5 h) |
| each_mean | 0.7840 | +0.0095 [-0.0128, +0.0316] | 0.8910 | +0.0029 [-0.0172, +0.0237] | no (4.3 h) |
| each_max | 0.7876 | +0.0131 [-0.0092, +0.0365] | 0.8961 | +0.0079 [-0.0093, +0.0265] | no (4.3 h) |
| each_sum | 0.7883 | +0.0138 [-0.0079, +0.0367] | 0.8853 | -0.0029 [-0.0222, +0.0158] | no (4.3 h) |

**The rule, evaluated: fixed35 stays.** On (a) the best eligible policy is fixed20 (+0.0215), whose interval reaches
below zero; (b)'s best eligible policy is fixed35 itself, so (b) does not disagree. glacier2's [M+H]+ and [M+Na]+
simulations are therefore glacier's own (35 eV), its first six columns equal glacier's, and variant (i) costs no more
GLACIER time for the positive spectra than S1 (the contingency does not apply).

What the read says beyond the rule:

- Matching each spectrum's energy buys at most about +0.01 AUC on either set (each_max +0.013 on (a), +0.008 on (b)),
  never with an interval above zero, at 2.4 times the simulations; the best fixed energy on the timsTOF spectra of (b)
  is 35 eV. Higher fixed energies lose on both sets (fixed60 -0.046 and -0.051, intervals below zero).
- On (a) the lower energy helps the QTOF molecules most (fixed20 0.7743 against 0.7374, 67 molecules; Orbitrap 0.7777
  against 0.7620), but (b), the test's instrument and protocol, does not follow (0.8839 against 0.8882).
- [M+Na]+ stays weak at every energy (a: 0.59 to 0.64 over 89 molecules).

## The adduct read (`policy_adducts.json` and `.md`; at fixed35; 451 s, 8,464 new simulations)

Every comparable spectrum of the family, energy listed or not. Mean within-group AUC of the answer [95 %]:

| family | variant | (a) molecules | (a) AUC | (b) molecules | (b) AUC |
|---|---|---|---|---|---|
| negative | N_direct ([M-H]- embedding) | 419 | 0.6766 [0.6481, 0.7048] | 101 | 0.7112 [0.6617, 0.7585] |
| negative | **N_shift** ([M+H]+ moved by -2 protons) | 419 | **0.6979 [0.6716, 0.7242]** | 101 | 0.6815 [0.6325, 0.7288] |
| [M+K]+ | **K_direct** ([M+K]+ embedding) | 80 | **0.5699 [0.5050, 0.6292]** | 29 | 0.5623 [0.4741, 0.6513] |
| [M+K]+ | K_na ([M+Na]+ embedding, [M+K]+ masses) | 80 | 0.5534 [0.4774, 0.6229] | 29 | 0.5761 [0.5000, 0.6571] |

Paired: N_shift - N_direct +0.0213 [+0.0049, +0.0385] on (a), -0.0297 [-0.0600, -0.0017] on (b); K_na - K_direct
-0.0165 [-0.0769, +0.0432] on (a), +0.0139 [-0.0364, +0.0632] on (b). On (a), [M-H]- alone (377 molecules): direct
0.6869, shift 0.7018; formate (85) 0.6403 / 0.6519; chloride (53) 0.6491 / 0.6626; [M-H2O-H]- (13) 0.6538 / 0.5855.

**The rule, evaluated.** Negative mode: N_shift beats N_direct by +0.0213 >= 0.02 with its interval above zero, so
**N_shift**; its interval [0.6716, 0.7242] is above 0.5, so the negative columns are kept. [M+K]+: K_na does not beat
K_direct, so **K_direct**; its interval [0.5050, 0.6292] is (just) above 0.5, so [M+K]+ is kept.
`predict/scorers/glacier2/_scorer.py` now ships `ENERGY_POLICY = "fixed35"`, `N_MODE = "shift"`, `K_MODE = "direct"`.

Reading it:

- The negative spectra carry real signal through GLACIER, about as much as [M+NH4]+ through its [M+H]+ proxy (0.72 in
  results/rankers/glacier/README.md's policy table) and below the [M+H]+ family itself (0.7612 at fixed35 on (a), `policy_energy.json`).
- (b), the timsTOF set, prefers the direct [M-H]- simulation (-0.030 for the shift, interval below zero). The rule reads
  (a) only for the adducts, so the shift stands; the two sets disagree by about 0.05 AUC in opposite directions, and (b)
  is mostly molecules GLACIER may have seen. Recorded as the main open question of this branch.
- The direct [M-H]- simulation, on inputs training never exercised, is not noise either (0.68 and 0.71): the network's
  structure-driven fragmentation survives a random condition vector.
- The shift needs no simulation beyond the molecule's [M+H]+ ones at 35 eV, so on the test it costs nothing for a molecule
  that also has a positive spectrum.
- [M+K]+ is barely informative (0.57) on 80 molecules; with the cost of one simulation per candidate it is kept because
  the rule says so, not because it matters.

## The score tables (`score_tables.json`, `rankers/glacier2/score_tables.py`)

At the submitted scope (`rankers/score.py --scorer glacier2 --top 300 --glacier-top 100 --processes 4`, the stages of
`rankers/glacier2/run.sh scores`; logs under build/rankers/glacier2/logs/), after `rankers/glacier2/presimulate.py` filled
GLACIER's default cache (`build/rankers/glacier2/presimulate.json`): 335,148 (SMILES, adduct, energy) pairs over the five
tables, 305,978 already cached, **29,170 simulated** (11,722 [M+K]+, 17,448 [M+H]+ at 35 eV for candidates of molecules
whose only comparable spectra are negative) in 1,599 s on 1 process of 4 threads (54.8 ms each, wall, with the other
builders' load), appended as `part-00249` to `part-00254`; 150 cached simulations of all five labels recomputed first,
identical. Every table then made 0 simulations.

| table | rows | molecules | seconds | md5 |
|---|---|---|---|---|
| `build/rankers/glacier2/scores_t1_top300.parquet` (tier 1, all five conditions) | 3,858,335 | 2,634 | 158 | `c2af8fee57e69c079507d79bef3dce73` |
| `scores_t1_retier_top300.parquet` (regrouped, counts kept) | 98,908 | 334 | 19 | `3633efdd60cf14d75b0ecdfcb6cc556b` |
| `scores_t1_retier_resample_top300.parquet` (regrouped, counts resampled) | 98,908 | 334 | 18 | `bbdba9d5f4b1db58eca64390b87082c6` |
| `scores_t2_top300.parquet` (the 699 GLACIER-clean molecules) | 996,532 | 699 | 31 | `263d2ad08951d13acd93df3466179c96` |
| `scores_t2_retier_resample_top300.parquet` (their regrouped lists) | 194,849 | 682 | 28 | `ea26c02a84f079ba84115ca6d0791579` |

Coverage (share of rows with a value): `glacier2_cos`, the [M+H]+ family, 32.3 % of tier-1 rows and 21.2 % of tier-2 rows,
equal to glacier's; `glacier2_all_cos` 32.8 % and **33.1 %**; `glacier2_neg_cos` 1.9 % and 20.7 %; `glacier2_k_cos`
0.6 % and 4.2 %. The negative spectra are almost all in tier 2 and in tier 1's np slice, few of which are GLACIER-clean.
The first seven columns equal glacier's in every row of the kept regrouped table (checked; fixed35 shares glacier's
simulations and cuts).

## The stacked test

`rankers/glacier2/run.sh stack` (the commands of the rules above; `results/rankers/<label>/stack.json` and `.md`):

| run | features | trees | fold rounds | tier-2 out of fold 20/40/40 | regrouped lists out of fold | seconds |
|---|---|---|---|---|---|---|
| control `combined3_regroup_top300_t6` (S1's scorers, 6 threads) | 70 | 328 | 312, 550, 733, 513, 471 | 0.4565 | 0.3509 | 472 |
| **(i)** `combined3_regroup_top300_glacier2` | 87 | 339 | 663, 368, 634, 508, 371 | 0.4519 | 0.3553 | 560 |
| (ii) `combined3_regroup_top300_glacier2r` | 80 | 411 | 573, 656, 587, 329, 793 | 0.4536 | 0.3649 | 584 |

The control's trees are identical to S1's export (`predict/rerank_model_combined3_regroup_top300.json`: its `trees` list
compared equal, with the same rounds and fold rounds as S1's `stack.json`; the meta differs in the commit and a
`plain_validation` key), so the thread count changes nothing and the pairs against S1 below measure glacier2 alone; the
control's export was then removed from `predict/` as a duplicate (its `stack.json` still names the path).

**The read** (`compare_s1.json` and `.md`; `rankers/glacier2/compare.py --pair combined3_regroup_top300_glacier2 300
combined3_regroup_top300 300 --pair combined3_regroup_top300_glacier2r 300 combined3_regroup_top300 300 --name compare_s1`),
GLACIER-clean dev molecules (n 485, 379, 230, 220, 220):

| against S1 | class 1, refs >= 1 | would-be A | would-be B | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| **(i)** | +0.0095 [+0.0012, +0.0182] | +0.0016 [-0.0065, +0.0086] | +0.0018 [-0.0117, +0.0161] | +0.0151 [-0.0010, +0.0324] | +0.0020 [-0.0162, +0.0195] | +0.0022 [-0.0002, +0.0049] | +0.0031 [+0.0002, +0.0063] | **+0.0040 [+0.0001, +0.0083]** | +0.0048 [-0.0004, +0.0103] |
| (ii) | +0.0063 [+0.0018, +0.0126] | -0.0027 [-0.0112, +0.0049] | +0.0067 [-0.0057, +0.0199] | +0.0070 [-0.0089, +0.0252] | +0.0029 [-0.0139, +0.0223] | +0.0004 [-0.0020, +0.0031] | +0.0009 [-0.0021, +0.0042] | +0.0014 [-0.0029, +0.0058] | +0.0019 [-0.0039, +0.0076] |

(MRR@25 of (i): 0.9290 / 0.8388 / 0.7810 / 0.5919 / 0.5420 against S1's 0.9195 / 0.8373 / 0.7792 / 0.5767 / 0.5400.)

**The rule, evaluated: (i) is adopted.** Its expected board delta at p2B 0.2 is +0.0040 with the interval [+0.0001,
+0.0083] above zero, would-be A +0.0016 and class 1 +0.0095, both above -0.03. (ii) would not have been (+0.0014
[-0.0029, +0.0058]).

**How much that means.** Not much, and the README's reader should not take it for the new adducts' value:

- The margin is +0.0001 at the interval's lower end, the gain is about a seventh of the board's 0.03 noise floor, and the
  intervals are over molecules only: they leave out the trees' own variance under a change of feature set.
- Where it comes from (`where_i.json`, `rankers/glacier2/where.py`): all of it from dev molecules whose spectra glacier2
  reads exactly as glacier does. Of the 485 class-1 molecules, 10 have a negative spectrum and 15 an [M+K]+ one, and none
  of their lists changed; the +0.0100 comes from the 460 others (31 lists changed). Of the 379 would-be A, the 10 with a
  negative spectrum lose 0.053 (2 lists changed). No regrouped or would-be-B dev molecule has a negative spectrum. On
  these molecules glacier2's columns add only the pooled [M+H]+ / [M+Na]+ columns (`glacier2_all_*`) and duplicates of
  glacier's, so the tier-1 gain is the trees' response to a changed feature set, not negative mode.
- Tier 2, where the negative spectra are (439 of the 699 molecules), out of fold against the control (`oof_tier2.json`,
  `rankers/glacier2/oof.py`; information): (i) class 2 -0.0123 [-0.0246, +0.0000] (molecules with a negative spectrum
  -0.0130 [-0.0303, +0.0044]), 20/40/40 -0.0045 [-0.0103, +0.0013], the regrouped lists +0.0044 [-0.0064, +0.0150];
  (ii) class 2 -0.0082 [-0.0206, +0.0050], the regrouped lists +0.0140 [+0.0042, +0.0239] (with a negative spectrum
  +0.0184 [+0.0054, +0.0320]). The negative columns, which carry AUC 0.70 alone, do not lift the plain tier-2 lists in the
  trees; at best they help the regrouped lists of (ii).
- The test has negative spectra for 124 of its 400 placeholder molecules, 27 of them with no positive spectrum at all
  (`cost.json`, `shipped`), which glacier and S1 give no GLACIER value. Neither tier-1 dev reading nor the board rule
  sees that population; tier 2's out-of-fold reading is the only one that does, and it is flat to slightly negative.

## Registration, the skew check and the existing methods

- **Registered** (`rankers/glacier2/register.py`): `merge_rerank_combined3_regroup_top300_glacier2` in
  `predict/merge_params.json`, a copy of S1's variant (settings, kaggle block `mass-spec-glacier` and
  `mass-spec-analogue`, `top` 300, `keep` 350, `scorer_extra.glacier_top_positions` 100) with the model
  `predict/rerank_model_combined3_regroup_top300_glacier2.json` (md5 `1036c95ff1b33e2f11992ce78edf9f75`, 339 trees, 87
  features: combined3's 70 then glacier2's 17) and `extra` frag2, glacier, analogue, glacier2. glacier2 needs no dataset
  of its own: it runs glacier's checkpoint. Every other variant is byte-identical. Its `submission` string begins
  "NOT A SUBMISSION CANDIDATE: do not submit" with the three reasons of the top of this page (set at review;
  `rankers/glacier2/register.py` writes the same block again, `tests/test_glacier2.py::test_registered_variant_is_marked_not_a_candidate`);
  its first version said "GLACIER at the spectra's measured conditions", which the energy rule did not choose (fixed 35 eV).
- **The skew check** (`benchmark/baselines.py --methods merge_rerank_combined3_regroup_top300_glacier2
  merge_rerank_combined3_regroup_top300 --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB_g2 --tiers 1
  --processes 6 --fragment-cache build/rankers/glacier2/fragments --key-cache build/rankers/glacier2/benchmark_key_cache.parquet`,
  3,295 s; the run record `results/rankers/runs_merge_rerank_combined3_regroup_top300_merge_rerank_combined3_regroup_top300_glacier2.json`;
  then `rankers/skew.py --method merge_rerank_combined3_regroup_top300_glacier2 --tier 1 --suffix @poolAB_g2`,
  `results/rankers/combined3_regroup_top300_glacier2/skew_t1.json`): **0 molecules differing on every condition**
  (class1 0.7303, class1_k1 0.7094, class1_k3 0.7156, class1_k10 0.7204, class2 0.7031, end to end equal to the tables).
  All of tier 1, the final slice included: a consistency check, not a reading.
- **S1's lists unchanged** (`unchanged_s1.json`, `rankers/glacier2/unchanged.py --from-e2e @poolAB_g2`; the test
  `test_submitted_lists_unchanged_end_to_end`): S1 ran in the same end-to-end run on this branch's code, with GLACIER's
  default cache holding glacier2's parts; its lists equal the pre-push run's (main, 3 November,
  `build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_<condition>.csv`) for **2,634 of 2,634
  molecules under all six conditions**. The glacier scorer's code and score tables are untouched (`git diff main --
  predict/scorers/glacier` is empty), and glacier2 writes no key glacier reads with another value: its [M+H]+ and
  [M+Na]+ simulations are made by glacier's own code (`test_scorer_contract_and_shared_store`).
- **Shared build files**: the run used this branch's fragment cache (`build/rankers/glacier2/fragments/`, the shared 15
  parts hard-linked in, `rankers/glacier2/unchanged.py`'s `seed_fragments`) and a copy of the key cache; afterwards the
  shared key cache (58,501,297 bytes, 06:09), fragment cache (15 parts), tier-B fingerprints and candidate metric keys
  were as before (`build/rankers/glacier2/shared_before.json`). GLACIER's default cache gained two parts for class 3's
  lists (83 simulations: 18 [M+H]+ and 65 [M+K]+, logged by glacier2). Inherent to `baselines.py`: twelve new submission files
  `build/benchmark/submissions/<method>@poolAB_g2_t1_<condition>.csv` (new names, nothing overwritten).

## The Kaggle projection (`kernel_projection.json`, `rankers/glacier2/projection.py`)

`sh rankers/glacier2/kernel_probe.sh merge_rerank_combined3_regroup_top300_glacier2`: `predict/run.py` on the placeholder
(400 molecules, 1,213 spectra) at `PYTHON_CPU_COUNT=4`, `--processes 4 --threads 4`, an empty GLACIER cache of its own
(`build/rankers/glacier2/kernel_probe/sim_cache_<method>/`) and no fragment cache, as on Kaggle; nothing under `deploy/`.
**1,063 s** on the laptop (S1's own probe in the scope branch: 930.5 s). GLACIER made **40,284 simulations**: glacier's
37,565 (the same count as S1's kernel v15) and glacier2's 2,719 more (2,619 [M+H]+ for candidates of the molecules whose
only spectra are negative, 100 [M+K]+), against the 40,304 `cost.json` projected.

| projection for 400 molecules on Kaggle's 4 CPUs | seconds | hours |
|---|---|---|
| 6 times the laptop probe | 6,368 | 1.77 |
| calibrated on v15 (v15's 5,778.8 s with GLACIER's 37,565 simulations at 108.0 ms replaced by the probe's 40,284, glacier2's comparisons at 6 x) | 6,095 | 1.69 |
| the same at 129 ms per simulation (the brief's rate) | 6,941 | 1.93 |
| GLACIER's stage alone, at 108.0 ms / at 129 ms | | 1.22 / 1.46 |

Under the 2.5 h bound for GLACIER and far under the kernel's 9 h; the hidden test's ~1,500 spectra may add about a quarter.
The probe's submission scores MRR 1.0 (hit@1 1.0) on the placeholder's recovered answers, and its first guess equals S1's
dry run for all 400 molecules (`against_s1_dry_run`; the lists differ below that, 22.4 of 25 guesses shared on average).
The variant's `kaggle.gpu` stays false.

## Tests (`tests/test_glacier2.py`; suite 333 passed, 2 skipped; 334 with the review's test)

- energy policies: `energy_list`, rounding, every policy's energies (fixed, mol_mean with the fallback, spec_mean, each_*),
  the aggregations; `summed` and `spectrum_cosine` under mean, max and sum, the -2 proton shift;
- adducts: the four families, every fragment cut (NH4 and the [M+H]+ ion, formate and chloride at the [M-H]- ion,
  [M-H2O-H]- at the precursor), the K and N modes and their labels, `[2M+H]+` not comparable; `simulate_as` equal to
  glacier's `simulate` for [M+H]+ and [M+Na]+, the [M+K]+ masses moved by K - Na on the adduct-bearing rows only, the
  [M-H]- ion masses, the refusals (polarity, an adduct outside the vocabulary);
- the column contract: names, glacier's seven first, the shipped modes; the scorer on a toy molecule (shapes, NaN for an
  unsimulated candidate, negative and [M+K]+ values, glacier's six columns exactly at fixed35, the disk cache read back
  with no new simulation, the shift mode needing no new simulation, the modes turned off);
- the existing methods unchanged: glacier's scorer gives the same values on a store glacier2 filled first; S1's lists over
  all of tier 1 equal the pre-push run's (`test_submitted_lists_unchanged_end_to_end`, when the end-to-end files exist);
  an opt-in sample check through the serving code (`GLACIER2_REAL_DATA=1`, about 25 GB; not run: the end-to-end
  comparison covers every molecule).

## Deviations, choices and incidents

- **The cost bounds.** The brief's two bounds disagree at S1's scope (3 per (candidate, adduct) admits 4.3 h); both were
  applied, so only one-energy-per-(molecule, adduct) policies were eligible. Written before the read.
- **Set (b) is the np slice only.** The brief expected the np and tb slices and a few gnps rows; in the benchmark only np
  spectra list energies (tb and gnps none, `benchmark/README.md`), so (b) is 155 dev np molecules.
- **The adduct rule chose the shift, which (b) contradicts** (-0.030 with its interval below zero). The rule read (a)
  only, as written; recorded, not overridden.
- **[M+K]+ kept at AUC 0.57** with the interval's lower end at 0.505, by the rule's letter.
- **The adoption is marginal and not about the new adducts** (the stacked test above): +0.0040 [+0.0001, +0.0083]; the
  gain sits on molecules where glacier2 adds nothing new, and tier 2's out-of-fold class 2 drops 0.012.
- **Tier 1's plain score table covers all 2,634 molecules**, the final slice included (the brief said "tier 1 dev"):
  `rankers/skew.py` compares the end-to-end run with the tables over all of tier 1. Scoring is not a reading; no reading
  of this branch touches the slice.
- **`rankers/folds.py` changed** (a shared module, additively): `build/rankers/hygiene/folds_t2.json` records its table
  through the `benchmark-hygiene` worktree, since removed, and the first stacked run stopped on the missing path; the
  check now falls back to the same file name under `build/merge/` and still compares the md5 (equal,
  `e0e5aa9cf19d061b3a1a9b4666700b9e`). No fold changed; the control's trees equal S1's.
- **The skew run's label suffix is `@poolAB_g2`, not `@poolAB`**, and S1 ran beside the new variant: S1's `@poolAB`
  files are the pre-push run's, the reference of the unchanged check, and must not be overwritten. `rankers/skew.py`
  read the run with `--suffix @poolAB_g2`.
- **XGBoost on 6 threads** (the cap) against S1's 12; the control shows the trees do not depend on it.
- **GLACIER on 4 threads only** (`threads.json`, `rankers/glacier2/threads.py`): 3 or 6 threads reproduce only 22 of 80
  cached simulations bit for bit (4 threads: 80 of 80), so every simulation of this branch ran on 1 process of 4 threads,
  as the scorer and the Kaggle kernel run them.
- **Simulations beyond the score tables'**: the policy reads appended 26,124 + 8,464 (+ 180 in a smoke run) simulations
  at other energies and adducts to GLACIER's default cache; with the presimulation (29,170) and class 3 (83), the cache
  went from 225 parts (401,016 simulations) to 257 parts. Only new keys; glacier's values unchanged.
- **The control's export removed** from `predict/` (identical trees to S1's); (ii)'s export is kept, unregistered, so
  that `compare_s1.json` can be reproduced: written to `predict/` and moved at review to `build/rankers/glacier2/models/`
  (md5s unchanged, `b21690dc...` and `e16bdb25...`), so that it does not ship in code.zip (frag3's and iceberg's convention
  for unregistered exports); `rankers/glacier2/compare.py` reads it from there (`EXPORTS`), so the committed command
  reruns the read; `compare_s1.json` names the export's old path.
- **`rankers/glacier2/compare.py`** wraps `rankers/scope.py`'s compare so that its records land here, not in
  `results/rankers/scope/`; its amended rule is exactly this branch's adoption rule.
- **Commit attribution**: the brief's `Co-Authored-By: Claude Opus 5.5`, not README.md's older line.
- **Not done**: no `--final` read (the brief forbids the slice); no Kaggle step (`deploy/` untouched, no lock taken).

## What I would do next

- **Settle negative mode on test-like data.** (a) and (b) disagree on direct against shift; both carry signal (AUC 0.68
  to 0.71). Reading both on a GLACIER-clean timsTOF negative set (none exists in the benchmark: 10 of the GLACIER-clean dev molecules with a reference spectrum and 10 of the would-be A have a negative spectrum, `where_i.json`)
  would decide it; with the shift, glacier2 costs only 2,719 simulations more than S1 on the placeholder.
- **Give the trees a reason to use the negative columns.** They carry AUC 0.70 alone but do not lift tier 2's plain lists:
  a pooled cosine over both polarities with the polarity's own weight, or GLACIER as a second stage on same-formula
  groups (the twostage branch's `predict/adjust.py`), may use them better than 17 sparse columns.
- **Energy is not where GLACIER's timsTOF gap is.** Per-spectrum energies buy at most +0.01 AUC at 2.4 x the
  simulations; a fine-tuned checkpoint (negative mode, timsTOF) would be the next physics step, which needs a GPU.
