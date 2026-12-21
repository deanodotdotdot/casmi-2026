# S0-2: matched measured close-isomer contrast and anchor-free slate audit

This audit gates Track A, `F2-DiffCross-Measured`. It used no compute units, ran on CPU only, and reports no rank
metrics. The script is `audit_s0_diff.py`, and every number below is in `s0_diff_report.json`.

## Verdict

**`INFRA`, with a conditional GO for a Track A Stage-1 pilot.**

The data and the physics support training a comparative model on measured close-isomer pairs:

- About 29,000 clean measured pairs exist.
- Close isomers differ beyond replicate noise.
- A peak that is stronger in one isomer is explained by a fragment that only that isomer can form in 80% of pairs
  (the swapped-label baseline is 50%).

The anchor-free slate sampler removes the slate-geometry shortcut. Two risks remain, and the pilot must handle them:

- **Training-molecule shortcut.** Whether a candidate is a training molecule still identifies the answer (within-slate
  AUC 0.62).
- **Positive-exposure bias.** The pack-trained channel `w13_t07_h2` scores dev04 rivals that were training positives
  0.68 z higher than unseen rivals, relative to a channel built before the pack existed.

WL diff atoms are a usable speed-level tag but not a localization target. They do not find the peak-changing atoms
better than diff atoms computed against a random decoy partner.

S0-2 does not measure a conditional deviance gain over `B_full`. The Stage-1 pilot gate has to decide whether the
signal adds anything.

## 1. Clean matched measured close-isomer pair pool

**Source and filters.** The pool comes from `clean/combined.parquet` (2,235,970 rows). The ban removed 393,924 rows.
It uses 15,953 keys: the canonical 15,330 (6,489 frozen and protected keys plus 12,007 dev04 answer `metric_key`s),
plus 623 `plain_ik14` aliases. Answer keys were read for exclusion only. `collect_banned_keys(include_dev04=True)` was
not called, because it loads the unfiltered dev04 cube. After the ban, zero rows overlap the banned keys. Of the
remaining rows, 704,739 are non-`enveda-180` spectra with peaks, covering 80,434 molecules.

**Pair definition.** A pair is two molecules measured in the same `(molecular_formula, adduct, instrument_class,
ingest_lib)` group, with Morgan r=2 (2,048-bit) Tanimoto >= 0.50 on stereo-stripped canonical molecules.

| Quantity | Count |
|---|---|
| Same-group measured pairs, any Tanimoto | 196,462 |
| Close pairs before the tautomer filter | 29,262 |
| Flagged as tautomer artifacts and removed | 102 (0.35%) |
| **Clean pairs** (group level) | **29,160** |
| Unique molecule pairs | 20,430 |
| Unique molecules | 16,684 |
| Connected components of the pair graph | 5,892 |

**Tautomer flag.** A pair is flagged if any of these holds:

- Its canonical tautomers are equal (`TautomerEnumerator`, `maxTautomers=1000`): 43 pairs.
- Its heavy-atom skeletons are identical and a heteroatom gains or loses a hydrogen (a proton shift): 98 pairs.

The two rules overlap. Skeleton-identical pairs where only carbon hydrogens move are double-bond position isomers.
They are kept (2,765 pairs) and labelled `bond_or_proton_shift`.

**Split before sampling.** Molecules are grouped by the union of pair-graph components and shared Murcko scaffolds.
That gives 3,615 clusters; the largest has 1,107 molecules (6.6%). Clusters go to val by sha256 hash at 15%, before
any pair or negative is sampled. No pair crosses the split.

| Split | Pairs | Unique molecule pairs | Molecules | Components | Scaffolds |
|---|---|---|---|---|---|
| train | 25,131 | 17,426 | 14,231 | 5,011 | 2,475 |
| val | 4,029 | 3,004 | 2,453 | 881 | 480 |

Train and val share zero molecules, zero components and zero scaffolds; the script asserts all three.

**Composition of the clean pool:**

| Breakdown | Counts |
|---|---|
| Polarity | positive 19,450; negative 9,710 |
| Main adducts | `[M+H]+` 9,452; `[M+NH4]+` 7,056; `[M-H]-` 5,665; `[M+C2H4O2-H]-` 3,297; `[M+Na]+` 1,458 |
| Instrument class | QTOF 15,830; Orbitrap 10,564; unknown 1,459; ion trap 1,225; QQQ 82 |
| Library | spectraverse 11,054; gnps 8,797; pluskal_ms2 3,197; riken 2,449; massbank 2,227 |
| CHO-only formulas | 11,400 (39.1%) |
| Edit type (group-level pairs) | acyclic 12,675; ring scaffold change 5,381; methyl/methoxy position 3,877; bond or proton shift 2,765; functional-group interconversion 1,875; other position 1,595; hydroxyl position 992 |

Edit types come from a deterministic classifier (Murcko scaffold, functional-group counts, WL r=2 diff atoms; no
MCS). 43% of pairs are acyclic. Most of these are lipids measured as `[M+NH4]+`, which are far from the natural-product
target. The pilot should cap or exclude them.

**Manifest.** The manifest is in this worktree's `build/orth_s0_diff/`, with SHA-256 in `s0_diff_report.json` →
`pairs.files`:

- `close_isomer_pairs.parquet`
- `close_isomer_molecules.parquet`
- `tautomer_flagged_pairs.parquet`
- `pair_spectrum_rows.parquet`: one row per (group, molecule) spectrum, with the row index into `combined.parquet`.

## 2. Physical signal-to-noise on measured pairs

**Sample.** 2,013 train-split pairs, stratified by polarity, instrument class and edit type, in deterministic sha256
order. Spectra were matched by collision energy: 521 pairs share an exact CE, 1,459 have no CE on either side, and 33
use the nearest CE.

**Spectral divergence: close isomers against same-molecule replicates.** Replicates are the same molecule, group and
CE with a different observation.

| Measure | Isomers, exact CE (n=517) | Replicate pool (n=3,892) |
|---|---|---|
| 1 − cosine, mean / median | 0.424 / 0.272 | 0.281 / 0.030 |
| 1 − weighted entropy similarity, mean | 0.494 | 0.343 |
| Share of peaks with \|ΔI\| > 0.05 | 0.342 | 0.402 |

The paired comparison on 793 CE-matched pairs (each isomer pair against a replicate of molecule A) gives:

| Measure | Isomer minus replicate | 95% CI |
|---|---|---|
| 1 − cosine | +0.248 | 0.219 to 0.278 |
| 1 − entropy similarity | +0.178 | 0.160 to 0.197 |
| Share of differential peaks | +0.043 | 0.027 to 0.059 |

The ratio of mean divergences (isomers over replicates) is 1.51 for 1 − cosine and 1.44 for 1 − entropy similarity.

Replicate noise is large. 35% of replicate peaks with intensity >= 0.2 are missing from the other replicate. The 95th
percentile of \|ΔI\| on peaks detected in both replicates is 0.152, and that value is the differential-peak threshold.

**Is the difference localized?** This was tested on the 992 `[M+H]+` and `[M-H]-` pairs of the sample. Each peak is
explained by the bond-cut fragments of the isomer where it is stronger (single acyclic cuts, same-ring bond pairs and up
to 600 acyclic bond pairs, matched within 10 mDa).

- **Fragment-composition direction test (primary result).** A differential peak that is stronger in A is matched by a
  fragment composition that only A can form in 79.9% of pairs (95% CI 77.3% to 82.3%, 527 pairs). Matching a
  composition that only B can form is the swapped-isomer null, which is 50% by construction. Stable peaks score 61.2%
  (CI 54.0% to 68.3%). So peaks that change between measured isomers carry the structural difference at the fragment
  level. This is the supervision signal F2 needs.
- **WL diff-atom touch (negative result).** The test asks whether the explaining fragment contains a WL diff atom. Both
  the true partner's and a random same-formula decoy's diff atoms touch fewer fragments than random atom sets of the
  same size. That is expected, because diff atoms cluster together. True minus decoy, size-matched, is −0.004 for r=1
  (CI −0.022 to 0.013), −0.012 for r=2 (CI −0.031 to 0.007) and +0.001 for r=3 (CI −0.014 to 0.017). Differential
  peaks touch diff atoms more often than stable peaks: +0.050, +0.068 and +0.082 for r=1, 2 and 3, all with CIs above
  zero. WL diff atoms therefore separate changing peaks from stable ones within a pair, but they carry no partner-specific
  localization beyond a decoy.

## 3. Slate density, anchor-free sampler, WL speed and stereo invariance

**`formula_hard_negatives_tanimoto_v2_csr.npz` density.** The file has 675,414 queries. The split unit is the formula:
10% of 104,926 formulas go to val by sha256 hash. The script checked that no rival in the first 2 million crosses the
split. The table counts queries with at least K−1 rivals at Tanimoto >= 0.50.

| K | All queries | Real-spectra queries | Sim-only queries | Train / val | Train real / val real |
|---|---|---|---|---|---|
| 4 | 125,423 | 17,535 | 107,888 | 113,402 / 12,021 | 15,929 / 1,606 |
| 6 | 82,974 | 9,695 | 73,279 | 75,133 / 7,841 | 8,879 / 816 |
| 8 | 64,956 | 7,187 | 57,769 | 58,987 / 5,969 | 6,587 / 600 |
| 12 | 49,085 | 5,138 | 43,947 | 44,821 / 4,264 | 4,731 / 407 |
| 16 | 42,129 | 4,209 | 37,920 | 38,562 / 3,567 | 3,868 / 341 |

**One split for both data sources.** The pair split and the formula split disagree if they are used independently:

- 2,123 pair-val molecules sit in slate-train formulas.
- 1,180 pair-train molecules sit in slate-val formulas.
- 175 formulas hold both pair-train and pair-val molecules.

F2 must use one rule. Slate val formulas are the 10% hash formulas plus every formula of a pair-val molecule (11,110
formulas). Pair-train molecules in those formulas are dropped from training (1,902 molecules). With that rule, K=8
gives 5,438 real-spectra train queries and 1,749 real-spectra val queries.

**Spectrum-blind centrality AUC.** Three samplers were compared on 1,500 train-split slates each, with K uniform in
[4, min(16, available)]. Each value is the within-slate probability that the answer's feature exceeds a rival's, with
a 1,000-replicate bootstrap CI.

| Feature | Answer-centred (current practice) | Answer-first random pivot | Pivot-first exchangeable |
|---|---|---|---|
| Mean Tanimoto to slate | 0.648 (0.633–0.663) | **0.509** (0.494–0.527) | 0.520 (0.502–0.539) |
| Min diff-atom fraction | 0.453 (0.439–0.466) | **0.498** (0.483–0.514) | 0.492 (0.476–0.508) |
| Unique-atom fraction (u_a) | 0.366 (0.352–0.379) | **0.494** (0.478–0.508) | 0.476 (0.460–0.493) |
| Same-formula degree | 0.509 (0.496–0.521) | 0.478 (0.466–0.491) | 0.526 (0.514–0.539) |
| Is a training molecule | 0.596 (0.589–0.603) | 0.622 (0.614–0.630) | 0.656 (0.647–0.665) |
| Has real spectra | 0.521 (0.514–0.528) | 0.524 (0.516–0.532) | 0.545 (0.536–0.553) |

The answer-first random-pivot sampler is the one to use. Its pivot is a uniform Tanimoto >= 0.5 rival of the answer
(never the answer). Its K−1 rivals are drawn uniformly within Tanimoto >= 0.5 of the pivot, and the answer goes in at a
uniform position (position-uniformity chi-square p = 0.23). It brings all three geometry features to within 0.01 of
0.50. Degree keeps a small reversed bias of 0.022. Pivot-first sampling gives no further gain.

No sampler removes the training-molecule shortcut. Answers are pack training molecules by construction, but only 66%
of CSR rivals are. Sampling rivals with exposure parity is required (see the defenses below).

**WL diff-atom speed.** Parsing and all-pairs diff atoms for r=1, 2 and 3 take 10.3 ms per slate, on 179 slates with
mean K of 13.8.

**WL diff atoms against exact MCS edit atoms.** The test used 400 train pairs with at most 40 heavy atoms, and
`rdFMCS` with element and bond-order matching and a 600 s timeout. There were zero timeouts. The median MCS took
0.001 s and the slowest took 54.7 s. The mean number of MCS edit atoms is 4.35.

| Radius | Precision | Recall | Recall within 1 bond | Mean WL diff atoms |
|---|---|---|---|---|
| r=1 | 0.245 | 0.339 | 0.554 | 6.0 |
| r=2 | 0.239 | 0.516 | 0.695 | 9.4 |
| r=3 | 0.232 | 0.674 | 0.792 | 12.6 |

**Stereo invariance.** On 2,000 pack molecules that carry stereo tokens, three outputs were compared between the raw
stereo SMILES and the stereo-stripped, re-ingested SMILES: WL r=3 labels, stereo-free canonical SMILES and Morgan bits.
The maximum absolute deviation is exactly 0.0, so `Stereo_inv == 0`.

## 4. Training-exposure audit on dev04 S_sel

**Population.** Folds 0 to 4 with `is_dev04` give 3,370 molecules. The S_sel hash on the raw `g_` component_id keeps
2,345 of them. Excluding the 6 inspected Enveda molecules that fall in S_sel leaves 2,339 molecules (1,618 GNPS, 604
Public NP, 107 Enveda, 10 TIMS Bench).

Every read was filtered at read time: molecules by `is_dev04` and fold, `splits.parquet` by case_id and fold,
candidates and channels by S_sel molecule_id. No S_conf or `external_check` row was loaded. Zero answers are in the W13
pack (asserted).

**Rival overlap with `w13_unified_timstof_pack/molecules.parquet`, same-formula shortlist rivals:**

| Category | Rivals |
|---|---|
| Unseen | 112,476 |
| Training positive (`is_train_mol`) | 32,820 |
| Hard negative only | 19,180 |
| Share seen in either role | 31.6% |

**Channel score shift, seen minus unseen.** Scores are within-molecule z-scores over the shortlist. Strata are molecule
× same-formula flag × Tanimoto-to-answer bin. CIs are 2,000-replicate cluster bootstraps over `scaffold_group_id`.

| Channel | Hard-negative-only rivals | Training-positive rivals |
|---|---|---|
| `w13_t07_h2` (trained on the pack) | −0.166 (−0.202 to −0.131) | **+0.640 (0.549 to 0.737)** |
| `flare_v2` (built before the pack) | −0.176 (−0.214 to −0.147) | −0.037 (−0.091 to 0.019) |
| `ranker_ens4` (built before the pack) | −0.143 (−0.194 to −0.101) | −0.525 (−0.561 to −0.490) |

The dev04 cube was built on 1 December 2026 and the pack on 4 December. That makes `flare_v2` and `ranker_ens4` natural
controls. The difference-in-differences (`h2` minus control, same rows and strata) gives:

| Exposure | h2 minus `flare_v2` | h2 minus `ranker_ens4` |
|---|---|---|
| Hard negative only | +0.010 (−0.029 to 0.057) | −0.023 (−0.076 to 0.047) |
| Training positive | **+0.676 (0.618 to 0.736)** | **+1.164 (1.076 to 1.255)** |

Being a hard negative in training did not bias `h2`. The −0.15 z shift is shared by all channels, so it reflects what
those molecules are, not exposure. Being a training positive did bias it: `h2` promotes rivals it saw as answers in
training. On dev04 those rivals are never the answer. This bias already exists in `B_full`, so the integrator should
know about it.

## Required defenses for F2-DiffCross-Measured

1. **Slates.** Use the answer-first random-pivot sampler with the unified split above. Before training, re-check that
   the blind geometry AUCs lie within 0.5 ± 0.03.
2. **Exposure parity.** Draw rivals so that "is a training molecule" carries no answer information. Either restrict
   rivals to training molecules (molecules that are also positives elsewhere), or reweight rival sampling until the
   blind `is_train_mol` AUC is within 0.5 ± 0.03. Run the weight-shared spectrum-masked twin head the plan already
   specifies.
3. **Exposure diagnostic at the pilot gate.** On S_sel, report F2's score shift for training-positive and
   hard-negative-only rivals against unseen rivals, as a difference-in-differences against `flare_v2`. Fail the pilot
   if the training-positive shift CI lies above +0.10 z.
4. **Measured-pair supervision.**
   - Use CE-matched pairs only (exact CE, or CE missing on both sides).
   - Cap acyclic and lipid pairs at 25% of each batch.
   - Supervise on fragment-composition differences (bond-cut compositions unique to one isomer), not on WL diff atoms.
   - If an atom-level edit target is needed, precompute deterministic MCS offline. There were zero timeouts on 400
     pairs, but the slowest took 55 s, so it cannot run inside the training loop.
5. **Stereo.** Ingest stereo-free canonical SMILES. `Stereo_inv` is 0 under that rule.

## Reproduce

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
    .venv/bin/python -I pipeline/results/orth_s0_diff/audit_s0_diff.py --stage all
```

- **Run time.** Wall time was 99 s for the pairs stage, 22 s for SNR, 107 s for slates and 82 s for exposure, with 4
  worker processes. Peak RSS was 2.9 GiB in the main process and 2.3 GiB in the largest worker.
- **Determinism.** Each run is deterministic (sha256 ordering and a fixed seed). A second full run reproduced every
  headline number.
- **Opened-path manifest.** It is in `s0_diff_report.json` → `opened_path_manifest`. Every data file was opened
  through a guard that refuses paths naming CASMI or `sealed_1_3`, and that records each file's size and SHA-256. A
  `sys.addaudithook` hook also records every Python-level open under `build/` or `legacy-pipeline/` and refuses locked
  paths. The hook's list is cumulative across stages run in one process. Zero locked paths were opened. The dev04 cube's
  `baselines/` (rank outcomes) were never opened.
