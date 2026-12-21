# Track 1A: the cross-instrument translator (Deep Research Idea #27), payoff (b)

Branch `exp-w5-crossinst-translator`. CPU only: no GPU, no Colab, no Modal, no Kaggle, and no CASMI file was read.

**The idea.** Most reference spectra of the timsTOF test molecules come from other instruments (Orbitrap, QTOF), so a
true library match can score under the library rule's cutoff. A translator would map an Orbitrap or QTOF reference
spectrum into the spectrum the same molecule gives on a timsTOF, before the library rule compares it with the query.
This record tests payoff (b) only: translated references in library matching. The rule's cutoffs, the combiner weights
and every prior stay as they are; only the reference spectrum that the rule sees changes.

**The predictions.** The research report estimated +0.004 to +0.012. The coordinator predicted +0.000 to +0.003 on
np_0_4 twins, with about a 10 % chance of KEEP.

## Files

| File | What it is |
|---|---|
| `phase0_audit.py` | The Phase 0 audit, with its stop rule in its docstring (committed before the first run, `db6dc1e0`) |
| `phase0_audit.json` | The audit's record (second run, `00272796`: three bookkeeping fixes, same stop rule) |
| `phase0_audit_first_run.json` | The first run's record, kept: same decision, a slice size of 1,028 instead of 1,029 |
| `phase1_pairs.py`, `phase1_pairs.json` | Phase 1, step 1: the pair study and its selection (no cube read) |
| `phase1_fit_cube.py`, `cube_translators/` | Step 2: the six fits of the selected translator, with their leakage counts |
| `crossinst_cube_hook.py` | Step 3: the judge's hook (production `library_matches` on translated references) |
| `judge_parity_identity.json`, `hook_counts_parity_identity.json` | The hook with no translation: equal to the baseline |
| `judge_cube_dev04.json`, `hook_counts.json` | The one judged read (logged) and its counts |
| `phase1_diagnostics.py`, `phase1_diagnostics.json` | The diagnostics after the read (not logged, not used for the decision) |
| `pipeline/isomer_rank/crossinst_translator.py` | The training exclusions, the pair groups and the translators; off by default, nothing imports it |
| `pipeline/tests/test_crossinst_translator.py` | Its 13 tests: exclusions, by-molecule split, precursor kept, no invented peak, gradient into every conditioning table, movement record, determinism |

## Phase 0: the audit (folds 0 to 4, `wave_d_s4_t1a`'s library rule)

**Decision: PASS by the rule written before the run, and only just.** The population of part (b) is 15, the threshold.
The real-spectrum oracle covers only 2 of the 15 molecules, fewer than the 3 the rule needs to scale it, so the rule
read the ideal ceiling in its place: +0.0097 on np_0_4, over the +0.003 bar. Read with its own two molecules, the
oracle scales to +0.0012 (0.0833 x 15 / 1,029), under the bar; the rule said beforehand that two molecules cannot be
scaled, and it was applied as written.

The parity checks hold. The audit's own call of the production library code equals the cube's `lib_t1a` channel on
every row of the three natural-product datasets, in both modes (largest difference 3e-8: the channel is stored as
float32). The places from the judge's kernel equal the frozen `wave_d_s4_t1a` places for every molecule.

### (a) The pairs

A pair group is a (molecule key, adduct) that holds a timsTOF spectrum of a training source (`gnps`, `enveda-180`) and an
Orbitrap or QTOF spectrum.

| Pair groups | Groups | Keys | timsTOF spectra | Orbitrap spectra | QTOF spectra |
|---|---:|---:|---:|---:|---:|
| All | 9,428 | 7,942 | 26,181 | 58,874 | 19,053 |
| After the exclusions | 7,645 | 6,435 | 21,369 | 38,025 | 5,884 |
| After the exclusions, without GNPS timsTOF stress keys | 3,036 | 2,226 | 9,836 | 16,520 | 70 |

The exclusions remove every key of Enveda natural products, TIMS Bench plant standards and Public natural products (all
folds, `external_check` too), the held-out list and the frozen exclusion lists: 9,579 keys, 1,783 groups. Without the GNPS
timsTOF stress keys, the timsTOF side is `enveda-180` alone and QTOF nearly disappears (7 groups). Polarity after the
exclusions: 6,617 positive and 1,028 negative groups. Collision energies: the timsTOF side is 20, 40, 60 eV or the
stepped 20-40-60 eV (54 % of its spectra carry no energy: all of `gnps`); the Orbitrap side is mostly MSnLib's 20, 30, 45
and 60 (and stepped) normalized energies; 20 % carry none.

The similarity between the two instruments, measured with the library rule's own similarity (precursor-stripped entropy
similarity, matched-peak shrinkage at 4) on a seeded sample of 9,428 groups:

| Reading | Median | Quartiles | Share at or over 0.75 |
|---|---:|---:|---:|
| Every timsTOF-Orbitrap/QTOF pair | 0.659 | 0.460 to 0.776 | 31 % |
| Per timsTOF spectrum, its best Orbitrap/QTOF spectrum (what the rule sees), after the exclusions | 0.778 | 0.684 to 0.842 | 59 % |
| The same, without GNPS timsTOF stress keys | 0.751 | 0.658 to 0.812 | 50 % |
| Per timsTOF spectrum, its best other timsTOF spectrum | 0.890 | 0.793 to 0.937 | 82 % |

The instrument gap, on the same timsTOF spectrum, is a median of +0.088 (quartiles +0.041 to +0.148): another timsTOF
spectrum matches better than the best Orbitrap/QTOF spectrum 88 % of the time. The research report's 0.56 is not
reproduced: all pairs read 0.66 and the best pair per spectrum 0.78; only QTOF pairs (0.52) and MassBank pairs (0.55)
read near 0.56. By source library, with the rule's similarity: GNPS-REFRAME Orbitrap pairs 0.80, MSnLib 0.64, MultiMS2
0.67, MassBank 0.55, RIKEN 0.24. For [M+Na]+ the best pair per spectrum reads 0.37.

### (b) Who could gain (twins)

| Dataset (folds 0 to 4) | Molecules | Answer has a visible reference | ... on the query's instrument | Best reference from another instrument | Not at place 1 | **Population (b)** | Same-instrument comparison |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products (timsTOF) | 168 | 165 | 47 | 158 | 17 | **15** | 0 |
| TIMS Bench plant standards (timsTOF) | 17 | 17 | 3 | 15 | 0 | **0** | 0 |
| Public natural products (Orbitrap/QTOF queries; general-translator view only) | 843 | 734 | 597 | 370 | 285 | 132 | 95 |

Population (b) is the molecules whose answer's best visible reference comes from another instrument and whose answer is
not at place 1. Of the 15 Enveda molecules, 5 have the answer promoted but not first (a wrong candidate sits above it)
and 10 have it not promoted; 10 sit at places 2 to 5, 3 at places 6 to 25, 2 beyond 25. Their lost reciprocal rank sums to
9.94. Two more Enveda molecules not at place 1 have no visible reference at all. Under `wave_d_s4_t1a_v2` the count is
also 15.

### (c) The oracle

The only real timsTOF spectra of an answer that the twins hide holds back are the case's own pool acquisitions that are
not the query acquisitions (the evaluation build hides every pool acquisition of a case). An oracle reference must be the
same source record as such an acquisition, carry no twin link to a query acquisition, sit under the answer's key and be
on the query's instrument.

- Enveda: 97 cases have such a spectrum, 5 of the 15 molecules of (b) do, and 2 are covered (the spectrum matches the
  query at all). Their oracle similarity against the Orbitrap/QTOF similarity: 0.852 against 0.829, and 0.732 against
  0.889. A real timsTOF spectrum of the answer is not always closer to the query than the Orbitrap spectrum.
- The judge's kernel, paired, twins (oracle `add`): np_0_4 +0.0002 (one molecule rises by 0.167 in reciprocal rank),
  enveda_0_4 +0.0010, timsbench 0. Mean change per covered molecule 0.0833; scaled as the rule defines it,
  +0.0012 on np_0_4 (not used: 2 < 3 covered).
- The ideal ceiling (the answer's library value set to 1.0 for all 15): np_0_4 **+0.0097**, enveda_0_4 +0.0592, 15
  molecules rise. No change of the answer's references can give more in twins.
- For Public natural products (a general translator, which this idea does not build), the oracle covers 49 molecules
  and its median uplift is +0.136; its paired change is np_0_4 +0.0133 (22 molecules rise, 0 fall).

### (d) The harm side (noref)

In noref the answer has no reference, so every promotion is wrong. On Enveda natural products (folds 0 to 4), 53 wrong
candidates are promoted today, in 32 molecules; 51 of them owe it to an Orbitrap/QTOF reference. TIMS Bench has 2, both
from Orbitrap/QTOF references. A translator that lifted every Orbitrap/QTOF similarity by the measured instrument gap
(+0.088) would put 40 more wrong Enveda candidates over the cutoff, in 29 molecules, and 15 of those molecules have their
answer at place 1 today. A useful translator must therefore lift true matches more than it lifts isomers; part (a) cannot
say whether it does, and Phase 1 measures it.

### (e) The hidden test's references, from the records

No record states the instruments of the hidden test's reference spectra. The records say this:

- `legacy-pipeline/results/kaggle/README.md`: "About one test molecule in six is found by library search at all [...]
  p1 from 0.16 to 0.19", and p1 "is a lower bound on 'has public [reference spectra]'".
- `pipeline/results/isomer_rank/library_term.md`: "about a fifth of the hidden test's molecules have reference spectra",
  and they "will have references from other laboratories and instruments, as CASMI's do".
- `pipeline/results/isomer_rank/library_recall.md`: "The hidden test is timsTOF; most references come from other
  instruments".
- `pipeline/results/failure_study/cases.md`: "I found no primary source in the repository for the statement that a
  minority have reference spectra; the records assert it."
- `pipeline/results/board_probes/README.md`: under `wave_d_s4`, the answer is at place 1 for 43 % of the test molecules
  and at places 2 to 25 for about 15 %.

## Phase 1: plan and decision rules (written before any Phase 1 read)

**Step 1, the pair study (no cube read).** The pair groups after the exclusions are split by molecule key (SHA-256 of
the key): 70 % train, 15 % validation, 15 % test. Every translator changes only intensities of fragment peaks of
Orbitrap/QTOF spectra: it rescales a peak or sets it to zero, never adds a peak, never moves a peak, and never changes a
peak at or above the precursor minus 1.5 Da. The translators:

- `identity`;
- `reweight`: an intensity multiplier per bin (source instrument x polarity x relative m/z decile x relative intensity
  bin), the median log ratio of matched peak intensities (timsTOF over Orbitrap/QTOF) on the train split;
- `keep_shared(t)`: drop a fragment peak whose bin's survival rate on the train split (the share of the group's timsTOF
  spectra that hold a peak within 0.01 Da) is under t, t in {0.1, 0.2, 0.3, 0.4, 0.5}; `reweight_keep(t)`: both;
- `neural(t)`: a per-peak network (two hidden layers of 64) with conditioning tables for the source instrument, the
  source library family, the adduct group and the collision-energy bin; one head predicts survival, one the log
  intensity ratio; peaks whose survival is under t are dropped, t in {0, 0.1, 0.2, 0.3, 0.4, 0.5}. Trained on CPU,
  seeded and deterministic; its `.record.json` holds the relative L2 movement of every module.

The measure, per timsTOF spectrum of a held-out key: `s_true`, the best library-rule similarity (`wave_d_s4_t1a`:
entropy, matched-peak shrinkage at 4) over the group's translated Orbitrap/QTOF spectra; `s_imp`, the best over the
translated Orbitrap/QTOF spectra of other keys with the same adduct and a precursor within 0.005 Da (isomers; at most 40
spectra from at most 10 keys, seeded). `net` = the mean of [1 if s_true >= 0.75 and s_true >= s_imp] minus [1 if
s_imp >= 0.75 and s_imp > s_true], over the spectra with at least one impostor: a true promotion that comes first,
less a wrong promotion that comes first. Reported beside it: the share of true pairs at or over 0.75 and the share of
impostors at or over 0.75.

**Selection.** The variant with the highest `net` on the validation split, identity excluded, goes to the cube. The
test split reports it once, paired against identity, with a bootstrap interval by key.

**Step 2, the cube's translators.** The selected variant is fitted again on every allowed key. It translates the
Orbitrap/QTOF references of the timsTOF-query datasets only: Enveda natural products and TIMS Bench plant standards
with the fit on every allowed key; GNPS timsTOF stress fold f with a fit that leaves out the GNPS timsTOF stress keys of
fold f (5 fits). Public natural products is not touched (its queries are Orbitrap/QTOF).

**Step 3, one judged read.** `judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a` with the
hook of this folder, modes noref, twins and nolib, logged, `--out-json judge_cube_dev04.json`.

**The decision rule.**

- **KEEP** only if all hold: the judge's verdict is KEEP; Enveda natural products (`enveda_0_4`) and TIMS Bench plant
  standards (`timsbench`) do not fall in noref or in twins (paired difference >= 0); nolib changes by exactly zero on
  every slice; the model-health gates pass (every trained module moves at least 1 % in relative L2; every conditioning
  table has a non-zero trained norm).
- **DROP** if the judge says DROP, or if `enveda_0_4` or `timsbench` falls in noref or twins with a 95 % interval wholly
  under zero.
- **INCONCLUSIVE** otherwise. A point fall on Enveda or TIMS Bench whose interval spans zero is not kept.

Note on the judge: its KEEP needs a gain in noref. In noref the answer has no reference, so a translator can move a
molecule only through the wrong candidates' references: by removing a wrong promotion (a gain) or adding one (a loss).

## Diagnostics after the judged read (planned before they ran; they do not change the decision)

The judged read (below) came out KEEP by the rule above. Its hook counts show how: the translator never added a
promotion on Enveda natural products; it removed 10 wrong promotions in noref and, in twins, 10 wrong and 5 answer
promotions. So the gain may come from fewer matched peaks (the matched-peak shrinkage at 4 then lowers every
Orbitrap/QTOF similarity) rather than from a translation into timsTOF space. Before writing the result, four readings
on the same folds, not logged (`--no-log` equivalent: `phase1_diagnostics.py` calls the judge's kernel directly):

1. **Repeat**: the selected translator again; it must equal the judged read exactly (a check of the hook's refactor).
2. **Random-drop control**: zero the same share of fragment peaks of the same spectra, at random positions. If it
   gains as much in noref, the gain is a stricter rule in disguise, not translation.
3. **Threshold neighbours**: the same bins with thresholds 0.3 and 0.2 (the pair study's runners-up), to show whether
   the gain depends on one threshold.
4. **On top of `wave_d_s4_t1a_v2`** (the rule in the board's best stack, `reach-v2-full`, 0.491): the translator under
   the v2 rule against the v2 rule alone. v2 already removes false promotions with a linear-cosine floor, so the two may
   overlap.

## Phase 1: results

### Verdict: INCONCLUSIVE, not kept

The judge reads **KEEP** against `wave_d_s4_t1a`, and the conditions of the rule above hold. But the change is not
kept, for three reasons:

1. **The Track 1A gate of the roadmap fails** (`pipeline/docs/three_track_roadmap.md`, workstream 1A; AGENTS.md: a kept
   change needs the judge's KEEP *and* the workstream's gate). The gate asks `np_0_4 >= +0.005` and
   `enveda_light_le348 >= +0.015` in noref; the read is `+0.0019` and `+0.0137`. My own rule above left this gate out;
   that was my error, and the repository's rule binds.
2. **It is not a translation.** On Enveda natural products the translator never lifted an answer over the cutoff: it
   added 0 promotions and removed 10 wrong ones in noref (and 10 wrong plus 5 answer promotions in twins). A control
   that zeroes the same share of peaks at random gains *more* in noref (`np_0_4 +0.0060`) and loses in twins
   (`gnps_0_4 -0.0193`, 8 up and 80 down). Fewer peaks means fewer matched peaks, and the matched-peak shrinkage at 4
   then lowers every Orbitrap/QTOF similarity: the gain is a stricter promotion rule in disguise. What the learned bins
   add is that they lose almost nothing in twins.
3. **On the rule the board's best stack uses (`wave_d_s4_t1a_v2`), the judge reads INCONCLUSIVE:** `np_0_4` noref
   `+0.0007` (`+0.0000` to `+0.0019`), `enveda_0_4` `+0.0043`. The v2 rule's linear-cosine floor already removes most
   of the same false promotions.

The payoff the idea is about (a true cross-instrument match lifted over the cutoff) did not occur on Enveda natural
products or TIMS Bench plant standards. Forecast by the roadmap's rule (section 4.2), from Enveda natural products:
`+0.006` on `wave_d_s4_t1a`, `+0.002` on the v2 stack; both far inside the board's noise of `0.03`.

### Step 1: the pair study (`phase1_pairs.py`, `phase1_pairs.json`)

7,645 pair groups after the exclusions (train 5,358, validation 1,145, test 1,142; 0 banned keys; 0 keys in two
splits). Training data: 19,618 Orbitrap/QTOF spectra, 827,860 fragment peaks; 56 % of them have a peak within 0.01 Da
in at least one timsTOF spectrum of the same key and adduct, and the matched peaks' intensity shares barely differ
(median log ratio `+0.03`). Fitting took 3.7 s on CPU (the network: 4 epochs, every module moved, the smallest relative
L2 movement 0.56, every conditioning table non-zero).

| Variant (validation) | `net` | True pairs at or over 0.75 | Impostors at or over 0.75 | Peaks zeroed |
|---|---:|---:|---:|---:|
| identity | 0.6018 | 59.9 % | 0.74 % | 0 % |
| reweight | 0.5778 | 57.5 % | 0.74 % | 0 % |
| keep_shared 0.2 | 0.6195 | 61.8 % | 0.85 % | 12 % |
| keep_shared 0.3 | 0.6191 | 61.7 % | 0.81 % | 22 % |
| **keep_shared 0.4 (selected)** | **0.6212** | 61.4 % | 0.81 % | 42 % |
| keep_shared 0.5 | 0.5662 | 55.8 % | 0.56 % | 64 % |
| neural 0.4 (best network) | 0.6167 | 60.9 % | 0.60 % | 45 % |

Test split, `keep_shared 0.4` against identity: `net +0.0216` (`+0.0114` to `+0.0329`; 2,827 spectra, 909 keys; 108
better, 51 worse). By timsTOF source on the test split: `enveda-180` spectra gain (true pairs at or over 0.75: 51.7 % to
55.5 %), GNPS-REFRAME spectra do not (67.4 % to 67.3 %). Intensity re-weighting lowers the similarity at every threshold.
The network does not beat the table of bins.

### Step 2: the cube's translators (`phase1_fit_cube.py`, `cube_translators/`)

Six fits of the selected bins (each 83 to 86 of 240 bins under the 0.4 survival threshold): `all` on 7,645 groups
(6,435 keys) and `gnps_fold_0` to `gnps_fold_4` without that fold's 1,721 to 1,745 GNPS timsTOF stress keys. Each
record holds its leakage counts (0 banned keys, 0 keys of the held-out fold) and the SHA-256 of its key list.

### Step 3: the judged read (`judge_cube_dev04.json`, logged; hook counts `hook_counts.json`)

The parity check first (`judge_parity_identity.json`): the hook with no translation equals the baseline on every slice
in every mode, and it recomputed 293,869 candidate rows per mode with 0 changed.

| Slice | noref | twins | nolib |
|---|---|---|---|
| `np_0_4` (1,029) | **`+0.0019`** (`+0.0004` to `+0.0038`), 7 up, 0 down | `+0.0004` (`-0.0003` to `+0.0015`), 1 up, 1 down | `0` |
| `enveda_0_4` (168) | **`+0.0116`** (`+0.0027` to `+0.0230`), 7 up, 0 down | `+0.0024` (`-0.0018` to `+0.0089`), 1 up, 1 down | `0` |
| `timsbench` (17) | `0` | `0` | `0` |
| `public_np_0_4` (844; not touched) | `0` | `0` | `0` |
| `gnps_0_4` (2,341; fold-out fits) | `+0.0002` (`-0.0008` to `+0.0013`), 9 up, 3 down | `-0.0008` (`-0.0027` to `+0.0012`), 7 up, 10 down | `0` |
| `dev_0_4` (3,370) | `+0.0007` (`-0.0001` to `+0.0016`) | `-0.0004` (`-0.0018` to `+0.0010`) | `0` |
| `enveda_light_le348` (79) | `+0.0137` (`+0.0000` to `+0.0327`) | `+0.0063` | `0` |
| `np_cho` / `np_both_polarities` / `np_chno` | `+0.0013` / `+0.0019` / `+0.0036` | `+0.0006` / `-0.0002` / `0` | `0` |

The seven Enveda molecules that rise in noref each move up one place (2 to 1 three times, 3 to 2 twice, 4 to 3, 6 to
5): a wrong promotion above the answer is gone. In twins one Enveda molecule rises (2 to 1) and one falls (7 to 24).

### The diagnostics (`phase1_diagnostics.py`, `phase1_diagnostics.json`; not logged, not used for the decision)

The repeat equals the judged read exactly.

| Reading (folds 0 to 4) | `np_0_4` noref | `enveda_0_4` noref | `np_0_4` twins | `enveda_0_4` twins | `gnps_0_4` twins | Judge's rule |
|---|---|---|---|---|---|---|
| Translator, threshold 0.4 (the judged read) | `+0.0019` | `+0.0116` | `+0.0004` | `+0.0024` | `-0.0008` | KEEP |
| Random drop of the same share of peaks | `+0.0060` | `+0.0367` | `-0.0016` | `-0.0066` | `-0.0193` (8 up, 80 down) | KEEP |
| Translator, threshold 0.3 | `+0.0013` | `+0.0079` | `+0.0002` | `+0.0011` | `+0.0005` | KEEP |
| Translator, threshold 0.2 | `+0.0006` | `+0.0040` | `-0.0009` | `-0.0058` | `+0.0005` | INCONCLUSIVE |
| Translator on `wave_d_s4_t1a_v2`, against v2 | `+0.0007` | `+0.0043` | `+0.0005` | `+0.0030` | `-0.0009` | INCONCLUSIVE |

The noref gain grows with the share of peaks removed and is largest when they are removed at random: it measures how
many promotions the rule loses, not how well a reference is translated. TIMS Bench plant standards never move, except
under the random drop (twins `-0.0294`, one molecule).

### What this says about payoff (a) (translated spectra as training data)

- The learnable difference between the instruments is mostly which peaks survive: 56 % of Orbitrap/QTOF fragment peaks
  have a timsTOF counterpart, and the intensities of the shared peaks barely differ. Re-weighting intensities made the
  similarity worse, and a per-peak network with conditioning tables did not beat a table of 240 bins.
- So a translated Orbitrap/QTOF library would be the same spectra with about 40 % of their small peaks removed. It
  would add no timsTOF-specific intensity information to GLACIER or the ranker, which already train on about 1.1 million
  `enveda-180` timsTOF spectra.
- The pairs that teach anything come from `enveda-180` (the GNPS-REFRAME pairs gain nothing), and without the GNPS
  timsTOF stress keys the QTOF side nearly vanishes (7 groups). The prior for payoff (a) should be low; I would not
  spend GPU on it without a new source of paired spectra.

### Leakage, model health and tests

- No measured key is in any training set: the pair study has 0 banned keys and 0 keys in two splits; each cube fit has
  0 banned keys and 0 keys of the GNPS fold it is applied to (`cube_translators/fits.json`); the tests
  `test_training_exclusions_cover_every_measured_key_and_read_no_casmi` and
  `test_allowed_groups_hold_no_banned_or_fold_key` check it. No CASMI file was read; the dataset readers refuse one.
- The selected translator is a table of bins with no trained weights: no relative L2 movement, temperature or
  embedding applies to it. The pair study's network passed the gates (smallest movement 0.56, tables non-zero,
  deterministic, gradient into every table: `test_peaknet_*`). Nothing changes any weight or prior: nolib moves by
  exactly zero on every slice, so the spectral-to-prior variance ratio is untouched.

### Files outside git (this worktree's `build/`; not needed by `main` or by any open item)

| Path | Bytes | SHA-256 |
|---|---:|---|
| `build/crossinst_translator/pair_study/peaknet.pt` | 32,389 | `e3a1638d7d2190d411e59d1c82e2900672eb7a74dcdfc4d0cc917f0d52c58bac` |
| `build/crossinst_translator/pair_study/peaknet.record.json` | 808 | `d343d496988c0c65ac38fb81b8bf1ac6833cbf3ce1931b2787325f672d1939cf` |
| `build/crossinst_translator/pair_study/binned.json` | 8,855 | `c3201132d68fa90b7767ae1a307ed3739d96d146faafb831f95690abb570105a` |

The cube's translators are in git (`cube_translators/`). Every number here can be made again on CPU in under five
minutes from the scripts of this folder.

### Where the documents disagree with the box

- `AGENTS.md` names `wave_d_s4_t1a` (`0.486`) as the current best model; `pipeline/CURRENT.md` names `reach-v2-full`
  (`0.491`, profile `wave_d_s4_t1a_v2_t1c_reach_v2`), whose library rule is `wave_d_s4_t1a_v2`. The brief's baseline is
  therefore not the rule the best stack ships.
- The research report's cross-instrument similarity of 0.56 is not reproduced (0.66 over all pairs, 0.78 for the best
  pair per spectrum), and its 43.7k MultiMS2 spectra are 24,546 in the cleaned table.
- `pipeline/results/isomer_rank/library_recall.md` (18 November) says that with twins hidden no answer of the timsTOF
  sets keeps a timsTOF reference; 47 of 168 Enveda answers in folds 0 to 4 do (the energy-merged sibling found 51 of
  166).
- The twins hide file hides every pool acquisition of a case, not only the query acquisitions and their copies.
- `collect_banned_keys()` in `pipeline/formula_to_isomer/mmp_edit_gen.py` bans every dev04 truth key by default (GNPS
  timsTOF stress included, 15,330 keys); with `include_dev04=False` it is the held-out list and the frozen exclusion
  lists only (6,489 keys).

### Proposed graveyard line

```json
{"id": "crossinst-translator-02dec", "date": "2026-12-02", "track": "track1", "idea": "Cross-instrument reference translator (Deep Research Idea #27, payoff b): Orbitrap/QTOF reference spectra translated toward timsTOF (learned peak survival by bin) before the unchanged wave_d_s4_t1a library rule", "verdict": "INCONCLUSIVE", "evidence": "Judge dev04 vs wave_d_s4_t1a KEEP (np_0_4 noref +0.0019 [+0.0004, +0.0038], enveda_0_4 +0.0116, twins np_0_4 +0.0004, nolib 0) but Track 1A gate fails (np_0_4 < +0.005, enveda_light_le348 +0.0137 < +0.015); on wave_d_s4_t1a_v2 INCONCLUSIVE (np_0_4 +0.0007); 0 answers newly promoted on Enveda; a random drop of the same share of peaks gains more in noref (+0.0060) and loses in twins (gnps_0_4 -0.0193)", "why_failed": "Cross-instrument differences are mostly which peaks survive; removing peaks only lowers similarities through matched-peak shrinkage, so the translator filters promotions (which v2's linear-cosine floor already does) and never lifts a true match over the cutoff", "rule": "Do not expect a peak-rescaling or peak-dropping reference translator to recover cross-instrument library misses; test any reference-side change against a random-drop control of the same share of peaks", "ref": "pipeline/results/track1a_crossinst_translator/README.md"}
```

Tests on the branch: `scripts/run_tests.sh full` 1,050 passed, 11 skipped; `test_repo_invariants.py` 7 passed;
`test_crossinst_translator.py` 13 passed.
