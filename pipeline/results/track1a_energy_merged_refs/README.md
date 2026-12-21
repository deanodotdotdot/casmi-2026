# Track 1A: energy-merged composite reference spectra (not kept)

*Branch: `exp-w5-energy-merged-refs` · Date: 2 December 2026 · Verdict: **`INCONCLUSIVE`**, and the gate fails ·
Deep Research Idea #21 · folds 0 to 4 only · 0 CASMI files read · 0 GPU.*

## In short

The idea does not work on our reference library. Composites rescue almost none of the true library hits that the rule
misses, and they add a few wrong promotions. The judge reads a small loss in both modes.

- **Before the judge (the oracle count):** with each molecule's twins hidden, the current rule misses 776 of 2,001
  answers that keep a visible reference (folds 0 to 4; 474 of 916 on the natural-product folds). Composites lift only
  **4** of those 776 over the cutoff (2 on the natural-product folds), and all 4 answers were already at place 1.
- **The judge** (`judge.py cube --tier dev04`, against `wave_d_s4_t1a_v2`): `INCONCLUSIVE`. `noref` `np_0_4`
  `−0.0016` `[−0.0037, +0.0000]` (0 rise, 3 fall); `twins` `np_0_4` `−0.0009` `[−0.0025, +0.0002]` (1 rises, 3 fall).
- **The gate fails** on `noref` `enveda_0_4` (`−0.0069` against a floor of `−0.003`), `noref` `enveda_light_le348`
  (`−0.0084` against `−0.005`), and on every `twins` condition.

## 1. Hypothesis

Hidden timsTOF queries are often acquired with stepped collision energies (for example 20;40;60 eV). Many libraries
store one spectrum per energy. A true library hit can then fail the promotion rule, because no single-energy reference
looks like the stepped query. The fix: per (structure key, adduct, instrument class, source library), build one
composite spectrum from that group's single-energy scans. Add it to the references beside the scans. Keep the rule and
every threshold of `wave_d_s4_t1a_v2` exactly as they are. Never merge the queries, never mix instruments or sources,
never lower a cutoff, never gate on the candidate's score, never make the promotion continuous.

Prediction (the coordinator's, written before the run): `twins` `np_0_4` `+0.002` to `+0.006`, `twins` `enveda_0_4`
`+0.000` to `+0.005`, `noref` between `−0.001` and `0.000`. Outcome: `twins` `np_0_4` `−0.0009`, `twins`
`enveda_0_4` `−0.0020`, `noref` `np_0_4` `−0.0016`. All three are outside the predicted range, on the low side.

## 2. What was built

- **The composite store** (`pipeline/isomer_rank/reference.py`, `build_composites`; command
  `reference.py composites`). It reads the cleaned table and the built base reference. A row joins a group when it has
  exactly one collision energy and a known instrument class. A group with two or more distinct energies gives one
  composite: each member's max-normalised peaks, weighted 1/(members at that energy), summed, clustered within
  0.01 Da, then the table's own cleaning floor (0.1 % of the base peak) and cap (300 peaks), divided by the base peak.
  The store is a second reference directory in the same format, plus each composite's members (rows of the base).
- **The match** (`pipeline/isomer_rank/library_match.py`, `library_matches(..., composites=...)`). Composites are
  matched exactly like base references: the same adduct and cross-adduct rules, entropy similarity, matched-peak
  shrinkage, linear-cosine floor and polarity blend. They join the same maximum. `composites=None` leaves the function
  bit-for-bit as before (tested).
- **The store built here:** 440,036 composites of 232,422 keys from 1,457,243 single-energy spectra (31.1 million
  peaks, 0.52 GiB, 26 s on one core). By instrument: timsTOF 312,630 (312,429 of them from `enveda-180`), Orbitrap
  105,803, QTOF 19,988, QQQ 1,615. By source, the largest: `enveda-180`, `pluskal_ms2` (MSnLib) 77,814, `riken`
  19,565, `mona` 12,761, `massbank` 8,242.
- **No option, no profile.** The result is not kept, so `pipeline/config.py` and `pipeline/profiles/` are unchanged.
  The judge reads the store through a hook ([`emr_cube_hook.py`](emr_cube_hook.py)).

## 3. Leakage guard

The evaluation modes hide reference spectra from a molecule: `noref` hides every spectrum of the answer, `twins` hides
the query's own spectra. A composite is **withheld** from a molecule when any one of its members is hidden from that
molecule. A withheld composite is **rebuilt** for that molecule from its visible members alone when they still span
two or more energies, and **dropped** otherwise. A rebuilt composite is a function of visible spectra only, so no hidden
spectrum can come back in. A composite with a member that is hidden from every molecule (`visible`) is dropped.

The proof in `pipeline/tests/test_energy_merged_refs.py`:

- a rebuilt composite is byte-for-byte the merge of the visible members alone;
- the library score of a molecule with scans hidden equals the score on a library built without those scans (three
  cases: one scan hidden and the composite rebuilt; three hidden and the composite dropped; none hidden);
- with every scan of the answer hidden (`noref`), no composite pair is computed for it.

The counts, per mode, over every molecule of the four development datasets in the cube (from
[`hook_counts.json`](hook_counts.json), written by the judge's run):

| Dataset | Mode | Composites withheld | in full | in part | rebuilt | dropped | Pairs dropped | Pairs rebuilt |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | `noref` | 1,950 | 1,950 | 0 | 0 | 1,950 | 2,097 | 0 |
| Enveda natural products | `twins` | 198 | 138 | 60 | 58 | 140 | 260 | 98 |
| TIMS Bench plant standards | `noref` | 152 | 149 | 3 | 3 | 149 | 158 | 0 |
| TIMS Bench plant standards | `twins` | 3 | 0 | 3 | 3 | 0 | 0 | 0 |
| Public natural products | `noref` | 9,515 | 8,456 | 1,059 | 1,032 | 8,483 | 7,331 | 98 |
| Public natural products | `twins` | 7,304 | 5,303 | 2,001 | 1,812 | 5,492 | 4,505 | 1,017 |
| GNPS timsTOF stress | `noref` | 4,029 | 3,067 | 962 | 950 | 3,079 | 3,316 | 6 |
| GNPS timsTOF stress | `twins` | 1,039 | 1 | 1,038 | 1,023 | 16 | 8 | 164 |

In `noref`, every composite of an answer is hidden in full, so `noref` cannot show a gain from the answer: zero
answers were newly promoted there. The composites rebuilt in `noref` belong to other keys that the hide list touches.

## 4. Before the judge: what the queries and the library hold, and the oracle count

[`measure_before_build.py`](measure_before_build.py) → [`measure_before_build.json`](measure_before_build.json).

**The queries.** Enveda natural products is the only development set whose queries are often stepped: 167 of its
423 spectra (folds 0 to 4) carry several energies, in 108 of its 168 molecules (`20;50` 102 spectra, `20;40;60;80` 38,
`20;40;60` 23). Public natural products has 45 such spectra in 38 of 844 molecules. TIMS Bench plant standards and
GNPS timsTOF stress record no energy.

**The library already holds merged spectra.** The idea assumed that the libraries store single energies only. In our
reference, `pluskal_ms2` (MSnLib) already holds 167,100 merged spectra and `enveda-180` 299,737 stepped timsTOF spectra,
beside their single-energy scans.

**The oracle count** (`twins`, the answer alone, every threshold of `wave_d_s4_t1a_v2`):

| Dataset | Answers with a visible reference | Promoted | True-hit misses | Misses whose score rose | Lifted over the cutoff | Of those, not at place 1 before |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 165 | 121 | 44 | 6 | 1 | 0 |
| TIMS Bench plant standards | 17 | 8 | 9 | 0 | 0 | 0 |
| Public natural products | 734 | 313 | 421 | 19 | 1 | 0 |
| GNPS timsTOF stress | 1,085 | 783 | 302 | 8 | 2 | 0 |
| **All, folds 0 to 4** | **2,001** | **1,225** | **776** | **33** | **4** | **0** |

Why so few: where a composite raises a missed answer's score, the median rise is `0.005` to `0.015`, while the median
missed answer sits `0.10` to `0.23` below its cutoff. The drop-only rule (no rebuild) lifts the same 4.

A leaky reference point, **not a candidate rule**: with hiding switched off for composites, 275 misses would be lifted
(261 of them on Public natural products). Those composites contain the query's own hidden spectra, so they match the
query almost by construction. It shows that the leakage guard is what stands between this idea and a fake gain.

## 5. The judge (`judge.py cube --tier dev04`, 10,000-rep paired bootstrap)

The main cube holds no frozen `wave_d_s4_t1a_v2` baseline (only `wave_d_s4`, `wave_d_s4_t1a` and the v3.1 one). So,
following the v2 record: a writable copy of the cube in this checkout's `build/dev04_cube`, and
`judge.py freeze-baseline --name wave_d_s4_t1a_v2 --preset wave_d_s4_t1a --hook pipeline.results.track1a_library_v2.t1a_v2_cube_hook:apply_t1a_v2_library`.
Parity check: that hook against the frozen `wave_d_s4_t1a` reproduces the v2 record's
[`judge_cube_dev04.json`](../track1a_library_v2/judge_cube_dev04.json) exactly (all 69 slices: difference, molecules
that rise and fall). Then the variant: `--baseline wave_d_s4_t1a_v2 --preset wave_d_s4_t1a --hook
pipeline.results.track1a_energy_merged_refs.emr_cube_hook:apply_v2_emr_library`, record
[`judge_cube_dev04.json`](judge_cube_dev04.json).

**Verdict: `INCONCLUSIVE`** ("NP04 noref −0.0016 CI [−0.0037, +0.0000] within noise").

| Slice | N | `noref` diff | 95% CI | rise / fall | `twins` diff | 95% CI | rise / fall |
|---|---:|---:|---|---|---:|---|---|
| `np_0_4` | 1,029 | `−0.0016` | `[−0.0037, +0.0000]` | 0 / 3 | `−0.0009` | `[−0.0025, +0.0002]` | 1 / 3 |
| `enveda_0_4` | 168 | `−0.0069` | `[−0.0179, +0.0000]` | 0 / 2 | `−0.0020` | `[−0.0089, +0.0030]` | 1 / 1 |
| `enveda_light_le348` | 79 | `−0.0084` | `[−0.0253, +0.0000]` | 0 / 1 | `−0.0042` | `[−0.0190, +0.0063]` | 1 / 1 |
| `timsbench` | 17 | `+0.0000` | `[+0.0000, +0.0000]` | 0 / 0 | `+0.0000` | `[+0.0000, +0.0000]` | 0 / 0 |
| `np_cho` | 717 | `−0.0016` | `[−0.0042, +0.0000]` | 0 / 2 | `−0.0015` | `[−0.0036, +0.0000]` | 0 / 3 |
| `np_chno` | 277 | `−0.0018` | `[−0.0054, +0.0000]` | 0 / 1 | `+0.0006` | `[+0.0000, +0.0018]` | 1 / 0 |
| `np_both_polarities` | 511 | `−0.0023` | `[−0.0059, +0.0000]` | 0 / 2 | `−0.0011` | `[−0.0033, +0.0000]` | 0 / 2 |
| `dev_pubchem_only` | 501 | `+0.0000` | `[+0.0000, +0.0000]` | 0 / 0 | `+0.0000` | `[+0.0000, +0.0000]` | 0 / 0 |
| `dev_0_4` | 3,370 | `−0.0005` | `[−0.0012, −0.0000]` | 0 / 4 | `−0.0003` | `[−0.0008, +0.0001]` | 1 / 3 |
| `nolib`, every slice | | `+0.0000` | | 0 / 0 | | | |

**Molecules with a reference left** ([`eval_has_ref_twins.py`](eval_has_ref_twins.py) →
[`emr_details.json`](emr_details.json), the v2 record's definition), `twins`:

| Slice | N | diff | 95% CI | rise / fall |
|---|---:|---:|---|---|
| `np_0_4` `has_ref_twins` | 916 | `−0.0005` | `[−0.0017, +0.0004]` | 1 / 2 |
| `enveda_0_4` `has_ref_twins` | 165 | `−0.0020` | `[−0.0091, +0.0030]` | 1 / 1 |
| `public_np_0_4` `has_ref_twins` | 734 | `−0.0001` | `[−0.0003, +0.0000]` | 0 / 1 |
| `dev_0_4` `has_ref_twins` | 2,001 | `−0.0002` | `[−0.0008, +0.0002]` | 1 / 2 |

**Promotions** (folds 0 to 4, from [`hook_counts.json`](hook_counts.json)): in `noref`, 6 new promotions, 0 of them
right (3 Enveda, 2 Public, 1 GNPS), 0 lost. In `twins`, 10 new promotions, 4 of them right (1 Enveda, 1 Public, 2 GNPS),
0 lost. Composites also raised the similarity of candidates that were already promoted (33 in `noref`, 204 in `twins`),
which can reorder promoted candidates among themselves.

**The molecules that moved:** `noref`: two Enveda answers fell from place 1 (to 2 and to 3), one Public answer from 1
to 2, one GNPS answer from 4 to 5. `twins`: one Enveda answer rose from 3 to 2, one Enveda answer fell from 1 to 2, two
Public answers fell (1 to 2, 3 to 4).

## 6. The gate (set by the coordinator before the run)

| Condition | Reading | Result |
|---|---|---|
| `noref` `np_0_4` `≥ −0.003` | `−0.0016` | pass |
| `noref` `enveda_0_4` `≥ −0.003` | `−0.0069` | **fail** |
| `noref` `enveda_light_le348` `≥ −0.005` | `−0.0084` | **fail** |
| `noref` `np_chno` `≥ −0.003` | `−0.0018` | pass |
| no judge `DROP` | `INCONCLUSIVE` | pass |
| `twins`: judge `KEEP` | `INCONCLUSIVE` | **fail** |
| `twins` `np_0_4` gain, interval above zero | `−0.0009` `[−0.0025, +0.0002]` | **fail** |
| `twins` `enveda_0_4` not below zero | `−0.0020` | **fail** |
| `twins` gain on `has_ref_twins` | `np_0_4` `−0.0005` | **fail** |

## 7. Why it failed

1. **The misses are not an energy problem.** A composite is made of the scans that the rule already compares. It
   moves a missed answer's similarity by about 0.01, while the misses sit 0.10 to 0.23 below the cutoff. With twins
   hidden, 115 of the 166 Enveda answers in the candidates keep no timsTOF reference under any adduct, so their true
   hits are cross-instrument matches, and a composite of Orbitrap or QTOF scans is still an Orbitrap or QTOF spectrum.
   The other 51 keep timsTOF spectra uploaded to GNPS; none of those records an energy, so they join no composite
   ([`check_timstof_refs.py`](check_timstof_refs.py) → [`timstof_refs_twins.json`](timstof_refs_twins.json)). (The
   18 November record [library_recall.md](../isomer_rank/library_recall.md) says that no answer of the timsTOF sets
   keeps a timsTOF reference with twins hidden; on the reference and hide files of today, 51 of 166 Enveda answers and
   3 of 17 TIMS Bench answers do, all from the `gnps` source.)
2. **The largest libraries already hold merged spectra** (MSnLib and `enveda-180`), so a stepped query already had a
   merged reference to match where those libraries hold the molecule.
3. **A composite is denser than any one scan.** It holds the fragments of every energy, so it also matches wrong
   isomers that share the common fragments. In `noref` that gave 6 wrong promotions and no right one.

## 8. Files

- Code on the branch only (not proposed for `main`): `pipeline/isomer_rank/reference.py` (the builder,
  `CompositeReference`), `pipeline/isomer_rank/library_match.py` (`composites=`), `pipeline/tests/test_energy_merged_refs.py`.
- Records: this README, [`summary.json`](summary.json), [`judge_cube_dev04.json`](judge_cube_dev04.json),
  [`hook_counts.json`](hook_counts.json), [`measure_before_build.json`](measure_before_build.json),
  [`emr_details.json`](emr_details.json), [`timstof_refs_twins.json`](timstof_refs_twins.json), and the scripts that
  wrote them: [`measure_before_build.py`](measure_before_build.py), [`emr_cube_hook.py`](emr_cube_hook.py),
  [`eval_has_ref_twins.py`](eval_has_ref_twins.py), [`check_timstof_refs.py`](check_timstof_refs.py). The scripts
  import the branch's code.
- Outside git, in this worktree's `build/` only, and not needed by `main`: the composite store
  `build/isomer_rank/reference_energy_merged/` (555,053,750 bytes; `record.json` SHA-256
  `0206a3c539e68c8042963557cf8bd9f7a2d0a9e743556050f1b8ccca0d9777d9`; `peak_mz.npy`
  `dcf20745518b06ce6edaef5aaeade311b14c3bde050f6fe44ceb39abd09376c0`). Rebuilding it at commit `b79c5774` gives the
  same 15 files byte for byte. The writable cube copy `build/dev04_cube/` with the frozen `wave_d_s4_t1a_v2` baseline.
  Both can be deleted with the worktree.

## Reproduce

```sh
.venv/bin/python -I pipeline/isomer_rank/reference.py composites --reference /home/dean/mass-spec/build/isomer_rank/reference \
    --table /home/dean/mass-spec/build/clean/combined.parquet --out build/isomer_rank/reference_energy_merged
.venv/bin/python -I pipeline/results/track1a_energy_merged_refs/measure_before_build.py --composites build/isomer_rank/reference_energy_merged
cp -r /home/dean/mass-spec/build/dev04_cube build/dev04_cube && chmod -R u+w build/dev04_cube
.venv/bin/python -I pipeline/evaluation/judge.py freeze-baseline --cube build/dev04_cube --name wave_d_s4_t1a_v2 --preset wave_d_s4_t1a \
    --hook pipeline.results.track1a_library_v2.t1a_v2_cube_hook:apply_t1a_v2_library
.venv/bin/python -I pipeline/evaluation/judge.py cube --cube build/dev04_cube --tier dev04 --baseline wave_d_s4_t1a_v2 --preset wave_d_s4_t1a \
    --override name=wave_d_s4_t1a_v2_emr --hook pipeline.results.track1a_energy_merged_refs.emr_cube_hook:apply_v2_emr_library \
    --branch exp-w5-energy-merged-refs --track track1 --out-json pipeline/results/track1a_energy_merged_refs/judge_cube_dev04.json
.venv/bin/python -I pipeline/results/track1a_energy_merged_refs/eval_has_ref_twins.py --cube build/dev04_cube
.venv/bin/python -I pipeline/results/track1a_energy_merged_refs/check_timstof_refs.py
```
