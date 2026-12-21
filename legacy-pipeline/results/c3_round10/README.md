# Ten new class-3 experiments, 6–7 November 2026

All ten generator screens completed. The strongest candidate selects the first 20 spectral relatives whose precursor mass difference can be explained by an allowed edit, searching up to depth 1000. Its extra reach also improves the unchanged channel's MRR under both exact and radius hiding. These are adaptive DEV findings, not independent confirmation or Kaggle improvement claims.

The [fixed decisions](DECISIONS.md) precede comparison. [Panel](panel.json): 600 DEV molecules, 200 in each would-be A/B/3 group, seed 20261106. All are evaluated as class 3. The balanced-panel mean differs from the full-DEV population mean. The champion is v20, whose pool-only class-3 reach is zero; the comparison below uses the stronger, unchanged class-3 generator. No final-slice scores or held-out confirmation panels were read.

## Generation results

Counts are molecules whose answer survives the 300-candidate cap, out of the same 600. The delta is the paired number gained minus lost. Uncapped reach, per-group results and descriptive bootstrap intervals are in [readings.json](readings.json); the complete rows are in [per_molecule.csv](per_molecule.csv).

| Experiment | Exact hits | Net change | Radius 0.7 hits | Net change |
|---|---:|---:|---:|---:|
| Unchanged generator | 60 | +0 | 38 | +0 |
| [Precursor-compatible relatives](../../experiments/c3r10-mass-feasible.md) | 77 | +17 | 53 | +15 |
| [Structurally diverse relatives](../../experiments/c3r10-diverse-relatives.md) | 60 | +0 | 39 | +1 |
| [Fragment evidence before the cap](../../experiments/c3r10-fragment-preselection.md) | 60 | +0 | 39 | +1 |
| [Conjugation plus a core edit](../../experiments/c3r10-conjugate-core.md) | 68 | +8 | 43 | +5 |
| [Exchange conjugate groups](../../experiments/c3r10-conjugate-exchange.md) | 66 | +6 | 46 | +8 |
| [Three small edits](../../experiments/c3r10-triple-core.md) | 62 | +2 | 40 | +2 |
| [Relocate terminal substituents](../../experiments/c3r10-positional-isomers.md) | 62 | +2 | 39 | +1 |
| [Internal chain and ring homologation](../../experiments/c3r10-backbone-homologation.md) | 65 | +5 | 40 | +2 |
| [Exchange heteroatoms](../../experiments/c3r10-heteroatom-exchange.md) | 63 | +3 | 39 | +1 |
| [Open or close carbon rings](../../experiments/c3r10-ring-topology.md) | 60 | +0 | 38 | +0 |

The best generator gains 17 exact and 15 radius answers without losing a previously retained answer. Conjugate exchange gains 6/8; conjugation plus a core edit gains 8/5. Pure ring-topology edits add no reached answers. Diversity mainly trades answers; positional enumeration loses some old answers through cap competition. These are separate changes, not a tested combination.

## Frozen-ranking follow-up

The [selection rule and ranking settings](RANKING_DECISION.md) were recorded before this reading. No refitting: the existing channel model and edit priors, threshold 0.02, slots 2/5/10 and four torch threads. The expanded reference set supplies the true evidence of any generating relative beyond rank 100. [ranking.json](ranking.json) and [per-molecule scores](ranking_per_molecule.csv) contain the evidence.

| Condition | Group | Baseline MRR | Candidate MRR | Paired difference [95% interval] |
|---|---|---:|---:|---|
| exact | all | 0.0385 | 0.0472 | +0.0087 [+0.0040, +0.0143] |
| exact | would-be A | 0.0845 | 0.0985 | +0.0140 [+0.0045, +0.0255] |
| exact | would-be B | 0.0235 | 0.0330 | +0.0095 [+0.0005, +0.0210] |
| exact | would-be 3 | 0.0075 | 0.0100 | +0.0025 [+0.0000, +0.0075] |
| r0.7 | all | 0.0213 | 0.0272 | +0.0058 [+0.0017, +0.0108] |
| r0.7 | would-be A | 0.0555 | 0.0640 | +0.0085 [+0.0010, +0.0185] |
| r0.7 | would-be B | 0.0085 | 0.0150 | +0.0065 [-0.0010, +0.0165] |
| r0.7 | would-be 3 | 0.0000 | 0.0025 | +0.0025 [+0.0000, +0.0075] |

Inference is computed for both arms on the 130 molecule-conditions where either arm reaches an answer. The remaining 1,070 have MRR exactly zero because the answer is absent from both candidate sets; all 600 remain in each denominator. This cannot measure insertion frequency or class-1/2 costs. Exact pool windows for every ranked molecule contain at least 107 keys, supporting the slot calculation. Radius scoring uses the existing radius reader, not a new complete pool-serving implementation.

The hard would-be-3 proxy improves by only one scored answer under each condition. Its intervals include zero. The strongest conclusion is an improved analogue-generation budget, not a solution to novel chemistry. The ten-arm selection makes the follow-up adaptive; the intervals are descriptive, unadjusted for selection/multiplicity. No board gain is projected, and differences below the repository's 0.03 public-board floor would not distinguish methods.

## Novelty distributions for every reported set

nn_lib is the maximum Morgan Tanimoto to the library left visible by that condition. All arms share these sets. Radius retrieval post-filters the depth-1000 spectral list and therefore inherits the finite-prefilter limitation described in the [panel receipt](panel.json).

| Condition | Group | n | Median nn_lib | [0,.3) | [.3,.5) | [.5,.7) | [.7,.85) | [.85,1] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exact | all | 600 | 0.6296 | 0.83% | 16.83% | 52.33% | 23.33% | 6.67% |
| exact | would-be A | 200 | 0.6446 | 2.00% | 19.00% | 39.00% | 28.00% | 12.00% |
| exact | would-be B | 200 | 0.6481 | 0.50% | 22.50% | 43.50% | 27.50% | 6.00% |
| exact | would-be 3 | 200 | 0.6203 | 0.00% | 9.00% | 74.50% | 14.50% | 2.00% |
| r0.7 | all | 600 | 0.6119 | 1.00% | 18.50% | 80.50% | 0.00% | 0.00% |
| r0.7 | would-be A | 200 | 0.6082 | 2.50% | 20.50% | 77.00% | 0.00% | 0.00% |
| r0.7 | would-be B | 200 | 0.6053 | 0.50% | 26.00% | 73.50% | 0.00% | 0.00% |
| r0.7 | would-be 3 | 200 | 0.6154 | 0.00% | 9.00% | 91.00% | 0.00% | 0.00% |

## Validation and provenance

The baseline reproduces the historical radius reader's candidate counts and MRR on all 1,200 paired molecule-conditions. One molecule's reach label differs under both conditions because this screen uses the exact canonical-tautomer judge instead of the old raw-InChIKey proxy; its MRR is unchanged. See [validation.json](validation.json).

An input audit caught one non-serving fallback reference before interpreting results. The initial completed screen is preserved under [input_v0/](input_v0/); [INPUT_CORRECTION.md](INPUT_CORRECTION.md) records the correction. The official result is the corrected screen. No completed evidence was overwritten.

Targeted validation: 36 passed, 1 skipped. Full available suite: 982 passed, 26 skipped; two collection errors arise from the raw MoNA archives absent in this checkout, using POLICY.md's `--continue-on-collection-errors` exception. Logs remain under `build/c3_round10/logs/`. No serving variant was registered, no Kaggle submission was made, and the champion was not changed.

Code: `rankers/class3_round10/{generators,run,rank,report}.py`. Input hashes and the frozen IDs are in [panel.json](panel.json); screen source hashes and timing are in [run.json](run.json), and channel/model/probability pins are in [ranking.json](ranking.json). Derived candidates and probability tables are in this checkout's `build/c3_round10/`; common inputs were read from `/home/dean/mass-spec`. Commands use that checkout's `.venv/bin/python`, `-I`, and `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`.

## Next decision

Keep precursor-compatible retrieval as the leading development candidate. Next establish class-1/2 insertion costs and serving parity on a fixed larger DEV comparison. Conjugate exchange is the next chemical mechanism worth ranking, especially on the hard proxy. Do not combine the positive screens without measuring the combination: their added candidates compete for the same cap and output slots.
