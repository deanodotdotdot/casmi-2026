# W9-B Track 2 Idea #41: Formula-Budgeted SAFE-GPT Murcko-Scaffold Decoration & Linker Morphing (0-CU CPU Kill-Test)

- **Verdict:** **DROP** (`0 / 36` = `0.00%` exact IK14 recall on MassSpecGym-unseen `not_generated` natural products; gate required `>= 3 / 36` = `>= 8.3%`).
- **Compute / Safety:** `0.0 CU` GPU, `677.25s` (`11.3 min`) wall-clock on 5 CPU cores (`nice -n 10`, `OMP_NUM_THREADS=1`), `casmi_files_read = 0`, zero leakage (Condition B seeds come strictly from frozen `wave_d_s4_t1a` `noref/ranked.parquet` with ground-truth keys and IK14 strictly deleted).
- **Production footprint:** Zero production files kept in `pipeline/formula_to_isomer/` (pure-PyTorch generator archived inside this results directory as `safe_gpt_gen.py` for reproducibility).

## Provenance

- **Model:** `datamol-io/safe-gpt` @ HF revision `3d5fa0988383e898d5ac5db7cd52bf715bc37061` (`apache-2.0`, 12-layer / 768-dim / 12-head GPT-2, `vocab_size=1880`, 0.0% MassSpecGym / NIST MS/MS training overlap).
- **Verified SHA-256 (`pytorch_model.bin`, 349,389,357 B):** `d243f31837ec16c8d6653b8b18aa6225469fa6cbae6057ccaf93b46af46ca8a8` (see `PROVENANCE.json`).
- **Implementation:** 100% pure-PyTorch + RDKit + pure-Python BPE (`safe_gpt_gen.py`, zero `safe-mol`, `transformers`, `tokenizers`, or `torch_geometric` dependencies).

## Kill-Test Results (`killtest_36_unseen.json`)

Budget: up to `7` seed-conditioned SAFE prompts (`scaffold_decoration`, `linker_morphing`, `superstructure`, `superstructure_generic`) + `1` `unconditional` formula-budgeted prompt per molecule × `24` samples/prompt (`temperature=0.9`, `top_p=0.95`, exact remaining-atom heavy-element logit masking + open-ring & parenthesis discipline).

| Slice | n | Exact IK14 Hits | Recall | Valid Rate | Exact-Formula Rate | Mean Unique Exact / Mol | Mean Best Morgan Tanimoto | Mean 1-Core Time/Mol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MSG-unseen `not_generated` (Primary Gate)** | **36** | **0** | **0.00%** | **27.92%** | **11.71%** | **6.00** | **0.3330** | **65.0s** |
| └─ Unseen Enveda NP | 8 | 0 | 0.00% | 26.50% | 11.00% | 7.00 | 0.5341 | 88.4s |
| └─ Unseen Public NP | 28 | 0 | 0.00% | 28.33% | 11.91% | 5.71 | 0.2756 | 58.3s |
| **All timsTOF `not_generated`** | **22** | **0** | **0.00%** | **31.21%** | **14.00%** | **7.77** | **0.4100** | **64.9s** |
| └─ timsTOF `<=72` heavy (DiffMS-supported) | 21 | 0 | 0.00% | 30.92% | 13.76% | 7.19 | 0.3890 | 62.0s |
| └─ timsTOF MSG-unseen (Enveda) | 8 | 0 | 0.00% | 26.50% | 11.00% | 7.00 | 0.5341 | 88.4s |
| └─ timsTOF MSG-seen (11 Enveda + 3 TIMS Bench) | 14 | 0 | 0.00% | 34.14% | 15.86% | 8.21 | 0.3391 | 51.5s |
| **All 50 evaluated** | **50** | **0** | **0.00%** | **29.58%** | **12.81%** | **6.62** | **0.3347** | **61.2s** |

### Per-Mode Breakdown on `36` Unseen `not_generated`

| Mode | Prompts | Samples | Valid | Valid Rate | Exact Formula | Exact-Formula Rate |
|---|---:|---:|---:|---:|---:|---:|
| `linker_morphing` | 24 | 576 | 301 | 52.26% | 261 | **45.31%** |
| `superstructure` | 156 | 3,744 | 1,102 | 29.43% | 430 | 11.49% |
| `scaffold_decoration` | 64 | 1,536 | 303 | 19.73% | 95 | 6.18% |
| `unconditional` | 36 | 864 | 192 | 22.22% | 12 | 1.39% |
| `superstructure_generic` | 4 | 96 | 5 | 5.21% | 0 | 0.00% |

## Diagnosis: Why It Failed the Exact-IK14 Gate

1. **High Tanimoto (`0.333` unseen / `0.534` unseen Enveda vs DiffMS `0.085`), Zero Exact Hits:** Condition B Top-5 Murcko scaffolds already share substantial core similarity with the unseen targets, and exact formula-budgeted SAFE decoding cleanly preserves those scaffolds (reaching `45.3%` exact-formula validity in `linker_morphing`).
2. **Domain & Conditioning Gap:** Pretrained `datamol-io/safe-gpt` was trained on synthetic/medicinal-chemistry ZINC/ChEMBL fragments without MS/MS conditioning. Across natural products with 19–73 heavy atoms, unconditioned sampling of drug-like sidechains/linkers cannot hit the exact natural-product regio- and sidechain-constitutional isomer (`0/36` unseen, `0/50` overall).

## Proposed `pipeline/docs/graveyard.jsonl` Entry (for integrator)

```json
{"id":"w9b-safegpt-03dec","track":"Track 2","date":"2026-12-03","branch":"exp-w9b-safegpt","hypothesis":"Formula-budgeted SAFE-GPT (Apache-2.0, 0% MSG overlap) Murcko-scaffold decoration & linker morphing rescues >=3/36 unseen not_generated Condition B natural products","result":"DROP at 0-CU CPU kill-test (677s, 5 cores): 0/36 (0.0%) unseen exact IK14 recall (0/8 unseen Enveda, 0/28 unseen Public NP) and 0/22 (0.0%) timsTOF (0/8 unseen, 0/14 seen) across 9,288 samples. Valid 27.9%, exact-formula 11.7% (45.3% in linker_morphing), mean best Tanimoto 0.333 unseen / 0.534 unseen Enveda (vs DiffMS 0.085), but unconditioned ZINC/ChEMBL SAFE fragment priors cannot hit exact natural-product constitutional isomers.","record":"pipeline/results/track2_w9b_safegpt/killtest_36_unseen.json"}
```
