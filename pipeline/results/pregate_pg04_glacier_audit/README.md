# PG-04: GLACIER v2 Fragment-Enumerator Recall vs `root_token` Pooling Collision Audit (0 CU)

Branch `exp-pg04-glacier-enum-vs-pool` (`0` GPU CU, 100% local CPU, `0` CASMI files read, excludes `final_slice_t1.txt` and `external_check`).

## Gate Verdict for `GLACIER v3` (`15–30 CU`)

**Recommendation: `PART2_FRAGMENT_SUBGRAPH_ATTENTION_ALONE` (with `inten_encoder` re-collapse fix)** — do **NOT** spend `GLACIER v3` engineering or GPU budget expanding the deterministic bond-cleavage DAG / `k <= 3` enumerator!

1. **Bond-cleavage enumerator / pruning caps are NOT the bottleneck (`3.1%` pos / `0.2%` neg):**
   - At `5 mDa / 15 ppm` on held-out `dev04` close isomers (`Tanimoto >= 0.5`), `GLACIER v2` places `31.79%` (`[M+H]+`) and `11.51%` (`[M-H]-`) of isomer-specific intensity in the `not_proposed` bucket.
   - Decomposing all `29,368` missed isomer-specific peaks on CPU shows that **`60.62%` (`pos`, `19.27%` abs) and `80.19%` (`neg`, `9.23%` abs)** of that missed intensity has **no valid parent-constrained `M2` subformula** (measurement noise, isotopic/chimeric peaks, or contaminants).
   - Relaxing `GLACIER`'s frozen `200`-slot `fragment_decoder` to exhaustive `k <= 3` atom removal recovers only **`3.09%`** (`pos`) / **`0.20%`** (`neg`) of isomer-specific intensity, and switching to exhaustive `1..3`-bond edge cuts + single-heavy-atom fragments recovers **`0.01%`** (`pos`) / **`0.00%`** (`neg`).
   - The remaining `9.42%` (`pos` eval; `19.17%` on `pos` CHO library) / `2.08%` (`neg` eval) are **multi-bond ring fissions / skeletal rearrangements** unreachable by any `1..3`-bond connected-subgraph cut.
2. **The dominant actionable ceiling (`55.49%` pos / `34.89%` neg) is inside the intensity stage on fragments `GLACIER` ALREADY proposes — driven by `token_mapper` `root_token` collapse AND `inten_encoder` re-collapse:**
   - On `[M+H]+` held-out close isomers (`5 mDa / 15 ppm`), **`55.49%`** of isomer-specific intensity is already proposed by `GLACIER v2` (`26.12%` predicted `< 0.5%` base peak + `29.37%` predicted `>= 0.5%` on **both** isomers), while only `12.72%` is correctly discriminated (`own_only`).
   - Hooking `s3_arm3_v2.pt` (`200` close-isomer pairs, `27,410` different-subgraph same-formula fragment pairs) and `s3_neg_v2.pt` (`199` pairs, `22,218` fragment pairs) reveals a **two-stage representation collapse**:
     1. Whole-molecule `root_token`s of close isomers have median cosine **`0.9968`** (`pos`) / **`0.9962`** (`neg`). Because `token_mapper` builds each fragment query from `[root_token, form_emb, diff_emb, broken]`, distinct subgraphs with the same formula enter `MembershipIntenDecoder` at median cosine **`0.9993`** (`pos`) / **`0.9989`** (`neg`).
     2. `MembershipIntenDecoder` (which already allocates `62–65%` of attention weight to `in_frag` atoms vs `1.6–3.6%` to `root_token`) **partially separates** different subgraphs down to `post_decoder` median cosine **`0.9342`** (`pos`; **`0.8776`** on active peaks) and **`0.8998`** (`neg`; **`0.8089`** on active peaks).
     3. **Then `inten_encoder` (3 layers of unmasked cross-fragment self-attention) re-collapses them back to `hidden` median cosine `0.9886` (`pos`, `0.9598` active) and `0.9832` (`neg`, `0.9373` active)!** Overall, **`91.24%` (`pos`) / `88.25%` (`neg`)** of different-subgraph same-formula fragments finish with `cos(hidden) >= 0.90`, and **`58.62%` (`pos`) / `42.33%` (`neg`)** of active different-subgraph pairs are predicted `>= 0.5%` on **both** isomers.
3. **Negative mode (`[M-H]-`, `s3_neg_v2.pt`) is far stronger than positive mode on close isomers:**
   - On held-out `dev04` close isomers (`382` pair-conditions across `public_natural_products` + `enveda` + `timsbench`), `s3_neg_v2.pt` achieves **`91.23% [89.14%, 93.13%]`** isomer-picking accuracy (matching measured reference `91.67%`), with `53.60%` of isomer-specific intensity discriminated (`own_only`) and simulated isomer cosine `0.4220` matching measured `0.4253`. Positive mode (`s3_arm3_v2.pt`, `825` pair-conditions) is at `59.45% [57.12%, 61.76%]` (measured reference `82.14%`), with `12.72%` `own_only` and simulated isomer cosine `0.8791` vs measured `0.4933`.

---

## 1. Close-Isomer Audit Across Both Polarities (`Tanimoto >= 0.5`)

Reproduced the `intensity_probes` protocol (`Tanimoto >= 0.5`, Morgan `r=2` 2048-bit, same formula and condition, leak-free `library` CHO + held-out `dev04` `evaluation` folds 0–4) for both `[M+H]+` (`s3_arm3_v2.pt`, `5,373` CPU sims) and `[M-H]-` (`s3_neg_v2.pt`, `1,908` CPU sims).

### Isomer Separation (`Tanimoto >= 0.5`)

| Polarity & Population | Close Pairs (Mol Pairs) | Replicate Cos | Measured Isomer Cos | Simulated Isomer Cos | Sim Picks Right [95% CI] | Measured Ref Picks Right |
|---|---:|---:|---:|---:|---:|---:|
| `[M+H]+` Library (CHO) | 626 (402) | 0.8564 | 0.4580 | 0.8614 | `0.6809 [0.6561, 0.7053]` | 0.8699 |
| `[M+H]+` Evaluation (`dev04`) | 825 (820) | 0.9066 | 0.4933 | 0.8791 | `0.5945 [0.5712, 0.6176]` | 0.8214 |
| `[M-H]-` Library (CHO) | 268 (188) | 0.9833 | 0.6260 | 0.8349 | `0.7537 [0.7183, 0.7910]` | 0.8901 |
| `[M-H]-` Evaluation (`dev04`) | 382 (287) | 0.9571 | 0.4253 | 0.4220 | `0.9123 [0.8914, 0.9313]` | 0.9167 |

### Isomer-Specific Peak Breakdown (Intensity-Weighted Share, `Tanimoto >= 0.5`)

| Polarity & Population | Tolerance | `not_proposed` | `under_floor` (`<0.5%`) | `predicted_also_by_isomer` | `predicted_only_by_own` |
|---|---|---:|---:|---:|---:|
| `[M+H]+` Library | `10 mDa / 15 ppm` (parity) | 0.3527 | 0.2572 | 0.1798 | 0.2104 |
| `[M+H]+` Evaluation | `10 mDa / 15 ppm` (parity) | 0.1967 | 0.3460 | 0.3105 | 0.1469 |
| `[M+H]+` Library | `5 mDa / 15 ppm` (strict) | 0.4161 | 0.2029 | 0.1787 | 0.2023 |
| `[M+H]+` Evaluation | `5 mDa / 15 ppm` (strict) | **0.3179** | **0.2612** | **0.2937** | **0.1272** |
| `[M-H]-` Library | `10 mDa / 15 ppm` (parity) | 0.0944 | 0.3195 | 0.1936 | 0.3924 |
| `[M-H]-` Evaluation | `10 mDa / 15 ppm` (parity) | 0.1034 | 0.2499 | 0.1065 | 0.5403 |
| `[M-H]-` Library | `5 mDa / 15 ppm` (strict) | 0.1304 | 0.2950 | 0.1894 | 0.3852 |
| `[M-H]-` Evaluation | `5 mDa / 15 ppm` (strict) | **0.1151** | **0.2431** | **0.1058** | **0.5360** |

---

## 2. CPU Decomposition of the `not_proposed` Bucket (`5 mDa / 15 ppm`, `29,368` Peaks)

Every isomer-specific observed peak missed by `GLACIER v2` (`Tanimoto >= 0.5`, `5 mDa / 15 ppm`) was classified into four mutually exclusive categories:

- **(a) `subformula_impossible`**: No valid parent-constrained `M2` subformula (`[F + carrier ± 0..2 H]`) exists within `max(5 mDa, 15 ppm)`.
- **(b1) `proposer_recall_gap_k1_3`**: Reachable by exhaustive `k <= 3` breakpoint-atom removal (`size >= 2`, `±6 H` + checkpoint neutral losses) — i.e., within `GLACIER`'s own grammar, missed by the frozen `200`-slot `fragment_decoder`.
- **(b2) `grammar_cap_bond_cut_or_depth`**: Not in `k <= 3` atom removal, but reachable by exhaustive `1..3`-bond cuts (`size >= 1`, removing edges rather than atoms, including single-heavy-atom fragments).
- **(c) `missing_rearrangement_or_multibond`**: Valid `M2` subformula exists, not reachable by any `1..3`-bond cut (multi-bond ring fission or skeletal rearrangement).

| Polarity & Population | Missed Peaks (Unique SMILES) | (a) `subformula_impossible` (% of missed / % abs) | (b1) `proposer_recall_gap_k1_3` (% of missed / % abs) | (b2) `grammar_cap_bond_cut_or_depth` (% of missed / % abs) | (c) `missing_rearrangement_or_multibond` (% of missed / % abs) |
|---|---:|---:|---:|---:|---:|
| `[M+H]+` Library | 6,236 (487) | 46.56% / 19.37% | 6.70% / 2.79% | 0.68% / 0.28% | 46.06% / 19.17% |
| `[M+H]+` Evaluation | 15,390 (727) | **60.62% / 19.27%** | **9.72% / 3.09%** | **0.03% / 0.01%** | **29.63% / 9.42%** |
| `[M-H]-` Library | 1,582 (213) | 66.58% / 8.68% | 3.84% / 0.50% | 0.02% / 0.00% | 29.57% / 3.86% |
| `[M-H]-` Evaluation | 6,160 (213) | **80.19% / 9.23%** | **1.73% / 0.20%** | **0.00% / 0.00%** | **18.08% / 2.08%** |

---

## 3. `root_token` / Internal Fragment-Representation Collision Hook (`399` Close-Isomer Pairs)

Hooked `s3_arm3_v2.pt` (`200` close-isomer pairs: `100` eval + `100` library) and `s3_neg_v2.pt` (`199` pairs: `100` eval + `99` library) on CPU, comparing same-formula fragments stratified by exact RDKit canonical subgraph identity (`same_subgraph` vs `different_subgraph`):

| Polarity & Slice | Frag Pairs | `root_token` Med Cos | `token_in` Med Cos | `post_decoder` Med Cos | `hidden` Med Cos | `hidden >= 0.90` | `hidden >= 0.95` | Both `>= 0.5%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[M+H]+` Same Subgraph | 11,011 | 0.9970 | 0.9997 | 0.9849 | 0.9962 | 99.30% | 96.80% | 14.32% |
| `[M+H]+` **Different Subgraph** | 27,410 | **0.9968** | **0.9993** | **0.9342** | **0.9886** | **91.24%** | **81.38%** | 13.33% |
| `[M+H]+` **Different Subgraph (Active `>=0.5%`)** | 6,233 | 0.9964 | 0.9990 | **0.8776** | **0.9598** | **75.42%** | **57.02%** | **58.62%** |
| `[M-H]-` Same Subgraph | 9,292 | 0.9968 | 0.9996 | 0.9726 | 0.9946 | 97.41% | 92.68% | 8.52% |
| `[M-H]-` **Different Subgraph** | 22,218 | **0.9962** | **0.9989** | **0.8998** | **0.9832** | **88.25%** | **74.91%** | 6.69% |
| `[M-H]-` **Different Subgraph (Active `>=0.5%`)** | 3,513 | 0.9952 | 0.9928 | **0.8089** | **0.9373** | **64.99%** | **43.27%** | **42.33%** |

`MembershipIntenDecoder` cross-attention mass (mean across heads & fragments):
- `[M+H]+`: Layer 0 `63.34%` `in_frag` / `35.03%` `complement` / `1.62%` `root_token`; Layer 1 `48.13%` / `48.24%` / `3.63%`; Layer 2 `62.35%` / `34.49%` / `3.16%`.
- `[M-H]-`: Layer 0 `64.20%` `in_frag` / `34.18%` `complement` / `1.62%` `root_token`; Layer 1 `45.03%` / `52.45%` / `2.52%`; Layer 2 `65.14%` / `32.01%` / `2.85%`.

---

## Concrete Design Prescriptions for `GLACIER v3` (`15–30 CU`)

1. **Skip DAG / bond-cleavage enumerator expansion** (max ceiling `<= 3.1%` pos / `<= 0.2%` neg).
2. **Replace whole-molecule `root_token` query initialization in `token_mapper`** with fragment-subgraph pooled atom embeddings (mean/attention pool over `in_frag` + `boundary_in` nodes from `inten_root_module`), eliminating the `0.9993` `token_in` collapse.
3. **Prevent `inten_encoder` re-collapse**: add a residual skip from `post_decoder` (subgraph-conditioned) directly to `output_map`, gate or reduce `inten_encoder` mixing, and train with an explicit **close-isomer (`Tanimoto >= 0.5`) differential peak-presence loss** targeting `[M+H]+` (where `55.49%` of isomer-specific intensity sits in `under_floor` + `both_pred`).

## Artifacts

- [`audit_glacier_enum_vs_pool.py`](audit_glacier_enum_vs_pool.py): Reproducible CPU-only audit script (`pairs`, `simulate`, `audit`, `decompose`, `hook`, `gate`).
- [`glacier_v3_gate.json`](glacier_v3_gate.json): Machine-readable go/no-go gate for `GLACIER v3`.
- [`audit_report.json`](audit_report.json): Full per-polarity, per-population, per-tolerance tables and hook distributions.
- [`summary.json`](summary.json): `experiment_summary/v1` registry record (`verdict: INFRA`).
- [`../../tests/test_pg04_glacier_audit.py`](../../tests/test_pg04_glacier_audit.py): Unit tests for M2 subformula check, graph-cut enumerators, cosine helpers, and artifact invariants.
