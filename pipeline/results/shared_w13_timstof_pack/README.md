# W13-A3: Unified Leak-Free `timsTOF` Training Pack (`exp-w13a-unified-timstof-pack`)

- **Track:** Shared Track 3 / Path A Infrastructure (`W13-A3`, consumed by `W13-C1` and `W13-C2`)
- **Branch:** `exp-w13a-unified-timstof-pack`
- **Verdict:** **`INFRA`** (Built, verified, `0` GPU CU, `0` CASMI reads, `0` banned leaks; awaiting fresh read-only reviewer `PASS` before coordinator installs read-only to `/home/dean/mass-spec/build/w13_unified_timstof_pack/`)
- **Build script:** [`build_unified_timstof_pack.py`](build_unified_timstof_pack.py)
- **Full manifest & SHA-256 record:** [`manifest.json`](manifest.json)
- **Tests:** [`pipeline/tests/test_w13a_unified_timstof_pack.py`](../../tests/test_w13a_unified_timstof_pack.py)

---

## 1. Trainer Contract (`manifest.json["trainer_contract"]`)

Downstream trainers (`W13-C1` Subformula-Transformer + 4096b FP Head; `W13-C2` Full-Horizon `B = 512` `FLARE v3_proper`) MUST honor:

- **`use_instrument_token = False`** (prevents `timsTOF` token from becoming an Enamine scaffold prior on `enveda-180`).
- **`strip_stereo = False`** (preserves `@`, `@@`, `/`, `\` stereo tokens across `394,779` (`23.15%`) stereo-bearing SMILES, keeping the `-0.2σ` PubChem stereo-decoy suppression).
- **Recommended batch size & sampling:** `B = 512`, sampling **`~25–30%` `is_e180 == True`** per batch alongside real NP/GNPS/MetaSci/IIMN and native `GLACIER v2` Pos+Neg COCONUT simulations.
- **Zero RDKit FP work in GPU loop:** Precomputed `morgan4096_packed.npy` (`(N, 512) uint8`, `radius=2, fpSize=4096, includeChirality=False, bitorder="big"`) and `maccs166_packed.npy` (`(N, 21) uint8`, 1-indexed RDKit MACCS keys `1..166`, `bitorder="big"`) align 1-to-1 with `molecules.parquet` `mol_idx = 0..N-1`.

---

## 2. Anti-Leakage Proof (`casmi_files_read = 0`)

- **Superset ban list (`collect_banned_keys()`):** `15,330` unique keys (`579` `final_slice_t1.txt`, `5,806` `exclude_keys.txt` [which already holds CASMI 2022/2017], `683` `exclude_alias_keys.txt`, `12,007` `dev04` evaluation truth keys; `casmi_files_read == 0`).
- **Dual-stage enforcement:** Filtered on stored `inchikey14` / `molecule_key` at ingest (`386,897` `combined` + `440` `metasci` + `11,594` `formula_to_isomer/index` rows skipped) AND re-checked via RDKit `MolToInchiKey(mol)[:14]` / `structures.competition_key(smiles)` in the worker pool (`4` additional tautomer/alias banned molecules caught & dropped).
- **Final verified overlap:** **`0` full-key overlap** and **`0` `IK14` overlap** across 100% of `molecules.parquet`, `real_spectra.parquet`, `sim_spectra.parquet`, and `formula_hard_negatives.parquet` (asserted at build time and independently in `test_w13a_unified_timstof_pack.py`).

---

## 3. Pack Components & SHA-256 Manifest

Built in `/home/dean/mass-spec-exp-w13a-unified-timstof-pack/build/w13_unified_timstof_pack/` (total **`2,140,934,495` bytes / `2,041.75 MiB` / `1.994 GiB`**, build time `1,861.97 s` on 7 cores under `nice -n 10` with `OMP_NUM_THREADS=1`):

| File | Rows / Shape | Size (MiB) | SHA-256 | Notes |
|---|---:|---:|---|---|
| `real_spectra.parquet` | `1,505,789` (`255,256` mols) | `471.87` | `f05252b30aad29351754763f387856101d139c1402e4e8d72c6861b804117fd3` | 10 test adducts (`+`: `1,089,789`, `-`: `416,000`, CHO: `133,125`); `enveda-180`: `818,358`, other real: `686,589`, MetaSci timsTOF: `406`, TIMS-Bench IIMN: `436`; `0` empty/NaN |
| `sim_spectra.parquet` | `1,039,012` (`420,305` mols) | `611.31` | `de27897d0ef7b4e85842614bf593b8e4648c159ee6fdb9cc3fa4edbe54124a06` | Exact same Arrow schema (`SPECTRA_SCHEMA`); `glacier_v2_coconut`: `839,012` Pos+Neg (`[M+H]+`/`[M-H]-` stepped), `glacier_v2_cho50k`: `200,000` (`[M+H]+`/`[M-H]-`/`[M+CH2O2-H]-`, 20/40/60 eV); CHO: `537,372` |
| `molecules.parquet` | `1,705,248` (`675,414` train + `1,029,834` hard-neg) | `69.00` | `4605b948161f397bc5c53dc473adcb6dad6f16ee79412d970f1246fa95f62073` | Contiguous `mol_idx = 0..N-1`; `774,145` CHO; `443,419` `in_coconut`; **`394,779` (`23.15%`) stereo-bearing SMILES** (`strip_stereo = False`) |
| `morgan4096_packed.npy` | `(1705248, 512) uint8` | `832.64` | `ba31d57a79087d8b6323942d7650cb1587ef06d05270689af9ca17b9cbe6c6ba` | Packed 4096-bit Morgan (`r=2`, chirality off, `bitorder="big"`) |
| `maccs166_packed.npy` | `(1705248, 21) uint8` | `34.15` | `8bc9df2df8d912378e9fa0ec1eef850451d6323cf6a5a5e145265647d972cfb8` | Packed 166-bit RDKit MACCS (`bits 1..166`, `bitorder="big"`) |
| `formula_hard_negatives.parquet` | `1,358,759` (`104,848` formulas) | `18.23` | `dbc32158f575f049943fda497c1fc5cb4b5c43a68d64bfb507236e5ae5d7547b` | `cap_cho=128`, `cap_other=8`; **`714,185` CHO (`52.56% >= 50%`)** + `644,574` non-CHO; priority bio/COCONUT + random PubChem stereo decoys |
| `formula_hard_negatives_csr.npz` | `104,848` formulas (`13,267` CHO) | `4.55` | `99cc68e28c00a041eca34625a365960cd38a80f78ef9c34439f4e370b485acc6` | Zero-overhead CSR (`formula_keys`, `indptr`, `mol_indices`, `is_cho`) for `B=512` `InfoNCE` sampling |

---

## 4. Verification

- `pytest -v pipeline/tests/test_w13a_unified_timstof_pack.py pipeline/tests/test_repo_invariants.py`: **17 passed, 0 failed** (verified 100% zero-leakage across all 4 tables, 1,000-mol RDKit IK14 + Morgan-4096 + MACCS-166 bit-exact recomputation, schema parity, stereo preservation, `>= 50%` CHO hard negatives, and CSR index integrity).
- `summary_registry.py validate`: **OK**.
- `scripts/run_tests.sh fast`: **PASS**.
