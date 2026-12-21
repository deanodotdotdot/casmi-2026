# Wave 11 Phase-0 0-CU Kill-Tests & Feasibility Audits (W10-F: Ideas #60, #61, #63, #66)

- **Branch:** `exp-w10f-wave11-audits`
- **Compute spent:** **0.0 GPU CU** (CPU-only, `SWARM_MAX_CORES=4`, `nice -n 10`, `OMP_NUM_THREADS=1`)
- **Leakage guard:** Strictly leak-free (`collect_banned_keys()` = 15,330 banned keys incl. `final_slice_t1.txt` + `exclude_keys.txt` + `exclude_alias_keys.txt` + `dev04` truth keys; **0 CASMI files read**). For Idea #60, also excluded 39 additional Piper spectra within 10 ppm & cosine >= 0.85 of `dev04` or `data/competition/test.parquet`.

## Summary Table

| Idea | Title | Kill Gate | Observed Yield / Metric | Verdict | Record |
|---|---|---|---|---|---|
| **#60** | LC-RT + IIMN/khipu Multi-Adduct Pseudo-Labelling on Real Bruker timsTOF Extracts | `>= 400` leak-free unique CHO/NP structures **AND** `>= 1,500` real timsTOF multi-adduct spectra at `+7.03 Da` decoy FDR `<= 2%` | **0** locked Piper spectra at `entropy >= 0.88` (0 at `>= 0.85`; even at `>= 0.75`: 42 CHO/NP keys, 54 propagated / 94 paired spectra, 0.0% decoy FDR) | **KILL** | [`audit_idea60_iimn.json`](audit_idea60_iimn.json) |
| **#61** | Empirical `[20, 40, 60]` eV Stepped-Ramp Merge Weights + GLACIER v2 CHO Warm-Start | 0-CU `dev04` GLACIER v2 MRR lift vs equal & shipped `ENVEDA_MERGE_WEIGHTS` + leak-free CHO stepped/isomer pair inventory | Fitted **`(0.64, 0.24, 0.12)`** lifts `dev04` affected GLACIER v2 MRR to **0.16388** (**+0.00417** vs equal `0.15971`, **+0.00642** vs shipped `0.15746`); **2,876** leak-free CHO stepped/multi-CE keys with same-formula isomers (**5,088** pairs; **28,887** total CHO pairs) | **PASS** | [`audit_idea61_stepped.json`](audit_idea61_stepped.json) |
| **#63** | Leak-Free CHO MS2->MS3 Trees in MassSpecGymMSn / MSnLib v8 (Zenodo 21105617) | `>= 3,000` leak-free CHO MS2->MS3 trees | **1,416** leak-free CHO MS2->MS3 trees (**1,096** unique IK14s) in `MassSpecGymMSn`; upper-bounded at **2,360** leak-free CHO unique keys across all 9 MSnLib v8 libraries (`pluskal_ms2`) | **KILL** | [`audit_idea63_msn.json`](audit_idea63_msn.json) |
| **#66** | MULTIPLEX-SYNTHESIS-LIBRARY Partition 1 0-Isomer Yield + VF-NPL Multi-Adduct Audit | `>= 15,000` clean 0-isomer spectra **AND** `>= 3,000` Na/NH4 spectra | **15,711** clean leak-free 0-isomer spectra (**4,216** unique IK14s, **3,889 = 92.2% novel** vs `combined.parquet`) and **4,537** Na/NH4 spectra (`[M+NH4]+`: 3,734, `[M+Na]+`: 803; +41 `[M+K]+`, +2,625 water-loss) | **PASS** | [`audit_idea66_multiplex.json`](audit_idea66_multiplex.json) |

---

## Detailed Findings

### 1. Idea #60 — LC-RT + IIMN/khipu Multi-Adduct Pseudo-Labelling (`KILL`)

- **Piper dataset (`build/track3_timstof_ssl_piper/spectra.parquet`):** Preserves `rt_s` (0.81–1139.88 s), `im` (1/K0), `run` (20 runs), `precursor_id`, `precursor_mz`, `polarity` (100% positive `+`), `collision_energy_ev` (20 eV), `mz`, `intensity`. Of 228,167 `kept & ~excluded_overlap` spectra, 39 additional spectra overlapped `dev04`/`test.parquet` (10 ppm & cos >= 0.85) and were removed, leaving **228,128 clean Piper spectra**.
- **Anchor lock vs 79,826 leak-free non-e180 reference keys (94,135 before ban; 479,686 positive known-adduct spectra):**
  - At the specified `entropy >= 0.88`, `>= 6 matched peaks`, `<= 5 ppm` gate: **0 locked spectra**.
  - Sensitivity sweep (same `>= 6 peaks`, `<= 5 ppm`, `|ΔRT| <= 1.5 s`, `+7.03 Da` decoy control):
    - `entropy >= 0.85`: **0 locked spectra**
    - `entropy >= 0.80`: **22 locked spectra** (8 CHO/NP keys) -> **6 propagated** (5 Na, 1 K; 10 incl. paired anchors; 3 keys; **0 decoy hits**, 0.0% FDR)
    - `entropy >= 0.75`: **238 locked spectra** (46 keys, 42 CHO/NP) -> **54 propagated** (43 Na, 8 K, 1 `[M-H2O+H]+`, 2 `[M-2H2O+H]+`; 94 incl. paired anchors; 15 keys; **0 decoy hits**, 0.0% FDR).
- **TIMS-Bench (Zenodo 20816379, CC-BY-4.0) & W9-G MetaSci:**
  - HTTP Range-read of the ZIP64 central directory of `data_clean_2026-06-23.zip` (9.12 GB, 368 members) confirms **27 non-NIST study MGFs totaling 910.44 MB** (`mzmine/*_iimn_fbmn.mgf` and `metaboscape/*.gnps.mgf`, with `all_sorted_library_spectra.parquet` excluded).
  - W9-G MetaSci (`metasci_clean.parquet`) adds **406 leak-free gold Bruker timsTOF Pro 2 spectra** (265 unique keys, 110 CHO; 295 `[M+H]+`, 82 `[M-H]-`, 14 `[M+NH4]+`, 12 `[M+Na]+`, 3 `[M-H2O+H]+`).
- **Conclusion:** While the LC-RT + IIMN propagation math achieves 0.0% decoy FDR, cross-instrument/20 eV anchor-lock yield on Piper extracts is >15× below the kill gate even at relaxed `entropy >= 0.75`. **KILL before GPU.**

### 2. Idea #61 — Empirical `[20, 40, 60]` eV Stepped-Ramp Merge Weights + GLACIER v2 CHO Warm-Start (`PASS`)

- **Important codebase discovery:** `pipeline/isomer_rank/simulated.py` **already ships** `ENVEDA_MERGE_WEIGHTS = ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162))` under `merge_mode="bpi"`.
- **Part A — Simplex fit on 176,547 leak-free `enveda-180` `(20, 40, 60, stepped[20,40,60])` quadruples (3,000 stratified sample):**
  - `equal` `(0.333, 0.333, 0.333)`: entropy `0.91958`, cosine `0.94350`, hybrid `0.93154`
  - Shipped `ENVEDA_MERGE_WEIGHTS` `(0.507, 0.331, 0.162)`: entropy `0.93801`, cosine `0.96757`, hybrid `0.95279` (`+0.02125` vs equal)
  - Empirical optimum **`(0.64, 0.24, 0.12)`**: entropy `0.93998`, cosine `0.97252`, hybrid **`0.95625`** (`+0.02471` vs equal, `+0.00346` vs shipped)
- **Part B — 0-CU Standalone GLACIER v2 MRR on affected `dev04` null-CE / stepped-`[20,40,60]` queries (`n = 68` molecules with full `e20/e40/e60` store coverage: 14 `public_natural_products`, 54 `gnps_timstof_stress`):**
  - `equal` `(0.333, 0.333, 0.333)`: MRR `0.15971` (`public_np 0.23520`, `gnps_stress 0.14013`)
  - Shipped `(0.507, 0.331, 0.162)`: MRR `0.15746` (`public_np 0.24711`, `gnps_stress 0.13422`)
  - Empirical **`(0.64, 0.24, 0.12)`**: MRR **`0.16388`** (**`+0.00417`** vs equal, **`+0.00642`** vs shipped; `public_np 0.28452` with top-1 `0.2143` vs `0.1429`)
- **Part C — Leak-Free CHO Stepped-Energy & Same-Formula Isomer Pair Inventory (`combined.parquet`):**
  - `all_combined`: **11,681** leak-free CHO keys (137,357 spectra), **2,696** CHO keys with real stepped spectra (9,205 spectra), **4,085** CHO multi-CE keys, **2,876** CHO stepped/multi-CE keys with same-formula isomers (**5,088** isomer pairs), and **28,887** total CHO same-formula isomer pairs across 9,618 CHO keys.
  - Per-library caveat: `boku_flavonoids` (6,315 spectra) and `VF-NPL` (2,600 spectra) have **0 leak-free spectra** (100% overlap banned/`dev04` keys); `enveda-180` has only 7 leak-free CHO keys; `multims2` has 87 leak-free CHO keys (83 multi-CE at 20/40/60 eV, 20 isomer pairs).
- **Conclusion:** **PASS** — both the 0-CU merge weight update `(0.64, 0.24, 0.12)` and the 3k-step GLACIER v2 CHO stepped-energy + isomer-pair warm-start (`2,876` keys / `5,088` pairs) are feasible and backed by live data.

### 3. Idea #63 — Leak-Free CHO MS2->MS3 Trees (`KILL`)

- **HF `Jozefov/MassSpecGymMSn` (`20241211_msn_library_pos_all_lib_MSn.mgf`, 440.96 MB, stream-parsed over HTTPS):**
  - 183,365 spectra (`MS2=16,476`, `MS3=71,983`, `MS4=80,394`, `MS5=14,512`) across 16,488 trees (13,697 unique IK14s).
  - Leak-free MS2->MS3 trees (all formulas): **11,355** (8,448 unique IK14s).
  - **Leak-free CHO MS2->MS3 trees: 1,416** (**1,096 unique IK14s**; 6,367 MS3 spectra) — fails the `>= 3,000` kill gate.
  - Note: HF `cardData` has no explicit license field (derived from MSnLib, CC-BY-4.0).
- **Zenodo 21105617 (MSnLib v8, CC-BY-4.0, 18 `*_msn.mgf` files = 6.78 GB) upper bound:**
  - Local `pluskal_ms2` (all 9 MSnLib v8 libraries in `combined.parquet`) contains **2,360 leak-free CHO unique keys** (1,781 pos, 1,100 neg) — even assuming 100% MS3 tree coverage, MSnLib v8 still falls strictly below the `3,000` CHO tree gate.
- **HF `roman-bushuiev/MassSpecGym` v1.5 `data/auxiliary` (MIT):** Verified MIT license; hosts `MassSpecGym_fragmentation_trees.zip` (887 MB) and `MassSpecGym_classyfire_all.tsv` (23 MB).
- **Conclusion:** **KILL before GPU** (< 3,000 leak-free CHO MS2->MS3 trees in both MassSpecGymMSn and full MSnLib v8).

### 4. Idea #66 — MULTIPLEX-SYNTHESIS-LIBRARY Partition 1 0-Isomer + VF-NPL (`PASS`)

- **Provenance:** Local `/home/dean/mass-spec/data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1.mgf` (182,912,996 bytes, SHA-256 `e0ac483edfe90c256bb83312bdb0b165bee570eee8105134681fce4ecbb97f9c`, CC0-1.0 by GNPS default). Partitions 2–4 (355 MB additional) are also already on disk. (Note: Zenodo 14775114 is the smaller 3.05 MB CC-BY-4.0 `GNPS-MASSQL-BILE-ACID-ISOMER-MGF.mgf`.)
- **Partition 1 yield (84,792 total entries, LC-ESI-Orbitrap, Positive):**
  - Raw `(known isomers: 0)` entries (all `>= 3` peaks, 0 missing structure): **24,388**
  - Excluded by leak-free ban list: **8,677**
  - **Clean leak-free 0-isomer spectra: 15,711** (gate `>= 15,000` -> **PASS**)
  - Unique IK14s: **4,216** (**3,889 = 92.2% novel** vs `combined.parquet`; 885 CHO IK14s / 2,408 CHO spectra)
  - Adduct breakdown (clean 0-isomer): `[M+H]+` **8,508**, `[M+NH4]+` **3,734**, `[M-H2O+H]+` **2,079**, `[M+Na]+` **803**, `[M-2H2O+H]+` **546**, `[M+K]+` **41**.
  - **Na/NH4 total: 4,537** (gate `>= 3,000` -> **PASS**); Na/K/NH4: **4,578**; water-loss: **2,625**.
- **VF-NPL audit in `combined.parquet`:** 2,600 total spectra (`VF-NPL-QE`: 1,745, `VF-NPL-QTOF`: 855), **0 leak-free** (100% banned/`dev04`-overlapping).
- **Conclusion:** **PASS** — Partition 1 alone clears both gates with 92.2% structural novelty and strong `[M+NH4]+` / `[M+Na]+` / water-loss coverage (with Partitions 2–4 already available on disk for scaling).

## Reproducibility

```bash
SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea60_iimn.py
SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea61_stepped.py
SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea63_msn.py
SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea66_multiplex.py
```
