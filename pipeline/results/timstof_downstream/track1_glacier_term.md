# Track 1: Fine-Tuned timsTOF GLACIER in the Ranking Stage (Use 2)

## Verdict: Do not ship as a drop-in replacement

Replacing the published release simulator (`glacier_msg.ckpt`, `QTOF`, fixed `35 eV`) with either Stage 2 timsTOF checkpoint (`s2_arm2` or `s2_arm3`, fixed `35 eV`) does **not** improve the ranking stage on unseen development molecules (folds 0–4) or on CASMI 2022 transfer, holding the shipped 21 November 2026 default weights fixed (`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, public board 0.425, `c = 17.767`).

Pooled across the 3,402 unseen development molecules (library off):
- **`t1_s2_arm2_timstof`**: `-0.0024` MRR@25 (`[-0.0080, +0.0033]`, `0.6367 -> 0.6343`).
- **`t1_s2_arm3_timstof`**: `-0.0030` MRR@25 (`[-0.0086, +0.0027]`, `0.6367 -> 0.6337`).

On the external check (`CASMI 2022 transfer`, read once after locking the variants), the key board-proxy stratum (`never seen, no reference spectrum left, annotated answer`, `n = 172`) drops by `-0.023` to `-0.039` across all four configurations (`s2_arm2`/`s2_arm3` × `timsTOF`/`Orbitrap`).

**Root cause:** Both Stage 2 checkpoints were fine-tuned exclusively on positive-mode `[M+H]+` timsTOF spectra. In `pipeline/isomer_rank/simulated.py`, negative-ion queries (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`) are compared against the `[M+H]+` simulation shifted by `-2` protons (`-2.0146 Da`). Specializing the simulator to `[M+H]+` fragmentation improves positive-only queries (`+0.0276` on Enveda positive-only, `n = 71`; `+0.0020` on Public natural products unseen positive-only, `n = 215`), but collapses the `-2`-proton negative-ion proxy (`-0.1046` on Enveda negative-only, `n = 18`; `-0.0396` on Public natural products unseen negative-only, `n = 195`). A second-order effect on Enveda `[M+H]+` queries is fixed-`35 eV` energy mismatch against `60–80 eV` single-energy spectra.

---

## Experimental Setup

- **Baseline (`baseline_0425`):** Shipped 21 November 2026 default (`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`; `sim67 + sim50 + final30B` mean cosine, water fragment rule, release `glacier_msg.ckpt` at `[M+H]+`, `35 eV`, `QTOF`, `c = 17.767`). All weights held fixed.
- **Checkpoints evaluated:**
  - `s2_arm2` (`best.pt`, `54.30 MB`, SHA-256 `419afe329f13...`, single shared encoder; baseline CPU inference speed).
  - `s2_arm3` (`best.pt`, `70.35 MB`, SHA-256 `d44fe07e54ff...`, dual encoder).
- **Simulation stores (`simulations/v1`):** Precomputed on Google Colab GPUs for all shortlisted candidate SMILES across all six evaluation datasets (`940,049` unique structures at `timsTOF` `35 eV` + `263,552` at `Orbitrap` `35 eV` per checkpoint, `2,407,202` simulations total), with delta shortlist structures simulated locally and appended to worktree caches under `build/timstof_downstream/track1/cache/`.
- **Instrument routing tested:**
  - `timsTOF`: simulate every dataset with `instrument="timsTOF"`.
  - `auto`: `timsTOF` on timsTOF datasets (`Enveda natural products`, `TIMS Bench plant standards`, `GNPS timsTOF stress`) and `Orbitrap` on `Public natural products`, `CASMI 2022 transfer`, and `CASMI 2017`.
- **Metric:** Paired MRR@25 of the first accepted answer (3-spectrum view), 95% bootstrap intervals (10,000 resamples), across `nolib` (library off), `twins` (query's own library twins hidden), and `noref` (all reference spectra of the molecule hidden).

---

## Development Datasets (Folds 0–4)

### Library off (`nolib`)

| Dataset | Group | n | Baseline | `s2_arm2` (`timsTOF`) | `s2_arm3` (`timsTOF`) | `s2_arm2` (`Orbitrap`) | `s2_arm3` (`Orbitrap`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | every molecule (unseen) | 171 | 0.8420 | `-0.0142` `[-0.0417, +0.0132]` | `-0.0202` `[-0.0470, +0.0065]` | — | — |
| TIMS Bench plant standards | every molecule (unseen) | 17 | 0.9020 | `+0.0000` `[+0.0000, +0.0000]` | `-0.0294` `[-0.0882, +0.0000]` | — | — |
| Public natural products | every molecule | 3,332 | 0.7306 | `-0.0008` `[-0.0069, +0.0052]` | `+0.0018` `[-0.0042, +0.0079]` | `-0.0085` `[-0.0151, -0.0018]` | `-0.0102` `[-0.0168, -0.0035]` |
| Public natural products | the ranker never saw | 867 | 0.6436 | `-0.0115` `[-0.0225, -0.0006]` | `-0.0067` `[-0.0176, +0.0041]` | `-0.0138` `[-0.0261, -0.0015]` | `-0.0168` `[-0.0291, -0.0041]` |
| GNPS timsTOF stress | every molecule | 8,033 | 0.7506 | `+0.0004` `[-0.0027, +0.0034]` | `+0.0019` `[-0.0013, +0.0049]` | — | — |
| GNPS timsTOF stress | the ranker never saw | 2,347 | 0.6173 | `+0.0018` `[-0.0050, +0.0087]` | `-0.0001` `[-0.0069, +0.0067]` | — | — |
| **Development pooled** | **every molecule** | **11,553** | **0.7464** | **`-0.0002` `[-0.0029, +0.0025]`** | **`+0.0015` `[-0.0013, +0.0043]`** | — | — |
| **Development pooled** | **the ranker never saw** | **3,402** | **0.6367** | **`-0.0024` `[-0.0080, +0.0033]`** | **`-0.0030` `[-0.0086, +0.0027]`** | — | — |

### Twins hidden (`twins`) and all references hidden (`noref`) on unseen development molecules

| Dataset | n | Condition | Baseline | `s2_arm2` (`timsTOF`) | `s2_arm3` (`timsTOF`) |
|---|---:|---|---:|---:|---:|
| Enveda natural products | 171 | `twins` | 0.8646 | `-0.0033` `[-0.0126, +0.0058]` | `-0.0048` `[-0.0163, +0.0059]` |
| Enveda natural products | 171 | `noref` | 0.7181 | `+0.0007` `[-0.0202, +0.0220]` (`#1: 96->99`) | `-0.0066` `[-0.0263, +0.0130]` (`#1: 96->94`) |
| Public natural products (unseen) | 867 | `twins` | 0.6936 | `-0.0094` `[-0.0166, -0.0022]` | `-0.0075` `[-0.0146, -0.0003]` |
| Public natural products (unseen) | 867 | `noref` | 0.5646 | `-0.0105` `[-0.0191, -0.0016]` | `-0.0069` `[-0.0159, +0.0021]` |
| GNPS timsTOF stress (unseen) | 2,347 | `twins` | 0.6230 | `+0.0014` `[-0.0032, +0.0060]` | `+0.0020` `[-0.0027, +0.0066]` |
| GNPS timsTOF stress (unseen) | 2,347 | `noref` | 0.5720 | `-0.0002` `[-0.0059, +0.0054]` | `-0.0006` `[-0.0064, +0.0050]` |
| **Development pooled (unseen)** | **3,402** | **`twins`** | **0.6548** | **`-0.0016` `[-0.0052, +0.0021]`** | **`-0.0008` `[-0.0045, +0.0030]`** |
| **Development pooled (unseen)** | **3,402** | **`noref`** | **0.5786** | **`-0.0028` `[-0.0073, +0.0018]`** | **`-0.0027` `[-0.0073, +0.0019]`** |

Full JSON records:
- `track1_s2_arm2_dev.json`
- `track1_s2_arm3_dev.json`
- `track1_s2_arm2_auto_dev.json`
- `track1_s2_arm3_auto_dev.json`

---

## Root-Cause Diagnosis on Folds 0–4

### 1. Negative-ion `-2`-proton shift failure (dominant effect)

Stratifying unseen molecules by whether their query spectra include negative-ion adducts (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`) exposes a sharp polarity split (`nolib` MRR@25):

| Dataset (unseen) | Query polarity | n | Baseline | `s2_arm2` (`timsTOF`) | `s2_arm3` (`timsTOF`) |
|---|---|---:|---:|---:|---:|
| Enveda natural products | Positive-only | 71 | 0.8646 | **`+0.0276`** (`0.8922`) | **`+0.0086`** (`0.8732`) |
| Enveda natural products | Both positive & negative | 82 | 0.8304 | `-0.0306` (`0.7998`) | `-0.0373` (`0.7931`) |
| Enveda natural products | Negative-only | 18 | 0.8056 | **`-0.1046`** (`0.7009`) | **`-0.0556`** (`0.7500`) |
| Public natural products | Positive-only | 215 | 0.6776 | **`+0.0020`** (`0.6797`) | **`+0.0020`** (`0.6796`) |
| Public natural products | Both positive & negative | 442 | 0.6685 | `-0.0061` (`0.6624`) | `-0.0043` (`0.6642`) |
| Public natural products | Negative-only | 195 | 0.5712 | **`-0.0396`** (`0.5316`) | **`-0.0223`** (`0.5489`) |

On Enveda negative-only molecules (`n = 31` with `[M-H]-` or `[M+CH2O2-H]-` and no `[M+H]+`), solo GLACIER top-1 win rate drops from `9.7%` (`glacier_msg.ckpt`) to `0.0%` (`s2_arm2` and `s2_arm3`). A score-level counterfactual on all 171 Enveda molecules that uses `s2_arm2` only on positive-family spectra and keeps `glacier_msg.ckpt` on negative-family spectra reverses the Enveda result from `0.8278` (`-0.0142`) to **`0.8437` (`+0.0017`)** (and reduces `s2_arm3`'s drop from `-0.0202` to `-0.0125`).

### 2. Fixed `35 eV` energy mismatch on high-energy timsTOF spectra

On Enveda `[M+H]+` queries (`n = 216` spectra), `s2_arm3` simulated at fixed `35 eV` beats `glacier_msg.ckpt` on `20 eV` (`+0.0375`), `35 eV` (`+0.0199`), and `20/40/60 eV` merged (`+0.0114`), but drops sharply at `60 eV` (`-0.0924`) and `80 eV` (`-0.1130`). Because the fine-tuned timsTOF model learned sharp collision-energy dependence, fixed-`35 eV` scoring penalizes single-energy high-CE queries more than the flatter QTOF release model did.

### 3. Score-spread inflation on 100% positive-ion timsTOF (`GNPS timsTOF stress`)

On `GNPS timsTOF stress` (`7,033` molecules with comparable `[M+H]+`-family spectra, zero negative-ion spectra), `s2_arm2` increases the mean true-answer minus decoy GLACIER term (`c * cosine`) by **`+14.2%`** (`+6.72 -> +7.67`), but within-molecule decoy standard deviation also widens by **`+17.0%`** (`2.33 -> 2.73`). With `c = 17.767` held fixed, the standardized separation `z` moves only `+3.097 -> +3.124`, yielding a near-zero net MRR@25 change on unseen molecules (`+0.0018`, CI `[-0.0050, +0.0087]`).

### 4. `Orbitrap` mode on `Public natural products`

Both checkpoints perform worse in `Orbitrap` mode (`-0.0138` for `s2_arm2`, `-0.0168` for `s2_arm3` unseen) than in `timsTOF` mode (`-0.0115` and `-0.0067`), reflecting reduced QTOF/Orbitrap replay fidelity on the mixed Orbitrap (71%) / QTOF (29%) public dataset.

---

## External Check (CASMI 2022 Transfer and CASMI 2017 — Read Once)

Read once for all four locked variants after folds 0–4 were complete. Both CASMI sets have heavy negative-ion fractions (`CASMI 2022 transfer`: 45% negative-ion, all Orbitrap; `CASMI 2017`: 40% negative-ion, all QTOF).

| Dataset | Group | n | Cond. | Baseline | `s2_arm2` (`timsTOF`) | `s2_arm3` (`timsTOF`) | `s2_arm2` (`Orbitrap`) | `s2_arm3` (`Orbitrap`) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | `nolib` | 0.4619 | `-0.0109` `[-0.0270, +0.0050]` | `-0.0114` `[-0.0270, +0.0039]` | `-0.0066` `[-0.0240, +0.0107]` | `-0.0122` `[-0.0304, +0.0056]` |
| CASMI 2022 transfer | the ranker never saw | 396 | `nolib` | 0.4106 | `-0.0071` `[-0.0241, +0.0092]` | `-0.0090` `[-0.0258, +0.0081]` | `-0.0079` `[-0.0268, +0.0114]` | `-0.0113` `[-0.0305, +0.0080]` |
| CASMI 2022 transfer | never seen, no ref left | 373 | `nolib` | 0.3891 | `-0.0066` `[-0.0242, +0.0111]` | `-0.0080` `[-0.0250, +0.0092]` | `-0.0076` `[-0.0275, +0.0131]` | `-0.0113` `[-0.0312, +0.0088]` |
| **CASMI 2022 transfer** | **never seen, no ref left, annotated** | **172** | **`nolib`** | **0.4618** | **`-0.0236` `[-0.0538, +0.0067]`** | **`-0.0233` `[-0.0510, +0.0046]`** | **`-0.0270` `[-0.0615, +0.0079]`** | **`-0.0333` `[-0.0678, +0.0014]`** |
| **CASMI 2022 transfer** | **never seen, no ref left, annotated** | **172** | **`twins`** | **0.4514** | **`-0.0282` `[-0.0584, +0.0008]`** | **`-0.0279` `[-0.0551, -0.0010]`** | **`-0.0314` `[-0.0634, -0.0000]`** | **`-0.0387` `[-0.0712, -0.0064]`** |
| **CASMI 2022 transfer** | **never seen, no ref left, annotated** | **172** | **`noref`** | **0.4514** | **`-0.0282` `[-0.0584, +0.0004]`** | **`-0.0279` `[-0.0556, -0.0008]`** | **`-0.0314` `[-0.0645, +0.0010]`** | **`-0.0387` `[-0.0721, -0.0065]`** |
| CASMI 2017 | every molecule | 164 | `nolib` | 0.5930 | `-0.0052` `[-0.0365, +0.0250]` | `-0.0084` `[-0.0416, +0.0248]` | `-0.0069` `[-0.0417, +0.0259]` | `-0.0174` `[-0.0551, +0.0192]` |
| CASMI 2017 | the ranker never saw | 49 | `nolib` | 0.4901 | `+0.0170` `[-0.0276, +0.0647]` | `+0.0279` `[-0.0311, +0.0919]` | `+0.0139` `[-0.0202, +0.0534]` | `-0.0219` `[-0.0647, +0.0254]` |

Full JSON records:
- `track1_s2_arm2_external.json`
- `track1_s2_arm3_external.json`
- `track1_s2_arm2_auto_external.json`
- `track1_s2_arm3_auto_external.json`

---

## Implications for Future Use 2 Work

1. **Keep the release `glacier_msg.ckpt` as the ranking stage's default GLACIER term** unless negative-ion scoring and collision-energy matching are addressed.
2. **If Use 2 is revisited**, two targeted changes are directly motivated by the folds 0–4 diagnostics:
   - Route only positive-family (`[M+H]+`) timsTOF queries to the timsTOF simulator (keeping `glacier_msg.ckpt` or a dedicated `[M-H]-` fine-tuned simulator for negative-ion queries).
   - Match simulation collision energy to the query spectrum's reported collision energy (or compare against a `20/40/60 eV` merged simulation for merged/unknown-CE queries) rather than fixed `35 eV`.
3. **Why Track 2 avoids both failure modes:** Re-simulating the `815k` contrastive ranker training structures with `s2_arm3` generates **only `[M+H]+` positive-mode spectra** across **four collision-energy conditions (`20, 40, 60 eV` plus Enveda-weighted merged)** — never applying the `-2`-proton negative-ion proxy and eliminating the fixed-`35 eV` mismatch.
