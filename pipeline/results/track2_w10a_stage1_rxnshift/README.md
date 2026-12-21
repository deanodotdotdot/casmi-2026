# W10-A2 Results: Idea #62 — `parent_rxn_shift` Zero-Simulation Stage-1 Pre-Filter Upgrade Inside Strictly Fixed `10/6/10` Caps

- **Verdict:** **`DROP`** (decisive 0-CU kill-test failure before scoring any net-new Stage-2 pair; 0.0 GPU CU, 0 CASMI reads, 0 production files modified)
- **Branch:** `exp-w10a-stage1-rxnshift`
- **Track:** Track 2 (Idea #62)
- **Kill gate:** `DROP` before scoring any Stage-2 pair if `np_0_4` (`N = 1,054`) `10/6/10` Stage-1 recall rises `< +1.5 pp` (`< +15` hits) inside strictly fixed `vnp1=10, vnp2=6, regio=10` caps (`0` extra Stage-2 candidates).

---

## 1. Hard Mathematical Oracle Ceiling (`np_0_4`, Condition B, `noref`, `#51a` `e180`-Excluded + MetaSci Overlay)

Shipped `10/6/10` (`FLARE v2 + ens4`, `min_modcos=(0.50, 0.55)`) ALREADY captures **`97.18%`** of all raw `vnp_1step` hits (`516 / 531`) and **`90.86%`** of all raw `vnp_2step` hits (`159 / 175`):

| Dataset | `N` | Shipped `10/6/10` Union | `vnp1+vnp2` 100% Oracle Add (`mc 50/55`) | `diff_parent` Theoretical Ceiling | `same_parent` (Tied!) | `regio` Seeds in Non-`e180` Ref |
|---|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` | 171 | `131` (`76.61%`) | **`+1`** (`+0.58 pp`) | **`+1`** (`+0.58 pp`) | `0` | `147 / 855` (`17.2%`) |
| `timsbench_plant_standards` | 17 | `13` (`76.47%`) | **`+0`** (`+0.00 pp`) | **`+0`** (`+0.00 pp`) | `0` | `10 / 85` (`11.8%`) |
| `public_natural_products` | 866 | `511` (`59.01%`) | **`+11`** (`+1.27 pp`) | **`+4`** (`+0.46 pp`) | `7` | `911 / 4,328` (`21.0%`) |
| **`np_0_4` Total** | **1,054** | **`655` (`62.14%`)** | **`+12` (`+1.14 pp`)** | **`+5` (`+0.47 pp`)** | **`7`** | **`1,068 / 5,268` (`20.3%`)** |

**Key structural proof:**
1. **Even a 100%-oracle `vnp1 + vnp2` Stage-1 ranker** adds at most **`+12` hits (`+1.14 pp`)** over the shipped `10/6/10` union — **strictly below the `+15` hits (`+1.5 pp`) kill gate.**
2. **Parent-level discrimination ceiling is only `+5` hits (`+0.47 pp`):** Any zero-simulation parent-spectrum feature `f(S_query, S_ref(P), Δm_rxn)` assigns the exact same score to all regioisomeric children of the same parent `P`. Of the 12 oracle-reachable hits, `7` come from the **same parent `P`** already represented in `10/6/10`, leaving only **`+5` hits (`+0.47 pp`)** where a parent-level feature can theoretically act (**3× below the kill gate**).
3. On `regio_swap` (`cap=10`), only `20.3%` of top-5 known seeds have a measured non-`e180` reference spectrum `S_ref(P)`, and all regioisomers of a given seed share `Δm_rxn = 0` and identical `S_ref(P)`.

---

## 2. Empirical `parent_rxn_shift` Feature & 5-Fold OOF Blend Sweep

We computed zero-simulation `parent_rxn_shift = 0.5 * direct_frag_cos(0 Da) + 0.5 * shifted_frag_cos(+Δm_rxn)` (`tol = 0.015 Da`, strict `hide` + `del_map` + `#51a` `e180` exclusion, W9-G MetaSci overlay, ZERO ISDB child lookup) across all `1,054` `np_0_4` molecules and ran a 5-fold OOF blend sweep (`FLARE v2 + ens4 + w_rxn * z(parent_rxn_shift)`, `w_rxn in {0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0}`) on all `188` timsTOF NP molecules (`enveda_0_4` + `timsbench`):

| Dataset | `v1` Parent-Only `cap=10` (`modcos` vs `rxn_shift`) | `rxn_shift` Mean (Hit vs Decoy) | 5-Fold OOF `FLARE v2 + ens4 + rxn_shift` `10/6/10` Delta | Best Grid `w > 0` Delta |
|---|---:|---:|---:|---:|
| `enveda_natural_products` (`N=171`) | `107` vs `93` (`-14`) | `0.3675` vs `0.3642` | **`-1` hit (`-0.58 pp`, `131 -> 130`)** | `+0` (`w=0.05..0.35`; `v1` drops `109->107`) |
| `timsbench_plant_standards` (`N=17`) | `10` vs `10` (`+0`) | `0.3988` vs `0.3822` | **`+0` hits (`+0.00 pp`, `13 -> 13`)** | `+0` (all `w`) |
| `public_natural_products` (`N=866`) | `374` vs `338` (`-36`) | `0.3770` vs `0.3541` | *(killed by `+11` oracle / `+4` diffP ceiling)* | — |
| **`np_0_4` Total (`N=1,054`)** | **`491` vs `441` (`-50`)** | — | **KILLED (`<= +5` diffP / `<= +12` oracle `< +15` gate)** | — |

**Why `parent_rxn_shift` underperforms `parent_modcos`:** `parent_modcos` already performs optimal joint bipartite matching of unmodified `0 Da` and precursor-shifted `+Δm_rxn` peaks (`find_grounded_parents`), so splitting into separate unshifted/shifted cosines adds noise (`-50` hits standalone on `np_0_4` `vnp1`) and provides zero orthogonal lift over `FLARE v2 + ens4` (`-1` hit OOF on `enveda_0_4`, `+0` on `timsbench`).

---

## 3. Proposed `pipeline/docs/graveyard.jsonl` Entry

```json
{"id": "w10a-stage1-rxnshift-04dec", "date": "2026-12-04", "track": "track2", "branch": "exp-w10a-stage1-rxnshift", "verdict": "DROP", "summary": "Idea #62 (0-CU Stage-1 kill-test inside fixed 10/6/10 caps, #51a e180-excluded + MetaSci overlay): Shipped FLARE v2 + ens4 already captures 97.2% of raw vnp1 (516/531) and 90.9% of raw vnp2 (159/175) hits on np_0_4 (N=1,054, union=655=62.14%). 100%-oracle vnp1+vnp2 headroom over 10/6/10 is only +12 hits (+1.14 pp) and parent-level distinct-parent ceiling is only +5 hits (+0.47 pp: 1 Enveda, 0 TIMS-Bench, 4 Public NP; 7/12 are same-parent regioisomers strictly tied on any parent-level feature), failing the +15 hits (+1.5 pp) kill gate even under an oracle. Empirically, zero-sim parent_rxn_shift scores -50 hits worse than parent_modcos standalone on np_0_4 vnp1 (441 vs 491) and -1 hit (-0.58 pp) 5-fold OOF on enveda_0_4 (+0 on timsbench) when blended with FLARE v2 + ens4. Do not spend Stage-2 GPU scoring on parent-level Stage-1 re-ranking inside fixed 10/6/10 caps."}
```

## 4. Artifacts
- Oracle ceiling diagnostic: `pipeline/results/track2_w10a_stage1_rxnshift/oracle_ceiling_diag.py`, `oracle_ceiling_diag.json`
- Full 0-CU kill-test script & record: `pipeline/results/track2_w10a_stage1_rxnshift/killtest_stage1_rxnshift.py`, `killtest_stage1.json`
- Structured summary: `pipeline/results/track2_w10a_stage1_rxnshift/summary.json`
