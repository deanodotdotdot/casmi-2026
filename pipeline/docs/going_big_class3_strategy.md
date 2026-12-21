# Going Big: Hidden-Board Ceiling Math & Class 3 Strategy

*Committed 7 December 2026 per explicit user direction. Read this before allocating GPU compute or planning any new wave.*

---

## 1. Why `0.492` Feels Like a Ceiling (The Exact Math)

Our own leaderboard probes ([`pipeline/results/board_probes/README.md`](../results/board_probes/README.md), [`pipeline/results/w14_new_probes/README.md`](../results/w14_new_probes/README.md)) and the coupled `M8` Fate Table ([`pipeline/results/w14_t01_boardsim_v2/README.md`](../results/w14_t01_boardsim_v2/README.md)) establish exactly where the remaining **`0.508`** of hidden-board MRR (`1.000 - 0.492`) sits:

| Hidden-Board Stratum | Est. Share | Current MRR | Remaining Board Ceiling | What Is Actually Blocking Us |
|---|---:|---:|---:|---|
| **`Class 1`** (ref library twins) | `~20%` | `0.895` | `~+0.02` | Already near saturation (`86%` Rank 1). |
| **`Class 2A`** (annotated NP in DB) | `~27%` | `0.758` | `~+0.06` | Hard regioisomers (`68%` Rank 1). Big neural upgrades (`MA-1A`, `F7-AnaCross`) add `~+0.003–0.006` each here. |
| **`Class 2B`** (unannotated PubChem-only in DB; pinned by `59413117 = 0.053`) | `~13.2%` | `0.364` | `~+0.08` | Priors crush `Class 2B` by `-0.106` MRR (`M9`), and `18.9%` are cut before the `K=100` shortlist (`M8`). |
| **`Class 3`** (**not in our DB top-75**; pinned by `59141373–59183866`) | **`~36.5–38%`** | **`0.015–0.020`** | **`~+0.35`** (**~70% of all remaining score**) | **In `83.4%` (`1,534/1,840`) of `Class 3A` and `87.7%` (`1,052/1,200`) of `Class 3B`, we retrieve a parent and NEVER EVEN GENERATE the true molecule.** Only `4.6–5.9%` are generated and rejected by Stage 2. |

### The Strategic Consequence
- **Roughly ONE-THIRD (`~31%`) of the entire hidden test scores `0.000` purely because the true molecule never enters our candidate set.**
- Better in-DB rankers (`MA-1A-v2`, `F7-AnaCross`, `GLACIER`, `FLARE`) can only fight over the `~15%` of molecules at Ranks `2–25`, yielding incremental **`+0.003` to `+0.010`** lifts per breakthrough.
- Even a **100% perfect Stage-2 reranker** on our current 1-hop Reach pool only sees the `~10–15%` of `Class 3` molecules that our 1-hop SMIRKS rules currently generate (`~+0.01` to `+0.02` hard ceiling).
- **Hard ROI Rule:** Stop spending major GPU budgets (`> 10 CU`) or multi-day engineering cycles chasing `+0.003–0.006` in-DB order polish ("small potatoes"). Take cheap `0–2 CU` wins only when already built, and put our **primary Colab GPU budget (`H100 -> A100 -> L4`) and engineering focus** into the **three high-ceiling bets** capable of moving us **`+0.03` to `+0.10+`** past `0.492`.

---

## 2. The Three High-Ceiling Bets (`+0.03` to `+0.10+` Upside)

### Big Swing #1 (`+0.31` Ceiling — 85% of `Class 3`): Parent-Guided Neural Structure Editor + Unfiltered Parent Retrieval
- **Why blind `de novo` generators (`DiffMS`, `SAFE-GPT`, `Biogenic SAFE`, `MS-BART`, `graveyard #99`) got `0/36` recall:** Generating a 30-heavy-atom natural product from scratch from a single MS2 spectrum searches `10^60` molecules blind.
- **Why our hardcoded 1-hop SMIRKS miss `85%` of `Class 3` (`M1`, [`w14_t03_diag_funnel_m1_m2_m10/README.md`](../results/w14_t03_diag_funnel_m1_m2_m10/README.md)):**
  1. **`65%–97%` of `Class 3` misses DO have a close structural parent (`T >= 0.60`, median `T = 0.71` on Enveda!)** inside our `513k` COCONUT + reference pool.
  2. **The 1-step mass-delta filter hides `56%–78%` of those parents:** removing the 1-step delta gate jumps `top_25` parent recall from **`13.5% -> 76.8%`** on `timstof_np_expanded` (`16.9% -> 55.1%` on Enveda, `19.1% -> 49.2%` on `np_0_4`).
  3. Real novel natural products differ from their closest known relative by **2–3 coupled edits, ring modifications, or non-template transformations** that 1-hop SMIRKS cannot express.
- **The Unattempted Breakthrough — Parent-Guided Neural Structure Editor:**
  - **Inputs:** `(Query MS2 spectrum S_query, Retrieved Parent MS2 spectrum S_parent [measured or GLACIER v2], Parent SMILES, Target Formula F_target, Mass/Formula Delta ΔF = F_target - F_parent)`. The parent ALREADY gives `70–85%` of the exact scaffold, and `ΔF` constrains the exact atoms added/removed!
  - **Outputs:** Autoregressive / edit-sequence beam search (`32–64` candidates per top parent), strictly filtered to exact `F_target` match, deduplicated, and ranked by our full neural stack (`GLACIER v2 + FLARE v2 + MA-1A-Joint-Rxn + F7-AnaCross`) inside a strictly guarded, isolated `Class 3` placement path (`H_top1 = 0.0000` on unpromoted in-DB queries).
  - **Training data already on disk (permitted & leak-free):** Close structural analogue pairs (`T ∈ [0.45, 0.99]`, `|ΔMW| <= 200 Da`) across unbanned `build/clean/combined.parquet` + `COCONUT` provide hundreds of thousands to millions of `(S_parent, S_child, SMILES_parent, F_child -> SMILES_child)` pairs — **strictly split by `T >= 0.72` congener cluster** + `15,330`-key ban exclusion (`0` CASMI / `0` `sealed_1_3` / `0` `final_slice_t1.txt`).
  - **Companion fast baseline:** Test **Unfiltered-Parent Guided 2-Hop Beam Search** (dropping the 1-step delta gate on parent retrieval, pruning 2-hop curated + MMP edits strictly toward `F_target` with fast neural scoring, and keeping candidates strictly isolated from active 1-hop pools per `graveyard #117`).
  - **Fast Kill-Gate (Pilot on `H100`/`A100`):** Measure **strict `Tier 3B` cluster-out exact-formula `Hit@25` / `Hit@50` generation recall** on `boardsim_ac dev_2_3` `Class 3A + 3B` (current 1-hop Reach generates only `~12–16%`). If the pilot pushes cluster-out generation recall to `>= 25–30%+` (or adds `>= +10 pp` net-new exact hits missed by 1-hop Reach), immediately scale to full training (`H100`/`A100`) and full end-to-end `boardsim_ac` integration.
  - **Legality confirmed:** Host Ruling `Topic 761952` explicitly permits enumerated/generated derivatives offline or at inference time (`class labels do not affect scoring`).

### Big Swing #2 (`0 CU` + 1 Kaggle Probe + DB Audit): Pre-Shortlist Truncation & Permitted Chemical-Space Coverage
1. **Run the already-built Probe 2 (`w14-probe-pslr` / `preshortlist-rescues-only`, [`w14_new_probes/README.md`](../results/w14_new_probes/README.md)):** One Kaggle slot settles permanently whether pre-shortlist prior truncation is killing a meaningful share of the missing `38%` (`>= 0.015` -> immediately build stratified zero-prior + annotated-quota `K=200` pre-shortlist; `< 0.004` -> closes pre-shortlist work forever).
2. **Audit permitted public chemical databases missing from `build/formula_to_isomer/index/index.arrow`:** Check coverage gaps against permitted public natural-product and chemistry repositories (latest COCONUT 2.0, LOTUS, Natural Products Atlas, MassBank, ChEMBL, Wikidata, GNPS Multiplex `73k` unindexed `IK14`s, and permitted offline biosynthetic derivative expansions per Host Ruling `Topic 761952`), measuring exact leak-free recall gain on `Class 3A`/`3B`.

### Big Swing #3 (`0 CU` Audit -> Targeted Upgrade): Top-of-Funnel Formula & Adduct Prediction (`formula_rank`)
- `formula_rank` has not been upgraded since `Wave D + S4` (`0.482`), yet **every downstream stage gets `0.000` whenever the true formula is missed**.
- In `T21` (`graveyard #116`), only `17/24` Enveda+TIMS Reach misses and `50/100` GNPS misses had the true formula at Rank 1; meanwhile `#51b` showed parent-guided `F_parent + ΔF` recovers **`72.8%`** of novel formulas `> 400 Da`.
- **Concrete `0-CU` audit:** Quantify exact `formula_rank` Rank-1 / Top-3 / Top-5 recall on `Class 2B`, `Class 3A`, `Class 3B`, and `dev04` (broken down by mass band and adduct family), then test **(a) unfiltered-parent `F_parent + ΔF` formula scoring across all mass ranges**, **(b) multi-view cross-adduct MS1+MS2 consensus**, and **(c) `M2` subformula-explained TIC** to recover missed formulas before shortlisting and Class 3 generation run.

---

## 3. Non-Negotiable Anti-Collision Guardrails (`graveyard.jsonl` #1–#138)

Every Big Swing must obey these verified lessons from prior waves:
1. **Strict `Tier 3B` cluster-out evaluation (`T >= 0.72`):** Never evaluate a Class 3 generator on answer-out alone or on molecules whose congener cluster appeared in training.
2. **Never mix noisier 2-hop / neural-generated candidates into the active 1-hop live specialist pool (`#117` `T20`):** Keep new Class 3 generators in a strictly isolated path/tier with explicit `H_top1 == 0.0000` Rank-1 guard for unpromoted in-DB queries (`#127`) and compare like-for-like with `formula_llr` (`#122`).
3. **Never gate a Class 3 generator on `n_live == 0` orphans (`#119` `T22`):** `n_live == 0` is only `1.28%` of molecules because 1-hop rules almost always emit `>= 3` decoys even on misses; trigger on `!promoted` weak-spectral-margin / low-specialist-confidence queries instead.
4. **Always evaluate formula-guided generators under strictly blind surviving predicted formulas (`#116` `T21`), never oracle formulas.**
5. **Repo mechanical limits:** `pipeline/isomer_rank/stage.py` is at `898/900` lines (`+0` lines) and `pipeline/config.py` is at `994/1000` lines (`<= 0–3` lines). Skip external CASMI runs by default per `AGENTS.md`.
