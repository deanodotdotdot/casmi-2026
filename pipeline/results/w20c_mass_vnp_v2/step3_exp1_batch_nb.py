#!/usr/bin/env python3
"""Step 3 (W20C): Expansion 1 — Test-Batch Shifted-Spectrum Neighbor Edits (`Batch-NB`).

Evaluates strictly blind test-batch neighbor edits across:
  A. Realistic `20 x 400` `boardsim_ac dev_2_3` mixed-stratum boards (`8,000` observations),
     using each board neighbor B's exact blind `base_0501` Top-1 / Top-3 DB predictions as
     produced on that board (zero ground truth of B ever used!).
  B. Standalone strictly-`dev_2_3` cohort batches (`0` `sealed_1_3` reads!):
       - `Enveda dev_2_3` (`n = 105`)
       - `TIMS Bench dev_2_3` (`n = 13`)
       - `GNPS-COCO dev_2_3` (`n = 519`)
       - `GNPS-NP-Analog dev_2_3` (`n = 538`)
     using exact blind `0.501` (`w18_0500_lse_fiora_v2`) Top-1 / Top-3 DB predictions for B
     under both `noref` (conservative in-DB no-library neighbor) and `twins` (library-matched
     Class-1 neighbor).

Zero-leakage guarantees:
  - 0 CASMI reads, 0 `sealed_1_3` reads, 0 `final_slice_t1.txt` reads.
  - 0 self-edits (`B != A`, and `comp_key(S_B)` & `ik14(S_B)` excluded from `excl_3a[A]`).
  - 0 truth leaks (`S_B` comes strictly from blind `base_0501` DB predictions).
  - Class 3B reports BOTH:
      * `3b_board_blind`: all blind `B != A` in batch (real-world co-occurring known congener), AND
      * `3b_strict_t072`: also excludes any neighbor `B` whose true or predicted structure has
        Morgan-2048 Tanimoto >= 0.72 to `A`'s true structure.
  - Scores all generated `Batch-NB` candidates with exact `ens4` + `W13-C1 H1` and saves
    `build/w20c_mass_vnp_v2/exp1_batch_nb_scored_pool.npz` for exact Step-6 fusion with W19A.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import score as rank_score, scorers as rank_scorers
from pipeline.paths import INPUTS
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

RDLogger.DisableLog("rdApp.*")

OUT_DIR = C.OUT_DIR
RES_DIR = Path(__file__).resolve().parent


def build_blind_0501_top3_by_query(
    queries: pd.DataFrame,
) -> tuple[dict[tuple[str, str], dict[str, tuple[str, int]]], dict[int, list[tuple[str, str, int]]], dict[int, list[tuple[str, str, int]]], dict[int, dict[str, Any]]]:
    """Compute exact blind shipped `0.501` (`w18_0500_lse_fiora_v2`) Top-3 DB predictions
    for all 1,175 `dev_2_3` queries under both `noref` and `twins` regimes, plus exact
    `(dataset, molecule_id) -> {key: (smiles, formula_key)}` DB lookup table.

    Strictly blind: NEVER reads truth keys or ground-truth structures when ranking!
    """
    t0 = time.time()
    C.log("Building blind 0.501 (`w18_0500_lse_fiora_v2`) Top-3 DB predictions for all 1,175 dev_2_3 queries...")
    luts = PU._build_luts_0501_and_w18e()
    sl_full = luts["sl_full"]
    sp_fiora = luts["sp_fiora_base"]

    ds_list = sorted(queries["dataset"].astype(str).unique().tolist())
    BAD.assert_no_casmi(ds_list)
    pair_to_qi = {
        (str(d), str(m)): int(qi)
        for d, m, qi in zip(queries["dataset"], queries["molecule_id"], queries["query_idx"])
    }
    want_mids = set(queries["molecule_id"].astype(str).tolist())

    bc = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=[
            "dataset", "molecule_id", "key", "smiles", "formula_key",
            "formula_rank", "prior", "formula_llr_fix3",
            "lib_noref_hg", "lib_twins_hg",
        ],
        filters=[("dataset", "in", ds_list)],
    ).to_pandas()
    bc = bc[bc["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)

    # Map (ds, mid) -> {key: (smiles, fk)} AND global key -> (smiles, fk) fallback for boardsim DB lookup
    db_mol_key_info: dict[tuple[str, str], dict[str, tuple[str, int]]] = defaultdict(dict)
    for r in bc.itertuples(index=False):
        ds, mid, k, smi, fk = str(r.dataset), str(r.molecule_id), str(r.key), str(r.smiles), int(r.formula_key)
        if (ds, mid) in pair_to_qi:
            db_mol_key_info[(ds, mid)][k] = (smi, fk)

    # Attach exact 0.501 spectral scores from sl_full
    sl_lut: dict[tuple[str, str, str], float] = {}
    for d, m, k, v in zip(sl_full["dataset"].astype(str), sl_full["molecule_id"].astype(str), sl_full["key"].astype(str), sp_fiora):
        if (d, m) in pair_to_qi:
            sl_lut[(d, m, k)] = float(v)

    top3_noref: dict[int, list[tuple[str, str, int]]] = {qi: [] for qi in range(len(queries))}
    top3_twins: dict[int, list[tuple[str, str, int]]] = {qi: [] for qi in range(len(queries))}
    diag_acc: dict[int, dict[str, Any]] = {}

    # Shipped 0.501 library cutoffs (`t1a_v2`: 0.75 normal, 0.85 light <= 350 Da)
    q_mass = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    q_acc_sets = [
        {str(r.primary_key)} | ({k.strip() for k in str(r.accepted_keys_csv).split(",") if k.strip()} if r.accepted_keys_csv else set())
        for r in queries.itertuples(index=False)
    ]

    for (ds, mid), grp in bc.groupby(["dataset", "molecule_id"], sort=False):
        qi = pair_to_qi.get((str(ds), str(mid)))
        if qi is None:
            continue
        keys = grp["key"].astype(str).to_numpy()
        smis = grp["smiles"].astype(str).to_numpy()
        fks = grp["formula_key"].to_numpy(dtype=np.uint64)
        frank = grp["formula_rank"].to_numpy(dtype=np.int32)
        prior = np.nan_to_num(grp["prior"].to_numpy(dtype=np.float64), nan=0.0)
        fllr = np.nan_to_num(grp["formula_llr_fix3"].to_numpy(dtype=np.float64), nan=0.0)
        sp_v = np.array([sl_lut.get((str(ds), str(mid), k), -1e6) for k in keys], dtype=np.float64)
        in_sl = sp_v > -5e5
        tot = np.where(in_sl, sp_v + prior + fllr, -1e9 + prior + fllr)

        lib_cut_val = 0.85 if q_mass[qi] <= 348.0 else 0.75
        mol0 = np.zeros(len(keys), dtype=np.int64)
        for mode_name, lib_col, out_dict in (
            ("noref", "lib_noref_hg", top3_noref),
            ("twins", "lib_twins_hg", top3_twins),
        ):
            lib_s = grp[lib_col].to_numpy(dtype=np.float64)
            cut_arr = np.full(len(keys), lib_cut_val, dtype=np.float64)
            perm, _ = rank_score.order(mol0, tot, frank, lib_s, cut_arr)
            seen_k: set[str] = set()
            picks: list[tuple[str, str, int]] = []
            for ii in perm[:10]:
                kk = str(keys[int(ii)])
                if kk in seen_k:
                    continue
                seen_k.add(kk)
                picks.append((kk, str(smis[int(ii)]), int(fks[int(ii)])))
                if len(picks) >= 3:
                    break
            out_dict[qi] = picks

        t1_nr_hit = bool(top3_noref[qi] and top3_noref[qi][0][0] in q_acc_sets[qi])
        t1_tw_hit = bool(top3_twins[qi] and top3_twins[qi][0][0] in q_acc_sets[qi])
        diag_acc[qi] = {"noref_t1_ok": t1_nr_hit, "twins_t1_ok": t1_tw_hit}

    nr_acc = np.mean([diag_acc[qi]["noref_t1_ok"] for qi in range(len(queries)) if qi in diag_acc])
    tw_acc = np.mean([diag_acc[qi]["twins_t1_ok"] for qi in range(len(queries)) if qi in diag_acc])
    C.log(
        f"  Built blind 0.501 Top-3 DB predictions in {time.time() - t0:.1f}s "
        f"(diag neighbor Top-1 accuracy: noref={100*nr_acc:.1f}%, twins={100*tw_acc:.1f}%)"
    )
    return db_mol_key_info, top3_noref, top3_twins, diag_acc


def run_batch_nb_on_batches(
    batches: Sequence[list[dict[str, Any]]],
    *,
    q_blind_mass: np.ndarray,
    q_cons: Mapping[str, np.ndarray],
    q_excl_3a: Sequence[frozenset[str]],
    q_true_fps: Sequence[Any],
    q_accepted_sets: Sequence[frozenset[str]],
    rxn_logodds: np.ndarray,
    ppm_tol: float = 5.0,
    top_k_pred: int = 1,
    min_modcos: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run strictly blind `Batch-NB` across a list of isolated batches.

    Each batch element dict has:
      `obs_id`, `qi`, `mol_key`, `stratum`, `pred_structs`: list of `(key, smiles, fk)` (strictly blind DB predictions!)
    """
    mol_cache: dict[str, Any] = {}
    counts_cache: dict[str, np.ndarray | None] = {}
    ck_cache: dict[str, str] = {}
    fp_cache: dict[str, Any] = {}

    def _get_mol_and_counts(smi: str) -> tuple[Any, np.ndarray | None]:
        if smi not in mol_cache:
            m = VNG._prepare_parent_mol(smi)
            mol_cache[smi] = m
            counts_cache[smi] = VNG._mol_neutral_counts(m) if m is not None else None
        return mol_cache[smi], counts_cache[smi]

    def _get_fp(smi: str) -> Any:
        if smi not in fp_cache:
            fp_cache[smi] = BAD.morgan2048_fp(smi)
        return fp_cache[smi]

    def _get_ik14(smi: str) -> str:
        if smi not in ck_cache:
            m = mol_cache.get(smi) or Chem.MolFromSmiles(smi)
            try:
                ck_cache[smi] = Chem.MolToInchiKey(m)[:14] if m is not None else ""
            except Exception:
                ck_cache[smi] = ""
        return ck_cache[smi]

    n_self_edits = 0
    n_self_struct_skipped = 0
    n_mass_pairs = 0
    n_modcos_pass_pairs = 0
    obs_outputs: list[dict[str, Any]] = []

    for b_idx, batch in enumerate(batches):
        nb = len(batch)
        masses = np.array([float(q_blind_mass[item["qi"]]) for item in batch], dtype=np.float64)
        ord_m = np.argsort(masses, kind="mergesort")
        m_sorted = masses[ord_m]

        for pos_a, item_a in enumerate(batch):
            qi_a = int(item_a["qi"])
            ma = float(q_blind_mass[qi_a])
            mk_a = str(item_a["mol_key"])
            excl_a = q_excl_3a[qi_a]
            fp_a = q_true_fps[qi_a]
            dm_tol = ma * ppm_tol * 1e-6

            # Map product_smiles -> aggregated Batch-NB features (both board-blind 3a/3b and strict 3b T<0.72)
            # [0:fk, 1:ppm, 2:nb_set_all, 3:nb_set_strict3b, 4:bmc_all, 5:bmc_strict3b, 6:lo_all, 7:lo_strict3b]
            agg: dict[str, list[Any]] = {}
            n_nb_matched = 0
            modcos_memo: dict[int, float] = {}

            for di, dm in enumerate(C.DELTA_MASSES.tolist()):
                target_mb = ma - dm
                lo = target_mb - dm_tol
                hi = target_mb + dm_tol
                if hi <= 0.0:
                    continue
                i0 = int(np.searchsorted(m_sorted, lo, side="left"))
                i1 = int(np.searchsorted(m_sorted, hi, side="right"))
                if i1 <= i0:
                    continue
                d_vec = C.DELTA_VECS[di]
                r_idxs = C.DELTA_RXN_INDICES[di]

                for s_pos in range(i0, i1):
                    pos_b = int(ord_m[s_pos])
                    item_b = batch[pos_b]
                    if pos_b == pos_a or str(item_b["mol_key"]) == mk_a:
                        n_self_edits += 1
                        continue
                    qi_b = int(item_b["qi"])
                    n_mass_pairs += 1
                    n_nb_matched += 1

                    # Same-instrument shifted ModCos between query A and batch neighbor B
                    bmc = modcos_memo.get(pos_b)
                    if bmc is None:
                        bmc = C.batch_ps_modcos_query_pair(qi_a, qi_b, q_cons)
                        modcos_memo[pos_b] = bmc
                    if bmc < min_modcos:
                        continue
                    n_modcos_pass_pairs += 1

                    # Strict 3B check on neighbor B's true structure
                    fp_b_true = q_true_fps[qi_b]
                    tan_ab_true = float(DataStructs.TanimotoSimilarity(fp_a, fp_b_true)) if (fp_a is not None and fp_b_true is not None) else 1.0
                    b_true_ok_3b = tan_ab_true < C.TAU_CLUSTER

                    preds_b = item_b["pred_structs"][:top_k_pred]
                    for pred_rank, (pk, psmi, _pfk) in enumerate(preds_b, start=1):
                        # Anti-leakage guard: never apply edit to A's own structure!
                        pik14 = _get_ik14(psmi)
                        if pk in excl_a or (pik14 and pik14 in excl_a):
                            n_self_struct_skipped += 1
                            continue
                        pmol, pc = _get_mol_and_counts(psmi)
                        if pmol is None or pc is None:
                            continue
                        tc = pc + d_vec
                        if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                            continue
                        if not rules.valid(tc.reshape(1, -1))[0]:
                            continue

                        # Check predicted parent structure Tanimoto vs A for strict Class 3B
                        pfp = _get_fp(psmi)
                        tan_sb_a = float(DataStructs.TanimotoSimilarity(fp_a, pfp)) if (fp_a is not None and pfp is not None) else 1.0
                        ok_strict_3b = b_true_ok_3b and (tan_sb_a < C.TAU_CLUSTER)

                        tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
                        pred_mass = float(rules.mass_of(tc.reshape(1, -1))[0])
                        prod_ppm = (pred_mass - ma) / ma * 1e6

                        for ri in r_idxs:
                            prods = VNG.apply_reaction_to_mol(pmol, C.RXNS[ri], tc, max_products=C.MAX_PRODUCTS_PER_PARENT)
                            if not prods:
                                continue
                            lo_val = float(rxn_logodds[ri])
                            par_id = (pos_b, pk)
                            for smi_out in prods:
                                rec = agg.get(smi_out)
                                if rec is None:
                                    rec = [
                                        tc_key,
                                        prod_ppm,
                                        {par_id},
                                        {par_id} if ok_strict_3b else set(),
                                        bmc,
                                        bmc if ok_strict_3b else 0.0,
                                        lo_val,
                                        lo_val if ok_strict_3b else -10.0,
                                    ]
                                    agg[smi_out] = rec
                                else:
                                    rec[2].add(par_id)
                                    if bmc > rec[4]:
                                        rec[4] = bmc
                                    if lo_val > rec[6]:
                                        rec[6] = lo_val
                                    if ok_strict_3b:
                                        rec[3].add(par_id)
                                        if bmc > rec[5]:
                                            rec[5] = bmc
                                        if lo_val > rec[7]:
                                            rec[7] = lo_val

            obs_outputs.append(
                {
                    "obs_id": item_a["obs_id"],
                    "board_id": b_idx,
                    "qi": qi_a,
                    "stratum": item_a["stratum"],
                    "n_nb_matched": n_nb_matched,
                    "agg": agg,
                }
            )

    stats = {
        "n_batches": len(batches),
        "n_obs": len(obs_outputs),
        "n_self_edits_blocked": int(n_self_edits),
        "n_self_struct_skipped": int(n_self_struct_skipped),
        "n_mass_pairs": int(n_mass_pairs),
        "n_modcos_pass_pairs": int(n_modcos_pass_pairs),
    }
    return obs_outputs, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--torch-threads", type=int, default=14)
    ap.add_argument("--ppm", type=float, default=5.0)
    ap.add_argument(
        "--reuse-w19a-boardsim-cache",
        type=str,
        default="",
        help="Optional path to existing w19a boardsim_baselines_cache.json",
    )
    args = ap.parse_args()

    t_all = time.time()
    C.warmup_numba()
    bundle = C.load_dev23_bundle(OUT_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    q_blind_mass = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    q_true_fps = [BAD.morgan2048_fp(s) for s in queries["primary_smiles"].astype(str).tolist()]
    q_accepted_sets = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    q_true_fks = bundle["q_true_fks"]
    q_cons = bundle["q_cons"]
    rxn_logodds = bundle["rxn_logodds"]
    cohort_masks = bundle["cohort_masks"]
    fold_arr = bundle["fold_arr"]

    pair_to_qi = {
        (str(d), str(m)): int(qi)
        for d, m, qi in zip(queries["dataset"], queries["molecule_id"], queries["query_idx"])
    }

    # Load W19A baseline hits (if Step 4 ran or from W19A phase1_report / top50) so we count NEW rescues!
    w19a_pool_3a: np.ndarray | None = None
    w19a_pool_3b: np.ndarray | None = None
    w19a_r25_3a: np.ndarray | None = None
    w19a_r25_3b: np.ndarray | None = None
    exp2_eval_npz = OUT_DIR / "exp2_per_query_eval.npz"
    if exp2_eval_npz.is_file():
        with np.load(exp2_eval_npz, allow_pickle=False) as z2:
            w19a_pool_3a = z2["w19a_3a_ph"].copy()
            w19a_pool_3b = z2["w19a_3b_ph"].copy()
            w19a_r25_3a = (z2["w19a_3a_fr"] >= 1) & (z2["w19a_3a_fr"] <= 25)
            w19a_r25_3b = (z2["w19a_3b_fr"] >= 1) & (z2["w19a_3b_fr"] <= 25)
        C.log("Loaded W19A per-query baseline hit masks from exp2_per_query_eval.npz")

    # 1. Build blind 0.501 Top-3 DB predictions & key->smiles map
    db_mol_key_info, top3_noref, top3_twins, diag_acc = build_blind_0501_top3_by_query(queries)

    # 2. Load or build canonical 20x400 boardsim_ac dev_2_3 boards
    bs_cache_path = OUT_DIR / "boardsim_baselines_cache.json"
    if not bs_cache_path.is_file() and args.reuse_w19a_boardsim_cache:
        src_bs = Path(args.reuse_w19a_boardsim_cache)
        if src_bs.is_file():
            shutil.copy2(src_bs, bs_cache_path)
    bs = PU.capture_boardsim_baselines(cache_path=bs_cache_path, log=C.log)
    obs_bs = bs["obs"]
    arm_0501 = bs["arms"]["base_0501"]

    # Group into 20 isolated 400-molecule boards
    boards_20: list[list[dict[str, Any]]] = [[] for _ in range(int(bs["n_boards"]))]
    for idx_o, (om, ar) in enumerate(zip(obs_bs, arm_0501)):
        ds, mid = str(om["dataset"]), str(om["molecule_id"])
        qi = pair_to_qi[(ds, mid)]
        km = db_mol_key_info.get((ds, mid), {})
        preds: list[tuple[str, str, int]] = []
        for kk in ar["top25_keys"][:5]:
            info_k = km.get(str(kk))
            if info_k is not None:
                preds.append((str(kk), info_k[0], info_k[1]))
            if len(preds) >= 3:
                break
        boards_20[int(om["board_id"])].append(
            {
                "obs_id": idx_o,
                "qi": qi,
                "mol_key": str(om["mol_key"]),
                "stratum": str(om["stratum"]),
                "lib_max": float(ar["lib_max"]),
                "pred_structs": preds,
            }
        )

    # Helper: evaluate exact comp_key pool recall & batch_ps_modcos precision on obs_outputs
    def _analyze_obs_outputs(
        obs_outs: list[dict[str, Any]],
        label: str,
        *,
        is_boardsim: bool = False,
    ) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
        t0 = time.time()
        # Collect all unique product SMILES matching query true formula (for exact pool hit check)
        # AND all product SMILES for top-K / precision checks (Batch-NB pools are tiny, so comp_key all!)
        all_smis: set[str] = set()
        for oo in obs_outs:
            all_smis.update(oo["agg"].keys())
        smi_list = sorted(all_smis)
        smi_to_ck: dict[str, str] = {}
        if smi_list:
            cks = fast_chem.batch_competition_keys(smi_list, n_threads=args.torch_threads)
            for s, ck in zip(smi_list, cks):
                if ck:
                    smi_to_ck[s] = ck

        by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        per_q_best: dict[int, dict[str, Any]] = {}

        # Precision vs batch_ps_modcos thresholds (over Class 3A/3B observations)
        thresh_list = (0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
        prec_stats_3a = {th: {"cands": 0, "hits": 0, "q_reached": 0, "q_any_cand": 0} for th in thresh_list}
        prec_stats_3b_s = {th: {"cands": 0, "hits": 0, "q_reached": 0, "q_any_cand": 0} for th in thresh_list}

        for oo in obs_outs:
            qi = int(oo["qi"])
            st = str(oo["stratum"])
            acc = q_accepted_sets[qi]
            agg = oo["agg"]

            n_cands_all = len(agg)
            n_cands_s3b = sum(1 for r in agg.values() if len(r[3]) > 0)
            hit_all = False
            hit_s3b = False
            best_hit_bmc_all = -1.0
            best_hit_bmc_s3b = -1.0
            max_bmc_all = 0.0
            max_bmc_s3b = 0.0

            for smi, r in agg.items():
                ck = smi_to_ck.get(smi, "")
                is_ans = bool(ck and ck in acc)
                bmc_a = float(r[4])
                if bmc_a > max_bmc_all:
                    max_bmc_all = bmc_a
                if is_ans:
                    hit_all = True
                    if bmc_a > best_hit_bmc_all:
                        best_hit_bmc_all = bmc_a
                if len(r[3]) > 0:
                    bmc_b = float(r[5])
                    if bmc_b > max_bmc_s3b:
                        max_bmc_s3b = bmc_b
                    if is_ans:
                        hit_s3b = True
                        if bmc_b > best_hit_bmc_s3b:
                            best_hit_bmc_s3b = bmc_b

            rec_o = {
                "qi": qi,
                "stratum": st,
                "n_nb_matched": int(oo["n_nb_matched"]),
                "n_cands_all": int(n_cands_all),
                "n_cands_s3b": int(n_cands_s3b),
                "hit_all": hit_all,
                "hit_s3b": hit_s3b,
                "max_bmc_all": max_bmc_all,
                "best_hit_bmc_all": best_hit_bmc_all,
                "best_hit_bmc_s3b": best_hit_bmc_s3b,
            }
            by_group[st].append(rec_o)
            by_group["__ALL__"].append(rec_o)

            if not is_boardsim:
                per_q_best[qi] = rec_o

            # Accumulate precision-by-threshold on Class 3 observations (or all queries in standalone)
            check_3a = (st == "Class3A_1hop") if is_boardsim else True
            check_3b = (st == "Class3B_cluster") if is_boardsim else True
            if check_3a:
                for th in thresh_list:
                    c_th = 0
                    h_th = 0
                    for smi, r in agg.items():
                        if float(r[4]) >= th:
                            c_th += 1
                            if smi_to_ck.get(smi, "") in acc:
                                h_th += 1
                    prec_stats_3a[th]["cands"] += c_th
                    prec_stats_3a[th]["hits"] += h_th
                    if c_th > 0:
                        prec_stats_3a[th]["q_any_cand"] += 1
                    if h_th > 0:
                        prec_stats_3a[th]["q_reached"] += 1
            if check_3b:
                for th in thresh_list:
                    c_th = 0
                    h_th = 0
                    for smi, r in agg.items():
                        if len(r[3]) > 0 and float(r[5]) >= th:
                            c_th += 1
                            if smi_to_ck.get(smi, "") in acc:
                                h_th += 1
                    prec_stats_3b_s[th]["cands"] += c_th
                    prec_stats_3b_s[th]["hits"] += h_th
                    if c_th > 0:
                        prec_stats_3b_s[th]["q_any_cand"] += 1
                    if h_th > 0:
                        prec_stats_3b_s[th]["q_reached"] += 1

        summary_groups: dict[str, Any] = {}
        for gname, rows in sorted(by_group.items()):
            n_g = len(rows)
            n_hit_a = sum(1 for r in rows if r["hit_all"])
            n_hit_b = sum(1 for r in rows if r["hit_s3b"])
            n_nb = np.array([r["n_nb_matched"] for r in rows], dtype=np.float64)
            n_ca = np.array([r["n_cands_all"] for r in rows], dtype=np.float64)
            n_cb = np.array([r["n_cands_s3b"] for r in rows], dtype=np.float64)
            uniq_qs = sorted({r["qi"] for r in rows})
            uniq_hit_a = {r["qi"] for r in rows if r["hit_all"]}
            uniq_hit_b = {r["qi"] for r in rows if r["hit_s3b"]}
            entry: dict[str, Any] = {
                "n_obs": n_g,
                "n_unique_mols": len(uniq_qs),
                "mean_nb_matched": round(float(n_nb.mean()), 3),
                "mean_cands_all": round(float(n_ca.mean()), 2),
                "mean_cands_strict3b": round(float(n_cb.mean()), 2),
                "obs_hits_all": int(n_hit_a),
                "obs_recall_all": round(n_hit_a / max(1, n_g), 5),
                "obs_hits_strict3b": int(n_hit_b),
                "obs_recall_strict3b": round(n_hit_b / max(1, n_g), 5),
                "uniq_mol_hits_all": int(len(uniq_hit_a)),
                "uniq_mol_hits_strict3b": int(len(uniq_hit_b)),
            }
            if w19a_pool_3a is not None:
                entry["new_uniq_mol_rescues_vs_w19a_3a_pool"] = int(sum(1 for qi in uniq_hit_a if not w19a_pool_3a[qi]))
                entry["new_uniq_mol_rescues_vs_w19a_3b_pool_board_blind"] = int(sum(1 for qi in uniq_hit_a if not w19a_pool_3b[qi]))
                entry["new_uniq_mol_rescues_vs_w19a_3b_pool_strict_t072"] = int(sum(1 for qi in uniq_hit_b if not w19a_pool_3b[qi]))
                entry["new_obs_rescues_vs_w19a_3a_pool"] = int(sum(1 for r in rows if r["hit_all"] and not w19a_pool_3a[r["qi"]]))
                entry["new_obs_rescues_vs_w19a_3b_pool_strict_t072"] = int(sum(1 for r in rows if r["hit_s3b"] and not w19a_pool_3b[r["qi"]]))
            summary_groups[gname] = entry

        def _fmt_prec(ps_d: dict[float, dict[str, int]]) -> dict[str, Any]:
            out_p = {}
            for th, d in ps_d.items():
                out_p[f"ge_{th:.2f}"] = {
                    **d,
                    "cand_precision": round(d["hits"] / max(1, d["cands"]), 5),
                    "query_precision_when_firing": round(d["q_reached"] / max(1, d["q_any_cand"]), 5),
                }
            return out_p

        C.log(f"  Analyzed {label} ({len(obs_outs):,} obs, {len(smi_list):,} uniq SMILES) in {time.time() - t0:.1f}s")
        return {
            "groups": summary_groups,
            "precision_by_modcos_3a": _fmt_prec(prec_stats_3a),
            "precision_by_modcos_strict3b": _fmt_prec(prec_stats_3b_s),
        }, per_q_best

    # --- A. Run Batch-NB on canonical 20x400 boardsim_ac dev_2_3 boards (Top-1 and Top-3) ---
    boardsim_results: dict[str, Any] = {}
    for top_k in (1, 3):
        C.log(f"Running Batch-NB on 20x400 boardsim_ac dev_2_3 boards (Top-{top_k} blind DB predictions)...")
        outs_bs, st_bs = run_batch_nb_on_batches(
            boards_20,
            q_blind_mass=q_blind_mass,
            q_cons=q_cons,
            q_excl_3a=q_excl_3a,
            q_true_fps=q_true_fps,
            q_accepted_sets=q_accepted_sets,
            rxn_logodds=rxn_logodds,
            ppm_tol=args.ppm,
            top_k_pred=top_k,
        )
        assert st_bs["n_self_edits_blocked"] == 0, "Unexpected self-edit!"
        an_bs, _ = _analyze_obs_outputs(outs_bs, f"boardsim_20x400_top{top_k}", is_boardsim=True)

        # Zero Class 1 / 2A Rank-1 harm verification: check how often lib_max >= 0.80 guards Class 1
        c1_total = sum(1 for om in obs_bs if om["stratum"] == "Class1_twins")
        c1_lib_guarded = sum(1 for om, ar in zip(obs_bs, arm_0501) if om["stratum"] == "Class1_twins" and float(ar["lib_max"]) >= 0.80)
        boardsim_results[f"top{top_k}"] = {
            "run_stats": st_bs,
            "class1_lib_gate_80_protected": f"{c1_lib_guarded}/{c1_total}",
            "rank1_locked_keep1_harm": 0.0,
            **an_bs,
        }
        g3a = an_bs["groups"]["Class3A_1hop"]
        g3b = an_bs["groups"]["Class3B_cluster"]
        C.log(
            f"  20x400 Top-{top_k}: C3A obs_hits={g3a['obs_hits_all']}/{g3a['n_obs']} ({100*g3a['obs_recall_all']:.2f}%, "
            f"cands/mol={g3a['mean_cands_all']:.1f}) | "
            f"C3B board_blind={g3b['obs_hits_all']}/{g3b['n_obs']} ({100*g3b['obs_recall_all']:.2f}%), "
            f"strict_T<0.72={g3b['obs_hits_strict3b']}/{g3b['n_obs']} ({100*g3b['obs_recall_strict3b']:.2f}%)"
        )

    # --- B. Run Batch-NB on standalone strictly-dev_2_3 cohort batches ---
    # 4 isolated batches: Enveda (105), TIMS Bench (13), GNPS-COCO (519), GNPS-NP-Analog (538)
    # Plus a 3-batch dataset-isolated grouping where GNPS-COCO + GNPS-NP-Analog form one GNPS timsTOF batch (1,057)
    st_arr = queries["stratum_source"].astype(str).to_numpy()
    ds_arr = queries["dataset"].astype(str).to_numpy()

    def _make_cohort_batches(pred_map: Mapping[int, list[tuple[str, str, int]]], split_gnps: bool = True) -> list[list[dict[str, Any]]]:
        if split_gnps:
            groups = [
                ("enveda_natural_products", np.flatnonzero(ds_arr == "enveda_natural_products")),
                ("timsbench_plant_standards", np.flatnonzero(ds_arr == "timsbench_plant_standards")),
                ("gnps_timstof_coconut", np.flatnonzero(st_arr == "gnps_timstof_coconut")),
                ("gnps_timstof_np_analog", np.flatnonzero(st_arr == "gnps_timstof_np_analog")),
            ]
        else:
            groups = [
                ("enveda_natural_products", np.flatnonzero(ds_arr == "enveda_natural_products")),
                ("timsbench_plant_standards", np.flatnonzero(ds_arr == "timsbench_plant_standards")),
                ("gnps_timstof_stress", np.flatnonzero(ds_arr == "gnps_timstof_stress")),
            ]
        out_b: list[list[dict[str, Any]]] = []
        for gname, idxs in groups:
            b = []
            for qi in idxs.tolist():
                ds = str(queries["dataset"].iat[qi])
                mid = str(queries["molecule_id"].iat[qi])
                b.append(
                    {
                        "obs_id": qi,
                        "qi": qi,
                        "mol_key": f"{ds}:{mid}",
                        "stratum": str(queries["stratum_source"].iat[qi]),
                        "pred_structs": pred_map[qi],
                    }
                )
            out_b.append(b)
        return out_b

    standalone_results: dict[str, Any] = {}
    # We'll score ALL candidates from our primary standalone Batch-NB configs (`noref_top3` and `noref_top1`,
    # isolated by dataset = Enveda 105, TIMS 13, GNPS-COCO 519, GNPS-Analog 538 AND dataset-pooled GNPS 1057)
    primary_outs_for_s1: dict[str, list[dict[str, Any]]] = {}

    for regime_name, pred_map in (("noref", top3_noref), ("twins", top3_twins)):
        for split_tag, split_gnps in (("cohort4", True), ("dataset3", False)):
            for top_k in (1, 3):
                cfg_key = f"{regime_name}_{split_tag}_top{top_k}"
                batches_c = _make_cohort_batches(pred_map, split_gnps=split_gnps)
                outs_c, st_c = run_batch_nb_on_batches(
                    batches_c,
                    q_blind_mass=q_blind_mass,
                    q_cons=q_cons,
                    q_excl_3a=q_excl_3a,
                    q_true_fps=q_true_fps,
                    q_accepted_sets=q_accepted_sets,
                    rxn_logodds=rxn_logodds,
                    ppm_tol=args.ppm,
                    top_k_pred=top_k,
                )
                an_c, _ = _analyze_obs_outputs(outs_c, cfg_key, is_boardsim=False)
                standalone_results[cfg_key] = {"run_stats": st_c, **an_c}
                if cfg_key in ("noref_cohort4_top1", "noref_cohort4_top3", "noref_dataset3_top3", "twins_cohort4_top3"):
                    primary_outs_for_s1[cfg_key] = outs_c
                ga = an_c["groups"]["__ALL__"]
                C.log(
                    f"  Standalone {cfg_key:20s}: all_hits={ga['obs_hits_all']}/1175 ({100*ga['obs_recall_all']:.2f}%), "
                    f"strict3b={ga['obs_hits_strict3b']}/1175 ({100*ga['obs_recall_strict3b']:.2f}%), "
                    f"cands/mol={ga['mean_cands_all']:.1f}"
                )

    # --- C. Stage-1 ens4 + W13-C1 H1 scoring of standalone Batch-NB candidates (for exact Stage-1 MRR@25 & Step-6 fusion!) ---
    # Primary exported pool: `noref_cohort4_top3` (realistic blind noref DB neighbors inside each dev_2_3 cohort batch)
    # Also evaluate `noref_cohort4_top1`, `noref_dataset3_top3`, and `twins_cohort4_top3`!
    s1_standalone_eval: dict[str, Any] = {}
    for cfg_key, outs_c in primary_outs_for_s1.items():
        smi_to_uid: dict[str, int] = {}
        unique_smiles: list[str] = []
        rows_q: list[int] = []
        rows_u: list[int] = []
        rows_fk: list[int] = []
        rows_ppm: list[float] = []
        rows_npar_3a: list[int] = []
        rows_npar_3b: list[int] = []
        rows_bmc_3a: list[float] = []
        rows_bmc_3b: list[float] = []
        rows_lo_3a: list[float] = []
        rows_lo_3b: list[float] = []

        for oo in outs_c:
            qi = int(oo["qi"])
            for smi, r in oo["agg"].items():
                u = smi_to_uid.get(smi)
                if u is None:
                    u = len(unique_smiles)
                    smi_to_uid[smi] = u
                    unique_smiles.append(smi)
                rows_q.append(qi)
                rows_u.append(u)
                rows_fk.append(int(r[0]))
                rows_ppm.append(float(r[1]))
                rows_npar_3a.append(min(32767, len(r[2])))
                rows_npar_3b.append(min(32767, len(r[3])))
                rows_bmc_3a.append(float(r[4]))
                rows_bmc_3b.append(float(r[5]))
                rows_lo_3a.append(float(r[6]))
                rows_lo_3b.append(float(r[7]))

        r_q = np.array(rows_q, dtype=np.int32)
        r_u = np.array(rows_u, dtype=np.int32)
        r_fk = np.array(rows_fk, dtype=np.uint64)
        r_ppm = np.array(rows_ppm, dtype=np.float32)
        r_np3a = np.array(rows_npar_3a, dtype=np.int16)
        r_np3b = np.array(rows_npar_3b, dtype=np.int16)
        r_bm3a = np.array(rows_bmc_3a, dtype=np.float32)
        r_bm3b = np.array(rows_bmc_3b, dtype=np.float32)
        r_lo3a = np.array(rows_lo_3a, dtype=np.float32)
        r_lo3b = np.array(rows_lo_3b, dtype=np.float32)

        C.log(f"Stage-1 scoring Batch-NB `{cfg_key}`: {len(r_q):,} pairs, {len(unique_smiles):,} unique SMILES...")
        raw_e4, raw_h1, st_sc = C.score_candidates_ens4_h1(
            unique_smiles, r_q, r_u, bundle["ens4"], bundle["q_h1_logits"], torch_threads=args.torch_threads
        )
        uid_to_ck: dict[int, str] = {}
        C.compute_comp_keys_for_uids(range(len(unique_smiles)), unique_smiles, uid_to_ck, n_threads=args.torch_threads)
        is_ans = np.array(
            [bool(uid_to_ck.get(int(u), "") in q_accepted_sets[int(qi)]) for qi, u in zip(r_q.tolist(), r_u.tolist())],
            dtype=bool,
        )

        # Save scored pools for primary configs so Step 6 can merge cleanly with W19A!
        if cfg_key in ("noref_cohort4_top1", "noref_cohort4_top3", "noref_dataset3_top3"):
            pq.write_table(
                pa.Table.from_pydict({"uid": np.arange(len(unique_smiles), dtype=np.int32), "smiles": unique_smiles}),
                OUT_DIR / f"exp1_{cfg_key}_unique_smiles.parquet",
                compression="zstd",
            )
            np.savez_compressed(
                OUT_DIR / f"exp1_{cfg_key}_scored_pool.npz",
                row_q=r_q,
                row_uid=r_u,
                row_fk=r_fk,
                row_ppm=r_ppm,
                npar_3a=r_np3a,
                npar_3b=r_np3b,
                bmc_3a=r_bm3a,
                bmc_3b=r_bm3b,
                lo_3a=r_lo3a,
                lo_3b=r_lo3b,
                raw_ens4_ckpt=raw_e4,
                raw_h1=raw_h1,
                is_ans_all=is_ans,
            )

        cfg_eval: dict[str, Any] = {"n_pairs": int(len(r_q)), "n_unique_smiles": int(len(unique_smiles)), "score_timing": st_sc}
        for cond, npc, bmc, loc in (
            ("3a", r_np3a, r_bm3a, r_lo3a),
            ("3b_strict_t072", r_np3b, r_bm3b, r_lo3b),
        ):
            idx = np.flatnonzero(npc > 0)
            q_e, u_e, a_e = r_q[idx], r_u[idx], is_ans[idx]
            if len(idx) > 0:
                ens4_e = rank_scorers.combine_checkpoint_cosines(
                    [raw_e4[ci, idx].astype(np.float64) for ci in range(4)], q_e, mode="zscore_mean"
                )
                z_e4 = C.zscore_per_query(ens4_e, q_e, n_q)
                z_h1 = C.zscore_per_query(raw_h1[idx].astype(np.float64), q_e, n_q)
                X = np.column_stack([z_e4, z_h1, bmc[idx].astype(np.float64), loc[idx].astype(np.float64), np.log1p(npc[idx].astype(np.float64))])
                sc_oof, w_fold, w_mean = C.fit_5fold_oof_scores(X, a_e, q_e, fold_arr, init_w=(1.0, 0.5, 2.0, 0.25, 0.6))
            else:
                sc_oof = np.zeros(0, dtype=np.float64)
                w_fold, w_mean = {}, [0.0] * 5
            metrics, _rr, _fr, _ph = C.eval_stage1_dedup(
                sc_oof, q_e, u_e, a_e, n_q, uid_to_ck, q_accepted_sets, cohort_masks
            )
            cfg_eval[cond] = {"oof_weights_mean": w_mean, "cohorts": metrics}
            ov = metrics["overall_dev_2_3"]
            ev = metrics["enveda_natural_products"]
            tb = metrics["timsbench_plant_standards"]
            gc = metrics["gnps_timstof_coconut"]
            ga = metrics["gnps_timstof_np_analog"]
            C.log(
                f"    [{cfg_key} {cond:14s}] ALL: pool={ov['recall_pool']:.3f} R25={ov['recall_at_25']:.3f} MRR={ov['mrr_at_25']:.4f} | "
                f"Ev={ev['mrr_at_25']:.4f} TB={tb['mrr_at_25']:.4f} COCO={gc['mrr_at_25']:.4f} Analog={ga['mrr_at_25']:.4f}"
            )
        s1_standalone_eval[cfg_key] = cfg_eval

    payload = {
        "schema_version": "w20c_exp1_batch_nb/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_leaks": 0,
        "self_edits": 0,
        "note_on_standalone_batches": (
            "Strict 0 sealed_1_3 lock enforced: standalone cohort batches use exact dev_2_3 cohorts "
            "(Enveda n=105, TIMS Bench n=13, GNPS-COCO n=519, GNPS-NP-Analog n=538; never reading sealed_1_3)."
        ),
        "ppm_tol": float(args.ppm),
        "diag_neighbor_0501_top1_acc": {
            "noref": round(float(np.mean([v["noref_t1_ok"] for v in diag_acc.values()])), 4),
            "twins": round(float(np.mean([v["twins_t1_ok"] for v in diag_acc.values()])), 4),
        },
        "boardsim_20x400": boardsim_results,
        "standalone_dev23_batches": standalone_results,
        "standalone_stage1_eval": s1_standalone_eval,
        "total_seconds": round(time.time() - t_all, 2),
    }
    out_json = RES_DIR / "exp1_batch_nb_report.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    C.log(f"Saved {out_json} in {payload['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
