"""Task 2B: Refresh Condition B `a2_local_loss` bucket counts from `reach_v3` (0.16)
to `reach_v3_p12_hygiene_metasci` (0.12 + #51a/#51b + #54) on dev04 (0-CU CPU, zero CASMI reads).

Computes exact 5-fold OOF Condition B placement buckets across dev04 (`enveda_0_4`,
`timsbench`, `public_natural_products`, `np_0_4`, `gnps_timstof_stress`, `noref` & `twins`):
  - `placed_top3` (ranks 1..3)
  - `placed_4_25` (ranks 4..25)
  - `in_live_pool_not_placed` (generated in Stage-2 live pool, rejected by specialist/placement)
  - `wrong_formula` (true formula absent from Stage-1 Top-2; reported for both legacy cube & live w5_ppm)
  - `not_in_live_pool_right_formula` (split into `cut_before_shortlist` vs `not_generated` on timsTOF)
Also checks whether `#54` MetaSci (`metasci_clean.parquet`, 542 IK14s) adds any new Stage-1
grounded parents for the remaining `not_generated` timsTOF molecules.
"""
from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
SCORE_CACHE = INPUTS / "track2_reach_v2/score_cache"
E180_PATH = INPUTS / "isomer_rank/e180_only_keys.npy"
METASCI_PATH = INPUTS / "track1_w9g_metasci_timstof/metasci_clean.parquet"
NOT_GEN_PROFILE = ROOT / "pipeline/results/track2_mmp2_neg_grounding/not_generated_profile.json"
W9E_51A_REPORT = ROOT / "pipeline/results/track2_w9e_formula_reach/51a_e180_parents_report.json"

ALL_DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
MODES = ("noref", "twins")

REACH_V3_P16_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.16, prob_threshold_slot2=0.16,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
    tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
)

REACH_V3_P12_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
    tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_e180() -> set[str]:
    arr = np.load(E180_PATH, allow_pickle=False)
    return {k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr}


def _load_phase2_module():
    p = ROOT / "pipeline/results/track2_reach_v3_placement/run_phase2_eval.py"
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_e180_parent_only(row: dict[str, Any], e180: set[str]) -> bool:
    bpk = str(row.get("best_parent_key") or "")
    if bpk not in e180:
        return False
    if bool(row.get("has_regio")) or bool(row.get("has_glyco_core")) or bool(row.get("has_mmp_seed")):
        return False
    return True


def _filter_items_e180(items: list[dict[str, Any]], e180: set[str]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        keepA = [i for i, g in enumerate(it["novA"]) if not _is_e180_parent_only(g, e180)]
        keepB = [i for i, g in enumerate(it["novB"]) if not _is_e180_parent_only(g, e180)]
        novA = [it["novA"][i] for i in keepA]
        novB = [it["novB"][i] for i in keepB]
        XA = it["XA"][keepA] if len(keepA) else np.zeros((0, it["XA"].shape[1]), dtype=np.float64)
        XB = it["XB"][keepB] if len(keepB) else np.zeros((0, it["XB"].shape[1]), dtype=np.float64)
        yB = it["yB"][keepB] if len(keepB) else np.zeros(0, dtype=np.float64)
        it2 = dict(it)
        it2.update({"novA": novA, "novB": novB, "XA": XA, "XB": XB, "yB": yB})
        out.append(it2)
    return out


def _compute_buckets(
    items: list[dict[str, Any]],
    res: dict[str, Any],
    truth: dict[str, set[str]],
    wf_legacy: set[str],
    wf_w5: set[str],
    cut_before_sl: set[str],
    not_gen_known: set[str],
    ds_filter: set[str],
    fold_ok: set[str],
) -> dict[str, Any]:
    n = 0
    placed_top3 = 0
    placed_4_25 = 0
    in_live_not_placed = 0
    wf_leg_cnt = 0
    wf_w5_cnt = 0
    not_in_live_right_f = 0
    cut_sl_cnt = 0
    not_gen_cnt = 0
    mrr25_sum = 0.0
    mrr25_condA_harm = 0.0
    n_admitted_B = 0

    admB_by_mid = {str(m): rows for m, rows in zip(res["mid"], res["admB"])}
    for it in items:
        if it["dataset"] not in ds_filter:
            continue
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        n += 1
        tkeys = truth.get(mid, set())
        outB = admB_by_mid[mid]
        n_admitted_B += sum(1 for r in outB if bool(r.get("is_generated", False)))

        # Check placement rank in Condition B top-25
        hit_rank = None
        for rnk, r in enumerate(outB[:25], 1):
            if str(r.get("key", "")) in tkeys:
                hit_rank = rnk
                break
        if hit_rank is not None:
            mrr25_sum += 1.0 / hit_rank
            if hit_rank <= 3:
                placed_top3 += 1
            else:
                placed_4_25 += 1
            continue

        # Not placed in top 25: check if answer is in Stage-2 live pool (novB)
        in_live = any(str(g.get("key", "")) in tkeys for g in it["novB"])
        if in_live:
            in_live_not_placed += 1
        else:
            if mid in wf_legacy:
                wf_leg_cnt += 1
            else:
                not_in_live_right_f += 1
                if mid in cut_before_sl:
                    cut_sl_cnt += 1
                elif mid in not_gen_known:
                    not_gen_cnt += 1
            if mid in wf_w5:
                wf_w5_cnt += 1

    total_placed = placed_top3 + placed_4_25
    return {
        "n": n,
        "placed_top3": placed_top3,
        "placed_4_25": placed_4_25,
        "total_placed_top25": total_placed,
        "hit25_rate": round(total_placed / max(1, n), 4),
        "mrr25_B": round(mrr25_sum / max(1, n), 6),
        "mean_admitted_B": round(n_admitted_B / max(1, n), 4),
        "in_live_pool_not_placed": in_live_not_placed,
        "not_in_live_pool_total": n - total_placed - in_live_not_placed,
        "wrong_formula_legacy_cube": wf_leg_cnt,
        "wrong_formula_live_w5_ppm": wf_w5_cnt,
        "not_in_live_right_formula_legacy": not_in_live_right_f,
        "cut_before_shortlist_known": cut_sl_cnt,
        "not_generated_known": not_gen_cnt,
    }


def _check_metasci_parent_overlap(not_gen_profile: dict[str, Any]) -> dict[str, Any]:
    """Check whether any of the 542 MetaSci IK14s share a 1-step vnp1 delta with the 21 not_generated timsTOF targets."""
    if not METASCI_PATH.is_file():
        return {"metasci_available": False}
    mdf = pq.read_table(METASCI_PATH).to_pandas()
    cols = set(mdf.columns)
    key_col = "molecule_key" if "molecule_key" in cols else ("metric_key" if "metric_key" in cols else "inchikey14")
    smi_col = "normalized_smiles" if "normalized_smiles" in cols else ("smiles" if "smiles" in cols else "canonical_smiles")
    unique_m = mdf.drop_duplicates(subset=[key_col])
    from rdkit import Chem
    metasci_fks: dict[int, list[tuple[str, str]]] = {}
    for r in unique_m.itertuples(index=False):
        k = str(getattr(r, key_col))
        s = str(getattr(r, smi_col))
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        c = VNG._mol_neutral_counts(m)
        if c is None or not rules.valid(c.reshape(1, -1))[0]:
            continue
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        metasci_fks.setdefault(fk, []).append((k, s))

    hits = []
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        for d in not_gen_profile["datasets"][ds].get("details", []):
            mid = str(d["molecule_id"])
            tsmi = str(d["smiles"])
            tkeys = set(d.get("truth_keys", []))
            t_ik14s = {k[:14] for k in tkeys}
            tm = Chem.MolFromSmiles(tsmi)
            if tm is None:
                continue
            tc = VNG._mol_neutral_counts(tm)
            if tc is None:
                continue
            for delta in VNG.UNIQUE_DELTAS:
                pfk = VNG.parent_formula_key(tc, delta)
                if pfk is None or pfk not in metasci_fks:
                    continue
                for pk, psmi in metasci_fks[pfk]:
                    if pk in tkeys or pk[:14] in t_ik14s:
                        continue
                    pmol = VNG._prepare_parent_mol(psmi)
                    if pmol is None:
                        continue
                    for rxn in VNG.REACTIONS_BY_DELTA[delta]:
                        for prod_smi in VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=32):
                            from pipeline.formula_to_isomer import structures
                            try:
                                ck = structures.competition_key(prod_smi)
                            except Exception:
                                continue
                            if ck in tkeys or ck[:14] in t_ik14s:
                                hits.append({
                                    "dataset": ds,
                                    "molecule_id": mid,
                                    "metasci_parent_key": pk,
                                    "reaction": rxn.name,
                                })
                                break
    return {
        "metasci_available": True,
        "n_metasci_spectra": int(len(mdf)),
        "n_metasci_unique_keys": int(len(unique_m)),
        "n_not_generated_timstof_1step_vnp1_hits": len({h["molecule_id"] for h in hits}),
        "hits": hits,
    }


def main() -> None:
    t0 = time.time()
    e180 = _load_e180()
    R = _load_phase2_module()
    st = R.load_static(SCORE_CACHE)

    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)

    # Load wrong_formula sets (legacy cube vs live w5_ppm) and cut_before_sl / not_generated
    cand_df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "formula_rank", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)

    ans_fk: dict[str, int] = {}
    for ds in ALL_DEV_DATASETS:
        ans_path = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))[-1]
        adf = pq.read_table(ans_path, columns=["case_id", "answer_smiles"]).to_pandas()
        from rdkit import Chem
        for r in adf.itertuples(index=False):
            m = Chem.MolFromSmiles(str(r.answer_smiles))
            if m is not None:
                c = VNG._mol_neutral_counts(m)
                if c is not None and rules.valid(c.reshape(1, -1))[0]:
                    ans_fk[str(r.case_id)] = int(rules.pack_keys(c.reshape(1, -1))[0])

    wf_legacy: set[str] = set()
    wf_w5: set[str] = set()
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        tfk = ans_fk.get(mid_s, -1)
        gb = g[~g["is_answer"].astype(bool)]
        if gb.empty:
            wf_legacy.add(mid_s)
            wf_w5.add(mid_s)
            continue
        t2_leg = [int(x) for x in gb.groupby("formula_key", sort=False)["formula_rank"].min().sort_values().index[:2]]
        t2_w5 = [int(x) for x in gb.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False).index[:2]]
        if tfk not in t2_leg:
            wf_legacy.add(mid_s)
        if tfk not in t2_w5:
            wf_w5.add(mid_s)

    not_gen_prof = json.loads(NOT_GEN_PROFILE.read_text(encoding="utf-8"))
    cut_before_sl: set[str] = set()
    not_gen_known: set[str] = set()
    for ds, drec in not_gen_prof["datasets"].items():
        cut_before_sl.update(drec.get("cut_before_shortlist_mids", []))
        not_gen_known.update(drec.get("not_generated_mids", []))

    metasci_check = _check_metasci_parent_overlap(not_gen_prof)
    _log(f"MetaSci 1-step vnp1 parent overlap on 21 not_generated timsTOF: {metasci_check}")

    slices = {
        "enveda_0_4": {"enveda_natural_products"},
        "timsbench": {"timsbench_plant_standards"},
        "public_natural_products": {"public_natural_products"},
        "np_0_4": set(NP_DATASETS),
        "gnps_timstof_stress": {"gnps_timstof_stress"},
        "dev_0_4": set(ALL_DEV_DATASETS),
    }

    report: dict[str, Any] = {
        "title": "Refreshed Condition B a2_local_loss buckets: reach_v3 (0.16) -> reach_v3_p12_hygiene_metasci (0.12 + #51a/#51b + #54)",
        "casmi_files_read": 0,
        "policies": {
            "reach_v3_p16": asdict(REACH_V3_P16_POLICY),
            "reach_v3_p12_hygiene": asdict(REACH_V3_P12_POLICY),
        },
        "metasci_parent_check": metasci_check,
        "hygiene_notes": {
            "51a_e180_exclusion": "Removes 180,650 e180-only parents from RefParentIndex (0 Cond B hits lost; +2/-0 Stage-1 parent-cap rescue on public_natural_products, +0 on Enveda/TIMS Bench).",
            "51b_novel_formula_rescue": "Zero triggers on unmasked dev04 Cond A/B (true formulas present in index); rescues 195/378 (51.59%) Stage-1 IK14 under Leave-Formula-Out Cond C >400 Da.",
            "54_metasci_overlay": "846 timsTOF Pro 2 spectra / 542 IK14s; Condition A +0.0042 enveda_0_4, 0 Cond B answer leaks (truth hidden).",
        },
        "modes": {},
    }

    fold_ok = set(
        molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str)
    )
    for mode in MODES:
        _log(f"=== Running 5-fold OOF for mode={mode} ===")
        items_base = R.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        items_hyg = _filter_items_e180(items_base, e180)

        pA_base, pB_base, diag_base = R.run_oof(items_base, LIR.FEATURE_SCHEMA_V1)
        pA_hyg, pB_hyg, diag_hyg = R.run_oof(items_hyg, LIR.FEATURE_SCHEMA_V1)

        res_p16 = R.apply_policy(items_base, pA_base, pB_base, REACH_V3_P16_POLICY)
        res_p12_hyg = R.apply_policy(items_hyg, pA_hyg, pB_hyg, REACH_V3_P12_POLICY)

        mode_out: dict[str, Any] = {
            "oof_auroc_p16": round(float(diag_base["mean_np_auroc"]), 4),
            "oof_auroc_p12_hyg": round(float(diag_hyg["mean_np_auroc"]), 4),
            "slices": {},
        }
        for sname, dset in slices.items():
            b_p16 = _compute_buckets(items_base, res_p16, truth, wf_legacy, wf_w5, cut_before_sl, not_gen_known, dset, fold_ok)
            b_p12 = _compute_buckets(items_hyg, res_p12_hyg, truth, wf_legacy, wf_w5, cut_before_sl, not_gen_known, dset, fold_ok)
            delta = {
                "d_placed_top3": b_p12["placed_top3"] - b_p16["placed_top3"],
                "d_placed_4_25": b_p12["placed_4_25"] - b_p16["placed_4_25"],
                "d_total_placed_top25": b_p12["total_placed_top25"] - b_p16["total_placed_top25"],
                "d_in_live_not_placed": b_p12["in_live_pool_not_placed"] - b_p16["in_live_pool_not_placed"],
                "d_mrr25_B": round(b_p12["mrr25_B"] - b_p16["mrr25_B"], 6),
                "d_hit25_rate": round(b_p12["hit25_rate"] - b_p16["hit25_rate"], 4),
            }
            mode_out["slices"][sname] = {
                "reach_v3_p16": b_p16,
                "reach_v3_p12_hygiene_metasci": b_p12,
                "delta": delta,
            }
        report["modes"][mode] = mode_out

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT_DIR / "a2_local_loss_refreshed.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} ({report['elapsed_sec']}s)")
    for sname in ("enveda_0_4", "timsbench", "np_0_4", "gnps_timstof_stress"):
        s = report["modes"]["noref"]["slices"][sname]
        b16, b12, d = s["reach_v3_p16"], s["reach_v3_p12_hygiene_metasci"], s["delta"]
        print(
            f"[noref {sname:20s}] placed={b16['total_placed_top25']}->{b12['total_placed_top25']} ({d['d_total_placed_top25']:+d}) | "
            f"in_live_unplaced={b16['in_live_pool_not_placed']}->{b12['in_live_pool_not_placed']} | "
            f"wf_leg={b12['wrong_formula_legacy_cube']} wf_w5={b12['wrong_formula_live_w5_ppm']} | "
            f"mrr25_B={b16['mrr25_B']:.4f}->{b12['mrr25_B']:.4f} ({d['d_mrr25_B']:+.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
