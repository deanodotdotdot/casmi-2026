"""Forensic molecule-by-molecule head-to-head analyzer for Wave 18D public-notebook audit.

Computes exact organizer-metric (RDKit 2026.03.3 tautomer-canonicalized IK14 + heavy-atom
composition gate) MRR@25, Hit@1/3/5/25, paired bootstrap 95% CIs, W/L/T counts, stage-by-stage
public-0.532 waterfall, formula/pool/reranking decomposition, molecular property slices,
top-20/top-10 flip diagnoses, dev04-only complementarity fusion (ZERO fitting on CASMI!),
and BoardSim `m7_probes` virtual-board scoring across Class 1 / Class 2A / Class 2B / Class 3.

Outputs structured JSON records under `pipeline/results/w18d_public_nb_audit/records/`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation.organizer_identity import (
    canonicalize_smiles_to_ik14,
    check_rdkit,
    heavy_atom_composition,
)

RDLogger.DisableLog("rdApp.*")

EVAL_ROOT = Path("build/w18d_public_nb_audit/eval_sets")
PREDS_ROOT = Path("build/w18d_public_nb_audit/preds/preds")
RESULTS_ROOT = Path("build/w18d_public_nb_audit/preds/results")
RECORDS_DIR = Path("pipeline/results/w18d_public_nb_audit/records")
BOARDSIM_MANIFEST = Path("/home/dean/mass-spec/build/eval_boardsim_ac/timstof_np_expanded.parquet")

_CANON_CACHE: dict[str, str | None] = {}
_COMP_CACHE: dict[str, tuple | None] = {}
_FORM_CACHE: dict[str, str | None] = {}


def canon_ik14(s: str) -> str | None:
    if s not in _CANON_CACHE:
        _CANON_CACHE[s] = canonicalize_smiles_to_ik14(s)
    return _CANON_CACHE[s]


def heavy_comp(s: str):
    if s not in _COMP_CACHE:
        _COMP_CACHE[s] = heavy_atom_composition(s)
    return _COMP_CACHE[s]


def mol_formula(s: str) -> str | None:
    if s not in _FORM_CACHE:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        _FORM_CACHE[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    return _FORM_CACHE[s]


def load_ground_truth(ds_name: str) -> dict[str, dict]:
    eval_dir = EVAL_ROOT / ds_name
    gt = pd.read_parquet(eval_dir / "ground_truth.parquet")
    sample = pd.read_csv(eval_dir / "sample_submission.csv", dtype=str)
    q = pd.read_parquet(eval_dir / "test.parquet")

    # Query-level properties per molecule
    q_meta: dict[str, dict] = {}
    for mid, grp in q.groupby("molecule_id", sort=False):
        pols = set(grp["ionization_mode"].dropna().astype(str).str.lower())
        has_pos = any("pos" in p for p in pols)
        has_neg = any("neg" in p for p in pols)
        pol = "dual" if (has_pos and has_neg) else ("pos" if has_pos else ("neg" if has_neg else "unknown"))
        adducts = sorted(set(grp["adduct"].dropna().astype(str)))
        q_meta[str(mid)] = {
            "n_scans": int(len(grp)),
            "polarity": pol,
            "adducts": adducts,
            "primary_adduct": str(grp["adduct"].value_counts().index[0]) if len(grp["adduct"].dropna()) else "unknown",
        }

    out: dict[str, dict] = {}
    for mid, grp in gt.groupby("molecule_id", sort=False):
        smis = []
        for col in ("answer_smiles", "primary_smiles", "smiles"):
            if col in grp.columns:
                for v in grp[col].dropna():
                    for p in str(v).split(","):
                        p = p.strip()
                        if p:
                            smis.append(p)
        acc_ik = {k for k in (canon_ik14(s) for s in smis) if k}
        acc_comp = {c for c in (heavy_comp(s) for s in smis) if c}
        acc_form = {f for f in (mol_formula(s) for s in smis) if f}
        for col in ("metric_key", "plain_ik14", "accepted_keys_csv"):
            if col in grp.columns:
                for v in grp[col].dropna():
                    for p in str(v).split(","):
                        p = p.strip()
                        if p:
                            acc_ik.add(p)
        r0 = grp.iloc[0]
        mass = float(r0["exact_mass"]) if ("exact_mass" in r0 and pd.notna(r0["exact_mass"])) else (
            float(r0["neutral_mass"]) if ("neutral_mass" in r0 and pd.notna(r0["neutral_mass"])) else float("nan")
        )
        qm = q_meta.get(str(mid), {"n_scans": 0, "polarity": "none", "adducts": [], "primary_adduct": "none"})
        out[str(mid)] = {
            "molecule_id": str(mid),
            "answer_smiles": smis[0] if smis else "",
            "accept_ik14": acc_ik,
            "accept_comp": acc_comp,
            "accept_formula": acc_form,
            "exact_mass": mass,
            "in_coconut": bool(r0["in_coconut"]) if ("in_coconut" in r0 and pd.notna(r0["in_coconut"])) else False,
            "pubchem_only": bool(r0["pubchem_only"]) if ("pubchem_only" in r0 and pd.notna(r0["pubchem_only"])) else False,
            "fold": str(r0["fold"]) if ("fold" in r0 and pd.notna(r0["fold"])) else "",
            **qm,
        }
    # Ensure all denominator ids exist
    for mid in sample["molecule_id"].astype(str):
        if mid not in out:
            out[mid] = {
                "molecule_id": mid,
                "answer_smiles": "",
                "accept_ik14": set(),
                "accept_comp": set(),
                "accept_formula": set(),
                "exact_mass": float("nan"),
                "in_coconut": False,
                "pubchem_only": False,
                "fold": "",
                "n_scans": 0,
                "polarity": "none",
                "adducts": [],
                "primary_adduct": "none",
            }
    return out


def score_submission_per_mol(sub_csv: Path, gt_map: dict[str, dict], mol_ids: list[str]) -> dict[str, dict]:
    df = pd.read_csv(sub_csv, dtype=str, keep_default_na=False)
    preds = {str(m): [x.strip() for x in str(s).split(";") if x.strip()][:25] for m, s in zip(df["molecule_id"], df["smiles"])}
    res: dict[str, dict] = {}
    for mid in mol_ids:
        g = gt_map[mid]
        guesses = preds.get(mid, [])
        acc_ik = g["accept_ik14"]
        acc_comp = g["accept_comp"]
        acc_form = g["accept_formula"]
        hit_rank = None
        form_rank = None
        top1_form = mol_formula(guesses[0]) if guesses else None
        top1_ik = canon_ik14(guesses[0]) if guesses else None
        for r, smi in enumerate(guesses, 1):
            c = heavy_comp(smi)
            if form_rank is None and (c in acc_comp or (mol_formula(smi) in acc_form)):
                form_rank = r
            if hit_rank is None and (not acc_comp or c in acc_comp) and canon_ik14(smi) in acc_ik:
                hit_rank = r
        mrr = (1.0 / hit_rank) if hit_rank is not None else 0.0
        res[mid] = {
            "mrr": mrr,
            "rank": hit_rank,
            "formula_rank": form_rank,
            "n_guesses": len(guesses),
            "top1_smiles": guesses[0] if guesses else "",
            "top1_ik14": top1_ik or "",
            "top1_formula": top1_form or "",
            "guesses": guesses,
        }
    return res


def paired_summary(
    a_scores: dict[str, dict],
    b_scores: dict[str, dict],
    mol_ids: list[str],
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict:
    """Compute paired metrics for A (Public) minus B (Ours) over `mol_ids`."""
    n = len(mol_ids)
    if n == 0:
        return {"n": 0}
    am = np.array([a_scores[m]["mrr"] for m in mol_ids], dtype=np.float64)
    bm = np.array([b_scores[m]["mrr"] for m in mol_ids], dtype=np.float64)
    diff = am - bm

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))

    def _stats(sc: dict[str, dict]) -> dict:
        ranks = [sc[m]["rank"] for m in mol_ids]
        franks = [sc[m]["formula_rank"] for m in mol_ids]
        return {
            "mrr25": round(float(np.mean([sc[m]["mrr"] for m in mol_ids])), 6),
            "hit1": round(sum(1 for r in ranks if r == 1) / n, 6),
            "hit3": round(sum(1 for r in ranks if r is not None and r <= 3) / n, 6),
            "hit5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 6),
            "hit25": round(sum(1 for r in ranks if r is not None and r <= 25) / n, 6),
            "form_hit1": round(sum(1 for r in franks if r == 1) / n, 6),
            "form_hit5": round(sum(1 for r in franks if r is not None and r <= 5) / n, 6),
            "form_hit25": round(sum(1 for r in franks if r is not None and r <= 25) / n, 6),
        }

    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(n - wins - losses)

    # Shared-Top25 pure reranking (molecules where BOTH have answer in Top-25)
    both25 = [m for m in mol_ids if a_scores[m]["rank"] is not None and b_scores[m]["rank"] is not None]
    pub_only25 = [m for m in mol_ids if a_scores[m]["rank"] is not None and b_scores[m]["rank"] is None]
    our_only25 = [m for m in mol_ids if a_scores[m]["rank"] is None and b_scores[m]["rank"] is not None]
    neither25 = [m for m in mol_ids if a_scores[m]["rank"] is None and b_scores[m]["rank"] is None]

    # Exact decomposition of total MRR delta = recall_delta + rerank_delta!
    recall_pub_contrib = float(sum(a_scores[m]["mrr"] for m in pub_only25)) / n
    recall_our_contrib = float(sum(b_scores[m]["mrr"] for m in our_only25)) / n
    rerank_shared_contrib = float(sum(a_scores[m]["mrr"] - b_scores[m]["mrr"] for m in both25)) / n

    return {
        "n": n,
        "public": _stats(a_scores),
        "ours": _stats(b_scores),
        "delta_mrr25": round(float(diff.mean()), 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "delta_hit1": round((_stats(a_scores)["hit1"] - _stats(b_scores)["hit1"]), 6),
        "delta_hit3": round((_stats(a_scores)["hit3"] - _stats(b_scores)["hit3"]), 6),
        "delta_hit5": round((_stats(a_scores)["hit5"] - _stats(b_scores)["hit5"]), 6),
        "delta_hit25": round((_stats(a_scores)["hit25"] - _stats(b_scores)["hit25"]), 6),
        "wins_public": wins,
        "losses_public": losses,
        "ties": ties,
        "decomposition": {
            "n_both_top25": len(both25),
            "n_pub_only_top25": len(pub_only25),
            "n_our_only_top25": len(our_only25),
            "n_neither_top25": len(neither25),
            "shared_top25_mrr_public": round(float(np.mean([a_scores[m]["mrr"] for m in both25])), 6) if both25 else None,
            "shared_top25_mrr_ours": round(float(np.mean([b_scores[m]["mrr"] for m in both25])), 6) if both25 else None,
            "mrr_delta_from_pub_only_recall": round(recall_pub_contrib, 6),
            "mrr_delta_from_our_only_recall": round(-recall_our_contrib, 6),
            "mrr_delta_net_recall": round(recall_pub_contrib - recall_our_contrib, 6),
            "mrr_delta_shared_reranking": round(rerank_shared_contrib, 6),
        },
    }


def slice_metrics(a_scores: dict[str, dict], b_scores: dict[str, dict], gt_map: dict[str, dict], mol_ids: list[str]) -> dict:
    def _mass_bucket(m: float) -> str:
        if not math.isfinite(m):
            return "unknown"
        if m < 300:
            return "<300"
        if m < 450:
            return "300-450"
        if m < 650:
            return "450-650"
        return ">650"

    def _scan_bucket(k: int) -> str:
        if k <= 1:
            return "1"
        if k <= 3:
            return "2-3"
        return "4+"

    def _adduct_bucket(a: str) -> str:
        if a in ("[M+H]+", "[M-H]-", "[M+NH4]+", "[M+CH2O2-H]-", "[M+Cl]-"):
            return a
        if a in ("[M+Na]+", "[M+K]+"):
            return "alkali_Na_K"
        if "H2O" in a:
            return "water_loss"
        return "other"

    groups = {
        "mass": defaultdict(list),
        "polarity": defaultdict(list),
        "scan_count": defaultdict(list),
        "primary_adduct": defaultdict(list),
        "annotation_regime": defaultdict(list),
    }
    for mid in mol_ids:
        g = gt_map[mid]
        groups["mass"][_mass_bucket(g["exact_mass"])].append(mid)
        groups["polarity"][g["polarity"]].append(mid)
        groups["scan_count"][_scan_bucket(g["n_scans"])].append(mid)
        groups["primary_adduct"][_adduct_bucket(g["primary_adduct"])].append(mid)
        reg = "pubchem_only" if g["pubchem_only"] else ("coconut_np" if g["in_coconut"] else "other_annot")
        groups["annotation_regime"][reg].append(mid)

    out = {}
    for axis, buckets in groups.items():
        out[axis] = {}
        for bname, mids in sorted(buckets.items()):
            if len(mids) >= 3:
                out[axis][bname] = paired_summary(a_scores, b_scores, mids, n_boot=2000)
    return out


def rrf_fuse_lists(pub_g: list[str], our_g: list[str], w_pub: float, k: float = 4.0) -> list[str]:
    sc: dict[str, float] = {}
    smi_of: dict[str, str] = {}
    for r, s in enumerate(pub_g, 1):
        ik = canon_ik14(s) or s
        sc[ik] = sc.get(ik, 0.0) + w_pub / (k + r)
        smi_of.setdefault(ik, s)
    for r, s in enumerate(our_g, 1):
        ik = canon_ik14(s) or s
        sc[ik] = sc.get(ik, 0.0) + (1.0 - w_pub) / (k + r)
        smi_of.setdefault(ik, s)
    order = sorted(sc.keys(), key=lambda x: -sc[x])[:25]
    return [smi_of[x] for x in order]


def eval_complementarity_dev04(a_scores: dict[str, dict], b_scores: dict[str, dict], gt_map: dict[str, dict], mol_ids: list[str]) -> dict:
    """Dev-only (ZERO CASMI!) oracle & simple RRF complementarity check."""
    n = len(mol_ids)
    oracle = float(np.mean([max(a_scores[m]["mrr"], b_scores[m]["mrr"]) for m in mol_ids]))
    pub_m = float(np.mean([a_scores[m]["mrr"] for m in mol_ids]))
    our_m = float(np.mean([b_scores[m]["mrr"] for m in mol_ids]))
    grid = {}
    for w_pub in (0.3, 0.4, 0.5, 0.6, 0.7):
        tot = 0.0
        for mid in mol_ids:
            g = gt_map[mid]
            fused = rrf_fuse_lists(a_scores[mid]["guesses"], b_scores[mid]["guesses"], w_pub=w_pub, k=4.0)
            ap = 0.0
            for r, s in enumerate(fused, 1):
                if (not g["accept_comp"] or heavy_comp(s) in g["accept_comp"]) and canon_ik14(s) in g["accept_ik14"]:
                    ap = 1.0 / r
                    break
            tot += ap
        grid[f"rrf_wpub_{w_pub:.1f}"] = round(tot / max(1, n), 6)
    return {
        "n": n,
        "public_mrr25": round(pub_m, 6),
        "ours_mrr25": round(our_m, 6),
        "oracle_best_of_two": round(oracle, 6),
        "oracle_headroom_over_best": round(oracle - max(pub_m, our_m), 6),
        "rrf_grid": grid,
    }


def diagnose_top_flips(
    ds_name: str,
    mode: str,
    a_scores: dict[str, dict],
    b_scores: dict[str, dict],
    gt_map: dict[str, dict],
    mol_ids: list[str],
    pub_dir: Path,
    our_dir: Path,
) -> dict:
    """Diagnose Top-20 Public wins and Top-10 Ours wins with stage-level attribution."""
    # Load stage snapshots for public pipeline if present
    snap_scores: dict[str, dict[str, int | None]] = {}
    snap_dir = pub_dir / "stage_snapshots"
    if snap_dir.is_dir():
        for sp in sorted(snap_dir.glob("*.csv")):
            ss = score_submission_per_mol(sp, gt_map, mol_ids)
            snap_scores[sp.stem] = {m: ss[m]["rank"] for m in mol_ids}

    # Load our ranked_top50 & formula_ranked to inspect candidate recall & promotion
    our_ranked_p = our_dir / "ranked_top50.parquet"
    our_prom: dict[str, bool] = {}
    our_in50: dict[str, int | None] = {}
    if our_ranked_p.is_file():
        rdf = pd.read_parquet(our_ranked_p)
        for mid, grp in rdf.groupby("molecule_id", sort=False):
            mid = str(mid)
            our_prom[mid] = bool(grp["promoted"].any()) if "promoted" in grp.columns else False
            ks = gt_map.get(mid, {}).get("accept_ik14", set())
            hits = grp[grp["key"].astype(str).isin(ks)]["rank"].tolist()
            our_in50[mid] = int(min(hits)) if hits else None

    # Load public frozen_candidate_evidence for lib_max & source provenance
    pub_libmax: dict[str, float] = {}
    fce_p = pub_dir / "frozen_candidate_evidence.parquet"
    if fce_p.is_file():
        fce = pd.read_parquet(fce_p)
        if "lib_max" in fce.columns:
            pub_libmax = fce.groupby("molecule_id")["lib_max"].max().to_dict()

    rows = []
    for mid in mol_ids:
        dm = a_scores[mid]["mrr"] - b_scores[mid]["mrr"]
        if abs(dm) < 1e-9:
            continue
        g = gt_map[mid]
        pr, orr = a_scores[mid]["rank"], b_scores[mid]["rank"]
        pfr, ofr = a_scores[mid]["formula_rank"], b_scores[mid]["formula_rank"]
        # Determine earliest public stage where true answer reached final rank
        stage_trace = {st: snap_scores[st].get(mid) for st in sorted(snap_scores.keys())}
        # Classify primary root cause
        if dm > 0:
            if orr is None and ofr is None:
                cause = "ours_missed_formula_top25"
            elif orr is None and ofr is not None:
                cause = "ours_missed_isomer_in_top25_despite_formula"
            elif pr == 1 and orr is not None and orr > 1:
                # Check if public stage jumped to rank 1 at a late stage
                base_r = stage_trace.get("01_base0465_plus_dual_neural")
                c2a_r = stage_trace.get("19_c2a_rank1_swap_0531")
                strat_r = stage_trace.get("18_strat_weak_rollback")
                ext_r = stage_trace.get("07_extlib_gnps_massbank")
                npx_r = stage_trace.get("12_npx")
                if strat_r != 1 and c2a_r == 1:
                    cause = "public_c2a_neural_rank1_swap"
                elif ext_r == 1 and base_r != 1:
                    cause = "public_extlib_promotion"
                elif npx_r == 1 and stage_trace.get("11_uniq") != 1:
                    cause = "public_npx_prior_rank1"
                elif base_r == 1:
                    cause = "public_base0465_already_rank1"
                else:
                    cause = "public_reranking_promoted_to_rank1"
            else:
                cause = "public_better_rank_2_25"
        else:
            if pr is None and pfr is None:
                cause = "public_missed_formula_top25"
            elif pr is None and pfr is not None:
                cause = "public_missed_isomer_in_top25_despite_formula"
            else:
                cause = "ours_better_reranking"

        rows.append({
            "molecule_id": mid,
            "delta_mrr": round(dm, 6),
            "pub_rank": pr,
            "our_rank": orr,
            "our_rank_top50": our_in50.get(mid),
            "pub_form_rank": pfr,
            "our_form_rank": ofr,
            "exact_mass": round(g["exact_mass"], 2) if math.isfinite(g["exact_mass"]) else None,
            "polarity": g["polarity"],
            "n_scans": g["n_scans"],
            "in_coconut": g["in_coconut"],
            "pubchem_only": g["pubchem_only"],
            "our_promoted": our_prom.get(mid, False),
            "pub_lib_max": round(float(pub_libmax[mid]), 4) if mid in pub_libmax and pd.notna(pub_libmax[mid]) else None,
            "root_cause": cause,
            "answer_smiles": g["answer_smiles"][:100],
            "our_top1_smiles": b_scores[mid]["top1_smiles"][:100],
            "pub_top1_smiles": a_scores[mid]["top1_smiles"][:100],
            "pub_stage_ranks": {k: v for k, v in stage_trace.items() if k in (
                "01_base0465_plus_dual_neural", "03_v8_mass_docprior_k14", "07_extlib_gnps_massbank",
                "12_npx", "14_e180x", "16_vt0_47m_and_vt_analog", "18_strat_weak_rollback",
                "19_c2a_rank1_swap_0531", "20_neon17_12model_0532_final"
            )},
        })

    pub_wins = sorted([r for r in rows if r["delta_mrr"] > 0], key=lambda x: -x["delta_mrr"])
    our_wins = sorted([r for r in rows if r["delta_mrr"] < 0], key=lambda x: x["delta_mrr"])
    cause_counts_pub = dict(Counter(r["root_cause"] for r in pub_wins))
    cause_counts_our = dict(Counter(r["root_cause"] for r in our_wins))
    return {
        "n_pub_wins": len(pub_wins),
        "n_our_wins": len(our_wins),
        "pub_win_causes": cause_counts_pub,
        "our_win_causes": cause_counts_our,
        "top20_pub_wins": pub_wins[:20],
        "top10_our_wins": our_wins[:10],
    }


def main() -> None:
    check_rdkit()
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--our-profiles", default="w18_c2a_full16_lse,w18c_grand3_lse_dreams_idf")
    args = ap.parse_args()
    our_profiles = [x.strip() for x in args.our_profiles.split(",") if x.strip()]

    # Discover all completed public0532 runs under PREDS_ROOT/public0532/
    pub_root = PREDS_ROOT / "public0532"
    our_root = PREDS_ROOT / "ours"
    assert pub_root.is_dir(), f"Missing {pub_root}"

    # Copy leakage audit if present
    leak_src = RESULTS_ROOT / "leakage_and_coverage_audit.json"
    if leak_src.is_file():
        (RECORDS_DIR / "leakage_and_coverage_audit.json").write_text(leak_src.read_text())

    all_comparisons: dict[str, dict] = {}
    waterfalls: dict[str, list[dict]] = {}
    flips_report: dict[str, dict] = {}
    dev04_comp: dict[str, dict] = {}

    # Cache per-mol scores for BoardSim virtual-board assembly
    score_bank: dict[tuple[str, str, str], dict[str, dict]] = {}  # (system, ds, mode) -> per_mol
    gt_bank: dict[str, dict[str, dict]] = {}

    for pub_run_dir in sorted(pub_root.iterdir()):
        if not pub_run_dir.is_dir() or not (pub_run_dir / "submission.csv").is_file():
            continue
        ds_name, mode = pub_run_dir.name.split("__", 1)
        eval_dir = EVAL_ROOT / ds_name
        sample_ids = pd.read_csv(eval_dir / "sample_submission.csv", dtype=str)["molecule_id"].tolist()
        if ds_name not in gt_bank:
            gt_bank[ds_name] = load_ground_truth(ds_name)
        gt_map = gt_bank[ds_name]

        pub_sc = score_submission_per_mol(pub_run_dir / "submission.csv", gt_map, sample_ids)
        score_bank[("public0532", ds_name, mode)] = pub_sc

        # Stage-by-stage waterfall of public0532
        snap_dir = pub_run_dir / "stage_snapshots"
        wf = []
        if snap_dir.is_dir():
            prev_mrr = None
            for sp in sorted(snap_dir.glob("*.csv")):
                ss = score_submission_per_mol(sp, gt_map, sample_ids)
                mrr = float(np.mean([ss[m]["mrr"] for m in sample_ids]))
                h1 = sum(1 for m in sample_ids if ss[m]["rank"] == 1) / len(sample_ids)
                h25 = sum(1 for m in sample_ids if ss[m]["rank"] is not None) / len(sample_ids)
                wf.append({
                    "stage": sp.stem,
                    "mrr25": round(mrr, 6),
                    "delta_vs_prev": round(mrr - prev_mrr, 6) if prev_mrr is not None else 0.0,
                    "hit1": round(h1, 6),
                    "hit25": round(h25, 6),
                })
                prev_mrr = mrr
        waterfalls[f"{ds_name}__{mode}"] = wf

        # Compare against each of our profiles (supporting clean cohort splits against parent full-dataset run!)
        parent_ds = {
            "casmi2022_p1": "casmi2022",
            "casmi2022_p2": "casmi2022",
            "gnps_dev23_f2": "gnps_boardsim_dev23",
            "gnps_dev23_f3": "gnps_boardsim_dev23",
            "pubnp_f23": "pubnp_dev04",
            "pubnp_f01": "pubnp_dev04",
            "pubnp_f4": "pubnp_dev04",
        }.get(ds_name)
        comp_entry = {}
        for prof in our_profiles:
            our_run_dir = our_root / prof / f"{ds_name}__{mode}"
            if not (our_run_dir / "submission.csv").is_file() and parent_ds:
                our_run_dir = our_root / prof / f"{parent_ds}__{mode}"
            if not (our_run_dir / "submission.csv").is_file():
                continue
            our_sc = score_submission_per_mol(our_run_dir / "submission.csv", gt_map, sample_ids)
            score_bank[(prof, ds_name, mode)] = our_sc
            ps = paired_summary(pub_sc, our_sc, sample_ids)
            ps["slices"] = slice_metrics(pub_sc, our_sc, gt_map, sample_ids)
            # For CASMI 2022 (full or split) and CASMI 2017, also report official exposure slices (READ-ONLY diagnostic!)
            eff_casmi = parent_ds if parent_ds == "casmi2022" else ds_name
            if eff_casmi in ("casmi2022", "casmi2017"):
                eval_sub_root = {
                    "casmi2022": Path("/home/dean/mass-spec/build/evaluation/casmi2022_transfer/8a1062adb114550b/subsets"),
                    "casmi2017": Path("/home/dean/mass-spec/build/evaluation/casmi2017/952185add632ece4/subsets"),
                }[eff_casmi]
                exp_slices = {}
                for sub_name in (
                    "absent_from_train_and_reference",
                    "absent_from_train_reference_massspecgym",
                    "at_least_one_surviving_reference",
                ):
                    sp = eval_sub_root / f"{sub_name}.parquet"
                    if sp.is_file():
                        sub_ids = set(pd.read_parquet(sp)["case_id"].astype(str))
                        m_list = [m for m in sample_ids if m in sub_ids]
                        if m_list:
                            exp_slices[sub_name] = paired_summary(pub_sc, our_sc, m_list, n_boot=5000)
                ps["exposure_slices"] = exp_slices
            elif ds_name == "metasci":
                # Slice MetaSci by whether answer is in our main isomer index (42 vs 5)
                idx_keys_p = Path("/home/dean/mass-spec/build/isomer_index/keys.npy")
                if idx_keys_p.is_file():
                    raw_ik = np.load(idx_keys_p, allow_pickle=True)
                    our_idx_set = {x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in raw_ik}
                    our_idx_mids = [m for m in sample_ids if gt_map[m]["accept_ik14"] & our_idx_set]
                    not_idx_mids = [m for m in sample_ids if not (gt_map[m]["accept_ik14"] & our_idx_set)]
                    if our_idx_mids and not_idx_mids:
                        ps["exposure_slices"] = {
                            "in_our_index": paired_summary(pub_sc, our_sc, our_idx_mids, n_boot=5000),
                            "missing_from_our_index": paired_summary(pub_sc, our_sc, not_idx_mids, n_boot=5000),
                        }
            comp_entry[prof] = ps

            if prof == "w18_c2a_full16_lse":
                flips_report[f"{ds_name}__{mode}"] = diagnose_top_flips(
                    ds_name, mode, pub_sc, our_sc, gt_map, sample_ids, pub_run_dir, our_run_dir
                )
                # Dev-only complementarity check (STRICTLY exclude all CASMI datasets & splits!)
                if eff_casmi not in ("casmi2022", "casmi2017"):
                    dev_ids = [m for m in sample_ids if gt_map[m]["fold"] in ("0", "1", "2", "3", "4", "")]
                    if dev_ids:
                        dev04_comp[f"{ds_name}__{mode}__vs_{prof}"] = eval_complementarity_dev04(pub_sc, our_sc, gt_map, dev_ids)
            elif prof == "w18c_grand3_lse_dreams_idf" and eff_casmi not in ("casmi2022", "casmi2017"):
                dev_ids = [m for m in sample_ids if gt_map[m]["fold"] in ("0", "1", "2", "3", "4", "")]
                if dev_ids:
                    dev04_comp[f"{ds_name}__{mode}__vs_{prof}"] = eval_complementarity_dev04(pub_sc, our_sc, gt_map, dev_ids)

        all_comparisons[f"{ds_name}__{mode}"] = comp_entry

    # BoardSim virtual-board m7_probes composite scoring across available primary-pool molecules!
    # m7_probes empirical board class mix from CURRENT.md:
    #   Class 1 = 12.2%, Class 2A = 43.7%, Class 2B = 14.6%, Class 3 = 29.5%
    boardsim_summary = {}
    if BOARDSIM_MANIFEST.is_file():
        bs = pd.read_parquet(BOARDSIM_MANIFEST)
        bs_prim = bs[bs["in_primary_pool"]].copy()
        # Assemble combined per-molecule scores across enveda, timsbench, gnps_boardsim_dev23 (+ f014 if present)
        for sys_name in ["public0532"] + our_profiles:
            m_noref: dict[str, dict] = {}
            m_twins: dict[str, dict] = {}
            for ds_key in ("enveda", "timsbench", "gnps_boardsim_dev23", "gnps_boardsim_f014"):
                if (sys_name, ds_key, "noref") in score_bank:
                    m_noref.update(score_bank[(sys_name, ds_key, "noref")])
                if (sys_name, ds_key, "twins") in score_bank:
                    m_twins.update(score_bank[(sys_name, ds_key, "twins")])
                elif ds_key == "timsbench" and (sys_name, ds_key, "raw") in score_bank:
                    # TIMS Bench raw IS cross-instrument twins!
                    m_twins.update(score_bank[(sys_name, ds_key, "raw")])
            avail_noref = [m for m in bs_prim["molecule_id"].astype(str) if m in m_noref]
            avail_twins = [m for m in bs_prim["molecule_id"].astype(str) if m in m_twins]
            if not avail_noref:
                continue
            sub_nr = bs_prim[bs_prim["molecule_id"].astype(str).isin(avail_noref)]
            c2a_ids = sub_nr[sub_nr["in_coconut"].astype(bool)]["molecule_id"].astype(str).tolist()
            c2b_ids = sub_nr[~sub_nr["in_coconut"].astype(bool)]["molecule_id"].astype(str).tolist()
            c1_ids = [m for m in avail_twins if m in m_twins]
            c1_mrr = float(np.mean([m_twins[m]["mrr"] for m in c1_ids])) if c1_ids else None
            c2a_mrr = float(np.mean([m_noref[m]["mrr"] for m in c2a_ids])) if c2a_ids else None
            c2b_mrr = float(np.mean([m_noref[m]["mrr"] for m in c2b_ids])) if c2b_ids else None
            boardsim_summary[sys_name] = {
                "n_primary_noref": len(avail_noref),
                "n_class1_twins": len(c1_ids),
                "n_class2a_coconut": len(c2a_ids),
                "n_class2b_non_coconut": len(c2b_ids),
                "class1_twins_mrr25": round(c1_mrr, 6) if c1_mrr is not None else None,
                "class2a_coconut_mrr25": round(c2a_mrr, 6) if c2a_mrr is not None else None,
                "class2b_non_coconut_mrr25": round(c2b_mrr, 6) if c2b_mrr is not None else None,
                "m7_in_db_weighted_0p705": round(
                    0.122 * (c1_mrr or 0.0) + 0.437 * (c2a_mrr or 0.0) + 0.146 * (c2b_mrr or 0.0), 6
                ),
            }

        # Also compute paired Public - Ours deltas on BoardSim primary & dev_2_3 strata!
        paired_bs = {}
        for prof in our_profiles:
            for scope_name, scope_df in (
                ("all_available_primary", bs_prim),
                ("dev_2_3_primary", bs_prim[bs_prim["fold"].astype(str).isin(["2", "3"]) | (bs_prim["dataset"] == "timsbench")]),
            ):
                p_nr, o_nr = {}, {}
                p_tw, o_tw = {}, {}
                for ds_key in ("enveda", "timsbench", "gnps_boardsim_dev23", "gnps_boardsim_f014"):
                    if ("public0532", ds_key, "noref") in score_bank and (prof, ds_key, "noref") in score_bank:
                        p_nr.update(score_bank[("public0532", ds_key, "noref")])
                        o_nr.update(score_bank[(prof, ds_key, "noref")])
                    if ("public0532", ds_key, "twins") in score_bank and (prof, ds_key, "twins") in score_bank:
                        p_tw.update(score_bank[("public0532", ds_key, "twins")])
                        o_tw.update(score_bank[(prof, ds_key, "twins")])
                    elif ds_key == "timsbench" and ("public0532", ds_key, "raw") in score_bank and (prof, ds_key, "raw") in score_bank:
                        p_tw.update(score_bank[("public0532", ds_key, "raw")])
                        o_tw.update(score_bank[(prof, ds_key, "raw")])
                sub_nr = scope_df[scope_df["molecule_id"].astype(str).isin(set(p_nr) & set(o_nr))]
                c2a_ids = sub_nr[sub_nr["in_coconut"].astype(bool)]["molecule_id"].astype(str).tolist()
                c2b_ids = sub_nr[~sub_nr["in_coconut"].astype(bool)]["molecule_id"].astype(str).tolist()
                c1_ids = [m for m in scope_df["molecule_id"].astype(str) if m in p_tw and m in o_tw]
                if not c2a_ids and not c2b_ids and not c1_ids:
                    continue
                c1_ps = paired_summary(p_tw, o_tw, c1_ids, n_boot=5000) if c1_ids else None
                c2a_ps = paired_summary(p_nr, o_nr, c2a_ids, n_boot=5000) if c2a_ids else None
                c2b_ps = paired_summary(p_nr, o_nr, c2b_ids, n_boot=5000) if c2b_ids else None
                # Exact m7_probes weighted in-DB delta (0.1222 C1 + 0.4365 C2A + 0.1463 C2B = 0.7051)
                w_pub = (
                    0.122212 * (c1_ps["public"]["mrr25"] if c1_ps else 0.0)
                    + 0.436543 * (c2a_ps["public"]["mrr25"] if c2a_ps else 0.0)
                    + 0.146337 * (c2b_ps["public"]["mrr25"] if c2b_ps else 0.0)
                )
                w_our = (
                    0.122212 * (c1_ps["ours"]["mrr25"] if c1_ps else 0.0)
                    + 0.436543 * (c2a_ps["ours"]["mrr25"] if c2a_ps else 0.0)
                    + 0.146337 * (c2b_ps["ours"]["mrr25"] if c2b_ps else 0.0)
                )
                paired_bs[f"{scope_name}__vs_{prof}"] = {
                    "class1_twins": c1_ps,
                    "class2a_coconut": c2a_ps,
                    "class2b_non_coconut": c2b_ps,
                    "m7_in_db_weighted_pub": round(w_pub, 6),
                    "m7_in_db_weighted_ours": round(w_our, 6),
                    "m7_in_db_weighted_delta": round(w_pub - w_our, 6),
                }
        boardsim_summary["_paired"] = paired_bs

    # Collect compact internal audits from Public 0.532 working_audits/
    internal_audits = {}
    for pub_run_dir in sorted(pub_root.iterdir()):
        wa = pub_run_dir / "working_audits"
        if not wa.is_dir():
            continue
        entry = {}
        for fn in (
            "apex_extlib_audit.json",
            "npx_audit.json",
            "npf_audit.json",
            "e180x_audit.json",
            "e160_0524_strat_k1_6p_h1n1_audit.json",
            "c2a_real_audit.json",
            "neon17_e160_12arch_fdb_audit.json",
            "n1c_dl1_audit.json",
            "fr3to25_audit.json",
            "p5tail_audit.json",
            "uniq_audit.json",
        ):
            fp = wa / fn
            if fp.is_file():
                try:
                    entry[fn.replace(".json", "")] = json.loads(fp.read_text())
                except Exception:
                    pass
        if (pub_run_dir / "run_summary.json").is_file():
            rs = json.loads((pub_run_dir / "run_summary.json").read_text())
            entry["total_seconds"] = rs.get("total_seconds")
        internal_audits[pub_run_dir.name] = entry

    # Also score standalone `ours` runs that do not have a paired full-dataset public0532 run (e.g., full 468-mol CASMI 2022 raw/noref)
    ours_standalone: dict[str, dict] = {}
    for prof in our_profiles:
        prof_dir = our_root / prof
        if not prof_dir.is_dir():
            continue
        for run_dir in sorted(prof_dir.iterdir()):
            if not run_dir.is_dir() or not (run_dir / "submission.csv").is_file() or "__" not in run_dir.name:
                continue
            ds_name, mode = run_dir.name.split("__", 1)
            eval_dir = EVAL_ROOT / ds_name
            if not (eval_dir / "sample_submission.csv").is_file():
                continue
            sample_ids = pd.read_csv(eval_dir / "sample_submission.csv", dtype=str)["molecule_id"].tolist()
            if ds_name not in gt_bank:
                gt_bank[ds_name] = load_ground_truth(ds_name)
            gt_map = gt_bank[ds_name]
            sc = score_submission_per_mol(run_dir / "submission.csv", gt_map, sample_ids)
            n = len(sample_ids)
            ranks = [sc[m]["rank"] for m in sample_ids]
            franks = [sc[m]["formula_rank"] for m in sample_ids]
            entry = {
                "n": n,
                "mrr25": round(float(np.mean([sc[m]["mrr"] for m in sample_ids])), 6),
                "hit1": round(sum(1 for r in ranks if r == 1) / n, 6),
                "hit3": round(sum(1 for r in ranks if r is not None and r <= 3) / n, 6),
                "hit5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 6),
                "hit25": round(sum(1 for r in ranks if r is not None and r <= 25) / n, 6),
                "form_hit1": round(sum(1 for r in franks if r == 1) / n, 6),
                "form_hit25": round(sum(1 for r in franks if r is not None and r <= 25) / n, 6),
            }
            if ds_name == "casmi2022":
                sub_root = Path("/home/dean/mass-spec/build/evaluation/casmi2022_transfer/8a1062adb114550b/subsets")
                es = {}
                for sub_name in (
                    "absent_from_train_and_reference",
                    "absent_from_train_reference_massspecgym",
                    "at_least_one_surviving_reference",
                ):
                    sp = sub_root / f"{sub_name}.parquet"
                    if sp.is_file():
                        sub_ids = set(pd.read_parquet(sp)["case_id"].astype(str))
                        m_list = [m for m in sample_ids if m in sub_ids]
                        if m_list:
                            es[sub_name] = {
                                "n": len(m_list),
                                "mrr25": round(float(np.mean([sc[m]["mrr"] for m in m_list])), 6),
                                "hit1": round(sum(1 for m in m_list if sc[m]["rank"] == 1) / len(m_list), 6),
                                "hit25": round(sum(1 for m in m_list if sc[m]["rank"] is not None) / len(m_list), 6),
                            }
                pc_only = [m for m in sample_ids if gt_map[m]["pubchem_only"]]
                if pc_only:
                    es["pubchem_only"] = {
                        "n": len(pc_only),
                        "mrr25": round(float(np.mean([sc[m]["mrr"] for m in pc_only])), 6),
                        "hit1": round(sum(1 for m in pc_only if sc[m]["rank"] == 1) / len(pc_only), 6),
                        "hit25": round(sum(1 for m in pc_only if sc[m]["rank"] is not None) / len(pc_only), 6),
                    }
                entry["slices"] = es
            ours_standalone[f"{prof}/{ds_name}__{mode}"] = entry

    # Compute VT0 non-pool insertion statistics (Stage 15 -> Stage 16 diff) across completed public0532 runs
    vt0_stats: dict[str, dict] = {}
    for pub_run_dir in sorted(pub_root.iterdir()):
        p15 = pub_run_dir / "stage_snapshots" / "15_analog_nb12.csv"
        p16 = pub_run_dir / "stage_snapshots" / "16_vt0_47m_and_vt_analog.csv"
        if not (p15.is_file() and p16.is_file()):
            continue
        d15 = pd.read_csv(p15, dtype=str, keep_default_na=False)
        d16 = pd.read_csv(p16, dtype=str, keep_default_na=False)
        changed_rows = top1_changed = top5_new = total_new = 0
        for s15_str, s16_str in zip(d15["smiles"], d16["smiles"]):
            l15 = [x for x in s15_str.split(";") if x]
            l16 = [x for x in s16_str.split(";") if x]
            if l15 != l16:
                changed_rows += 1
            if l15 and l16 and l15[0] != l16[0]:
                top1_changed += 1
            set15 = set(l15)
            total_new += sum(1 for x in l16 if x not in set15)
            top5_new += sum(1 for x in l16[:5] if x not in set15)
        vt0_stats[pub_run_dir.name] = {
            "n": int(len(d16)),
            "changed_mols": int(changed_rows),
            "top1_changed": int(top1_changed),
            "new_cands_top5": int(top5_new),
            "new_cands_top25": int(total_new),
        }

    (RECORDS_DIR / "paired_head_to_head.json").write_text(json.dumps(all_comparisons, indent=2) + "\n")
    (RECORDS_DIR / "ours_standalone_scores.json").write_text(json.dumps(ours_standalone, indent=2) + "\n")
    (RECORDS_DIR / "vt0_insertion_stats.json").write_text(json.dumps(vt0_stats, indent=2) + "\n")
    (RECORDS_DIR / "public0532_stage_waterfalls.json").write_text(json.dumps(waterfalls, indent=2) + "\n")
    (RECORDS_DIR / "flip_diagnoses.json").write_text(json.dumps(flips_report, indent=2) + "\n")
    (RECORDS_DIR / "dev04_complementarity.json").write_text(json.dumps(dev04_comp, indent=2) + "\n")
    (RECORDS_DIR / "boardsim_comparison.json").write_text(json.dumps(boardsim_summary, indent=2) + "\n")
    (RECORDS_DIR / "public0532_internal_audits.json").write_text(json.dumps(internal_audits, indent=2) + "\n")

    print("\n=== PAIRED HEAD-TO-HEAD SUMMARY (Public 0.532 vs Ours) ===")
    for k, profs in sorted(all_comparisons.items()):
        for prof, r in profs.items():
            print(
                f"  {k:30s} vs {prof:28s} (n={r['n']:4d}): "
                f"Pub={r['public']['mrr25']:.4f} Ours={r['ours']['mrr25']:.4f} "
                f"Δ={r['delta_mrr25']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                f"W/L/T={r['wins_public']}/{r['losses_public']}/{r['ties']}"
            )


if __name__ == "__main__":
    main()
