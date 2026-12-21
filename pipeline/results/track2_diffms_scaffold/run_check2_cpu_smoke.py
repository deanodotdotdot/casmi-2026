"""Check 2 (0-CU CPU kill-test): Pretrained NIST-free `DiffMS` (`diffms_msg.ckpt`,
MIT, zero NIST) unconstrained + Murcko-scaffold-inpainted CPU smoke on 50 Condition B
dev04 molecules (all 21 timsTOF `not_generated` + 29 `public_natural_products` misses).

Strictly dev04 only — ZERO reads of CASMI 2022 transfer or CASMI 2017.
Strictly runs MIST at `batch_size=1` (immune to batched padding-mask bug).
Strictly reports exact anti-leakage split (`in_msg_train`, `in_msg_train_val`, `truly_unseen`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import diffms_inpaint as DI
from pipeline.formula_to_isomer import structures
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent
CKPT_PATH = OUT / "track2_diffms_scaffold" / "checkpoints" / "checkpoints" / "diffms_msg.ckpt"
REPO_DIR = OUT / "track2_diffms_scaffold" / "DiffMS"
STATS_JSON = OUT / "track2_diffms_scaffold" / "msg_graph_stats.json"
MSG_TSV = OUT / "track2_diffms_scaffold" / "MassSpecGym.tsv"

_WORKER_INP: DI.PureDiffMSInpainter | None = None


def _worker_init() -> None:
    mp_worker_initializer()
    global _WORKER_INP
    import torch
    torch.set_num_threads(1)
    _WORKER_INP = DI.PureDiffMSInpainter(
        CKPT_PATH,
        REPO_DIR,
        stats_json=STATS_JSON,
        device="cpu",
    )


def _pick_best_spectrum(specs: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, bool]:
    """Prefer MIST-supported positive-mode spectrum (especially [M+H]+), else highest peak count."""
    if not specs:
        return None, False
    pos_specs = [s for s in specs if s["adduct"] in DI.MIST_ION_REMAP]
    if pos_specs:
        # Prefer [M+H]+ with most peaks
        mh = [s for s in pos_specs if s["adduct"] == "[M+H]+"]
        pool = mh if mh else pos_specs
        best = max(pool, key=lambda s: len(s["mz"]))
        return best, True
    best = max(specs, key=lambda s: len(s["mz"]))
    return best, False


def _pick_fitting_scaffold(formula: str, seed_smiles_list: list[str]) -> str | None:
    """Return the first Top-5 Condition B seed whose Murcko scaffold fits inside `formula`."""
    for smi in seed_smiles_list:
        built = DI.build_scaffold_inpaint_tensors(
            formula, smi, extract_murcko=True, fix_mode="full_core"
        )
        if built is not None:
            return smi
    return None


def _eval_one_molecule(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_INP
    assert _WORKER_INP is not None
    t0 = time.time()

    mid = task["molecule_id"]
    formula = task["formula"]
    truth_smi = task["truth_smiles"]
    truth_keys = set(task["truth_keys"])
    truth_ik14s = {k[:14] for k in truth_keys}
    if truth_smi:
        tm = Chem.MolFromSmiles(truth_smi)
        t_fp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=2048) if tm is not None else None
        if tm is not None:
            truth_ik14s.add(Chem.MolToInchiKey(tm)[:14])
    else:
        t_fp = None

    spec, has_pos = _pick_best_spectrum(task["spectra"])
    if spec is None:
        return {**task, "spectra": None, "status": "no_spectrum", "elapsed_s": 0.0}

    # Check formula support (atom vocab & max_n_nodes)
    atoms = DI.parse_formula_to_heavy_atoms(formula, max_n_nodes=_WORKER_INP.dataset_infos.max_n_nodes)
    if atoms is None:
        return {
            "molecule_id": mid,
            "dataset": task["dataset"],
            "formula": formula,
            "n_heavy": task["n_heavy"],
            "in_msg_train": task["in_msg_train"],
            "in_msg_train_val": task["in_msg_train_val"],
            "in_a2_18": task["in_a2_18"],
            "has_pos_spectrum": has_pos,
            "adduct_used": spec["adduct"],
            "supported": False,
            "unconstrained": None,
            "scaffold_inpaint": None,
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Encode spectrum at batch_size=1
    y_cond, adduct_ok = _WORKER_INP.encode_spectrum_bs1(
        np.asarray(spec["mz"], dtype=np.float64),
        np.asarray(spec["intensity"], dtype=np.float64),
        formula,
        spec["adduct"],
    )

    n_samples = int(task["num_samples"])
    n_steps = int(task["n_steps"])

    def _score_arm(res: dict[str, Any]) -> dict[str, Any]:
        hit_exact = False
        best_tan = 0.0
        for c in res["candidates"]:
            if c["key"] in truth_keys or c["ik14"] in truth_ik14s:
                hit_exact = True
            if t_fp is not None:
                cm = Chem.MolFromSmiles(c["smiles"])
                if cm is not None:
                    cfp = AllChem.GetMorganFingerprintAsBitVect(cm, 2, nBits=2048)
                    tan = float(DataStructs.TanimotoSimilarity(t_fp, cfp))
                    if tan > best_tan:
                        best_tan = tan
        return {
            "n_samples": res["n_samples"],
            "n_valid": res["n_valid"],
            "n_exact_formula": res["n_exact_formula"],
            "n_unique": len(res["candidates"]),
            "used_scaffold": res["used_scaffold"],
            "hit_exact_ik14": hit_exact,
            "best_tanimoto": round(best_tan, 4),
            "sample_smiles": [c["smiles"] for c in res["candidates"][:3]],
        }

    # Arm A: Unconstrained formula-constrained DiffMS
    res_unc = _WORKER_INP.sample_isomers(
        formula, y_cond, num_samples=n_samples, scaffold_smiles=None, seed=42, n_steps=n_steps
    )
    arm_unc = _score_arm(res_unc)

    # Arm B: Murcko-scaffold-inpainted DiffMS (full_core, soft release at t=15)
    sc_seed = _pick_fitting_scaffold(formula, task["seed_smiles"])
    if sc_seed is not None:
        res_sc = _WORKER_INP.sample_isomers(
            formula,
            y_cond,
            num_samples=n_samples,
            scaffold_smiles=sc_seed,
            extract_murcko=True,
            fix_mode="full_core",
            release_t=15,
            seed=1042,
            n_steps=n_steps,
        )
        arm_sc = _score_arm(res_sc)
    else:
        arm_sc = {
            "n_samples": 0,
            "n_valid": 0,
            "n_exact_formula": 0,
            "n_unique": 0,
            "used_scaffold": False,
            "hit_exact_ik14": False,
            "best_tanimoto": 0.0,
            "sample_smiles": [],
        }

    return {
        "molecule_id": mid,
        "dataset": task["dataset"],
        "formula": formula,
        "n_heavy": task["n_heavy"],
        "in_msg_train": task["in_msg_train"],
        "in_msg_train_val": task["in_msg_train_val"],
        "in_a2_18": task["in_a2_18"],
        "has_pos_spectrum": has_pos,
        "adduct_used": spec["adduct"],
        "supported": True,
        "unconstrained": arm_unc,
        "scaffold_inpaint": arm_sc,
        "union_hit_exact_ik14": bool(arm_unc["hit_exact_ik14"] or arm_sc["hit_exact_ik14"]),
        "union_best_tanimoto": max(arm_unc["best_tanimoto"], arm_sc["best_tanimoto"]),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _summarize_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    sup = [r for r in rows if r.get("supported")]
    n_sup = len(sup)
    n_pos = sum(1 for r in rows if r.get("has_pos_spectrum"))
    unc_hits = sum(1 for r in sup if r["unconstrained"]["hit_exact_ik14"])
    sc_hits = sum(1 for r in sup if r["scaffold_inpaint"]["hit_exact_ik14"])
    union_hits = sum(1 for r in sup if r["union_hit_exact_ik14"])
    unc_valid = sum(r["unconstrained"]["n_valid"] for r in sup)
    unc_exact = sum(r["unconstrained"]["n_exact_formula"] for r in sup)
    unc_tot = sum(r["unconstrained"]["n_samples"] for r in sup)
    sc_valid = sum(r["scaffold_inpaint"]["n_valid"] for r in sup)
    sc_exact = sum(r["scaffold_inpaint"]["n_exact_formula"] for r in sup)
    sc_tot = sum(r["scaffold_inpaint"]["n_samples"] for r in sup)
    tans_u = [r["unconstrained"]["best_tanimoto"] for r in sup]
    tans_s = [r["scaffold_inpaint"]["best_tanimoto"] for r in sup if r["scaffold_inpaint"]["n_samples"] > 0]
    tans_un = [r["union_best_tanimoto"] for r in sup]
    return {
        "n": n,
        "n_supported": n_sup,
        "n_has_pos_spectrum": n_pos,
        "unconstrained_hits": unc_hits,
        "unconstrained_recall_pct": round(100.0 * unc_hits / n, 2),
        "scaffold_inpaint_hits": sc_hits,
        "scaffold_inpaint_recall_pct": round(100.0 * sc_hits / n, 2),
        "union_hits": union_hits,
        "union_recall_pct": round(100.0 * union_hits / n, 2),
        "unconstrained_valid_rate": round(unc_valid / max(1, unc_tot), 4),
        "unconstrained_exact_formula_rate": round(unc_exact / max(1, unc_tot), 4),
        "scaffold_valid_rate": round(sc_valid / max(1, sc_tot), 4),
        "scaffold_exact_formula_rate": round(sc_exact / max(1, sc_tot), 4),
        "mean_best_tanimoto_unconstrained": round(float(np.mean(tans_u)) if tans_u else 0.0, 4),
        "mean_best_tanimoto_scaffold": round(float(np.mean(tans_s)) if tans_s else 0.0, 4),
        "mean_best_tanimoto_union": round(float(np.mean(tans_un)) if tans_un else 0.0, 4),
    }


def main() -> None:
    t0 = time.time()
    n_workers = int(os.environ.get("SWARM_MAX_CORES", "6"))
    n_samples = 8
    n_steps = 80

    # Load MassSpecGym splits for strict anti-leakage tagging
    msg = pd.read_csv(MSG_TSV, sep="\t", usecols=["inchikey", "fold"])
    msg["ik14"] = msg["inchikey"].astype(str).str[:14]
    msg_train = set(msg.loc[msg["fold"] == "train", "ik14"])
    msg_tv = set(msg.loc[msg["fold"].isin(["train", "val"]), "ik14"])

    # Load exact timsTOF not_generated mids from not_generated_profile.json (dev04 subset)
    ng_prof = json.loads(
        (REPO_ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "not_generated_profile.json").read_text(encoding="utf-8")
    )
    timstof_set = (
        set(ng_prof["datasets"]["enveda_natural_products"]["not_generated_mids"])
        | set(ng_prof["datasets"]["timsbench_plant_standards"]["not_generated_mids"])
    )

    cdir = DC.resolve_cube_dir()
    _, mols_df, base, _ = DC.load_cube(cdir, channels=[])
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    truth = J._load_truth_keys(datasets, base=base)
    cache_dir = INPUTS / "track2_reach_v2" / "score_cache"

    tasks: list[dict[str, Any]] = []
    pub_unseen_pool: list[dict[str, Any]] = []
    pub_seen_pool: list[dict[str, Any]] = []

    for ds in datasets:
        sub = mols_df[(mols_df["dataset"] == ds) & (mols_df["is_dev04"].astype(bool))]
        mids = sorted(sub["molecule_id"].astype(str).tolist())

        # Answers
        ans_files = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))
        adf = pq.read_table(ans_files[-1]).to_pandas()
        ans_map: dict[str, tuple[str, str]] = {}
        for r in adf.itertuples(index=False):
            mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
            ans_map[mid] = (
                str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or ""),
                str(getattr(r, "formula", "") or ""),
            )

        # Condition B seeds
        rk_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet").to_pandas()
        by_m = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}

        # Merged live shortlist (to ensure all 50 are disjoint from live!)
        g_wide = json.loads((cache_dir / f"{ds}_noref_wide_gen_v1.json").read_text(encoding="utf-8"))
        g_gly = json.loads((cache_dir / f"{ds}_noref_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
        g_mmp = json.loads((cache_dir / f"{ds}_noref_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
        merged_B = DRS.merge_reach_v2_sources(mids, g_wide["mB"], glyco_by_mol=g_gly["mB"], mmp_by_mol=g_mmp["mB"])

        # Spectra
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_df = pq.read_table(er / "spectra" / "spectra.parquet").to_pandas()
        spec_by_m: dict[str, list[dict[str, Any]]] = {}
        for r in spec_df.itertuples(index=False):
            m = str(r.molecule_id)
            spec_by_m.setdefault(m, []).append({
                "adduct": str(r.adduct),
                "mz": list(r.ms2_mzs),
                "intensity": list(r.ms2_normalized_intensities),
            })

        for mid in mids:
            tkeys = truth.get(mid, set())
            in_live = bool({str(g["key"]) for g in merged_B.get(mid, [])} & tkeys)
            if ds in ("enveda_natural_products", "timsbench_plant_standards"):
                if mid not in timstof_set:
                    continue
            else:
                if in_live:
                    continue

            tsmi, tform = ans_map.get(mid, ("", ""))
            tm = Chem.MolFromSmiles(tsmi) if tsmi else None
            if tm is None or not tform:
                continue
            n_heavy = tm.GetNumHeavyAtoms()
            ik14 = Chem.MolToInchiKey(tm)[:14]
            in_tr = bool(ik14 in msg_train or any(k[:14] in msg_train for k in tkeys))
            in_tv = bool(ik14 in msg_tv or any(k[:14] in msg_tv for k in tkeys))

            df = by_m.get(mid, pd.DataFrame())
            df_b = df[~df["key"].astype(str).isin(tkeys)] if (not df.empty and tkeys) else df
            seed_smis = df_b["smiles"].astype(str).head(5).tolist() if not df_b.empty else []

            rec = {
                "molecule_id": mid,
                "dataset": ds,
                "formula": tform,
                "truth_smiles": tsmi,
                "truth_keys": sorted(tkeys),
                "n_heavy": n_heavy,
                "in_msg_train": in_tr,
                "in_msg_train_val": in_tv,
                "in_a2_18": mid in timstof_set,
                "seed_smiles": seed_smis,
                "spectra": spec_by_m.get(mid, []),
                "num_samples": n_samples,
                "n_steps": n_steps,
            }
            if ds in ("enveda_natural_products", "timsbench_plant_standards"):
                tasks.append(rec)
            else:
                # Filter public_np to supported formulas (<=72 heavy atoms) and prioritize truly unseen!
                if DI.parse_formula_to_heavy_atoms(tform) is not None:
                    if not in_tv:
                        pub_unseen_pool.append(rec)
                    else:
                        pub_seen_pool.append(rec)

    # Top up to exactly 50 molecules with truly-unseen public_natural_products misses first
    rng = np.random.default_rng(42)
    need = max(0, 50 - len(tasks))
    if len(pub_unseen_pool) >= need:
        idx_sel = sorted(rng.choice(len(pub_unseen_pool), size=need, replace=False).tolist())
        tasks.extend([pub_unseen_pool[i] for i in idx_sel])
    else:
        tasks.extend(pub_unseen_pool)
        rem = need - len(pub_unseen_pool)
        if rem > 0 and pub_seen_pool:
            idx_sel = sorted(rng.choice(len(pub_seen_pool), size=min(rem, len(pub_seen_pool)), replace=False).tolist())
            tasks.extend([pub_seen_pool[i] for i in idx_sel])

    print(
        f"Launching Check 2 CPU smoke: n={len(tasks)} mols "
        f"(timsTOF={sum(1 for t in tasks if t['in_a2_18'])}, "
        f"truly_unseen_from_MSG={sum(1 for t in tasks if not t['in_msg_train_val'])}) "
        f"on {n_workers} workers (num_samples={n_samples}x2, n_steps={n_steps})",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        futs = [ex.submit(_eval_one_molecule, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            results.append(r)
            if i % 5 == 0 or i == len(tasks):
                u_h = sum(1 for x in results if x.get("supported") and x["unconstrained"]["hit_exact_ik14"])
                s_h = sum(1 for x in results if x.get("supported") and x["scaffold_inpaint"]["hit_exact_ik14"])
                print(
                    f"  progress {i}/{len(tasks)} ({time.time()-t0:.1f}s) | unc_hits={u_h} | scaff_hits={s_h}",
                    flush=True,
                )

    results.sort(key=lambda x: (x["dataset"], x["molecule_id"]))

    summary = {
        "all_50": _summarize_slice(results),
        "all_50_truly_unseen_from_MSG": _summarize_slice([r for r in results if not r["in_msg_train_val"]]),
        "all_50_in_MSG_train_val": _summarize_slice([r for r in results if r["in_msg_train_val"]]),
        "timstof_not_generated_all": _summarize_slice([r for r in results if r["in_a2_18"]]),
        "timstof_not_generated_truly_unseen": _summarize_slice([r for r in results if r["in_a2_18"] and not r["in_msg_train_val"]]),
        "timstof_not_generated_in_MSG_train_val": _summarize_slice([r for r in results if r["in_a2_18"] and r["in_msg_train_val"]]),
        "enveda_not_generated": _summarize_slice([r for r in results if r["dataset"] == "enveda_natural_products"]),
        "timsbench_not_generated": _summarize_slice([r for r in results if r["dataset"] == "timsbench_plant_standards"]),
        "public_np_not_generated": _summarize_slice([r for r in results if r["dataset"] == "public_natural_products"]),
        "pos_adduct_only": _summarize_slice([r for r in results if r["has_pos_spectrum"]]),
        "neg_only_unsupported_adduct": _summarize_slice([r for r in results if not r["has_pos_spectrum"]]),
    }

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "config": {
            "checkpoint": "diffms_msg.ckpt (Zenodo 15122968, MIT, zero NIST)",
            "mist_batch_size": 1,
            "num_samples_per_arm": n_samples,
            "n_steps": n_steps,
            "scaffold_fix_mode": "full_core",
            "scaffold_release_t": 15,
            "n_workers": n_workers,
        },
        "summary": summary,
        "molecules": results,
    }
    out_path = OUT_DIR / "check2_cpu_smoke.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
