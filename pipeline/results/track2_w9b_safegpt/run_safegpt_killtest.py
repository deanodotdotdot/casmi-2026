"""0-CU CPU Kill-Test for Track 2 Idea #41: Formula-Budgeted SAFE-GPT
Murcko-Scaffold Decoration, Linker Morphing & Superstructure Generation.

Evaluates on the exact 50 Condition B dev04 `not_generated` molecules from
`check2_cpu_smoke.json` / `audit5_safe_gpt_pregate.json`:
  - Exact 36 MassSpecGym-unseen `not_generated` molecules (8 Enveda + 28 Public NP)
  - All 22 timsTOF `not_generated` molecules (19 Enveda + 3 TIMS Bench;
    8 MSG-unseen + 14 MSG-seen, including the 21 DiffMS-supported `<=72` heavy-atom slice)

Strict anti-leakage:
  - ZERO CASMI files read (`casmi_files_read = 0`).
  - Condition B seed structures come strictly from frozen `wave_d_s4_t1a`
    `noref/ranked.parquet` with ground-truth keys strictly deleted.
  - Ground-truth SMILES/scaffold NEVER touches prompt construction or decoding.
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
from pipeline.results.track2_w9b_safegpt import safe_gpt_gen as SG
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = OUT / "track2_w9b_safegpt" / "safe_gpt_weights"

_WORKER_GEN: SG.FormulaBudgetedSAFEGenerator | None = None


def _worker_init() -> None:
    mp_worker_initializer()
    import torch

    torch.set_num_threads(1)
    global _WORKER_GEN
    _WORKER_GEN = SG.FormulaBudgetedSAFEGenerator(WEIGHTS_DIR, device="cpu")


def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_GEN
    assert _WORKER_GEN is not None
    t0 = time.time()

    mid = task["molecule_id"]
    formula = task["formula"]
    truth_smi = task["truth_smiles"]
    truth_keys = set(task["truth_keys"])
    truth_ik14s = {k[:14] for k in truth_keys}

    tm = Chem.MolFromSmiles(truth_smi) if truth_smi else None
    if tm is not None:
        truth_ik14s.add(Chem.MolToInchiKey(tm)[:14])
        t_fp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=2048)
    else:
        t_fp = None

    res = _WORKER_GEN.generate_for_molecule(
        query_formula=formula,
        seed_smiles=task["seed_smiles"],
        samples_per_prompt=int(task["samples_per_prompt"]),
        max_prompts=int(task["max_prompts"]),
        include_unconditional=True,
        temperature=float(task["temperature"]),
        top_p=float(task["top_p"]),
        seed=int(task["seed"]),
    )

    hit_exact = False
    hit_mode: str | None = None
    hit_smiles: str | None = None
    best_tan = 0.0
    best_tan_mode: str | None = None

    for c in res["candidates"]:
        if c["ik14"] in truth_ik14s or c["inchikey"] in truth_keys:
            hit_exact = True
            if hit_mode is None:
                hit_mode = c["mode"]
                hit_smiles = c["smiles"]
        if t_fp is not None:
            cm = Chem.MolFromSmiles(c["smiles"])
            if cm is not None:
                cfp = AllChem.GetMorganFingerprintAsBitVect(cm, 2, nBits=2048)
                tan = float(DataStructs.TanimotoSimilarity(t_fp, cfp))
                if tan > best_tan:
                    best_tan = tan
                    best_tan_mode = c["mode"]

    return {
        "molecule_id": mid,
        "dataset": task["dataset"],
        "formula": formula,
        "n_heavy": task["n_heavy"],
        "in_msg_train": task["in_msg_train"],
        "in_msg_train_val": task["in_msg_train_val"],
        "in_a2_18": task["in_a2_18"],
        "has_pos_spectrum": task["has_pos_spectrum"],
        "n_seeds_used": len(task["seed_smiles"]),
        "n_prompts": res["n_prompts"],
        "n_samples": res["n_samples"],
        "n_valid": res["n_valid"],
        "n_exact_formula": res["n_exact_formula"],
        "n_unique": res["n_unique"],
        "mode_stats": res["mode_stats"],
        "hit_exact_ik14": hit_exact,
        "hit_mode": hit_mode,
        "hit_smiles": hit_smiles,
        "best_tanimoto": round(best_tan, 4),
        "best_tanimoto_mode": best_tan_mode,
        "sample_smiles": [c["smiles"] for c in res["candidates"][:3]],
        "elapsed_s": round(time.time() - t0, 2),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hits = sum(1 for r in rows if r["hit_exact_ik14"])
    n_samples = sum(r["n_samples"] for r in rows)
    n_valid = sum(r["n_valid"] for r in rows)
    n_exact = sum(r["n_exact_formula"] for r in rows)
    uniq = [r["n_unique"] for r in rows]
    tans = [r["best_tanimoto"] for r in rows]
    el = [r["elapsed_s"] for r in rows]
    return {
        "n": n,
        "hits": hits,
        "recall_pct": round(100.0 * hits / n, 2),
        "n_samples": n_samples,
        "n_valid": n_valid,
        "valid_rate": round(n_valid / max(1, n_samples), 4),
        "n_exact_formula": n_exact,
        "exact_formula_rate": round(n_exact / max(1, n_samples), 4),
        "total_unique_exact": int(sum(uniq)),
        "mean_unique_exact_per_mol": round(float(np.mean(uniq)), 2),
        "median_unique_exact_per_mol": round(float(np.median(uniq)), 2),
        "mean_best_tanimoto": round(float(np.mean(tans)), 4),
        "median_best_tanimoto": round(float(np.median(tans)), 4),
        "mean_elapsed_s": round(float(np.mean(el)), 2),
    }


def main() -> None:
    t0 = time.time()
    n_workers = min(5, int(os.environ.get("SWARM_MAX_CORES", "5")))
    samples_per_prompt = 24
    max_prompts = 7
    temperature = 0.9
    top_p = 0.95

    # Load exact 50 molecules from check2_cpu_smoke.json + verify exact 36 unseen match audit5
    c2_path = REPO_ROOT / "pipeline" / "results" / "track2_diffms_scaffold" / "check2_cpu_smoke.json"
    c2 = json.loads(c2_path.read_text(encoding="utf-8"))
    pre_path = REPO_ROOT / "pipeline" / "results" / "wave8_diag_and_w9_gates" / "audit5_safe_gpt_pregate.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    expected_unseen_36 = {m["molecule_id"] for m in pre["unseen_36_not_generated"]["molecules"]}
    c2_unseen = {m["molecule_id"] for m in c2["molecules"] if not m["in_msg_train_val"]}
    assert expected_unseen_36 == c2_unseen, (
        f"Unseen 36 mismatch: diff={expected_unseen_36 ^ c2_unseen}"
    )

    cdir = DC.resolve_cube_dir()
    _, _, base, _ = DC.load_cube(cdir, channels=[])
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    truth = J._load_truth_keys(datasets, base=base)

    # Load answers & Condition B frozen ranked lists (strictly truth-deleted)
    ans_by_ds: dict[str, dict[str, tuple[str, str]]] = {}
    rk_by_ds: dict[str, dict[str, pd.DataFrame]] = {}
    for ds in datasets:
        ans_files = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))
        adf = pq.read_table(ans_files[-1]).to_pandas()
        amap: dict[str, tuple[str, str]] = {}
        for r in adf.itertuples(index=False):
            mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
            amap[mid] = (
                str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or ""),
                str(getattr(r, "formula", "") or ""),
            )
        ans_by_ds[ds] = amap

        rk_df = pq.read_table(
            INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet"
        ).to_pandas()
        rk_by_ds[ds] = {
            str(m): g.sort_values("rank", kind="mergesort")
            for m, g in rk_df.groupby("molecule_id", sort=False)
        }

    tasks: list[dict[str, Any]] = []
    for idx, m in enumerate(c2["molecules"]):
        mid = m["molecule_id"]
        ds = m["dataset"]
        tsmi, tform = ans_by_ds[ds][mid]
        tkeys = truth.get(mid, set())
        df = rk_by_ds[ds].get(mid, pd.DataFrame())
        # Strict Condition B truth deletion
        df_b = df[~df["key"].astype(str).isin(tkeys)] if (not df.empty and tkeys) else df
        # Take Top-5 Condition B known seeds (or up to Top-10 if needed for formula-fitting scaffolds)
        seed_smis = df_b["smiles"].astype(str).head(10).tolist() if not df_b.empty else []
        # Verify zero truth leakage in seeds
        if tsmi:
            tm = Chem.MolFromSmiles(tsmi)
            t_ik14 = Chem.MolToInchiKey(tm)[:14] if tm is not None else ""
            clean_seeds: list[str] = []
            for s in seed_smis:
                sm = Chem.MolFromSmiles(s)
                if sm is not None and Chem.MolToInchiKey(sm)[:14] != t_ik14:
                    clean_seeds.append(s)
            seed_smis = clean_seeds[:5] if len(clean_seeds) >= 5 else clean_seeds

        tasks.append({
            "molecule_id": mid,
            "dataset": ds,
            "formula": tform,
            "truth_smiles": tsmi,
            "truth_keys": sorted(tkeys),
            "n_heavy": m["n_heavy"],
            "in_msg_train": m["in_msg_train"],
            "in_msg_train_val": m["in_msg_train_val"],
            "in_a2_18": m["in_a2_18"],
            "has_pos_spectrum": m["has_pos_spectrum"],
            "seed_smiles": seed_smis,
            "samples_per_prompt": samples_per_prompt,
            "max_prompts": max_prompts,
            "temperature": temperature,
            "top_p": top_p,
            "seed": 42 + idx * 17,
        })

    print(
        f"Launching W9-B SAFE-GPT 0-CU CPU kill-test: n={len(tasks)} mols "
        f"(unseen_36={sum(1 for t in tasks if not t['in_msg_train_val'])}, "
        f"timstof={sum(1 for t in tasks if t['in_a2_18'])}) on {n_workers} workers "
        f"(samples_per_prompt={samples_per_prompt}, max_prompts={max_prompts}+1)",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        futs = [ex.submit(_eval_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            results.append(r)
            if i % 5 == 0 or i == len(tasks):
                u_hits = sum(1 for x in results if (not x["in_msg_train_val"]) and x["hit_exact_ik14"])
                a_hits = sum(1 for x in results if x["hit_exact_ik14"])
                print(
                    f"  progress {i}/{len(tasks)} ({time.time()-t0:.1f}s) | "
                    f"unseen_hits={u_hits} | all_hits={a_hits}",
                    flush=True,
                )

    results.sort(key=lambda x: (x["dataset"], x["molecule_id"]))

    unseen_36 = [r for r in results if not r["in_msg_train_val"]]
    unseen_env_8 = [r for r in unseen_36 if r["dataset"] == "enveda_natural_products"]
    unseen_pub_28 = [r for r in unseen_36 if r["dataset"] == "public_natural_products"]
    timstof_all = [r for r in results if r["in_a2_18"]]
    timstof_seen = [r for r in timstof_all if r["in_msg_train_val"]]
    timstof_le72 = [r for r in timstof_all if r["n_heavy"] <= 72]

    # Mode breakdown across unseen_36
    mode_agg: dict[str, dict[str, int]] = {}
    for r in unseen_36:
        for mname, st in r["mode_stats"].items():
            a = mode_agg.setdefault(mname, {"n_prompts": 0, "n_samples": 0, "n_valid": 0, "n_exact_formula": 0})
            for k in a:
                a[k] += int(st[k])
    for mname, a in mode_agg.items():
        a["valid_rate"] = round(a["n_valid"] / max(1, a["n_samples"]), 4)
        a["exact_formula_rate"] = round(a["n_exact_formula"] / max(1, a["n_samples"]), 4)

    unseen_hits = sum(1 for r in unseen_36 if r["hit_exact_ik14"])
    gate_pass = unseen_hits >= 3

    summary = {
        "verdict": "PASS_KILLTEST" if gate_pass else "DROP",
        "gate_threshold": ">= 3 / 36 (>= 8.3%) exact IK14 recall on 36 MSG-unseen not_generated",
        "unseen_36_all": _summarize(unseen_36),
        "unseen_8_enveda": _summarize(unseen_env_8),
        "unseen_28_public_np": _summarize(unseen_pub_28),
        "all_50": _summarize(results),
        "timstof_22_all": _summarize(timstof_all),
        "timstof_21_le72_heavy": _summarize(timstof_le72),
        "timstof_8_msg_unseen": _summarize(unseen_env_8),
        "timstof_14_msg_seen": _summarize(timstof_seen),
        "enveda_19_all": _summarize([r for r in results if r["dataset"] == "enveda_natural_products"]),
        "timsbench_3_all": _summarize([r for r in results if r["dataset"] == "timsbench_plant_standards"]),
        "mode_breakdown_unseen_36": mode_agg,
    }

    out = {
        "schema_version": "w9b_safegpt_killtest/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "config": {
            "weights": "datamol-io/safe-gpt @ 3d5fa0988383e898d5ac5db7cd52bf715bc37061 (apache-2.0)",
            "samples_per_prompt": samples_per_prompt,
            "max_prompts": max_prompts,
            "include_unconditional": True,
            "temperature": temperature,
            "top_p": top_p,
            "n_workers": n_workers,
            "cpu_only_0_cu": True,
        },
        "summary": summary,
        "molecules": results,
    }
    out_path = OUT_DIR / "killtest_36_unseen.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} in {out['elapsed_s']}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
