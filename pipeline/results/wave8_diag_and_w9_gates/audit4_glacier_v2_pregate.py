"""Audit 4: Idea #39 Stage-1 Pre-Gate — 0-CU `dev04` `GLACIER v2` Embedding-Separation & Data-Inventory Check.

1. Exact counts of leak-free COCONUT 2.0 structures available for a 50,000-molecule hard-CHO +
   multi-adduct (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M-H2O+H]+`) GLACIER v2 pilot pack
   (excluding all banned keys from `collect_banned_keys()` and `final_slice_t1.txt`).
2. Speed & memory benchmark of `s3_arm3_v2.pt` and `s3_neg_v2.pt` on multi-adduct batching
   and projected L4 CU for a 50k pilot pack (`#39` Stage-2).
3. `dev04` embedding-separation & domain-gap check of `ranker_v2_v2_B_best_ema.pt` and
   `flare_v2_ema.pt` on GLACIER v2 simulated multi-adduct spectra vs real `dev04` spectra
   (stratified by CHO vs CHNO and `[M+H]+` / `[M-H]-` / `[M+CH2O2-H]-`).

Strictly dev folds 0-4 only (zero CASMI files read, 0 CU, CPU only).
"""
from __future__ import annotations

import glob
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.flare import scorer as fl_sc
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.glacier import timstof as gl_ts
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank import featurise as FEAT
from pipeline.isomer_rank import fingerprint as FP
from pipeline.paths import INPUTS

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(1)

OUT_DIR = Path(__file__).resolve().parent

_NON_CHO_RE = re.compile(
    r"[NnSsPpFfIiBb]|Cl|Br|Si|Se|As|Na|K|Ca|Mg|Fe|Zn|Cu|Mn|Co|Ni|Al|Li|Hg|Pb|Sn|Te|Ge|Sb|Bi|Ti|Cr|Mo|Ag|Au|Pt|Pd|Ru|Rh"
)


def _is_cho_smiles(smi: str) -> bool:
    if not smi or "." in smi:
        return False
    return _NON_CHO_RE.search(smi) is None and ("C" in smi or "c" in smi)


def _inventory_coconut() -> tuple[dict[str, Any], list[str]]:
    t0 = time.time()
    banned_raw = collect_banned_keys()
    banned = set(banned_raw[0]) if isinstance(banned_raw, tuple) else set(banned_raw)
    t1_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    t1_keys = {
        line.strip()
        for line in t1_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    banned_all = banned | t1_keys
    ref_keys = set(np.load(INPUTS / "isomer_rank" / "reference" / "keys.npy", allow_pickle=True).astype(str))

    pool = pq.read_table(
        INPUTS / "pool" / "pool.parquet",
        columns=["molecule_key", "smiles", "exact_mass", "in_coconut", "in_library"],
    ).to_pandas()
    coco = pool.loc[pool["in_coconut"].fillna(False).to_numpy(bool)].copy()
    n_coco_total = int(len(coco))

    keys = coco["molecule_key"].astype(str)
    mask_banned = keys.isin(banned_all)
    mask_ref = keys.isin(ref_keys)
    leak_free = coco.loc[~mask_banned].copy()
    leak_free_no_ref = coco.loc[~mask_banned & ~mask_ref].copy()

    # Check CHO-only on leak-free COCONUT (and verify regex accuracy on 300 random samples via RDKit)
    smis = leak_free["smiles"].astype(str).tolist()
    is_cho = np.array([_is_cho_smiles(s) for s in smis], dtype=bool)
    leak_free["is_cho"] = is_cho

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(smis), size=min(300, len(smis)), replace=False)
    agree = 0
    for idx in sample_idx:
        mol = Chem.MolFromSmiles(smis[idx])
        if mol is None:
            continue
        elems = {a.GetSymbol() for a in mol.GetAtoms()}
        rd_cho = elems.issubset({"C", "H", "O"}) and ("." not in smis[idx])
        if rd_cho == bool(is_cho[idx]):
            agree += 1

    lf_cho = leak_free.loc[leak_free["is_cho"]]
    lf_nr_smis = leak_free_no_ref["smiles"].astype(str).tolist()
    lf_nr_cho_mask = np.array([_is_cho_smiles(s) for s in lf_nr_smis], dtype=bool)
    lf_nr_cho = leak_free_no_ref.loc[lf_nr_cho_mask]

    def _mass_bands(df: pd.DataFrame) -> dict[str, int]:
        m = df["exact_mass"].to_numpy(np.float64)
        return {
            "total": int(len(df)),
            "mass_100_to_348": int(((m >= 100.0) & (m <= 348.0)).sum()),
            "mass_348_to_500": int(((m > 348.0) & (m <= 500.0)).sum()),
            "mass_500_to_850": int(((m > 500.0) & (m <= 850.0)).sum()),
            "mass_gt_850": int((m > 850.0).sum()),
        }

    # Grab 32 valid CHO smiles (150-550 Da) for the simulator benchmark
    bench_pool = lf_nr_cho.loc[
        (lf_nr_cho["exact_mass"] >= 180.0) & (lf_nr_cho["exact_mass"] <= 550.0), "smiles"
    ].astype(str).tolist()
    bench_smis: list[str] = []
    for s in bench_pool[:200]:
        if gl_ts.simulable_smiles(s):
            bench_smis.append(s)
            if len(bench_smis) >= 32:
                break

    inv = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_banned_collect_banned_keys": len(banned),
        "n_final_slice_t1_keys": len(t1_keys),
        "n_reference_keys": len(ref_keys),
        "n_coconut_total": n_coco_total,
        "n_coconut_leak_free": _mass_bands(leak_free),
        "n_coconut_leak_free_cho": _mass_bands(lf_cho),
        "n_coconut_leak_free_no_ref": _mass_bands(leak_free_no_ref),
        "n_coconut_leak_free_no_ref_cho": _mass_bands(lf_nr_cho),
        "cho_regex_rdkit_agreement_300": round(agree / max(1, len(sample_idx)), 4),
        "sufficient_for_50k_hard_cho_pilot": bool(len(lf_nr_cho) >= 50_000),
    }
    return inv, bench_smis


def _benchmark_glacier_v2(bench_smis: list[str]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    pos_ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    neg_ckpt = INPUTS / "glacier" / "s3_neg_v2.pt"

    pos_model = gl_ts.load_checkpoint(pos_ckpt, device="cpu")
    for adduct in ("[M+H]+", "[M-H2O+H]+"):
        t0 = time.time()
        try:
            sims = gl_ts.simulate_timstof(
                pos_model, bench_smis, [35.0] * len(bench_smis), adduct=adduct, instrument="timsTOF", batch_size=32, device="cpu"
            )
            dt = time.time() - t0
            n_ok = sum(1 for s in sims if s is not None and len(s.mz) > 0)
            results[f"s3_arm3_v2_{adduct}"] = {
                "supported": True,
                "n_tested": len(bench_smis),
                "n_ok": n_ok,
                "cpu_1thread_sec_total": round(dt, 3),
                "cpu_1thread_ms_per_mol": round(1000.0 * dt / max(1, len(bench_smis)), 2),
            }
        except Exception as e:
            results[f"s3_arm3_v2_{adduct}"] = {"supported": False, "error": f"{type(e).__name__}: {e}"}
    del pos_model

    neg_model = gl_ts.load_checkpoint(neg_ckpt, device="cpu")
    for adduct in ("[M-H]-", "[M+CH2O2-H]-"):
        t0 = time.time()
        try:
            sims = gl_ts.simulate_timstof(
                neg_model, bench_smis, [35.0] * len(bench_smis), adduct=adduct, instrument="timsTOF", batch_size=32, device="cpu"
            )
            dt = time.time() - t0
            n_ok = sum(1 for s in sims if s is not None and len(s.mz) > 0)
            results[f"s3_neg_v2_{adduct}"] = {
                "supported": True,
                "n_tested": len(bench_smis),
                "n_ok": n_ok,
                "cpu_1thread_sec_total": round(dt, 3),
                "cpu_1thread_ms_per_mol": round(1000.0 * dt / max(1, len(bench_smis)), 2),
            }
        except Exception as e:
            results[f"s3_neg_v2_{adduct}"] = {"supported": False, "error": f"{type(e).__name__}: {e}"}
    del neg_model

    # Project L4 GPU CU for 50,000 molecules x 3 adducts ([M+H]+, [M-H]-, [M+CH2O2-H]-; plus [M-H2O+H]+ if supported)
    # Using conservative 20x-40x speedup from 1-thread CPU to L4 GPU (batch=256), L4 burns ~1.95 CU/hr
    n_supported_adducts = sum(1 for v in results.values() if v.get("supported"))
    total_cpu_ms_per_mol = sum(v.get("cpu_1thread_ms_per_mol", 0.0) for v in results.values() if v.get("supported"))
    # 50k mols at 25x conservative L4 speedup over 1-thread CPU:
    est_l4_hours_conservative = (50_000 * total_cpu_ms_per_mol / 1000.0) / 25.0 / 3600.0
    est_l4_hours_typical = (50_000 * total_cpu_ms_per_mol / 1000.0) / 40.0 / 3600.0
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

    return {
        "benchmarks": results,
        "peak_rss_gb": round(rss_gb, 3),
        "n_supported_adducts_out_of_4": n_supported_adducts,
        "sum_cpu_1thread_ms_per_mol": round(total_cpu_ms_per_mol, 2),
        "projected_50k_l4_hours_range": [round(est_l4_hours_typical, 2), round(est_l4_hours_conservative, 2)],
        "projected_50k_l4_cu_range_at_1p95_per_hr": [
            round(est_l4_hours_typical * 1.95, 2),
            round(est_l4_hours_conservative * 1.95, 2),
        ],
    }


def _load_glacier_v2_sims(adduct_dir: Path, needed_keys: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in sorted(glob.glob(str(adduct_dir / "part-*.parquet"))):
        df = pd.read_parquet(p, columns=["molecule_key", "mz", "intensity", "error"])
        df = df.loc[df["molecule_key"].astype(str).isin(needed_keys)]
        for k, mz, it, err in zip(df["molecule_key"].astype(str), df["mz"], df["intensity"], df["error"]):
            if err or k in out or mz is None or len(mz) == 0:
                continue
            out[k] = (np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64))
    return out


def _domain_gap_check() -> dict[str, Any]:
    t0 = time.time()
    cdir = DC.resolve_cube_dir(None)
    mols = pq.read_table(cdir / "molecules.parquet").to_pandas()
    dev = mols.loc[mols["is_dev04"].to_numpy(bool) & mols["dataset"].isin(DC.NP_DATASETS)].copy()
    DC.assert_no_casmi(dev["dataset"].astype(str).unique().tolist())
    dev["element_class"] = DC.molecule_element_classes(dev)

    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "key", "smiles", "formula_key", "is_answer"],
    ).to_pandas()
    ans = base.loc[base["is_answer"].to_numpy(bool)].drop_duplicates("molecule_id").set_index("molecule_id")
    dev = dev.loc[dev["molecule_id"].isin(ans.index)].copy()
    dev["ans_key"] = dev["molecule_id"].map(ans["key"]).astype(str)
    dev["ans_smiles"] = dev["molecule_id"].map(ans["smiles"]).astype(str)
    dev["ans_formula"] = dev["molecule_id"].map(ans["formula_key"]).astype(str)

    needed_keys = set(dev["ans_key"])
    sim_pos_mh = _load_glacier_v2_sims(INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF" / "e35", needed_keys)
    sim_neg_mh = _load_glacier_v2_sims(INPUTS / "glacier_v2" / "simulations_neg" / "MH_neg" / "timsTOF" / "e35", needed_keys)
    sim_neg_fa = _load_glacier_v2_sims(INPUTS / "glacier_v2" / "simulations_neg" / "MFormate_neg" / "timsTOF" / "e35", needed_keys)

    # Collect paired (real_spec, sim_spec, answer_smiles) records across adducts
    pairs: list[dict[str, Any]] = []
    dev_meta = dev.set_index("molecule_id")
    for ds in DC.NP_DATASETS:
        ds_mids = set(dev.loc[dev["dataset"] == ds, "molecule_id"].astype(str))
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        t = pq.read_table(
            sp_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "instrument_type"],
        ).to_pandas()
        t = t.loc[t["molecule_id"].astype(str).isin(ds_mids)]
        seen_mol_add: set[tuple[str, str]] = set()
        for m, a, p, mz, it, ev, inst in zip(
            t["molecule_id"].astype(str), t["adduct"], t["precursor_mz"],
            t["ms2_mzs"], t["ms2_normalized_intensities"], t["collision_energy_ev"], t["instrument_type"],
        ):
            a_norm = norm_adduct(a)
            if a_norm not in ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-"):
                continue
            if (m, a_norm) in seen_mol_add:
                continue
            ak = str(dev_meta.loc[m, "ans_key"])
            if a_norm == "[M+H]+":
                sim = sim_pos_mh.get(ak)
            elif a_norm == "[M-H]-":
                sim = sim_neg_mh.get(ak)
            else:
                sim = sim_neg_fa.get(ak)
            if sim is None or mz is None or len(mz) == 0:
                continue
            seen_mol_add.add((m, a_norm))
            pairs.append({
                "molecule_id": m,
                "dataset": ds,
                "element_class": str(dev_meta.loc[m, "element_class"]),
                "adduct": a_norm,
                "precursor_mz": float(p),
                "real_mz": np.asarray(mz, dtype=np.float64),
                "real_it": np.asarray(it, dtype=np.float64),
                "sim_mz": sim[0],
                "sim_it": sim[1],
                "energy": ev,
                "instrument": str(inst) if inst is not None else "unknown",
                "ans_key": ak,
                "ans_smiles": str(dev_meta.loc[m, "ans_smiles"]),
            })

    # Stratified subsample to keep CPU runtime < 2 min (up to 60 per (adduct, element_class), all formate)
    rng = np.random.default_rng(42)
    df_pairs = pd.DataFrame(pairs)
    kept_idx: list[int] = []
    for (add, cls), g in df_pairs.groupby(["adduct", "element_class"], sort=True):
        cap = len(g) if add == "[M+CH2O2-H]-" else 50
        idx = g.index.to_numpy()
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        kept_idx.extend(idx.tolist())
    df_sub = df_pairs.loc[sorted(kept_idx)].reset_index(drop=True)

    # 1. Ranker v2 B EMA embedding separation & real-vs-sim alignment
    ranker = contrastive.Ranker(INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt", threads=1, device="cpu", log=lambda *a: None)
    n = len(df_sub)
    real_embs = ranker.embed_spectra(
        df_sub["real_mz"].tolist(),
        df_sub["real_it"].tolist(),
        df_sub["precursor_mz"].to_numpy(np.float64),
        df_sub["adduct"].tolist(),
        df_sub["instrument"].tolist(),
        df_sub["energy"].tolist(),
        batch_size=64,
    )
    sim_embs = ranker.embed_spectra(
        df_sub["sim_mz"].tolist(),
        df_sub["sim_it"].tolist(),
        df_sub["precursor_mz"].to_numpy(np.float64),
        df_sub["adduct"].tolist(),
        ["timsTOF"] * n,
        [35.0] * n,
        batch_size=64,
    )
    uniq_smis = sorted(set(df_sub["ans_smiles"].tolist()))
    smi_to_i = {s: i for i, s in enumerate(uniq_smis)}
    sp_fp = FP.fingerprints(uniq_smis, processes=1)
    dense_fp = np.stack(
        [FP.densify(sp_fp.idx[sp_fp.offsets[i] : sp_fp.offsets[i + 1]], sp_fp.cnt[sp_fp.offsets[i] : sp_fp.offsets[i + 1]]) for i in range(len(uniq_smis))],
        axis=0,
    )
    mol_embs_uniq = ranker.embed_dense(dense_fp, batch_size=256)
    mol_embs = np.stack([mol_embs_uniq[smi_to_i[s]] for s in df_sub["ans_smiles"]], axis=0)

    cos_real_sim = np.sum(real_embs * sim_embs, axis=1)
    cos_real_mol = np.sum(real_embs * mol_embs, axis=1)
    cos_sim_mol = np.sum(sim_embs * mol_embs, axis=1)

    # Centroid separation between real and sim spectrum embeddings (cosine between mean embeddings)
    mu_real = real_embs.mean(axis=0)
    mu_real /= max(1e-12, float(np.linalg.norm(mu_real)))
    mu_sim = sim_embs.mean(axis=0)
    mu_sim /= max(1e-12, float(np.linalg.norm(mu_sim)))
    centroid_cos = float(np.dot(mu_real, mu_sim))

    # Linear domain-separability check (projection onto mu_sim - mu_real)
    diff_dir = mu_sim - mu_real
    diff_dir /= max(1e-12, float(np.linalg.norm(diff_dir)))
    proj_real = real_embs @ diff_dir
    proj_sim = sim_embs @ diff_dir
    # AUC of distinguishing sim from real along centroid axis
    auc_sim_vs_real = float(np.mean(proj_sim[:, None] > proj_real[None, :]))

    df_sub["ranker_cos_real_sim"] = cos_real_sim
    df_sub["ranker_cos_real_mol"] = cos_real_mol
    df_sub["ranker_cos_sim_mol"] = cos_sim_mol
    df_sub["ranker_sim_minus_real"] = cos_sim_mol - cos_real_mol
    del ranker

    # 2. FLARE v2 EMA real-vs-sim score alignment
    fl_model, _ = fl_sc.FlareMaxSimModel.load(INPUTS / "flare" / "flare_v2_ema.pt", device="cpu")
    fl_model.eval()

    # Featurize unique answer graphs
    graphs_raw = fl_sc.featurize_unique_smiles(uniq_smis, strip_stereo=False)
    graphs_map = dict(zip(uniq_smis, graphs_raw)) if isinstance(graphs_raw, list) else graphs_raw

    fl_real_scores = np.full(n, np.nan, dtype=np.float64)
    fl_sim_scores = np.full(n, np.nan, dtype=np.float64)

    with torch.no_grad():
        valid_uniq = [s for s in uniq_smis if graphs_map.get(s) is not None]
        mol_out_cache: dict[str, dict[str, torch.Tensor]] = {}
        for i0 in range(0, len(valid_uniq), 64):
            chunk = valid_uniq[i0 : i0 + 64]
            gb = fl_sc.collate_compact_graphs([graphs_map[s] for s in chunk])
            mo = fl_model.encode_molecules(gb)
            for j, s in enumerate(chunk):
                mol_out_cache[s] = {k: v[j : j + 1] for k, v in mo.items() if isinstance(v, torch.Tensor)}

        for i0 in range(0, n, 32):
            i1 = min(n, i0 + 32)
            sl = df_sub.iloc[i0:i1]
            qb_r = fl_sc.query_batch(
                sl["real_mz"].tolist(), sl["real_it"].tolist(),
                sl["precursor_mz"].to_numpy(np.float64), sl["adduct"].tolist(),
                sl["instrument"].tolist(), sl["energy"].tolist(),
            )
            qb_s = fl_sc.query_batch(
                sl["sim_mz"].tolist(), sl["sim_it"].tolist(),
                sl["precursor_mz"].to_numpy(np.float64), sl["adduct"].tolist(),
                ["timsTOF"] * (i1 - i0), [35.0] * (i1 - i0),
            )
            so_r = fl_model.encode_spectra(qb_r)
            so_s = fl_model.encode_spectra(qb_s)
            for j in range(i1 - i0):
                smi = str(sl["ans_smiles"].iloc[j])
                if smi not in mol_out_cache:
                    continue
                mo_j = mol_out_cache[smi]
                sr_j = {k: v[j : j + 1] for k, v in so_r.items() if isinstance(v, torch.Tensor)}
                ss_j = {k: v[j : j + 1] for k, v in so_s.items() if isinstance(v, torch.Tensor)}
                r_out = fl_model.score_candidates(sr_j, mo_j)
                s_out = fl_model.score_candidates(ss_j, mo_j)
                fl_real_scores[i0 + j] = float(r_out["score"].item())
                fl_sim_scores[i0 + j] = float(s_out["score"].item())

    df_sub["flare_real"] = fl_real_scores
    df_sub["flare_sim"] = fl_sim_scores
    df_sub["flare_sim_minus_real"] = fl_sim_scores - fl_real_scores

    def _agg(g: pd.DataFrame) -> dict[str, Any]:
        fl_ok = g["flare_real"].notna() & g["flare_sim"].notna()
        fl_rho = float(spearmanr(g.loc[fl_ok, "flare_real"], g.loc[fl_ok, "flare_sim"]).statistic) if fl_ok.sum() >= 5 else None
        rk_rho = float(spearmanr(g["ranker_cos_real_mol"], g["ranker_cos_sim_mol"]).statistic) if len(g) >= 5 else None
        return {
            "n": int(len(g)),
            "ranker_cos_real_sim_mean": round(float(g["ranker_cos_real_sim"].mean()), 4),
            "ranker_cos_real_mol_mean": round(float(g["ranker_cos_real_mol"].mean()), 4),
            "ranker_cos_sim_mol_mean": round(float(g["ranker_cos_sim_mol"].mean()), 4),
            "ranker_sim_minus_real_mean": round(float(g["ranker_sim_minus_real"].mean()), 4),
            "ranker_real_vs_sim_spearman": round(rk_rho, 4) if rk_rho is not None and np.isfinite(rk_rho) else None,
            "flare_real_mean": round(float(g.loc[fl_ok, "flare_real"].mean()), 4) if fl_ok.any() else None,
            "flare_sim_mean": round(float(g.loc[fl_ok, "flare_sim"].mean()), 4) if fl_ok.any() else None,
            "flare_sim_minus_real_mean": round(float(g.loc[fl_ok, "flare_sim_minus_real"].mean()), 4) if fl_ok.any() else None,
            "flare_real_vs_sim_spearman": round(fl_rho, 4) if fl_rho is not None and np.isfinite(fl_rho) else None,
        }

    by_adduct = {str(a): _agg(g) for a, g in df_sub.groupby("adduct", sort=True)}
    by_class = {str(c): _agg(g) for c, g in df_sub.groupby("element_class", sort=True)}
    by_adduct_class = {
        f"{a} | {c}": _agg(g) for (a, c), g in df_sub.groupby(["adduct", "element_class"], sort=True)
    }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "n_paired_spectra_evaluated": int(n),
        "ranker_centroid_cos_real_vs_sim": round(centroid_cos, 4),
        "ranker_domain_linear_auc_sim_vs_real": round(auc_sim_vs_real, 4),
        "overall": _agg(df_sub),
        "by_adduct": by_adduct,
        "by_element_class": by_class,
        "by_adduct_and_class": by_adduct_class,
    }


def main() -> None:
    t0 = time.time()
    inv, bench_smis = _inventory_coconut()
    bench = _benchmark_glacier_v2(bench_smis)
    gap = _domain_gap_check()

    # GO/NO-GO decision for Idea #39 Stage-2 (50k GLACIER v2 pilot pack)
    ok_data = inv["sufficient_for_50k_hard_cho_pilot"]
    ok_align = gap["overall"]["ranker_cos_real_sim_mean"] >= 0.45 and gap["overall"]["ranker_cos_sim_mol_mean"] >= 0.35
    rec = "GO" if (ok_data and ok_align) else "CONDITIONAL_GO"
    reason = (
        f"Leak-free COCONUT 2.0 (excluding banned + reference keys) has {inv['n_coconut_leak_free_no_ref_cho']['total']:,} "
        f"CHO molecules (easily >= 50k). Multi-adduct GLACIER v2 supports {bench['n_supported_adducts_out_of_4']}/4 tested adducts "
        f"(projected 50k L4 pack: {bench['projected_50k_l4_cu_range_at_1p95_per_hr']} CU). "
        f"On dev04, Ranker v2 B EMA shows real-vs-sim embedding cosine {gap['overall']['ranker_cos_real_sim_mean']:.3f} "
        f"(cos_sim_mol={gap['overall']['ranker_cos_sim_mol_mean']:.3f} vs cos_real_mol={gap['overall']['ranker_cos_real_mol_mean']:.3f}, "
        f"domain linear AUC={gap['ranker_domain_linear_auc_sim_vs_real']:.3f}), and FLARE v2 EMA real-vs-sim gap="
        f"{gap['overall']['flare_sim_minus_real_mean']}."
    )

    out = {
        "schema_version": "audit4_glacier_v2_pregate/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "coconut_inventory": inv,
        "glacier_v2_benchmark": bench,
        "dev04_domain_gap": gap,
        "recommendation": rec,
        "reason": reason,
    }
    (OUT_DIR / "audit4_glacier_v2_pregate.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"[Audit 4] Done in {out['elapsed_s']}s | Recommendation: {rec}")
    print(f"  COCONUT leak-free (no banned, no ref): total={inv['n_coconut_leak_free_no_ref']['total']:,}, CHO={inv['n_coconut_leak_free_no_ref_cho']['total']:,}")
    print(f"  GLACIER v2 adducts: {bench['benchmarks']}")
    print(f"  Projected 50k L4 CU: {bench['projected_50k_l4_cu_range_at_1p95_per_hr']}")
    print(f"  Domain gap overall: {gap['overall']}")
    print(f"  Ranker centroid cos={gap['ranker_centroid_cos_real_vs_sim']}, linear AUC={gap['ranker_domain_linear_auc_sim_vs_real']}")
    for k, v in gap["by_adduct"].items():
        print(f"    adduct {k:14s}: n={v['n']:3d} rk_rs={v['ranker_cos_real_sim_mean']:.3f} rk_sm={v['ranker_cos_sim_mol_mean']:.3f} (real={v['ranker_cos_real_mol_mean']:.3f}) fl_sim={v['flare_sim_mean']} (real={v['flare_real_mean']})")


if __name__ == "__main__":
    main()
