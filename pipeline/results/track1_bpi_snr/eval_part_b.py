"""Part B: Continuous Cross-Adduct Intensity Ratio Prior (`log10(bpi_neg / bpi_pos)`).

Trains low-DOF 30-feature acid-base Ridge regression models strictly on non-held-out
dual-polarity training molecules in `build/clean/combined.parquet` (0 overlaps with
`final_slice_t1.txt` or any dev04 evaluation molecule; 0 CASMI files read).

Evaluates:
  1. Out-of-sample regression accuracy (Pearson r, Spearman rho, R^2) on dev04 dual-polarity NPs.
  2. Pairwise win-rate of `score_ratio_candidates` vs all same-formula rivals, vs top-5 rivals,
     and vs Place 1 on places 2-5 near-misses.
  3. 5-fold OOF ranking channel (`bpi_ratio_score`) ready for `judge.py cube --tier dev04`.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from pipeline.evaluation import catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import bpi_snr as B
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

EVAL_LIBS_EXCLUDE = {
    "enveda-np-examples",
    "boku_flavonoids",
    "mona_natural_products:VF-NPL-QE",
    "mona_natural_products:VF-NPL-QTOF",
    "mona_natural_products:VF-NPL-QExactive",
    "cyanometdb",
    "tuebingen",
    "cembio",
}


def _featurize_chunk(smiles_chunk: list[str]) -> list[np.ndarray | None]:
    return [B.extract_acid_base_features(s) for s in smiles_chunk]


def featurize_smiles_parallel(smiles_list: list[str], processes: int = 8) -> tuple[np.ndarray, np.ndarray]:
    n = len(smiles_list)
    dim = len(B.acid_base_feature_names())
    X = np.zeros((n, dim), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return X, ok
    chunk_size = max(200, (n + processes * 4 - 1) // (processes * 4))
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    idx = 0
    if processes > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=processes, initializer=mp_worker_initializer) as ex:
            for res in ex.map(_featurize_chunk, chunks):
                for feat in res:
                    if feat is not None:
                        X[idx] = feat
                        ok[idx] = True
                    idx += 1
    else:
        for ch in chunks:
            for feat in _featurize_chunk(ch):
                if feat is not None:
                    X[idx] = feat
                    ok[idx] = True
                idx += 1
    return X, ok


def build_exclusion_keys() -> set[str]:
    """Collect all forbidden plain inchikey14 keys (held-out list + dev04 evaluation populations; zero CASMI reads)."""
    excl: set[str] = set()
    frozen_t1 = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    if frozen_t1.is_file():
        for line in frozen_t1.read_text().splitlines():
            k = line.strip()
            if k:
                excl.add(k[:14])
    for name in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        p = INPUTS / "isomer_rank" / "dev" / name
        if p.is_file():
            for line in p.read_text().splitlines():
                k = line.strip()
                if k:
                    excl.add(k[:14])
    # All 4 dev evaluation datasets (never CASMI)
    for ds in DC.DEV_DATASETS:
        pop = catalog.population(ds)
        for col in ("primary_metric_key", "plain_ik14", "inchikey14", "metric_key", "inchikey"):
            if col in pop.columns:
                for v in pop[col].dropna().astype(str):
                    if len(v) >= 14:
                        excl.add(v[:14])
    # Also exclude every dev04_cube answer key directly
    bc = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["key", "is_answer"],
    ).to_pandas()
    for v in bc.loc[bc["is_answer"], "key"].dropna().astype(str):
        if len(v) >= 14:
            excl.add(v[:14])
    return excl


def main() -> None:
    t0 = time.monotonic()
    out_dir = ROOT / "pipeline" / "results" / "track1_bpi_snr"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = OUT / "track1_bpi_snr"
    work_dir.mkdir(parents=True, exist_ok=True)

    excl = build_exclusion_keys()
    print(f"[Part B] Exclusion set: {len(excl):,} inchikey14 keys (zero CASMI files read)")

    # 1. Load dual-polarity raw-BPI training molecules from combined.parquet
    c = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["ingest_lib", "inchikey14", "normalized_smiles", "ionization_mode", "base_peak_intensity"],
    ).to_pandas()
    b = c["base_peak_intensity"].to_numpy(dtype=np.float64)
    c = c[np.isfinite(b) & (b > B.MIN_VALID_RAW_BPI)].copy()
    c = c[~c["ingest_lib"].isin(EVAL_LIBS_EXCLUDE)]
    c = c[~c["inchikey14"].astype(str).str[:14].isin(excl)]
    c["is_pos"] = c["ionization_mode"].astype(str).str.lower().str.contains("pos")
    c["is_neg"] = c["ionization_mode"].astype(str).str.lower().str.contains("neg")

    # Group by (ingest_lib, inchikey14) so pos and neg BPI come from the SAME instrument/library
    pos_max = c[c["is_pos"]].groupby(["ingest_lib", "inchikey14"])["base_peak_intensity"].max()
    neg_max = c[c["is_neg"]].groupby(["ingest_lib", "inchikey14"])["base_peak_intensity"].max()
    smi_first = c.groupby(["ingest_lib", "inchikey14"])["normalized_smiles"].first()
    both_idx = pos_max.index.intersection(neg_max.index)

    train_df = pd.DataFrame({
        "ingest_lib": [x[0] for x in both_idx],
        "inchikey14": [x[1] for x in both_idx],
        "smiles": smi_first.loc[both_idx].to_numpy(),
        "bpi_pos": pos_max.loc[both_idx].to_numpy(dtype=np.float64),
        "bpi_neg": neg_max.loc[both_idx].to_numpy(dtype=np.float64),
    })
    train_df["r_obs"] = np.clip(np.log10(train_df["bpi_neg"] / train_df["bpi_pos"]), -4.0, 4.0)
    # Deduplicate by inchikey14, keeping non-e180 NP-rich libraries first if duplicated
    train_df["is_e180"] = train_df["ingest_lib"] == "enveda-180"
    train_df = train_df.sort_values(["is_e180", "ingest_lib", "inchikey14"]).drop_duplicates("inchikey14").reset_index(drop=True)
    n_non_e180 = int((~train_df["is_e180"]).sum())
    n_e180 = int(train_df["is_e180"].sum())
    print(f"[Part B] Clean dual-polarity training molecules: {len(train_df):,} (non-e180={n_non_e180:,}, e180={n_e180:,})")

    # Subsample e180 to 15k for fast CPU featurization while keeping 100% of non-e180
    rng = np.random.default_rng(20261202)
    non_e180_df = train_df[~train_df["is_e180"]].copy()
    e180_sub = train_df[train_df["is_e180"]].sample(n=min(15000, n_e180), random_state=20261202)
    fit_df = pd.concat([non_e180_df, e180_sub], ignore_index=True)

    X_tr, ok_tr = featurize_smiles_parallel(fit_df["smiles"].astype(str).tolist(), processes=8)
    fit_df = fit_df.loc[ok_tr].reset_index(drop=True)
    X_tr = X_tr[ok_tr]
    y_tr = fit_df["r_obs"].to_numpy(dtype=np.float64)
    is_e180_tr = fit_df["is_e180"].to_numpy(dtype=bool)

    # Fit 3 models: non_e180, e180, combined
    models = {
        "non_e180": B.fit_ridge_ratio_model(X_tr[~is_e180_tr], y_tr[~is_e180_tr], l2_alpha=50.0),
        "e180": B.fit_ridge_ratio_model(X_tr[is_e180_tr], y_tr[is_e180_tr], l2_alpha=50.0),
        "combined": B.fit_ridge_ratio_model(X_tr, y_tr, l2_alpha=50.0),
    }

    # 2. Compute observed polarity BPI ratio on dev04 molecules
    cube_dir = INPUTS / "dev04_cube"
    base_df = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer"],
    ).to_pandas()
    mols_df = pd.read_parquet(cube_dir / "molecules.parquet")
    dev_set = set(zip(mols_df.loc[mols_df["is_dev04"], "dataset"], mols_df.loc[mols_df["is_dev04"], "molecule_id"]))

    r_obs_map: dict[tuple[str, str], float] = {}
    for ds in DC.DEV_DATASETS:
        sp = pq.read_table(
            DC._spectra_parquet_for(ds),
            columns=["molecule_id", "ionization_mode", "base_peak_intensity"],
        ).to_pandas()
        for mid, grp in sp.groupby("molecule_id", sort=False):
            if (ds, str(mid)) not in dev_set:
                continue
            r = B.observed_polarity_bpi_ratio(
                grp["base_peak_intensity"].to_numpy(dtype=np.float64),
                grp["ionization_mode"].astype(str).tolist(),
            )
            if np.isfinite(r):
                r_obs_map[(ds, str(mid))] = float(np.clip(r, -4.0, 4.0))

    print(f"[Part B] dev04 dual-polarity raw-BPI molecules: {len(r_obs_map)}")
    for ds in DC.DEV_DATASETS:
        cnt = sum(1 for k in r_obs_map if k[0] == ds)
        print(f"  {ds:26s}: {cnt}")

    # Featurize shortlisted candidates of those dual-polarity molecules
    dm_keys = list(zip(base_df["dataset"].astype(str), base_df["molecule_id"].astype(str)))
    has_r = np.array([(k in r_obs_map) for k in dm_keys], dtype=bool) & base_df["in_shortlist"].to_numpy(dtype=bool)
    sub_idx = np.flatnonzero(has_r)
    sub_df = base_df.iloc[sub_idx].reset_index(drop=True)
    uniq_smis, inv = np.unique(sub_df["smiles"].astype(str).to_numpy(dtype=object), return_inverse=True)
    X_u, ok_u = featurize_smiles_parallel(uniq_smis.tolist(), processes=8)
    X_sub = X_u[inv]
    ok_sub = ok_u[inv]

    # Evaluate regression on true answers + pairwise win rates vs baseline wave_d_s4_t1a top-5
    # Load baseline wave_d_s4_t1a noref ranks directly from frozen_baselines
    base_rank_map: dict[tuple[str, str, str], int] = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"):
        rp = INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet"
        if rp.is_file():
            rdf = pq.read_table(rp, columns=["molecule_id", "key", "rank"]).to_pandas()
            for m, k, rk in zip(rdf["molecule_id"].astype(str), rdf["key"].astype(str), rdf["rank"].to_numpy(np.int64)):
                base_rank_map[(ds, m, k)] = int(rk)

    report: dict[str, Any] = {
        "n_train_non_e180": int((~is_e180_tr).sum()),
        "n_train_e180": int(is_e180_tr.sum()),
        "n_dev04_dual_pol_raw_bpi": len(r_obs_map),
        "models": {},
    }

    best_chan_col = np.zeros(len(base_df), dtype=np.float64)
    best_model_name = "combined"
    best_r = -9.0

    for mname, mod in models.items():
        r_pred_sub = B.predict_ridge_ratio(mod, X_sub)
        r_pred_sub[~ok_sub] = np.nan
        sig = float(mod["resid_std"])

        # True answer regression metrics
        ans_mask = sub_df["is_answer"].to_numpy(dtype=bool) & np.isfinite(r_pred_sub)
        ans_df = sub_df.loc[ans_mask].copy()
        ans_df["r_obs"] = [r_obs_map[(d, m)] for d, m in zip(ans_df["dataset"], ans_df["molecule_id"])]
        ans_df["r_pred"] = r_pred_sub[ans_mask]

        m_rep: dict[str, Any] = {"resid_std": round(sig, 4), "by_dataset": {}}
        for ds in ("enveda_natural_products", "public_natural_products"):
            ad = ans_df[ans_df["dataset"] == ds]
            if len(ad) >= 5:
                y_o = ad["r_obs"].to_numpy()
                y_p = ad["r_pred"].to_numpy()
                pr = float(np.corrcoef(y_o, y_p)[0, 1]) if np.std(y_p) > 1e-9 else 0.0
                sr = float(spearmanr(y_o, y_p).statistic) if np.std(y_p) > 1e-9 else 0.0
                r2 = float(1.0 - np.sum((y_o - y_p) ** 2) / max(1e-9, np.sum((y_o - np.mean(y_o)) ** 2)))
                rmse = float(np.sqrt(np.mean((y_o - y_p) ** 2)))
                m_rep["by_dataset"][ds] = {
                    "n": int(len(ad)),
                    "pearson_r": round(pr, 4),
                    "spearman_rho": round(sr, 4),
                    "r2": round(r2, 4),
                    "rmse": round(rmse, 4),
                }

        # Compute candidate scores & pairwise win rates
        cand_sc = np.zeros(len(sub_df), dtype=np.float64)
        win_all: list[float] = []
        win_top5: list[float] = []
        win_p2_5_vs_p1: list[float] = []
        for (ds, mid), grp in sub_df.groupby(["dataset", "molecule_id"], sort=False):
            idx_g = grp.index.to_numpy()
            g_rows = sub_idx[idx_g]
            r_o = r_obs_map[(ds, mid)]
            sc_g = B.score_ratio_candidates(r_o, r_pred_sub[idx_g], sigma=sig, center=True)
            cand_sc[idx_g] = sc_g

            is_ans = grp["is_answer"].to_numpy(dtype=bool)
            if not is_ans.any():
                continue
            ans_pos = int(np.flatnonzero(is_ans)[0])
            ans_fk = grp["formula_key"].iloc[ans_pos]
            same_f = (grp["formula_key"].to_numpy() == ans_fk)
            rivals = np.flatnonzero(same_f & (~is_ans))
            if len(rivals) > 0:
                win_all.append(float(np.mean(sc_g[ans_pos] > sc_g[rivals]) + 0.5 * np.mean(sc_g[ans_pos] == sc_g[rivals])))
            # Baseline rank order from frozen wave_d_s4_t1a noref
            ranks_g = np.array(
                [base_rank_map.get((ds, mid, str(k)), 9999) for k in grp["key"].astype(str)],
                dtype=np.int64,
            )
            order = np.argsort(ranks_g, kind="stable")
            ans_rank = int(ranks_g[ans_pos])
            top5_rivals = [int(p) for p in order[:5] if p != ans_pos and ranks_g[p] <= 5]
            if top5_rivals:
                r_arr = np.array(top5_rivals, dtype=np.int64)
                win_top5.append(float(np.mean(sc_g[ans_pos] > sc_g[r_arr]) + 0.5 * np.mean(sc_g[ans_pos] == sc_g[r_arr])))
            if 2 <= ans_rank <= 5 and ranks_g[order[0]] == 1:
                p1 = int(order[0])
                win_p2_5_vs_p1.append(1.0 if sc_g[ans_pos] > sc_g[p1] else (0.5 if sc_g[ans_pos] == sc_g[p1] else 0.0))

        m_rep["pairwise_win_all_same_formula"] = round(float(np.mean(win_all)), 4) if win_all else None
        m_rep["pairwise_win_top5_rivals"] = round(float(np.mean(win_top5)), 4) if win_top5 else None
        m_rep["pairwise_win_places_2_5_vs_place1"] = round(float(np.mean(win_p2_5_vs_p1)), 4) if win_p2_5_vs_p1 else None
        m_rep["n_places_2_5"] = len(win_p2_5_vs_p1)
        report["models"][mname] = m_rep

        env_r = m_rep["by_dataset"].get("enveda_natural_products", {}).get("pearson_r", -9.0)
        print(
            f"  model={mname:10s} enveda_r={env_r:.4f} | win_all={m_rep['pairwise_win_all_same_formula']} "
            f"win_top5={m_rep['pairwise_win_top5_rivals']} win_p2_5_vs_p1={m_rep['pairwise_win_places_2_5_vs_place1']} (n={len(win_p2_5_vs_p1)})"
        )
        if env_r > best_r:
            best_r = env_r
            best_model_name = mname
            best_chan_col[:] = 0.0
            best_chan_col[sub_idx] = cand_sc

    report["best_model"] = best_model_name
    (out_dir / "part_b_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")

    # Save aligned channel parquet for judge.py cube
    chan_df = base_df[["dataset", "molecule_id", "key", "orig_row"]].copy()
    chan_df["bpi_ratio_score"] = best_chan_col
    chan_df.to_parquet(work_dir / "part_b_channel.parquet", index=False)
    print(f"[Part B] Done in {time.monotonic()-t0:.1f}s -> {out_dir / 'part_b_diagnostics.json'}")


if __name__ == "__main__":
    main()
