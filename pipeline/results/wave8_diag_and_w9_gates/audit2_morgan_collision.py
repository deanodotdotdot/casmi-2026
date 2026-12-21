"""Audit 2: Idea #42 Pre-Gate — Morgan-4096 Regioisomer Collision Audit.

On all `np_cho` `places_2_to_3` molecules and `enveda_0_4` `places_2_to_3` molecules in
`dev04_cube` (under both `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c`, `nolib` and `noref`),
computes radius-2 4,096-bit Morgan fingerprint cosine `cos_FP(answer, winner)` (and Tanimoto),
exact bit-collision rates (`>= 0.85`, `>= 0.90`, `>= 0.95`, `== 1.00`), and the fraction of
`places_2_to_3` misses where `ens4` (`cos_ens4_zscore_mean` / `cos_ens4_mean`) ranks
winner > answer while `cos_FP >= 0.85`.

Strictly dev folds 0-4 only (zero CASMI files read).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path(__file__).resolve().parent


def _morgan4096_bits(smiles: str, gen: Any, cache: dict[str, Any]) -> Any:
    if smiles in cache:
        return cache[smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        cache[smiles] = None
        return None
    fp = gen.GetFingerprint(mol)
    cache[smiles] = fp
    return fp


def _fp_cosine_and_tanimoto(fp1: Any, fp2: Any) -> tuple[float, float]:
    if fp1 is None or fp2 is None:
        return float("nan"), float("nan")
    n1 = fp1.GetNumOnBits()
    n2 = fp2.GetNumOnBits()
    if n1 == 0 or n2 == 0:
        return 0.0, 0.0
    inter = (fp1 & fp2).GetNumOnBits()
    cos = inter / math.sqrt(n1 * n2)
    tan = DataStructs.TanimotoSimilarity(fp1, fp2)
    return float(cos), float(tan)


def _analyze_slice(
    name: str,
    mids: set[str],
    ranked_tables: dict[tuple[str, str], pd.DataFrame],
    mode: str,
    ans_map: dict[str, tuple[str, str, str, float, float]],
    cand_ens4_map: dict[tuple[str, str], tuple[float, float]],
    cand_smiles_map: dict[tuple[str, str], tuple[str, str]],
    fp_gen: Any,
    fp_cache: dict[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for (ds, m), tbl_pair in ranked_tables.items():
        if m != mode:
            continue
        tbl = tbl_pair[0] if isinstance(tbl_pair, tuple) else tbl_pair
        sub = tbl.loc[tbl["molecule_id"].isin(mids)]
        if sub.empty:
            continue
        # Rank-1 winner per molecule
        winners = sub.loc[sub["rank"] == 1]
        for _, wrow in winners.iterrows():
            mid = str(wrow["molecule_id"])
            if mid not in ans_map:
                continue
            w_key = str(wrow["key"])
            a_key, a_smi, a_form, a_z, a_m = ans_map[mid]
            if w_key == a_key:
                continue  # not a miss
            w_smi, w_form = cand_smiles_map.get((mid, w_key), ("", ""))
            w_z, w_m = cand_ens4_map.get((mid, w_key), (float("nan"), float("nan")))
            fp_a = _morgan4096_bits(a_smi, fp_gen, fp_cache)
            fp_w = _morgan4096_bits(w_smi, fp_gen, fp_cache)
            cos_fp, tan_fp = _fp_cosine_and_tanimoto(fp_a, fp_w)
            rows.append(
                {
                    "molecule_id": mid,
                    "dataset": ds,
                    "same_formula": bool(w_form == a_form),
                    "cos_fp": cos_fp,
                    "tanimoto_fp": tan_fp,
                    "ens4_z_winner_gt_answer": bool(np.isfinite(w_z) and np.isfinite(a_z) and w_z > a_z),
                    "ens4_mean_winner_gt_answer": bool(np.isfinite(w_m) and np.isfinite(a_m) and w_m > a_m),
                    "winner_promoted": bool(wrow.get("promoted", False)),
                }
            )

    df = pd.DataFrame(rows)
    n = int(len(df))
    if n == 0:
        return {"slice": name, "n": 0}
    cos = df["cos_fp"].to_numpy(np.float64)
    tan = df["tanimoto_fp"].to_numpy(np.float64)
    valid = np.isfinite(cos)
    cos_v = cos[valid]
    tan_v = tan[valid]
    nv = int(valid.sum())

    same_form = df["same_formula"].to_numpy(bool)
    ens4_z_wrong = df["ens4_z_winner_gt_answer"].to_numpy(bool)
    ens4_m_wrong = df["ens4_mean_winner_gt_answer"].to_numpy(bool)
    ge85 = valid & (cos >= 0.85)
    ge90 = valid & (cos >= 0.90)
    ge95 = valid & (cos >= 0.95)
    eq100 = valid & (cos >= 1.0 - 1e-12)

    return {
        "slice": name,
        "n_places_2_to_3": n,
        "n_valid_fp": nv,
        "same_formula_rate": round(float(same_form.mean()), 4),
        "winner_promoted_rate": round(float(df["winner_promoted"].to_numpy(bool).mean()), 4),
        "cos_fp_mean": round(float(np.mean(cos_v)), 4),
        "cos_fp_median": round(float(np.median(cos_v)), 4),
        "cos_fp_p75": round(float(np.quantile(cos_v, 0.75)), 4),
        "cos_fp_p90": round(float(np.quantile(cos_v, 0.90)), 4),
        "tanimoto_median": round(float(np.median(tan_v)), 4),
        "rate_cos_ge_085": round(float(ge85.sum() / nv), 4),
        "count_cos_ge_085": int(ge85.sum()),
        "rate_cos_ge_090": round(float(ge90.sum() / nv), 4),
        "count_cos_ge_090": int(ge90.sum()),
        "rate_cos_ge_095": round(float(ge95.sum() / nv), 4),
        "count_cos_ge_095": int(ge95.sum()),
        "rate_cos_eq_100": round(float(eq100.sum() / nv), 4),
        "count_cos_eq_100": int(eq100.sum()),
        "ens4_z_ranks_winner_gt_answer_rate": round(float(ens4_z_wrong.mean()), 4),
        "ens4_z_wrong_and_cos_ge_085_count": int((ens4_z_wrong & ge85).sum()),
        "ens4_z_wrong_and_cos_ge_085_rate": round(float((ens4_z_wrong & ge85).sum() / nv), 4),
        "ens4_mean_wrong_and_cos_ge_085_count": int((ens4_m_wrong & ge85).sum()),
        "ens4_mean_wrong_and_cos_ge_085_rate": round(float((ens4_m_wrong & ge85).sum() / nv), 4),
        "ens4_z_wrong_and_cos_ge_090_count": int((ens4_z_wrong & ge90).sum()),
        "ens4_z_wrong_and_cos_ge_090_rate": round(float((ens4_z_wrong & ge90).sum() / nv), 4),
        "ens4_z_wrong_and_cos_eq_100_count": int((ens4_z_wrong & eq100).sum()),
        "ens4_z_wrong_and_cos_eq_100_rate": round(float((ens4_z_wrong & eq100).sum() / nv), 4),
    }


def main() -> None:
    t0 = time.time()
    cdir = DC.resolve_cube_dir(None)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    need_chans = sorted(set(J.needed_channels_for_spec(spec)) | {"ranker_ens4"})
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())

    mol_dev = molecules.loc[molecules["is_dev04"].to_numpy(bool)].copy()
    mol_dev["element_class"] = DC.molecule_element_classes(mol_dev)
    np_cho_mids = set(
        mol_dev.loc[
            mol_dev["dataset"].isin(DC.NP_DATASETS) & (mol_dev["element_class"] == "CHO"),
            "molecule_id",
        ].astype(str)
    )
    enveda_mids = set(
        mol_dev.loc[mol_dev["dataset"] == "enveda_natural_products", "molecule_id"].astype(str)
    )
    np_all_mids = set(mol_dev.loc[mol_dev["dataset"].isin(DC.NP_DATASETS), "molecule_id"].astype(str))

    # Build fast lookup maps from base_candidates + ranker_ens4
    ens4_df = channels["ranker_ens4"]
    cand_z = ens4_df["cos_ens4_zscore_mean"].to_numpy(np.float64)
    cand_m = ens4_df["cos_ens4_mean"].to_numpy(np.float64)

    mids_col = base["molecule_id"].astype(str).to_numpy()
    keys_col = base["key"].astype(str).to_numpy()
    smis_col = base["smiles"].astype(str).to_numpy()
    forms_col = base["formula_key"].astype(str).to_numpy()
    is_ans_col = base["is_answer"].to_numpy(bool)

    ans_map: dict[str, tuple[str, str, str, float, float]] = {}
    cand_ens4_map: dict[tuple[str, str], tuple[float, float]] = {}
    cand_smiles_map: dict[tuple[str, str], tuple[str, str]] = {}

    for i in range(len(base)):
        mid = mids_col[i]
        if mid not in np_all_mids:
            continue
        k = keys_col[i]
        cand_ens4_map[(mid, k)] = (float(cand_z[i]), float(cand_m[i]))
        cand_smiles_map[(mid, k)] = (smis_col[i], forms_col[i])
        if is_ans_col[i] and mid not in ans_map:
            ans_map[mid] = (k, smis_col[i], forms_col[i], float(cand_z[i]), float(cand_m[i]))

    # Evaluate both baselines with collect_ranked=True for nolib and noref
    pm_t1a, ranked_t1a = J._evaluate_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=("nolib", "noref"),
        hook=None, cube_dir=cdir, collect_ranked=True, keep=5,
    )
    pm_v2, ranked_v2 = J._evaluate_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=("nolib", "noref"),
        hook=apply_t1a_v2_t1c, cube_dir=cdir, collect_ranked=True, keep=5,
    )

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    fp_cache: dict[str, Any] = {}

    results: dict[str, Any] = {}
    for bname, pm_df, rtables in (
        ("wave_d_s4_t1a", pm_t1a, ranked_t1a),
        ("wave_d_s4_t1a_v2_t1c", pm_v2, ranked_v2),
    ):
        results[bname] = {}
        pm_idx = pm_df.set_index("molecule_id")
        for mode in ("nolib", "noref"):
            pl = pm_idx[f"place_{mode}"]
            p23_all = set(pl.index[(pl >= 2) & (pl <= 3)].astype(str))
            results[bname][mode] = {
                "np_cho_places_2_to_3": _analyze_slice(
                    "np_cho_places_2_to_3", p23_all & np_cho_mids, rtables, mode,
                    ans_map, cand_ens4_map, cand_smiles_map, fp_gen, fp_cache,
                ),
                "enveda_0_4_places_2_to_3": _analyze_slice(
                    "enveda_0_4_places_2_to_3", p23_all & enveda_mids, rtables, mode,
                    ans_map, cand_ens4_map, cand_smiles_map, fp_gen, fp_cache,
                ),
                "np_all_places_2_to_3": _analyze_slice(
                    "np_all_places_2_to_3", p23_all & np_all_mids, rtables, mode,
                    ans_map, cand_ens4_map, cand_smiles_map, fp_gen, fp_cache,
                ),
            }

    # Decision rule for Idea #42 (JESTR 2D-graph tower pilot, 1.8 CU)
    key_stat = results["wave_d_s4_t1a_v2_t1c"]["nolib"]["np_cho_places_2_to_3"]
    key_stat_noref = results["wave_d_s4_t1a_v2_t1c"]["noref"]["np_cho_places_2_to_3"]
    # High collision fraction (>=25% of places_2_to_3 misses have cos_FP >= 0.85 AND ens4 ranks winner > answer) => GO
    collision_rate_nolib = key_stat["ens4_z_wrong_and_cos_ge_085_rate"]
    collision_rate_noref = key_stat_noref["ens4_z_wrong_and_cos_ge_085_rate"]
    cos85_nolib = key_stat["rate_cos_ge_085"]
    if collision_rate_nolib >= 0.25 or cos85_nolib >= 0.35:
        recommendation = "GO"
        reason = (
            f"Substantial Morgan-4096 regioisomer collision on np_cho places_2_to_3: "
            f"cos_FP>=0.85 in {cos85_nolib*100:.1f}% (nolib) / {key_stat_noref['rate_cos_ge_085']*100:.1f}% (noref), "
            f"with ens4 ranking winner > answer while cos_FP>=0.85 in {collision_rate_nolib*100:.1f}% (nolib) / "
            f"{collision_rate_noref*100:.1f}% (noref). Justifies 1.8 CU 2D-graph molecular tower pilot (#42)."
        )
    elif collision_rate_nolib >= 0.12:
        recommendation = "CONDITIONAL_GO"
        reason = (
            f"Moderate Morgan-4096 collision on np_cho places_2_to_3: "
            f"cos_FP>=0.85 in {cos85_nolib*100:.1f}% (nolib), ens4 wrong & cos_FP>=0.85 in "
            f"{collision_rate_nolib*100:.1f}% (nolib) / {collision_rate_noref*100:.1f}% (noref). "
            f"Proceed to #42 only after higher-priority Wave 9 items."
        )
    else:
        recommendation = "NO_GO"
        reason = (
            f"Low Morgan-4096 collision on np_cho places_2_to_3: "
            f"cos_FP>=0.85 in {cos85_nolib*100:.1f}% (nolib), ens4 wrong & cos_FP>=0.85 in "
            f"{collision_rate_nolib*100:.1f}% (nolib) / {collision_rate_noref*100:.1f}% (noref). "
            f"Bottleneck is not Morgan-4096 bit-blindness; DROP #42 before spending 1.8 CU."
        )

    out = {
        "schema_version": "audit2_morgan_collision/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "fingerprint": "RDKit Morgan radius=2, fpSize=4096 (binary bit vector)",
        "results": results,
        "recommendation": recommendation,
        "reason": reason,
    }
    (OUT_DIR / "audit2_morgan_collision.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"[Audit 2] Done in {out['elapsed_s']}s | Recommendation: {recommendation}")
    for bname in ("wave_d_s4_t1a", "wave_d_s4_t1a_v2_t1c"):
        for mode in ("nolib", "noref"):
            for sl in ("np_cho_places_2_to_3", "enveda_0_4_places_2_to_3"):
                r = results[bname][mode][sl]
                print(
                    f"  {bname:20s} {mode:5s} {sl:24s} n={r['n_places_2_to_3']:3d} "
                    f"med_cos={r['cos_fp_median']:.3f} >=0.85:{r['rate_cos_ge_085']*100:4.1f}% "
                    f">=0.90:{r['rate_cos_ge_090']*100:4.1f}% >=0.95:{r['rate_cos_ge_095']*100:4.1f}% "
                    f"==1.0:{r['rate_cos_eq_100']*100:4.1f}% "
                    f"ens4_wrong&>=0.85:{r['ens4_z_wrong_and_cos_ge_085_rate']*100:4.1f}% ({r['ens4_z_wrong_and_cos_ge_085_count']})"
                )


if __name__ == "__main__":
    main()
