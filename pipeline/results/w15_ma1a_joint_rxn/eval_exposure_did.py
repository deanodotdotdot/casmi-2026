"""Exact S0-2 training-exposure (and e180-stratified) DiD audit on dev04 S_sel.

Matches pipeline/results/orth_s0_diff/audit_s0_diff.py::stage_exposure methodology:
- Population: dev04 folds 0-4, S_sel (70% component hash), 8 inspected Enveda mols excluded.
- Strict evaluation lock: refuses any path naming casmi or sealed_1_3; pushes fold/is_dev04/molecule_id
  predicates into parquet reads; never reads baselines/, S_conf, or external_check.
- Strata: molecule_id x same_formula_as_answer x 6 Tanimoto-to-answer bins (stereo-free Morgan r=2).
- Within-molecule z-scores over shortlist rows; weighted mean of within-stratum (seen - unseen) z diff
  (w = min(n_seen, n_unseen)), plus DiD against flare_v2; 2,000-rep scaffold_group_id cluster bootstrap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

from pipeline.evaluation.orthogonal_scorecard import (
    DEV_DATASET_HASHES,
    DEV_FOLDS,
    INSPECTED_ENVEDA_MOLS,
    KEY_COLS,
    OpenedPathManifest,
    is_s_sel,
)
from pipeline.paths import DEV04_CUBE, INPUTS

SEED = 20261206
TANIMOTO_BINS = [-0.01, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01]


def _stereo_free_morgan(smi: str):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return _MORGAN_GEN.GetFingerprint(mol)


def _wboot(per: pd.DataFrame, col: str, w: str, cl: str, n_boot: int = 2000) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    per = per.dropna(subset=[col])
    if len(per) == 0:
        return {"n_strata": 0, "n_clusters": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    g = per.groupby(cl)
    sw = (per[col] * per[w]).groupby(per[cl]).sum().to_numpy(dtype=np.float64)
    ww = g[w].sum().to_numpy(dtype=np.float64)
    point = float(sw.sum() / ww.sum())
    k = len(sw)
    idx = rng.integers(0, k, size=(n_boot, k))
    bs = sw[idx].sum(axis=1) / ww[idx].sum(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return {
        "n_strata": int(len(per)),
        "n_clusters": int(k),
        "mean": round(point, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def _read_pq(manifest: OpenedPathManifest, path: Path, **kwargs) -> pd.DataFrame:
    return manifest.read_parquet(path, **kwargs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal", action="append", default=[], help="name=parquet_path[:col] (col defaults to h2)")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    manifest = OpenedPathManifest()
    mol = _read_pq(
        manifest,
        DEV04_CUBE / "molecules.parquet",
        columns=["molecule_id", "dataset", "fold", "is_dev04"],
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS))],
    )
    assert set(mol["fold"].astype(str)) <= set(DEV_FOLDS) and bool(mol["is_dev04"].all())

    sp_parts = []
    for ds, h in DEV_DATASET_HASHES.items():
        ids = mol.loc[mol["dataset"] == ds, "molecule_id"].astype(str).tolist()
        s = _read_pq(
            manifest,
            INPUTS / "evaluation" / ds / h / "splits.parquet",
            columns=["case_id", "component_id", "scaffold_group_id", "fold"],
            filters=[("case_id", "in", ids), ("fold", "in", list(DEV_FOLDS))],
        )
        sp_parts.append(s.assign(dataset=ds))
    sp = pd.concat(sp_parts, ignore_index=True)
    m = mol.merge(
        sp.rename(columns={"case_id": "molecule_id", "fold": "split_fold"}),
        on=["dataset", "molecule_id"],
    )
    assert len(m) == len(mol) and bool((m["fold"].astype(str) == m["split_fold"].astype(str)).all())
    m["s_sel"] = m["component_id"].map(is_s_sel)
    sel = m[m["s_sel"] & ~m["molecule_id"].isin(INSPECTED_ENVEDA_MOLS)].reset_index(drop=True)
    sel_ids = sel["molecule_id"].astype(str).tolist()

    base = _read_pq(
        manifest,
        DEV04_CUBE / "base_candidates.parquet",
        columns=[*KEY_COLS, "smiles", "formula_key", "is_answer", "in_shortlist"],
        filters=[("molecule_id", "in", sel_ids)],
    )
    base = base.merge(sel[["dataset", "molecule_id", "scaffold_group_id"]], on=["dataset", "molecule_id"])

    # Load controls and baseline w13_t07_h2
    flare = _read_pq(
        manifest,
        DEV04_CUBE / "channels" / "flare_v1_v2.parquet",
        columns=[*KEY_COLS, "flare_v2_score_fe"],
        filters=[("molecule_id", "in", sel_ids)],
    ).rename(columns={"flare_v2_score_fe": "flare_v2"})
    base = base.merge(flare, on=list(KEY_COLS), how="left")

    v2 = _read_pq(
        manifest,
        INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet",
        columns=[*KEY_COLS, "h2"],
        filters=[("molecule_id", "in", sel_ids)],
    ).rename(columns={"h2": "w13_t07_h2"})
    base = base.merge(v2, on=list(KEY_COLS), how="left")

    sig_names = ["w13_t07_h2"]
    for spec in args.signal:
        name, rest = spec.split("=", 1)
        if ":" in rest:
            p_str, col = rest.rsplit(":", 1)
        else:
            p_str, col = rest, "h2"
        df_s = _read_pq(
            manifest,
            Path(p_str),
            columns=[*KEY_COLS, col],
            filters=[("molecule_id", "in", sel_ids)],
        ).rename(columns={col: name})
        base = base.merge(df_s, on=list(KEY_COLS), how="left")
        sig_names.append(name)

    # Load pack molecule & source-level exposure labels
    pk = _read_pq(
        manifest,
        INPUTS / "w13_unified_timstof_pack" / "molecules.parquet",
        columns=["ik14", "is_train_mol", "is_hard_neg_only"],
    ).drop_duplicates("ik14").set_index("ik14")
    real_sp = _read_pq(
        manifest,
        INPUTS / "w13_unified_timstof_pack" / "real_spectra.parquet",
        columns=["ik14", "is_e180"],
    )
    e180_ik14 = set(real_sp.loc[real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    non_e180_real_ik14 = set(real_sp.loc[~real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    del real_sp

    keys = base["key"].astype(str)
    in_pk = keys.isin(pk.index)
    is_tm = keys.map(pk["is_train_mol"]).fillna(False).astype(bool)
    is_hn = keys.map(pk["is_hard_neg_only"]).fillna(False).astype(bool)
    base["exposure"] = np.where(~in_pk, "unseen", np.where(is_tm, "train_mol", np.where(is_hn, "hard_neg_only", "unseen")))

    is_e180_k = keys.isin(e180_ik14)
    is_real_non_e180_k = keys.isin(non_e180_real_ik14)
    base["sub_exposure"] = np.where(
        base["exposure"] != "train_mol",
        base["exposure"],
        np.where(
            is_e180_k & ~is_real_non_e180_k,
            "e180_only_train",
            np.where(
                is_e180_k & is_real_non_e180_k,
                "e180_plus_real_train",
                np.where(is_real_non_e180_k, "real_non_e180_train", "sim_only_train"),
            ),
        ),
    )

    ans = base[base["is_answer"].astype(bool)]
    n_ans_in_pack = int(ans["key"].isin(pk.index).sum())
    assert n_ans_in_pack == 0, f"answer leaked into pack: {n_ans_in_pack}"

    afk = ans.groupby("molecule_id")["formula_key"].agg(set)
    asmi = ans.groupby("molecule_id")["smiles"].first()
    riv = base[~base["is_answer"].astype(bool) & base["molecule_id"].isin(afk.index)].copy()
    riv = riv[riv["in_shortlist"].astype(bool)].copy()
    riv["same_formula"] = [fk in afk[mid] for fk, mid in zip(riv["formula_key"], riv["molecule_id"])]

    fpc: dict[str, Any] = {}
    for smi in pd.concat([asmi, riv["smiles"]]).dropna().unique():
        fpc[smi] = _stereo_free_morgan(smi)
    tani = []
    for mid, smi in zip(riv["molecule_id"], riv["smiles"]):
        fa, fb = fpc.get(asmi[mid]), fpc.get(smi)
        tani.append(DataStructs.TanimotoSimilarity(fa, fb) if fa is not None and fb is not None else np.nan)
    riv["tani_ans"] = tani
    riv["tbin"] = pd.cut(riv["tani_ans"], TANIMOTO_BINS, labels=False)

    # Common rows with flare_v2 + all signals
    all_cols = ["flare_v2", *sig_names]
    dc = riv.dropna(subset=all_cols).copy()
    for chn in all_cols:
        g = dc.groupby("molecule_id")[chn]
        dc[f"z_{chn}"] = (dc[chn] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    dc = dc.dropna(subset=[f"z_{c}" for c in all_cols]).copy()
    dc["stratum"] = dc["molecule_id"].astype(str) + "|" + dc["same_formula"].astype(str) + "|" + dc["tbin"].astype(str)

    def eval_level(col_name: str, lvl: str, label_col: str) -> dict[str, Any]:
        dd = dc[dc[label_col].isin([lvl, "unseen"])].copy()
        dd["x"] = (dd[label_col] == lvl).astype(float)
        counts = dd.groupby("stratum")["x"].nunique()
        valid_strata = counts[counts == 2].index
        st = dd[dd["stratum"].isin(valid_strata)]
        if len(st) == 0:
            return {"n_strata": 0}
        # Vectorized within-stratum means!
        g1 = st[st["x"] == 1].groupby("stratum")
        g0 = st[st["x"] == 0].groupby("stratum")
        n1 = g1.size()
        n0 = g0.size()
        scaf = g1["scaffold_group_id"].first()
        diff_raw = g1[f"z_{col_name}"].mean() - g0[f"z_{col_name}"].mean()
        diff_ctrl = g1["z_flare_v2"].mean() - g0["z_flare_v2"].mean()
        per_raw = pd.DataFrame({"diff": diff_raw, "w": np.minimum(n1, n0), "scaf": scaf})
        per_did = pd.DataFrame({"diff": diff_raw - diff_ctrl, "w": np.minimum(n1, n0), "scaf": scaf})
        return {
            "n_seen_rivals": int((dd["x"] == 1).sum()),
            "raw_shift_z": _wboot(per_raw, "diff", "w", "scaf"),
            "did_vs_flare_v2_z": _wboot(per_did, "diff", "w", "scaf"),
        }

    results: dict[str, Any] = {
        "population": {
            "n_s_sel_molecules": int(len(sel)),
            "n_shortlist_rivals_common": int(len(dc)),
            "n_same_formula_shortlist_rivals": int(dc["same_formula"].sum()),
            "answers_in_pack": n_ans_in_pack,
            "exposure_counts_shortlist": {k: int(v) for k, v in dc["exposure"].value_counts().items()},
            "sub_exposure_counts_shortlist": {k: int(v) for k, v in dc["sub_exposure"].value_counts().items()},
        },
        "signals": {},
        "opened_path_manifest": manifest.to_json(),
    }

    for name in sig_names:
        results["signals"][name] = {
            "train_mol": eval_level(name, "train_mol", "exposure"),
            "hard_neg_only": eval_level(name, "hard_neg_only", "exposure"),
            "e180_only_train": eval_level(name, "e180_only_train", "sub_exposure"),
            "e180_plus_real_train": eval_level(name, "e180_plus_real_train", "sub_exposure"),
            "real_non_e180_train": eval_level(name, "real_non_e180_train", "sub_exposure"),
            "sim_only_train": eval_level(name, "sim_only_train", "sub_exposure"),
        }

    # Also flare_v2 raw shift for sanity check
    results["flare_v2_raw_shift"] = {
        lvl: eval_level("flare_v2", lvl, "exposure")["raw_shift_z"]
        for lvl in ("train_mol", "hard_neg_only")
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Compact print summary
    print(f"S_sel mols={len(sel)}, common shortlist rivals={len(dc)}, answers_in_pack={n_ans_in_pack}")
    print("Sub-exposure counts:", results["population"]["sub_exposure_counts_shortlist"])
    print("\n=== DiD vs flare_v2 (z-score shift, seen - unseen, 95% scaffold CI) ===")
    header = f"{'Signal':24s} | {'train_mol (ALL)':22s} | {'e180_only':22s} | {'real_non_e180':22s} | {'sim_only':22s} | {'hard_neg':22s}"
    print(header)
    print("-" * len(header))
    for name in sig_names:
        row = results["signals"][name]
        def fmt(k):
            d = row[k].get("did_vs_flare_v2_z", {})
            if d.get("mean") is None:
                return "n/a"
            return f"{d['mean']:+.3f} [{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}]"
        print(f"{name:24s} | {fmt('train_mol'):22s} | {fmt('e180_only_train'):22s} | {fmt('real_non_e180_train'):22s} | {fmt('sim_only_train'):22s} | {fmt('hard_neg_only'):22s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
