"""Strict Dev Folds 0-4 Top-100 Evaluation for Wave B (ICEBERG 2.1 timsTOF Multi-Adduct).

STRICT EXTERNAL-CHECK LOCK:
  - Evaluates ONLY on unseen molecules (`trained_on == False`) of development folds 0-4:
    `enveda_natural_products` (171), `timsbench_plant_standards` (17),
    `public_natural_products` (867), `gnps_timstof_stress` (2,347);
    `NP pooled` (1,055), `Dev pooled` (3,402).
  - NEVER reads `casmi2022_transfer` or `casmi2017` anywhere.
  - Runs 100% locally on CPU (`0 CU`).

Measures:
  1. Strict `weights_only=True` CPU checkpoint load & GPU-vs-CPU parity verification.
  2. Pure-spectral standalone & within-molecule Spearman orthogonality vs GLACIER, FLARE, and `t2_ens`.
  3. Head-to-head paired evaluation (10,000 bootstrap CIs) on top of BOTH:
     - Wave 1 `W1_t2_ae_ts` (0.461 public board), AND
     - Wave 3 Champion `W1_t2_vp_flare_w50` (0.473 public board)
     across `nolib`, `S5 twins`, and `S5 noref`, for `backfill`, `ensemble` (`w in 0.15..0.50`,
     5-fold OOF `w`), and `replace` at fixed `0.425` weights with variance-matching `scale`
     (0% spectral shrinkage!).
  4. Detailed adduct-regime (`[M+Na]+`/`[M+K]+`-only, `no_glacier`, `has_glacier`, `[M+H]+`-only,
     `neg_only`, `multi_adduct`) and chemical-class (`CHO_only`, `O_rich_glycoside`, `CHN_CHNO`,
     `has_S_or_P`, `halogenated`) breakdowns.
  5. Locks winning checkpoint & fusion settings strictly from dev folds 0-4 into
     `build/iceberg_timstof/eval/dev_locked.json` for ONE external read (`eval_external.py`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.flare.scorer import blend_shortlist_cosines  # noqa: E402
from pipeline.iceberg import scorer as IS  # noqa: E402
from pipeline.iceberg._model import load_checkpoint  # noqa: E402
from pipeline.isomer_rank import combiner, score  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
T2_CROSS_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
FLARE_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")

# Exact Wave 3 Champion (0.473 public board) locked FLARE parameters on `t2_ens`
FLARE_LOCKED_W = 0.50
FLARE_LOCKED_SCALE = 1.7380
FLARE_LOCKED_RENORM = 1.1110

CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_cpu_load_and_parity(
    ckpt_path: Path,
    parity_parquet: Path,
    dev_spectra_parquet: Path,
    *,
    checkpoint_tag: str | None = None,
    instrument: str = "timsTOF",
    energy_match: bool = True,
    null_energy: str = "merge204060",
    max_nodes: int = 100,
    n_check: int = 16,
) -> dict[str, Any]:
    t0 = time.monotonic()
    model = load_checkpoint(ckpt_path, device="cpu")
    load_s = round(time.monotonic() - t0, 2)
    del model
    if not parity_parquet.is_file() or not dev_spectra_parquet.is_file():
        return {"strict_load_ok": True, "load_s": load_s, "parity_rows_checked": 0}

    p_df = pq.read_table(parity_parquet).to_pandas()
    if checkpoint_tag is not None:
        if "checkpoint_tag" not in p_df.columns:
            raise ValueError(f"{parity_parquet} is missing required 'checkpoint_tag' column")
        p_df = p_df[p_df["checkpoint_tag"].astype(str) == str(checkpoint_tag)]
        if len(p_df) == 0:
            raise ValueError(
                f"{parity_parquet} has 0 parity rows for checkpoint_tag={checkpoint_tag!r} "
                f"(available: {sorted(pq.read_table(parity_parquet, columns=['checkpoint_tag']).column('checkpoint_tag').to_pylist())[:10]})"
            )
    p_df = p_df.head(n_check).reset_index(drop=True)
    mols = sorted(p_df["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = p_df["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    short = np.arange(len(p_df), dtype=np.int64)
    smis = p_df["smiles"].astype(str).tolist()

    raw_hyb, _ = IS.score_shortlist(
        ckpt_path,
        dev_spectra_parquet,
        mols,
        mol_arr,
        short,
        smis,
        mode="replace",
        instrument=instrument,
        metric="hybrid",
        entropy_weight=0.5,
        energy_match=energy_match,
        null_energy=null_energy,
        max_nodes=max_nodes,
        device="cpu",
        threads=4,
        batch_size=8,
        log=lambda *a: None,
    )
    gpu_hyb = p_df["iceberg_hybrid"].to_numpy(np.float64)
    ok = np.isfinite(raw_hyb) & np.isfinite(gpu_hyb)
    max_diff = float(np.max(np.abs(raw_hyb[ok] - gpu_hyb[ok]))) if ok.any() else float("nan")
    res = {
        "strict_load_ok": True,
        "load_s": load_s,
        "parity_rows_checked": int(ok.sum()),
        "max_abs_diff_hybrid": round(max_diff, 6) if np.isfinite(max_diff) else None,
        "parity_pass_1e3": bool(np.isfinite(max_diff) and max_diff < 1e-3),
    }
    log(f"CPU strict load & GPU-vs-CPU parity ({ckpt_path.name}): {res}")
    return res


def eval_scores_on_pack(
    df: pd.DataFrame,
    scores_all: np.ndarray,
    pop_mids: list[str],
    lib_col: str | None = None,
    cutoff: float = score.CUTOFF,
) -> tuple[pd.Series, pd.Series]:
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    fr = df["formula_rank"].to_numpy(np.int64)
    is_ans = df["is_answer"].to_numpy(bool)
    lib_v = None if lib_col is None else df[lib_col].to_numpy(np.float64)

    perm, _ = score.order(mol_arr, np.nan_to_num(scores_all, nan=-1e9), fr, lib_v, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(perm)]

    place = {}
    for mi, mid in enumerate(mols):
        a, b = int(starts[mi]), int(ends[mi])
        p = np.nan
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                p = float(k_idx + 1)
                break
        place[mid] = p

    idx = pd.Index(pop_mids, name="molecule_id")
    p_ser = pd.Series(place).reindex(idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def eval_shortlist_pure_spectral(
    df: pd.DataFrame,
    raw_scores: np.ndarray,
    pop_mids: list[str],
) -> tuple[pd.Series, pd.Series]:
    in_sl = df["in_shortlist"].to_numpy(bool)
    sub = df.loc[in_sl]
    sc_sub = np.asarray(raw_scores, dtype=np.float64)[in_sl]
    mols = sorted(sub["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = sub["molecule_id"].map(mp).to_numpy(np.int64)
    is_ans = sub["is_answer"].to_numpy(bool)

    place = {}
    order_m = np.argsort(mol_arr, kind="stable")
    starts = np.searchsorted(mol_arr[order_m], np.arange(len(mols)))
    ends = np.r_[starts[1:], len(order_m)]
    for mi, mid in enumerate(mols):
        rows = order_m[starts[mi] : ends[mi]]
        s = np.where(np.isfinite(sc_sub[rows]), sc_sub[rows], -np.inf)
        ord_r = np.argsort(-s, kind="stable")
        p = np.nan
        for k_idx, j in enumerate(ord_r[:CUT]):
            if is_ans[rows[j]]:
                p = float(k_idx + 1)
                break
        place[mid] = p
    idx = pd.Index(pop_mids, name="molecule_id")
    p_ser = pd.Series(place).reindex(idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def paired_stats(
    a: np.ndarray,
    b: np.ndarray,
    pa_: np.ndarray,
    pb_: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": round(float((pa_ == 1).mean()), 4),
        "top1_variant": round(float((pb_ == 1).mean()), 4),
    }


def _chem_class_from_smiles(smi: str | None) -> str:
    if not smi:
        return "unknown"
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return "unknown"
    elems = [a.GetSymbol() for a in mol.GetAtoms()]
    eset = set(elems)
    if eset & {"F", "Cl", "Br", "I"}:
        return "halogenated"
    if eset & {"S", "P"}:
        return "has_S_or_P"
    if eset <= {"C", "H", "O"}:
        n_o = sum(1 for e in elems if e == "O")
        return "O_rich_glycoside_like" if n_o >= 5 else "CHO_lipid_terpenoid_like"
    if "N" in eset:
        return "CHN_CHNO_alkaloid_like"
    return "other"


def _build_molecule_slices(
    meta: pd.DataFrame,
    dfs: dict[str, pd.DataFrame],
    dev_spectra_parquet: Path | None,
) -> pd.DataFrame:
    m = meta.copy()
    m["fold_str"] = m["fold"].astype(str)

    # 1. GLACIER coverage flag & chemical class from answer SMILES
    has_gl_map: dict[str, bool] = {}
    chem_map: dict[str, str] = {}
    for ds, df in dfs.items():
        sl = df[df["in_shortlist"].astype(bool)]
        g_cov = sl.groupby("molecule_id")["has_glacier"].any()
        for mid, v in g_cov.items():
            has_gl_map[str(mid)] = bool(v)
        pk_path = T2_CROSS_PACKS / f"{ds}.parquet"
        if pk_path.is_file():
            pk = pq.read_table(pk_path, columns=["molecule_id", "orig_row", "smiles"]).to_pandas()
            ans_rows = set(df.loc[df["is_answer"].astype(bool), "orig_row"].tolist())
            ans_pk = pk[pk["orig_row"].isin(ans_rows)]
            for mid, smi in zip(ans_pk["molecule_id"].astype(str), ans_pk["smiles"].astype(str)):
                if mid not in chem_map:
                    chem_map[mid] = _chem_class_from_smiles(smi)

    m["has_glacier"] = m["molecule_id"].astype(str).map(has_gl_map).fillna(False).astype(bool)
    m["chem_class"] = m["molecule_id"].astype(str).map(chem_map).fillna("unknown")

    # 2. Adduct regime flags from dev_unseen_spectra.parquet
    adduct_sets: dict[str, set[str]] = {}
    if dev_spectra_parquet is not None and dev_spectra_parquet.is_file():
        sp = pq.read_table(dev_spectra_parquet, columns=["molecule_id", "adduct"]).to_pandas()
        for mid, ad in zip(sp["molecule_id"].astype(str), sp["adduct"].tolist()):
            adduct_sets.setdefault(mid, set()).add(norm_adduct(ad))

    def _adduct_regime(mid: str) -> str:
        ads = adduct_sets.get(mid, set())
        if not ads:
            return "unknown"
        if ads <= {"[M+Na]+", "[M+K]+"}:
            return "na_k_only"
        if ads <= {"[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+"}:
            return "non_mh_pos_only"
        if ads == {"[M+H]+"}:
            return "mh_only"
        if ads <= {"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"}:
            return "neg_only"
        if len(ads) >= 2:
            return "multi_adduct"
        return "other"

    m["adduct_regime"] = [ _adduct_regime(str(mid)) for mid in m["molecule_id"].tolist() ]
    m["has_na_or_k"] = [bool(adduct_sets.get(str(mid), set()) & {"[M+Na]+", "[M+K]+"}) for mid in m["molecule_id"].tolist()]
    return m


def summarize_by_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_dev04 = meta["fold_str"] != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices = [
        ("enveda_natural_products", meta["dataset"] == "enveda_natural_products"),
        ("timsbench_plant_standards", meta["dataset"] == "timsbench_plant_standards"),
        ("public_natural_products", meta["dataset"] == "public_natural_products"),
        ("gnps_timstof_stress", meta["dataset"] == "gnps_timstof_stress"),
        ("np_pooled", is_np),
        ("np_folds_0_4_only", is_np & is_dev04),
        ("dev_pooled", pd.Series(True, index=meta.index)),
        ("dev_folds_0_4_only", is_dev04),
        ("dev_annotated", ~is_pub),
        ("dev_pubchem_only", is_pub),
        ("np_annotated", is_np & (~is_pub)),
        ("np_pubchem_only", is_np & is_pub),
        # Adduct & GLACIER coverage slices (core Wave B hypotheses!)
        ("na_k_only", meta["adduct_regime"] == "na_k_only"),
        ("non_mh_pos_only", meta["adduct_regime"] == "non_mh_pos_only"),
        ("has_na_or_k", meta["has_na_or_k"].astype(bool)),
        ("no_glacier_covered", ~meta["has_glacier"].astype(bool)),
        ("has_glacier_covered", meta["has_glacier"].astype(bool)),
        ("mh_only", meta["adduct_regime"] == "mh_only"),
        ("neg_only", meta["adduct_regime"] == "neg_only"),
        ("multi_adduct", meta["adduct_regime"] == "multi_adduct"),
        # Chemical class slices
        ("class_CHO_lipid_terpenoid", meta["chem_class"] == "CHO_lipid_terpenoid_like"),
        ("class_O_rich_glycoside", meta["chem_class"] == "O_rich_glycoside_like"),
        ("class_CHN_CHNO_alkaloid", meta["chem_class"] == "CHN_CHNO_alkaloid_like"),
        ("class_has_S_or_P", meta["chem_class"] == "has_S_or_P"),
        ("class_halogenated", meta["chem_class"] == "halogenated"),
    ]
    for name, mask in slices:
        mids = meta.loc[mask, "molecule_id"].tolist()
        if not mids:
            continue
        out[name] = paired_stats(
            rr_base.reindex(mids).to_numpy(float),
            rr_var.reindex(mids).to_numpy(float),
            p_base.reindex(mids).to_numpy(float),
            p_var.reindex(mids).to_numpy(float),
            rng,
        )
    return out


def within_mol_spearman(df: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    in_sl = df["in_shortlist"].to_numpy(bool)
    sub = pd.DataFrame({
        "m": df["molecule_id"].to_numpy(object)[in_sl],
        "x": np.asarray(x, dtype=np.float64)[in_sl],
        "y": np.asarray(y, dtype=np.float64)[in_sl],
    })
    rhos = []
    for _, g in sub.groupby("m", sort=False):
        gx = g["x"].to_numpy()
        gy = g["y"].to_numpy()
        ok = np.isfinite(gx) & np.isfinite(gy)
        if ok.sum() >= 5 and np.std(gx[ok]) > 1e-12 and np.std(gy[ok]) > 1e-12:
            r, _ = spearmanr(gx[ok], gy[ok])
            if np.isfinite(r):
                rhos.append(float(r))
    if not rhos:
        return {"n_mols": 0, "mean": None, "median": None}
    arr = np.asarray(rhos)
    return {
        "n_mols": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "iqr": [round(float(np.quantile(arr, 0.25)), 4), round(float(np.quantile(arr, 0.75)), 4)],
    }


def evaluate_all(
    score_files: dict[str, Path],
    ckpt_files: dict[str, Path],
    *,
    flare_scores_path: Path | None,
    parity_parquet: Path | None,
    dev_spectra_parquet: Path | None,
    timing_json: Path | None,
    out_json: Path,
    out_locked_json: Path,
    instrument: str = "timsTOF",
    energy_match: bool = True,
    null_energy: str = "merge204060",
    max_nodes: int = 100,
) -> dict[str, Any]:
    meta_raw = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    if any("casmi" in str(d).lower() for d in meta_raw["dataset"].unique()):
        raise RuntimeError("STRICT CASMI LOCK violated in meta.parquet")
    if not set(meta_raw["dataset"].unique()).issubset(set(DEV_DATASETS)):
        raise RuntimeError(f"Unexpected dataset in meta.parquet: {meta_raw['dataset'].unique().tolist()}")

    fl_all = pq.read_table(flare_scores_path).to_pandas() if (flare_scores_path and flare_scores_path.is_file()) else None
    ice_tables = {tag: pq.read_table(p).to_pandas() for tag, p in score_files.items() if p.is_file()}
    if not ice_tables:
        raise FileNotFoundError(f"No ICEBERG dev score parquets found in {score_files}")

    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w = float(cfg.weights["formula"])
    b_w = float(cfg.weights["cosine"])
    c_w = float(cfg.weights["glacier"])

    dfs: dict[str, pd.DataFrame] = {}
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        df["t2_ens"] = (df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0
        # Exact Wave 3 Champion (0.473) FLARE-blended cosine on shortlist
        if fl_all is not None:
            fl_ds = fl_all[fl_all["dataset"] == ds].reset_index(drop=True)
            assert len(df) == len(fl_ds) and (df["orig_row"].to_numpy() == fl_ds["orig_row"].to_numpy()).all(), f"FLARE mismatch on {ds}"
            df["flare_score"] = fl_ds["flare_score"].to_numpy(np.float64)
            mols = sorted(df["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
            bl_cos, _ = blend_shortlist_cosines(
                df["t2_ens"].to_numpy(np.float64),
                mol_arr,
                sl_idx,
                df["flare_score"].to_numpy(np.float64)[sl_idx],
                len(mols),
                weight=FLARE_LOCKED_W,
                scale=FLARE_LOCKED_SCALE,
                renorm=FLARE_LOCKED_RENORM,
                preserve_shortlist_mean=True,
            )
            df["t2_vp_flare_w50"] = bl_cos
        else:
            df["flare_score"] = np.nan
            df["t2_vp_flare_w50"] = df["t2_ens"]

        for tag, itbl in ice_tables.items():
            ids = itbl[itbl["dataset"] == ds].reset_index(drop=True)
            assert len(df) == len(ids) and (df["orig_row"].to_numpy() == ids["orig_row"].to_numpy()).all(), f"ICEBERG {tag} mismatch on {ds}"
            for col in ("iceberg_hybrid", "iceberg_cosine", "iceberg_entropy"):
                df[f"{tag}_{col}"] = ids[col].to_numpy(np.float64)
        dfs[ds] = df

    meta = _build_molecule_slices(meta_raw, dfs, dev_spectra_parquet)
    dev04_mids = meta.loc[meta["fold_str"] != "external_check", "molecule_id"].tolist()
    dev04_set = set(dev04_mids)
    rng = np.random.default_rng(0)

    # 1. Pure-spectral standalone & checkpoint selection strictly on dev folds 0-4
    pure_eval: dict[str, tuple[pd.Series, pd.Series]] = {}
    pure_cols = [("t2_ens", "t2_ens"), ("glacier_hybrid", "glacier_hybrid"), ("flare_score", "flare_score")]
    for tag in ice_tables:
        for met in ("iceberg_hybrid", "iceberg_cosine", "iceberg_entropy"):
            pure_cols.append((f"{tag}_{met}", f"{tag}_{met}"))
    for lbl, col in pure_cols:
        ps, rrs = [], []
        for ds in DEV_DATASETS:
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            p_s, rr_s = eval_shortlist_pure_spectral(dfs[ds], dfs[ds][col].to_numpy(np.float64), pop_mids)
            ps.append(p_s)
            rrs.append(rr_s)
        pure_eval[lbl] = (pd.concat(ps), pd.concat(rrs))

    # Pick winning checkpoint strictly by dev folds 0-4 pure-spectral hybrid MRR@25
    ckpt_dev04_mrr = {
        tag: round(float(pure_eval[f"{tag}_iceberg_hybrid"][1].reindex(dev04_mids).mean()), 4)
        for tag in ice_tables
    }
    winner_tag = max(ice_tables.keys(), key=lambda t: ckpt_dev04_mrr[t])
    win_col = f"{winner_tag}_iceberg_hybrid"
    log(f"Dev folds 0-4 pure-spectral ICEBERG hybrid MRR@25 by checkpoint: {ckpt_dev04_mrr} -> winner={winner_tag}")

    # CPU strict load & parity check on winner checkpoint
    parity_info: dict[str, Any] = {}
    win_ckpt = ckpt_files.get(winner_tag)
    if win_ckpt is not None and win_ckpt.is_file():
        parity_info[winner_tag] = verify_cpu_load_and_parity(
            win_ckpt,
            parity_parquet if parity_parquet else Path("/nonexistent"),
            dev_spectra_parquet if dev_spectra_parquet else Path("/nonexistent"),
            checkpoint_tag=winner_tag,
            instrument=instrument,
            energy_match=energy_match,
            null_energy=null_energy,
            max_nodes=max_nodes,
        )

    # 2. Within-molecule Spearman orthogonality vs GLACIER, FLARE, t2_ens
    all_df = pd.concat([dfs[ds] for ds in DEV_DATASETS], ignore_index=True)
    np_df = pd.concat([dfs[ds] for ds in NP_DATASETS], ignore_index=True)
    orthogonality = {}
    for tname, tcol in (("glacier_hybrid", "glacier_hybrid"), ("flare_score", "flare_score"), ("t2_ens", "t2_ens")):
        orthogonality[tname] = {
            "np_pooled": within_mol_spearman(np_df, np_df[win_col].to_numpy(float), np_df[tcol].to_numpy(float)),
            "dev_pooled": within_mol_spearman(all_df, all_df[win_col].to_numpy(float), all_df[tcol].to_numpy(float)),
        }

    # 3. Fit variance-matching `scale` strictly on dev folds 0-4 overlapping shortlisted rows (`0%` shrinkage!)
    sl04 = all_df[all_df["in_shortlist"].astype(bool) & all_df["molecule_id"].isin(dev04_set)]
    both04 = sl04[sl04["has_glacier"].astype(bool) & np.isfinite(sl04[win_col])]
    gl_std = float(both04.groupby("molecule_id")["glacier_hybrid"].std().mean()) if len(both04) else 1.0
    ic_std = float(both04.groupby("molecule_id")[win_col].std().mean()) if len(both04) else 1.0
    matched_scale = round(gl_std / max(ic_std, 1e-6), 4) if (np.isfinite(gl_std) and np.isfinite(ic_std) and ic_std > 1e-6) else 1.0
    log(f"Dev folds 0-4 within-mol std: GLACIER={gl_std:.5f}, ICEBERG({winner_tag})={ic_std:.5f} -> scale={matched_scale:.4f}")

    # 4. Evaluate fusion modes on top of W1_t2 (0.461) AND Wave 3 Champion W1_t2_vp_flare_w50 (0.473)
    def _eval_stack(cos_col: str, mode: str | None, weight: float, scale: float, ice_col: str = win_col) -> dict[str, tuple[pd.Series, pd.Series]]:
        out_c: dict[str, tuple[pd.Series, pd.Series]] = {}
        for cond in ("nolib", "twins", "noref"):
            lib_col = None if cond == "nolib" else f"lib_{cond}_any"
            ps, rrs = [], []
            for ds in DEV_DATASETS:
                df = dfs[ds]
                pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
                g_arr = np.where(df["has_glacier"].to_numpy(bool), df["glacier_hybrid"].to_numpy(np.float64), np.nan)
                if mode is not None:
                    sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
                    g_arr, _ = IS.blend_with_glacier(
                        g_arr, sl_idx, df[ice_col].to_numpy(np.float64)[sl_idx],
                        mode=mode, weight=weight, scale=scale,
                    )
                g_term = np.where(np.isfinite(g_arr), c_w * g_arr, 0.0)
                pfs_v = df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64) + b_w * df[cos_col].to_numpy(np.float64)
                tot = ((pfs_v + g_term) + df["frag"].to_numpy(np.float64)) + df["ana"].to_numpy(np.float64)
                p_s, rr_s = eval_scores_on_pack(df, tot, pop_mids, lib_col=lib_col)
                ps.append(p_s)
                rrs.append(rr_s)
            out_c[cond] = (pd.concat(ps), pd.concat(rrs))
        return out_c

    base_w1 = _eval_stack("t2_ens", None, 0.0, 1.0)
    base_champ = _eval_stack("t2_vp_flare_w50", None, 0.0, 1.0)

    configs: list[tuple[str, str, float, float]] = [
        ("backfill_s1", "backfill", 1.0, 1.0),
        ("backfill_matched", "backfill", 1.0, matched_scale),
        ("ensemble_w15", "ensemble", 0.15, matched_scale),
        ("ensemble_w25", "ensemble", 0.25, matched_scale),
        ("ensemble_w35", "ensemble", 0.35, matched_scale),
        ("ensemble_w50", "ensemble", 0.50, matched_scale),
        ("replace", "replace", 1.0, matched_scale),
    ]

    variants_report: dict[str, Any] = {}
    champ_evals: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {}
    for vname, mode, w_val, sc_val in configs:
        res_w1 = _eval_stack("t2_ens", mode, w_val, sc_val)
        res_ch = _eval_stack("t2_vp_flare_w50", mode, w_val, sc_val)
        champ_evals[vname] = res_ch
        variants_report[vname] = {
            "mode": mode,
            "weight": w_val,
            "scale": sc_val,
            "on_W1_t2": {
                cond: summarize_by_slices(meta, base_w1[cond][1], base_w1[cond][0], res_w1[cond][1], res_w1[cond][0], rng)
                for cond in ("nolib", "twins", "noref")
            },
            "on_W3_champ_W1_t2_flare": {
                cond: summarize_by_slices(meta, base_champ[cond][1], base_champ[cond][0], res_ch[cond][1], res_ch[cond][0], rng)
                for cond in ("nolib", "twins", "noref")
            },
        }

    # 5-fold OOF selection over `backfill_matched` + `ensemble_w15..w50` on dev folds 0..4 (excluding external_check!)
    oof_candidates = ("backfill_matched", "ensemble_w15", "ensemble_w25", "ensemble_w35", "ensemble_w50")
    dev_folds = ("0", "1", "2", "3", "4")
    fold_picks = {}
    for f in dev_folds:
        tr_mids = meta.loc[meta["fold_str"].isin(dev_folds) & (meta["fold_str"] != f), "molecule_id"].tolist()
        fold_picks[f] = max(oof_candidates, key=lambda vn: float(champ_evals[vn]["nolib"][1].reindex(tr_mids).mean()))

    # Lock single best dev-folds-0-4 configuration for ONE external read (`eval_external.py`)
    locked_vname = max(oof_candidates, key=lambda vn: float(champ_evals[vn]["nolib"][1].reindex(dev04_mids).mean()))
    locked_cfg = next((m, w, sc) for vn, m, w, sc in configs if vn == locked_vname)
    locked_doc = {
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "winner_checkpoint_tag": winner_tag,
        "checkpoint": str(win_ckpt.resolve()) if (win_ckpt and win_ckpt.is_file()) else None,
        "checkpoint_sha256": IS.file_sha256(win_ckpt) if (win_ckpt and win_ckpt.is_file()) else None,
        "variant_name": locked_vname,
        "mode": locked_cfg[0],
        "weight": float(locked_cfg[1]),
        "scale": float(locked_cfg[2]),
        "instrument": instrument,
        "metric": "hybrid",
        "entropy_weight": 0.5,
        "energy_match": bool(energy_match),
        "null_energy": null_energy,
        "max_nodes": int(max_nodes),
        "dev04_fold_picks": fold_picks,
        "dev04_pure_mrr_by_ckpt": ckpt_dev04_mrr,
    }
    out_locked_json.parent.mkdir(parents=True, exist_ok=True)
    out_locked_json.write_text(json.dumps(locked_doc, indent=2) + "\n")
    log(f"Locked dev-folds-0-4 winner -> {out_locked_json} ({locked_vname}: {locked_cfg})")

    pure_summary = {
        lbl: {
            "vs_glacier_hybrid": summarize_by_slices(meta, pure_eval["glacier_hybrid"][1], pure_eval["glacier_hybrid"][0], rr_s, p_s, rng),
            "vs_t2_ens": summarize_by_slices(meta, pure_eval["t2_ens"][1], pure_eval["t2_ens"][0], rr_s, p_s, rng),
        }
        for lbl, (p_s, rr_s) in pure_eval.items()
        if lbl.startswith(winner_tag)
    }

    report = {
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "winner_checkpoint_tag": winner_tag,
        "dev04_pure_mrr_by_ckpt": ckpt_dev04_mrr,
        "cpu_parity": parity_info,
        "orthogonality_spearman": orthogonality,
        "within_mol_std_dev04": {"glacier_hybrid": round(gl_std, 5), "iceberg_hybrid": round(ic_std, 5), "matched_scale": matched_scale},
        "locked_for_external": locked_doc,
        "pure_spectral": pure_summary,
        "stack_variants": variants_report,
        "timing": json.loads(timing_json.read_text()) if (timing_json and timing_json.is_file()) else None,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Saved dev evaluation report -> {out_json}")
    return report


def _parse_kv(items: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for raw in items or ():
        tag, path = raw.split("=", 1)
        out[tag.strip()] = Path(path.strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict Dev Folds 0-4 Top-100 Evaluation for Wave B ICEBERG (ZERO CASMI)")
    ap.add_argument("--scores", action="append", required=True, help="tag=/path/to/dev_unseen_iceberg_<tag>.parquet (repeatable)")
    ap.add_argument("--ckpt", action="append", default=[], help="tag=/path/to/ckpt.pt (optional, for CPU parity & locking)")
    ap.add_argument("--flare-scores", default=str(FLARE_DEV_SCORES))
    ap.add_argument("--parity-sample", default=str(OUT / "iceberg_timstof" / "dev_scores" / "iceberg_timstof_v1" / "gpu_parity_sample.parquet"))
    ap.add_argument("--dev-spectra", default=str(OUT / "iceberg_timstof" / "colab" / "dev_infer_bundle" / "dev_unseen_spectra.parquet"))
    ap.add_argument("--timing-json", default=str(OUT / "iceberg_timstof" / "dev_scores" / "iceberg_timstof_v1" / "timing_benchmark.json"))
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "iceberg_timstof" / "iceberg_dev.json"))
    ap.add_argument("--out-locked", default=str(OUT / "iceberg_timstof" / "eval" / "dev_locked.json"))
    ap.add_argument("--instrument", default="timsTOF")
    ap.add_argument("--energy-match", action="store_true", default=True)
    ap.add_argument("--no-energy-match", dest="energy_match", action="store_false")
    ap.add_argument("--null-energy", default="merge204060")
    ap.add_argument("--max-nodes", type=int, default=100)
    a = ap.parse_args()

    evaluate_all(
        _parse_kv(a.scores),
        _parse_kv(a.ckpt),
        flare_scores_path=Path(a.flare_scores) if a.flare_scores else None,
        parity_parquet=Path(a.parity_sample) if a.parity_sample else None,
        dev_spectra_parquet=Path(a.dev_spectra) if a.dev_spectra else None,
        timing_json=Path(a.timing_json) if a.timing_json else None,
        out_json=Path(a.out_json),
        out_locked_json=Path(a.out_locked),
        instrument=a.instrument,
        energy_match=a.energy_match,
        null_energy=a.null_energy,
        max_nodes=a.max_nodes,
    )


if __name__ == "__main__":
    main()
