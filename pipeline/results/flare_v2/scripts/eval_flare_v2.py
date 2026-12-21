"""Strict Dev Folds 0-4 FIRST + ONE Locked External CASMI Evaluation Harness for Wave C2 (`FLARE v2`).

Evaluation discipline (`AGENTS.md`):
  1. `dev` mode (STRICT DEV FOLDS 0-4 ONLY — NEVER reads CASMI!):
     - Verifies `FlareMaxSimModel.load(weights_only=True, strict=True)` on CPU AND checks
       100-molecule GPU-vs-CPU numerical parity (`max_abs_diff < 1e-4`)!
     - Fits variance-matched `flare_scale` and `flare_renorm` ONLY on dev folds 0-4 (strictly
       excluding the 32 dev rows marked `fold == 'external_check'`), ensuring EXACT 0% spectral-weight
       shrinkage relative to `prior`!
     - Compares `FLARE v2` (`best_ema`, `best`, `last`, `ema`) head-to-head against shipped `FLARE v1`
       (`flare_v1_last.pt`) on BOTH:
         a) `W1_t2` baseline (`mean(sim67, sim67_timstof, final30B)`), AND
         b) Wave C1 `ens4_AB_ema` (`mean(ranker_v2_v2_A_best_ema, ranker_v2_v2_B_best_ema, sim67, final30B)`
            with `formate_equal` adduct weights)!
     - Full stratification by dataset, polarity (`pos_only`, `both`, `neg_only`), AND all 10 competition
       adducts (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`,
       `[M-2H2O+H]+`, `[M+Cl]-`, `[M-H2O-H]-`, plus `non_mh`, `na_k`, `water_loss`, `formate_cl`)
       with 10,000-bootstrap paired 95% CIs!
     - Locks `dev_locked.json` containing the dev-chosen winner checkpoint, SHA-256, `flare_mode`,
       `adduct_weights`, `flare_weight`, `flare_scale`, and `flare_renorm`!
  2. `external` mode (REQUIRES `--external` AND `--dev-locked dev_locked.json`!):
     - Refuses to touch `casmi2022_transfer` or `casmi2017` without BOTH `--external` and a valid
       `dev_locked.json` whose SHA-256 matches the checkpoint!
     - Runs ONE locked zero-tuning check on `CASMI 2022 transfer` (`key172`, `pubchem_201`, `unseen_396`,
       `all 468`, polarity & adduct slices) & `CASMI 2017` (`unseen_49`, `all 164`) on BOTH `W1_t2` and
       Wave C1 `ens4_AB_ema`, comparing directly against `W1_t2` (`0.461`), `W1_t2 + FLARE v1` (`0.473`),
       and `W1_ens4_AB_ema`!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph, validate_compact_graph_batch  # noqa: E402
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.flare.scorer import blend_shortlist_cosines, file_sha256, score_shortlist  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    score,
    scorers,
    shortlist,
    simulated,
    stage,
    structure_prior,
    weights as W,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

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
EXTERNAL_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+K]+",
    "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Cl]-", "[M-H2O-H]-",
)
NA_K_ADDUCTS = frozenset({"[M+Na]+", "[M+K]+"})
WATER_LOSS_ADDUCTS = frozenset({"[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"})
FORMATE_CL_ADDUCTS = frozenset({"[M+CH2O2-H]-", "[M+Cl]-"})

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
FLARE_V1_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V1_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
FLARE_V1_DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
RANKER_A_EMA_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt"
RANKER_B_EMA_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
T2_CROSS_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
W1_NEG_DELTA = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
CKPT_S3_ARM3 = INPUTS / "glacier" / "s3_arm3.pt"
RV2_GLACIER_CACHE = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/glacier_cache/MH_35eV")
EXT_BASELINE_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/wave1_stack")
FV2_BUILD = OUT / "flare_v2"

CUT = 25
BOOT = 10000
PARITY_TOL = 1e-4


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_casmi_lock(datasets: list[str] | tuple[str, ...], allow_external: bool) -> None:
    """Hard CASMI lock: refuse any CASMI dataset unless `--external` is explicitly enabled."""
    if not allow_external:
        bad = [d for d in datasets if "casmi" in str(d).lower() or d in EXTERNAL_DATASETS]
        if bad:
            raise SystemExit(f"STRICT CASMI LOCK: refusing to read external dataset(s) {bad} without --external + --dev-locked")


def verify_cpu_load_and_parity(
    ckpt_path: Path,
    parity_parquet: Path,
    dev_spectra_parquet: Path,
    *,
    max_molecules: int = 100,
    tol: float = PARITY_TOL,
) -> dict[str, Any]:
    """Verify strict `weights_only=True` CPU load AND 100-molecule GPU-vs-CPU parity (`< 1e-4`)."""
    ckpt_path = Path(ckpt_path)
    parity_parquet = Path(parity_parquet)
    dev_spectra_parquet = Path(dev_spectra_parquet)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing for CPU parity check: {ckpt_path}")
    if not parity_parquet.is_file():
        raise FileNotFoundError(f"Parity sample parquet missing: {parity_parquet}")
    if not dev_spectra_parquet.is_file():
        raise FileNotFoundError(f"Dev spectra parquet missing for parity check: {dev_spectra_parquet}")

    t0 = time.monotonic()
    model, rec = FlareMaxSimModel.load(ckpt_path, device="cpu")
    model.configure_fast_path(
        sparse_front_end=True,
        ff_fourier_bf16=False,
        use_sdpa=True,
        compile_dreams=False,
        compile_graphormer=False,
    )
    load_s = time.monotonic() - t0

    p_df = pq.read_table(parity_parquet).to_pandas().head(max_molecules)
    if len(p_df) == 0:
        raise ValueError(f"Parity sample parquet has 0 rows: {parity_parquet}")
    s_df = pq.read_table(dev_spectra_parquet).to_pandas()
    mids = set(p_df["molecule_id"].tolist())
    s_df = s_df[(s_df["dataset"] == "enveda_natural_products") & (s_df["molecule_id"].isin(mids))].copy()

    itf = str(rec.get("intensity_transform", "linear"))
    alpha = float(model.scorer.alpha.item())
    gamma = float(model.scorer.gamma.item())
    preset = str(p_df["primary_adduct_weights"].iloc[0]) if "primary_adduct_weights" in p_df.columns else "legacy"
    ad_tbl = contrastive.resolve_adduct_weights(preset)
    max_diffs: dict[str, list[float]] = {k: [] for k in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global")}
    mols_checked = 0
    rows_checked = 0

    for mid, grp in p_df.groupby("molecule_id", sort=False):
        sp_m = s_df[s_df["molecule_id"] == mid]
        if len(sp_m) == 0:
            continue
        mzs = [np.asarray(x, dtype=np.float64) for x in sp_m["ms2_mzs"].tolist()]
        its = [np.asarray(x, dtype=np.float64) for x in sp_m["ms2_normalized_intensities"].tolist()]
        precs = sp_m["precursor_mz"].to_numpy(np.float64).tolist()
        adducts = [norm_adduct(a) for a in sp_m["adduct"].tolist()]
        insts = sp_m["instrument_type"].tolist()
        energies = sp_m["collision_energy_ev"].tolist()
        qb = query_batch(mzs, its, precs, adducts, insts, energies, intensity_transform=itf)
        gs = [featurize_compact_graph(s, canonicalized=False, fp16_x=True) for s in grp["smiles"].tolist()]
        gb = collate_compact_graphs(gs)
        validate_compact_graph_batch(gb)
        with torch.no_grad():
            so = model.encode_spectra(qb)
            mo = model.encode_molecules(gb)
            # Match infer_flare_v2.py chunked fp16 atom_tokens storage for exact 0.0 CPU-vs-CPU parity!
            atom_tokens = mo["atom_tokens"].to(torch.float16).float()
            res = score_candidates(
                so["peak_tokens"], so["peak_mask"], so["peak_weights"], so["global_vec"],
                atom_tokens, mo["atom_mask"], mo["global_vec"],
                alpha=alpha, gamma=gamma,
            )
        has_p = np.array([len(m) > 0 for m in mzs], dtype=bool)
        use = contrastive.used_spectra(has_p)
        w = contrastive.adduct_weights(adducts, ad_tbl)[use]
        for col, rk in (
            ("flare_score", "score"),
            ("flare_maxsim", "maxsim"),
            ("flare_p2a", "p2a"),
            ("flare_a2p", "a2p"),
            ("flare_global", "global"),
        ):
            cpu_v = contrastive.weighted_mean(res[rk].numpy()[use], w, capped=False)
            gpu_v = grp[col].to_numpy(np.float64)
            max_diffs[col].append(float(np.max(np.abs(cpu_v - gpu_v))))
        mols_checked += 1
        rows_checked += int(len(grp))

    if mols_checked == 0:
        raise ValueError(
            f"GPU-vs-CPU parity check matched 0 molecules between {parity_parquet} and {dev_spectra_parquet}"
        )

    summary_diffs = {k: round(float(max(v)), 6) for k, v in max_diffs.items()}
    worst = max(summary_diffs.values())
    if worst >= tol:
        raise RuntimeError(f"GPU-vs-CPU parity FAILED ({worst:.6g} >= {tol}): {summary_diffs}")
    out = {
        "strict_load_ok": True,
        "load_s": round(load_s, 2),
        "parity_molecules_checked": int(mols_checked),
        "parity_rows_checked": int(rows_checked),
        "adduct_weights_preset": preset,
        "max_abs_diff": summary_diffs,
        "worst_abs_diff": worst,
        "tolerance": tol,
        "passed": True,
        "scalars": model.scorer.scalar_values(),
    }
    log(f"CPU strict load & {out['parity_molecules_checked']}-mol GPU-vs-CPU parity PASS: worst={worst:.2e} (< {tol})")
    return out


def paired_stats(a: np.ndarray, b: np.ndarray, pa_: np.ndarray, pb_: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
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
        "top1_base": int((pa_ == 1).sum()),
        "top1_variant": int((pb_ == 1).sum()),
    }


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


def eval_shortlist_pure_spectral(df: pd.DataFrame, raw_scores: np.ndarray, pop_mids: list[str]) -> tuple[pd.Series, pd.Series]:
    in_sl = df["in_shortlist"].to_numpy(bool)
    sub = df.loc[in_sl]
    sc_sub = np.asarray(raw_scores, dtype=np.float64)[in_sl]
    mols = sorted(sub["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = sub["molecule_id"].map(mp).to_numpy(np.int64)
    is_ans = sub["is_answer"].to_numpy(bool)
    order_m = np.argsort(mol_arr, kind="stable")
    starts = np.searchsorted(mol_arr[order_m], np.arange(len(mols)))
    ends = np.r_[starts[1:], len(order_m)]
    place = {}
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


def _attach_adduct_flags(meta: pd.DataFrame, spectra_parquet: Path) -> pd.DataFrame:
    """Attach per-molecule 10-adduct & rare-adduct boolean columns from query spectra."""
    meta = meta.copy()
    if not spectra_parquet.is_file():
        return meta
    sp = pq.read_table(spectra_parquet, columns=["dataset", "molecule_id", "adduct"]).to_pandas()
    sp["na"] = sp["adduct"].map(norm_adduct)
    ads_by_mol = sp.groupby("molecule_id")["na"].agg(set).to_dict()
    mids = meta["molecule_id"].tolist()
    for ad in TARGET_10_ADDUCTS:
        meta[f"has_ad_{ad}"] = [ad in ads_by_mol.get(m, ()) for m in mids]
    meta["has_non_mh"] = [any(a != "[M+H]+" for a in ads_by_mol.get(m, ())) for m in mids]
    meta["has_na_k"] = [bool(ads_by_mol.get(m, set()) & NA_K_ADDUCTS) for m in mids]
    meta["has_water_loss"] = [bool(ads_by_mol.get(m, set()) & WATER_LOSS_ADDUCTS) for m in mids]
    meta["has_formate_cl"] = [bool(ads_by_mol.get(m, set()) & FORMATE_CL_ADDUCTS) for m in mids]
    return meta


def summarize_dev_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_dev04 = meta["fold"].astype(str) != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices: list[tuple[str, pd.Series]] = [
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
        ("dev_pos_only", meta["polarity"] == "pos_only"),
        ("dev_both", meta["polarity"] == "both"),
        ("dev_neg_only", meta["polarity"] == "neg_only"),
        ("np_pos_only", is_np & (meta["polarity"] == "pos_only")),
        ("np_both", is_np & (meta["polarity"] == "both")),
        ("np_neg_only", is_np & (meta["polarity"] == "neg_only")),
    ]
    if "has_non_mh" in meta.columns:
        slices.extend([
            ("adduct_non_mh", meta["has_non_mh"]),
            ("adduct_na_k", meta["has_na_k"]),
            ("adduct_water_loss", meta["has_water_loss"]),
            ("adduct_formate_cl", meta["has_formate_cl"]),
        ])
        for ad in TARGET_10_ADDUCTS:
            col = f"has_ad_{ad}"
            if col in meta.columns:
                slices.append((f"adduct_{ad}", meta[col]))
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


def _load_member_cos_formate_equal(
    ds: str,
    member: str,
    fallback_col: str,
    df: pd.DataFrame,
    orig_rows: np.ndarray,
) -> np.ndarray:
    """Load `formate_equal` weighted-mean cosines for `sim67` / `final30B` when cosine cache exists,
    falling back to `df[fallback_col]` only when unavailable (e.g., `gnps_timstof_stress`, formate=0)."""
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

    try:
        cache_dir = resolve_cosine_cache(member, ds)
    except Exception:
        cache_dir = None
    if cache_dir is not None and (Path(cache_dir) / "record.json").is_file():
        return np.nan_to_num(
            cosine_cache.Cache(cache_dir).combine("formate_equal", pooling="weighted-mean")[orig_rows],
            nan=0.0,
        )
    return df[fallback_col].to_numpy(np.float64)


def _load_or_compute_ens4_cosines_for_dev(
    ds: str,
    df: pd.DataFrame,
    ens4_cache_dir: Path,
    threads: int = 16,
    processes: int = 12,
) -> np.ndarray:
    """Compute/load exact Wave C1 `ens4_AB_ema` (`formate_equal` on ALL 4 members) aligned to `df['orig_row']`."""
    orig_rows = df["orig_row"].to_numpy(np.int64)
    cos_s67 = _load_member_cos_formate_equal(ds, "sim67", "cos_sim67", df, orig_rows)
    cos_f30 = _load_member_cos_formate_equal(ds, "final30B", "cos_final30b", df, orig_rows)

    # 1. Reuse read-only Wave C1 cosine caches directly if both A_best_ema and B_best_ema caches exist!
    c_a = RV22_COSINES / "v2v2_A_best_ema" / ds
    c_b = RV22_COSINES / "v2v2_B_best_ema" / ds
    if (c_a / "record.json").is_file() and (c_b / "record.json").is_file():
        cos_a = np.nan_to_num(cosine_cache.Cache(c_a).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_b = np.nan_to_num(cosine_cache.Cache(c_b).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        return (cos_a + cos_b + cos_s67 + cos_f30) / 4.0

    # 2. Otherwise check compact shortlist-only cache in our own worktree build/
    ens4_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_p = ens4_cache_dir / f"ens4_AB_ema_fe__{ds}.npy"
    if cached_p.is_file():
        arr = np.load(cached_p)
        if len(arr) == len(df):
            return arr.astype(np.float64)

    # 3. Compute ONLY on `df` rows (shortlist + top50) using installed `ranker_v2_v2_A_best_ema.pt` & `B_best_ema.pt`!
    log(f"  [{ds}] Computing compact Wave C1 ens4_AB_ema (formate_equal) cosines on {len(df):,} rows (GNPS cache was pruned)...")
    pk_smis = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["orig_row", "smiles"]).to_pandas()
    assert (pk_smis["orig_row"].to_numpy() == orig_rows).all()
    smis = pk_smis["smiles"].astype(str).tolist()
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    uniq_k = sorted(df["key"].unique().tolist())
    kmap = {k: i for i, k in enumerate(uniq_k)}
    key_codes = df["key"].map(kmap).to_numpy(np.int64)
    k_to_smi = dict(zip(df["key"].tolist(), smis))
    code_smis = np.array([k_to_smi[k] for k in uniq_k], dtype=object)

    cap = json.loads((CAPTURES / ds / "capture.json").read_text())
    spec_r = stage.read_spectra(Path(cap["inputs"]["spectra"]), mols, ranker_columns=True)
    rk_a = contrastive.Ranker(RANKER_A_EMA_CKPT, threads=threads, device="cpu", log=log)
    rk_b = contrastive.Ranker(RANKER_B_EMA_CKPT, threads=threads, device="cpu", log=log)
    res_list = contrastive.cosines_of_several(
        [rk_a, rk_b], mol_arr, key_codes, lambda codes: code_smis[codes], spec_r, len(mols),
        weights="formate_equal", processes=processes, log=log, pooling="weighted-mean",
    )
    cos_a = np.nan_to_num(res_list[0]["cosine"], nan=0.0)
    cos_b = np.nan_to_num(res_list[1]["cosine"], nan=0.0)
    ens4 = (cos_a + cos_b + cos_s67 + cos_f30) / 4.0
    np.save(cached_p, ens4.astype(np.float32))
    return ens4


def _vp_blend_params(sl04: pd.DataFrame, base_col: str, flare_col: str, w_f: float) -> tuple[float, float]:
    """Fit variance-matched `(scale_f, renorm)` STRICTLY on dev folds 0-4 (EXACT 0% spectral-weight shrinkage!)."""
    std_base = float(sl04.groupby("molecule_id")[base_col].std().mean())
    std_fl = float(sl04.groupby("molecule_id")[flare_col].std().mean())
    scale_f = std_base / max(std_fl, 1e-8)
    bl = (1.0 - w_f) * sl04[base_col] + w_f * (scale_f * sl04[flare_col])
    renorm = std_base / max(float(bl.groupby(sl04["molecule_id"]).std().mean()), 1e-8)
    return float(scale_f), float(renorm)


def evaluate_dev(args: argparse.Namespace) -> dict[str, Any]:
    """Strict Dev Folds 0-4 evaluation (ZERO CASMI!) comparing FLARE v2 vs FLARE v1 on W1_t2 & ens4_AB_ema."""
    assert_casmi_lock(DEV_DATASETS, allow_external=False)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_casmi_lock(meta["dataset"].unique().tolist(), allow_external=False)
    meta["fold_str"] = meta["fold"].astype(str)
    meta = _attach_adduct_flags(meta, Path(args.dev_spectra))

    # Load all candidate FLARE v2 checkpoint score parquets
    v2_tables: dict[str, pd.DataFrame] = {}
    for item in args.flare_v2_scores:
        tag, sep, path_s = item.partition("=")
        if not sep:
            raise ValueError(f"--flare-v2-scores expects tag=/path/to/scores.parquet, got {item!r}")
        p = Path(path_s.strip())
        if p.is_file():
            v2_tables[tag.strip()] = pq.read_table(p).to_pandas()
    if not v2_tables:
        raise FileNotFoundError("No valid --flare-v2-scores parquet files found")

    fl_v1_all = pq.read_table(args.flare_v1_scores).to_pandas() if Path(args.flare_v1_scores).is_file() else None

    # 1. CPU strict load + 100-molecule GPU-vs-CPU parity (< 1e-4) — fail fast on missing/mismatched tag!
    parity_info: dict[str, Any] = {}
    ckpt_map: dict[str, Path] = {}
    for item in args.ckpt or []:
        tag, sep, path_s = item.partition("=")
        if not sep:
            raise ValueError(f"--ckpt expects tag=/path/to/ckpt.pt, got {item!r}")
        cp = Path(path_s.strip())
        if not cp.is_file():
            raise FileNotFoundError(f"--ckpt file not found for tag {tag.strip()!r}: {cp}")
        ckpt_map[tag.strip()] = cp
    if args.parity_sample or ckpt_map:
        if not args.parity_sample:
            raise ValueError("--ckpt was provided without --parity-sample; pass --parity-sample to verify GPU-vs-CPU parity")
        par_p = Path(args.parity_sample)
        if not par_p.is_file():
            raise FileNotFoundError(f"--parity-sample not found: {par_p}")
        par_tags = pq.read_table(par_p, columns=["tag"]).column("tag").to_pylist()
        if not par_tags:
            raise ValueError(f"--parity-sample has 0 rows: {par_p}")
        p_df_tag = str(par_tags[0])
        if p_df_tag not in ckpt_map:
            raise ValueError(
                f"Parity sample tag {p_df_tag!r} missing from --ckpt tags {sorted(ckpt_map.keys())}"
            )
        parity_info[p_df_tag] = verify_cpu_load_and_parity(
            ckpt_map[p_df_tag], par_p, Path(args.dev_spectra),
            max_molecules=100, tol=PARITY_TOL,
        )

    # 2. Load 4 dev packs + Wave C1 ens4_AB_ema + FLARE v1 + FLARE v2
    ens4_cache = FV2_BUILD / "eval_cache"
    dfs: dict[str, pd.DataFrame] = {}
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        df["t2_ens"] = (df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0
        df["ens4_AB_ema"] = _load_or_compute_ens4_cosines_for_dev(
            ds, df, ens4_cache, threads=args.threads, processes=args.processes
        )
        if fl_v1_all is not None:
            v1_ds = fl_v1_all[fl_v1_all["dataset"] == ds].reset_index(drop=True)
            assert len(v1_ds) == len(df) and (df["orig_row"].to_numpy() == v1_ds["orig_row"].to_numpy()).all()
            df["v1_flare_score"] = v1_ds["flare_score"].to_numpy(np.float64)
            df["v1_flare_maxsim"] = v1_ds["flare_maxsim"].to_numpy(np.float64)
        for tag, tbl in v2_tables.items():
            t_ds = tbl[tbl["dataset"] == ds].reset_index(drop=True)
            assert len(t_ds) == len(df) and (df["orig_row"].to_numpy() == t_ds["orig_row"].to_numpy()).all()
            for col in t_ds.columns:
                if col.startswith("flare_"):
                    df[f"v2_{tag}__{col}"] = t_ds[col].to_numpy(np.float64)
        dfs[ds] = df

    # 3. Pick winning (tag, adduct_preset) strictly on dev folds 0-4 pure-spectral MRR@25 (NO external_check!)
    dev04_mids = meta.loc[meta["fold_str"] != "external_check", "molecule_id"].tolist()
    dev04_set = set(dev04_mids)
    rng = np.random.default_rng(0)

    cand_pure: dict[str, tuple[pd.Series, pd.Series]] = {}
    pure_cols: list[tuple[str, str]] = [("t2_ens", "t2_ens"), ("ens4_AB_ema", "ens4_AB_ema")]
    if fl_v1_all is not None:
        pure_cols.append(("flare_v1", "v1_flare_score"))
    v2_candidates: list[tuple[str, str, str]] = []  # (label, tag, preset_suffix)
    for tag in v2_tables:
        for suf in ("fe", "ma", "legacy"):
            col = f"v2_{tag}__flare_score_{suf}"
            if col in dfs[DEV_DATASETS[0]].columns:
                lbl = f"v2_{tag}_{suf}"
                pure_cols.append((lbl, col))
                v2_candidates.append((lbl, tag, suf))
        if not any(t == tag for _, t, _ in v2_candidates):
            lbl = f"v2_{tag}"
            pure_cols.append((lbl, f"v2_{tag}__flare_score"))
            v2_candidates.append((lbl, tag, "fe"))

    for lbl, col in pure_cols:
        ps, rrs = [], []
        for ds in DEV_DATASETS:
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            p_s, rr_s = eval_shortlist_pure_spectral(dfs[ds], dfs[ds][col].to_numpy(np.float64), pop_mids)
            ps.append(p_s)
            rrs.append(rr_s)
        cand_pure[lbl] = (pd.concat(ps), pd.concat(rrs))

    win_lbl, win_tag, win_suf = max(
        v2_candidates,
        key=lambda item: float(cand_pure[item[0]][1].reindex(dev04_mids).mean()),
    )
    suf_to_preset = {"fe": "formate_equal", "ma": "multi_adduct", "legacy": "legacy"}
    win_preset = suf_to_preset.get(win_suf, "formate_equal")
    win_col = f"v2_{win_tag}__flare_score_{win_suf}" if f"v2_{win_tag}__flare_score_{win_suf}" in dfs[DEV_DATASETS[0]].columns else f"v2_{win_tag}__flare_score"
    win_ms_col = f"v2_{win_tag}__flare_maxsim_{win_suf}" if f"v2_{win_tag}__flare_maxsim_{win_suf}" in dfs[DEV_DATASETS[0]].columns else f"v2_{win_tag}__flare_maxsim"
    log(f"Dev folds 0-4 pure-spectral winner: {win_lbl} (tag={win_tag}, preset={win_preset}, MRR@25={cand_pure[win_lbl][1].reindex(dev04_mids).mean():.4f})")

    # 4. Variance-preserving blends on W1_t2 AND Wave C1 ens4_AB_ema (EXACT 0% spectral-weight shrinkage!)
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    all_df = pd.concat([dfs[ds] for ds in DEV_DATASETS], ignore_index=True)
    sl04 = all_df[all_df["in_shortlist"].astype(bool) & all_df["molecule_id"].isin(dev04_set)]

    def _eval_w1(base_col: str, flare_col: str | None = None, w_f: float = 0.0, scale_f: float = 1.0, renorm: float = 1.0) -> dict[str, tuple[pd.Series, pd.Series]]:
        out_c: dict[str, tuple[pd.Series, pd.Series]] = {}
        for cond in ("nolib", "twins", "noref"):
            lib_col = None if cond == "nolib" else f"lib_{cond}_any"
            ps, rrs = [], []
            for ds in DEV_DATASETS:
                df = dfs[ds]
                pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
                base_c = df[base_col].to_numpy(np.float64)
                if flare_col is not None and w_f > 0.0:
                    mols = sorted(df["molecule_id"].unique().tolist())
                    mp = {m: i for i, m in enumerate(mols)}
                    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
                    sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
                    fl_sl = df[flare_col].to_numpy(np.float64)[sl_idx]
                    cos_v, _ = blend_shortlist_cosines(
                        base_c, mol_arr, sl_idx, fl_sl, len(mols),
                        weight=w_f, scale=scale_f, renorm=renorm, preserve_shortlist_mean=True,
                    )
                else:
                    cos_v = base_c
                g_term = np.where(df["has_glacier"].to_numpy(bool), c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
                tot = ((df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64) + b_w * cos_v + g_term) + df["frag"].to_numpy(np.float64)) + df["ana"].to_numpy(np.float64)
                p_s, rr_s = eval_scores_on_pack(df, tot, pop_mids, lib_col=lib_col)
                ps.append(p_s)
                rrs.append(rr_s)
            out_c[cond] = (pd.concat(ps), pd.concat(rrs))
        return out_c

    w1_t2_base = _eval_w1("t2_ens")
    w1_ens4_base = _eval_w1("ens4_AB_ema")
    w1_t2_v1 = (
        _eval_w1("t2_ens", "v1_flare_score", w_f=0.50, scale_f=1.7380, renorm=1.1110)
        if fl_v1_all is not None
        else None
    )
    sc_e4_v1, rn_e4_v1 = _vp_blend_params(sl04, "ens4_AB_ema", "v1_flare_score", 0.50) if fl_v1_all is not None else (1.0, 1.0)
    w1_ens4_v1 = (
        _eval_w1("ens4_AB_ema", "v1_flare_score", w_f=0.50, scale_f=sc_e4_v1, renorm=rn_e4_v1)
        if fl_v1_all is not None
        else None
    )

    locked_params: dict[str, dict[str, Any]] = {}
    w1_results: dict[str, Any] = {}
    for base_tag, base_col, base_ref, v1_ref in (
        ("W1_t2", "t2_ens", w1_t2_base, w1_t2_v1),
        ("W1_ens4_AB_ema", "ens4_AB_ema", w1_ens4_base, w1_ens4_v1),
    ):
        for mode_name, fcol in (("combined", win_col), ("maxsim", win_ms_col)):
            sc_f, rn_f = _vp_blend_params(sl04, base_col, fcol, 0.50)
            v_res = _eval_w1(base_col, fcol, w_f=0.50, scale_f=sc_f, renorm=rn_f)
            key_name = f"{base_tag}_vp_flare_v2_{mode_name}_w50"
            locked_params[key_name] = {
                "base": base_tag,
                "mode": mode_name,
                "weight": 0.50,
                "scale": round(sc_f, 4),
                "renorm": round(rn_f, 4),
                "adduct_weights": win_preset,
            }
            w1_results[key_name] = {
                "params": locked_params[key_name],
                **{
                    cond: {
                        "vs_W1_t2": summarize_dev_slices(meta, w1_t2_base[cond][1], w1_t2_base[cond][0], v_res[cond][1], v_res[cond][0], rng),
                        f"vs_{base_tag}": summarize_dev_slices(meta, base_ref[cond][1], base_ref[cond][0], v_res[cond][1], v_res[cond][0], rng),
                        **(
                            {f"vs_{base_tag}_flare_v1": summarize_dev_slices(meta, v1_ref[cond][1], v1_ref[cond][0], v_res[cond][1], v_res[cond][0], rng)}
                            if v1_ref is not None
                            else {}
                        ),
                    }
                    for cond in ("nolib", "twins", "noref")
                },
            }

    # Lock dev_locked.json
    win_ckpt = ckpt_map.get(win_tag)
    dev_locked = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "winner_tag": win_tag,
        "winner_checkpoint": str(win_ckpt.resolve()) if win_ckpt else "",
        "winner_checkpoint_sha256": file_sha256(win_ckpt) if win_ckpt else "",
        "winner_adduct_weights": win_preset,
        "locked_variants": locked_params,
        "parity": parity_info,
    }
    locked_path = Path(args.dev_locked)
    locked_path.parent.mkdir(parents=True, exist_ok=True)
    locked_path.write_text(json.dumps(dev_locked, indent=2) + "\n")

    report = {
        "dev_locked": dev_locked,
        "pure_spectral_vs_t2_ens": {
            lbl: summarize_dev_slices(meta, cand_pure["t2_ens"][1], cand_pure["t2_ens"][0], r_s, p_s, rng)
            for lbl, (p_s, r_s) in cand_pure.items()
            if lbl != "t2_ens"
        },
        "pure_spectral_vs_flare_v1": (
            {
                win_lbl: summarize_dev_slices(
                    meta, cand_pure["flare_v1"][1], cand_pure["flare_v1"][0],
                    cand_pure[win_lbl][1], cand_pure[win_lbl][0], rng,
                )
            }
            if "flare_v1" in cand_pure
            else {}
        ),
        "wave1_variants": w1_results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Dev evaluation DONE (ZERO CASMI) -> {out_p} & locked -> {locked_path}")
    return report


def evaluate_external(args: argparse.Namespace) -> dict[str, Any]:
    """ONE Locked External Check on CASMI 2022 transfer & CASMI 2017 using ONLY `dev_locked.json`."""
    if not args.external:
        raise SystemExit("STRICT CASMI LOCK: --external is required for external CASMI evaluation")
    locked_p = Path(args.dev_locked)
    if not locked_p.is_file():
        raise SystemExit(f"STRICT CASMI LOCK: missing dev_locked.json ({locked_p}); run `dev` evaluation first!")
    locked = json.loads(locked_p.read_text())
    ckpt = Path(args.checkpoint or locked["winner_checkpoint"])
    if not ckpt.is_file():
        raise FileNotFoundError(f"locked checkpoint missing: {ckpt}")
    got_sha = file_sha256(ckpt)
    exp_sha = str(locked.get("winner_checkpoint_sha256") or "").strip()
    if not exp_sha:
        raise SystemExit(f"STRICT CASMI LOCK: dev_locked.json ({locked_p}) missing winner_checkpoint_sha256")
    if got_sha != exp_sha:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch vs dev_locked.json: {got_sha} != {exp_sha}")

    from pipeline.results.flare.scripts import eval_flare_external as EFE
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

    t0 = time.monotonic()
    ref = Reference()
    neg_master = EFE._load_casmi_neg_sims()
    s3_sha = sha256(CKPT_S3_ARM3)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    rng = np.random.default_rng(0)
    adduct_preset = str(locked.get("winner_adduct_weights", "formate_equal"))
    lvars = locked["locked_variants"]

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "dev_locked_path": str(locked_p),
        "checkpoint": str(ckpt),
        "checkpoint_sha256": got_sha,
        "adduct_weights": adduct_preset,
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== ONE LOCKED EXTERNAL CHECK on {ds} ===")
        base_df = pd.read_parquet(EXT_BASELINE_DIR / f"ext_casmi_clean_w1__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        slices = EFE._external_slices(ds, base_df)

        df_t2 = EFE._load_t2_cross_pack(ds, args.processes)
        # Attach Wave C1 ens4_AB_ema cosines onto t2_cross pack for apples-to-apples comparison
        orig_rows = df_t2["orig_row"].to_numpy(np.int64)
        c_a = RV22_COSINES / "v2v2_A_best_ema" / ds
        c_b = RV22_COSINES / "v2v2_B_best_ema" / ds
        cos_a = np.nan_to_num(cosine_cache.Cache(c_a).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_b = np.nan_to_num(cosine_cache.Cache(c_b).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_s67_fe = np.nan_to_num(cosine_cache.Cache(resolve_cosine_cache("sim67", ds)).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_f30_fe = np.nan_to_num(cosine_cache.Cache(resolve_cosine_cache("final30B", ds)).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        df_t2["ens4_AB_ema"] = (cos_a + cos_b + cos_s67_fe + cos_f30_fe) / 4.0

        g_t2, libs_t2, _ = EFE._compute_glacier_and_libs(ds, df_t2, ref, neg_master, s3_sha, rel_sha, None, args.processes)
        mols = sorted(df_t2["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df_t2["molecule_id"].map(mp).to_numpy(np.int64)
        fr = df_t2["formula_rank"].to_numpy(np.int64)
        in_sl = df_t2["in_shortlist"].to_numpy(bool)
        sl_idx = np.flatnonzero(in_sl)
        is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(df_t2["molecule_id"].tolist(), df_t2["key"].tolist())], dtype=bool)
        g_term = np.where(np.isfinite(g_t2), c_w * g_t2, 0.0)

        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        spec_r = stage.read_spectra(Path(inp["spectra"]), mols, ranker_columns=True)
        sl_smis = df_t2["smiles"].iloc[sl_idx].astype(str).tolist()

        # Enrich external slices with 10-adduct & rare-adduct slices matching dev reporting
        ads_by_cid: dict[str, set[str]] = {}
        for m_i, ad_raw in zip(spec_r["mol"].tolist(), spec_r["adduct"]):
            ads_by_cid.setdefault(mols[int(m_i)], set()).add(norm_adduct(ad_raw))
        ext_ad_slices: list[tuple[str, list[str]]] = [
            ("adduct_non_mh", [c for c in pop_index if any(a != "[M+H]+" for a in ads_by_cid.get(c, ()))]),
            ("adduct_na_k", [c for c in pop_index if bool(ads_by_cid.get(c, set()) & NA_K_ADDUCTS)]),
            ("adduct_water_loss", [c for c in pop_index if bool(ads_by_cid.get(c, set()) & WATER_LOSS_ADDUCTS)]),
            ("adduct_formate_cl", [c for c in pop_index if bool(ads_by_cid.get(c, set()) & FORMATE_CL_ADDUCTS)]),
        ]
        for ad in TARGET_10_ADDUCTS:
            ext_ad_slices.append((f"adduct_{ad}", [c for c in pop_index if ad in ads_by_cid.get(c, ())]))
        for s_name, s_cids in ext_ad_slices:
            if s_cids:
                slices[s_name] = pd.Index(s_cids)

        # Score BOTH FLARE v2 (locked) and FLARE v1 (shipped 0.473 baseline) live on CPU for exact paired diffs!
        res_v2 = score_shortlist(
            ckpt, mol_arr, sl_idx, sl_smis, spec_r, len(mols),
            adduct_weights_table=adduct_preset, pooling="weighted-mean",
            device="cpu", threads=args.threads, processes=args.processes, log=log,
        )
        res_v1 = score_shortlist(
            FLARE_V1_CKPT, mol_arr, sl_idx, sl_smis, spec_r, len(mols),
            adduct_weights_table="legacy", pooling="weighted-mean",
            device="cpu", threads=args.threads, processes=args.processes, log=log,
        )

        def _eval_full(cos_v: np.ndarray, lib_key: str | None) -> tuple[pd.Series, pd.Series]:
            pfs_v = df_t2["prior"].to_numpy(np.float64) + a_w * df_t2["formula_llr"].to_numpy(np.float64) + b_w * cos_v
            tot = ((pfs_v + g_term) + df_t2["frag"].to_numpy(np.float64)) + df_t2["ana"].to_numpy(np.float64)
            return EFE._rank_scores(mol_arr, mols, tot, fr, is_ans, pop_index, lib_v=None if lib_key is None else libs_t2[lib_key])

        t2_c = df_t2["t2_ens"].to_numpy(np.float64)
        e4_c = df_t2["ens4_AB_ema"].to_numpy(np.float64)
        v1_t2_cos, _ = blend_shortlist_cosines(t2_c, mol_arr, sl_idx, res_v1["flare_score"], len(mols), weight=0.50, scale=1.7380, renorm=1.1110)

        evals: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {}
        for name, c_arr in (("W1_t2", t2_c), ("W1_t2_flare_v1", v1_t2_cos), ("W1_ens4_AB_ema", e4_c)):
            evals[name] = {
                "nolib": _eval_full(c_arr, None),
                "twins": _eval_full(c_arr, "twins_raw"),
                "noref": _eval_full(c_arr, "noref_raw"),
            }
        for vname, vcfg in lvars.items():
            base_c = t2_c if vcfg["base"] == "W1_t2" else e4_c
            fl_key = "flare_score" if vcfg["mode"] == "combined" else "flare_maxsim"
            b_cos, _ = blend_shortlist_cosines(
                base_c, mol_arr, sl_idx, res_v2[fl_key], len(mols),
                weight=vcfg["weight"], scale=vcfg["scale"], renorm=vcfg["renorm"],
            )
            evals[vname] = {
                "nolib": _eval_full(b_cos, None),
                "twins": _eval_full(b_cos, "twins_raw"),
                "noref": _eval_full(b_cos, "noref_raw"),
            }

        comps: dict[str, Any] = {}
        for vname in lvars:
            comps[vname] = {}
            for cond in ("nolib", "twins", "noref"):
                comps[vname][cond] = {}
                for bname in ("W1_t2", "W1_t2_flare_v1", "W1_ens4_AB_ema"):
                    comps[vname][cond][f"vs_{bname}"] = {
                        sn: paired_stats(
                            evals[bname][cond][1].reindex(sidx).to_numpy(float),
                            evals[vname][cond][1].reindex(sidx).to_numpy(float),
                            evals[bname][cond][0].reindex(sidx).to_numpy(float),
                            evals[vname][cond][0].reindex(sidx).to_numpy(float),
                            rng,
                        )
                        for sn, sidx in slices.items()
                    }

        report["datasets"][ds] = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "flare_v2_info": res_v2["info"],
            "comparisons": comps,
        }

    report["total_seconds"] = round(time.monotonic() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    log(f"LOCKED EXTERNAL CHECK DONE in {report['total_seconds']}s -> {out_p}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pd_cmd = sub.add_parser("dev", help="Strict Dev Folds 0-4 evaluation (ZERO CASMI!)")
    pd_cmd.add_argument("--flare-v2-scores", action="append", required=True, help="tag=/path/to/scores.parquet")
    pd_cmd.add_argument("--ckpt", action="append", default=[], help="tag=/path/to/ckpt.pt")
    pd_cmd.add_argument("--flare-v1-scores", default=str(FLARE_V1_DEV_SCORES))
    pd_cmd.add_argument("--parity-sample", default="")
    pd_cmd.add_argument("--dev-spectra", default=str(FLARE_V1_DEV_SPECTRA))
    pd_cmd.add_argument("--dev-locked", default=str(ROOT / "pipeline" / "results" / "flare_v2" / "dev_locked.json"))
    pd_cmd.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "flare_v2" / "flare_v2_dev.json"))
    pd_cmd.add_argument("--threads", type=int, default=16)
    pd_cmd.add_argument("--processes", type=int, default=12)

    pe_cmd = sub.add_parser("external", help="ONE locked external CASMI check (requires --external + --dev-locked)")
    pe_cmd.add_argument("--external", action="store_true", help="Explicitly unlock CASMI after dev_locked.json is written")
    pe_cmd.add_argument("--dev-locked", required=True)
    pe_cmd.add_argument("--checkpoint", default="")
    pe_cmd.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "flare_v2" / "flare_v2_external.json"))
    pe_cmd.add_argument("--threads", type=int, default=16)
    pe_cmd.add_argument("--processes", type=int, default=12)

    args = ap.parse_args()
    if args.cmd == "dev":
        evaluate_dev(args)
    elif args.cmd == "external":
        evaluate_external(args)


if __name__ == "__main__":
    main()
