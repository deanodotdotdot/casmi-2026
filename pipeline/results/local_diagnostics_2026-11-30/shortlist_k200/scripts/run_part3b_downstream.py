"""Experiment 3 — Part 3B: Live Downstream `wave_d_s4` MRR@25 Impact on Gate-4 Transition Molecules (Dev Folds 0–4, Unseen).

STRICT RULES:
  - Evaluates ONLY unseen dev folds 0–4 (`enveda_natural_products`, `timsbench_plant_standards`,
    `public_natural_products`, `gnps_timstof_stress`). ZERO CASMI access.
  - Writes ONLY under `/home/dean/mass-spec-exp-cause3-s4-k200/build/cause3_s4_k200/`.
  - Runs REAL LIVE `wave_d_s4` scoring (`ens4_AB_ema zscore_mean` + `Fix 3 formula_llr` + `s3_arm3_v2.pt` +
    `s3_neg_v2.pt` + `flare_v1_last.pt` + `flare_v2_ema.pt` + `iceberg_timstof_inten_best.pt` backfill +
    `frag_v2` + `l=0.0` + `substructure ana` + `combiner_v2.json` + `S5 e180 high_gate`) on:
      * ALL Gate-4 transition molecules across (`S4_K150`, `S4_K200`, `S4_K200_npflagHALF`, `S4_K200_npflagHALF_noobt`) vs `S4_base`
      * PLUS 30 non-transition stability molecules (10 Enveda + 10 Public NP + 10 GNPS with `n_cands > 200`
        already inside `S4_base` top-100 shortlist) to verify zero decoy-intrusion drift & cached-S4 parity!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/home/dean/mass-spec-exp-cause3-s4-k200")
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.evaluation import catalog
from pipeline.flare import scorer as flare_scorer
from pipeline.formula_to_isomer import lookup as flookup
from pipeline.iceberg import scorer as iceberg_scorer
from pipeline.isomer_rank import (
    REFERENCE_DIR,
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    library_match,
    score,
    scorers,
    shortlist,
    spectral_combiner_v2 as scv2,
    stage as rstage,
    structure_prior,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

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
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"

SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
FORENSIC_DIR = Path("/home/dean/mass-spec-exp-forensic-0cu/build/forensic_0cu")
GLACIER_V2_SCORES = Path("/home/dean/mass-spec-exp-spectral-combiner-v2/build/combiner_v2/glacier_v2_dev_scores.parquet")
FLARE_V1_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

EVAL_RUNS = INPUTS / "evaluation_runs"
EVAL_RUNS_SIM67 = INPUTS / "evaluation_runs_sim67"
RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
SIM67_COSINES = INPUTS / "evaluation_cosines" / "sim67"
FINAL30B_COSINES = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B")
GNPS_DEV_CACHE = Path("/home/dean/mass-spec-exp-ranking-structure/build/ranking_structure/dev_cache")

INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
INDEX_NP_SCORE = INDEX_DIR / "index_np_score.npy"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
STRUCTURES_FILE = INPUTS / "isomer_rank" / "analogue" / "structures.parquet"
E180_KEYS_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"

CKPT_G2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_G2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
G2_POS_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_dev")
G2_NEG_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_dev")
CKPT_FL1 = INPUTS / "flare" / "flare_v1_last.pt"
CKPT_FL2 = INPUTS / "flare" / "flare_v2_ema.pt"
CKPT_ICE = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"

OUT_ROOT = ROOT / "build" / "cause3_s4_k200"
LIVE_ROOT = OUT_ROOT / "fix3_live"
LOCAL_G2_CACHE = OUT_ROOT / "glacier_v2_cache"

CUT = 25
BOOT = 10000

# Variants to score live in Part 3B: (name, K, npflag_before, npflag_scale, npobt_before)
VARIANTS: list[tuple[str, int, bool, float, bool]] = [
    ("S4_base", 100, True, 1.0, True),
    ("S4_K150", 150, True, 1.0, True),
    ("S4_K200", 200, True, 1.0, True),
    ("S4_K200_npflagHALF", 200, True, 0.5, True),
    ("S4_K200_npflagHALF_noobt", 200, True, 0.5, False),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK violated: {bad}")


def fast_index_np_scores(idx: flookup.Index, idx_np_arr: np.ndarray, fkeys: np.ndarray, keys_arr: np.ndarray) -> np.ndarray:
    out = np.full(len(fkeys), np.nan, dtype=np.float64)
    if len(fkeys) == 0:
        return out
    order = np.argsort(fkeys, kind="mergesort")
    sf = fkeys[order]
    cuts = np.flatnonzero(np.r_[True, sf[1:] != sf[:-1], True])
    uf = sf[cuts[:-1]]
    spans = idx.spans(uf)
    for i in range(len(uf)):
        a, b = int(spans[i, 0]), int(spans[i, 1])
        if b <= a:
            continue
        r_idx = order[cuts[i] : cuts[i + 1]]
        ek = idx.table.column("key").slice(a, b - a).to_numpy(zero_copy_only=False)
        nv = idx_np_arr[a:b]
        qk = keys_arr[r_idx]
        pos = np.searchsorted(ek, qk)
        pos_c = np.minimum(pos, len(ek) - 1)
        ok = (pos < len(ek)) & (ek[pos_c] == qk)
        if ok.any():
            out[r_idx[ok]] = nv[pos_c[ok]].astype(np.float64)
    return out


def load_fix3_llr_map(ds: str) -> dict[tuple[str, int], float]:
    sc_p = LIVE_ROOT / ds / "formula_rank" / "scores.parquet"
    t = pq.read_table(sc_p, columns=["molecule_id", "formula_key", "llr"])
    mids = t.column("molecule_id").to_pylist()
    fks = t.column("formula_key").to_numpy(zero_copy_only=False).astype(np.uint64)
    llrs = t.column("llr").to_numpy(zero_copy_only=False).astype(np.float64)
    return {(m, int(f)): l for m, f, l in zip(mids, fks.tolist(), llrs.tolist()) if np.isfinite(l)}


def apply_fix3_llr_and_rank(
    mol_arr: np.ndarray,
    mols_list: list[str],
    fkeys: np.ndarray,
    orig_llr: np.ndarray,
    orig_fr: np.ndarray,
    fix3_map: dict[tuple[str, int], float],
) -> tuple[np.ndarray, np.ndarray]:
    new_llr = orig_llr.copy()
    new_fr = orig_fr.copy()
    n_mol = len(mols_list)
    starts = np.searchsorted(mol_arr, np.arange(n_mol))
    ends = np.r_[starts[1:], len(mol_arr)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        mid = mols_list[mi]
        mfk = fkeys[a:b]
        ufk, inv = np.unique(mfk, return_inverse=True)
        u_llr = np.empty(len(ufk), dtype=np.float64)
        for j, fk_v in enumerate(ufk.tolist()):
            v = fix3_map.get((mid, int(fk_v)))
            if v is not None:
                u_llr[j] = v
            else:
                first_j = int(np.flatnonzero(inv == j)[0])
                u_llr[j] = float(orig_llr[a + first_j])
        ord_f = np.lexsort((ufk, -u_llr))
        rk_f = np.empty(len(ufk), dtype=np.int32)
        rk_f[ord_f] = np.arange(1, len(ufk) + 1, dtype=np.int32)
        new_llr[a:b] = u_llr[inv]
        new_fr[a:b] = rk_f[inv]
    return new_llr, new_fr


def eval_place_and_rr(
    mol_arr: np.ndarray,
    scores_all: np.ndarray,
    fr: np.ndarray,
    is_ans: np.ndarray,
    n_mol: int,
    lib_arr: np.ndarray | None = None,
    cutoff: float | np.ndarray = score.CUTOFF,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact rank (1..n_cands, inf if absent) and RR@25 matching stage.py / score.order."""
    perm, _ = score.order(mol_arr, np.nan_to_num(scores_all, nan=-1e9), fr, lib_arr, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    place = np.full(n_mol, np.inf, dtype=np.float64)
    rr = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        a_i, b_i = int(starts[mi]), int(ends[mi])
        rows_m = perm[a_i:b_i]
        hits = np.flatnonzero(is_ans[rows_m])
        if len(hits):
            p = float(hits[0] + 1)
            place[mi] = p
            if p <= CUT:
                rr[mi] = 1.0 / p
    return place, rr


def paired_ci(
    base_rr: np.ndarray,
    var_rr: np.ndarray,
    base_pl: np.ndarray,
    var_pl: np.ndarray,
    seed: int = 20261130,
) -> dict[str, Any]:
    x = var_rr - base_rr
    if len(x) == 0:
        return {"n": 0, "base": 0.0, "var": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "better": 0, "worse": 0, "top1_base": 0, "top1_var": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        rng = np.random.default_rng(seed)
        boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 5), round(float(np.quantile(boot, 0.975)), 5)]
    return {
        "n": int(len(x)),
        "base": round(float(base_rr.mean()), 5),
        "var": round(float(var_rr.mean()), 5),
        "delta": round(float(x.mean()), 5),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((base_pl == 1.0).sum()),
        "top1_var": int((var_pl == 1.0).sum()),
    }


def compute_cached_s4_baseline(cv2_cfg: dict[str, Any], w_ship: dict[str, Any]) -> dict[str, dict[tuple[str, str], tuple[float, float]]]:
    """Reproduce exact `forensic_0cu` cached `S4` baseline (nolib & noref with e180 high_gate) across all 3,370 dev 0-4 mols."""
    log("Computing cached S4 baseline (nolib & noref e180 high_gate) across all 3,370 unseen dev 0-4 mols...")
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    reg_by_mid = {m: scv2.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist()}

    rk4 = pq.read_table(FORENSIC_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    g2 = pq.read_table(GLACIER_V2_SCORES, columns=["glacier_v2_hybrid"]).to_pandas()
    fl1 = pq.read_table(FLARE_V1_SCORES, columns=["flare_score"]).to_pandas()
    fl2 = pq.read_table(FLARE_V2_SCORES, columns=["flare_score_fe"]).to_pandas()
    ice = pq.read_table(ICEBERG_SCORES, columns=["iceberg_hybrid"]).to_pandas()
    fv2 = pq.read_table(FORENSIC_DIR / "frag_v2_dev.parquet", columns=["raw_frag_v2", "raw_loss_v2"]).to_pandas()
    f3 = pq.read_table(FORENSIC_DIR / "fix3_formula_llr_dev.parquet", columns=["fix3_formula_llr"]).to_pandas()
    excl_keys = score.load_excluded_keys(E180_KEYS_PATH)
    ref = Reference(REFERENCE_DIR)

    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, an_w = float(w_ship["f"]), float(w_ship["an"])
    # l_w = 0.0 (loss_weight_floor = 0.0!)

    out: dict[str, dict[tuple[str, str], tuple[float, float]]] = {"nolib": {}, "noref": {}}
    off = 0
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        n = len(df)
        sl_s = slice(off, off + n)
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        short = np.flatnonzero(df["in_shortlist"].to_numpy(bool))

        prior = df["prior"].to_numpy(np.float64)
        fllr = f3["fix3_formula_llr"].iloc[sl_s].to_numpy(np.float64)
        rk = rk4["cos_ens4_zscore_mean"].iloc[sl_s].to_numpy(np.float64)
        gl = g2["glacier_v2_hybrid"].iloc[sl_s].to_numpy(np.float64)
        f1v = fl1["flare_score"].iloc[sl_s].to_numpy(np.float64)
        f2v = fl2["flare_score_fe"].iloc[sl_s].to_numpy(np.float64)
        icv = ice["iceberg_hybrid"].iloc[sl_s].to_numpy(np.float64)
        frag_t = f_w * fv2["raw_frag_v2"].iloc[sl_s].to_numpy(np.float64)
        ana_t = an_w * df["raw_ana"].to_numpy(np.float64)

        base_total = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        base_sp_short = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        ch_vals = {"ranker": rk[short], "glacier": gl[short], "flare_v1": f1v[short], "flare_v2": f2v[short], "iceberg": icv[short]}
        regimes = [reg_by_mid[m] for m in mols]
        new_sp_short, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, len(mols), ch_vals, base_sp_short, regimes)
        total = base_total.copy()
        total[short] = prior[short] + a_w * fllr[short] + frag_t[short] + ana_t[short] + new_sp_short

        fr = df["formula_rank"].to_numpy(np.int64)
        is_ans = df["is_answer"].to_numpy(bool)
        pl_nl, rr_nl = eval_place_and_rr(mol_arr, total, fr, is_ans, len(mols), lib_arr=None)

        # Exact S5 e180 high_gate noref library match
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = rstage.read_spectra(sp_p, mols)
        hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
        keys_pa = pa.array(df["key"].astype(str).tolist(), pa.string())
        lib_res = library_match.apply_library_matching(
            reference=ref, mol=mol_arr, keys=keys_pa, molecules=mols, spec=spec, hide=hide_p,
            total_score=total, library_mode="fragment_max", library_metric="entropy",
            library_cross_adduct=True, library_min_matched=2, lib_weight=score.LIB_WEIGHT,
            lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
            e180_exclude_keys=E180_KEYS_PATH, eff_e180_policy="high_gate",
            e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4, listnet_cfg=None,
            log=lambda *a: None,
        )
        cut_arr = np.where(lib_res["e180_mask"], 0.90, score.CUTOFF) if lib_res["e180_mask"] is not None else score.CUTOFF
        pl_nr, rr_nr = eval_place_and_rr(mol_arr, total, fr, is_ans, len(mols), lib_arr=lib_res["library"], cutoff=cut_arr)

        for mi, mid in enumerate(mols):
            out["nolib"][(ds, mid)] = (float(pl_nl[mi]), float(rr_nl[mi]))
            out["noref"][(ds, mid)] = (float(pl_nr[mi]), float(rr_nr[mi]))
        off += n

    # Log quick sanity check vs forensic_0cu S4 headline (NP04 noref=0.6666, nolib=0.7532)
    m04 = meta[meta["fold"].astype(str) != "external_check"]
    np_m = m04[m04["dataset"].isin(NP_DATASETS)]
    nl_np = np.mean([out["nolib"].get((r.dataset, r.molecule_id), (np.inf, 0.0))[1] for r in np_m.itertuples(index=False)])
    nr_np = np.mean([out["noref"].get((r.dataset, r.molecule_id), (np.inf, 0.0))[1] for r in np_m.itertuples(index=False)])
    env_m = m04[m04["dataset"] == "enveda_natural_products"]
    nr_env = np.mean([out["noref"].get((r.dataset, r.molecule_id), (np.inf, 0.0))[1] for r in env_m.itertuples(index=False)])
    gn_m = m04[m04["dataset"] == "gnps_timstof_stress"]
    nr_gn = np.mean([out["noref"].get((r.dataset, r.molecule_id), (np.inf, 0.0))[1] for r in gn_m.itertuples(index=False)])
    log(f"  Cached S4 check: NP04 nolib={nl_np:.4f}, NP04 noref={nr_np:.4f} (ref 0.6666), Env noref={nr_env:.4f} (ref 0.7916), GNPS noref={nr_gn:.4f} (ref 0.6119)")
    return out


def main() -> None:
    t0 = time.time()
    assert_no_casmi(DEV_DATASETS)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOCAL_G2_CACHE.mkdir(parents=True, exist_ok=True)

    g4_df = pd.read_parquet(OUT_ROOT / "part3a_gate4_per_mol.parquet")
    part3a_meta = json.loads((OUT_ROOT / "part3a_results.json").read_text())
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)
    cfg_base = combiner.configure(ENS4_SET, ["dummy"], score.Q, log=lambda *a: None, loss_weight_floor=0.0, fragment_rules_v2=True, ranker_combine="zscore_mean")
    aw_fe = contrastive.resolve_adduct_weights("formate_equal")
    obt_table = annotation_kind.default_table()
    idx = flookup.Index(INDEX_DIR)
    idx_np_arr = np.load(INDEX_NP_SCORE, mmap_mode="r")
    ref = Reference(REFERENCE_DIR)

    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, an_w = float(w_ship["f"]), float(w_ship["an"])
    lam = float(w_ship["lambda"])
    wa, wp = float(w_ship["np_annotated"]), float(w_ship["np_pubchem_only"])
    npflag_w, npobt_w = float(w_ship["npflag"]), float(w_ship["npobt"])

    # 1. Cached S4 baseline across all 3,370 dev folds 0-4 molecules
    cached_s4 = compute_cached_s4_baseline(cv2_cfg, w_ship)

    # 2. Select ALL Gate-4 transition molecules across VARIANTS[1:] vs S4_base
    #    PLUS 30 non-transition stability molecules (10 Enveda + 10 Public NP + 10 GNPS with n_cands > 200 and in S4_base)!
    b0_col = g4_df["g4_S4_base"].to_numpy(bool)
    any_diff = np.zeros(len(g4_df), dtype=bool)
    for vn, *_ in VARIANTS[1:]:
        any_diff |= (g4_df[f"g4_{vn}"].to_numpy(bool) != b0_col)
    trans_df = g4_df[any_diff].copy()

    stab_parts = []
    for ds_s, n_take in (("enveda_natural_products", 10), ("public_natural_products", 10), ("gnps_timstof_stress", 10)):
        cand_s = g4_df[(~any_diff) & (g4_df["dataset"] == ds_s) & (g4_df["n_cands"] > 200) & b0_col].sort_values("molecule_id").head(n_take)
        stab_parts.append(cand_s)
    stab_df = pd.concat(stab_parts, ignore_index=True)
    eval_df = pd.concat([trans_df, stab_df], ignore_index=True)
    is_trans_set = set(zip(trans_df["dataset"], trans_df["molecule_id"]))
    is_stab_set = set(zip(stab_df["dataset"], stab_df["molecule_id"]))
    log(
        f"Selected {len(trans_df)} Gate-4 transition mols "
        f"({trans_df['dataset'].value_counts().to_dict()}) + "
        f"{len(stab_df)} non-transition stability mols = {len(eval_df)} total live-scored mols"
    )

    # Load precomputed GNPS exact ens4 cosines from Part 3A
    gnps_cos_df = pq.read_table(OUT_ROOT / "gnps_exact_ens4_cosines.parquet").to_pandas()
    gnps_cos_by_row = dict(zip(gnps_cos_df["orig_row"].to_numpy(np.int64), gnps_cos_df["cos_ens4_zscore_mean"].to_numpy(np.float64)))
    gnps_exact_mids = set(gnps_cos_df["molecule_id"].unique().tolist())

    # Store live (place, rr) per variant for both nolib and noref, plus stage-1 rank!
    live_res: dict[str, dict[str, dict[tuple[str, str], tuple[float, float]]]] = {
        cond: {vn: {} for vn, *_ in VARIANTS} for cond in ("nolib", "noref")
    }
    s1_place_live: dict[str, dict[tuple[str, str], float]] = {vn: {} for vn, *_ in VARIANTS}
    timing_live: dict[str, Any] = {}

    for ds in DEV_DATASETS:
        sub_ds = eval_df[eval_df["dataset"] == ds]
        if len(sub_ds) == 0:
            continue
        t_ds = time.time()
        target_mols = sorted(sub_ds["molecule_id"].tolist())
        n_mol = len(target_mols)
        log(f"=== Live wave_d_s4 scoring on {ds}: {n_mol} mols ===")

        cands_dir = EVAL_RUNS_SIM67 / ds / "up_to_3_spectra" / "formula_to_isomer"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
        acc_by_mid = catalog.answers(ds).groupby("case_id")["metric_key"].agg(set).to_dict()

        # Read deduplicated candidate rows for target_mols preserving original candidates.parquet row indices!
        t_cand = pq.read_table(cands_dir / "candidates.parquet", columns=rstage.CANDIDATE_COLUMNS)
        mask_t = pc.is_in(t_cand.column("molecule_id"), value_set=pa.array(target_mols, pa.string()))
        orig_rows_raw = np.flatnonzero(mask_t.to_numpy(zero_copy_only=False))
        ts = t_cand.filter(mask_t)
        del t_cand
        m_raw = pc.index_in(ts.column("molecule_id"), value_set=pa.array(target_mols, pa.string())).to_numpy().astype(np.int64)
        k_pa_raw = ts.column("key").combine_chunks().cast(pa.string())
        ki_raw = pc.dictionary_encode(k_pa_raw).indices.to_numpy().astype(np.int64)
        _, first = np.unique(m_raw * (int(ki_raw.max()) + 1) + ki_raw, return_index=True)
        first = np.sort(first)

        rows = orig_rows_raw[first]  # exact row indices in candidates.parquet!
        mol = m_raw[first]
        col = {c: ts.column(c).to_numpy(zero_copy_only=False)[first] for c in rstage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_sub = k_pa_raw.take(pa.array(first))
        keys_np = keys_sub.to_numpy(zero_copy_only=False)
        del ts, m_raw, k_pa_raw, ki_raw, first

        # Exact Fix 3 formula_llr + updated formula_rank
        f3_map = load_fix3_llr_map(ds)
        fllr_f3, fr_f3 = apply_fix3_llr_and_rank(mol, target_mols, col["formula_key"].astype(np.uint64), col["formula_llr"], col["formula_rank"], f3_map)

        # Exact 4-checkpoint ens4_AB_ema zscore_mean cosines
        if ds in NP_DATASETS:
            c_a = cosine_cache.Cache(RV22_COSINES / "v2v2_A_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[rows]
            c_b = cosine_cache.Cache(RV22_COSINES / "v2v2_B_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[rows]
            c_s = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[rows]
            c_f = cosine_cache.Cache(FINAL30B_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[rows]
            cos_z = scorers.combine_checkpoint_cosines([c_a, c_b, c_s, c_f], mol, mode="zscore_mean")
            cos_z, without_cos, _ = scorers.fill_missing_cosines(cos_z, mol, n_mol)
        else:
            # GNPS: reuse gnps_exact_ens4_cosines.parquet; compute live A_ema+B_ema for any stability mol not in cache!
            missing_mids = sorted(m for m in target_mols if m not in gnps_exact_mids)
            c_s = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[rows].astype(np.float64)
            cos_z = np.array([gnps_cos_by_row.get(int(r), np.nan) for r in rows.tolist()], dtype=np.float64)
            if missing_mids:
                log(f"  GNPS: computing live 4-ckpt cosines for {len(missing_mids)} stability mols not in Part 3A boundary cache...")
                miss_codes = {i for i, m in enumerate(target_mols) if m in set(missing_mids)}
                mmask = np.isin(mol, list(miss_codes))
                mloc = np.flatnonzero(mmask)
                msmis = rstage.smiles_of(cands_dir / "candidates.parquet", rows[mloc])
                u_s, ki_s = np.unique(msmis, return_inverse=True)
                u_list = u_s.tolist()
                m_map = {old_i: new_i for new_i, old_i in enumerate(sorted(miss_codes))}
                m_mol = np.array([m_map[int(x)] for x in mol[mloc]], dtype=np.int64)
                m_mols = [target_mols[old_i] for old_i in sorted(miss_codes)]
                m_spec = rstage.read_spectra(sp_p, m_mols, ranker_columns=True)
                rks = [
                    contrastive.Ranker(RANKER_DIR / fn, threads=12, log=lambda *a: None)
                    for fn in ("ranker_v2_v2_A_best_ema.pt", "ranker_v2_v2_B_best_ema.pt", "final30B.pt")
                ]
                res_m = contrastive.cosines_of_several(
                    rks, m_mol, ki_s.astype(np.int64), lambda c: [u_list[int(x)] for x in c],
                    m_spec, len(m_mols), aw_fe, processes=10, log=lambda *a: None, pooling="weighted-mean",
                )
                cz_m = scorers.combine_checkpoint_cosines(
                    [res_m[0]["cosine"], res_m[1]["cosine"], c_s[mloc], res_m[2]["cosine"]],
                    m_mol, mode="zscore_mean",
                )
                cos_z[mloc] = cz_m
            cos_z, without_cos, _ = scorers.fill_missing_cosines(cos_z, mol, n_mol)

        # Priors & spread factors
        ann = score.annotated(col)
        np_vals = fast_index_np_scores(idx, idx_np_arr, col["formula_key"].astype(np.uint64), keys_np)
        share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, npflag_w)
        ob = annotation_kind.obtainable(keys_sub, obt_table)
        flag_obt = annotation_kind.spread(ann, ob, npobt_w)

        base_fo = combiner.resolve(combiner.FORMULA_ONLY)
        a_arr = np.where(without_cos, float(base_fo["a"]), a_w)
        lam_arr = np.where(without_cos, float(base_fo["lambda"]), lam)
        b_arr = np.where(without_cos, 0.0, b_w)
        cos_clean = np.where(without_cos[mol], 0.0, cos_z)

        # Final prior ALWAYS uses full share * flag_np * flag_obt!
        prior_final = score.prior(
            ann, mol, col["pmid_count"], col["patent_count"], lam_arr, score.Q, n_mol,
            n_taxa=col["n_taxa"], organism=0.0, spread=share * flag_np * flag_obt,
        )
        is_ans = np.array([k in acc_by_mid.get(target_mols[m], ()) for m, k in zip(mol.tolist(), keys_np.tolist())], dtype=bool)

        # Compute exact Stage-1 shortlists for all 5 variants and their union!
        sl_by_var: dict[str, np.ndarray] = {}
        s1_by_var: dict[str, np.ndarray] = {}
        union_mask = np.zeros(len(rows), dtype=bool)
        for vn, k_cap, use_npf, sc_val, use_npo in VARIANTS:
            flag_sl = None
            if use_npf and use_npo:
                flag_sl = flag_np * flag_obt
            elif use_npf:
                flag_sl = flag_np
            elif use_npo:
                flag_sl = flag_obt
            if flag_sl is not None and sc_val < 1.0:
                flag_sl = flag_sl ** float(sc_val)
            sp_tot = share if flag_sl is None else (share * flag_sl)
            s1 = score.terms(
                ann, mol, fllr_f3, col["pmid_count"], col["patent_count"],
                a_arr, lam_arr, score.Q, n_mol,
                cosine=cos_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0, spread=sp_tot,
            )["score"]
            sl = shortlist.rows(mol, s1, fr_f3, k_cap)
            sl_by_var[vn] = sl
            s1_by_var[vn] = s1
            union_mask[sl] = True
            # Also record Stage-1 full-prior place (for rescue conversion comparison!)
            pl_s1, _ = eval_place_and_rr(mol, prior_final + a_arr[mol] * fllr_f3 + b_arr[mol] * cos_clean, fr_f3, is_ans, n_mol)
            for mi, mid in enumerate(target_mols):
                s1_place_live[vn][(ds, mid)] = float(pl_s1[mi])

        union_sl = np.flatnonzero(union_mask)
        union_smis = rstage.smiles_of(cands_dir / "candidates.parquet", rows[union_sl])
        log(f"  {ds}: total_rows={len(rows):,}, union_sl={len(union_sl):,} (avg {len(union_sl)/n_mol:.1f}/mol)")

        # 1. LIVE GLACIER v2 routed (`s3_arm3_v2.pt` + `s3_neg_v2.pt`) on union_sl!
        t1 = time.time()
        g_scores_union, g_info = scorers.glacier_routed(
            cfg_base.glacier, cands_dir, sp_p, target_mols, mol, rows, union_sl,
            simulations=[], glacier=None, processes=12, log=log, cache=None,
            pos_checkpoint=CKPT_G2_POS, pos_simulations=[G2_POS_STORE], pos_instrument="timsTOF",
            pos_cache=LOCAL_G2_CACHE / "pos", pos_mode="mh",
            neg_checkpoint=CKPT_G2_NEG, neg_simulations=[G2_NEG_STORE], neg_instrument="timsTOF",
            neg_cache=LOCAL_G2_CACHE / "neg", neg_mode="adduct_energy", neg_null_energy="35ev",
            energy_match=True, null_energy="merge204060", merge_mode="bpi",
            metric="hybrid", metric_scope="all", entropy_weight=0.5, batch_size=64,
            ion_loss_mode="legacy",
        )
        t_gl = time.time() - t1
        log(f"  {ds}: GLACIER v2 union done in {t_gl:.1f}s")

        # 2. LIVE ICEBERG backfill (`iceberg_timstof_inten_best.pt`) on union_sl!
        t1 = time.time()
        raw_ice_union_sl, ice_info = iceberg_scorer.score_shortlist(
            CKPT_ICE, sp_p, target_mols, mol, union_sl, union_smis,
            mode="backfill", glacier_scores=g_scores_union,
            instrument="timsTOF", metric="hybrid", entropy_weight=0.5,
            energy_match=True, null_energy="merge204060", max_nodes=100,
            cache=LOCAL_G2_CACHE / "iceberg", threads=12, processes=8, log=log,
        )
        raw_ice_full = np.full(len(rows), np.nan, dtype=np.float64)
        raw_ice_full[union_sl] = np.asarray(raw_ice_union_sl, dtype=np.float64)
        t_ice = time.time() - t1
        log(f"  {ds}: ICEBERG backfill done in {t_ice:.1f}s")

        # 3. LIVE FLARE v1 + FLARE v2 (`flare_v1_last.pt` + `flare_v2_ema.pt`) on union_sl!
        t1 = time.time()
        fl_spec = rstage.read_spectra(sp_p, target_mols, ranker_columns=True)
        multi_fl = flare_scorer.score_shortlist_multi(
            [CKPT_FL1, CKPT_FL2], mol, union_sl, union_smis, fl_spec, n_mol,
            adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean",
            threads=12, processes=8, log=log,
        )
        raw_fl1_full = np.full(len(rows), np.nan, dtype=np.float64)
        raw_fl2_full = np.full(len(rows), np.nan, dtype=np.float64)
        raw_fl1_full[union_sl] = multi_fl[0]["flare_score"]
        raw_fl2_full[union_sl] = multi_fl[1]["flare_score"]
        t_fl = time.time() - t1
        log(f"  {ds}: FLARE v1+v2 union done in {t_fl:.1f}s")

        # 4. LIVE S5 Library Matching (`fragment_max/entropy`, `e180 high_gate 0.90/mm4`, `hide_noref`) ONCE for all rows!
        t1 = time.time()
        spec_lib = rstage.read_spectra(sp_p, target_mols)
        lib_res = library_match.apply_library_matching(
            reference=ref, mol=mol, keys=keys_sub, molecules=target_mols, spec=spec_lib, hide=hide_p,
            total_score=np.zeros(len(rows), dtype=np.float64),
            library_mode="fragment_max", library_metric="entropy",
            library_cross_adduct=True, library_min_matched=2,
            lib_weight=score.LIB_WEIGHT, lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
            e180_exclude_keys=E180_KEYS_PATH, eff_e180_policy="high_gate",
            e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4, listnet_cfg=None, log=lambda *a: None,
        )
        lib_arr = lib_res["library"]
        cut_arr = np.where(lib_res["e180_mask"], 0.90, score.CUTOFF) if lib_res["e180_mask"] is not None else score.CUTOFF
        regimes = scv2.molecule_regimes_from_spectra(spec_lib, n_mol)
        t_lib = time.time() - t1

        # 5. Per-variant EXACT fragments_v2 + analogues + combiner_v2 + ranking!
        t1 = time.time()
        fspec, of_mol, _ = scorers.query_spectra(sp_p, target_mols)
        base_total_all = prior_final + a_arr[mol] * fllr_f3 + b_arr[mol] * cos_clean

        for vn, k_cap, *_ in VARIANTS:
            sl = sl_by_var[vn]
            centre = np.ones(len(sl), dtype=np.float64)  # equal centring
            fr_sc, _lo_sc, _ = scorers.fragments(
                cands_dir, rows, mol, sl, centre, col["formula_key"], fspec, of_mol,
                k_cap, cfg_base.eps["frag"], 12, lambda *a: None, water=2, rules_v2=True,
            )
            an_sc, _ = scorers.analogues(
                cands_dir, rows, mol, sl, centre, col["formula_key"], keys_np, target_mols,
                fspec, of_mol, REFERENCE_DIR, hide_p, STRUCTURES_FILE, k_cap, cfg_base.eps["ana"],
                12, lambda *a: None, form=cfg_base.eps.get("ana_form"),
            )
            # Exact combiner_v2 on this variant's shortlist sl!
            g_sl = g_scores_union[sl]
            rk_sl = cos_z[sl]
            base_sp_short = b_arr[mol[sl]] * np.where(without_cos[mol[sl]], 0.0, np.nan_to_num(rk_sl, nan=0.0)) + np.where(np.isfinite(g_sl), c_w * g_sl, 0.0)
            ch_vals = {
                "ranker": rk_sl,
                "glacier": g_sl,
                "flare_v1": raw_fl1_full[sl],
                "flare_v2": raw_fl2_full[sl],
                "iceberg": raw_ice_full[sl],
            }
            new_sp_short, _ = scv2.apply_combiner(
                cv2_cfg, mol, sl, n_mol, ch_vals, base_sp_short, regimes, without_cosine=without_cos,
            )
            total = base_total_all.copy()
            # l_w = 0.0 (loss_weight_floor = 0.0)!
            total[sl] = prior_final[sl] + a_arr[mol[sl]] * fllr_f3[sl] + f_w * fr_sc[sl] + an_w * an_sc[sl] + new_sp_short

            pl_nl, rr_nl = eval_place_and_rr(mol, total, fr_f3, is_ans, n_mol, lib_arr=None)
            pl_nr, rr_nr = eval_place_and_rr(mol, total, fr_f3, is_ans, n_mol, lib_arr=lib_arr, cutoff=cut_arr)
            for mi, mid in enumerate(target_mols):
                live_res["nolib"][vn][(ds, mid)] = (float(pl_nl[mi]), float(rr_nl[mi]))
                live_res["noref"][vn][(ds, mid)] = (float(pl_nr[mi]), float(rr_nr[mi]))

        t_var = time.time() - t1
        timing_live[ds] = {
            "n_mol": n_mol, "union_sl": int(len(union_sl)),
            "glacier_s": round(t_gl, 1), "iceberg_s": round(t_ice, 1), "flare_s": round(t_fl, 1),
            "library_s": round(t_lib, 1), "variants_frag_ana_cv2_s": round(t_var, 1),
            "total_s": round(time.time() - t_ds, 1),
        }
        log(f"  {ds} finished in {time.time() - t_ds:.1f}s (frag+ana+cv2={t_var:.1f}s)")

    # 3. Stability check & Cached-vs-Live S4_base parity on the 30 non-transition stability molecules!
    stability_report: dict[str, Any] = {"n_stability_mols": len(stab_df), "parity_vs_cached_S4": {}, "by_variant": {}}
    for cond in ("nolib", "noref"):
        diffs_p = []
        exact_p = 0
        for r in stab_df.itertuples(index=False):
            k = (r.dataset, r.molecule_id)
            rr_live = live_res[cond]["S4_base"][k][1]
            rr_cache = cached_s4[cond].get(k, (np.inf, 0.0))[1]
            d = abs(rr_live - rr_cache)
            diffs_p.append(d)
            if d < 1e-12:
                exact_p += 1
        stability_report["parity_vs_cached_S4"][cond] = {
            "exact_match": exact_p, "total": len(diffs_p), "mean_abs_rr_diff": round(float(np.mean(diffs_p)), 5),
        }
        stability_report["by_variant"][cond] = {}
        for vn, *_ in VARIANTS[1:]:
            dr = np.array([
                live_res[cond][vn][(r.dataset, r.molecule_id)][1] - live_res[cond]["S4_base"][(r.dataset, r.molecule_id)][1]
                for r in stab_df.itertuples(index=False)
            ], dtype=np.float64)
            stability_report["by_variant"][cond][vn] = {
                "mean_delta_rr": round(float(dr.mean()), 5),
                "better": int((dr > 1e-12).sum()),
                "worse": int((dr < -1e-12).sum()),
                "unchanged": int((np.abs(dr) <= 1e-12).sum()),
            }

    # 4. Rescue conversion funnel for every variant (how often rescued answers hit Rank 1 / Top 5 / Top 10 / Top 25!)
    rescue_funnels: dict[str, Any] = {}
    per_transition_rows: list[dict[str, Any]] = []
    for vn, k_cap, *_ in VARIANTS[1:]:
        resc_df = g4_df[g4_df[f"g4_{vn}"] & (~g4_df["g4_S4_base"])]
        lost_df = g4_df[(~g4_df[f"g4_{vn}"]) & g4_df["g4_S4_base"]]
        fn_d: dict[str, Any] = {"n_rescued": len(resc_df), "n_lost": len(lost_df)}
        for cond in ("nolib", "noref"):
            pls_new = [live_res[cond][vn][(r.dataset, r.molecule_id)][0] for r in resc_df.itertuples(index=False)]
            pls_base = [live_res[cond]["S4_base"][(r.dataset, r.molecule_id)][0] for r in resc_df.itertuples(index=False)]
            rrs_new = [live_res[cond][vn][(r.dataset, r.molecule_id)][1] for r in resc_df.itertuples(index=False)]
            rrs_base = [live_res[cond]["S4_base"][(r.dataset, r.molecule_id)][1] for r in resc_df.itertuples(index=False)]
            pls_s1 = [s1_place_live[vn][(r.dataset, r.molecule_id)] for r in resc_df.itertuples(index=False)]
            fn_d[cond] = {
                "rescued_to_rank1": int(sum(1 for p in pls_new if p == 1.0)),
                "rescued_to_top5": int(sum(1 for p in pls_new if p <= 5.0)),
                "rescued_to_top10": int(sum(1 for p in pls_new if p <= 10.0)),
                "rescued_to_top25": int(sum(1 for p in pls_new if p <= 25.0)),
                "rescued_remained_gt25": int(sum(1 for p in pls_new if p > 25.0)),
                "rescued_already_top25_s1_only": int(sum(1 for p in pls_s1 if p <= 25.0)),
                "rescued_already_top25_in_S4_base": int(sum(1 for p in pls_base if p <= 25.0)),
                "mean_rr_rescued_S4_base": round(float(np.mean(rrs_base)) if rrs_base else 0.0, 4),
                "mean_rr_rescued_new": round(float(np.mean(rrs_new)) if rrs_new else 0.0, 4),
                "net_rr_sum_rescued": round(float(np.sum(np.array(rrs_new) - np.array(rrs_base))), 4),
                "np_rescued_n": int(resc_df["dataset"].isin(NP_DATASETS).sum()),
                "np_rescued_to_top25": int(sum(1 for r, p in zip(resc_df.itertuples(index=False), pls_new) if r.dataset in NP_DATASETS and p <= 25.0)),
                "np_rescued_to_rank1": int(sum(1 for r, p in zip(resc_df.itertuples(index=False), pls_new) if r.dataset in NP_DATASETS and p == 1.0)),
            }
        rescue_funnels[vn] = fn_d

    # Record per-molecule transition details for S4_K200 & S4_K200_npflagHALF_noobt
    for r in trans_df.itertuples(index=False):
        k = (r.dataset, r.molecule_id)
        row_t = {
            "dataset": r.dataset, "molecule_id": r.molecule_id, "pubchem_only": bool(r.pubchem_only),
            "ge500": bool(r.ge500), "is_na_k_only": bool(r.is_na_k_only), "n_cands": int(r.n_cands),
            "rank_s1_S4_base": float(r.rank_full), "rank_s1_half_noobt": float(r.rank_half_noobt),
        }
        for cond in ("nolib", "noref"):
            for vn, *_ in VARIANTS:
                pl_v, rr_v = live_res[cond][vn][k]
                row_t[f"{cond}_{vn}_place"] = None if not np.isfinite(pl_v) else int(pl_v)
                row_t[f"{cond}_{vn}_rr"] = round(float(rr_v), 5)
        per_transition_rows.append(row_t)

    # 5. Full 3,370 unseen dev folds 0-4 paired ΔMRR@25 across ALL slices (nolib & noref)!
    sl_mult_map = {r["variant"]: r["sl_mult_np"] for r in part3a_meta["variants"]}
    # Runtime calibration from wave_d_s4 submission 59127707 (~55 min on Kaggle 2x T4):
    # ~20 min fixed (formula/formula_rank/formula_to_isomer/ranker/library/IO) + ~35 min shortlist-proportional
    # (GLACIER v2 + FLARE v1+v2 + ICEBERG + frag_v2 + ana).
    slices: list[tuple[str, np.ndarray]] = [
        ("Enveda", (g4_df["dataset"] == "enveda_natural_products").to_numpy()),
        ("TIMS_Bench", (g4_df["dataset"] == "timsbench_plant_standards").to_numpy()),
        ("Public_NP", (g4_df["dataset"] == "public_natural_products").to_numpy()),
        ("NP04", g4_df["dataset"].isin(NP_DATASETS).to_numpy()),
        ("GNPS", (g4_df["dataset"] == "gnps_timstof_stress").to_numpy()),
        ("Dev04", np.ones(len(g4_df), dtype=bool)),
        ("Ann04", (~g4_df["pubchem_only"]).to_numpy()),
        ("PubOnly04", g4_df["pubchem_only"].to_numpy()),
        ("Na_K_only", g4_df["is_na_k_only"].to_numpy()),
        ("Heavy_ge500", g4_df["ge500"].to_numpy()),
    ]

    downstream_results: dict[str, list[dict[str, Any]]] = {"nolib": [], "noref": []}
    for cond in ("nolib", "noref"):
        base_rr_all = np.array([
            live_res[cond]["S4_base"].get((r.dataset, r.molecule_id), cached_s4[cond].get((r.dataset, r.molecule_id), (np.inf, 0.0)))[1]
            for r in g4_df.itertuples(index=False)
        ], dtype=np.float64)
        base_pl_all = np.array([
            live_res[cond]["S4_base"].get((r.dataset, r.molecule_id), cached_s4[cond].get((r.dataset, r.molecule_id), (np.inf, 0.0)))[0]
            for r in g4_df.itertuples(index=False)
        ], dtype=np.float64)

        print(f"\n=== PART 3B LIVE DOWNSTREAM wave_d_s4 MRR@25 ({cond.upper()}, DEV FOLDS 0-4, N=3,370) ===")
        hdr = f"{'Variant':26s} | {'NP04(1029)':18s} | {'PubNP(844)':18s} | {'GNPS(2341)':18s} | {'Dev04(3370)':18s} | {'Ann04':18s} | {'PubOnly':18s} | {'Na/K':18s} | {'>=500':18s} | {'T4m':5s}"
        print(hdr)
        print("-" * len(hdr))
        for vn, k_cap, use_npf, sc_val, use_npo in VARIANTS:
            var_rr_all = np.array([
                live_res[cond][vn].get((r.dataset, r.molecule_id), cached_s4[cond].get((r.dataset, r.molecule_id), (np.inf, 0.0)))[1]
                for r in g4_df.itertuples(index=False)
            ], dtype=np.float64)
            var_pl_all = np.array([
                live_res[cond][vn].get((r.dataset, r.molecule_id), cached_s4[cond].get((r.dataset, r.molecule_id), (np.inf, 0.0)))[0]
                for r in g4_df.itertuples(index=False)
            ], dtype=np.float64)
            sl_m = float(sl_mult_map[vn])
            proj_min = round(20.0 + 35.0 * sl_m, 1)
            s_out = {
                sname: paired_ci(base_rr_all[sm], var_rr_all[sm], base_pl_all[sm], var_pl_all[sm])
                for sname, sm in slices
            }
            downstream_results[cond].append({
                "variant": vn, "K": k_cap, "npflag_before": use_npf, "npflag_scale": sc_val, "npobt_before": use_npo,
                "sl_mult_np": sl_m, "proj_kaggle_t4x2_min": proj_min,
                "slices": s_out,
            })
            print(
                f"{vn:26s} | "
                f"{s_out['NP04']['var']:.4f}({s_out['NP04']['delta']:+.5f}) | "
                f"{s_out['Public_NP']['var']:.4f}({s_out['Public_NP']['delta']:+.5f}) | "
                f"{s_out['GNPS']['var']:.4f}({s_out['GNPS']['delta']:+.5f}) | "
                f"{s_out['Dev04']['var']:.4f}({s_out['Dev04']['delta']:+.5f}) | "
                f"{s_out['Ann04']['var']:.4f}({s_out['Ann04']['delta']:+.5f}) | "
                f"{s_out['PubOnly04']['var']:.4f}({s_out['PubOnly04']['delta']:+.5f}) | "
                f"{s_out['Na_K_only']['var']:.4f}({s_out['Na_K_only']['delta']:+.5f}) | "
                f"{s_out['Heavy_ge500']['var']:.4f}({s_out['Heavy_ge500']['delta']:+.5f}) | {proj_min:4.1f}m"
            )

    print("\n=== RESCUE CONVERSION FUNNEL (Answers Rescued into Shortlist vs S4_base) ===")
    for vn, fn in rescue_funnels.items():
        print(f"  {vn:26s}: rescued={fn['n_rescued']} (lost={fn['n_lost']}) | "
              f"nolib: Top25={fn['nolib']['rescued_to_top25']}/{fn['n_rescued']} (R1={fn['nolib']['rescued_to_rank1']}, T5={fn['nolib']['rescued_to_top5']}, NP_T25={fn['nolib']['np_rescued_to_top25']}/{fn['nolib']['np_rescued_n']}) | "
              f"noref: Top25={fn['noref']['rescued_to_top25']}/{fn['n_rescued']} (R1={fn['noref']['rescued_to_rank1']}, T5={fn['noref']['rescued_to_top5']}, NP_T25={fn['noref']['np_rescued_to_top25']}/{fn['noref']['np_rescued_n']})")

    print("\n=== STABILITY CHECK (30 Non-Transition Mols with n_cands > 200 already in S4_base Top-100) ===")
    print("  Parity vs cached S4:", stability_report["parity_vs_cached_S4"])
    for cond in ("nolib", "noref"):
        for vn, st in stability_report["by_variant"][cond].items():
            print(f"  [{cond:5s}] {vn:26s}: mean_delta={st['mean_delta_rr']:+.5f} (+{st['better']}/-{st['worse']}/={st['unchanged']})")

    out_json = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_casmi_lock": True,
        "n_transition_mols": int(len(trans_df)),
        "n_stability_mols": int(len(stab_df)),
        "transition_by_dataset": trans_df["dataset"].value_counts().to_dict(),
        "runtime_model": "20.0 min fixed + 35.0 min * sl_mult_np (calibrated to ~55 min wave_d_s4 submission 59127707 on Kaggle 2x T4, 540 min cap)",
        "timing_live_cpu": timing_live,
        "stability_report": stability_report,
        "rescue_funnels": rescue_funnels,
        "downstream_mrr": downstream_results,
        "transition_details": per_transition_rows,
        "seconds": round(time.time() - t0, 1),
    }
    out_p = OUT_ROOT / "part3b_results.json"
    out_p.write_text(json.dumps(out_json, indent=2) + "\n")
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
