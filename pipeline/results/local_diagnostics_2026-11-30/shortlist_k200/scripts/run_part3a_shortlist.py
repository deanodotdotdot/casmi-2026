"""Experiment 3 — Part 3A: Gate-4 Shortlist Recall on Full Dev Candidates under `wave_d_s4` (Dev Folds 0–4, Unseen).

STRICT RULES:
  - Evaluates ONLY unseen dev folds 0–4 (`enveda_natural_products`, `timsbench_plant_standards`,
    `public_natural_products`, `gnps_timstof_stress`). ZERO CASMI access.
  - Writes ONLY under `/home/dean/mass-spec-exp-cause3-s4-k200/build/cause3_s4_k200/`.
  - Exact `wave_d_s4` pre-shortlist scoring parity with `pipeline/isomer_rank/stage.py` & `shortlist.py`:
      * `zscore_mean(ens4_AB_ema)` with `formate_equal` adduct weights & `weighted-mean` pooling
        (followed by `scorers.fill_missing_cosines` and `combiner.no_cosine_rule`)
      * `Fix 3` `formula_llr` (`window5_prior_ppm` + `timstof_ppm_offset=1.45` from Part 3C live `formula_rank`)
      * `np_before_shortlist=True` (`wa=0.5654, wp=2.47`)
      * Exact `stage.py` `flag_sl = _times(flag_np if npflag_before else None, flag_obt if npobt_before else None)`
        followed by `flag_sl = flag_sl ** npflag_shortlist_scale` when `scale < 1.0`.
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

from clean.adducts import norm_adduct
from pipeline.evaluation import catalog
from pipeline.formula_to_isomer import lookup as flookup
from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    score,
    scorers,
    shortlist,
    spectral_combiner_v2 as scv2,
    stage as rstage,
    structure_prior,
)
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
EVAL_RUNS = INPUTS / "evaluation_runs"
EVAL_RUNS_SIM67 = INPUTS / "evaluation_runs_sim67"
RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
SIM67_COSINES = INPUTS / "evaluation_cosines" / "sim67"
FINAL30B_COSINES = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B")
GNPS_DEV_CACHE = Path("/home/dean/mass-spec-exp-ranking-structure/build/ranking_structure/dev_cache")
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
INDEX_NP_SCORE = INDEX_DIR / "index_np_score.npy"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"

OUT_ROOT = ROOT / "build" / "cause3_s4_k200"
LIVE_ROOT = OUT_ROOT / "fix3_live"

# Variants: (name, K, npflag_before, npflag_scale, npobt_before)
VARIANTS: list[tuple[str, int, bool, float, bool]] = [
    ("S4_base", 100, True, 1.0, True),
    ("S4_K150", 150, True, 1.0, True),
    ("S4_K200", 200, True, 1.0, True),
    ("S4_K200_npflagHALF", 200, True, 0.5, True),
    ("S4_K200_npflagHALF_noobt", 200, True, 0.5, False),
    ("S4_K200_noflag_noobt", 200, False, 1.0, False),
    ("S4_K300_npflagHALF_noobt", 300, True, 0.5, False),
    # Diagnostic reference to quantify pre-shortlist npflag+npobt effect at K=100 (especially on PubChem-only)
    ("diag_K100_noflag_noobt", 100, False, 1.0, False),
    ("diag_K100_npflagHALF_noobt", 100, True, 0.5, False),
]

# Distinct pre-shortlist spread modes (exact stage.py semantics)
SPREAD_MODES: dict[str, tuple[bool, float, bool]] = {
    "full": (True, 1.0, True),            # flag_np * flag_obt
    "half_both": (True, 0.5, True),       # (flag_np * flag_obt) ** 0.5  (exact stage.py!)
    "half_noobt": (True, 0.5, False),     # flag_np ** 0.5
    "off": (False, 1.0, False),           # None
}


def mode_of(npf: bool, scale: float, npo: bool) -> str:
    for mk, tup in SPREAD_MODES.items():
        if tup == (npf, scale, npo):
            return mk
    raise ValueError((npf, scale, npo))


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
    out = {}
    for m, f, l in zip(mids, fks.tolist(), llrs.tolist()):
        if np.isfinite(l):
            out[(m, int(f))] = l
    return out


def apply_fix3_llr_and_rank(
    mol_arr: np.ndarray,
    mols_list: list[str],
    fkeys: np.ndarray,
    orig_llr: np.ndarray,
    orig_fr: np.ndarray,
    fix3_map: dict[tuple[str, int], float],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Map Fix 3 formula_llr onto candidate rows and recompute within-molecule formula_rank."""
    new_llr = orig_llr.copy()
    new_fr = orig_fr.copy()
    n_mol = len(mols_list)
    starts = np.searchsorted(mol_arr, np.arange(n_mol))
    ends = np.r_[starts[1:], len(mol_arr)]
    matched_f = 0
    total_f = 0
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        mid = mols_list[mi]
        mfk = fkeys[a:b]
        # Distinct formula keys in this molecule
        ufk, inv = np.unique(mfk, return_inverse=True)
        total_f += len(ufk)
        u_llr = np.empty(len(ufk), dtype=np.float64)
        for j, fk_v in enumerate(ufk.tolist()):
            v = fix3_map.get((mid, int(fk_v)))
            if v is not None:
                u_llr[j] = v
                matched_f += 1
            else:
                # Fallback to original llr for this formula if not in Fix 3 scores
                first_j = int(np.flatnonzero(inv == j)[0])
                u_llr[j] = float(orig_llr[a + first_j])
        # Rank distinct formulas by (-llr, fk ascending)
        ord_f = np.lexsort((ufk, -u_llr))
        rk_f = np.empty(len(ufk), dtype=np.int32)
        rk_f[ord_f] = np.arange(1, len(ufk) + 1, dtype=np.int32)
        new_llr[a:b] = u_llr[inv]
        new_fr[a:b] = rk_f[inv]
    return new_llr, new_fr, {"matched_formulas": matched_f, "total_formulas": total_f}


def compute_s1_scores_by_mode(
    ann: np.ndarray,
    mol_arr: np.ndarray,
    n_mol: int,
    fllr: np.ndarray,
    col: dict[str, np.ndarray],
    cos_use: np.ndarray,
    without_cos: np.ndarray,
    share: np.ndarray,
    flag_np: np.ndarray,
    flag_obt: np.ndarray,
    w_ship: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Exact `stage.py` lines 460-472 pre-shortlist score computation for every spread mode."""
    base_fo = combiner.resolve(combiner.FORMULA_ONLY)
    a_arr = np.where(without_cos, float(base_fo["a"]), float(w_ship["a"]))
    lam_arr = np.where(without_cos, float(base_fo["lambda"]), float(w_ship["lambda"]))
    b_arr = np.where(without_cos, 0.0, float(w_ship["b"]))
    c_clean = np.where(without_cos[mol_arr], 0.0, cos_use)

    out: dict[str, np.ndarray] = {}
    for mk, (use_npf, sc_val, use_npo) in SPREAD_MODES.items():
        flag_sl = None
        if use_npf and use_npo:
            flag_sl = flag_np * flag_obt
        elif use_npf:
            flag_sl = flag_np
        elif use_npo:
            flag_sl = flag_obt
        if flag_sl is not None and sc_val < 1.0:
            flag_sl = flag_sl ** float(sc_val)
        spread_tot = share if flag_sl is None else (share * flag_sl)
        out[mk] = score.terms(
            ann, mol_arr, fllr, col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0, spread=spread_tot,
        )["score"]
    return out


def answer_ranks_by_mode(
    mol_arr: np.ndarray,
    n_mol: int,
    fr: np.ndarray,
    keys_np: np.ndarray,
    mols_list: list[str],
    acc_by_mid: dict[str, set[str]],
    s1_by_mode: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, float]], dict[str, int], dict[str, bool]]:
    """Compute exact Stage-1 answer rank (1-based, inf if absent) under each spread mode matching score.order."""
    starts = np.searchsorted(mol_arr, np.arange(n_mol))
    ends = np.r_[starts[1:], len(mol_arr)]
    ranks: dict[str, dict[str, float]] = {mk: {} for mk in s1_by_mode}
    n_cands: dict[str, int] = {}
    in_cands: dict[str, bool] = {}
    for mi, mid in enumerate(mols_list):
        ca, cb = int(starts[mi]), int(ends[mi])
        nc = cb - ca
        n_cands[mid] = nc
        acc = acc_by_mid.get(mid, set())
        mk_arr = keys_np[ca:cb]
        ans_pos = [j for j, k in enumerate(mk_arr) if k in acc]
        if not ans_pos:
            in_cands[mid] = False
            for mk in s1_by_mode:
                ranks[mk][mid] = float("inf")
            continue
        in_cands[mid] = True
        fr_m = fr[ca:cb]
        row_ord = np.arange(nc)
        for mk, s1_v in s1_by_mode.items():
            # Exact score.order tie-break: -score, then formula_rank, then original row order
            ord_m = np.lexsort((row_ord, fr_m, -s1_v[ca:cb]))
            inv = np.empty(nc, dtype=np.int64)
            inv[ord_m] = np.arange(1, nc + 1)
            ranks[mk][mid] = float(min(inv[j] for j in ans_pos))
    return ranks, n_cands, in_cands


def stage_parity_check(
    ds: str,
    mols_list: list[str],
    mol_arr: np.ndarray,
    keys_sub: pa.Array,
    col: dict[str, np.ndarray],
    fllr: np.ndarray,
    fr: np.ndarray,
    cos_z: np.ndarray,
    without_cos: np.ndarray,
    s1_by_mode: dict[str, np.ndarray],
    w_ship: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact shortlist.rows() parity against rank-based selection on a 20-mol check across all 7 variants."""
    n_mol = len(mols_list)
    test_m = min(20, n_mol)
    mask = mol_arr < test_m
    sub_mol = mol_arr[mask]
    sub_fr = fr[mask]
    mismatches = 0
    for vname, k_cap, use_npf, sc_val, use_npo in VARIANTS:
        mk = mode_of(use_npf, sc_val, use_npo)
        s1_sub = s1_by_mode[mk][mask]
        sl_rows = shortlist.rows(sub_mol, s1_sub, sub_fr, k_cap)
        # Recompute via per-molecule lexsort
        sel_check = []
        starts = np.searchsorted(sub_mol, np.arange(test_m))
        ends = np.r_[starts[1:], len(sub_mol)]
        for mi in range(test_m):
            a, b = int(starts[mi]), int(ends[mi])
            nc = b - a
            if nc == 0:
                continue
            ord_m = np.lexsort((np.arange(nc), sub_fr[a:b], -s1_sub[a:b]))
            sel_check.append(a + ord_m[: min(nc, k_cap)])
        sl_check = np.sort(np.concatenate(sel_check)) if sel_check else np.zeros(0, np.int64)
        if not np.array_equal(sl_rows, sl_check):
            mismatches += 1
    return {"dataset": ds, "mols_checked": test_m, "variant_mismatches": mismatches}


def eval_fix3_rescued_live(
    idx: flookup.Index,
    idx_np_arr: np.ndarray,
    w_ship: dict[str, Any],
    obt_table: Path,
    aw_fe: dict[str, float],
    threads: int = 12,
    processes: int = 10,
) -> dict[str, Any]:
    """Evaluate exact Gate-4 recall on molecules RESCUED into Gate-3 by live Fix 3 (`g3_fix3 & ~leg_g3`)."""
    pm3c = pd.read_parquet(OUT_ROOT / "part3c_fix3_formula_per_mol.parquet")
    resc = pm3c[pm3c["g3_fix3"] & (~pm3c["leg_g3"])].copy()
    log(f"=== Evaluating {len(resc)} live Fix-3 Gate-3-rescued molecules with real 4-ckpt ens4_AB_ema zscore_mean ===")
    if len(resc) == 0:
        return {"n_rescued": 0}

    rk_files = ["ranker_v2_v2_A_best_ema.pt", "ranker_v2_v2_B_best_ema.pt", "sim67.pt", "final30B.pt"]
    rankers = [contrastive.Ranker(RANKER_DIR / fn, threads=threads, log=lambda *a: None) for fn in rk_files]
    wa, wp = float(w_ship["np_annotated"]), float(w_ship["np_pubchem_only"])
    npflag_w, npobt_w = float(w_ship["npflag"]), float(w_ship["npobt"])

    rows_out = []
    for ds in DEV_DATASETS:
        sub = resc[resc["dataset"] == ds]
        if len(sub) == 0:
            continue
        mids = sorted(sub["molecule_id"].tolist())
        cdir = LIVE_ROOT / ds / "formula_to_isomer"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        acc_by_mid = catalog.answers(ds).groupby("case_id")["metric_key"].agg(set).to_dict()

        t = pq.read_table(cdir / "candidates.parquet", columns=rstage.CANDIDATE_COLUMNS + ["smiles"], filters=[("molecule_id", "in", mids)])
        if t.num_rows == 0:
            continue
        mol_raw = pc.index_in(t.column("molecule_id"), value_set=pa.array(mids, pa.string())).to_numpy().astype(np.int64)
        keys_raw = t.column("key").combine_chunks().cast(pa.string())
        ki_raw = pc.dictionary_encode(keys_raw).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol_raw * (int(ki_raw.max()) + 1) + ki_raw, return_index=True)
        keep = np.sort(first)
        mol_arr = mol_raw[keep]
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[keep] for c in rstage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_sub = keys_raw.take(pa.array(keep))
        keys_np = keys_sub.to_numpy(zero_copy_only=False)
        smis = t.column("smiles").combine_chunks().take(pa.array(keep)).to_pylist()
        del t

        u_s, ki_s = np.unique(smis, return_inverse=True)
        u_list = u_s.tolist()
        spec = rstage.read_spectra(sp_p, mids, ranker_columns=True)
        res = contrastive.cosines_of_several(
            rankers, mol_arr, ki_s.astype(np.int64),
            lambda c: [u_list[int(x)] for x in c],
            spec, len(mids), aw_fe, processes=processes, log=lambda *a: None, pooling="weighted-mean",
        )
        parts = [r["cosine"] for r in res]
        cos_z = scorers.combine_checkpoint_cosines(parts, mol_arr, mode="zscore_mean")
        cos_z, without_cos, _ = scorers.fill_missing_cosines(cos_z, mol_arr, len(mids))

        ann = score.annotated(col)
        np_vals = fast_index_np_scores(idx, idx_np_arr, col["formula_key"].astype(np.uint64), keys_np)
        share = structure_prior.share_spread(mol_arr, ann, np_vals, wa, wp)
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, npflag_w)
        ob = annotation_kind.obtainable(keys_sub, obt_table)
        flag_obt = annotation_kind.spread(ann, ob, npobt_w)

        s1_modes = compute_s1_scores_by_mode(ann, mol_arr, len(mids), col["formula_llr"], col, cos_z, without_cos, share, flag_np, flag_obt, w_ship)
        ranks, n_cands, in_cands = answer_ranks_by_mode(mol_arr, len(mids), col["formula_rank"], keys_np, mids, acc_by_mid, s1_modes)
        for mid in mids:
            rec = {"dataset": ds, "molecule_id": mid, "n_cands": n_cands.get(mid, 0), "in_cands": in_cands.get(mid, False)}
            for vname, k_cap, use_npf, sc_val, use_npo in VARIANTS:
                mk = mode_of(use_npf, sc_val, use_npo)
                rec[f"g4_{vname}"] = bool(ranks[mk].get(mid, float("inf")) <= k_cap)
            rows_out.append(rec)
        log(f"  Fix3-rescued {ds:26s}: n={len(mids)}, S4_base={sum(r['g4_S4_base'] for r in rows_out if r['dataset']==ds)}/{len(mids)}, "
            f"S4_K200={sum(r['g4_S4_K200'] for r in rows_out if r['dataset']==ds)}/{len(mids)}, "
            f"S4_K200_npflagHALF_noobt={sum(r['g4_S4_K200_npflagHALF_noobt'] for r in rows_out if r['dataset']==ds)}/{len(mids)}")

    rdf = pd.DataFrame(rows_out)
    summary = {"n_rescued": len(rdf), "by_variant": {}}
    for vname, *_ in VARIANTS:
        c = f"g4_{vname}"
        summary["by_variant"][vname] = {
            "total": int(rdf[c].sum()),
            "np": int(rdf.loc[rdf["dataset"].isin(NP_DATASETS), c].sum()),
            "gnps": int(rdf.loc[rdf["dataset"] == "gnps_timstof_stress", c].sum()),
        }
    return summary


def main() -> None:
    t0 = time.time()
    assert_no_casmi(DEV_DATASETS)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())
    meta04 = meta[meta["fold"].astype(str) != "external_check"].copy()

    w_ship = combiner.resolve(ENS4_SET)
    aw_fe = contrastive.resolve_adduct_weights("formate_equal")
    obt_table = annotation_kind.default_table()
    idx = flookup.Index(INDEX_DIR)
    idx_np_arr = np.load(INDEX_NP_SCORE, mmap_mode="r")

    wa, wp = float(w_ship["np_annotated"]), float(w_ship["np_pubchem_only"])
    npflag_w, npobt_w = float(w_ship["npflag"]), float(w_ship["npobt"])

    per_mol_rows: list[dict[str, Any]] = []
    parity_checks: list[dict[str, Any]] = []
    fix3_llr_coverage: dict[str, Any] = {}
    cosine_provenance: dict[str, Any] = {}
    proxy_validation: dict[str, Any] = {}

    # ---------------------------------------------------------------------------------
    # 1. NP DATASETS: Enveda (168), TIMS Bench (17), Public NP (844) — ALL 4 CACHED!
    # ---------------------------------------------------------------------------------
    for ds in NP_DATASETS:
        t_ds = time.time()
        m_ds = meta04[meta04["dataset"] == ds].copy()
        target_mids = sorted(m_ds["molecule_id"].tolist())
        target_set = set(target_mids)

        pop_df = catalog.population(ds).set_index("case_id")
        acc_by_mid = catalog.answers(ds).groupby("case_id")["metric_key"].agg(set).to_dict()
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct"], filters=[("molecule_id", "in", target_mids)]).to_pandas()
        ads_by_mid = sp_df.groupby("molecule_id")["adduct"].agg(list).to_dict()

        cands_dir = EVAL_RUNS_SIM67 / ds / "up_to_3_spectra" / "formula_to_isomer"
        all_mols = sorted(pq.read_table(cands_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        t_cand = pq.read_table(cands_dir / "candidates.parquet", columns=rstage.CANDIDATE_COLUMNS)
        full_mol = pc.index_in(t_cand.column("molecule_id"), value_set=pa.array(all_mols, pa.string())).to_numpy().astype(np.int64)
        full_keys = t_cand.column("key").combine_chunks().cast(pa.string())
        full_ki = pc.dictionary_encode(full_keys).indices.to_numpy().astype(np.int64)
        _, first = np.unique(full_mol * (int(full_ki.max()) + 1 if len(full_ki) else 1) + full_ki, return_index=True)
        full_rows = np.sort(first)

        target_codes = {i for i, m in enumerate(all_mols) if m in target_set}
        rows = full_rows[np.isin(full_mol[full_rows], list(target_codes))]
        old_mol = full_mol[rows]
        sorted_tc = sorted(target_codes)
        code_map = {old_i: new_i for new_i, old_i in enumerate(sorted_tc)}
        mol_arr = np.array([code_map[int(x)] for x in old_mol], dtype=np.int64)
        cand_mols = [all_mols[old_i] for old_i in sorted_tc]
        n_mol = len(cand_mols)

        col = {c: t_cand.column(c).to_numpy(zero_copy_only=False)[rows] for c in rstage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_sub = full_keys.take(pa.array(rows))
        keys_np = keys_sub.to_numpy(zero_copy_only=False)
        del t_cand, full_mol, full_keys, full_ki, full_rows

        # Apply exact Fix 3 formula_llr + updated formula_rank
        f3_map = load_fix3_llr_map(ds)
        fllr_f3, fr_f3, f3_cov = apply_fix3_llr_and_rank(
            mol_arr, cand_mols, col["formula_key"].astype(np.uint64), col["formula_llr"], col["formula_rank"], f3_map
        )
        fix3_llr_coverage[ds] = f3_cov

        # Load ALL 4 exact ranker cosine caches (formate_equal, weighted-mean)
        c_a = cosine_cache.Cache(RV22_COSINES / "v2v2_A_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[rows]
        c_b = cosine_cache.Cache(RV22_COSINES / "v2v2_B_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[rows]
        c_s = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[rows]
        c_f = cosine_cache.Cache(FINAL30B_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[rows]
        cos_z = scorers.combine_checkpoint_cosines([c_a, c_b, c_s, c_f], mol_arr, mode="zscore_mean")
        cos_z, without_cos, _ = scorers.fill_missing_cosines(cos_z, mol_arr, n_mol)
        cosine_provenance[ds] = {
            "method": "exact_4ckpt_full_caches",
            "rows": int(len(rows)),
            "mols_with_cands": n_mol,
            "checkpoints": ["v2v2_A_best_ema", "v2v2_B_best_ema", "sim67", "final30B"],
            "combine": "zscore_mean",
            "adduct_weights": "formate_equal",
        }

        ann = score.annotated(col)
        np_vals = fast_index_np_scores(idx, idx_np_arr, col["formula_key"].astype(np.uint64), keys_np)
        share = structure_prior.share_spread(mol_arr, ann, np_vals, wa, wp)
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, npflag_w)
        ob = annotation_kind.obtainable(keys_sub, obt_table)
        flag_obt = annotation_kind.spread(ann, ob, npobt_w)

        s1_modes = compute_s1_scores_by_mode(ann, mol_arr, n_mol, fllr_f3, col, cos_z, without_cos, share, flag_np, flag_obt, w_ship)
        parity_checks.append(stage_parity_check(ds, cand_mols, mol_arr, keys_sub, col, fllr_f3, fr_f3, cos_z, without_cos, s1_modes, w_ship))
        ranks, n_cands_map, in_cands_map = answer_ranks_by_mode(mol_arr, n_mol, fr_f3, keys_np, cand_mols, acc_by_mid, s1_modes)

        # On Public NP, validate our GNPS proxy screen empirically!
        if ds == "public_natural_products":
            c_proxy = (c_s + c_f) / 2.0
            c_proxy, wo_p, _ = scorers.fill_missing_cosines(c_proxy, mol_arr, n_mol)
            s1_p = compute_s1_scores_by_mode(ann, mol_arr, n_mol, fllr_f3, col, c_proxy, wo_p, share, flag_np, flag_obt, w_ship)
            rk_p, _, _ = answer_ranks_by_mode(mol_arr, n_mol, fr_f3, keys_np, cand_mols, acc_by_mid, s1_p)
            # Check how well r_max_proxy <= 10 certifies <= 100 and r_min_proxy > 3000 certifies > 300 across ALL 4 modes!
            cert_in_err = 0
            cert_in_tot = 0
            cert_out_err = 0
            cert_out_tot = 0
            for mid in cand_mols:
                if not in_cands_map.get(mid, False):
                    continue
                rmax_p = max(rk_p[mk][mid] for mk in SPREAD_MODES)
                rmin_p = min(rk_p[mk][mid] for mk in SPREAD_MODES)
                rmax_e = max(ranks[mk][mid] for mk in SPREAD_MODES)
                rmin_e = min(ranks[mk][mid] for mk in SPREAD_MODES)
                if rmax_p <= 10:
                    cert_in_tot += 1
                    if rmax_e > 100:
                        cert_in_err += 1
                if rmin_p > 3000:
                    cert_out_tot += 1
                    if rmin_e <= 300:
                        cert_out_err += 1
            proxy_validation["public_natural_products_sim67_f30b_screen"] = {
                "cert_in_le10_tot": cert_in_tot, "cert_in_le10_errors": cert_in_err,
                "cert_out_gt3000_tot": cert_out_tot, "cert_out_gt3000_errors": cert_out_err,
            }
            log(f"  [Screen validation on Public NP] r_max<=10 errors={cert_in_err}/{cert_in_tot}, r_min>3000 errors={cert_out_err}/{cert_out_tot}")

        for mid in target_mids:
            pr = pop_df.loc[mid]
            reg = scv2.classify_regime(ads_by_mid.get(mid, ()))
            nc = n_cands_map.get(mid, 0)
            rec: dict[str, Any] = {
                "dataset": ds,
                "molecule_id": mid,
                "fold": str(m_ds.loc[m_ds["molecule_id"] == mid, "fold"].iloc[0]),
                "pubchem_only": bool(pr["pubchem_only"]),
                "exact_mass": float(pr["exact_mass"]),
                "ge500": float(pr["exact_mass"]) >= 500.0,
                "regime": reg,
                "is_na_k_only": reg == "pos_na_k",
                "in_cands": bool(in_cands_map.get(mid, False)),
                "n_cands": int(nc),
                "exact_4ckpt": True,
            }
            for mk in SPREAD_MODES:
                rec[f"rank_{mk}"] = float(ranks[mk].get(mid, float("inf")))
            for vname, k_cap, use_npf, sc_val, use_npo in VARIANTS:
                mk = mode_of(use_npf, sc_val, use_npo)
                rec[f"g4_{vname}"] = bool(rec[f"rank_{mk}"] <= k_cap)
                rec[f"sl_n_{vname}"] = int(min(nc, k_cap))
            per_mol_rows.append(rec)

        log(f"  {ds:26s}: {len(rows):,} cands, {n_mol} mols in {time.time() - t_ds:.1f}s | Fix3 LLR matched {f3_cov['matched_formulas']}/{f3_cov['total_formulas']}")

    # ---------------------------------------------------------------------------------
    # 2. GNPS (2,341 unseen 0-4): exact sim67 + exact cached final30B + live A_ema & B_ema!
    # ---------------------------------------------------------------------------------
    ds = "gnps_timstof_stress"
    t_ds = time.time()
    m_ds = meta04[meta04["dataset"] == ds].copy()
    target_mids = sorted(m_ds["molecule_id"].tolist())
    target_set = set(target_mids)
    # All unseen GNPS (2,347) alignment for gnps_timstof_stress_final30B_cos.npy & v2A_cos.npy
    gn_all_mids = sorted(meta[meta["dataset"] == ds]["molecule_id"].tolist())
    pop_df = catalog.population(ds).set_index("case_id")
    acc_by_mid = catalog.answers(ds).groupby("case_id")["metric_key"].agg(set).to_dict()
    sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct"], filters=[("molecule_id", "in", target_mids)]).to_pandas()
    ads_by_mid = sp_df.groupby("molecule_id")["adduct"].agg(list).to_dict()

    cands_dir = EVAL_RUNS_SIM67 / ds / "up_to_3_spectra" / "formula_to_isomer"
    log(f"  Reading GNPS candidates for {len(gn_all_mids):,} unseen mols (to align cached final30B + v2A)...")
    t_cand = pq.read_table(cands_dir / "candidates.parquet", columns=rstage.CANDIDATE_COLUMNS)
    mask_all = pc.is_in(t_cand.column("molecule_id"), value_set=pa.array(gn_all_mids, pa.string()))
    orig_idx_all = np.flatnonzero(mask_all.to_numpy(zero_copy_only=False))
    ts_all = t_cand.filter(mask_all)
    del t_cand
    m_all = pc.index_in(ts_all.column("molecule_id"), value_set=pa.array(gn_all_mids, pa.string())).to_numpy().astype(np.int64)
    k_all_pa = ts_all.column("key").combine_chunks().cast(pa.string())
    ki_all = pc.dictionary_encode(k_all_pa).indices.to_numpy().astype(np.int64)
    _, first_all = np.unique(m_all * (int(ki_all.max()) + 1) + ki_all, return_index=True)
    first_all = np.sort(first_all)
    dedup_orig_all = orig_idx_all[first_all]
    assert len(dedup_orig_all) == 10_498_229, f"Unexpected GNPS dedup len {len(dedup_orig_all)}"

    f30_all = np.load(GNPS_DEV_CACHE / "gnps_timstof_stress_final30B_cos.npy").astype(np.float64)
    v2a_all = np.load(GNPS_DEV_CACHE / "gnps_timstof_stress_v2A_cos.npy").astype(np.float64)
    np_all = np.load(GNPS_DEV_CACHE / "gnps_timstof_stress_np.npy").astype(np.float64)

    # Filter from 2,347 unseen down to 2,341 strict folds 0-4
    f04_codes = {i for i, m in enumerate(gn_all_mids) if m in target_set}
    keep_f04_in_dedup = np.isin(m_all[first_all], list(f04_codes))
    sub_first = first_all[keep_f04_in_dedup]
    rows = dedup_orig_all[keep_f04_in_dedup]  # original candidates.parquet row indices!
    c_f30 = f30_all[keep_f04_in_dedup]
    c_v2a = v2a_all[keep_f04_in_dedup]
    np_vals = np_all[keep_f04_in_dedup]
    del f30_all, v2a_all, np_all

    old_m_f04 = m_all[sub_first]
    present_codes = sorted(set(old_m_f04.tolist()))
    cmap = {oi: ni for ni, oi in enumerate(present_codes)}
    mol_arr = np.array([cmap[int(x)] for x in old_m_f04], dtype=np.int64)
    cand_mols = [gn_all_mids[oi] for oi in present_codes]
    n_mol = len(cand_mols)

    col = {c: ts_all.column(c).to_numpy(zero_copy_only=False)[sub_first] for c in rstage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys_sub = k_all_pa.take(pa.array(sub_first))
    keys_np = keys_sub.to_numpy(zero_copy_only=False)
    del ts_all, m_all, k_all_pa, ki_all, first_all, sub_first

    # Load sim67 cached cosines on rows
    c_s67 = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[rows].astype(np.float64)
    # Apply Fix 3 formula_llr + updated formula_rank
    f3_map = load_fix3_llr_map(ds)
    fllr_f3, fr_f3, f3_cov = apply_fix3_llr_and_rank(
        mol_arr, cand_mols, col["formula_key"].astype(np.uint64), col["formula_llr"], col["formula_rank"], f3_map
    )
    fix3_llr_coverage[ds] = f3_cov
    log(f"  GNPS loaded {len(rows):,} rows ({n_mol} mols) in {time.time()-t_ds:.1f}s | Fix3 LLR matched {f3_cov['matched_formulas']}/{f3_cov['total_formulas']}")

    ann = score.annotated(col)
    share = structure_prior.share_spread(mol_arr, ann, np_vals, wa, wp)
    fl = annotation_kind.flagged(col)
    flag_np = annotation_kind.spread(ann, fl, npflag_w)
    ob = annotation_kind.obtainable(keys_sub, obt_table)
    flag_obt = annotation_kind.spread(ann, ob, npobt_w)

    # Step 2a: Screen with 3-checkpoint cached proxy (v2A + sim67 + final30B) zscore_mean!
    cos_proxy = scorers.combine_checkpoint_cosines([c_v2a, c_s67, c_f30], mol_arr, mode="zscore_mean")
    cos_proxy, wo_proxy, _ = scorers.fill_missing_cosines(cos_proxy, mol_arr, n_mol)
    s1_proxy = compute_s1_scores_by_mode(ann, mol_arr, n_mol, fllr_f3, col, cos_proxy, wo_proxy, share, flag_np, flag_obt, w_ship)
    ranks_p, n_cands_map, in_cands_map = answer_ranks_by_mode(mol_arr, n_mol, fr_f3, keys_np, cand_mols, acc_by_mid, s1_proxy)

    # Identify boundary GNPS molecules requiring exact live A_ema + B_ema scoring
    # (generous band: r_max_proxy > 15 AND r_min_proxy <= 3500, plus 50-mol audit from <=15 and 50-mol audit from >3500!)
    boundary_mids = []
    easy_in_mids = []
    far_out_mids = []
    for mid in cand_mols:
        nc = n_cands_map.get(mid, 0)
        if not in_cands_map.get(mid, False) or nc <= 100:
            continue
        rmax_p = max(ranks_p[mk][mid] for mk in SPREAD_MODES)
        rmin_p = min(ranks_p[mk][mid] for mk in SPREAD_MODES)
        if rmax_p <= 15:
            easy_in_mids.append(mid)
        elif rmin_p > 3500:
            far_out_mids.append(mid)
        else:
            boundary_mids.append(mid)

    rng = np.random.default_rng(20261130)
    audit_in = sorted(rng.choice(easy_in_mids, size=min(50, len(easy_in_mids)), replace=False).tolist()) if easy_in_mids else []
    audit_out = sorted(rng.choice(far_out_mids, size=min(50, len(far_out_mids)), replace=False).tolist()) if far_out_mids else []
    exact_gnps_mids = sorted(set(boundary_mids) | set(audit_in) | set(audit_out))
    exact_gnps_set = set(exact_gnps_mids)

    mid_to_mi = {m: i for i, m in enumerate(cand_mols)}
    exact_mi_set = {mid_to_mi[m] for m in exact_gnps_mids}
    exact_row_mask = np.isin(mol_arr, list(exact_mi_set))
    exact_local_idx = np.flatnonzero(exact_row_mask)
    log(f"  GNPS screen: boundary={len(boundary_mids)}, easy_in(<=15)={len(easy_in_mids)}, far_out(>3500)={len(far_out_mids)} | "
        f"scoring exact A_ema+B_ema on {len(exact_gnps_mids)} mols ({len(exact_local_idx):,} rows; incl. {len(audit_in)}+{len(audit_out)} audit mols)")

    # Reuse exact GNPS cosines cache if already computed on identical rows!
    gnps_cache_p = OUT_ROOT / "gnps_exact_ens4_cosines.parquet"
    exact_mols_sorted = sorted(exact_gnps_mids)
    ex_old_to_new = {mid_to_mi[m]: i for i, m in enumerate(exact_mols_sorted)}
    ex_mol = np.array([ex_old_to_new[int(x)] for x in mol_arr[exact_local_idx]], dtype=np.int64)
    if gnps_cache_p.is_file():
        t_gc = pq.read_table(gnps_cache_p)
        cached_rows = t_gc.column("orig_row").to_numpy(zero_copy_only=False)
        if np.array_equal(cached_rows, rows[exact_local_idx]):
            log(f"  Reusing cached exact GNPS A_ema + B_ema cosines from {gnps_cache_p} ({len(cached_rows):,} rows)")
            c_a_ex = t_gc.column("cos_A_ema").to_numpy(zero_copy_only=False).astype(np.float64)
            c_b_ex = t_gc.column("cos_B_ema").to_numpy(zero_copy_only=False).astype(np.float64)
            c_s_ex = c_s67[exact_local_idx]
            c_f_ex = c_f30[exact_local_idx]
            cos_z_ex = scorers.combine_checkpoint_cosines([c_a_ex, c_b_ex, c_s_ex, c_f_ex], ex_mol, mode="zscore_mean")
            cos_z_ex, wo_ex, _ = scorers.fill_missing_cosines(cos_z_ex, ex_mol, len(exact_mols_sorted))
            u_list_len = int(len(np.unique(keys_np[exact_local_idx])))
        else:
            gnps_cache_p = None
    else:
        gnps_cache_p = None

    if gnps_cache_p is None:
        t_rk = time.time()
        exact_smis = rstage.smiles_of(cands_dir / "candidates.parquet", rows[exact_local_idx])
        u_s, ki_s = np.unique(exact_smis, return_inverse=True)
        u_list = u_s.tolist()
        u_list_len = len(u_list)
        ex_spec = rstage.read_spectra(sp_p, exact_mols_sorted, ranker_columns=True)
        log(f"  GNPS exact A_ema + B_ema: {len(u_list):,} unique SMILES across {len(exact_mols_sorted)} mols...")
        rk_a = contrastive.Ranker(RANKER_DIR / "ranker_v2_v2_A_best_ema.pt", threads=16, log=lambda *a: None)
        rk_b = contrastive.Ranker(RANKER_DIR / "ranker_v2_v2_B_best_ema.pt", threads=16, log=lambda *a: None)
        res_ab = contrastive.cosines_of_several(
            [rk_a, rk_b], ex_mol, ki_s.astype(np.int64),
            lambda c: [u_list[int(x)] for x in c],
            ex_spec, len(exact_mols_sorted), aw_fe, processes=12, log=lambda *a: None, pooling="weighted-mean",
        )
        c_a_ex = res_ab[0]["cosine"].astype(np.float64)
        c_b_ex = res_ab[1]["cosine"].astype(np.float64)
        c_s_ex = c_s67[exact_local_idx]
        c_f_ex = c_f30[exact_local_idx]
        cos_z_ex = scorers.combine_checkpoint_cosines([c_a_ex, c_b_ex, c_s_ex, c_f_ex], ex_mol, mode="zscore_mean")
        cos_z_ex, wo_ex, _ = scorers.fill_missing_cosines(cos_z_ex, ex_mol, len(exact_mols_sorted))
        log(f"  GNPS exact A_ema + B_ema finished in {time.time() - t_rk:.1f}s ({len(u_list)/max(time.time()-t_rk,1):.0f} SMILES/s)")
        pq.write_table(
            pa.table({
                "molecule_id": pa.array([exact_mols_sorted[m] for m in ex_mol.tolist()], pa.string()),
                "orig_row": pa.array(rows[exact_local_idx], pa.int64()),
                "cos_A_ema": pa.array(c_a_ex.astype(np.float32), pa.float32()),
                "cos_B_ema": pa.array(c_b_ex.astype(np.float32), pa.float32()),
                "cos_sim67": pa.array(c_s_ex.astype(np.float32), pa.float32()),
                "cos_final30B": pa.array(c_f_ex.astype(np.float32), pa.float32()),
                "cos_ens4_zscore_mean": pa.array(cos_z_ex.astype(np.float32), pa.float32()),
            }),
            OUT_ROOT / "gnps_exact_ens4_cosines.parquet",
            compression="zstd",
        )

    # Compute exact Stage-1 scores and ranks on exact_mols_sorted
    col_ex = {c: v[exact_local_idx] for c, v in col.items()}
    s1_ex = compute_s1_scores_by_mode(
        ann[exact_local_idx], ex_mol, len(exact_mols_sorted), fllr_f3[exact_local_idx],
        col_ex, cos_z_ex, wo_ex, share[exact_local_idx], flag_np[exact_local_idx], flag_obt[exact_local_idx], w_ship,
    )
    parity_checks.append(stage_parity_check(
        ds, exact_mols_sorted, ex_mol, keys_sub.take(pa.array(exact_local_idx)),
        col_ex, fllr_f3[exact_local_idx], fr_f3[exact_local_idx], cos_z_ex, wo_ex, s1_ex, w_ship,
    ))
    ranks_ex, _, _ = answer_ranks_by_mode(ex_mol, len(exact_mols_sorted), fr_f3[exact_local_idx], keys_np[exact_local_idx], exact_mols_sorted, acc_by_mid, s1_ex)

    # Verify 0 errors on the 50 easy_in + 50 far_out audit molecules!
    aud_in_err = sum(1 for m in audit_in if max(ranks_ex[mk][m] for mk in SPREAD_MODES) > 100)
    aud_out_err = sum(1 for m in audit_out if min(ranks_ex[mk][m] for mk in SPREAD_MODES) <= 300)
    proxy_validation["gnps_v2A_sim67_f30b_screen_audit"] = {
        "audit_easy_in_le15_tot": len(audit_in), "audit_easy_in_errors_gt100": aud_in_err,
        "audit_far_out_gt3500_tot": len(audit_out), "audit_far_out_errors_le300": aud_out_err,
        "total_boundary_scored_exact": len(boundary_mids),
        "total_gnps_exact_mols": len(exact_mols_sorted),
        "total_gnps_exact_rows": int(len(exact_local_idx)),
        "total_gnps_exact_unique_smiles": int(u_list_len),
    }
    log(f"  [GNPS screen audit] easy_in errors={aud_in_err}/{len(audit_in)}, far_out errors={aud_out_err}/{len(audit_out)}")
    cosine_provenance[ds] = {
        "method": "exact_sim67_and_final30B_plus_live_A_ema_B_ema_on_all_boundary_and_audit_mols",
        "total_unseen_04_mols": len(target_mids),
        "exact_4ckpt_scored_mols": len(exact_mols_sorted),
        "exact_4ckpt_rows": int(len(exact_local_idx)),
        "exact_4ckpt_unique_smiles": int(u_list_len),
        "certified_easy_in_mols": len(easy_in_mids) - len(audit_in),
        "certified_far_out_mols": len(far_out_mids) - len(audit_out),
        "audit_errors": aud_in_err + aud_out_err,
    }

    for mid in target_mids:
        pr = pop_df.loc[mid]
        reg = scv2.classify_regime(ads_by_mid.get(mid, ()))
        nc = n_cands_map.get(mid, 0)
        is_ex = mid in exact_gnps_set
        rk_src = ranks_ex if is_ex else ranks_p
        rec = {
            "dataset": ds,
            "molecule_id": mid,
            "fold": str(m_ds.loc[m_ds["molecule_id"] == mid, "fold"].iloc[0]),
            "pubchem_only": bool(pr["pubchem_only"]),
            "exact_mass": float(pr["exact_mass"]),
            "ge500": float(pr["exact_mass"]) >= 500.0,
            "regime": reg,
            "is_na_k_only": reg == "pos_na_k",
            "in_cands": bool(in_cands_map.get(mid, False)),
            "n_cands": int(nc),
            "exact_4ckpt": bool(is_ex or (not in_cands_map.get(mid, False)) or nc <= 100),
        }
        for mk in SPREAD_MODES:
            rec[f"rank_{mk}"] = float(rk_src[mk].get(mid, float("inf")))
        for vname, k_cap, use_npf, sc_val, use_npo in VARIANTS:
            mk = mode_of(use_npf, sc_val, use_npo)
            rec[f"g4_{vname}"] = bool(rec[f"rank_{mk}"] <= k_cap)
            rec[f"sl_n_{vname}"] = int(min(nc, k_cap))
        per_mol_rows.append(rec)

    # ---------------------------------------------------------------------------------
    # 3. Also check live Fix-3 Gate-3-rescued molecules (reuse previous result if already computed)
    prev_p = OUT_ROOT / "part3a_results.json"
    if prev_p.is_file():
        prev_d = json.loads(prev_p.read_text())
        if prev_d.get("fix3_rescued_live_gate4", {}).get("n_rescued", 0) > 0:
            fix3_rescued_g4 = prev_d["fix3_rescued_live_gate4"]
            log(f"Reusing cached fix3_rescued_live_gate4 (n={fix3_rescued_g4['n_rescued']})")
        else:
            fix3_rescued_g4 = eval_fix3_rescued_live(idx, idx_np_arr, w_ship, obt_table, aw_fe, threads=12, processes=10)
    else:
        fix3_rescued_g4 = eval_fix3_rescued_live(idx, idx_np_arr, w_ship, obt_table, aw_fe, threads=12, processes=10)

    # ---------------------------------------------------------------------------------
    # 4. Assemble full Part 3A tables & breakdowns
    # ---------------------------------------------------------------------------------
    df = pd.DataFrame(per_mol_rows)
    df.to_parquet(OUT_ROOT / "part3a_gate4_per_mol.parquet", index=False)

    slices: list[tuple[str, np.ndarray]] = [
        ("Enveda", (df["dataset"] == "enveda_natural_products").to_numpy()),
        ("TIMS_Bench", (df["dataset"] == "timsbench_plant_standards").to_numpy()),
        ("Public_NP", (df["dataset"] == "public_natural_products").to_numpy()),
        ("NP04", df["dataset"].isin(NP_DATASETS).to_numpy()),
        ("GNPS", (df["dataset"] == "gnps_timstof_stress").to_numpy()),
        ("Dev04", np.ones(len(df), dtype=bool)),
        ("Ann04", (~df["pubchem_only"]).to_numpy()),
        ("PubOnly04", df["pubchem_only"].to_numpy()),
        ("NP04_Ann", (df["dataset"].isin(NP_DATASETS) & (~df["pubchem_only"])).to_numpy()),
        ("NP04_PubOnly", (df["dataset"].isin(NP_DATASETS) & df["pubchem_only"]).to_numpy()),
        ("GNPS_Ann", ((df["dataset"] == "gnps_timstof_stress") & (~df["pubchem_only"])).to_numpy()),
        ("GNPS_PubOnly", ((df["dataset"] == "gnps_timstof_stress") & df["pubchem_only"]).to_numpy()),
        ("Na_K_only", df["is_na_k_only"].to_numpy()),
        ("Heavy_ge500", df["ge500"].to_numpy()),
        ("NP04_Heavy_ge500", (df["dataset"].isin(NP_DATASETS) & df["ge500"]).to_numpy()),
    ]

    b0_col = "g4_S4_base"
    b0_np_sl = float(df.loc[df["dataset"].isin(NP_DATASETS), "sl_n_S4_base"].mean())
    b0_dev_sl = float(df["sl_n_S4_base"].mean())

    variant_summaries = []
    transitions_by_var: dict[str, Any] = {}
    for vname, k_cap, use_npf, sc_val, use_npo in VARIANTS:
        vc = f"g4_{vname}"
        slc = f"sl_n_{vname}"
        avg_np = float(df.loc[df["dataset"].isin(NP_DATASETS), slc].mean())
        avg_dev = float(df[slc].mean())
        s_dict: dict[str, Any] = {}
        for sname, smask in slices:
            sub = df[smask]
            n_s = len(sub)
            hits = int(sub[vc].sum())
            b0_hits = int(sub[b0_col].sum())
            gain = int((sub[vc] & ~sub[b0_col]).sum())
            loss = int((~sub[vc] & sub[b0_col]).sum())
            s_dict[sname] = {
                "n": n_s,
                "hits": hits,
                "recall": round(hits / max(n_s, 1), 5),
                "diff": round((hits - b0_hits) / max(n_s, 1), 5),
                "gained": gain,
                "lost": loss,
            }
        # Save exact transition molecules vs S4_base
        g_df = df[df[vc] & ~df[b0_col]]
        l_df = df[~df[vc] & df[b0_col]]
        mk = mode_of(use_npf, sc_val, use_npo)
        transitions_by_var[vname] = {
            "gained": [
                {"dataset": r.dataset, "molecule_id": r.molecule_id, "pubchem_only": bool(r.pubchem_only),
                 "ge500": bool(r.ge500), "is_na_k_only": bool(r.is_na_k_only),
                 "rank_S4_base": float(r.rank_full), "rank_new": float(getattr(r, f"rank_{mk}"))}
                for r in g_df.itertuples(index=False)
            ],
            "lost": [
                {"dataset": r.dataset, "molecule_id": r.molecule_id, "pubchem_only": bool(r.pubchem_only),
                 "ge500": bool(r.ge500), "is_na_k_only": bool(r.is_na_k_only),
                 "rank_S4_base": float(r.rank_full), "rank_new": float(getattr(r, f"rank_{mk}"))}
                for r in l_df.itertuples(index=False)
            ],
        }
        variant_summaries.append({
            "variant": vname,
            "K": k_cap,
            "npflag_before": use_npf,
            "npflag_scale": sc_val,
            "npobt_before": use_npo,
            "avg_sl_np": round(avg_np, 2),
            "avg_sl_dev": round(avg_dev, 2),
            "sl_mult_np": round(avg_np / max(b0_np_sl, 1e-9), 3),
            "sl_mult_dev": round(avg_dev / max(b0_dev_sl, 1e-9), 3),
            "slices": s_dict,
        })

    out_json = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_casmi_lock": True,
        "parity_checks": parity_checks,
        "fix3_llr_coverage": fix3_llr_coverage,
        "cosine_provenance": cosine_provenance,
        "proxy_validation": proxy_validation,
        "fix3_rescued_live_gate4": fix3_rescued_g4,
        "slice_counts": {sname: int(smask.sum()) for sname, smask in slices},
        "variants": variant_summaries,
        "transitions_vs_S4_base": transitions_by_var,
        "seconds": round(time.time() - t0, 1),
    }
    out_p = OUT_ROOT / "part3a_results.json"
    out_p.write_text(json.dumps(out_json, indent=2) + "\n")

    print("\n=== PART 3A: GATE-4 SHORTLIST RECALL UNDER wave_d_s4 (DEV FOLDS 0-4, N=3,370) ===")
    hdr = f"{'Variant':28s} | {'PubNP':>7s} {'NP04':>7s} {'GNPS':>7s} {'Dev04':>7s} | {'Ann04':>7s} {'Pub04':>7s} | {'Na/K':>7s} {'>=500':>7s} | {'NP +/-':>8s} {'Dev +/-':>9s} {'Pub +/-':>8s} | {'Mult':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for r in variant_summaries:
        s = r["slices"]
        print(
            f"{r['variant']:28s} | {100*s['Public_NP']['recall']:6.2f}% {100*s['NP04']['recall']:6.2f}% "
            f"{100*s['GNPS']['recall']:6.2f}% {100*s['Dev04']['recall']:6.2f}% | "
            f"{100*s['Ann04']['recall']:6.2f}% {100*s['PubOnly04']['recall']:6.2f}% | "
            f"{100*s['Na_K_only']['recall']:6.2f}% {100*s['Heavy_ge500']['recall']:6.2f}% | "
            f"{'+'+str(s['NP04']['gained'])+'/-'+str(s['NP04']['lost']):>8s} "
            f"{'+'+str(s['Dev04']['gained'])+'/-'+str(s['Dev04']['lost']):>9s} "
            f"{'+'+str(s['PubOnly04']['gained'])+'/-'+str(s['PubOnly04']['lost']):>8s} | {r['sl_mult_np']:4.2f}x"
        )
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
