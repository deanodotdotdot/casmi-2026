"""ONE Locked External Check of the 3 High-ROI 0 CU Pipeline Fixes on CASMI 2022 transfer (468) & CASMI 2017 (164).

STRICT EVALUATION DISCIPLINE (AGENTS.md):
  - Uses ONLY parameters locked strictly on unseen dev folds 0-4 (high_roi_dev.json):
      * Fix 1: --library-mode continuous --library-metric entropy --library-min-matched 3
               --lib-weight 15.0 --lib-floor 0.75 --multi-adduct-bonus 0.0 --e180-exclude-keys e180_only_keys.npy
      * Fix 2: --shortlist-size 200 --npflag-before-shortlist --npflag-shortlist-scale 0.5
      * Fix 3: --ppm 15.0 --timstof-ppm-offset 1.45 --formula-rank-mode window5_prior_ppm
               --top-high-mw 250 --high-mw-threshold 500.0
  - ZERO tuning, ZERO refitting, ZERO sweeping on CASMI.
  - Runs 100% REAL production stages (formula, formula_rank, formula_to_isomer, isomer_rank) on CPU (0 CU),
    comparing step-by-step against B0 (0.473 Champion: W1_t2 + FLARE, hard S5 0.70 K=2, K=100, legacy formula):
      1. B0
      2. + Fix 1
      3. + Fix 1 + Fix 2
      4. + Fix 1 + Fix 2 + Fix 3
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import catalog
from pipeline.formula import stage as FSTAGE
from pipeline.formula_rank import stage as FRSTAGE
from pipeline.formula_to_isomer import lookup as FLOOKUP, stage as F2ISTAGE
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.glacier._chem import normalize_smiles
from pipeline.isomer_rank import score as RSCORE, scorers, simulated, stage as RSTAGE
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
W1_T2_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
PER_MOL_CSV = Path("/home/dean/mass-spec/pipeline/results/evaluation/pipeline_readings/per_molecule.csv")
S3_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
S2_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"
FLARE_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
INDEX_NP_SCORE = INDEX_DIR / "index_np_score.npy"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
W1_NEG_DELTA = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
E180_KEYS = Path("/home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"
CUT = 25
BOOT = 10000

# Strictly locked dev folds 0-4 parameters (ZERO tuning on CASMI)
FIX1_KW = {
    "library_mode": "continuous",
    "library_metric": "entropy",
    "library_cross_adduct": True,
    "library_min_matched": 3,
    "lib_weight": 15.0,
    "lib_floor": 0.75,
    "multi_adduct_bonus": 0.0,
    "e180_exclude_keys": E180_KEYS,
}
B0_LIB_KW = {
    "library_mode": "fragment_max",
    "library_metric": "entropy",
    "library_cross_adduct": True,
    "library_min_matched": 2,
    "cutoff": 0.70,
}
FIX2_KW = {
    "shortlist_size": 200,
    "npflag_before_shortlist": True,
    "npflag_shortlist_scale": 0.5,
}
FIX3_FORMULA_KW = {"ppm": 15.0, "timstof_ppm_offset": 1.45}
FIX3_FRANK_KW = {"formula_rank_mode": "window5_prior_ppm"}
FIX3_F2I_KW = {"top_high_mw": 250, "high_mw_threshold": 500.0}
FLARE_KW = {
    "flare_checkpoint": FLARE_CKPT,
    "flare_weight": 0.50,
    "flare_scale": 1.7380,
    "flare_renorm": 1.1110,
    "flare_mode": "combined",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hide_path(ds: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def export_casmi_neg_store(out_root: Path) -> Path:
    """Materialize read-only CASMI negative GLACIER simulations into simulations/v1 layout."""
    neg_sha = FRSTAGE.sha256(S2_NEG_CKPT)
    by_key: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for p in (EXP3_NEG_CASMI, W1_NEG_DELTA):
        if not p.exists():
            continue
        t = pq.read_table(p, columns=["glacier_smiles", "adduct", "energy", "instrument", "mz", "intensity"])
        for gs, ad, ev, inst, mz, it in zip(
            t.column("glacier_smiles").to_pylist(),
            t.column("adduct").to_pylist(),
            t.column("energy").to_pylist(),
            t.column("instrument").to_pylist(),
            t.column("mz").to_pylist(),
            t.column("intensity").to_pylist(),
        ):
            if gs:
                by_key.setdefault((ad, float(ev), inst), {})[gs] = (np.asarray(mz, np.float32), np.asarray(it, np.float32))
    for (ad, ev, inst), dmap in sorted(by_key.items()):
        atag = scorers._adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        d = out_root / atag / inst / etag
        d.mkdir(parents=True, exist_ok=True)
        g_list = sorted(dmap)
        mzs = [dmap[g][0] for g in g_list]
        its = [dmap[g][1] for g in g_list]
        pms = [len(m) for m in mzs]
        tbl = pa.table({
            "molecule_key": pa.array([""] * len(g_list), pa.string()),
            "smiles": pa.array(g_list, pa.string()),
            "glacier_smiles": pa.array(g_list, pa.string()),
            "adduct": pa.array([ad] * len(g_list), pa.string()),
            "energy": pa.array([float(ev)] * len(g_list), pa.float64()),
            "instrument": pa.array([inst] * len(g_list), pa.string()),
            "mz": pa.array(mzs, pa.list_(pa.float32())),
            "intensity": pa.array(its, pa.list_(pa.float32())),
            "peaks_merged": pa.array(pms, pa.int32()),
            "error": pa.array([""] * len(g_list), pa.string()),
        }).replace_schema_metadata({"glacier_sha256": neg_sha, "adduct": ad, "energy": str(float(ev)), "instrument": inst})
        pq.write_table(tbl, d / "part-00000.parquet", compression="zstd")
        (d / "record.json").write_text(json.dumps({
            "contract": "simulations/v1", "checkpoint_sha256": neg_sha, "adduct": ad, "energy_ev": float(ev), "instrument": inst,
        }))
    return out_root


def mrr_series(ranked_dir: Path, accepted: dict[str, set[str]], pop_index: pd.Index) -> tuple[pd.Series, pd.Series]:
    rk = RSTAGE.read_ranked(ranked_dir, columns=["molecule_id", "rank", "key"]).to_pandas()
    rk = rk[rk["rank"] <= CUT]
    place = {}
    for mid, g in rk.groupby("molecule_id", sort=False):
        acc = accepted.get(mid, ())
        pv = np.nan
        for r_v, k_v in zip(g["rank"].to_numpy(), g["key"].tolist()):
            if k_v in acc:
                pv = float(r_v)
                break
        place[mid] = pv
    ps = pd.Series(place).reindex(pop_index)
    rr = (1.0 / ps.where(ps <= CUT)).fillna(0.0)
    return ps, rr


def paired_summary(rr_base: pd.Series, rr_var: pd.Series, p_base: pd.Series, p_var: pd.Series, rng: np.random.Generator) -> dict[str, Any]:
    a = rr_base.to_numpy(np.float64)
    b = rr_var.to_numpy(np.float64)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "first_place_base": int((p_base == 1).sum()),
        "first_place_variant": int((p_var == 1).sum()),
    }


def formula_gate_diagnostics(ds: str, formula_dir: Path, frank_dir: Path, f2i_dir: Path, pop_index: pd.Index) -> dict[str, Any]:
    """Compute Gate-2, Gate-3, formula Top-1/Top-10, and candidate count on an evaluation dataset."""
    from pipeline.formula import rules as frules
    ans_df = catalog.answers(ds)
    true_fks_by_mol: dict[str, set[int]] = {}
    for cid, form in zip(ans_df["case_id"].tolist(), ans_df["formula"].tolist()):
        c = frules.parse_formula(form)
        if c is not None:
            true_fks_by_mol.setdefault(cid, set()).add(int(frules.pack_keys(c)[0]))
    acc_keys_by_mol = ans_df.groupby("case_id").metric_key.agg(set).to_dict()
    f_tbl = FSTAGE.read_formulas(formula_dir, ["molecule_id", "formula_key"]).to_pandas()
    f_by_m = f_tbl.groupby("molecule_id")["formula_key"].agg(set).to_dict()
    sc_tbl = FRSTAGE.read_scores(frank_dir, ["molecule_id", "formula_key", "llr"]).to_pandas()
    c_tbl = pq.read_table(f2i_dir / "candidates.parquet", columns=["molecule_id", "key", "formula_key", "formula_rank"]).to_pandas()
    c_keys_by_m = c_tbl.groupby("molecule_id")["key"].agg(set).to_dict()
    c_fks_by_m = c_tbl.groupby("molecule_id")["formula_key"].agg(set).to_dict()

    g2 = g3_fk = g3_key = t1 = t10 = 0
    n_m = len(pop_index)
    sc_by_m = {m: g["formula_key"].to_numpy(np.uint64) for m, g in sc_tbl[sc_tbl["llr"].notna()].groupby("molecule_id", sort=False)}
    for mid in pop_index:
        tfks = true_fks_by_mol.get(mid, set())
        akeys = acc_keys_by_mol.get(mid, set())
        if f_by_m.get(mid, set()) & tfks:
            g2 += 1
        if c_fks_by_m.get(mid, set()) & tfks:
            g3_fk += 1
        if c_keys_by_m.get(mid, set()) & akeys:
            g3_key += 1
        arr = sc_by_m.get(mid)
        if arr is not None and len(arr):
            if int(arr[0]) in tfks:
                t1 += 1
            if any(int(x) in tfks for x in arr[:10]):
                t10 += 1
    f_rec = json.loads((formula_dir / "record.json").read_text())
    return {
        "molecules": n_m,
        "gate2_hits": g2, "gate2_pct": round(100.0 * g2 / n_m, 2),
        "gate3_fk_hits": g3_fk, "gate3_fk_pct": round(100.0 * g3_fk / n_m, 2),
        "gate3_key_hits": g3_key, "gate3_key_pct": round(100.0 * g3_key / n_m, 2),
        "formula_top1": t1, "formula_top1_pct": round(100.0 * t1 / n_m, 2),
        "formula_top10": t10, "formula_top10_pct": round(100.0 * t10 / n_m, 2),
        "total_candidates": int(len(c_tbl)),
        "spectra_timstof_calibrated": int(f_rec["counts"].get("spectra_timstof_calibrated", 0)),
    }


def build_np_sidecar_for_candidates(cand_dir: Path, idx: FLOOKUP.Index, idx_np_arr: np.ndarray, out_pq: Path) -> Path:
    """Slice O(1) precomputed index_np_score.npy into an np_scores.parquet sidecar (key -> np_score) for legacy capture dirs."""
    t = pq.read_table(cand_dir / "candidates.parquet", columns=["formula_key", "key"])
    fkeys = t.column("formula_key").to_numpy().astype(np.uint64)
    keys = t.column("key").to_numpy(zero_copy_only=False)
    # Deduplicate by key (keeping first formula_key occurrence)
    _, uniq_i = np.unique(keys, return_index=True)
    ufk = fkeys[uniq_i]
    uk = keys[uniq_i]
    vals = np.full(len(uk), np.nan, dtype=np.float32)
    order = np.argsort(ufk, kind="mergesort")
    sf = ufk[order]
    cuts = np.flatnonzero(np.r_[True, sf[1:] != sf[:-1], True])
    gf = sf[cuts[:-1]]
    spans = idx.spans(gf)
    for i in range(len(gf)):
        a, b = int(spans[i, 0]), int(spans[i, 1])
        if b <= a:
            continue
        r_idx = order[cuts[i] : cuts[i + 1]]
        ek = idx.table.column("key").slice(a, b - a).to_numpy(zero_copy_only=False)
        nv = idx_np_arr[a:b]
        qk = uk[r_idx]
        pos = np.searchsorted(ek, qk)
        pos_c = np.minimum(pos, len(ek) - 1)
        ok = (pos < len(ek)) & (ek[pos_c] == qk)
        if ok.any():
            vals[r_idx[ok]] = nv[pos_c[ok]]
    pq.write_table(pa.table({"key": pa.array(uk.tolist(), pa.string()), "np_score": pa.array(vals, pa.float32())}), out_pq)
    return out_pq


def eval_ranked_with_libs(
    ranked_nolib_dir: Path,
    spectra_path: Path,
    ref: Reference,
    h_noref: Path,
    h_twins: Path,
    accepted: dict[str, set[str]],
    pop_index: pd.Index,
    e180_sorted: np.ndarray,
    lib_variants: list[tuple[str, dict]],
) -> dict[str, dict[str, tuple[pd.Series, pd.Series]]]:
    """Exact bit-identical library evaluation on a complete `keep=1_000_000` nolib stage output.
    Because stage.run() computes prior+formula+spectral+simulated+fragment+analogue identically across
    nolib/noref/twins and ONLY applies library matching + order at the end, reading ALL rows once
    gives 100% bit-exact parity at 10x lower CPU cost."""
    rk = RSTAGE.read_ranked(ranked_nolib_dir, columns=["molecule_id", "rank", "key", "formula_rank", "score"]).to_pandas()
    mols_all = sorted(rk["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols_all)}
    # Restore contract tie-break order? Note: within a molecule, ties on score were already sorted by (formula_rank, orig_row),
    # so rank ascending preserves exact contract tie-breaking!
    mol_arr = rk["molecule_id"].map(mp).to_numpy(np.int64)
    fr_arr = rk["formula_rank"].to_numpy(np.int64)
    sc_base = rk["score"].to_numpy(np.float64)
    keys_pa = pa.array(rk["key"].tolist(), pa.string())
    is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(rk["molecule_id"].tolist(), rk["key"].tolist())], dtype=bool)
    n_mol = len(mols_all)

    def _to_mrr(sc_v: np.ndarray, lib_v: np.ndarray | None, cutoff: float = 0.70) -> tuple[pd.Series, pd.Series]:
        perm, _ = RSCORE.order(mol_arr, sc_v, fr_arr, lib_v, cutoff)
        pm = mol_arr[perm]
        starts = np.searchsorted(pm, np.arange(n_mol))
        ends = np.r_[starts[1:], len(perm)]
        place = {}
        for mi, mid in enumerate(mols_all):
            a_i, b_i = int(starts[mi]), int(ends[mi])
            pv = np.nan
            for k_i, r_i in enumerate(perm[a_i : min(b_i, a_i + CUT)]):
                if is_ans[r_i]:
                    pv = float(k_i + 1)
                    break
            place[mid] = pv
        ps = pd.Series(place).reindex(pop_index)
        rr = (1.0 / ps.where(ps <= CUT)).fillna(0.0)
        return ps, rr

    nolib_res = _to_mrr(sc_base, None)
    spec = RSTAGE.read_spectra(spectra_path, mols_all)
    ki_raw = ref.key_index(keys_pa)
    e180_mask = RSCORE.mask_excluded_keys(keys_pa, e180_sorted)
    ki_e180 = np.where(e180_mask, -1, ki_raw)

    hid_map = {
        "noref": RSTAGE.read_hide(h_noref, mols_all, ref)[0],
        "twins": RSTAGE.read_hide(h_twins, mols_all, ref)[0],
    }
    lib_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    out: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {}
    for vname, lkw in lib_variants:
        out[vname] = {"nolib": nolib_res}
        use_e180 = lkw.get("e180_exclude_keys") is not None
        ki_use = ki_e180 if use_e180 else ki_raw
        mm = int(lkw.get("library_min_matched", 2))
        metric = str(lkw.get("library_metric", "entropy"))
        cross = bool(lkw.get("library_cross_adduct", True))
        fl = float(lkw.get("lib_floor", RSCORE.LIB_FLOOR))
        mode = str(lkw.get("library_mode", "fragment_max"))
        for cond in ("noref", "twins"):
            ckey = (cond, use_e180, mm, metric, cross, fl)
            if ckey not in lib_cache:
                lv, _, nad, _ = RSTAGE.library_matches(
                    ref, mol_arr, ki_use, spec, hid_map[cond], log=lambda *a: None,
                    metric=metric, cross_adduct=cross, below_precursor=BELOW_PRECURSOR,
                    min_matched_peaks=mm, adduct_floor=fl,
                )
                lib_cache[ckey] = (lv, nad)
            lv, nad = lib_cache[ckey]
            if mode == "continuous":
                bonus = RSCORE.continuous_library_bonus(
                    lv, nad, lib_weight=float(lkw["lib_weight"]), lib_floor=fl,
                    multi_adduct_bonus=float(lkw["multi_adduct_bonus"]),
                )
                out[vname][cond] = _to_mrr(sc_base + bonus, None)
            else:
                out[vname][cond] = _to_mrr(sc_base, lv, cutoff=float(lkw.get("cutoff", 0.70)))
    return out


def main() -> None:
    t0 = time.time()
    per_mol = pd.read_csv(PER_MOL_CSV)
    ref = Reference(REFERENCE_DIR)
    idx_lookup = FLOOKUP.Index(INDEX_DIR)
    idx_np_arr = np.load(INDEX_NP_SCORE, mmap_mode="r")
    e180_sorted = RSCORE.load_excluded_keys(E180_KEYS)
    rng = np.random.default_rng(2026)

    out_report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "discipline": "ONE locked external check on CASMI 2022 transfer & CASMI 2017. Zero tuning or refitting on CASMI.",
        "locked_configs": {
            "B0": {"weights": W1_T2_SET, "flare": {"w": 0.50, "scale": 1.7380, "renorm": 1.1110}, "lib": B0_LIB_KW, "shortlist": 100, "formula": "legacy"},
            "Fix1": {k: str(v) if isinstance(v, Path) else v for k, v in FIX1_KW.items()},
            "Fix2": FIX2_KW,
            "Fix3": {**FIX3_FORMULA_KW, **FIX3_FRANK_KW, **FIX3_F2I_KW},
        },
        "datasets": {},
    }

    with tempfile.TemporaryDirectory(prefix="high_roi_ext_") as td:
        td_path = Path(td)
        neg_store = export_casmi_neg_store(td_path / "casmi_neg_store")
        pos_cache = td_path / "pos_cache"
        neg_cache = td_path / "neg_cache"
        pos_cache.mkdir()
        neg_cache.mkdir()

        for ds in EXTERNAL_DATASETS:
            t_ds = time.time()
            log(f"================ EXTERNAL CHECK: {ds} ================")
            inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
            cand_b0 = Path(inp["candidates"])
            tree_b0 = cand_b0.parent
            spectra_path = Path(inp["spectra"])
            h_noref = hide_path(ds, "noref")
            h_twins = hide_path(ds, "twins")
            cos_b0 = [
                resolve_cosine_cache("sim67", ds),
                resolve_cosine_cache("sim67_timstof", ds),
                resolve_cosine_cache("final30B", ds),
            ]
            accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

            # Build exact evaluation slices from per_molecule.csv (view == 'up_to_3_spectra', matching eval_flare_external.py)!
            pm_ds = per_mol[(per_mol["dataset"] == ds) & (per_mol["view"] == "up_to_3_spectra")].copy()
            pop_index = pd.Index(sorted(pm_ds["case_id"].tolist()))
            sp_meta = pq.read_table(spectra_path, columns=["molecule_id", "adduct", "instrument_type"]).to_pandas()
            pol_by_m = {}
            for mid, g in sp_meta.groupby("molecule_id", sort=False):
                ads = [str(a) for a in g["adduct"].tolist()]
                has_p = any(a.endswith("+") for a in ads)
                has_n = any(a.endswith("-") for a in ads)
                pol_by_m[mid] = "both" if (has_p and has_n) else ("pos_only" if has_p else "neg_only")
            pm_ds["pol"] = pm_ds["case_id"].map(pol_by_m)
            inst_counts = sp_meta["instrument_type"].astype(str).value_counts().to_dict()
            log(f"  {ds}: {len(pop_index)} molecules, instruments={inst_counts}")

            unseen = ~pm_ds["trained_on"].astype(bool)
            if ds == "casmi2022_transfer":
                no_ref_m = pm_ds["n_target_references_surviving"].to_numpy(int) == 0
                reach = pm_ds["reachable"].astype(bool).to_numpy()
                pub = pm_ds["pubchem_only"].astype(bool).to_numpy()
                key172_m = unseen.to_numpy() & reach & no_ref_m & (~pub)
                pub201_m = unseen.to_numpy() & reach & no_ref_m & pub
                slices = {
                    "key172": pd.Index(sorted(pm_ds.loc[key172_m, "case_id"].tolist())),
                    "key172_pos": pd.Index(sorted(pm_ds.loc[key172_m & (pm_ds["pol"] == "pos_only").to_numpy(), "case_id"].tolist())),
                    "key172_neg": pd.Index(sorted(pm_ds.loc[key172_m & (pm_ds["pol"] == "neg_only").to_numpy(), "case_id"].tolist())),
                    "pubchem_201": pd.Index(sorted(pm_ds.loc[pub201_m, "case_id"].tolist())),
                    "unseen_all": pd.Index(sorted(pm_ds.loc[unseen, "case_id"].tolist())),
                    "all_468": pop_index,
                }
                assert len(slices["key172"]) == 172, f"expected 172 key172, got {len(slices['key172'])}"
                assert len(slices["pubchem_201"]) == 201, f"expected 201 pubchem_201, got {len(slices['pubchem_201'])}"
                assert len(slices["unseen_all"]) == 396, f"expected 396 unseen_all, got {len(slices['unseen_all'])}"
            else:
                slices = {
                    "unseen_49": pd.Index(sorted(pm_ds.loc[unseen, "case_id"].tolist())),
                    "all_164": pop_index,
                }
                assert len(slices["unseen_49"]) == 49, f"expected 49 unseen_49, got {len(slices['unseen_49'])}"
            log(f"  {ds} slices: { {k: len(v) for k, v in slices.items()} }")

            # Common routed GLACIER & analogue kwargs (identical to 0.473 Champion!)
            common_kw = dict(
                weights=W1_T2_SET,
                threads=16,
                processes=16,
                analogue_reference=ref,
                analogue_hide=Path(inp["analogue_hide"]),
                structures=Path(inp["structures"]),
                simulations=[],
                simulation_cache=False,
                obtainable=Path(inp["obtainable"]),
                glacier_pos_checkpoint=S3_CKPT,
                glacier_pos_simulations=[W1_S3_STORES],
                glacier_pos_instrument="timsTOF",
                glacier_pos_cache=pos_cache,
                glacier_neg_checkpoint=S2_NEG_CKPT,
                glacier_neg_simulations=[neg_store],
                glacier_neg_instrument="timsTOF",
                glacier_neg_cache=neg_cache,
                glacier_neg_mode="adduct_energy",
                glacier_energy_match=True,
                glacier_null_energy="merge204060",
                glacier_merge_mode="bpi",
                glacier_metric="hybrid",
                glacier_entropy_weight=0.5,
                **FLARE_KW,
            )

            # Build fast O(1) np_scores sidecar for legacy cand_b0 (zero RDKit NP_Score recomputation!)
            np_sidecar_b0 = build_np_sidecar_for_candidates(cand_b0, idx_lookup, idx_np_arr, td_path / f"{ds}_np_b0.parquet")

            # --- Step 0: Run Fix 3 formula -> formula_rank -> formula_to_isomer (checking Orbitrap/QTOF safety!) ---
            log(f"  Running Fix 3 formula stages on {ds} (ppm=15, timstof_ppm_offset=1.45, window5_prior_ppm, top_high_mw=250)...")
            t_f3 = time.time()
            f3_root = td_path / f"{ds}_fix3"
            FSTAGE.run(spectra_path, f3_root / "formula", processes=16, log=lambda *a: None, **FIX3_FORMULA_KW)
            FRSTAGE.run(f3_root / "formula", spectra_path, f3_root / "formula_rank", restrict_to=INDEX_DIR / KEYS_FILE,
                        processes=16, log=lambda *a: None, **FIX3_FRANK_KW)
            F2ISTAGE.run(f3_root / "formula_rank", f3_root / "formula_to_isomer", index=INDEX_DIR,
                         index_np_score=INDEX_NP_SCORE, log=lambda *a: None, **FIX3_F2I_KW)
            log(f"  Fix 3 formula chain done in {time.time()-t_f3:.1f}s")

            eval_base = Path("/home/dean/mass-spec/build/evaluation_runs") / ds / "up_to_3_spectra"
            diag_b0 = formula_gate_diagnostics(ds, eval_base / "formula", eval_base / "formula_rank", cand_b0, pop_index)
            diag_f3 = formula_gate_diagnostics(ds, f3_root / "formula", f3_root / "formula_rank", f3_root / "formula_to_isomer", pop_index)
            log(f"  Formula diag B0: {diag_b0}")
            log(f"  Formula diag F3: {diag_f3}")
            assert diag_f3["spectra_timstof_calibrated"] == 0, f"Orbitrap/QTOF safety violation on {ds}!"

            def run_nolib_full(tag: str, cand_dir: Path, cos_arg, ranker_arg, extra_kw: dict, np_sc=None) -> Path:
                out_d = td_path / f"{ds}_{tag}_nolib"
                t_c = time.time()
                rec = RSTAGE.run(
                    candidates=cand_dir, spectra=spectra_path, out=out_d,
                    reference=None, hide=None, cosines=cos_arg, ranker=ranker_arg,
                    keep=1_000_000, np_scores=np_sc, log=lambda *a: None, **common_kw, **extra_kw,
                )
                assert rec["counts"]["rows_written"] == rec["counts"]["candidates"], "keep=1_000_000 truncated candidates!"
                log(f"    [{ds}] {tag:10s} stage.run(nolib, all {rec['counts']['candidates']:,} cands) in {time.time()-t_c:.1f}s")
                return out_d

            # --- Steps 1 & 2: B0 and +Fix 1 (exact same nolib score, differ ONLY in library rule!) ---
            dir_b0 = run_nolib_full("B0", cand_b0, cos_b0, None, {}, np_sc=np_sidecar_b0)
            ev_b0_f1 = eval_ranked_with_libs(
                dir_b0, spectra_path, ref, h_noref, h_twins, accepted, pop_index, e180_sorted,
                [("B0", B0_LIB_KW), ("+Fix1", FIX1_KW)],
            )
            res_b0, res_f1 = ev_b0_f1["B0"], ev_b0_f1["+Fix1"]

            # --- Step 3: + Fix 1 + Fix 2 (locked K200_npflagHALF) ---
            dir_f12 = run_nolib_full("Fix12", cand_b0, cos_b0, None, FIX2_KW, np_sc=np_sidecar_b0)
            res_f12 = eval_ranked_with_libs(
                dir_f12, spectra_path, ref, h_noref, h_twins, accepted, pop_index, e180_sorted,
                [("+Fix1+2", FIX1_KW)],
            )["+Fix1+2"]

            # --- Step 4: + Fix 1 + Fix 2 + Fix 3 (locked formula + formula_rank + high-MW cap, live W1_t2 ranker!) ---
            dir_f123 = run_nolib_full("Fix123", f3_root / "formula_to_isomer", None, RANKER_DIR, FIX2_KW, np_sc=None)
            res_f123 = eval_ranked_with_libs(
                dir_f123, spectra_path, ref, h_noref, h_twins, accepted, pop_index, e180_sorted,
                [("+Fix1+2+3", FIX1_KW)],
            )["+Fix1+2+3"]

            for tag, rmap in (("B0", res_b0), ("+Fix1", res_f1), ("+Fix1+2", res_f12), ("+Fix1+2+3", res_f123)):
                hi_k = "key172" if "key172" in slices else "unseen_49"
                log(
                    f"    [{ds}] {tag:9s} | "
                    f"nolib {hi_k}={rmap['nolib'][1].reindex(slices[hi_k]).mean():.4f} all={rmap['nolib'][1].mean():.4f} | "
                    f"noref {hi_k}={rmap['noref'][1].reindex(slices[hi_k]).mean():.4f} all={rmap['noref'][1].mean():.4f} | "
                    f"twins {hi_k}={rmap['twins'][1].reindex(slices[hi_k]).mean():.4f} all={rmap['twins'][1].mean():.4f}"
                )

            # Assemble paired tables & 10,000-bootstrap 95% CIs!
            steps = [("B0", res_b0), ("+Fix1", res_f1), ("+Fix1+2", res_f12), ("+Fix1+2+3", res_f123)]
            ds_out: dict[str, Any] = {
                "molecules": int(len(pop_index)),
                "instruments": inst_counts,
                "formula_diagnostics": {"B0": diag_b0, "Fix3": diag_f3},
                "vs_B0": {},
                "incremental": {},
            }
            for sname, sres in steps[1:]:
                ds_out["vs_B0"][sname] = {}
                for cond in ("nolib", "noref", "twins"):
                    ds_out["vs_B0"][sname][cond] = {}
                    for sl_name, sl_idx in slices.items():
                        ds_out["vs_B0"][sname][cond][sl_name] = paired_summary(
                            res_b0[cond][1].reindex(sl_idx), sres[cond][1].reindex(sl_idx),
                            res_b0[cond][0].reindex(sl_idx), sres[cond][0].reindex(sl_idx),
                            rng,
                        )
            for (prev_name, prev_res), (cur_name, cur_res) in zip(steps[:-1], steps[1:]):
                key_inc = f"{cur_name}_vs_{prev_name}"
                ds_out["incremental"][key_inc] = {}
                for cond in ("nolib", "noref", "twins"):
                    ds_out["incremental"][key_inc][cond] = {}
                    for sl_name, sl_idx in slices.items():
                        ds_out["incremental"][key_inc][cond][sl_name] = paired_summary(
                            prev_res[cond][1].reindex(sl_idx), cur_res[cond][1].reindex(sl_idx),
                            prev_res[cond][0].reindex(sl_idx), cur_res[cond][0].reindex(sl_idx),
                            rng,
                        )
            out_report["datasets"][ds] = ds_out
            log(f"Finished {ds} in {time.time()-t_ds:.1f}s")

    out_path = OUT_DIR / "high_roi_external.json"
    out_path.write_text(json.dumps(out_report, indent=1) + "\n")
    log(f"Saved {out_path} in {time.time()-t0:.1f}s")

    # Print crisp executive summary table!
    print("\n================ LOCKED EXTERNAL CHECK SUMMARY ================")
    for ds in EXTERNAL_DATASETS:
        d = out_report["datasets"][ds]
        print(f"\n--- {ds} (timsTOF calibrated={d['formula_diagnostics']['Fix3']['spectra_timstof_calibrated']}) ---")
        print(f"  Formula Gate3: B0={d['formula_diagnostics']['B0']['gate3_key_pct']}% (t1={d['formula_diagnostics']['B0']['formula_top1_pct']}%) "
              f"-> Fix3={d['formula_diagnostics']['Fix3']['gate3_key_pct']}% (t1={d['formula_diagnostics']['Fix3']['formula_top1_pct']}%)")
        for sname in ("+Fix1", "+Fix1+2", "+Fix1+2+3"):
            for cond in ("noref", "twins", "nolib"):
                row_s = []
                for sl_name, m in d["vs_B0"][sname][cond].items():
                    row_s.append(f"{sl_name}:{m['base']:.4f}->{m['variant']:.4f}({m['difference']:+.4f} {m['interval']})")
                print(f"  {sname:9s} {cond:5s} | " + " | ".join(row_s))


if __name__ == "__main__":
    main()
