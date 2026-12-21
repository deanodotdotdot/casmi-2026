"""Fix 1 Dev Folds 0-4 Ablation: Continuous Library Fusion + min_matched (2, 3, 4) + e180_excl + multi_adduct_bonus.

Strictly CPU-only, strictly unseen dev datasets (ZERO CASMI access).
Selection performed strictly on folds 0-4 (fold != 'external_check'), reporting both folds 0-4 and full unseen dev.
Computes EXACT precursor-stripped entropy library matches with real Reference for min_matched in {2, 3, 4}
and verifies bit-exact parity with dev_cache's lib_twins_any / lib_noref_any at min_matched=2.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.isomer_rank import combiner, score, stage as rstage
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
DEFAULT_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
FLARE_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
E180_KEYS_PATH = Path("/home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy")
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")
REFERENCE_DIR = Path("/home/dean/mass-spec/build/isomer_rank/reference")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CUT = 25
BOOT = 5000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hide_path(ds: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def load_e180_set() -> set[str]:
    arr = np.load(E180_KEYS_PATH, allow_pickle=False)
    return {x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.ravel().tolist()}


def eval_mrr_per_mol(
    mol_arr: np.ndarray,
    n_mols: int,
    mols: list[str],
    scores: np.ndarray,
    fr: np.ndarray,
    is_ans: np.ndarray,
    pop_mids: list[str],
    lib_vals: np.ndarray | None = None,
    cutoff: float = 0.70,
) -> pd.Series:
    sc = np.nan_to_num(scores, nan=-1e9)
    perm, _ = score.order(mol_arr, sc, fr, lib_vals, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mols))
    ends = np.r_[starts[1:], len(perm)]
    rr_map = {}
    for mi, mid in enumerate(mols):
        a, b = int(starts[mi]), int(ends[mi])
        rr = 0.0
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                rr = 1.0 / float(k_idx + 1)
                break
        rr_map[mid] = rr
    return pd.Series(rr_map).reindex(pop_mids).fillna(0.0)


def paired_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    diff = b - a
    d = float(diff.mean())
    if np.all(np.abs(diff) <= 1e-15):
        return d, 0.0, 0.0
    boots = rng.choice(diff, size=(BOOT, len(diff))).mean(axis=1)
    return d, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    t0 = time.time()
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert not any("casmi" in str(d).lower() for d in meta["dataset"].unique())
    audit = pq.read_table(AUDIT_PATH).to_pandas()
    flare_all = pq.read_table(FLARE_SCORES).to_pandas()
    e180_set = load_e180_set()
    log(f"Loaded meta ({len(meta)}), audit ({len(audit)}), e180_keys ({len(e180_set):,})")

    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])

    # Load dev_cache + FLARE and compute exact W1_t2 + FLARE base scores (matching shipped 0.473 params!)
    # Note: shipped 0.473 params are flare_weight=0.50, flare_scale=1.7380, flare_renorm=1.1110
    ref = Reference(REFERENCE_DIR)
    log(f"Opened Reference ({ref.n:,} spectra, {len(ref.keys):,} keys)")

    packs = {}
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        fl = flare_all[flare_all["dataset"] == ds].reset_index(drop=True)
        assert len(df) == len(fl) and (df["orig_row"].to_numpy() == fl["orig_row"].to_numpy()).all()

        df["t2_ens"] = (df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0
        fl_v = fl["flare_score"].to_numpy(np.float64).copy()
        in_sl = df["in_shortlist"].to_numpy(bool)
        if not np.isfinite(fl_v).all():
            mu_map = pd.Series(fl_v, index=df.index)[in_sl & np.isfinite(fl_v)].groupby(df["molecule_id"]).mean()
            mu = df["molecule_id"].map(mu_map).fillna(0.0).to_numpy(np.float64)
            fl_v = np.where(np.isfinite(fl_v), fl_v, mu)

        # Match stage.py's exact FLARE shortlist mean-preserving blend (for shortlist rows) + raw for non-shortlist!
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        sl_idx = np.flatnonzero(in_sl)

        from pipeline.flare.scorer import blend_shortlist_cosines
        cos_bl, _ = blend_shortlist_cosines(
            df["t2_ens"].to_numpy(np.float64), mol_arr, sl_idx, fl_v[sl_idx], len(mols),
            weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True,
        )
        g_term = np.where(df["has_glacier"].to_numpy(bool), c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
        tot_fl = (
            df["prior"].to_numpy(np.float64)
            + a_w * df["formula_llr"].to_numpy(np.float64)
            + b_w * cos_bl
            + g_term
            + df["frag"].to_numpy(np.float64)
            + df["ana"].to_numpy(np.float64)
        )

        # Check non-shortlist rows in dev_cache
        n_non_sl = int((~in_sl).sum())
        n_non_sl_ref = int(((~in_sl) & df["has_ref"].to_numpy(bool)).sum())
        log(f"  {ds}: rows={len(df):,}, in_sl={len(sl_idx):,}, non_sl={n_non_sl:,} (has_ref={n_non_sl_ref:,})")

        # Compute EXACT library_matches for min_matched in (2, 3, 4) for both twins and noref!
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        spec = rstage.read_spectra(Path(inp["spectra"]), mols)
        keys_pa = pa.array(df["key"].tolist(), pa.string())
        key_idx_raw = ref.key_index(keys_pa)
        is_e180 = df["key"].isin(e180_set).to_numpy(bool)

        lib_data = {}
        for cond in ("twins", "noref"):
            hid_codes, _ = rstage.read_hide(hide_path(ds, cond), mols, ref)
            for mm in (2, 3, 4):
                # Use adduct_floor=0.60 when collecting n_adducts; wait: n_adducts depends on lib_floor!
                # Let's compute exact lib sim (independent of adduct_floor) and verify mm=2 parity vs dev_cache!
                lib_s, n_sp, n_ad60, _ = rstage.library_matches(
                    ref, mol_arr, key_idx_raw, spec, hid_codes, log=lambda *a: None,
                    metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                    min_matched_peaks=mm, adduct_floor=0.60,
                )
                if mm == 2:
                    cached = df[f"lib_{cond}_any"].to_numpy(np.float64)
                    both_fin = np.isfinite(lib_s) & np.isfinite(cached)
                    diff = float(np.max(np.abs(lib_s[both_fin] - cached[both_fin]))) if both_fin.any() else 0.0
                    fin_mismatch = int((np.isfinite(lib_s) != np.isfinite(cached)).sum())
                    log(f"    parity {ds} {cond} mm=2: max_abs_diff={diff:.2e}, finite_mismatch={fin_mismatch}")
                lib_data[(cond, mm)] = (lib_s, n_ad60)
            # Also compute n_adducts for floors 0.65, 0.70, 0.75 at mm=2,3,4 only if needed;
            # Actually let's compute exact n_adducts per (cond, mm, fl) cleanly via helper or fast pass!
            # Wait: let's check how fast library_matches was above — super fast! Let's also compute n_adducts at fl=0.70, 0.75
            for mm in (2, 3, 4):
                for fl_v_ad in (0.65, 0.70, 0.75):
                    _, _, n_ad, _ = rstage.library_matches(
                        ref, mol_arr, key_idx_raw, spec, hid_codes, log=lambda *a: None,
                        metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                        min_matched_peaks=mm, adduct_floor=fl_v_ad,
                    )
                    lib_data[(cond, mm, fl_v_ad)] = n_ad

        packs[ds] = {
            "df": df,
            "mols": mols,
            "mol_arr": mol_arr,
            "fr": df["formula_rank"].to_numpy(np.int64),
            "is_ans": df["is_answer"].to_numpy(bool),
            "tot_fl": tot_fl,
            "is_e180": is_e180,
            "lib_data": lib_data,
        }

    # Build slice ID lists (BOTH strict folds 0-4 and full unseen dev!)
    audit04 = audit[audit["fold"].astype(str) != "external_check"].copy()
    slices_04 = {
        "env04": audit04.loc[audit04["dataset"] == "enveda_natural_products", "molecule_id"].tolist(),
        "tb04": audit04.loc[audit04["dataset"] == "timsbench_plant_standards", "molecule_id"].tolist(),
        "pubnp04": audit04.loc[audit04["dataset"] == "public_natural_products", "molecule_id"].tolist(),
        "np04": audit04.loc[audit04["dataset"].isin(NP_DATASETS), "molecule_id"].tolist(),
        "gnps04": audit04.loc[audit04["dataset"] == "gnps_timstof_stress", "molecule_id"].tolist(),
        "dev04": audit04["molecule_id"].tolist(),
        "flav_np04": audit04.loc[audit04["dataset"].isin(NP_DATASETS) & audit04["is_flavonoid_polyphenol"].astype(bool), "molecule_id"].tolist(),
        "dual_np04": audit04.loc[audit04["dataset"].isin(NP_DATASETS) & (audit04["polarity"] == "both"), "molecule_id"].tolist(),
        "ann04": audit04.loc[~audit04["pubchem_only"].astype(bool), "molecule_id"].tolist(),
        "pub04": audit04.loc[audit04["pubchem_only"].astype(bool), "molecule_id"].tolist(),
    }
    slices_all = {
        "env": audit.loc[audit["dataset"] == "enveda_natural_products", "molecule_id"].tolist(),
        "tb": audit.loc[audit["dataset"] == "timsbench_plant_standards", "molecule_id"].tolist(),
        "pubnp": audit.loc[audit["dataset"] == "public_natural_products", "molecule_id"].tolist(),
        "np": audit.loc[audit["dataset"].isin(NP_DATASETS), "molecule_id"].tolist(),
        "gnps": audit.loc[audit["dataset"] == "gnps_timstof_stress", "molecule_id"].tolist(),
        "dev": audit["molecule_id"].tolist(),
        "flav_np": audit.loc[audit["dataset"].isin(NP_DATASETS) & audit["is_flavonoid_polyphenol"].astype(bool), "molecule_id"].tolist(),
        "dual_np": audit.loc[audit["dataset"].isin(NP_DATASETS) & (audit["polarity"] == "both"), "molecule_id"].tolist(),
        "ann": audit.loc[~audit["pubchem_only"].astype(bool), "molecule_id"].tolist(),
        "pub": audit.loc[audit["pubchem_only"].astype(bool), "molecule_id"].tolist(),
    }

    pop_by_ds = {ds: audit.loc[audit["dataset"] == ds, "molecule_id"].tolist() for ds in DEV_DATASETS}

    def eval_rule(rule_type: str, mm: int = 2, e180_excl: bool = False, w: float = 0.0, fl: float = 0.70,
                  ma: float = 0.0, cutoff: float = 0.70) -> dict[str, pd.Series]:
        out = {}
        for cond in ("twins", "noref"):
            parts = []
            for ds in DEV_DATASETS:
                pk = packs[ds]
                sc = pk["tot_fl"].copy()
                if rule_type == "nolib":
                    lv = None
                else:
                    raw_lib, n_ad60 = pk["lib_data"][(cond, mm)]
                    lv = raw_lib.copy()
                    if e180_excl:
                        lv = np.where(pk["is_e180"], np.nan, lv)
                    if rule_type == "continuous":
                        n_ad = n_ad60 if fl == 0.60 else pk["lib_data"][(cond, mm, fl)]
                        if e180_excl:
                            n_ad = np.where(pk["is_e180"], 0, n_ad)
                        bonus = score.continuous_library_bonus(lv, n_ad if ma != 0.0 else None, lib_weight=w, lib_floor=fl, multi_adduct_bonus=ma)
                        sc = sc + bonus
                        lv = None
                rr = eval_mrr_per_mol(pk["mol_arr"], len(pk["mols"]), pk["mols"], sc, pk["fr"], pk["is_ans"], pop_by_ds[ds], lib_vals=lv, cutoff=cutoff)
                parts.append(rr)
            out[cond] = pd.concat(parts)
        return out

    # Evaluate baselines + full grid
    results = []
    # Baselines
    rr_nolib = eval_rule("nolib")
    rr_b0 = eval_rule("hard", mm=2, e180_excl=False, cutoff=0.70)
    rr_hard_e180_k2 = eval_rule("hard", mm=2, e180_excl=True, cutoff=0.70)
    rr_hard_80_k4 = eval_rule("hard", mm=4, e180_excl=True, cutoff=0.80)

    def summarize(name: str, cfg_d: dict, rr_dict: dict[str, pd.Series]) -> dict:
        row = {"name": name, **cfg_d}
        for cond in ("twins", "noref"):
            s = rr_dict[cond]
            for sk, mids in slices_04.items():
                row[f"{cond}_{sk}"] = round(float(s.reindex(mids).mean()), 5)
            for sk, mids in slices_all.items():
                row[f"{cond}_{sk}"] = round(float(s.reindex(mids).mean()), 5)
        # C1/C2 objective on NP folds 0-4 (0.30 * twins + 0.70 * noref)
        row["c1c2_np04"] = round(0.30 * row["twins_np04"] + 0.70 * row["noref_np04"], 5)
        row["c1c2_np_all"] = round(0.30 * row["twins_np"] + 0.70 * row["noref_np"], 5)
        row["c1c2_dev04"] = round(0.30 * row["twins_dev04"] + 0.70 * row["noref_dev04"], 5)
        row["pareto_np04"] = bool(row["twins_np04"] >= b0_summary["twins_np04"] and row["noref_np04"] >= b0_summary["noref_np04"]) if b0_summary else False
        row["pareto_both04"] = bool(
            row["twins_np04"] >= b0_summary["twins_np04"]
            and row["noref_np04"] >= b0_summary["noref_np04"]
            and row["twins_dev04"] >= b0_summary["twins_dev04"]
            and row["noref_dev04"] >= b0_summary["noref_dev04"]
        ) if b0_summary else False
        return row

    b0_summary = None
    b0_summary = summarize("B0_S5_hard_0.70_K2", {"rule": "hard", "mm": 2, "e180": False, "w": None, "fl": None, "ma": 0.0, "cut": 0.70}, rr_b0)
    results.append(summarize("nolib", {"rule": "nolib", "mm": 0, "e180": False, "w": None, "fl": None, "ma": 0.0, "cut": None}, rr_nolib))
    results.append(b0_summary)
    results.append(summarize("S5_hard_0.70_K2_e180", {"rule": "hard", "mm": 2, "e180": True, "w": None, "fl": None, "ma": 0.0, "cut": 0.70}, rr_hard_e180_k2))
    results.append(summarize("S5_hard_0.80_K4_e180", {"rule": "hard", "mm": 4, "e180": True, "w": None, "fl": None, "ma": 0.0, "cut": 0.80}, rr_hard_80_k4))

    # Full continuous sweep: w in (10, 15, 20, 25), fl in (0.60, 0.65, 0.70, 0.75), mm in (2, 3, 4), e180 in (False, True), ma=0.0
    # Plus check ma=2.0 on representative configs!
    rr_cache = {}
    for mm in (2, 3, 4):
        for w in (10.0, 15.0, 20.0, 25.0):
            for fl in (0.60, 0.65, 0.70, 0.75):
                for e180 in (False, True):
                    name = f"cont_w{int(w)}_fl{fl:.2f}_K{mm}_{'e180' if e180 else 'raw'}_ma0"
                    rr = eval_rule("continuous", mm=mm, e180_excl=e180, w=w, fl=fl, ma=0.0)
                    row = summarize(name, {"rule": "continuous", "mm": mm, "e180": e180, "w": w, "fl": fl, "ma": 0.0, "cut": None}, rr)
                    results.append(row)
                    if e180:
                        rr_cache[name] = rr

    # Also test multi_adduct_bonus=2.0 on key e180 configs (mm=3,4; w=15,20; fl=0.65,0.70,0.75)
    for mm in (2, 3, 4):
        for w in (15.0, 20.0):
            for fl in (0.65, 0.70, 0.75):
                name = f"cont_w{int(w)}_fl{fl:.2f}_K{mm}_e180_ma2"
                rr = eval_rule("continuous", mm=mm, e180_excl=True, w=w, fl=fl, ma=2.0)
                row = summarize(name, {"rule": "continuous", "mm": mm, "e180": True, "w": w, "fl": fl, "ma": 2.0, "cut": None}, rr)
                results.append(row)
                rr_cache[name] = rr

    res_df = pd.DataFrame(results)
    log(f"Completed {len(res_df)} Fix 1 evaluations in {time.time() - t0:.1f}s")

    # Print baselines
    print("\n=== BASELINES (Folds 0-4 Strict) ===")
    cols_show = ["name", "noref_np04", "twins_np04", "c1c2_np04", "noref_env04", "twins_env04", "noref_pubnp04", "twins_pubnp04",
                 "noref_gnps04", "twins_gnps04", "noref_flav_np04", "noref_dual_np04", "pareto_np04", "pareto_both04"]
    print(res_df[res_df["rule"] != "continuous"][cols_show].to_string(index=False))

    # Print TOP 15 by C1/C2 NP folds 0-4
    cont_df = res_df[res_df["rule"] == "continuous"].copy()
    print("\n=== TOP 15 CONTINUOUS BY C1/C2 (0.30*twins + 0.70*noref on NP folds 0-4) ===")
    print(cont_df.sort_values("c1c2_np04", ascending=False).head(15)[cols_show].to_string(index=False))

    # Print ALL Pareto-strict on NP folds 0-4 (beats B0 on BOTH twins_np04 AND noref_np04)
    pareto_np = cont_df[cont_df["pareto_np04"]].sort_values("c1c2_np04", ascending=False)
    print(f"\n=== PARETO-STRICT ON NP FOLDS 0-4 ({len(pareto_np)} configs beat B0 on BOTH NP twins & NP noref) ===")
    print(pareto_np.head(15)[cols_show].to_string(index=False))

    pareto_both = cont_df[cont_df["pareto_both04"]].sort_values("c1c2_np04", ascending=False)
    print(f"\n=== PARETO-STRICT ON BOTH NP & DEV FOLDS 0-4 ({len(pareto_both)} configs) ===")
    print(pareto_both.head(15)[cols_show].to_string(index=False))

    # Print effect of e180_excl and ma=0 vs ma=2 and mm=2 vs 3 vs 4
    print("\n=== MARGINAL EFFECT OF min_matched (2 vs 3 vs 4), e180_excl, and multi_adduct_bonus (0 vs 2) ===")
    sub_m = cont_df[(cont_df["w"].isin([15.0, 20.0])) & (cont_df["fl"].isin([0.65, 0.70, 0.75]))]
    print(sub_m.sort_values(["w", "fl", "mm", "e180", "ma"])[
        ["name", "noref_np04", "twins_np04", "c1c2_np04", "noref_dev04", "twins_dev04", "noref_flav_np04", "noref_dual_np04"]
    ].to_string(index=False))

    # Detailed paired CIs for top candidates vs B0 on full unseen dev AND folds 0-4
    rng = np.random.default_rng(42)
    top_pareto = pareto_np.iloc[0]["name"] if len(pareto_np) else None
    top_pareto_both = pareto_both.iloc[0]["name"] if len(pareto_both) else None
    # Best C1/C2 that keeps twins_np04 within 0.010 of B0 (not sacrificing twins badly)
    c1c2_balanced = cont_df[cont_df["twins_np04"] >= b0_summary["twins_np04"] - 0.010].sort_values("c1c2_np04", ascending=False)
    top_c1c2_bal = c1c2_balanced.iloc[0]["name"] if len(c1c2_balanced) else None
    top_c1c2_abs = cont_df.sort_values("c1c2_np04", ascending=False).iloc[0]["name"]

    pick_names = list(dict.fromkeys([x for x in (top_pareto_both, top_pareto, top_c1c2_bal, top_c1c2_abs, "cont_w15_fl0.70_K4_e180_ma0", "cont_w15_fl0.75_K4_e180_ma0", "cont_w20_fl0.65_K4_e180_ma0") if x and x in rr_cache]))
    print("\n=== PAIRED BOOTSTRAP 95% CIs vs B0 (S5 hard 0.70 K=2) ON FULL UNSEEN DEV ===")
    ci_summary = {}
    for nm in pick_names:
        rr = rr_cache[nm]
        ci_summary[nm] = {}
        print(f"\nCandidate: {nm}")
        for cond in ("noref", "twins"):
            for sk in ("env", "tb", "pubnp", "np", "gnps", "dev", "flav_np", "dual_np", "ann", "pub"):
                mids = slices_all[sk]
                a = rr_b0[cond].reindex(mids).to_numpy(np.float64)
                b = rr[cond].reindex(mids).to_numpy(np.float64)
                d, lo, hi = paired_ci(a, b, rng)
                ci_summary[nm][f"{cond}_{sk}"] = {"base": round(float(a.mean()), 4), "var": round(float(b.mean()), 4), "delta": round(d, 4), "ci": [round(lo, 4), round(hi, 4)]}
            c_env = ci_summary[nm][f"{cond}_env"]
            c_pnp = ci_summary[nm][f"{cond}_pubnp"]
            c_np = ci_summary[nm][f"{cond}_np"]
            c_gn = ci_summary[nm][f"{cond}_gnps"]
            c_dv = ci_summary[nm][f"{cond}_dev"]
            c_fl = ci_summary[nm][f"{cond}_flav_np"]
            c_du = ci_summary[nm][f"{cond}_dual_np"]
            print(
                f"  {cond:5s} | NP={c_np['var']:.4f} ({c_np['delta']:+.4f} [{c_np['ci'][0]:+.4f},{c_np['ci'][1]:+.4f}]) | "
                f"Env={c_env['var']:.4f} ({c_env['delta']:+.4f}) | PubNP={c_pnp['var']:.4f} ({c_pnp['delta']:+.4f}) | "
                f"GNPS={c_gn['var']:.4f} ({c_gn['delta']:+.4f}) | Dev={c_dv['var']:.4f} ({c_dv['delta']:+.4f}) | "
                f"Flav={c_fl['var']:.4f} ({c_fl['delta']:+.4f}) | Dual={c_du['var']:.4f} ({c_du['delta']:+.4f})"
            )

    out_json = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "b0": b0_summary,
        "top_pareto_np04": top_pareto,
        "top_pareto_both04": top_pareto_both,
        "top_c1c2_balanced": top_c1c2_bal,
        "top_c1c2_abs": top_c1c2_abs,
        "paired_cis_vs_b0": ci_summary,
        "grid": results,
    }
    (OUT_DIR / "fix1_dev_ablation.json").write_text(json.dumps(out_json, indent=1) + "\n")
    log(f"Saved {OUT_DIR / 'fix1_dev_ablation.json'}")


if __name__ == "__main__":
    main()
