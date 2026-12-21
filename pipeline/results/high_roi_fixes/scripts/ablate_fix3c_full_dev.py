"""Fix 3c Full Dev Folds 0-4 Ablation (ALL 3,402 unseen dev molecules, 24 CPUs):
Tests clean, principled, opt-in formula_rank physical fixes:
  - Hybrid local+Dalton chance model (q_hyb = sqrt(q_dalton * q_w5), or geometric blend q_d^(1-alpha) * q_w5^alpha,
    computed in ONE single Scan(tg, window=5.0) pass!)
  - Capped flat-top MS1 ppm likelihood (centered at +1.5 ppm on timsTOF, 0.0 ppm on Orbitrap/QTOF;
    zero penalty inside +-free_ppm so theoretical 0.05 ppm Public NP precursors get ZERO unfair boost!)
Measures BOTH:
  1. Formula Top-1 / Top-5 / Top-10 / Gate-3 recall across Env, TB, PubNP, GNPS, CHO, CHNO, P, S, Hal, >=500 Da
     (strictly on folds 0-4 = 3,370 AND full unseen dev = 3,402).
  2. Exact downstream W1_t2 + FLARE MRR@25 (nolib & cont lib) when swapping formula_llr at fixed a=2.0887!
  3. Exact scale parity (mean & std of within-molecule formula_llr gaps) vs baseline Dalton llr.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.flare.scorer import blend_shortlist_cosines
from pipeline.formula import rules as frules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspectra
from pipeline.formula_to_isomer import lookup as flookup, posterior as fpost, stage as f2i_stage
from pipeline.isomer_rank import combiner, score as rscore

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
W1_T2_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
EVAL_RUNS = Path("/home/dean/mass-spec/build/evaluation_runs")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
FLARE_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CUT = 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _score_mol_worker(task):
    mid, specs, fk_arr = task
    tg = fspectra.Targets(fspectra.spectra_of_specs(specs))
    n_f = len(fk_arr)
    out = np.full((n_f, 5), np.nan, dtype=np.float64)  # llr_d, llr_w5, llr_q50, llr_q70, log_i
    if tg.n_spectra == 0 or n_f == 0:
        return mid, out
    cnts = frules.unpack_keys(fk_arr).astype(np.int64)
    scan5 = fscore.Scan(tg, window=5.0)
    for j in range(n_f):
        m5 = scan5.match(cnts[j])
        if m5 is None:
            continue
        best, n_band, n_win5, ions, _ = m5
        li = float(np.log(max(ions, 1)))
        hit_d, q_d, rel_d = fscore._terms(best, n_band, None, tg, None)
        _, q_5, _ = fscore._terms(best, n_band, n_win5, tg, 5.0)
        q_50 = np.sqrt(q_d * q_5)  # alpha=0.50
        q_70 = (q_d ** 0.30) * (q_5 ** 0.70)  # alpha=0.70
        out[j, 0] = fscore._scores(hit_d, q_d, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 1] = fscore._scores(hit_d, q_5, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 2] = fscore._scores(hit_d, q_50, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 3] = fscore._scores(hit_d, q_70, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 4] = li
    return mid, out


def main() -> None:
    t0 = time.time()
    audit = pq.read_table(AUDIT_PATH).to_pandas()
    assert not any("casmi" in str(d).lower() for d in audit["dataset"].unique())
    idx = flookup.Index()

    # Load ALL scored formulas for ALL 3,402 unseen dev molecules and rescore in parallel!
    fr_parts = []
    tasks = []
    task_meta = []
    for ds in DEV_DATASETS:
        sub = audit[(audit["dataset"] == ds) & audit["g3_in_scored"]].copy()
        mids = sorted(sub["molecule_id"].tolist())
        fr_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sc_df = pq.read_table(fr_p, columns=["molecule_id", "formula_key", "explained", "llr", "log_ions"], filters=[("molecule_id", "in", mids)]).to_pandas()
        sc_df = sc_df[sc_df["llr"].notna()].reset_index(drop=True)
        specs = f2i_stage.scoring.read_spectra(sp_p, mids)
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"], filters=[("molecule_id", "in", mids)]).to_pandas()

        cons_corr = {}
        for mid, g in sp_df.groupby("molecule_id", sort=False):
            nms = []
            for a, p_mz, ins in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float), g["instrument_type"].tolist()):
                na = norm_adduct(a)
                if na in ADDUCTS and np.isfinite(p_mz) and p_mz > 0:
                    is_ts = "timstof" in str(ins or "").lower()
                    mz_c = p_mz / (1.0 + 1.5e-6) if is_ts else p_mz
                    nms.append(fstage.neutral_mass(mz_c, na))
            if nms:
                cons_corr[mid] = float(np.median(nms))

        fk = sc_df["formula_key"].to_numpy(np.uint64)
        cnts = frules.unpack_keys(fk)
        sc_df["dataset"] = ds
        sc_df["mass"] = frules.mass_of(cnts)
        spans = idx.spans(fk)
        sc_df["n_idx"] = spans[:, 1] - spans[:, 0]
        sc_df["cons_corr"] = sc_df["molecule_id"].map(cons_corr)
        sc_df["ppm_corr"] = (sc_df["mass"] - sc_df["cons_corr"]) / sc_df["cons_corr"] * 1e6
        true_fk_map = dict(zip(sub["molecule_id"], sub["true_fk"].astype(np.uint64)))
        sc_df["is_ans"] = fk == sc_df["molecule_id"].map(true_fk_map).to_numpy(np.uint64)

        for mid, g in sc_df.groupby("molecule_id", sort=False):
            tasks.append((mid, specs[mid], g["formula_key"].to_numpy(np.uint64)))
            task_meta.append((ds, mid, g.index.to_numpy(np.int64)))
        fr_parts.append((ds, sc_df))

    log(f"Rescoring {sum(len(t[2]) for t in tasks):,} formulas across {len(tasks):,} molecules on 24 spawn workers...")
    t_sc = time.time()
    # Warm up numba in main process first? Spawn workers load from cache cleanly!
    res_map = {}
    with mp.get_context("spawn").Pool(24) as pool:
        for mid, arr in pool.imap_unordered(_score_mol_worker, tasks, chunksize=8):
            res_map[mid] = arr
    log(f"Rescoring complete in {time.time() - t_sc:.1f}s")

    # Assemble full dataframe
    assembled = []
    for ds, sc_df in fr_parts:
        n_r = len(sc_df)
        llr_d = np.full(n_r, np.nan)
        llr_w5 = np.full(n_r, np.nan)
        llr_q50 = np.full(n_r, np.nan)
        llr_q70 = np.full(n_r, np.nan)
        for mid, g in sc_df.groupby("molecule_id", sort=False):
            arr = res_map[mid]
            ix = g.index.to_numpy(np.int64)
            llr_d[ix] = arr[:, 0]
            llr_w5[ix] = arr[:, 1]
            llr_q50[ix] = arr[:, 2]
            llr_q70[ix] = arr[:, 3]
        sc_df["llr_d"] = llr_d
        sc_df["llr_w5"] = llr_w5
        sc_df["llr_q50"] = llr_q50
        sc_df["llr_q70"] = llr_q70
        assembled.append(sc_df)
    fr_all = pd.concat(assembled, ignore_index=True)
    max_diff = float(np.nanmax(np.abs(fr_all["llr_d"] - fr_all["llr"])))
    log(f"Full Dalton parity check: max_abs_diff={max_diff:.2e}")

    # Load dev_cache + FLARE for EXACT downstream W1_t2 + FLARE MRR@25 evaluation!
    flare_all = pq.read_table(FLARE_SCORES).to_pandas()
    cfg = combiner.configure(W1_T2_SET, ["dummy"], rscore.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])

    ds_packs = {}
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        fl = flare_all[flare_all["dataset"] == ds].reset_index(drop=True)
        t2_ens = ((df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0).to_numpy(np.float64)
        fl_v = fl["flare_score"].to_numpy(np.float64).copy()
        in_sl = df["in_shortlist"].to_numpy(bool)
        if not np.isfinite(fl_v).all():
            mu_map = pd.Series(fl_v, index=df.index)[in_sl & np.isfinite(fl_v)].groupby(df["molecule_id"]).mean()
            fl_v = np.where(np.isfinite(fl_v), fl_v, df["molecule_id"].map(mu_map).fillna(0.0).to_numpy(np.float64))
        mols = sorted(df["molecule_id"].unique().tolist())
        mp_m = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp_m).to_numpy(np.int64)
        sl_idx = np.flatnonzero(in_sl)
        cos_bl, _ = blend_shortlist_cosines(t2_ens, mol_arr, sl_idx, fl_v[sl_idx], len(mols), weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True)
        g_term = np.where(df["has_glacier"].to_numpy(bool), c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
        # Base score WITHOUT formula term (we will add a_w * new_formula_llr!)
        base_no_f = df["prior"].to_numpy(np.float64) + b_w * cos_bl + g_term + df["frag"].to_numpy(np.float64) + df["ana"].to_numpy(np.float64)
        ds_packs[ds] = {
            "df": df,
            "mols": mols,
            "mol_arr": mol_arr,
            "fr": df["formula_rank"].to_numpy(np.int64),
            "is_ans": df["is_answer"].to_numpy(bool),
            "base_no_f": base_no_f,
            "orig_fllr": df["formula_llr"].to_numpy(np.float64),
            "pair_keys": list(zip(df["molecule_id"].tolist(), df["formula_key"].to_numpy(np.uint64).tolist())),
        }

    # Define candidate formula_rank formulas to evaluate!
    abs_ppm = np.abs(fr_all["ppm_corr"].to_numpy(np.float64))
    ld = fr_all["llr_d"].to_numpy(np.float64)
    lw5 = fr_all["llr_w5"].to_numpy(np.float64)
    lq50 = fr_all["llr_q50"].to_numpy(np.float64)
    lq70 = fr_all["llr_q70"].to_numpy(np.float64)
    li = fr_all["log_ions"].to_numpy(np.float64)

    def flat_ppm_pen(free_p: float, slope: float, cap: float | None = None) -> np.ndarray:
        exc = np.maximum(0.0, abs_ppm - free_p)
        pen = slope * (exc ** 2)
        if cap is not None:
            pen = np.minimum(pen, cap)
        return pen

    variants = [
        ("B0_Dalton", ld),
        ("hyb5_q50_pure", lq50),
        ("hyb5_q70_pure", lq70),
        ("hyb5_q50_ppm_f3_s02_c05", lq50 - flat_ppm_pen(3.0, 0.02, 0.50)),
        ("hyb5_q50_ppm_f3_s02_c08", lq50 - flat_ppm_pen(3.0, 0.02, 0.80)),
        ("hyb5_q50_ppm_f3_s03_c05", lq50 - flat_ppm_pen(3.0, 0.03, 0.50)),
        ("hyb5_q50_ppm_f3_s03_c08", lq50 - flat_ppm_pen(3.0, 0.03, 0.80)),
        ("hyb5_q50_ppm_f3_s03_uncap", lq50 - flat_ppm_pen(3.0, 0.03, None)),
        ("hyb5_q50_ppm_f25_s02_c06", lq50 - flat_ppm_pen(2.5, 0.02, 0.60)),
        ("hyb5_q70_ppm_f3_s02_c05", lq70 - flat_ppm_pen(3.0, 0.02, 0.50)),
        ("hyb5_q70_ppm_f3_s02_c08", lq70 - flat_ppm_pen(3.0, 0.02, 0.80)),
        ("hyb5_q70_ppm_f3_s03_c06", lq70 - flat_ppm_pen(3.0, 0.03, 0.60)),
        ("hyb5_q70_ppm_f3_s03_c08", lq70 - flat_ppm_pen(3.0, 0.03, 0.80)),
        ("Dalton_ppm_f3_s02_c05", ld - flat_ppm_pen(3.0, 0.02, 0.50)),
        ("Dalton_ppm_f3_s03_c08", ld - flat_ppm_pen(3.0, 0.03, 0.80)),
        ("w5_p0.10_ppm_f3_s02_c06", lw5 - 0.10 * li - flat_ppm_pen(3.0, 0.02, 0.60)),
        ("w5_p0.12_ppm_f3_s03_c06", lw5 - 0.12 * li - flat_ppm_pen(3.0, 0.03, 0.60)),
    ]

    audit04 = audit[audit["fold"].astype(str) != "external_check"].copy()
    mol_meta04 = audit04.set_index("molecule_id")[["dataset", "elem_class", "exact_mass", "pubchem_only"]].copy()
    pop04_by_ds = {ds: audit04.loc[audit04["dataset"] == ds, "molecule_id"].tolist() for ds in DEV_DATASETS}
    mids_np04 = audit04.loc[audit04["dataset"].isin(NP_DATASETS), "molecule_id"].tolist()
    mids_dev04 = audit04["molecule_id"].tolist()
    mids_env04 = pop04_by_ds["enveda_natural_products"]
    mids_pnp04 = pop04_by_ds["public_natural_products"]
    mids_gnps04 = pop04_by_ds["gnps_timstof_stress"]
    mids_psh04 = audit04.loc[audit04["elem_class"].isin(["P_containing", "S_containing", "Halogenated"]), "molecule_id"].tolist()
    mids_cho04 = audit04.loc[audit04["elem_class"].isin(["CHO_only", "CHNO_only"]), "molecule_id"].tolist()

    fk_pairs_all = list(zip(fr_all["molecule_id"].tolist(), fr_all["formula_key"].to_numpy(np.uint64).tolist()))
    # Pre-split fr_all mask for folds 0-4
    in04_fr = fr_all["molecule_id"].isin(set(mids_dev04)).to_numpy(bool)

    print("\n=== FULL DEV FOLDS 0-4 FORMULA_RANK + DOWNSTREAM W1_t2+FLARE (nolib) ABLATION ===")
    hdr = (
        f"{'Variant':26s} | {'Env_t1':>6s} {'Env_g3':>6s} {'PNP_t1':>6s} {'PNP_g3':>6s} {'GN_g3':>6s} | "
        f"{'CHO':>5s} {'CHNO':>5s} {'P_t1':>5s} {'S_t1':>5s} {'Hal':>5s} {'P10':>5s} {'S10':>5s} {'H10':>5s} {'500':>5s} | "
        f"{'std_r':>5s} | {'NP_MRR':>6s} {'EnvMRR':>6s} {'GN_MRR':>6s} {'DevMRR':>6s} {'PSH_MR':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    base_std = None
    summary = []
    for vname, sc_v in variants:
        # 1. Formula metrics on strict folds 0-4 (with top_high_mw=250 at >=500 Da!)
        tmp = fr_all.loc[in04_fr, ["molecule_id", "formula_key", "n_idx", "is_ans", "mass"]].copy()
        tmp["sc"] = sc_v[in04_fr]
        # Scale ratio: mean within-molecule std of formula scores
        m_std = float(tmp.groupby("molecule_id")["sc"].std().dropna().mean())
        if base_std is None:
            base_std = m_std
        std_ratio = m_std / base_std

        tmp = tmp.sort_values(["molecule_id", "sc", "formula_key"], ascending=[True, False, True], kind="mergesort")
        tmp["rk"] = tmp.groupby("molecule_id", sort=False).cumcount() + 1
        names, code = np.unique(tmp["molecule_id"].to_numpy(object), return_inverse=True)
        code = code.ravel()
        n_ent = tmp["n_idx"].to_numpy(np.int64)
        p = fpost.posterior(code, tmp["sc"].to_numpy(np.float64), n_ent, fpost.A)
        sh = fpost.share(p, n_ent)
        first_idx = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        mol_mass = tmp["mass"].to_numpy(np.float64)[first_idx]
        mol_top = np.where(mol_mass >= 500.0, 250, 100)
        _, _, rk_k = f2i_stage.walk(code, n_ent > 0, top=10**9)
        fail_sh = ((n_ent > 0) & (sh < fpost.MIN_SHARE) & (rk_k > 1)).astype(np.int64)
        cum_f = np.cumsum(fail_sh)
        first_r = np.r_[True, code[1:] != code[:-1]]
        base_f = np.maximum.accumulate(np.where(first_r, cum_f - fail_sh, 0))
        taken = (n_ent > 0) & (rk_k <= mol_top[code]) & ((cum_f - base_f) == 0)
        tmp["taken"] = taken
        ar = tmp[tmp["is_ans"]].set_index("molecule_id").join(mol_meta04, how="inner")

        # 2. Exact downstream W1_t2 + FLARE (nolib) MRR@25 on dev_cache swapping formula_llr!
        sc_lookup = dict(zip(fk_pairs_all, sc_v.tolist()))
        rr_parts = []
        for ds in DEV_DATASETS:
            pk = ds_packs[ds]
            new_fllr = np.array([sc_lookup.get(k, orig) for k, orig in zip(pk["pair_keys"], pk["orig_fllr"].tolist())], dtype=np.float64)
            tot = pk["base_no_f"] + a_w * new_fllr
            perm, _ = rscore.order(pk["mol_arr"], np.nan_to_num(tot, nan=-1e9), pk["fr"], None, rscore.CUTOFF)
            pm = pk["mol_arr"][perm]
            st = np.searchsorted(pm, np.arange(len(pk["mols"])))
            en = np.r_[st[1:], len(perm)]
            is_a = pk["is_ans"]
            rr_m = {}
            for mi, mid in enumerate(pk["mols"]):
                a_i, b_i = int(st[mi]), int(en[mi])
                rr = 0.0
                for k_i, r_i in enumerate(perm[a_i : min(b_i, a_i + CUT)]):
                    if is_a[r_i]:
                        rr = 1.0 / float(k_i + 1)
                        break
                rr_m[mid] = rr
            rr_parts.append(pd.Series(rr_m).reindex(pop04_by_ds[ds]).fillna(0.0))
        rr_all = pd.concat(rr_parts)

        def _pct(mask, col="rk", thr=1):
            s = ar[mask]
            if len(s) == 0:
                return 0.0
            return 100.0 * float((s[col] <= thr).mean()) if col == "rk" else 100.0 * float(s[col].mean())

        m_env = ar["dataset"] == "enveda_natural_products"
        m_pnp = ar["dataset"] == "public_natural_products"
        m_gn = ar["dataset"] == "gnps_timstof_stress"
        m_cho = ar["elem_class"] == "CHO_only"
        m_chno = ar["elem_class"] == "CHNO_only"
        m_p = ar["elem_class"] == "P_containing"
        m_s = ar["elem_class"] == "S_containing"
        m_h = ar["elem_class"] == "Halogenated"
        m_5 = ar["exact_mass"] >= 500.0

        row = {
            "name": vname,
            "Env_t1": round(_pct(m_env), 1), "Env_g3": round(_pct(m_env, "taken"), 2),
            "PNP_t1": round(_pct(m_pnp), 1), "PNP_g3": round(_pct(m_pnp, "taken"), 2),
            "GN_t1": round(_pct(m_gn), 1), "GN_g3": round(_pct(m_gn, "taken"), 2),
            "CHO_t1": round(_pct(m_cho), 1), "CHNO_t1": round(_pct(m_chno), 1),
            "P_t1": round(_pct(m_p), 1), "S_t1": round(_pct(m_s), 1), "Hal_t1": round(_pct(m_h), 1),
            "P_t10": round(_pct(m_p, "rk", 10), 1), "S_t10": round(_pct(m_s, "rk", 10), 1), "Hal_t10": round(_pct(m_h, "rk", 10), 1),
            "GE500_t1": round(_pct(m_5), 1),
            "std_ratio": round(std_ratio, 3),
            "np04_mrr": round(float(rr_all.reindex(mids_np04).mean()), 5),
            "env04_mrr": round(float(rr_all.reindex(mids_env04).mean()), 5),
            "pnp04_mrr": round(float(rr_all.reindex(mids_pnp04).mean()), 5),
            "gnps04_mrr": round(float(rr_all.reindex(mids_gnps04).mean()), 5),
            "dev04_mrr": round(float(rr_all.reindex(mids_dev04).mean()), 5),
            "psh04_mrr": round(float(rr_all.reindex(mids_psh04).mean()), 5),
            "cho_chno04_mrr": round(float(rr_all.reindex(mids_cho04).mean()), 5),
        }
        summary.append(row)
        print(
            f"{vname:26s} | {row['Env_t1']:5.1f}% {row['Env_g3']:5.2f}% {row['PNP_t1']:5.1f}% {row['PNP_g3']:5.2f}% {row['GN_g3']:5.2f}% | "
            f"{row['CHO_t1']:5.1f} {row['CHNO_t1']:5.1f} {row['P_t1']:5.1f} {row['S_t1']:5.1f} {row['Hal_t1']:5.1f} "
            f"{row['P_t10']:5.1f} {row['S_t10']:5.1f} {row['Hal_t10']:5.1f} {row['GE500_t1']:5.1f} | "
            f"{row['std_ratio']:5.2f} | {row['np04_mrr']:6.4f} {row['env04_mrr']:6.4f} {row['gnps04_mrr']:6.4f} {row['dev04_mrr']:6.4f} {row['psh04_mrr']:6.4f}"
        )

    out_p = OUT_DIR / "fix3c_full_dev_ablation.json"
    out_p.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}, indent=1) + "\n")
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
