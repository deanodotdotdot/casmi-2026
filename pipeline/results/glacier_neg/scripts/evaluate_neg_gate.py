"""Compute Negative Gate paired comparisons (candidate minus -2H+ shift baseline, and optional comparison vs direct [M-H]- or Stage 1)
with 2,000-draw cluster bootstrap 95% CIs, per-adduct & chemical-class strata, peak sparsity, and locked Gate verdicts.

Usage:
  .venv/bin/python -I pipeline/results/glacier_neg/scripts/evaluate_neg_gate.py \
      --gate build/glacier_neg/gate \
      --baseline build/glacier_neg/stage0/base_shift \
      --candidate build/glacier_neg/stage2/s2_neg_eval \
      --candidate-name "Stage 2 s2_neg" \
      --out-md pipeline/results/glacier_neg/neg_gate.md \
      --out-json build/glacier_neg/stage2/s2_neg_gate.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import neg_common as C  # noqa: E402

MOL_STRATA_SPECS = (
    ("all", lambda m: np.ones(len(m), dtype=bool)),
    ("tan_lt_0.50", lambda m: m["nearest_train_tanimoto"].to_numpy(dtype=np.float64) < 0.50),
    ("tan_lt_0.40", lambda m: m["nearest_train_tanimoto"].to_numpy(dtype=np.float64) < 0.40),
    ("cho_only", lambda m: m["cho_only"].fillna(False).to_numpy(dtype=bool)),
    ("glycoside", lambda m: m["is_glycoside"].fillna(False).to_numpy(dtype=bool)),
)
ADDUCT_STRATA_SPECS = (
    ("adduct_MH-", "[M-H]-"),
    ("adduct_FA-", "[M+CH2O2-H]-"),
    ("adduct_Cl-", "[M+Cl]-"),
    ("adduct_H2O-", "[M-H2O-H]-"),
)
STRATA_SPECS = MOL_STRATA_SPECS + tuple((name, lambda m, ad=ad: m["adduct"].astype(str).to_numpy() == ad) for name, ad in ADDUCT_STRATA_SPECS)


def _fmt_mean(s: dict) -> str:
    if s["n"] == 0 or not np.isfinite(s["mean"]):
        return "—"
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"


def _fmt_paired(s: dict) -> str:
    if s["n"] == 0 or not np.isfinite(s["diff"]):
        return "—"
    return f"{s['baseline']:.4f} -> {s['candidate']:.4f} ({s['diff']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}])"


def collision_energy_bin(energy: float, is_merged: bool = False) -> str:
    """Bucket a spectrum's collision energy into standardized Negative Gate reporting strata."""
    if bool(is_merged):
        return "merged"
    try:
        e = float(energy)
    except (TypeError, ValueError):
        return "unknown"
    if not np.isfinite(e):
        return "unknown"
    if e <= 20.0:
        return "<=20eV"
    if e <= 40.0:
        return "21-40eV"
    if e <= 60.0:
        return "41-60eV"
    return ">60eV"


def peak_count_bin(n_peaks: int) -> str:
    """Bucket measured fragment-region peak count into standardized Negative Gate reporting strata."""
    try:
        n = int(n_peaks)
    except (TypeError, ValueError):
        return "unknown"
    if n <= 0:
        return "0"
    if n <= 3:
        return "1-3"
    if n <= 10:
        return "4-10"
    if n <= 25:
        return "11-25"
    return ">25"


def _as_finite_seq(val) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        return []
    out: list[float] = []
    for x in val:
        try:
            fx = float(x)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fx):
            out.append(fx)
    return out


def enrich_spectra_strata_cols(spec_df: pd.DataFrame, spectra_meta_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach `instrument_stratum`, `energy_bin`, `peak_count_bin`, and `sim_exp_h` to a `scores_spectra` frame."""
    df = spec_df.copy()
    if len(df) == 0:
        for col in ("instrument_stratum", "energy_bin", "peak_count_bin"):
            if col not in df.columns:
                df[col] = pd.Series(dtype=object)
        if "sim_exp_h" not in df.columns:
            df["sim_exp_h"] = pd.Series(dtype=np.float64)
        return df

    if spectra_meta_df is not None and len(spectra_meta_df) > 0 and "spectrum_id" in df.columns:
        meta_cols = [c for c in ("spectrum_id", "instrument_class", "energies", "is_merged", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities") if c in spectra_meta_df.columns]
        meta = spectra_meta_df[meta_cols].drop_duplicates("spectrum_id").set_index("spectrum_id")
        if "instrument_raw" not in df.columns and "instrument_class" in meta.columns:
            df["instrument_raw"] = df["spectrum_id"].map(meta["instrument_class"])
        if "collision_energy" not in df.columns and "energies" in meta.columns:
            ce_map = {}
            for sid, ev in meta["energies"].items():
                seq = _as_finite_seq(ev)
                ce_map[sid] = float(np.mean(seq)) if seq else float("nan")
            df["collision_energy"] = df["spectrum_id"].map(ce_map)
        if "is_merged_energy" not in df.columns:
            if "is_merged" in meta.columns:
                df["is_merged_energy"] = df["spectrum_id"].map(meta["is_merged"]).fillna(False).astype(bool)
            elif "energies" in meta.columns:
                merged_map = {sid: (len(_as_finite_seq(ev)) > 1) for sid, ev in meta["energies"].items()}
                df["is_merged_energy"] = df["spectrum_id"].map(merged_map).fillna(False).astype(bool)
        if "measured_n_peaks_term" not in df.columns and {"ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"} <= set(meta.columns):
            npk_map = {}
            for sid, r in meta.iterrows():
                mzs_v, its_v = r["ms2_mzs"], r["ms2_normalized_intensities"]
                if isinstance(mzs_v, (list, tuple, np.ndarray)) and isinstance(its_v, (list, tuple, np.ndarray)):
                    tv = C.neg_term_peaks(mzs_v, its_v, float(r["precursor_mz"]), str(r["adduct"]))
                    npk_map[sid] = int(len(tv[1])) if tv is not None else 0
                else:
                    npk_map[sid] = 0
            df["measured_n_peaks_term"] = df["spectrum_id"].map(npk_map).fillna(0).astype(int)

    if "instrument_raw" in df.columns:
        fallback_inst = df["instrument_used"] if "instrument_used" in df.columns else pd.Series("unknown", index=df.index)
        df["instrument_stratum"] = df["instrument_raw"].fillna(fallback_inst).fillna("unknown").astype(str)
    elif "instrument_used" in df.columns:
        df["instrument_stratum"] = df["instrument_used"].fillna("unknown").astype(str)
    else:
        df["instrument_stratum"] = "unknown"

    if "collision_energy" in df.columns:
        is_m = df["is_merged_energy"].fillna(False).to_numpy(dtype=bool) if "is_merged_energy" in df.columns else np.zeros(len(df), dtype=bool)
        df["energy_bin"] = [collision_energy_bin(e, m) for e, m in zip(df["collision_energy"].to_numpy(), is_m)]
    else:
        df["energy_bin"] = "unknown"

    if "measured_n_peaks_term" in df.columns:
        df["peak_count_bin"] = [peak_count_bin(n) for n in df["measured_n_peaks_term"].to_numpy()]
    else:
        df["peak_count_bin"] = "unknown"

    if "sim_exp_h" not in df.columns:
        df["sim_exp_h"] = float("nan")
    return df


def aggregate_spectra_to_molecules(spec_df: pd.DataFrame) -> pd.DataFrame:
    if len(spec_df) == 0:
        return pd.DataFrame(columns=["gate_mol_id", "group", "eval_setting", "cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "cov_fwd_full", "cov_rev_full", "sim_exp_h", "adduct"])
    num_cols = ["cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "cov_fwd_full", "cov_rev_full"]
    if "sim_exp_h" in spec_df.columns:
        num_cols = [*num_cols, "sim_exp_h"]
    per_set = spec_df.groupby(["gate_mol_id", "group", "eval_setting"], as_index=False).agg(
        **{c: (c, "mean") for c in num_cols},
        adduct=("adduct", "first"),
    )
    ga_single = spec_df[(spec_df["group"] == "neg_group_a") & (spec_df["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))]
    if len(ga_single):
        pooled = ga_single.groupby(["gate_mol_id", "group"], as_index=False).agg(
            **{c: (c, "mean") for c in num_cols},
            adduct=("adduct", "first"),
        )
        pooled["eval_setting"] = "own_single_pooled"
        per_set = pd.concat([per_set, pooled], ignore_index=True)
    return per_set


def pool_group_a_separation(mol_sep_df: pd.DataFrame) -> pd.DataFrame:
    if len(mol_sep_df) == 0 or not {"gate_mol_id", "group", "eval_setting", "rival_set"} <= set(mol_sep_df.columns):
        return mol_sep_df
    ga_s = mol_sep_df[(mol_sep_df["group"] == "neg_group_a") & (mol_sep_df["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))]
    if len(ga_s) == 0:
        return mol_sep_df
    num_cols = [c for c in mol_sep_df.columns if c not in ("gate_mol_id", "group", "adduct", "eval_setting", "rival_set")]
    pooled = ga_s.groupby(["gate_mol_id", "group", "rival_set"], as_index=False).agg(
        **{c: (c, "mean") for c in num_cols},
        adduct=("adduct", "first"),
    )
    pooled["eval_setting"] = "own_single_pooled"
    return pd.concat([mol_sep_df, pooled], ignore_index=True)


def aggregate_spectra_by_adduct(spec_df: pd.DataFrame) -> pd.DataFrame:
    """Group spectra by (gate_mol_id, group, eval_setting, adduct) so multi-adduct molecules contribute accurately to every adduct stratum."""
    if len(spec_df) == 0:
        return pd.DataFrame(columns=["gate_mol_id", "group", "eval_setting", "adduct", "cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "cov_fwd_full", "cov_rev_full", "sim_exp_h"])
    num_cols = ["cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "cov_fwd_full", "cov_rev_full"]
    if "sim_exp_h" in spec_df.columns:
        num_cols = [*num_cols, "sim_exp_h"]
    per_set = spec_df.groupby(["gate_mol_id", "group", "eval_setting", "adduct"], as_index=False).agg(
        **{c: (c, "mean") for c in num_cols},
    )
    ga_single = spec_df[(spec_df["group"] == "neg_group_a") & (spec_df["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))]
    if len(ga_single):
        pooled = ga_single.groupby(["gate_mol_id", "group", "adduct"], as_index=False).agg(
            **{c: (c, "mean") for c in num_cols},
        )
        pooled["eval_setting"] = "own_single_pooled"
        per_set = pd.concat([per_set, pooled], ignore_index=True)
    return per_set


def _build_mol_dom_strata(spec_enr: pd.DataFrame) -> pd.DataFrame:
    """Compute dominant `(instrument_stratum, energy_bin, peak_count_bin)` per `(gate_mol_id, group, eval_setting)` incl. `own_single_pooled`."""
    cols = ["gate_mol_id", "group", "eval_setting", "instrument_stratum", "energy_bin", "peak_count_bin"]
    if len(spec_enr) == 0:
        return pd.DataFrame(columns=cols)
    mol_dom = spec_enr.groupby(["gate_mol_id", "group", "eval_setting"], as_index=False).agg(
        instrument_stratum=("instrument_stratum", "first"),
        energy_bin=("energy_bin", "first"),
        peak_count_bin=("peak_count_bin", "first"),
    )
    ga_single = spec_enr[
        (spec_enr["group"] == "neg_group_a")
        & (spec_enr["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))
    ]
    if len(ga_single) > 0:
        pooled = ga_single.groupby(["gate_mol_id", "group"], as_index=False).agg(
            instrument_stratum=("instrument_stratum", "first"),
            energy_bin=("energy_bin", lambda s: s.iloc[0] if s.nunique() == 1 else "pooled"),
            peak_count_bin=("peak_count_bin", "first"),
        )
        pooled["eval_setting"] = "own_single_pooled"
        mol_dom = pd.concat([mol_dom[cols], pooled[cols]], ignore_index=True)
    return mol_dom[cols]


def _summarize_stratified_single_table(
    spec_enr: pd.DataFrame,
    mols_df: pd.DataFrame,
    mol_sep_df: pd.DataFrame,
) -> dict:
    """Compute stratified single-run closeness (`exp(H)`) & separation (`rival_std`) by `(adduct, instrument, energy_bin, peak_count_bin)`."""
    empty_res = {
        "by_adduct_instrument_energy_peaks": {},
        "by_adduct_instrument": {},
        "by_energy_bin": {},
        "by_peak_count_bin": {},
        "separation_by_adduct_instrument_energy_peaks": {},
    }
    if len(spec_enr) == 0:
        return empty_res
    meta = mols_df[["gate_mol_id", "molecule_key"]].drop_duplicates("gate_mol_id")
    df = spec_enr.merge(meta, on="gate_mol_id", how="left")
    df["molecule_key"] = df["molecule_key"].fillna(df["gate_mol_id"]).astype(str)
    strat_cols = ["adduct", "instrument_stratum", "energy_bin", "peak_count_bin"]

    def _agg_slice(frame: pd.DataFrame, group_cols: list[str]) -> dict:
        res: dict = {}
        for keys, g in frame.groupby(["group", "eval_setting", *group_cols], sort=True):
            grp, setting = keys[0], keys[1]
            slabel = "|".join(str(k) for k in keys[2:])
            mkey = f"{grp}::{setting}"
            # Aggregate spectra to molecule level inside each stratum before bootstrapping across molecules
            mg = g.groupby("gate_mol_id", as_index=False).agg(
                molecule_key=("molecule_key", "first"),
                cos_term=("cos_term", "mean"),
                cos_full=("cos_full", "mean"),
                cov_fwd_term=("cov_fwd_term", "mean"),
                cov_rev_term=("cov_rev_term", "mean"),
                sim_exp_h=("sim_exp_h", "mean"),
            )
            cl = mg["molecule_key"].to_numpy()
            res.setdefault(mkey, {})[slabel] = {
                "n": int(len(mg)),
                "n_spectra": int(len(g)),
                "cos_term": C.single_summary(mg["cos_term"].to_numpy(), cl),
                "cos_full": C.single_summary(mg["cos_full"].to_numpy(), cl),
                "cov_fwd_term": C.single_summary(mg["cov_fwd_term"].to_numpy(), cl),
                "cov_rev_term": C.single_summary(mg["cov_rev_term"].to_numpy(), cl),
                "exp_h": C.single_summary(mg["sim_exp_h"].to_numpy(), cl),
            }
        return res

    sep_strat: dict = {}
    if len(mol_sep_df) > 0 and {"gate_mol_id", "group", "eval_setting", "rival_set"} <= set(mol_sep_df.columns):
        mol_dom = _build_mol_dom_strata(df)
        ms = mol_sep_df.merge(mol_dom, on=["gate_mol_id", "group", "eval_setting"], how="left").merge(
            meta, on="gate_mol_id", how="left"
        )
        ms["molecule_key"] = ms["molecule_key"].fillna(ms["gate_mol_id"]).astype(str)
        for col in strat_cols:
            if col not in ms.columns:
                ms[col] = "unknown"
            else:
                ms[col] = ms[col].fillna("unknown").astype(str)
        for keys, g in ms.groupby(["group", "eval_setting", "rival_set", *strat_cols], sort=True):
            grp, setting, rset = keys[0], keys[1], keys[2]
            slabel = "|".join(str(k) for k in keys[3:])
            mkey = f"{grp}::{setting}::{rset}"
            cl = g["molecule_key"].to_numpy()
            entry = {
                "n": int(len(g)),
                "win_rate_term": C.single_summary(g["win_rate_term"].to_numpy(), cl),
                "mrr25_term": C.single_summary(g["mrr25_term"].to_numpy(), cl),
            }
            if "rival_std_term" in g.columns:
                entry["rival_std_term"] = C.single_summary(g["rival_std_term"].to_numpy(), cl)
            if "sim_exp_h" in g.columns:
                entry["exp_h"] = C.single_summary(g["sim_exp_h"].to_numpy(), cl)
            sep_strat.setdefault(mkey, {})[slabel] = entry

    return {
        "by_adduct_instrument_energy_peaks": _agg_slice(df, strat_cols),
        "by_adduct_instrument": _agg_slice(df, ["adduct", "instrument_stratum"]),
        "by_energy_bin": _agg_slice(df, ["energy_bin"]),
        "by_peak_count_bin": _agg_slice(df, ["peak_count_bin"]),
        "separation_by_adduct_instrument_energy_peaks": sep_strat,
    }


def _summarize_stratified_paired_table(
    b_enr: pd.DataFrame,
    c_enr: pd.DataFrame,
    mols_df: pd.DataFrame,
    b_sep: pd.DataFrame,
    c_sep: pd.DataFrame,
) -> dict:
    """Compute paired stratified closeness (`exp(H)`) & separation (`rival_std`) by `(adduct, instrument, energy_bin, peak_count_bin)`."""
    empty_res = {
        "by_adduct_instrument_energy_peaks": {},
        "by_adduct_instrument": {},
        "by_energy_bin": {},
        "by_peak_count_bin": {},
        "separation_by_adduct_instrument_energy_peaks": {},
    }
    if len(b_enr) == 0 or len(c_enr) == 0:
        return empty_res
    meta = mols_df[["gate_mol_id", "molecule_key"]].drop_duplicates("gate_mol_id")
    join_keys = ["gate_mol_id", "group", "spectrum_id", "adduct", "eval_setting"]
    b_sub = b_enr[[*join_keys, "instrument_stratum", "energy_bin", "peak_count_bin", "cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "sim_exp_h"]]
    c_sub = c_enr[[*join_keys, "instrument_stratum", "energy_bin", "peak_count_bin", "cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "sim_exp_h"]]
    m = b_sub.merge(c_sub, on=join_keys, suffixes=("_b", "_c")).merge(meta, on="gate_mol_id", how="left")
    if len(m) == 0:
        return empty_res
    m["molecule_key"] = m["molecule_key"].fillna(m["gate_mol_id"]).astype(str)
    # Coalesce metadata so pairing a legacy baseline (e.g. base_shift missing instrument_raw/energy/peaks)
    # against a new candidate preserves the candidate's true measured-spectrum strata.
    b_has_raw_inst = "instrument_raw" in b_enr.columns
    c_has_raw_inst = "instrument_raw" in c_enr.columns
    if not b_has_raw_inst and c_has_raw_inst:
        m["instrument_stratum"] = np.where(m["instrument_stratum_c"] != "unknown", m["instrument_stratum_c"], m["instrument_stratum_b"])
    else:
        m["instrument_stratum"] = np.where(m["instrument_stratum_b"] != "unknown", m["instrument_stratum_b"], m["instrument_stratum_c"])
    m["energy_bin"] = np.where(m["energy_bin_b"] != "unknown", m["energy_bin_b"], m["energy_bin_c"])
    m["peak_count_bin"] = np.where(m["peak_count_bin_b"] != "unknown", m["peak_count_bin_b"], m["peak_count_bin_c"])
    strat_cols = ["adduct", "instrument_stratum", "energy_bin", "peak_count_bin"]

    def _agg_paired_slice(frame: pd.DataFrame, group_cols: list[str]) -> dict:
        res: dict = {}
        for keys, g in frame.groupby(["group", "eval_setting", *group_cols], sort=True):
            grp, setting = keys[0], keys[1]
            slabel = "|".join(str(k) for k in keys[2:])
            mkey = f"{grp}::{setting}"
            mg = g.groupby("gate_mol_id", as_index=False).agg(
                molecule_key=("molecule_key", "first"),
                cos_term_b=("cos_term_b", "mean"),
                cos_term_c=("cos_term_c", "mean"),
                cos_full_b=("cos_full_b", "mean"),
                cos_full_c=("cos_full_c", "mean"),
                cov_fwd_term_b=("cov_fwd_term_b", "mean"),
                cov_fwd_term_c=("cov_fwd_term_c", "mean"),
                cov_rev_term_b=("cov_rev_term_b", "mean"),
                cov_rev_term_c=("cov_rev_term_c", "mean"),
                sim_exp_h_b=("sim_exp_h_b", "mean"),
                sim_exp_h_c=("sim_exp_h_c", "mean"),
            )
            cl = mg["molecule_key"].to_numpy()
            res.setdefault(mkey, {})[slabel] = {
                "n": int(len(mg)),
                "n_spectra": int(len(g)),
                "cos_term": C.paired_summary(mg["cos_term_b"], mg["cos_term_c"], cl),
                "cos_full": C.paired_summary(mg["cos_full_b"], mg["cos_full_c"], cl),
                "cov_fwd_term": C.paired_summary(mg["cov_fwd_term_b"], mg["cov_fwd_term_c"], cl),
                "cov_rev_term": C.paired_summary(mg["cov_rev_term_b"], mg["cov_rev_term_c"], cl),
                "exp_h": C.paired_summary(mg["sim_exp_h_b"], mg["sim_exp_h_c"], cl),
            }
        return res

    sep_strat: dict = {}
    sep_req = {"gate_mol_id", "group", "eval_setting", "rival_set"}
    if len(b_sep) > 0 and len(c_sep) > 0 and sep_req <= set(b_sep.columns) and sep_req <= set(c_sep.columns):
        mol_dom = _build_mol_dom_strata(m)
        ms = (
            b_sep.merge(c_sep, on=["gate_mol_id", "group", "eval_setting", "rival_set"], suffixes=("_b", "_c"))
            .merge(mol_dom, on=["gate_mol_id", "group", "eval_setting"], how="left")
            .merge(meta, on="gate_mol_id", how="left")
        )
        if len(ms) > 0:
            ms["adduct"] = ms["adduct_b"] if "adduct_b" in ms.columns else "unknown"
            ms["molecule_key"] = ms["molecule_key"].fillna(ms["gate_mol_id"]).astype(str)
            for col in strat_cols:
                ms[col] = ms[col].fillna("unknown").astype(str)
            for keys, g in ms.groupby(["group", "eval_setting", "rival_set", *strat_cols], sort=True):
                grp, setting, rset = keys[0], keys[1], keys[2]
                slabel = "|".join(str(k) for k in keys[3:])
                mkey = f"{grp}::{setting}::{rset}"
                cl = g["molecule_key"].to_numpy()
                entry = {
                    "n": int(len(g)),
                    "win_rate_term": C.paired_summary(g["win_rate_term_b"], g["win_rate_term_c"], cl),
                    "mrr25_term": C.paired_summary(g["mrr25_term_b"], g["mrr25_term_c"], cl),
                }
                if "rival_std_term_b" in g.columns and "rival_std_term_c" in g.columns:
                    entry["rival_std_term"] = C.paired_summary(g["rival_std_term_b"], g["rival_std_term_c"], cl)
                if "sim_exp_h_b" in g.columns and "sim_exp_h_c" in g.columns:
                    entry["exp_h"] = C.paired_summary(g["sim_exp_h_b"], g["sim_exp_h_c"], cl)
                sep_strat.setdefault(mkey, {})[slabel] = entry

    return {
        "by_adduct_instrument_energy_peaks": _agg_paired_slice(m, strat_cols),
        "by_adduct_instrument": _agg_paired_slice(m, ["adduct", "instrument_stratum"]),
        "by_energy_bin": _agg_paired_slice(m, ["energy_bin"]),
        "by_peak_count_bin": _agg_paired_slice(m, ["peak_count_bin"]),
        "separation_by_adduct_instrument_energy_peaks": sep_strat,
    }


def _single_adduct_mol_keys(spec_df: pd.DataFrame) -> set[tuple[str, str, str]]:
    """(gate_mol_id, group, eval_setting) triples with exactly one distinct negative adduct."""
    if len(spec_df) == 0:
        return set()
    n_ad = spec_df.groupby(["gate_mol_id", "group", "eval_setting"])["adduct"].nunique()
    single = {(str(gid), str(grp), str(st)) for gid, grp, st in n_ad[n_ad == 1].index.tolist()}
    ga_single = spec_df[(spec_df["group"] == "neg_group_a") & (spec_df["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))]
    if len(ga_single):
        n_ga = ga_single.groupby(["gate_mol_id", "group"])["adduct"].nunique()
        for gid, grp in n_ga[n_ga == 1].index.tolist():
            single.add((str(gid), str(grp), "own_single_pooled"))
    return single


def evaluate_single(mols_df: pd.DataFrame, run_dir: Path, spectra_meta_df: pd.DataFrame | None = None) -> dict:
    spec_raw = pd.read_parquet(run_dir / "scores_spectra.parquet")
    spec_df = enrich_spectra_strata_cols(spec_raw, spectra_meta_df=spectra_meta_df)
    mol_sep_df = pool_group_a_separation(pd.read_parquet(run_dir / "scores_molecules.parquet"))
    mol_spec_df = aggregate_spectra_to_molecules(spec_df)
    mol_spec_ad_df = aggregate_spectra_by_adduct(spec_df)
    single_ad_keys = _single_adduct_mol_keys(spec_df)
    meta_cols = ["gate_mol_id", "molecule_key", "nearest_train_tanimoto", "cho_only", "is_glycoside"]
    m_spec = mol_spec_df.merge(mols_df[meta_cols], on="gate_mol_id", how="left")
    if len(m_spec) > 0:
        m_spec["molecule_key"] = m_spec["molecule_key"].fillna(m_spec["gate_mol_id"]).astype(str)
    m_spec_ad = mol_spec_ad_df.merge(mols_df[meta_cols], on="gate_mol_id", how="left")
    if len(m_spec_ad) > 0:
        m_spec_ad["molecule_key"] = m_spec_ad["molecule_key"].fillna(m_spec_ad["gate_mol_id"]).astype(str)
    has_sep = len(mol_sep_df) > 0 and {"gate_mol_id", "group", "eval_setting", "rival_set"} <= set(mol_sep_df.columns)
    m_sep = mol_sep_df.merge(mols_df[meta_cols], on="gate_mol_id", how="left") if has_sep else pd.DataFrame()
    if len(m_sep) > 0:
        m_sep["molecule_key"] = m_sep["molecule_key"].fillna(m_sep["gate_mol_id"]).astype(str)

    out = {"closeness": {}, "separation": {}}
    for (grp, setting), g in m_spec.groupby(["group", "eval_setting"]):
        key = f"{grp}::{setting}"
        out["closeness"][key] = {}
        for sname, sfn in MOL_STRATA_SPECS:
            sub = g[sfn(g)]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["closeness"][key][sname] = {
                "n": int(len(sub)),
                "cos_term": C.single_summary(sub["cos_term"].to_numpy(), cl),
                "cos_full": C.single_summary(sub["cos_full"].to_numpy(), cl),
                "cov_fwd_term": C.single_summary(sub["cov_fwd_term"].to_numpy(), cl),
                "cov_rev_term": C.single_summary(sub["cov_rev_term"].to_numpy(), cl),
                "exp_h": C.single_summary(sub["sim_exp_h"].to_numpy(), cl),
            }
    for (grp, setting), g in m_spec_ad.groupby(["group", "eval_setting"]):
        key = f"{grp}::{setting}"
        out["closeness"].setdefault(key, {})
        for sname, ad in ADDUCT_STRATA_SPECS:
            sub = g[g["adduct"].astype(str) == ad]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["closeness"][key][sname] = {
                "n": int(len(sub)),
                "cos_term": C.single_summary(sub["cos_term"].to_numpy(), cl),
                "cos_full": C.single_summary(sub["cos_full"].to_numpy(), cl),
                "cov_fwd_term": C.single_summary(sub["cov_fwd_term"].to_numpy(), cl),
                "cov_rev_term": C.single_summary(sub["cov_rev_term"].to_numpy(), cl),
                "exp_h": C.single_summary(sub["sim_exp_h"].to_numpy(), cl),
            }
    if len(m_sep) > 0:
        for (grp, setting, rset), g in m_sep.groupby(["group", "eval_setting", "rival_set"]):
            key = f"{grp}::{setting}::{rset}"
            out["separation"][key] = {}
            for sname, sfn in MOL_STRATA_SPECS:
                sub = g[sfn(g)]
                if len(sub) == 0:
                    continue
                cl = sub["molecule_key"].to_numpy()
                entry = {
                    "n": int(len(sub)),
                    "win_rate_term": C.single_summary(sub["win_rate_term"].to_numpy(), cl),
                    "mrr25_term": C.single_summary(sub["mrr25_term"].to_numpy(), cl),
                    "win_rate_full": C.single_summary(sub["win_rate_full"].to_numpy(), cl),
                    "mrr25_full": C.single_summary(sub["mrr25_full"].to_numpy(), cl),
                }
                if "rival_std_term" in sub.columns:
                    entry["rival_std_term"] = C.single_summary(sub["rival_std_term"].to_numpy(), cl)
                if "rival_std_full" in sub.columns:
                    entry["rival_std_full"] = C.single_summary(sub["rival_std_full"].to_numpy(), cl)
                out["separation"][key][sname] = entry
            # Restrict per-adduct separation rows to single-adduct molecules so mixed-adduct averages do not leak across adducts
            g_single = g[[(str(gid), str(grp), str(setting)) in single_ad_keys for gid in g["gate_mol_id"]]]
            for sname, ad in ADDUCT_STRATA_SPECS:
                sub = g_single[g_single["adduct"].astype(str) == ad]
                if len(sub) == 0:
                    continue
                cl = sub["molecule_key"].to_numpy()
                entry = {
                    "n": int(len(sub)),
                    "win_rate_term": C.single_summary(sub["win_rate_term"].to_numpy(), cl),
                    "mrr25_term": C.single_summary(sub["mrr25_term"].to_numpy(), cl),
                    "win_rate_full": C.single_summary(sub["win_rate_full"].to_numpy(), cl),
                    "mrr25_full": C.single_summary(sub["mrr25_full"].to_numpy(), cl),
                }
                if "rival_std_term" in sub.columns:
                    entry["rival_std_term"] = C.single_summary(sub["rival_std_term"].to_numpy(), cl)
                if "rival_std_full" in sub.columns:
                    entry["rival_std_full"] = C.single_summary(sub["rival_std_full"].to_numpy(), cl)
                out["separation"][key][sname] = entry
    out["stratified"] = _summarize_stratified_single_table(spec_df, mols_df, mol_sep_df)
    return out


def evaluate_paired(mols_df: pd.DataFrame, base_dir: Path, cand_dir: Path, spectra_meta_df: pd.DataFrame | None = None) -> dict:
    b_raw = enrich_spectra_strata_cols(pd.read_parquet(base_dir / "scores_spectra.parquet"), spectra_meta_df=spectra_meta_df)
    c_raw = enrich_spectra_strata_cols(pd.read_parquet(cand_dir / "scores_spectra.parquet"), spectra_meta_df=spectra_meta_df)
    b_spec = aggregate_spectra_to_molecules(b_raw)
    c_spec = aggregate_spectra_to_molecules(c_raw)
    b_spec_ad = aggregate_spectra_by_adduct(b_raw)
    c_spec_ad = aggregate_spectra_by_adduct(c_raw)
    single_ad_keys = _single_adduct_mol_keys(b_raw)
    b_sep = pool_group_a_separation(pd.read_parquet(base_dir / "scores_molecules.parquet"))
    c_sep = pool_group_a_separation(pd.read_parquet(cand_dir / "scores_molecules.parquet"))

    meta_cols = ["gate_mol_id", "molecule_key", "nearest_train_tanimoto", "cho_only", "is_glycoside"]
    m_spec = b_spec.merge(c_spec, on=["gate_mol_id", "group", "eval_setting"], suffixes=("_b", "_c")).merge(
        mols_df[meta_cols], on="gate_mol_id", how="left"
    )
    if len(m_spec) > 0:
        m_spec["molecule_key"] = m_spec["molecule_key"].fillna(m_spec["gate_mol_id"]).astype(str)
    m_spec_ad = b_spec_ad.merge(c_spec_ad, on=["gate_mol_id", "group", "eval_setting", "adduct"], suffixes=("_b", "_c")).merge(
        mols_df[meta_cols], on="gate_mol_id", how="left"
    )
    if len(m_spec_ad) > 0:
        m_spec_ad["molecule_key"] = m_spec_ad["molecule_key"].fillna(m_spec_ad["gate_mol_id"]).astype(str)
    sep_req = {"gate_mol_id", "group", "eval_setting", "rival_set"}
    has_sep = len(b_sep) > 0 and len(c_sep) > 0 and sep_req <= set(b_sep.columns) and sep_req <= set(c_sep.columns)
    if has_sep:
        m_sep = b_sep.merge(c_sep, on=["gate_mol_id", "group", "eval_setting", "rival_set"], suffixes=("_b", "_c")).merge(
            mols_df[meta_cols], on="gate_mol_id", how="left"
        )
        if len(m_sep) > 0:
            m_sep["adduct"] = m_sep["adduct_b"]
            m_sep["molecule_key"] = m_sep["molecule_key"].fillna(m_sep["gate_mol_id"]).astype(str)
    else:
        m_sep = pd.DataFrame()

    out = {"closeness": {}, "separation": {}}
    for (grp, setting), g in m_spec.groupby(["group", "eval_setting"]):
        key = f"{grp}::{setting}"
        out["closeness"][key] = {}
        for sname, sfn in MOL_STRATA_SPECS:
            sub = g[sfn(g)]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["closeness"][key][sname] = {
                "n": int(len(sub)),
                "cos_term": C.paired_summary(sub["cos_term_b"], sub["cos_term_c"], cl),
                "cos_full": C.paired_summary(sub["cos_full_b"], sub["cos_full_c"], cl),
                "cov_fwd_term": C.paired_summary(sub["cov_fwd_term_b"], sub["cov_fwd_term_c"], cl),
                "cov_rev_term": C.paired_summary(sub["cov_rev_term_b"], sub["cov_rev_term_c"], cl),
                "exp_h": C.paired_summary(sub["sim_exp_h_b"], sub["sim_exp_h_c"], cl),
            }
    for (grp, setting), g in m_spec_ad.groupby(["group", "eval_setting"]):
        key = f"{grp}::{setting}"
        out["closeness"].setdefault(key, {})
        for sname, ad in ADDUCT_STRATA_SPECS:
            sub = g[g["adduct"].astype(str) == ad]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["closeness"][key][sname] = {
                "n": int(len(sub)),
                "cos_term": C.paired_summary(sub["cos_term_b"], sub["cos_term_c"], cl),
                "cos_full": C.paired_summary(sub["cos_full_b"], sub["cos_full_c"], cl),
                "cov_fwd_term": C.paired_summary(sub["cov_fwd_term_b"], sub["cov_fwd_term_c"], cl),
                "cov_rev_term": C.paired_summary(sub["cov_rev_term_b"], sub["cov_rev_term_c"], cl),
                "exp_h": C.paired_summary(sub["sim_exp_h_b"], sub["sim_exp_h_c"], cl),
            }
    if len(m_sep) > 0:
        for (grp, setting, rset), g in m_sep.groupby(["group", "eval_setting", "rival_set"]):
            key = f"{grp}::{setting}::{rset}"
            out["separation"][key] = {}
            for sname, sfn in MOL_STRATA_SPECS:
                sub = g[sfn(g)]
                if len(sub) == 0:
                    continue
                cl = sub["molecule_key"].to_numpy()
                entry = {
                    "n": int(len(sub)),
                    "win_rate_term": C.paired_summary(sub["win_rate_term_b"], sub["win_rate_term_c"], cl),
                    "mrr25_term": C.paired_summary(sub["mrr25_term_b"], sub["mrr25_term_c"], cl),
                    "win_rate_full": C.paired_summary(sub["win_rate_full_b"], sub["win_rate_full_c"], cl),
                    "mrr25_full": C.paired_summary(sub["mrr25_full_b"], sub["mrr25_full_c"], cl),
                }
                if "rival_std_term_b" in sub.columns and "rival_std_term_c" in sub.columns:
                    entry["rival_std_term"] = C.paired_summary(sub["rival_std_term_b"], sub["rival_std_term_c"], cl)
                if "rival_std_full_b" in sub.columns and "rival_std_full_c" in sub.columns:
                    entry["rival_std_full"] = C.paired_summary(sub["rival_std_full_b"], sub["rival_std_full_c"], cl)
                out["separation"][key][sname] = entry
            g_single = g[[(str(gid), str(grp), str(setting)) in single_ad_keys for gid in g["gate_mol_id"]]]
            for sname, ad in ADDUCT_STRATA_SPECS:
                sub = g_single[g_single["adduct"].astype(str) == ad]
                if len(sub) == 0:
                    continue
                cl = sub["molecule_key"].to_numpy()
                entry = {
                    "n": int(len(sub)),
                    "win_rate_term": C.paired_summary(sub["win_rate_term_b"], sub["win_rate_term_c"], cl),
                    "mrr25_term": C.paired_summary(sub["mrr25_term_b"], sub["mrr25_term_c"], cl),
                    "win_rate_full": C.paired_summary(sub["win_rate_full_b"], sub["win_rate_full_c"], cl),
                    "mrr25_full": C.paired_summary(sub["mrr25_full_b"], sub["mrr25_full_c"], cl),
                }
                if "rival_std_term_b" in sub.columns and "rival_std_term_c" in sub.columns:
                    entry["rival_std_term"] = C.paired_summary(sub["rival_std_term_b"], sub["rival_std_term_c"], cl)
                if "rival_std_full_b" in sub.columns and "rival_std_full_c" in sub.columns:
                    entry["rival_std_full"] = C.paired_summary(sub["rival_std_full_b"], sub["rival_std_full_c"], cl)
                out["separation"][key][sname] = entry
    out["stratified"] = _summarize_stratified_paired_table(b_raw, c_raw, mols_df, b_sep, c_sep)
    return out


def render_paired_md(
    title: str,
    paired: dict,
    base_rec: dict | None,
    cand_rec: dict | None,
    cand_parity: dict | None,
    gate_rec: dict | None,
) -> str:
    lines = [
        f"# {title}",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Git commit: `{C.git_commit()}`",
        "",
    ]
    if cand_rec:
        st = cand_rec["simulation_timing"]
        sp = cand_rec.get("sparsity_summary") or {}
        lines.append(
            f"- **Candidate checkpoint:** `{cand_rec['checkpoint']}` (SHA-256 `{cand_rec['checkpoint_sha256'][:16]}...`) | "
            f"GPU speed `{st['simulations_per_second']:.1f}` sims/s ({st.get('gpu_name')}) | "
            f"Answer sparsity: `>=1%`={sp.get('mean_peaks_ge_1pct')}, `>=5%`={sp.get('mean_peaks_ge_5pct')}, `exp(H)`={sp.get('mean_exp_entropy')}"
        )
    if base_rec:
        spb = base_rec.get("sparsity_summary") or {}
        lines.append(
            f"- **Baseline (`{base_rec['mode']}`):** `{base_rec['checkpoint']}` | "
            f"Answer sparsity: `>=1%`={spb.get('mean_peaks_ge_1pct')}, `>=5%`={spb.get('mean_peaks_ge_5pct')}, `exp(H)`={spb.get('mean_exp_entropy')}"
        )
    if gate_rec and "real_spectrum_sparsity_term_region" in gate_rec:
        lines.append(f"- **Real Negative Gate sparsity (term region):** `{json.dumps(gate_rec['real_spectrum_sparsity_term_region'])}`")
    if cand_parity:
        lines.append(
            f"- **200-molecule CPU parity:** `{cand_parity['same_peak_positions']}/{cand_parity['compared']}` exact positions, "
            f"mean cos `{cand_parity['mean_gpu_cpu_cosine']}`, min cos `{cand_parity['min_gpu_cpu_cosine']}`, "
            f"CPU speed `{cand_parity['cpu_simulations_per_second_1proc']}` sims/s (1 proc)."
        )

    lines += [
        "",
        "## 1. Closeness & Coverage (Paired Candidate minus Baseline, 95% Cluster Bootstrap CI)",
        "",
        "| Group & setting | Stratum | n | Term cosine (`<=ion-1.5`) | Full cosine (`<=ion+0.05`) | Fwd cov (term) | Rev cov (term) |",
        "|---|---|---:|---|---|---|---|",
    ]
    for key, strata in sorted(paired["closeness"].items()):
        for sname in ("all", "tan_lt_0.50", "cho_only", "glycoside", "adduct_MH-", "adduct_FA-", "adduct_Cl-", "adduct_H2O-"):
            s = strata.get(sname)
            if not s or s["n"] == 0:
                continue
            lines.append(
                f"| `{key}` | `{sname}` | {s['n']} | {_fmt_paired(s['cos_term'])} | {_fmt_paired(s['cos_full'])} | "
                f"{_fmt_paired(s['cov_fwd_term'])} | {_fmt_paired(s['cov_rev_term'])} |"
            )

    lines += [
        "",
        "## 2. Hard Rival & Shortlist Separation (Paired Candidate minus Baseline, 95% Cluster Bootstrap CI)",
        "",
        "| Group & setting & rival set | Stratum | n | Win rate (term) | MRR@25 (term) | Rival std (term) | Win rate (full) | MRR@25 (full) |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for key, strata in sorted(paired["separation"].items()):
        for sname in ("all", "tan_lt_0.50", "cho_only", "glycoside", "adduct_MH-", "adduct_FA-", "adduct_Cl-"):
            s = strata.get(sname)
            if not s or s["n"] == 0:
                continue
            rstd_str = _fmt_paired(s["rival_std_term"]) if "rival_std_term" in s else "—"
            lines.append(
                f"| `{key}` | `{sname}` | {s['n']} | {_fmt_paired(s['win_rate_term'])} | {_fmt_paired(s['mrr25_term'])} | "
                f"{rstd_str} | {_fmt_paired(s['win_rate_full'])} | {_fmt_paired(s['mrr25_full'])} |"
            )

    strat = paired.get("stratified") or {}
    joint = strat.get("by_adduct_instrument_energy_peaks") or {}
    if joint:
        lines += [
            "",
            "## 3. Stratified Closeness & Sparsity (`adduct | instrument | energy_bin | peak_count_bin`)",
            "",
            "| Group & setting | Stratum (`adduct|inst|ce|peaks`) | n | Term cosine | Full cosine | `exp(H)` |",
            "|---|---|---:|---|---|---|",
        ]
        for key, slices in sorted(joint.items()):
            for slabel, s in sorted(slices.items()):
                if not s or s["n"] == 0:
                    continue
                lines.append(
                    f"| `{key}` | `{slabel}` | {s['n']} | {_fmt_paired(s['cos_term'])} | "
                    f"{_fmt_paired(s['cos_full'])} | {_fmt_paired(s['exp_h'])} |"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate", default=str(C.GATE_DIR))
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--candidate-name", default="Negative GLACIER Candidate")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    gate_dir = Path(args.gate)
    base_dir = Path(args.baseline)
    mols_df = pd.read_parquet(gate_dir / "molecules.parquet")
    spectra_meta_df = pd.read_parquet(gate_dir / "spectra_neg.parquet") if (gate_dir / "spectra_neg.parquet").exists() else None
    gate_rec = json.loads((gate_dir / "record.json").read_text()) if (gate_dir / "record.json").exists() else None
    base_rec = json.loads((base_dir / "sim_record.json").read_text()) if (base_dir / "sim_record.json").exists() else None

    if args.candidate is None:
        summary = evaluate_single(mols_df, base_dir, spectra_meta_df=spectra_meta_df)
        C.write_json(summary, Path(args.out_json))
        lines = [
            f"# Negative Gate Baseline: `{base_rec['mode'] if base_rec else base_dir.name}`",
            "",
            "| Group & setting | n | Term cosine | Full cosine | Fwd cov | Rev cov |",
            "|---|---:|---|---|---|---|",
        ]
        for key, strata in sorted(summary["closeness"].items()):
            s = strata.get("all")
            if s:
                lines.append(f"| `{key}` | {s['n']} | {_fmt_mean(s['cos_term'])} | {_fmt_mean(s['cos_full'])} | {_fmt_mean(s['cov_fwd_term'])} | {_fmt_mean(s['cov_rev_term'])} |")
        lines += ["", "| Group & setting & rival set | n | Win rate (term) | MRR@25 (term) |", "|---|---:|---|---|"]
        for key, strata in sorted(summary["separation"].items()):
            s = strata.get("all")
            if s:
                lines.append(f"| `{key}` | {s['n']} | {_fmt_mean(s['win_rate_term'])} | {_fmt_mean(s['mrr25_term'])} |")
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text("\n".join(lines) + "\n")
        C.log(f"Wrote single baseline report -> {args.out_md}")
    else:
        cand_dir = Path(args.candidate)
        cand_rec = json.loads((cand_dir / "sim_record.json").read_text()) if (cand_dir / "sim_record.json").exists() else None
        cand_parity = json.loads((cand_dir / "parity_cpu.json").read_text()) if (cand_dir / "parity_cpu.json").exists() else None
        paired = evaluate_paired(mols_df, base_dir, cand_dir, spectra_meta_df=spectra_meta_df)
        md = render_paired_md(args.candidate_name, paired, base_rec, cand_rec, cand_parity, gate_rec)
        C.write_json(paired, Path(args.out_json))
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md)
        C.log(f"Wrote paired Negative Gate report -> {args.out_md}")


if __name__ == "__main__":
    main()
