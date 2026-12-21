"""Query views: label-free query processing, bundles, export-copy collapse, the deterministic coverage order and the
nested up_to_{1,3,8,16} selections, and the model-facing query tables in the competition's test.parquet schema.

Query processing applies only the organiser's test rule (drop non-finite and non-positive points, drop peaks above
precursor + 2 Da, sort, divide by the base peak); runtime cleaning belongs to the pipeline. It reads no answer.
A bundle is a case's acquisitions from one source study and instrument class. The order inside a bundle is greedy
coverage: next comes an acquisition adding an uncovered polarity, then an uncovered reported adduct, then an
uncovered energy list, ties broken by sha256(seed|case|acquisition); the views are prefixes of that one order, so
they nest by construction. Intensity, answers and model scores never enter. The conditional-adduct variant selects
the same acquisitions and only fills in an adduct inferred from the answer's mass (and its polarity); the standard
variant leaves it empty. Reported adducts, and CASMI 2022's organiser-recorded key adducts, are in every variant, as the
competition's test set supplies adducts.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa

from pipeline.evaluation import QUERY_COLUMNS

QUERY_SCHEMA = pa.schema([("molecule_id", pa.large_string()), ("spectrum_id", pa.large_string()),
                          ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float64())),
                          ("base_peak_intensity", pa.float64()), ("adduct", pa.large_string()), ("ionization_mode", pa.large_string()),
                          ("instrument_type", pa.large_string()), ("precursor_mz", pa.float64()), ("collision_energy_orig", pa.large_string()),
                          ("collision_energy_ev", pa.list_(pa.float64())), ("collision_energy_orig_units", pa.large_string())])
assert QUERY_SCHEMA.names == QUERY_COLUMNS
# adducts inferred from the answer (definitions/common.json answer_derived_adduct_origins): only conditional views carry them.
# An organiser-recorded adduct (CASMI 2022's key) is given like a reported one: the competition's test set supplies adducts.
ANSWER_DERIVED_ADDUCT_ORIGINS = ("answer_mass_inference",)


def _h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def process_query_peaks(mz, intensity, precursor, above_da: float = 2.0):
    """(m/z ascending, intensities with maximum 1.0) under the organiser's rule, or None when nothing survives."""
    mz = np.asarray(mz, float)
    it = np.asarray(intensity, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    if precursor is not None and np.isfinite(precursor):
        ok &= mz <= precursor + above_da
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    return mz, it / it.max()


def peak_signature(mz, it, precursor, adduct, energy) -> str:
    text = ";".join(f"{m:.4f}:{i:.4f}" for m, i in zip(mz, it))
    return _h("copy", f"{precursor:.4f}" if precursor is not None else "", adduct or "", energy or "", text)[:24]


def peak_only_signature(mz, it, adduct, energy) -> str:
    """peak_signature without the precursor: a re-upload that only re-rounds the precursor keeps it."""
    text = ";".join(f"{m:.4f}:{i:.4f}" for m, i in zip(mz, it))
    return _h("peaks", adduct or "", energy or "", text)[:24]


def energy_key(ev, text) -> str:
    if ev is not None and len(ev):
        return ",".join(f"{float(x):g}" for x in ev)
    return "unknown"


def coverage_order(rows: list[dict], seed: str, case_id: str) -> list[str]:
    """Acquisition ids in coverage order (module docstring). Each row: acquisition_id, polarity, adduct, energy."""
    left = sorted(rows, key=lambda r: _h(seed, case_id, r["acquisition_id"]))
    seen_pol, seen_add, seen_en, out = set(), set(), set(), []
    while left:
        def score(r):
            return (r["polarity"] not in seen_pol, r["adduct"] not in seen_add, r["energy"] not in seen_en)
        best = max(range(len(left)), key=lambda i: (score(left[i]), -i))
        r = left.pop(best)
        seen_pol.add(r["polarity"])
        seen_add.add(r["adduct"])
        seen_en.add(r["energy"])
        out.append(r["acquisition_id"])
    return out


def prepare(acq: pd.DataFrame, peaks: dict, common: dict, dataset: dict) -> pd.DataFrame:
    """Query-side columns per acquisition: query status, processed peak count, export-copy group, bundle source."""
    from pipeline.evaluation.enrollment import none_for_nan
    acq = none_for_nan(acq)
    above = common["query_processing"]["above_precursor_da"]
    status, n_q, sig, psig, base = [], [], [], [], []
    for r in acq.itertuples(index=False):
        mz, it = peaks.get(r.acquisition_id, (None, None))
        if r.precursor_mz is None or pd.isna(r.precursor_mz):
            status.append("precursor_missing"); n_q.append(0); sig.append(None); psig.append(None); base.append(None)
            continue
        if mz is None or len(mz) == 0:
            status.append("no_peaks"); n_q.append(0); sig.append(None); psig.append(None); base.append(None)
            continue
        res = process_query_peaks(mz, it, float(r.precursor_mz), above)
        if res is None:
            status.append("empty_after_query_processing"); n_q.append(0); sig.append(None); psig.append(None); base.append(None)
            continue
        status.append("ok")
        n_q.append(int(len(res[0])))
        sig.append(peak_signature(res[0], res[1], float(r.precursor_mz), r.adduct_reported, r.energy_text))  # source fields only
        psig.append(peak_only_signature(res[0], res[1], r.adduct_reported, r.energy_text))
        # the absolute intensity of the peak the query is normalized to (the base peak after the organiser cut): the
        # recorded base peak scaled by the surviving maximum's share of the raw maximum
        b = None
        if (r.intensity_scale == "absolute" or r.adapter in ("enveda_np_examples", "gnps_timstof")) and r.base_peak_raw is not None \
                and not pd.isna(r.base_peak_raw):
            raw = np.asarray(it, float)
            ok = np.isfinite(raw) & (raw > 0) & np.isfinite(np.asarray(mz, float))
            kept = ok & (np.asarray(mz, float) <= float(r.precursor_mz) + above)
            b = float(r.base_peak_raw) * float(raw[kept].max()) / float(raw[ok].max())
        base.append(b)
    out = acq.assign(query_status=status, n_query_peaks=n_q, copy_signature=sig, peak_only_signature=psig, query_base_peak=base)
    split = dataset.get("bundle_split_instrument_class", True)
    out["bundle_source"] = [f"{s}|{c}" if split else s for s, c in zip(out["source_study"], out["instrument_class"])]
    return out


def duplicate_groups(bundle: pd.DataFrame, precursor_da: float = 0.01) -> list[tuple[list[str], dict]]:
    """Groups of one bundle's usable acquisitions that are one acquisition (definitions/common.json copy_collapse), each
    sorted by acquisition id, with the evidence linking each non-representative member."""
    from pipeline.evaluation.identity import UnionFind
    uf = UnionFind()
    ids = sorted(bundle["acquisition_id"])
    for a in ids:
        uf.find(a)
    why = {}

    def link(x, y, evidence):  # each member keeps the evidence of the first link it is part of
        uf.union(x, y)
        why.setdefault(x, evidence)
        why.setdefault(y, evidence)

    for _, g in bundle.groupby("copy_signature", sort=True):
        m = sorted(g["acquisition_id"])
        for x in m[1:]:
            link(m[0], x, "identical_query_peaks")
    for _, g in bundle.groupby("peak_only_signature", sort=True):
        g = g.sort_values(["precursor_mz", "acquisition_id"])
        rows = list(zip(g["acquisition_id"], g["precursor_mz"].astype(float)))
        for (x, px), (y, py) in zip(rows, rows[1:]):
            if abs(py - px) <= precursor_da:
                link(x, y, "identical_peaks_precursor_rerounded")
    if "duplicate_key" in bundle:
        for _, g in bundle[bundle["duplicate_key"].notna()].groupby("duplicate_key", sort=True):
            m = sorted(g["acquisition_id"])
            for x in m[1:]:
                link(m[0], x, "same_accession_reprocessed")
    members = {}
    for a in ids:
        members.setdefault(uf.find(a), []).append(a)
    out = []
    for root in sorted(members, key=lambda r: min(members[r])):
        m = sorted(members[root])
        out.append((m, {x: why[x] for x in m[1:]}))
    return out


def select(acq: pd.DataFrame, cases: pd.DataFrame, common: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(acquisitions with copy/bundle/order columns, per-case selection summary, selection rows for every view)."""
    seeds = common["seeds"]
    views = common["query_views"]
    acq = acq.copy()
    acq["export_copy_of"] = None
    acq["duplicate_evidence"] = None
    acq["in_case_pool"] = False
    acq["ordinary_bundle"] = False
    acq["order_rank"] = pd.Series([None] * len(acq), index=acq.index, dtype="object")
    by_id = {a: i for i, a in enumerate(acq["acquisition_id"])}
    case_rows, sel_rows = [], []
    status_of = dict(zip(cases["case_id"], cases["enrollment_status"]))
    by_case = {c: g for c, g in acq[acq["case_id"].notna()].groupby("case_id", sort=True)}
    empty = acq.iloc[0:0]
    for case_id in sorted(c for c, st in status_of.items() if st in ("enrolled", "enrolled_label_uncertain", "comparison_outside_mass_scope")):
        g = by_case.get(case_id, empty)
        st = status_of[case_id]
        pool = g[g["query_pool_reason"].isna()]
        if st == "enrolled":
            pool = pool[pool["label_reasons"] == ""]
        for i in pool.index:
            acq.at[i, "in_case_pool"] = True
        usable = pool[pool["query_status"] == "ok"]
        # one acquisition kept once inside a bundle: export copies, precursor re-roundings, accession duplicates
        reps = []
        for bsrc, bg in usable.groupby("bundle_source", sort=True):
            for group, evidence in duplicate_groups(bg):
                reps.append(group[0])
                for other in group[1:]:
                    i = acq.index[by_id[other]]
                    acq.at[i, "export_copy_of"] = group[0]
                    acq.at[i, "duplicate_evidence"] = evidence[other]
        usable = usable[usable["acquisition_id"].isin(reps)]
        bundles = sorted(usable["bundle_source"].unique())
        if not bundles:
            ordinary = None
        else:
            ordinary = min(bundles, key=lambda b: _h(seeds["bundle"], case_id, b))
        orders = {}
        for b in bundles:
            sub = usable[usable["bundle_source"] == b]
            rows = [{"acquisition_id": r.acquisition_id, "polarity": r.polarity, "adduct": r.adduct_reported or "unknown",
                     "energy": energy_key(r.energy_ev, r.energy_text)} for r in sub.itertuples(index=False)]
            orders[b] = coverage_order(rows, seeds["query_order"], case_id)
        if ordinary:
            for rank, a in enumerate(orders[ordinary]):
                i = acq.index[by_id[a]]
                acq.at[i, "order_rank"] = rank
                acq.at[i, "ordinary_bundle"] = True
        failure = None
        if len(g) == 0 or len(g[g["query_pool_reason"].isna()]) == 0:
            failure = "no_acquisition_in_query_pool"
        elif len(pool) == 0:
            failure = "no_label_certain_acquisition"
        elif not bundles:
            failure = "no_usable_query_spectrum:" + ";".join(sorted(set(pool["query_status"])))
        n_ord = len(orders.get(ordinary, [])) if ordinary else 0
        case_rows.append({"case_id": case_id, "ordinary_bundle": ordinary, "n_bundles": len(bundles),
                          "alternate_bundles": ";".join(b for b in bundles if b != ordinary), "n_usable_in_ordinary_bundle": n_ord,
                          "n_export_copies_collapsed": int(len(pool[pool["query_status"] == "ok"]) - len(usable)),
                          "query_failure": failure})
        for b, order in orders.items():
            for view, k in views.items():
                for rank, a in enumerate(order[:k]):
                    sel_rows.append({"case_id": case_id, "bundle_source": b, "ordinary": b == ordinary, "view": view, "rank": rank,
                                     "acquisition_id": a})
    case_cols = ["case_id", "ordinary_bundle", "n_bundles", "alternate_bundles", "n_usable_in_ordinary_bundle", "n_export_copies_collapsed",
                 "query_failure"]
    return (acq, pd.DataFrame(case_rows, columns=case_cols),
            pd.DataFrame(sel_rows, columns=["case_id", "bundle_source", "ordinary", "view", "rank", "acquisition_id"]))


def query_table(selection: pd.DataFrame, acq: pd.DataFrame, peaks: dict, common: dict, conditional: bool,
                spectrum_ids: dict, molecule_ids: dict | None = None) -> pa.Table:
    """The model-facing query rows of one view: the selected acquisitions in the competition schema."""
    above = common["query_processing"]["above_precursor_da"]
    info = acq.set_index("acquisition_id")
    cols = {c: [] for c in QUERY_COLUMNS}
    for r in selection.sort_values(["case_id", "rank"]).itertuples(index=False):
        a = info.loc[r.acquisition_id]
        mz, it = process_query_peaks(*peaks[r.acquisition_id], float(a["precursor_mz"]), above)
        derived = a["query_adduct_origin"] in ANSWER_DERIVED_ADDUCT_ORIGINS
        adduct = a["query_adduct"] if (conditional or not derived) else None
        polarity = a["polarity"]
        if adduct is not None and polarity is None:
            from clean import adducts as A
            polarity = A.polarity(adduct)
        ev = a["energy_ev"]
        mid = molecule_ids[(r.case_id, r.bundle_source)] if molecule_ids is not None else r.case_id
        for c, v in (("molecule_id", mid), ("spectrum_id", spectrum_ids[r.acquisition_id]), ("ms2_mzs", mz.tolist()),
                     ("ms2_normalized_intensities", it.tolist()),
                     ("base_peak_intensity", None if a["query_base_peak"] is None or pd.isna(a["query_base_peak"]) else float(a["query_base_peak"])),
                     ("adduct", adduct), ("ionization_mode", polarity), ("instrument_type", a["instrument_class"]),
                     ("precursor_mz", float(a["precursor_mz"])), ("collision_energy_orig", a["energy_text"]),
                     ("collision_energy_ev", [float(x) for x in ev] if ev is not None and len(ev) else None),
                     ("collision_energy_orig_units", a["energy_units"])):
            cols[c].append(v)
    return pa.table(cols, schema=QUERY_SCHEMA)
