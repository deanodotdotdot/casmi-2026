"""Enrollment: identities attached to source records, the global alias graph, protected exclusion, judge-side
diagnostics, acquisition eligibility and label quality, and the frozen case population of each dataset.

Order of decisions (definitions/common.json): identity resolution -> protected identity (record keys and identity
groups) -> mass scope of the accepted structure -> an acquisition in a competition adduct that is MS2, collisional,
high resolution and has a precursor, polarity and peaks -> label quality. Every source record ends with exactly one
census status; every case ends with exactly one enrollment status. Nothing here reads a model, a candidate list, the
index or the old benchmark's sampling. Answer-derived values (theoretical m/z, ppm, inferred adducts) are judge-side
columns; where one decides membership (the conditional adduct datasets) the record says so in selection_dependency.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pandas as pd

from clean import adducts as A
from clean import instruments as I
from pipeline.evaluation.identity import UnionFind, resolve_many

RECORD_ID_FIELDS = ["normalized_smiles", "metric_key", "plain_ik14", "clean_molecule_key", "raw_ik14", "composition", "formula",
                    "exact_mass", "formal_charge", "n_fragments", "tautomer_failed", "metric_key_failed", "isotope_labelled"]


def none_for_nan(frame: pd.DataFrame) -> pd.DataFrame:
    """Object columns with None, not NaN, for missing values (pandas turns None into NaN on concat, map and merge)."""
    frame = frame.copy()
    for c in frame.columns:
        if frame[c].dtype == object or pd.api.types.is_string_dtype(frame[c].dtype):
            vals = [None if v is pd.NA or (isinstance(v, float) and np.isnan(v)) else v for v in frame[c]]
            frame[c] = pd.Series(vals, index=frame.index, dtype=object)
    return frame


def _h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def structure_strings(frame: pd.DataFrame) -> set:
    out = set()
    for col in ("structure_smiles", "structure_inchi"):
        if col in frame:
            out.update(s for s in frame[col].dropna() if isinstance(s, str) and s.strip())
    if "structure_alt" in frame:
        for alt in frame["structure_alt"].dropna():
            out.update(s for s in alt.split("\n") if s.strip())
    return out


def resolve_identities(frames: dict, resolver, processes: int) -> dict:
    """Resolve every structure string of every frame (records and challenges) plus the InChIKey lookups; returns
    {structure string: identity or None} and records the lookups' SMILES as resolvable strings."""
    strings = set()
    for f in frames.values():
        strings |= structure_strings(f)
    lookups = {}
    for f in frames.values():
        need = f[f["structure_smiles"].isna() & f["structure_inchi"].isna() & f["source_inchikey"].notna()]
        for key in need["source_inchikey"].unique():
            lookups[key] = resolver.lookup(key)
    strings |= {s for s, _ in lookups.values() if s}
    return resolve_many(strings, processes), lookups


def attach_identity(frame: pd.DataFrame, resolved: dict, lookups: dict) -> pd.DataFrame:
    """Identity columns for each row: the chosen structure and route, its keys, label-field conflicts, and every key the
    row carries (for the protected check)."""
    frame = none_for_nan(frame)
    rows = []
    for r in frame.itertuples(index=False):
        smiles, inchi = getattr(r, "structure_smiles", None), getattr(r, "structure_inchi", None)
        alts = [s for s in (getattr(r, "structure_alt", None) or "").split("\n") if s.strip()]
        src = getattr(r, "source_inchikey", None)
        src14 = src.strip()[:14] if isinstance(src, str) and len(src.strip()) >= 14 else None
        chosen, route = None, None
        for name, s in (("smiles", smiles), ("inchi", inchi)):
            if isinstance(s, str) and s.strip() and resolved.get(s.strip()):
                chosen, route = resolved[s.strip()], name
                break
        lookup_reason = None
        if chosen is None and not (isinstance(smiles, str) and smiles.strip()) and not (isinstance(inchi, str) and inchi.strip()) and src14:
            s, lookup_reason = lookups.get(src, (None, "no_inchikey"))
            if s and resolved.get(s):
                chosen, route = resolved[s], lookup_reason
        if chosen is None:
            if (isinstance(smiles, str) and smiles.strip()) or (isinstance(inchi, str) and inchi.strip()):
                status = "unresolved_unparseable_structure"
            elif src14:
                status = f"unresolved_{lookup_reason or 'inchikey_lookup_failed'}"
            else:
                status = "unresolved_no_structure_or_key"
            keys = {k for k in (src14,) if k}
            for s in [smiles, inchi, *alts]:
                x = resolved.get(s.strip()) if isinstance(s, str) and s.strip() else None
                if x:
                    keys |= {x["metric_key"], x["plain_ik14"]}
            rows.append({"identity_status": status, "structure_route": None, **{k: None for k in RECORD_ID_FIELDS},
                         "structure_fields_conflict": False, "source_inchikey_conflict": False, "record_keys": sorted(keys),
                         "source_ik14": src14})
            continue
        own = {chosen["metric_key"], chosen["plain_ik14"], chosen["clean_molecule_key"]} | ({chosen["raw_ik14"]} if chosen["raw_ik14"] else set())
        keys = set(own)
        conflict = False
        for s in [x for x in (smiles, inchi, *alts) if isinstance(x, str) and x.strip()]:
            x = resolved.get(s.strip())
            if x is None or x is chosen:
                continue
            other = {x["metric_key"], x["plain_ik14"], x["clean_molecule_key"]} | ({x["raw_ik14"]} if x["raw_ik14"] else set())
            keys |= other
            if not (other & own):
                conflict = True
        src_conflict = bool(src14) and route in ("smiles", "inchi") and src14 not in own
        if src14:
            keys.add(src14)
        rows.append({"identity_status": "resolved", "structure_route": route, **{k: chosen[k] for k in RECORD_ID_FIELDS},
                     "structure_fields_conflict": conflict, "source_inchikey_conflict": src_conflict, "record_keys": sorted(keys),
                     "source_ik14": src14})
    ident = pd.DataFrame(rows, index=frame.index)
    return pd.concat([frame, ident], axis=1)


def alias_graph(frames) -> UnionFind:
    """Global identity graph: each resolved structure joins its metric key and plain first block."""
    uf = UnionFind()
    for f in frames:
        ok = f[f["identity_status"] == "resolved"]
        for m, p in zip(ok["metric_key"], ok["plain_ik14"]):
            uf.union(m, p)
    return uf


def protected_components(frames, uf: UnionFind, protected_keys: set) -> tuple[set, int]:
    """Components holding a protected key as a node or a record carrying one; and how many records carried one."""
    comps = {uf.find(k) for k in protected_keys if k in uf.parent}
    n = 0
    for f in frames:
        for keys, status, mk in zip(f["record_keys"], f["identity_status"], f["metric_key"]):
            if set(keys) & protected_keys:
                n += 1
                if status == "resolved":
                    comps.add(uf.find(mk))
    return comps, n


def precision_allowance(decimals) -> float:
    return 0.5 * 10.0 ** (-int(decimals)) if decimals is not None and not pd.isna(decimals) and int(decimals) <= 6 else 0.0


def precision_kind(value, decimals) -> str:
    """How precisely a precursor was written: 'k_decimals' (k <= 6), 'float32' (a float32 rendering, about 7 significant
    digits whatever the printed decimals) or 'float64'."""
    if value is None or pd.isna(value):
        return "missing"
    if decimals is not None and not pd.isna(decimals) and int(decimals) <= 6:
        return f"{int(decimals)}_decimals"
    return "float32" if float(np.float32(value)) == float(value) else "float64"


def theoretical_tolerance(value, kind: str, floor_da: float) -> float | None:
    """The largest |precursor - theoretical| still read as 'equal to the theoretical value at the written precision':
    half the last written decimal, a float32 rendering's half-ULP, and a floor for mass-table differences between tools.
    None when the precision is too coarse for the test (fewer than the definition's minimum decimals)."""
    if kind.endswith("_decimals"):
        return max(0.5 * 10.0 ** (-int(kind.split("_")[0])), floor_da)
    if kind == "float32":
        return max(float(abs(value)) * 2.0 ** -24, floor_da)
    if kind == "float64":
        return floor_da
    return None


def judge_diagnostics(frame: pd.DataFrame, common: dict, tol_ppm: float) -> pd.DataFrame:
    """Answer-derived columns of each acquisition: theoretical m/z for the reported adduct, its ppm error and mass
    status, the unique answer-mass inferred adduct, and the suspected-calculated refinement of an unknown origin
    (definitions/common.json suspected_calculated: a spike of values at the theoretical m/z within their group)."""
    frame = none_for_nan(frame)
    cons, incons = common["precursor_label_mass"]["consistent_ppm"], common["precursor_label_mass"]["inconsistent_ppm"]
    sc = common["suspected_calculated"]
    min_dec, floor_da = sc["min_decimals"], sc["floor_da"]
    out = {k: [] for k in ("theoretical_mz_reported", "ppm_reported", "precursor_label_mass_status", "inferred_adduct",
                           "inferred_adduct_candidates", "theoretical_mz_inferred", "ppm_inferred", "precursor_precision_kind",
                           "signed_diff_theoretical_da", "abs_diff_theoretical_da", "theoretical_window_da", "matches_theoretical_at_precision",
                           "calculation_test_adduct")}
    for r in frame.itertuples(index=False):
        mass, pm, a = r.exact_mass, r.precursor_mz, r.adduct_reported
        theo = ppm = None
        status = "not_evaluable"
        if mass is not None and not pd.isna(mass) and pm is not None and not pd.isna(pm) and a in A.ADDUCTS:
            theo = A.precursor_mz(mass, a)
            ppm = (pm - theo) / theo * 1e6
            allow = precision_allowance(r.precursor_decimals)
            d = abs(pm - theo)
            status = ("consistent" if d <= cons * 1e-6 * theo + allow else
                      "marginal" if d <= incons * 1e-6 * theo + allow else "inconsistent")
        inf = cands = theo_i = ppm_i = None
        if mass is not None and not pd.isna(mass) and pm is not None and not pd.isna(pm):
            hits = [x for x in A.INFERENCE_ADDUCTS if (r.polarity is None or A.polarity(x) == r.polarity)
                    and abs(A.ppm_error(pm, mass, x)) <= tol_ppm]
            cands = ";".join(hits)
            if len(hits) == 1:
                inf = hits[0]
                theo_i = A.precursor_mz(mass, inf)
                ppm_i = (pm - theo_i) / theo_i * 1e6
        use = a if a in A.ADDUCTS else inf
        kind = precision_kind(pm, r.precursor_decimals)
        diff = window = match = None
        coarse = kind.endswith("_decimals") and int(kind.split("_")[0]) < min_dec
        tol = None if coarse else theoretical_tolerance(pm, kind, floor_da)
        if use and mass is not None and not pd.isna(mass) and pm is not None and not pd.isna(pm):
            diff = float(pm) - A.precursor_mz(mass, use)
            window = tol
            match = None if tol is None else bool(abs(diff) <= tol)  # None: too coarse to test on its own
        for k, v in zip(out, (theo, ppm, status, inf, cands, theo_i, ppm_i, kind, diff, None if diff is None else abs(diff), window, match,
                              use if diff is not None else None)):
            out[k].append(v)
    frame = frame.assign(**out)
    # A single value in the window can be chance: a measured collection puts values there at the rate of its local
    # error density. A calculated collection (or the calculated part of a mixed one) puts a spike there.
    offset_hit, share_at, _ = calculation_spikes(frame, common["suspected_calculated"])
    frame["calculation_spike_offset"] = offset_hit
    frame["calculation_group_spike_share"] = share_at
    suspected = (frame["precursor_origin"] == "unknown") & offset_hit.notna()
    frame["precursor_origin_final"] = np.where(suspected, "suspected_calculated", frame["precursor_origin"])
    return frame


def calculation_spikes(frame: pd.DataFrame, sc: dict):
    """(per acquisition: the offset whose spiked window holds it or None; the spike share of its group at that offset
    (else at no offset); the per group and offset table). The spike share is the window's excess over the
    flat-background expectation from the near band: 1 - (near / (factor - 1)) / window."""
    group = frame["source_study"].astype(str) + "|" + frame["source_subcollection"].astype(str) + "|" + frame["calculation_test_adduct"].astype(str)
    tested = frame["theoretical_window_da"].notna() & frame["signed_diff_theoretical_da"].notna()
    # a value written with fewer decimals never builds a spike; an exporter that drops trailing zeros writes 887.4680 as
    # 887.468, so in a spiked group such a value within floor_da of the offset is read as the same convention
    kind = frame["precursor_precision_kind"].astype(str)
    short = frame["signed_diff_theoretical_da"].notna() & frame["theoretical_window_da"].isna() & kind.str.endswith("_decimals")
    factor = sc["near_band_factor"]
    offset_hit = pd.Series([None] * len(frame), index=frame.index, dtype=object)
    share_at = pd.Series([np.nan] * len(frame), index=frame.index, dtype=float)
    rows = []
    for name, off in sc["offsets_da"].items():
        dev = (frame["signed_diff_theoretical_da"].astype(float) - off).abs()
        w = frame["theoretical_window_da"].astype(float)
        inside = tested & (dev <= w)
        near = tested & (dev > w) & (dev <= factor * w)
        n_tested = tested.groupby(group).sum()
        n_in = inside.groupby(group).sum()
        n_near = near.groupby(group).sum()
        share = (1.0 - (n_near / (factor - 1)) / n_in.where(n_in > 0)).fillna(0.0)
        ok = (n_in >= sc["min_in_window"]) & (share >= sc["min_spike_share"])
        if off != 0.0:  # a mass convention, not a mixed collection: it must hold most of the group (measured calibration
            ok &= n_in >= sc["offset_min_group_share"] * n_tested  # biases near +-0.55 mDa make local spikes there)
        spiked = set(share[ok].index)
        for g in sorted(n_tested[n_tested > 0].index):
            rows.append({"group": g, "offset": name, "tested": int(n_tested[g]), "in_window": int(n_in[g]), "near_band": int(n_near[g]),
                         "spike_share": round(float(share[g]), 4), "spike": g in spiked})
        hit = (inside | (short & (dev <= sc["floor_da"]))) & group.isin(spiked) & offset_hit.isna()
        offset_hit[hit] = name
        share_at[hit] = group[hit].map(share)
        if name == "none":
            rest = tested & share_at.isna()
            share_at[rest] = group[rest].map(share)
    return offset_hit, share_at, pd.DataFrame(rows, columns=["group", "offset", "tested", "in_window", "near_band", "spike_share", "spike"])


def acquisition_eligibility(frame: pd.DataFrame, common: dict, adduct_mode: str, mass_check_gates: bool = True) -> pd.DataFrame:
    """query_pool_reason (None when the acquisition can enter a query pool), query_adduct and adduct origin for the
    queries, label_reasons (empty = label-certain)."""
    frame = none_for_nan(frame)
    comp = set(common["competition_adducts"])
    hires = set(common["high_resolution_classes"])
    excl_flags = set(common["acquisition_exclusions_from_query_pool"])
    uncertain_flags = set(common["label_uncertain_source_flags"])
    reasons, qadd, qorigin, labels = [], [], [], []
    for r in frame.itertuples(index=False):
        reason = None
        if r.identity_status != "resolved":
            reason = "identity_unresolved"
        elif r.isotope_labelled:
            reason = "isotope_labelled_structure"
        elif r.ms_level is not None and not pd.isna(r.ms_level) and float(r.ms_level) != 2.0:
            reason = f"not_ms2:level_{r.ms_level:g}"
        elif r.ms_level is None or pd.isna(r.ms_level):
            reason = "ms_level_unknown"
        elif I.activation_excluded(r.activation) or r.activation not in common["collisional_activations"]:
            reason = f"non_collisional_activation:{r.activation}"
        elif r.instrument_class not in hires:
            reason = f"low_resolution_or_unknown_instrument:{r.instrument_class}"
        elif (r.activation_flag or "") in excl_flags:
            reason = r.activation_flag
        elif r.precursor_mz is None or pd.isna(r.precursor_mz):
            reason = "precursor_missing"
        elif not r.n_peaks_raw:
            reason = "no_peaks"
        add, origin = None, None
        if reason is None:
            if adduct_mode == "reported":
                if r.adduct_reported in comp:
                    add, origin = r.adduct_reported, r.adduct_origin
                elif r.adduct_text:
                    reason = "adduct_not_intact_ion" if r.adduct_reported is None else f"non_competition_adduct:{r.adduct_reported}"
                else:
                    reason = "adduct_missing"
            else:
                if r.adduct_reported in comp:
                    add, origin = r.adduct_reported, r.adduct_origin
                elif r.inferred_adduct in comp:
                    add, origin = r.inferred_adduct, "answer_mass_inference"
                elif r.inferred_adduct:
                    reason = f"inferred_adduct_not_competition:{r.inferred_adduct}"
                else:
                    reason = "adduct_not_inferable" + (":ambiguous" if r.inferred_adduct_candidates else ":no_match")
        if reason is None and r.polarity is None and add is None:
            reason = "polarity_unknown"
        lab = []
        if r.identity_status == "resolved":
            if r.structure_fields_conflict:
                lab.append("structure_fields_conflict")
            if r.source_inchikey_conflict:
                lab.append("source_inchikey_conflict")
            lab += sorted(set(f for f in (r.source_flags or "").split(",") if f) & uncertain_flags)
            if r.precursor_label_mass_status == "inconsistent" and mass_check_gates:
                lab.append("precursor_label_mass_inconsistent")
        reasons.append(reason)
        qadd.append(add)
        qorigin.append(origin)
        labels.append(",".join(lab))
    return frame.assign(query_pool_reason=reasons, query_adduct=qadd, query_adduct_origin=qorigin, label_reasons=labels)


def mass_band(mass, bands) -> str:
    if mass is None or pd.isna(mass):
        return "unknown"
    for lo, hi in zip(bands[:-1], bands[1:]):
        if lo <= mass < hi or (hi == bands[-1] and mass == hi):
            return f"{lo:g}-{hi:g}"
    return "below_scope" if mass < bands[0] else "above_scope"


def _primary_structure(g: pd.DataFrame) -> pd.Series:
    """The case's primary accepted form: the most frequent normalized SMILES among its label-certain pool records, then
    pool records, then all resolved records; ties by the string."""
    for mask in (g["query_pool_reason"].isna() & (g["label_reasons"] == ""), g["query_pool_reason"].isna(), g["identity_status"] == "resolved"):
        sub = g[mask & g["normalized_smiles"].notna()]
        if len(sub):
            counts = Counter(sub["normalized_smiles"])
            best = sorted(counts, key=lambda s: (-counts[s], s))[0]
            return sub[sub["normalized_smiles"] == best].iloc[0]
    return g.iloc[0]


def enroll(dataset: dict, common: dict, acq: pd.DataFrame, challenges: pd.DataFrame | None, comp_of, protected_comps: set,
           protected_keys: set):
    """(census of records, census of challenges or None, cases, answers) for one dataset. `comp_of` maps a metric key
    to its global identity group id; `protected_comps` holds the roots of protected identity groups."""
    PROTECTED_KEYS = protected_keys
    ds = dataset["dataset_id"]
    acq = none_for_nan(acq)
    challenges = none_for_nan(challenges) if challenges is not None else None
    lo, hi = common["mass_scope_da"]
    unit = dataset["population_unit"]
    acq = acq.copy()
    acq["component_id"] = [comp_of(k) if s == "resolved" else None for k, s in zip(acq["metric_key"], acq["identity_status"])]
    acq["protected"] = [bool(isinstance(c, str) and c[2:] in protected_comps) or bool(set(k) & PROTECTED_KEYS)
                        for c, k in zip(acq["component_id"], acq["record_keys"])]
    if unit == "challenge":
        ch = challenges.copy()
        ch["component_id"] = [comp_of(k) if s == "resolved" else None for k, s in zip(ch["metric_key"], ch["identity_status"])]
        ch["protected"] = [bool(isinstance(c, str) and c[2:] in protected_comps) or bool(set(k) & PROTECTED_KEYS)
                           for c, k in zip(ch["component_id"], ch["record_keys"])]
        # acquisitions take their challenge's identity group (the scan or spectrum carries the key's structure)
        cmap = dict(zip(ch["challenge_id"], ch["component_id"]))
        acq["component_id"] = acq["challenge_id"].map(cmap)
        pmap = dict(zip(ch["challenge_id"], ch["protected"]))
        acq["protected"] = acq["challenge_id"].map(pmap).fillna(True).astype(bool)
        units = ch
    else:
        units = acq
    # ---- case formation: one case per identity group within the dataset
    resolved = units[(units["identity_status"] == "resolved") & ~units["protected"]]
    cases, answers = [], []
    status_of_comp = {}
    for comp, g in resolved.groupby("component_id", sort=True):
        a = acq[acq["component_id"] == comp] if unit == "challenge" else g
        primary = _primary_structure(a if unit == "record" else _challenge_frame(g, a))
        mass = primary["exact_mass"]
        anchor = min(g["locator"])
        case_id = "ev-" + _h("case", ds, anchor)[:16]
        in_scope = mass is not None and not pd.isna(mass) and lo <= mass <= hi
        pool = a[a["query_pool_reason"].isna()]
        certain = pool[pool["label_reasons"] == ""]
        if unit == "challenge":
            ok_ch, ch_reason = _challenge_eligibility(dataset, common, g, a)
        if not in_scope:
            status = "comparison_outside_mass_scope" if dataset["out_of_scope_policy"] == "comparison_view" else "excluded_outside_mass_scope"
            reason = ("mass_unknown" if mass is None or pd.isna(mass) else f"below_{lo:g}_da" if mass < lo else f"above_{hi:g}_da")
        elif unit == "challenge" and not ok_ch:
            status, reason = "excluded_no_eligible_acquisition", ch_reason
        elif unit == "record" and len(pool) == 0:
            status = "excluded_no_eligible_acquisition"
            reason = "+".join(sorted({r.split(":")[0] for r in a["query_pool_reason"] if isinstance(r, str)}))
        elif unit == "challenge" and len(certain) == 0 and len(pool) > 0:
            status, reason = "enrolled_label_uncertain", ";".join(sorted(set(",".join(pool["label_reasons"]).split(",")) - {""}))
        elif unit == "challenge" and _challenge_label_uncertain(g):
            status, reason = "enrolled_label_uncertain", "challenge_structure_fields_conflict"
        elif unit == "record" and len(certain) == 0:
            status, reason = "enrolled_label_uncertain", ";".join(sorted(set(",".join(pool["label_reasons"]).split(",")) - {""}))
        else:
            status, reason = "enrolled", None
        status_of_comp[comp] = (case_id, status)
        forms = (certain if len(certain) else pool if len(pool) else a)
        forms = forms[forms["normalized_smiles"].notna()] if len(forms) else forms
        if unit == "challenge":
            forms = g[g["normalized_smiles"].notna()]
        for smiles, fg in forms.groupby("normalized_smiles", sort=True):
            answers.append({"case_id": case_id, "dataset_id": ds, "answer_smiles": smiles, "metric_key": fg["metric_key"].iloc[0],
                            "plain_ik14": fg["plain_ik14"].iloc[0], "composition": fg["composition"].iloc[0],
                            "formula": fg["formula"].iloc[0], "exact_mass": float(fg["exact_mass"].iloc[0]), "n_source_records": int(len(fg)),
                            "formal_charge": int(fg["formal_charge"].iloc[0]), "desalted": bool((fg["n_fragments"] > 1).any()),
                            "evidence_routes": ";".join(sorted(set(fg["structure_route"].dropna())))})
        origins = set(pool["query_adduct_origin"].dropna()) if len(pool) else set()
        derived = set(common.get("answer_derived_adduct_origins", ["answer_mass_inference"]))
        conditional = len(pool) > 0 and bool(origins) and origins <= derived and pool["query_adduct_origin"].notna().all()
        cases.append({"case_id": case_id, "dataset_id": ds, "component_id": comp, "enrollment_status": status, "status_reason": reason,
                      "in_primary_denominator": status == "enrolled", "label_group": "label_uncertain" if status == "enrolled_label_uncertain" else
                      ("label_certain" if status == "enrolled" else None),
                      "adduct_condition": (("conditional_" + "+".join(sorted(origins))) if conditional else "+".join(sorted(origins)) or "reported")
                      if len(pool) else "none",
                      "primary_answer_smiles": primary["normalized_smiles"], "primary_metric_key": primary["metric_key"],
                      "formula": primary["formula"], "exact_mass": mass, "mass_band": mass_band(mass, common["mass_bands"]),
                      "formal_charge": primary["formal_charge"], "n_source_units": int(len(g)), "n_acquisitions": int(len(a)),
                      "n_pool_acquisitions": int(len(pool)), "n_label_certain_pool_acquisitions": int(len(certain)),
                      "source_studies": ";".join(sorted(set(a["source_study"]))), "anchor_locator": anchor})
    cases = pd.DataFrame(cases, columns=CASE_COLUMNS)
    answers = pd.DataFrame(answers, columns=ANSWER_COLUMNS)
    # ---- record census: one status per source record (and per challenge)
    case_of = {c: v[0] for c, v in status_of_comp.items()}
    cstat = {c: v[1] for c, v in status_of_comp.items()}

    def record_status(r, challenge_level=False):
        if r.identity_status != "resolved":
            return r.identity_status
        if r.protected:
            return "excluded_protected_identity"
        s = cstat.get(r.component_id)
        if s in ("excluded_outside_mass_scope", "comparison_outside_mass_scope"):
            return s
        if challenge_level:
            return "case_" + str(s)
        if isinstance(r.query_pool_reason, str) and r.query_pool_reason:
            return "not_query_eligible:" + r.query_pool_reason
        if isinstance(r.label_reasons, str) and r.label_reasons:
            return "label_uncertain:" + r.label_reasons
        return "query_eligible"

    acq["case_id"] = acq["component_id"].map(case_of)
    acq["case_status"] = acq["component_id"].map(cstat)
    acq["census_status"] = [record_status(r) for r in acq.itertuples(index=False)]
    if unit == "challenge":
        units = units.copy()
        units["case_id"] = units["component_id"].map(case_of)
        units["case_status"] = units["component_id"].map(cstat)
        units["census_status"] = [record_status(r, True) for r in units.itertuples(index=False)]
        return acq, units, cases, answers
    return acq, None, cases, answers


CASE_COLUMNS = ["case_id", "dataset_id", "component_id", "enrollment_status", "status_reason", "in_primary_denominator", "label_group",
                "adduct_condition", "primary_answer_smiles", "primary_metric_key", "formula", "exact_mass", "mass_band", "formal_charge",
                "n_source_units", "n_acquisitions", "n_pool_acquisitions", "n_label_certain_pool_acquisitions", "source_studies", "anchor_locator"]
ANSWER_COLUMNS = ["case_id", "dataset_id", "answer_smiles", "metric_key", "plain_ik14", "composition", "formula", "exact_mass",
                  "n_source_records", "formal_charge", "desalted", "evidence_routes"]


def _challenge_frame(ch: pd.DataFrame, acq: pd.DataFrame) -> pd.DataFrame:
    """A frame for _primary_structure from challenge rows (every challenge row is a label of its structure)."""
    g = ch.copy()
    g["query_pool_reason"] = None
    g["label_reasons"] = ["structure_fields_conflict" if c else "" for c in g["structure_fields_conflict"]]
    return g


def _challenge_label_uncertain(ch: pd.DataFrame) -> bool:
    return bool(ch["structure_fields_conflict"].all() or ch["source_inchikey_conflict"].all())


def _challenge_eligibility(dataset: dict, common: dict, ch: pd.DataFrame, acq: pd.DataFrame) -> tuple[bool, str | None]:
    """Challenge-level eligibility. CASMI 2022: a key row in a competition adduct is eligible whatever its scan matching
    gives (a failed extraction stays in the denominator). CASMI 2017: no adduct is supplied; a challenge is eligible
    when its measured precursor is consistent with a unique competition adduct of the answer (conditional), or when the
    precursor itself could not be extracted (kept as an acquisition failure)."""
    comp = set(common["competition_adducts"])
    if dataset["adduct_mode"] == "reported":
        if ch["adduct_reported"].isin(comp).any():
            return True, None
        return False, "key_adduct_not_competition:" + ";".join(sorted(set(ch["adduct_text"].dropna())))
    if (acq["query_pool_reason"].isna()).any():
        return True, None
    if (acq["query_pool_reason"] == "precursor_missing").any():
        return True, "acquisition_failure_precursor_unresolved"
    return False, "no_competition_adduct_consistent_with_measured_precursor:" + "+".join(
        sorted({r.split(":")[0] for r in acq["query_pool_reason"] if isinstance(r, str)}))
