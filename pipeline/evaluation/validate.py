"""Validate a finished evaluation build (pipeline/evaluation/README.md, "Validation").

  /home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/validate.py --build build/evaluation/_builds/<hash>.json \
        [--rebuild build/evaluation_rebuild/_builds/<hash>.json] --inputs INPUTS.json [--pipeline-check] [--index DIR] \
        [--out build/evaluation/_validation]

Checks: (0) twins: no kept reference subset row is a recorded twin of its case's query-pool acquisitions (every bundle),
or a copy of one under a separately written stricter test; solutions parse and score 1.0/0.0 under the pinned organiser score; every answer-dependent selection is
recorded; (1) a second build from the same inputs reproduces every file's content digest; (2) no protected identity or
alias reaches any population, answer, attached record or identity manifest; (3) one fold and one scaffold group per
identity group across every dataset, CASMI groups only in external_check (molecule and scaffold folds); (4) the query views nest and match their selection rows, and the standard and
conditional variants hold the same spectra; (5) every source record and challenge has exactly one census status and
every identity group one case; (6) query files hold exactly the competition schema and no answer, key, formula or
label, answer-derived adducts only in __conditional_adducts files; precursors trace to measured source values (CASMI 2022 scans, CASMI 2017 MS1 extraction); (7) every enrolled
case stays in the population and in the view histograms whether or not a spectrum survived; (8) optionally, the
pipeline's spectra step and enumerator (and run.py on the small datasets) read every default query file. Writes a sealed report.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import BUILD_OUT, DATASETS, QUERY_COLUMNS, ROOT  # noqa: E402
from pipeline.evaluation.identity import load_protected  # noqa: E402
from pipeline.evaluation.provenance import ImmutableDir, content_digests, runtime, utc_now  # noqa: E402

PY = "/home/dean/mass-spec/.venv/bin/python"


def read(d: Path, rel: str) -> pd.DataFrame:
    return pq.read_table(d / rel).to_pandas()


def check_determinism(a: dict, b: dict) -> dict:
    out = {"compared": {}, "mismatches": []}
    pairs = [(d, Path(a["dataset_dirs"][d]), Path(b["dataset_dirs"][d])) for d in DATASETS] + [("_global", Path(a["global_dir"]), Path(b["global_dir"]))]
    for name, x, y in pairs:
        cx, cy = content_digests(x), content_digests(y)
        out["compared"][name] = len(cx)
        for k in sorted(set(cx) | set(cy)):
            if cx.get(k) != cy.get(k):
                out["mismatches"].append(f"{name}/{k}")
    out["identical_definition_hashes"] = a["definitions"] == b["definitions"]
    out["passes"] = not out["mismatches"] and out["identical_definition_hashes"]
    return out


def check_protected(dirs: dict, gdir: Path, protected: set) -> dict:
    out = {}
    for d, p in dirs.items():
        ans = read(p, "answers.parquet")
        idx = read(p, "manifests/identity_exclusion.parquet")
        acq = read(p, "acquisitions.parquet")
        cen = read(p, "census_records.parquet")
        live = cen[cen["case_id"].notna()]
        live_keys = {k for v in live["record_keys"].dropna() for k in str(v).split(";") if k}
        out[d] = {"answer_keys": int(len(set(ans["metric_key"]) & protected)), "answer_plain_keys": int(len(set(ans["plain_ik14"]) & protected)),
                  "identity_manifest_keys": int(len(set(idx["key"]) & protected)),
                  "attached_record_keys": int(len(live_keys & protected)),
                  "attached_records_marked_protected": int(acq["protected"].astype(bool).sum())}
    reg = read(gdir, "identity_registry.parquet")
    prot_groups = set(reg.loc[reg["protected_group"], "component_id"])
    out["_global"] = {f"{name}_rows_in_protected_groups": int(read(gdir, name + ".parquet")["component_id"].isin(prot_groups).sum())
                      for name in ("identity_groups", "source_groups", "source_held_out_exclusions", "combined_population", "answer_scaffolds")}
    out["passes"] = all(v == 0 for x in out.values() for v in x.values())
    return out


def check_folds(dirs: dict, gdir: Path) -> dict:
    groups = read(gdir, "identity_groups.parquet").set_index("component_id")
    bad, n = [], 0
    seen = {}
    for d, p in dirs.items():
        s = read(p, "splits.parquet")
        for r in s.itertuples(index=False):
            if not isinstance(r.fold, str):
                continue
            n += 1
            prev = seen.setdefault(r.component_id, (r.fold, r.scaffold_group_id))
            if prev != (r.fold, r.scaffold_group_id) or groups.at[r.component_id, "fold"] != r.fold:
                bad.append((d, r.case_id))
    ans_keys = {}
    for d, p in dirs.items():
        a = read(p, "answers.parquet")
        pop = read(p, "population.parquet")[["case_id", "component_id"]]
        a = a.merge(pop, on="case_id")
        for k, c in zip(a["metric_key"], a["component_id"]):
            ans_keys.setdefault(k, set()).add(c)
    split_keys = {k: v for k, v in ans_keys.items() if len(v) > 1}
    folds = Counter(groups["fold"])
    ext = groups[groups["fold"] == "external_check"]
    ext_scaffold_not_external = int((ext["scaffold_fold"] != "external_check").sum())
    dev_scaffold_external = int(((groups["fold"] != "external_check") & (groups["scaffold_fold"] == "external_check")).sum())
    casmi_groups = set()
    for d in ("casmi2022_transfer", "casmi2017"):
        pop = read(dirs[d], "population.parquet")
        casmi_groups |= set(pop.loc[pop["enrollment_status"].isin(["enrolled", "enrolled_label_uncertain", "comparison_outside_mass_scope"]), "component_id"])
    casmi_in_dev = int(groups.loc[groups.index.isin(casmi_groups), "fold"].ne("external_check").sum())
    return {"case_rows_checked": n, "inconsistent_assignments": bad[:20], "n_inconsistent": len(bad),
            "answer_keys_in_several_groups": len(split_keys), "casmi_groups_in_development_folds": casmi_in_dev,
            "external_groups_with_ordinary_scaffold_fold": ext_scaffold_not_external, "development_groups_with_external_scaffold_fold": dev_scaffold_external,
            "groups_by_fold": dict(folds),
            "passes": not bad and not split_keys and casmi_in_dev == 0 and ext_scaffold_not_external == 0 and dev_scaffold_external == 0}


def check_views(dirs: dict, common: dict) -> dict:
    views = common["query_views"]
    out = {}
    for d, p in dirs.items():
        sel = read(p, "query_selection.parquet")
        res = {"cases": 0, "nest_violations": 0, "size_violations": 0, "file_mismatches": [], "conditional_mismatches": []}
        o = sel[sel["ordinary"]] if len(sel) else sel
        for case, g in o.groupby("case_id"):
            res["cases"] += 1
            prev = set()
            for v, k in sorted(views.items(), key=lambda kv: kv[1]):  # by size: the stored definition has sorted keys
                cur = set(g[g["view"] == v]["acquisition_id"])
                if not prev <= cur:
                    res["nest_violations"] += 1
                if len(cur) > k:
                    res["size_violations"] += 1
                prev = cur
        acq = read(p, "acquisitions.parquet")[["acquisition_id", "spectrum_id", "case_id"]]
        status = read(p, "population.parquet").set_index("case_id")["enrollment_status"]
        for v in views:
            f = p / "queries" / f"{v}.parquet"
            if not f.exists():
                continue
            q = pq.read_table(f).to_pandas()
            want = o[(o["view"] == v) & o["case_id"].map(status).eq("enrolled")].merge(acq, on=["acquisition_id", "case_id"])
            if set(zip(q["molecule_id"], q["spectrum_id"])) != set(zip(want["case_id"], want["spectrum_id"])):
                res["file_mismatches"].append(v)
            fc = p / "queries" / f"{v}__conditional_adducts.parquet"
            if fc.exists():
                qc = pq.read_table(fc).to_pandas()
                if list(qc["spectrum_id"]) != list(q["spectrum_id"]) or list(qc["precursor_mz"]) != list(q["precursor_mz"]):
                    res["conditional_mismatches"].append(v)
        res["passes"] = not (res["nest_violations"] or res["size_violations"] or res["file_mismatches"] or res["conditional_mismatches"])
        out[d] = res
    out["passes"] = all(v["passes"] for v in out.values())
    return out


# Independent counts: data/README.md (1,184 enveda-np-examples rows), the six-source audit (290 plant rows, 61,179 public
# records), the CASMI 2022 mapping record results/clean/casmi2022_mapping.json (6,153 kept scans), the 243 CASMI 2017
# challenges; GNPS is recounted from train.parquet by expected_gnps_rows.
EXPECTED_RECORDS = {"enveda_natural_products": 1184, "timsbench_plant_standards": 290, "public_natural_products": 61179,
                    "casmi2022_transfer": 6153, "casmi2017": 243}


def expected_gnps_rows(train_path) -> int:
    from clean.instruments import instrument_class
    t = pq.read_table(train_path, columns=["ingest_lib", "instrument_type"]).to_pandas()
    g = t[t["ingest_lib"] == "gnps"]
    cls = {s: instrument_class(s) for s in g["instrument_type"].dropna().unique()}
    return int(g["instrument_type"].map(cls).eq("timsTOF").sum())


def check_accounting(dirs: dict, gnps_expected: int | None = None) -> dict:
    out = {}
    expected = dict(EXPECTED_RECORDS, **({"gnps_timstof_stress": gnps_expected} if gnps_expected else {}))
    for d, p in dirs.items():
        cen = read(p, "census_records.parquet")
        pop = read(p, "population.parquet")
        summ = json.loads((p / "summary.json").read_text())
        res = {"records": int(len(cen)), "records_without_status": int(cen["census_status"].isna().sum()),
               "duplicate_record_ids": int(cen["acquisition_id"].duplicated().sum()), "cases": int(len(pop)),
               "duplicate_cases": int(pop["case_id"].duplicated().sum()), "cases_per_group_max": int(pop.groupby("component_id").size().max()) if len(pop) else 0}
        unresolved_or_protected = cen["census_status"].str.startswith(("unresolved", "excluded_protected"))
        attached = cen[~unresolved_or_protected]
        res["live_records_without_case"] = int(attached["case_id"].isna().sum())
        if d in expected:
            res["expected_source_records"] = expected[d]
        if (p / "census_challenges.parquet").exists():
            ch = read(p, "census_challenges.parquet")
            res["challenges"] = int(len(ch))
            res["challenges_without_status"] = int(ch["census_status"].isna().sum())
            res["expected_challenges"] = {"casmi2022_transfer": 500, "casmi2017": 243}[d]
        res["status_counts"] = summ["cases_by_status"]
        ok = res["records_without_status"] == 0 and res["duplicate_record_ids"] == 0 and res["duplicate_cases"] == 0 and \
            res["cases_per_group_max"] <= 1 and res["live_records_without_case"] == 0
        if "expected_source_records" in res:
            ok &= res["records"] == res["expected_source_records"]
        if "challenges" in res:
            ok &= res["challenges"] == res["expected_challenges"] and res["challenges_without_status"] == 0
        res["passes"] = bool(ok)
        out[d] = res
    out["passes"] = all(v["passes"] for v in out.values())
    return out


def check_leakage(dirs: dict) -> dict:
    out = {}
    for d, p in dirs.items():
        ans = read(p, "answers.parquet")
        pop = read(p, "population.parquet")
        forbidden = set(ans["answer_smiles"]) | set(ans["metric_key"]) | set(ans["plain_ik14"]) | set(ans["formula"])
        res = {"files": 0, "schema_violations": [], "forbidden_string_hits": 0, "molecule_ids_not_cases": 0, "ids_containing_keys": 0}
        acq = read(p, "acquisitions.parquet")
        for f in sorted((p / "queries").glob("*.parquet")):
            res["files"] += 1
            t = pq.read_table(f)
            if t.schema.names != QUERY_COLUMNS:
                res["schema_violations"].append(f.name)
            q = t.to_pandas()
            for c in ("molecule_id", "spectrum_id", "adduct", "ionization_mode", "instrument_type", "collision_energy_orig", "collision_energy_orig_units"):
                vals = set(q[c].dropna().astype(str))
                res["forbidden_string_hits"] += len(vals & forbidden)
            ids = set(q["molecule_id"])
            if "source_bundles" not in f.name:
                res["molecule_ids_not_cases"] += len(ids - set(pop["case_id"]))
            keys14 = {k for k in forbidden if isinstance(k, str) and len(k) == 14}
            res["ids_containing_keys"] += sum(1 for i in ids | set(q["spectrum_id"]) if any(k in i for k in keys14))
        # adducts inferred from the answer appear only in the __conditional_adducts files
        derived_std, derived_cond_missing = 0, 0
        origin = dict(zip(acq["spectrum_id"], acq["query_adduct_origin"]))
        for f in sorted((p / "queries").glob("*.parquet")):
            q = pq.read_table(f, columns=["spectrum_id", "adduct"]).to_pandas()
            der = q["spectrum_id"].map(origin).isin(["answer_mass_inference"])
            if "__conditional_adducts" in f.name:
                derived_cond_missing += int((der & q["adduct"].isna()).sum())
            else:
                derived_std += int((der & q["adduct"].notna()).sum())
        res["answer_derived_adducts_in_standard_files"] = derived_std
        res["answer_derived_adducts_missing_from_conditional_files"] = derived_cond_missing
        if d == "casmi2022_transfer":  # the key's organiser-recorded adducts are given, as the competition gives adducts
            q = pq.read_table(p / "queries" / "up_to_16_spectra.parquet", columns=["adduct"]).to_pandas()
            res["casmi2022_query_rows_without_adduct"] = int(q["adduct"].isna().sum())
        # precursors trace to source values: the query precursor is the acquisition's recorded value
        f = p / "queries" / "up_to_16_spectra.parquet"
        if f.exists():
            q = pq.read_table(f).to_pandas().merge(acq[["spectrum_id", "precursor_text", "isotope_labelled", "adapter"]], on="spectrum_id")
            res["query_precursor_differs_from_source_text"] = int(sum(1 for v, s in zip(q["precursor_mz"], q["precursor_text"])
                                                                    if s is None or abs(float(v) - float(s)) > 1e-9))
            res["query_spectra_of_isotope_labelled_structures"] = int(q["isotope_labelled"].astype(bool).sum())
            if d == "casmi2022_transfer":
                ch = read(p, "census_challenges.parquet")[["challenge_id", "key_precursor_mz"]]
                m = q.merge(acq[["spectrum_id", "challenge_id"]], on="spectrum_id").merge(ch, on="challenge_id")
                res["casmi2022_query_precursor_equals_key_theoretical"] = int(((m["precursor_mz"] - m["key_precursor_mz"]).abs() < 1e-6).sum())
            if d == "casmi2017":
                ext = read(p, "casmi2017_ms1_precursor_extraction.parquet")[["challenge_id", "precursor_mz"]].rename(columns={"precursor_mz": "ms1"})
                m = q.merge(acq[["spectrum_id", "challenge_id"]], on="spectrum_id").merge(ext, on="challenge_id", how="left")
                first = m[m["ms1"].notna()]
                res["casmi2017_first_group_queries"] = int(len(first))
                res["casmi2017_first_group_precursor_not_from_ms1"] = int((first["precursor_mz"].round(4) != first["ms1"].round(4)).sum())
        res["passes"] = not res["schema_violations"] and res["forbidden_string_hits"] == 0 and res["molecule_ids_not_cases"] == 0 and \
            res["ids_containing_keys"] == 0 and res.get("query_precursor_differs_from_source_text", 0) == 0 and \
            res.get("query_spectra_of_isotope_labelled_structures", 0) == 0 and \
            res.get("casmi2022_query_precursor_equals_key_theoretical", 0) == 0 and res.get("casmi2017_first_group_precursor_not_from_ms1", 0) == 0 and \
            res["answer_derived_adducts_in_standard_files"] == 0 and res["answer_derived_adducts_missing_from_conditional_files"] == 0 and \
            res.get("casmi2022_query_rows_without_adduct", 0) == 0
        out[d] = res
    out["passes"] = all(v["passes"] for v in out.values())
    return out


def check_failures(dirs: dict, common: dict) -> dict:
    out = {}
    for d, p in dirs.items():
        pop = read(p, "population.parquet")
        summ = json.loads((p / "summary.json").read_text())
        enrolled = pop[pop["enrollment_status"] == "enrolled"]
        failed = enrolled[enrolled["query_failure"].notna()]
        v = summ["views"].get(common["default_query_view"], {})
        res = {"enrolled": int(len(enrolled)), "enrolled_with_query_failure": int(len(failed)),
               "failure_reasons": dict(Counter(failed["query_failure"].str.split(":").str[0])),
               "default_view_cases": v.get("primary_cases"), "default_view_cases_without_spectrum": v.get("cases_without_spectrum")}
        res["passes"] = res["default_view_cases"] in (None, res["enrolled"]) and (res["default_view_cases_without_spectrum"] or 0) >= len(failed)
        out[d] = res
    out["passes"] = all(v["passes"] for v in out.values())
    return out


def _organiser_peaks(mz, it, pm, above=2.0):
    """The organiser's query rule, written out here so the recheck shares no code with the builder's copy test."""
    import numpy as np
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= pm + above)
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz, kind="stable")
    return (mz[o], it[o] / it[o].max()) if len(mz) else (mz, it)


def _cut(mz, it, limit):
    keep = mz <= limit
    mz, it = mz[keep], it[keep]
    return (mz, it / it.max()) if len(mz) else (mz, it)


def _share_matched(xm, xi, ym, yi, mz_tol, it_tol):
    import numpy as np
    s = xi >= 0.05
    if s.sum() < 3:
        return None
    hits = 0
    for m, i in zip(xm[s], xi[s]):
        j = np.flatnonzero(np.abs(ym - m) <= mz_tol)
        hits += bool(len(j) and np.any(np.abs(yi[j] - i) <= it_tol))
    return hits / s.sum()


def _greedy_cosine(xm, xi, ym, yi, tol):
    import numpy as np
    pairs = []
    for i, m in enumerate(xm):
        lo, hi = np.searchsorted(ym, m - tol), np.searchsorted(ym, m + tol, side="right")
        pairs += [(xi[i] * yi[j], i, j) for j in range(lo, hi)]
    pairs.sort(reverse=True)
    ua, ub, num = set(), set(), 0.0
    for v, i, j in pairs:
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); num += v
    den = float(np.sqrt((xi ** 2).sum() * (yi ** 2).sum()))
    return (num / den if den else 0.0), len(ua)


def strict_copy(a, b) -> bool:
    """An independent copy test (stricter than the builder's): precursors within 0.01 Da; peaks below the lower
    precursor + 1.5 Da, renormalized; either at least 90% of each spectrum's peaks at >= 5% (at least 3 of them) matched
    within 1.1 mDa and 0.006 intensity, or a greedy cosine within 0.005 Da of at least 0.995 over at least 5 pairs with
    90% of each spectrum's >= 5% peaks matched in m/z."""
    (apm, am, ai), (bpm, bm, bi) = a, b
    if apm is None or bpm is None or abs(apm - bpm) > 0.01:
        return False
    lim = min(apm, bpm) + 1.5
    am, ai = _cut(am, ai, lim)
    bm, bi = _cut(bm, bi, lim)
    if len(am) == 0 or len(bm) == 0:
        return False
    fa, fb = _share_matched(am, ai, bm, bi, 0.0011, 0.006), _share_matched(bm, bi, am, ai, 0.0011, 0.006)
    if fa is not None and fb is not None and min(fa, fb) >= 0.9:
        return True
    cs, n = _greedy_cosine(am, ai, bm, bi, 0.005)
    if cs < 0.995 or n < 5:
        return False
    ma, mb = _share_matched(am, ai, bm, bi, 0.005, 1.0), _share_matched(bm, bi, am, ai, 0.005, 1.0)
    return ma is not None and mb is not None and min(ma, mb) >= 0.9


def _twin_case(task):
    """(case, [(acquisition, library row)] copies under strict_copy) for one case's pool spectra and kept rows."""
    case, spectra, rows = task
    hits = []
    for row, b in rows:
        for aid, a in spectra:
            if strict_copy(a, b):
                hits.append((aid, row))
                break
    return case, hits


def check_twins(dirs: dict, combined_path: str, common: dict, processes: int = 16) -> dict:
    """No reference kept in a reference_limit subset is a recorded twin of any acquisition in its case's query pool
    (every bundle: the source-bundle files carry them all), and none is a copy of one under strict_copy, a test written
    here (the organiser's query rule on the stored raw peaks against the library row) that shares no code with the
    builder's; the per-case counts add up."""
    import numpy as np
    from multiprocessing import get_context
    from pipeline.evaluation.exposure import library_spectra
    out = {}
    for d, p in dirs.items():
        rs = read(p, "manifests/reference_subsets.parquet")
        tw = read(p, "manifests/acquisition_twins.parquet")
        acq = read(p, "acquisitions.parquet")
        pk = read(p, "acquisition_peaks.parquet").set_index("acquisition_id")
        pop = read(p, "population.parquet")
        pooled = acq[acq["in_case_pool"].astype(bool)]
        res = {"subset_rows": int(len(rs)), "pool_acquisitions": int(len(pooled)), "kept_rows_that_are_twins": 0, "kept_rows_copies_on_recheck": 0,
               "count_mismatches": int(((pop["n_target_references"] - pop["n_target_reference_twins_removed"]) != pop["n_target_references_surviving"]).sum())}
        examples = []
        if len(rs):
            ot = tw[tw["acquisition_id"].isin(set(pooled["acquisition_id"]))]
            twin_pairs = set(zip(ot["case_id"], ot["library_row"]))
            res["kept_rows_that_are_twins"] = int(sum((c, r) in twin_pairs for c, r in zip(rs["case_id"], rs["library_row"])))
            lib = library_spectra(combined_path, set(rs["library_row"]))
            by_case = rs.groupby("case_id")["library_row"].apply(list).to_dict()
            tasks = []
            for case, g in pooled.groupby("case_id", sort=True):
                rows = [(int(r), lib[r]) for r in by_case.get(case, []) if r in lib]
                if not rows:
                    continue
                spectra = []
                for r in g.itertuples(index=False):
                    if r.acquisition_id not in pk.index or r.precursor_mz is None or np.isnan(r.precursor_mz):
                        continue
                    am, ai = _organiser_peaks(pk.at[r.acquisition_id, "mz"], pk.at[r.acquisition_id, "intensity"], float(r.precursor_mz))
                    if len(am):
                        spectra.append((r.acquisition_id, (float(r.precursor_mz), am, ai)))
                if spectra:
                    tasks.append((case, spectra, rows))
            with get_context("spawn").Pool(processes) as pool:
                found = pool.map(_twin_case, tasks, chunksize=4)
            n = 0
            for case, hits in found:
                n += len(hits)
                for aid, row in hits:
                    if len(examples) < 10:
                        examples.append({"case_id": case, "acquisition_id": aid, "library_row": row})
            res["kept_rows_copies_on_recheck"] = n
        res["copy_examples"] = examples
        res["link_counts"] = dict(Counter(tw["link"]))
        res["passes"] = res["kept_rows_that_are_twins"] == 0 and res["kept_rows_copies_on_recheck"] == 0 and res["count_mismatches"] == 0
        out[d] = res
    out["passes"] = all(v["passes"] for v in out.values())
    return out


def check_solutions(dirs: dict) -> dict:
    """Each solution*.csv parses as the organiser's solution, holds one row per case of its group, and the pinned score
    gives 1.0 to a submission of each case's last accepted answer read from answers.parquet and 0.0 to a submission of
    ethanol."""
    from pipeline.evaluation.organizer_identity import score
    out = {}
    groups = {"solution.csv": "enrolled", "solution__label_uncertain.csv": "enrolled_label_uncertain",
              "solution__comparison_outside_mass_scope.csv": "comparison_outside_mass_scope"}
    for d, p in dirs.items():
        pop = read(p, "population.parquet")
        res = {}
        for name, st in groups.items():
            f = p / name
            if not f.exists():
                continue
            sol = pd.read_csv(f)
            want = set(pop.loc[pop["enrollment_status"] == st, "case_id"])
            # the perfect submission comes from answers.parquet, not from the solution file under test
            ans = read(p, "answers.parquet")
            first = ans[ans["case_id"].isin(set(sol["molecule_id"]))].sort_values(["case_id", "answer_smiles"]).groupby("case_id")["answer_smiles"].last()
            perfect = pd.DataFrame({"molecule_id": sol["molecule_id"], "smiles": sol["molecule_id"].map(first)})
            wrong = pd.DataFrame({"molecule_id": sol["molecule_id"], "smiles": "CCO"})
            res[name] = {"rows": int(len(sol)), "cases": len(want), "multi_answer_rows": int(sol["smiles"].str.contains(",").sum()),
                         "ids_match": set(sol["molecule_id"]) == want, "perfect_score": score(sol, perfect, "molecule_id"),
                         "ethanol_score": score(sol, wrong, "molecule_id")}
        ok = all(v["ids_match"] and v["perfect_score"] == 1.0 and v["ethanol_score"] == 0.0 for v in res.values())
        out[d] = {**res, "passes": bool(ok and res)}
    out["passes"] = all(v["passes"] for v in out.values())
    return out


def check_selection_dependencies(dirs: dict, defs: dict) -> dict:
    """Every answer-dependent selection is recorded on the acquisition it affects."""
    out = {}
    for d, p in dirs.items():
        acq = read(p, "acquisitions.parquet")
        dep = acq["selection_dependency"].fillna("")
        res = {}
        lab = acq["label_reasons"].fillna("").str.contains("precursor_label_mass_inconsistent")
        res["answer_mass_check_removals"] = int(lab.sum())
        res["answer_mass_check_removals_unrecorded"] = int((lab & ~dep.str.contains("label mass check")).sum())
        if defs[d]["adduct_mode"] != "reported":
            pool = acq["in_case_pool"].astype(bool)
            res["conditional_pool_acquisitions_unrecorded"] = int((pool & ~dep.str.contains("answer_mass_adduct_inference")).sum())
        if d == "casmi2022_transfer":
            res["scans_without_key_matching_dependency"] = int((~dep.str.contains("answer_key_mz_rt_scan_matching")).sum())
            res["scans_without_key_adduct_dependency"] = int((~dep.str.contains("organiser_answer_key_adduct")).sum())
            res["scans_with_key_adduct_origin_not_recorded"] = int((acq["adduct_origin"] != "organiser_answer_key").sum())
        res["passes"] = all(v == 0 for k, v in res.items() if k.endswith("unrecorded") or k.startswith("scans_with"))
        out[d] = res
    out["passes"] = all(v["passes"] for v in out.values())
    return out


def pipeline_check(dirs: dict, common: dict, index: str | None, workdir: Path, reference: str | None = None) -> dict:
    """Run the spectra step (the query files are raw, in the competition's form) and the enumerator on every default query
    file (standard and conditional), and run.py end to end on the small datasets when an index is given (the formula-only set, with the
    reference file beside the index unless `reference` names one). Reads no answer; records only that the stages read
    the files and their counts."""
    out = {}
    view = common["default_query_view"]
    for d, p in dirs.items():
        for f in sorted((p / "queries").glob(f"{view}*.parquet")):
            if "source_bundles" in f.name:
                continue
            o = workdir / d / f.stem / "formula"
            t0 = time.time()
            r = subprocess.run([PY, "-I", str(ROOT / "pipeline/spectra/stage.py"), "--spectra", str(f), "--state", "raw",
                                "--out", str(workdir / d / f.stem / "spectra")], capture_output=True, text=True)
            if r.returncode == 0:
                r = subprocess.run([PY, "-I", str(ROOT / "pipeline/formula/stage.py"), "--spectra", str(workdir / d / f.stem / "spectra"),
                                    "--out", str(o), "--processes", "16"], capture_output=True, text=True)
            rec = {}
            if r.returncode == 0:
                mol = pq.read_table(o / "molecules.parquet").to_pandas()
                q = pq.read_table(f).to_pandas()
                rec = {"molecules_in_file": int(q["molecule_id"].nunique()), "molecules_out": int(len(mol)),
                       "spectra_in_file": int(len(q)), "spectra_usable": int(mol["n_spectra"].sum()), "spectra_dropped": int(mol["n_dropped"].sum()),
                       "molecules_without_usable_spectrum": int((mol["n_spectra"] == 0).sum())}
            out[f"{d}/{f.name}"] = {"returncode": r.returncode, "seconds": round(time.time() - t0, 1), **rec,
                                    "stderr_tail": r.stderr[-400:] if r.returncode else None}
    if index:
        reference = reference or str(Path(index).parents[1] / "isomer_rank" / "reference")
        for d, name in (("enveda_natural_products", f"{view}.parquet"), ("casmi2017", f"{view}__conditional_adducts.parquet"),
                        ("timsbench_plant_standards", f"{view}__conditional_adducts.parquet")):
            f = dirs[d] / "queries" / name
            if not f.exists():
                continue
            o = workdir / d / "run"
            t0 = time.time()
            r = subprocess.run([PY, "-I", str(ROOT / "pipeline/run.py"), "--spectra", str(f), "--spectra-state", "raw", "--out", str(o),
                                "--index", index, "--reference", reference, "--weights", "formula-only", "--processes", "16"],
                               capture_output=True, text=True)
            rec = {}
            if r.returncode == 0:
                rj = json.loads((o / "formula_to_isomer" / "record.json").read_text())
                rank = o / "isomer_rank" / "record.json"
                rec = {"record_counts": rj.get("counts"),
                       "ranking_counts": json.loads(rank.read_text()).get("counts") if rank.exists() else None}
            out[f"run.py:{d}/{name}"] = {"returncode": r.returncode, "seconds": round(time.time() - t0, 1), **rec,
                                         "stderr_tail": r.stderr[-400:] if r.returncode else None}
    out_ok = all(v["returncode"] == 0 and v.get("molecules_in_file", 0) == v.get("molecules_out", 0) for k, v in out.items() if not k.startswith("run.py"))
    return {"runs": out, "passes": out_ok and all(v["returncode"] == 0 for v in out.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", required=True)
    ap.add_argument("--rebuild", default=None)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--pipeline-check", action="store_true")
    ap.add_argument("--index", default=None)
    ap.add_argument("--reference", default=None, help="the ranking stage's reference directory (default: beside --index)")
    ap.add_argument("--out", default=str(BUILD_OUT.parent / "evaluation_validation"), help="the reports (default %(default)s: beside the build, which is a read-only shared input)")
    a = ap.parse_args()
    build = json.loads(Path(a.build).read_text())
    inputs = json.loads(Path(a.inputs).read_text())
    dirs = {d: Path(build["dataset_dirs"][d]) for d in DATASETS}
    gdir = Path(build["global_dir"])
    common = json.loads((gdir / "definitions.json").read_text())["common"]
    protected = set(load_protected(Path(inputs["frozen_dir"]))["keys"])
    report = {"build_hash": build["build_hash"], "created_utc": utc_now(), "runtime": runtime()}
    if a.rebuild:
        report["determinism"] = check_determinism(build, json.loads(Path(a.rebuild).read_text()))
    report["protected_exclusion"] = check_protected(dirs, gdir, protected)
    report["fold_consistency"] = check_folds(dirs, gdir)
    report["nested_views"] = check_views(dirs, common)
    report["source_accounting"] = check_accounting(dirs, expected_gnps_rows(inputs["competition_train"]))
    report["answer_leakage"] = check_leakage(dirs)
    report["enrolled_failures"] = check_failures(dirs, common)
    defs = json.loads((gdir / "definitions.json").read_text())["datasets"]
    report["twins_and_reference_subsets"] = check_twins(dirs, inputs["cleaned_library"], common)
    report["solutions"] = check_solutions(dirs)
    report["selection_dependencies"] = check_selection_dependencies(dirs, defs)
    if a.pipeline_check:
        with tempfile.TemporaryDirectory(dir=str(BUILD_OUT.parent)) as tmp:
            report["pipeline_compatibility"] = pipeline_check(dirs, common, a.index, Path(tmp), a.reference)
    report["passes"] = {k: v.get("passes") for k, v in report.items() if isinstance(v, dict) and "passes" in v}
    out = ImmutableDir(Path(a.out) / build["build_hash"]).open()
    out.write_json("report.json", report)
    out.seal({"kind": "evaluation_validation", "build": a.build, "rebuild": a.rebuild})
    print(json.dumps(report["passes"], indent=1))


if __name__ == "__main__":
    main()
