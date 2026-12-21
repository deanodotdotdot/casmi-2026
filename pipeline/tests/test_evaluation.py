"""The evaluation-dataset builder (pipeline/evaluation): identity semantics against the pinned organiser extraction,
protected exclusion through aliases, the CASMI 2017 MS1 precursor rule, label-free query processing, the nested
coverage order, enrollment statuses with failures kept, global fold consistency, the query schema and immutable
outputs. Synthetic records only; no production data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.evaluation import QUERY_COLUMNS
from pipeline.evaluation import enrollment as EN
from pipeline.evaluation import splits as SP
from pipeline.evaluation import views as VW
from pipeline.evaluation.identity import InchikeyResolver, UnionFind, resolve_many, resolve_one
from pipeline.evaluation.organizer_identity import canonicalize_smiles_to_ik14, heavy_atom_composition
from pipeline.evaluation.provenance import ImmutableDir, table_digest
from pipeline.evaluation.sources import decimals_of_text, new_record, peaks_fields
from pipeline.evaluation.sources.casmi2017 import charge_sign, extract_ms1_precursor

COMMON = json.loads((__import__("pipeline.evaluation", fromlist=["DEFINITIONS"]).DEFINITIONS / "common.json").read_text())
SMILES = ["CCO", "OC(=O)c1ccccc1", "Oc1ccncc1", "O=c1cc[nH]cc1", "C[C@H](N)C(=O)O", "[Na+].[O-]C(=O)c1ccccc1",
          "C[N+](C)(C)CC(=O)[O-]", "not a smiles", "", "c1ccccc1O"]


def test_organizer_identity_matches_the_archived_extraction():
    organizer = pytest.importorskip("benchmark.competition.organizer")
    for s in SMILES:
        assert canonicalize_smiles_to_ik14(s) == organizer.canonicalize_smiles_to_ik14(s)
        assert heavy_atom_composition(s) == organizer.heavy_atom_composition(s)


def test_tautomers_share_the_metric_key_and_salts_are_desalted():
    a, b = resolve_one("Oc1ccncc1"), resolve_one("O=c1cc[nH]cc1")
    assert a["metric_key"] == b["metric_key"]
    salt = resolve_one("[Na+].[O-]C(=O)c1ccccc1")
    assert salt["n_fragments"] == 2 and salt["raw_ik14"] and salt["raw_ik14"] != salt["plain_ik14"]
    assert resolve_one("not a smiles") is None
    assert set(resolve_many(["CCO", "CCO ", "", None])) == {"CCO"}


def test_alias_graph_connects_keys_and_protection_reaches_the_whole_group():
    uf = UnionFind()
    uf.union("AAAA", "BBBB")  # structure 1: metric AAAA, plain BBBB
    uf.union("CCCC", "BBBB")  # structure 2 drawn differently: metric CCCC, plain BBBB
    uf.union("DDDD", "DDDD")
    comps = uf.components()
    assert comps["AAAA"] == comps["CCCC"] == "g_AAAA" and comps["DDDD"] == "g_DDDD"
    frame = pd.DataFrame({"record_keys": [["CCCC", "BBBB"], ["DDDD"], ["EEEE", "DDDD"]], "identity_status": ["resolved"] * 3,
                          "metric_key": ["CCCC", "DDDD", "EEEE"]})
    uf.union("EEEE", "EEEE")
    pcomps, n = EN.protected_components([frame], uf, {"AAAA"})
    assert uf.find("CCCC") in pcomps and uf.find("DDDD") not in pcomps and n == 0
    # a conflicting source key equal to a protected key protects that record's group too (no bypass by a new id)
    pcomps, n = EN.protected_components([frame], uf, {"AAAA", "DDDD"})
    assert uf.find("EEEE") in pcomps and n == 2


def test_inchikey_resolver_is_exact_and_refuses_ambiguity():
    r = InchikeyResolver([("AAAAAAAAAAAAAA-BBBBBBBBBB-N", "CCO", "K1"), ("AAAAAAAAAAAAAA-CCCCCCCCCC-N", "CCO", "K1"),
                          ("ZZZZZZZZZZZZZZ-BBBBBBBBBB-N", "CCN", "K2"), ("ZZZZZZZZZZZZZZ-CCCCCCCCCC-N", "CCC", "K3")])
    assert r.lookup("AAAAAAAAAAAAAA-DDDDDDDDDD-N") == ("CCO", "inchikey_first_block_unique")
    assert r.lookup("ZZZZZZZZZZZZZZ-BBBBBBBBBB-N") == ("CCN", "inchikey_full_exact")
    assert r.lookup("ZZZZZZZZZZZZZZ-DDDDDDDDDD-N") == (None, "inchikey_ambiguous")
    assert r.lookup("QQQQQQQQQQQQQQ-DDDDDDDDDD-N")[0] is None


def test_ms1_precursor_rule_takes_the_monoisotopic_peak_not_the_largest():
    ms1 = np.array([[273.0759, 100.0], [274.0819, 18.4], [275.0840, 2.8]])
    r = extract_ms1_precursor(ms1, 273.1)
    assert r["status"].startswith("resolved") and r["precursor_mz"] == pytest.approx(273.0759) and r["isotope_m_plus_1_seen"]
    # the M+1 isotope inside the window of a rounded value is rejected even when it is the most intense peak
    iso = np.array([[300.04, 10.0], [301.0434, 100.0]])
    r = extract_ms1_precursor(iso, 301.0)
    assert r["status"] == "unresolved_no_candidate" and r["precursor_mz"] is None
    two = np.array([[273.06, 50.0], [273.11, 100.0]])
    assert extract_ms1_precursor(two, 273.1)["status"] == "unresolved_ambiguous"
    assert extract_ms1_precursor(np.zeros((0, 2)), 273.1)["status"] == "unresolved_no_candidate"


def test_charge_and_decimal_parsing():
    assert charge_sign("1+") == ("positive", 1) and charge_sign("-1") == ("negative", 1) and charge_sign("1-") == ("negative", 1)
    assert charge_sign("") == (None, None)
    assert decimals_of_text("273.1") == 1 and decimals_of_text("508.2916") == 4 and decimals_of_text("220") == 0
    assert decimals_of_text("x") is None


def test_query_processing_is_the_organiser_rule_only():
    mz, it = VW.process_query_peaks([50.0, 100.0, 301.9, 302.5, np.nan], [5.0, 10.0, 20.0, 99.0, 1.0], 300.0)
    assert mz.tolist() == [50.0, 100.0, 301.9] and it.max() == 1.0 and it.tolist() == [0.25, 0.5, 1.0]
    assert VW.process_query_peaks([400.0], [1.0], 300.0) is None


def test_coverage_order_is_nested_deterministic_and_intensity_blind():
    rows = [{"acquisition_id": f"a{i}", "polarity": p, "adduct": ad, "energy": e}
            for i, (p, ad, e) in enumerate([("positive", "[M+H]+", "20"), ("positive", "[M+H]+", "40"), ("negative", "[M-H]-", "20"),
                                            ("positive", "[M+Na]+", "20"), ("positive", "[M+H]+", "20")])]
    order = VW.coverage_order(rows, "seed", "case")
    assert order == VW.coverage_order(list(reversed(rows)), "seed", "case")
    first_two = {r["polarity"] for r in rows if r["acquisition_id"] in order[:2]}
    assert first_two == {"positive", "negative"}
    third = next(r for r in rows if r["acquisition_id"] == order[2])
    assert third["adduct"] not in {r["adduct"] for r in rows if r["acquisition_id"] in order[:2]}
    assert sorted(order) == sorted(r["acquisition_id"] for r in rows)


def _record(i, smiles, adduct="[M+H]+", precursor=None, peaks=((50.0, 1.0), (60.0, 2.0)), **kw):
    rec = new_record(adapter="t", source_study="study", source_subcollection=kw.pop("source_subcollection", "s"), source_record_id=f"r{i}",
                     raw_file="f", raw_sha256="x",
                     record_ordinal=i, locator=f"f:{i}", structure_smiles=smiles, precursor_text=None, precursor_mz=precursor,
                     precursor_decimals=4, adduct_text=adduct, adduct_reported=adduct, adduct_origin="reported" if adduct else "unknown",
                     polarity="positive", instrument_class="QTOF", activation="CID", ms_level=2.0, energy_text="20", energy_ev=[20.0],
                     energy_units="eV", **peaks_fields(np.array(peaks)), **kw)
    rec["acquisition_id"] = f"a{i}"
    rec["dataset_id"] = "ds"
    return rec


def _enroll(records, protected=frozenset()):
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mz", "intensity")} for r in records])
    peaks = {r["acquisition_id"]: (r["mz"], r["intensity"]) for r in records}
    resolved, lookups = EN.resolve_identities({"a": df}, InchikeyResolver([]), 1)
    df = EN.attach_identity(df, resolved, lookups)
    uf = EN.alias_graph([df])
    pcomps, _ = EN.protected_components([df], uf, set(protected))
    df = EN.judge_diagnostics(df, COMMON, 10.0)
    df = EN.acquisition_eligibility(df, COMMON, "reported")
    dd = {"dataset_id": "ds", "population_unit": "record", "adduct_mode": "reported", "out_of_scope_policy": "exclude",
          "bundle_split_instrument_class": True}
    census, _, cases, answers = EN.enroll(dd, COMMON, df, None, lambda k: "g_" + uf.find(k), pcomps, set(protected))
    census = VW.prepare(census, peaks, COMMON, dd)
    census, case_sel, sel = VW.select(census, cases, COMMON)
    return census, cases.merge(case_sel, on="case_id", how="left"), answers, sel


def test_enrollment_statuses_and_failures_stay_in_the_denominator():
    from clean.adducts import precursor_mz
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    m = resolve_one(caffeine)["exact_mass"]
    big = "C" * 90  # outside the 157-1159 Da scope
    recs = [_record(1, caffeine, precursor=precursor_mz(m, "[M+H]+")),
            _record(2, caffeine, adduct="[M+Na]+", precursor=precursor_mz(m, "[M+Na]+")),
            _record(3, "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", precursor=precursor_mz(m, "[M+H]+") + 0.5),  # same molecule, mislabelled mass
            _record(4, big, precursor=1000.0),
            _record(5, "OC(=O)c1cc(O)c(O)c(O)c1", adduct="[M+C2H4O2-H]-", precursor=229.0),  # non-competition adduct only
            _record(6, "OC(=O)CCCCCCCCC(=O)O", precursor=203.1278, peaks=((400.0, 1.0),)),  # nothing below precursor + 2 Da
            _record(7, "not a smiles", precursor=200.0)]
    census, cases, answers, sel = _enroll(recs)
    by = {c.primary_answer_smiles: c for c in cases.itertuples()}
    caf = by[resolve_one(caffeine)["normalized_smiles"]]
    assert caf.enrollment_status == "enrolled" and caf.n_label_certain_pool_acquisitions == 2
    assert census.loc[census["acquisition_id"] == "a3", "census_status"].iloc[0].startswith("label_uncertain:precursor_label_mass_inconsistent")
    assert by[resolve_one(big)["normalized_smiles"]].enrollment_status == "excluded_outside_mass_scope"
    assert by[resolve_one("OC(=O)c1cc(O)c(O)c(O)c1")["normalized_smiles"]].enrollment_status == "excluded_no_eligible_acquisition"
    sebacic = by[resolve_one("OC(=O)CCCCCCCCC(=O)O")["normalized_smiles"]]
    assert sebacic.enrollment_status == "enrolled" and sebacic.query_failure.startswith("no_usable_query_spectrum")
    assert census.loc[census["acquisition_id"] == "a7", "census_status"].iloc[0] == "unresolved_unparseable_structure"
    # nested views over the case's ordinary bundle
    s = sel[sel["case_id"] == caf.case_id]
    one, three = set(s[s["view"] == "up_to_1_spectrum"]["acquisition_id"]), set(s[s["view"] == "up_to_3_spectra"]["acquisition_id"])
    assert one <= three and len(three) == 2
    # case ids are opaque: not derived from any key of the answer
    assert not any(k in caf.case_id for k in answers["metric_key"])


def test_protected_identity_excluded_whatever_the_record_id():
    from clean.adducts import precursor_mz
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    m = resolve_one(caffeine)["exact_mass"]
    key = resolve_one(caffeine)["metric_key"]
    census, cases, _, _ = _enroll([_record(1, caffeine, precursor=precursor_mz(m, "[M+H]+")),
                                   _record(2, "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", precursor=precursor_mz(m, "[M+H]+"))], protected={key})
    assert len(cases) == 0 and set(census["census_status"]) == {"excluded_protected_identity"}


def test_folds_are_one_per_group_and_external_checks_stay_out():
    groups = pd.DataFrame({"component_id": [f"g_{i}" for i in range(40)],
                           "datasets": ["public_natural_products"] * 35 + ["casmi2017;public_natural_products"] * 5,
                           "primary_dataset": ["public_natural_products"] * 40, "primary_source_study": ["s"] * 40,
                           "mass_band": ["250-350"] * 40, "availability": ["independently_available"] * 40})
    f1, f2 = SP.molecule_folds(groups, COMMON), SP.molecule_folds(groups.sample(frac=1, random_state=3), COMMON)
    assert f1.equals(f2)
    assert (f1.set_index("component_id").loc[[f"g_{i}" for i in range(35, 40)], "fold"] == "external_check").all()
    sizes = f1[f1["fold"] != "external_check"]["fold"].value_counts()
    assert sizes.max() - sizes.min() <= 1 and len(sizes) == 5


def test_scaffold_groups_never_split_and_acyclic_is_one_group():
    ans = pd.DataFrame({"component_id": ["g_a", "g_b", "g_c", "g_d"],
                        "answer_smiles": ["c1ccccc1CCO", "c1ccccc1CCN", "CCCCO", "CCCCN"]})
    sg, _ = SP.scaffold_groups(ans, {"g_a", "g_b", "g_c", "g_d"})
    g = dict(zip(sg["component_id"], sg["scaffold_group_id"]))
    assert g["g_a"] == g["g_b"] and g["g_c"] == g["g_d"] and g["g_a"] != g["g_c"]
    folds = SP.scaffold_folds(sg, 5)
    assert folds.groupby("scaffold_group_id")["scaffold_fold"].nunique().max() == 1


def test_query_table_has_exactly_the_competition_schema():
    acq = pd.DataFrame([{"acquisition_id": "a1", "precursor_mz": 300.0, "query_adduct": "[M+H]+", "query_adduct_origin": "answer_mass_inference",
                         "polarity": None, "instrument_class": "timsTOF", "energy_text": None, "energy_ev": None, "energy_units": "unknown",
                         "query_base_peak": None}])
    sel = pd.DataFrame([{"case_id": "ev-x", "bundle_source": "b", "rank": 0, "acquisition_id": "a1"}])
    peaks = {"a1": (np.array([100.0, 200.0]), np.array([1.0, 3.0]))}
    std = VW.query_table(sel, acq, peaks, COMMON, False, {"a1": "s-1"})
    cond = VW.query_table(sel, acq, peaks, COMMON, True, {"a1": "s-1"})
    assert std.schema.names == QUERY_COLUMNS == cond.schema.names
    assert std.column("adduct")[0].as_py() is None and std.column("ionization_mode")[0].as_py() is None
    assert cond.column("adduct")[0].as_py() == "[M+H]+" and cond.column("ionization_mode")[0].as_py() == "positive"


def test_completed_directories_are_never_overwritten(tmp_path):
    d = ImmutableDir(tmp_path / "x").open()
    d.write_json("a.json", {"b": 1})
    d.seal({"kind": "t"})
    with pytest.raises(FileExistsError):
        ImmutableDir(tmp_path / "x").open()
    (tmp_path / "y").mkdir()
    with pytest.raises(FileExistsError):
        ImmutableDir(tmp_path / "y").open()
    import pyarrow as pa
    assert table_digest(pa.table({"a": [1, 2]})) == table_digest(pa.concat_tables([pa.table({"a": [1]}), pa.table({"a": [2]})]))


def test_none_for_nan_keeps_none_in_object_columns():
    f = pd.DataFrame({"a": ["x", None, "y"], "n": [1.0, np.nan, 2.0], "s": pd.Series(["p", None, "q"], dtype="string")})
    f = pd.concat([f, pd.DataFrame({"a": [np.nan], "n": [3.0]})], ignore_index=True)
    g = EN.none_for_nan(f)
    assert list(g["a"]) == ["x", None, "y", None] and np.isnan(g["n"][1]) and g["s"][1] is None and g["s"][3] is None


def test_a_case_without_any_acquisition_keeps_its_failure_status():
    from clean.adducts import precursor_mz
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    m = resolve_one(caffeine)["exact_mass"]
    census, cases, _, _ = _enroll([_record(1, caffeine, precursor=precursor_mz(m, "[M+H]+"))])
    ghost = cases.iloc[[0]].assign(case_id="ev-ghost", component_id="g_GHOST")  # e.g. a CASMI key row whose scans were not found
    allc = pd.concat([cases[[c for c in cases.columns if c not in ("ordinary_bundle", "n_bundles", "alternate_bundles",
                                                                     "n_usable_in_ordinary_bundle", "n_export_copies_collapsed",
                                                                     "query_failure")]], ghost[cases.columns[:20]]])
    _, case_sel, sel = VW.select(census, allc, COMMON)
    row = case_sel.set_index("case_id").loc["ev-ghost"]
    assert row["query_failure"] == "no_acquisition_in_query_pool" and pd.isna(row["ordinary_bundle"])
    assert "ev-ghost" not in set(sel["case_id"])


def test_catalog_resolves_paths_from_the_index(tmp_path):
    from pipeline.evaluation import catalog
    q = tmp_path / "ds" / "queries" / "up_to_3_spectra.parquet"
    (tmp_path / "index.json").write_text(json.dumps({"current": "b", "updated_utc": "t", "datasets": {"ds": {
        "dir": str(tmp_path / "ds"), "queries": {"up_to_3_spectra": str(q), "source_bundles__up_to_3_spectra": "x",
                                                 "up_to_3_spectra__conditional_adducts": "y"},
        "solutions": {"solution": "s"}, "population": "p", "answers": "a"}}}))
    assert catalog.query_path("ds", root=tmp_path) == q
    assert str(catalog.query_path("ds", conditional=True, root=tmp_path)) == "y"
    assert str(catalog.solution_path("ds", root=tmp_path)) == "s"
    with pytest.raises(KeyError):
        catalog.query_path("ds", "up_to_8_spectra", root=tmp_path)


def test_organizer_score_matches_the_archive_and_reads_quoted_multi_answer_solutions(tmp_path):
    organizer = pytest.importorskip("benchmark.competition.organizer")
    from pipeline.evaluation.organizer_identity import score
    f = tmp_path / "solution.csv"
    pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["Oc1ccncc1,CCO", "c1ccccc1O"]}).to_csv(f, index=False)
    sol = pd.read_csv(f)
    assert list(sol["smiles"]) == ["Oc1ccncc1,CCO", "c1ccccc1O"]
    sub = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCN;O=c1cc[nH]cc1", "CCO"]})
    assert score(sol, sub, "molecule_id") == organizer.score(sol, sub, "molecule_id") == pytest.approx(0.25)


def test_isotope_labelled_standards_stay_out_of_query_pools():
    from clean.adducts import precursor_mz
    plain, labelled = "OC(=O)CCCCCCCCC(=O)O", "[2H]C([2H])(CCCCCCCC(=O)O)C(=O)O"
    assert resolve_one(labelled)["isotope_labelled"] and not resolve_one(plain)["isotope_labelled"]
    m = resolve_one(plain)["exact_mass"]
    census, cases, answers, _ = _enroll([_record(1, plain, precursor=precursor_mz(m, "[M+H]+"), peaks=((50.0, 1.0), (60.0, 2.0))),
                                         _record(2, labelled, precursor=precursor_mz(m, "[M+H]+") + 2.0126, peaks=((50.0, 1.0), (62.0, 2.0)))])
    assert len(cases) == 1 and cases.iloc[0]["enrollment_status"] == "enrolled"
    assert census.set_index("acquisition_id").at["a2", "census_status"] == "not_query_eligible:isotope_labelled_structure"
    assert "[2H]" not in "".join(answers["answer_smiles"])


def test_near_identical_copy_test_tolerates_rerounding_but_not_other_spectra():
    from pipeline.evaluation.exposure import near_identical
    rule = COMMON["twin_rule"]
    a = (213.0886, np.array([57.9351, 85.0284, 213.0880]), np.array([0.40, 1.0, 0.25]))
    b = (213.0885, np.array([57.935, 85.028, 99.0, 213.088]), np.array([0.41, 1.0, 0.01, 0.25]))  # re-rounded export, plus a tiny peak
    c = (213.0886, np.array([57.9351, 85.0284, 213.0880]), np.array([0.40, 1.0, 0.60]))           # same peaks, different intensities
    d = (214.0886, a[1], a[2])                                                                    # another precursor
    assert near_identical(a, b, rule) and not near_identical(a, c, rule) and not near_identical(a, d, rule)


def test_copy_test_ignores_the_precursor_cut_region_and_a_few_unmatched_peaks():
    from pipeline.evaluation.exposure import near_identical
    rule = COMMON["twin_rule"]
    mz = np.linspace(60.0, 280.0, 20)
    it = np.linspace(0.1, 1.0, 20)
    a = (289.1000, mz, it)
    # a copy whose re-rounded precursor (5.7 mDa away) kept a 12% peak just above the cut of the other, and lost one
    # strong peak of twenty: still a copy
    b = (289.1057, np.append(np.delete(mz, 5), 291.141), np.append(np.delete(it, 5), 0.12))
    assert near_identical(a, b, rule)
    # another acquisition: the same fragments at clearly different intensities is not a copy
    other = (289.1000, mz, it[::-1].copy())
    assert not near_identical(a, other, rule)


def test_external_check_groups_take_no_scaffold_fold():
    sg = pd.DataFrame({"component_id": ["g_a", "g_b", "g_c"], "scaffold_group_id": ["s1", "s1", "s2"],
                       "fold": ["0", "external_check", "1"]})
    out = SP.scaffold_folds(sg, 5).set_index("component_id")
    assert out.at["g_b", "scaffold_fold"] == "external_check" and out.at["g_a", "scaffold_fold"] in {"0", "1", "2", "3", "4"}


def test_suspected_calculated_reads_the_written_precision():
    assert EN.precision_kind(303.1026611328125, None) == "float32" and EN.precision_kind(211.0964854, 7) == "float64"
    assert EN.precision_kind(508.2916, 4) == "4_decimals"
    assert EN.theoretical_tolerance(508.2916, "4_decimals", 2e-5) == pytest.approx(5e-5)
    assert EN.theoretical_tolerance(303.1, "float32", 2e-5) == pytest.approx(2e-5)
    assert EN.theoretical_tolerance(1000.0, "float32", 2e-5) == pytest.approx(1000.0 * 2 ** -24)


def test_suspected_calculated_needs_a_spike_at_the_theoretical_value():
    from clean.adducts import precursor_mz
    m = resolve_one("OC(=O)CCCCCCCCC(=O)O")["exact_mass"]
    theo = precursor_mz(m, "[M+H]+")
    values = [("calc", theo + 0.00002)] * 8 + [("calc", theo + 0.001)]                     # a spike, and one value off it
    values += [("meas", theo + 0.00005 * k) for k in range(-20, 21)]                        # measured: a flat spread, no spike
    values += [("elec", theo - 0.00054858)] * 6                                             # calculated without the electron mass
    values += [("calc", round(theo, 4)), ("meas", round(theo, 4))]                          # 4-decimal values written short below
    rows = []
    for i, (sub, pm) in enumerate(values):
        r = _record(i, "OC(=O)CCCCCCCCC(=O)O", precursor=pm, source_subcollection=sub)
        rows.append({k: v for k, v in r.items() if k not in ("mz", "intensity")})
    df = pd.DataFrame(rows)
    df.loc[df.index[-2:], "precursor_decimals"] = 3  # as an exporter dropping a trailing zero writes them
    resolved, lookups = EN.resolve_identities({"a": df}, InchikeyResolver([]), 1)
    df = EN.judge_diagnostics(EN.attach_identity(df, resolved, lookups), COMMON, 10.0)
    # a short value joins a spike its group already shows, and never makes one
    assert list(df.iloc[-2:]["precursor_origin_final"]) == ["suspected_calculated", "unknown"]
    df = df.iloc[:-2]
    got = df.groupby(["source_subcollection", "precursor_origin_final"]).size().to_dict()
    assert got[("calc", "suspected_calculated")] == 8 and got[("calc", "unknown")] == 1
    assert ("meas", "suspected_calculated") not in got  # values at the theoretical m/z by chance stay unknown
    assert got[("elec", "suspected_calculated")] == 6
    assert set(df.loc[df["source_subcollection"] == "elec", "calculation_spike_offset"]) == {"minus_electron"}


def test_duplicates_collapse_on_source_evidence_and_rerounded_precursors():
    b = pd.DataFrame({"acquisition_id": ["a1", "a2", "a3", "a4", "a5"], "copy_signature": ["x", "y", "z", "w", "v"],
                      "peak_only_signature": ["p", "p", "q", "r", "p"], "precursor_mz": [277.171, 277.17, 300.0, 300.0001, 279.0],
                      "duplicate_key": [None, None, "acc1", "acc1", None]})
    groups = {tuple(g): ev for g, ev in VW.duplicate_groups(b)}
    assert groups[("a1", "a2")] == {"a2": "identical_peaks_precursor_rerounded"}
    assert groups[("a3", "a4")] == {"a4": "same_accession_reprocessed"}
    assert ("a5",) in groups  # the same peaks under a precursor 2 Da away are another acquisition


def test_organiser_key_adducts_are_given_like_reported_ones():
    acq = pd.DataFrame([{"acquisition_id": "a1", "precursor_mz": 300.0, "query_adduct": "[M+Na]+", "query_adduct_origin": "organiser_answer_key",
                         "polarity": "positive", "instrument_class": "Orbitrap", "energy_text": None, "energy_ev": None, "energy_units": "unknown",
                         "query_base_peak": None}])
    sel = pd.DataFrame([{"case_id": "ev-x", "bundle_source": "b", "rank": 0, "acquisition_id": "a1"}])
    peaks = {"a1": (np.array([100.0, 200.0]), np.array([1.0, 3.0]))}
    std = VW.query_table(sel, acq, peaks, COMMON, False, {"a1": "s-1"})
    cond = VW.query_table(sel, acq, peaks, COMMON, True, {"a1": "s-1"})
    assert std.column("adduct")[0].as_py() == "[M+Na]+" == cond.column("adduct")[0].as_py()
