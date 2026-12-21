"""Tests of the report-only slices in the judge and of the weakness map (`pipeline/evaluation/weakness_map.py`).

They run on small synthetic tables. One test reads the installed dev04 cube and the isomer index and checks that the
committed record `pipeline/results/weakness_map/weakness_map.json` is what the script writes from them now; it skips
without them. No test reads a CASMI set or writes outside `tmp_path`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation import weakness_map as W
from pipeline.paths import ROOT

RECORD = ROOT / "pipeline" / "results" / "weakness_map" / "weakness_map.json"


# ------------------------------------------------------------------------------------------------- the element class


def test_element_class_of_formula():
    assert DC.element_class_of("C25H34O6") == "CHO"
    assert DC.element_class_of("C10H22") == "CHO"  # no oxygen: still carbon, hydrogen and oxygen only
    assert DC.element_class_of("C13H9NO3") == "CHNO"
    assert DC.element_class_of("C13H9Cl2NO3S") == "other"
    assert DC.element_class_of("C6H12O6Na") == "other"  # Na is one element, not N and a
    assert DC.element_class_of("C6H5Cl") == "other"  # Cl is chlorine, not carbon
    assert DC.element_class_of("C20H14NO4+") == "CHNO"  # a charge sign is not an element
    assert DC.element_class_of("") == "unknown"
    assert DC.element_class_of(None) == "unknown"
    assert DC.element_class_of(float("nan")) == "unknown"
    assert set(DC.ELEMENT_CLASSES) == {"CHO", "CHNO", "other", "unknown"}


def test_catalog_lookup_refuses_an_external_set_before_any_read(monkeypatch):
    """The element class comes from the evaluation catalog for a cube without the column. A CASMI name must stop
    before the catalog is opened: the external sets stay locked."""
    read = []
    monkeypatch.setattr(DC.catalog, "population", lambda ds: read.append(ds) or pd.DataFrame({"case_id": ["a"], "formula": ["C6H12O6"]}))
    monkeypatch.setattr(DC, "_catalog_formulas", {})
    assert DC._catalog_formula_map("casmi2022_transfer") == {} and DC._catalog_formula_map("casmi2017") == {}
    assert read == []
    assert DC._catalog_formula_map("enveda_natural_products") == {"a": "C6H12O6"} and read == ["enveda_natural_products"]
    assert DC._catalog_formula_map("enveda_natural_products") == {"a": "C6H12O6"} and read == ["enveda_natural_products"]  # read once


def _molecules(n: int = 24) -> pd.DataFrame:
    rows = []
    for i in range(n):
        ds = ("enveda_natural_products", "public_natural_products", "gnps_timstof_stress")[i % 3]
        rows.append({
            "molecule_id": f"m{i:02d}", "dataset": ds, "fold": "external_check" if i == n - 1 else str(i % 5),
            "in_fast_canary": i % 2 == 0, "pubchem_only": False, "is_light_le348": i % 4 < 2, "neutral_mass": 300.0 if i % 4 < 2 else 500.0,
            "has_na_k": False, "has_formate_cl": False, "element_class": ("CHO", "CHO", "CHNO", "other")[i % 4],
            "polarity": ("both", "pos_only", "neg_only")[i % 3], "adducts_csv": ("[M+H]+", "[M+H]+,[M+Na]+", "")[i % 3],
        })
    return pd.DataFrame(rows)


def test_report_only_masks_use_the_cube_columns_and_stay_inside_their_pool():
    mol = _molecules()
    masks = J.build_slice_masks(mol, tier="dev04")
    assert set(J.REPORT_ONLY_SLICES) <= set(masks) and set(J.SLICE_ORDER) <= set(masks)
    is_np = mol["dataset"].isin(DC.NP_DATASETS).to_numpy()
    dev = (mol["fold"] != "external_check").to_numpy()
    cho = (mol["element_class"] == "CHO").to_numpy()
    assert (masks["np_cho"] == (dev & is_np & cho)).all()
    assert (masks["np_chno"] == (dev & is_np & (mol["element_class"] == "CHNO").to_numpy())).all()
    assert (masks["np_cho_light_le348"] | masks["np_cho_heavy_gt348"]).tolist() == masks["np_cho"].tolist()
    assert not (masks["np_cho_light_le348"] & masks["np_cho_heavy_gt348"]).any()
    assert (masks["enveda_cho"] == (dev & (mol["dataset"] == "enveda_natural_products").to_numpy() & cho)).all()
    assert (masks["np_both_polarities"] == (dev & is_np & (mol["polarity"] == "both").to_numpy())).all() and masks["np_both_polarities"].any()
    assert (masks["np_single_adduct"] == (dev & is_np & (mol["adducts_csv"] == "[M+H]+").to_numpy())).all() and masks["np_single_adduct"].any()
    older = J.build_slice_masks(mol.drop(columns=["polarity", "adducts_csv"]), tier="dev04")  # a table without the two columns
    assert not older["np_both_polarities"].any() and not older["np_single_adduct"].any()
    assert not masks["np_cho"][-1]  # the external-check molecule is in no slice


def test_element_class_without_a_column_or_a_catalog_entry_is_unknown_and_says_so(capsys):
    mol = _molecules().drop(columns=["element_class"])
    mol["dataset"] = "enveda_natural_products"  # a real dataset name with molecule ids the catalog does not hold
    assert (DC.molecule_element_classes(mol) == "unknown").all()
    assert "no molecule has an element class" in capsys.readouterr().err
    masks = J.build_slice_masks(mol, tier="dev04")
    assert not any(masks[s].any() for s in ("np_cho", "np_chno", "np_cho_light_le348", "np_cho_heavy_gt348", "enveda_cho"))


def test_report_only_slices_never_move_the_verdict():
    assert set(J.REPORT_ONLY_SLICES).isdisjoint(J.SLICE_ORDER)
    assert len(J.SLICE_ORDER) == 16
    report = {
        "noref": {
            "np_0_4": {"n": 100, "diff": 0.010, "ci95": [0.005, 0.015]},
            "enveda_0_4": {"n": 20, "diff": 0.010, "ci95": [0.002, 0.018]},
            "dev_0_4": {"n": 200, "diff": 0.004, "ci95": [0.001, 0.008]},
            "dev_pubchem_only": {"n": 50, "diff": 0.001, "ci95": [-0.002, 0.004]},
        },
        "twins": {"np_0_4": {"n": 100, "diff": 0.000, "ci95": [0.0, 0.0]}},
    }
    plain = J.decide_verdict(report)
    assert plain[0] == "KEEP"
    for mode in report:
        for s in J.REPORT_ONLY_SLICES:
            report[mode][s] = {"n": 500, "diff": -0.9, "ci95": [-0.95, -0.85]}  # a collapse on every report-only slice
    assert J.decide_verdict(report) == plain


def test_compare_per_molecule_reports_the_report_only_slices():
    mol = _molecules()
    rng = np.random.default_rng(3)
    base = pd.DataFrame({"molecule_id": mol["molecule_id"]})
    var = base.copy()
    for mode in J.LIB_MODES:
        place = rng.integers(1, 6, len(mol)).astype(float)
        base[f"place_{mode}"], base[f"rr_{mode}"] = place, 1.0 / place
        var[f"place_{mode}"], var[f"rr_{mode}"] = np.ones(len(mol)), np.ones(len(mol))
    report = J.compare_per_molecule(mol, base, var, n_boot=200)
    for mode in J.LIB_MODES:
        assert set(report[mode]) == {*J.SLICE_ORDER, *J.REPORT_ONLY_SLICES}
    n_cho = int((mol["dataset"].isin(DC.NP_DATASETS) & (mol["fold"] != "external_check") & (mol["element_class"] == "CHO")).sum())
    assert report["noref"]["np_cho"]["n"] == n_cho and report["noref"]["np_cho"]["variant"] == 1.0
    table = J._format_table("x", "dev04", "b", "KEEP", ["r"], report, 0.1)
    assert all(s in table for s in ("np_cho", "enveda_cho", "np_both_polarities", "np_single_adduct"))


# ------------------------------------------------------------------------------------------------ the weakness map


def _frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    cls = np.where(rng.random(n) < 0.7, "CHO", "CHNO")
    place = np.where(cls == "CHO", rng.integers(1, 40, n), rng.integers(1, 4, n)).astype(float)
    rr = np.where(place <= 25, 1.0 / place, 0.0)
    light = np.arange(n) % 3 == 0
    frame = pd.DataFrame({
        "molecule_id": [f"m{i}" for i in range(n)], "dataset": np.where(np.arange(n) % 2 == 0, "enveda_natural_products", "public_natural_products"),
        "element_class": cls, "place_noref": place, "rr_noref": rr, "place_twins": place, "rr_twins": rr,
        "place_nolib": np.ones(n), "rr_nolib": np.ones(n), "same_formula_candidates": rng.integers(1, 150, n).astype(float),
        "index_isomers": rng.integers(1, 5000, n).astype(float), "is_light_le348": light, "neutral_mass": np.where(light, 300.0, 500.0) + (cls == "CHO") * 20.0,
        "mass_half": np.where(light, "light (348 Da or less)", "heavy (over 348 Da)"),
    })
    frame.loc[:4, ["same_formula_candidates", "index_isomers"]] = np.nan
    frame["crowding"] = pd.cut(frame["same_formula_candidates"], W.CROWD_EDGES, labels=W.CROWD_LABELS).astype(object).where(frame["same_formula_candidates"].notna(), W.NOT_AMONG)
    frame["known_isomers"] = pd.cut(frame["index_isomers"], W.ISOMER_EDGES, labels=W.ISOMER_LABELS).astype(object).where(frame["index_isomers"].notna(), W.NOT_AMONG)
    return frame


def test_slices_split_the_pool_and_its_lost_score_exactly():
    frame = _frame()
    rows = W.cut(frame, "element_class", n_boot=200)
    assert sum(r["molecules"] for r in rows.values()) == len(frame)
    assert abs(sum(r["share_of_lost_score"] for r in rows.values()) - 1.0) < 2e-4
    assert abs(sum(r["share_of_molecules"] for r in rows.values()) - 1.0) < 2e-4
    for r in rows.values():
        split = r["answer_at_place_1"] + r["answer_at_places_2_to_3"] + r["answer_at_places_4_to_25"] + r["answer_outside_the_25"]
        assert abs(split - 1.0) < 2e-4
        by_place = r["slice_loss_at_places_2_to_3"] + r["slice_loss_at_places_4_to_25"] + r["slice_loss_outside_the_25"]
        assert abs(by_place - 1.0) < 2e-4  # an answer at place 1 loses nothing, so the three parts are the whole loss
        assert r["score_noref_ci95"][0] <= r["score_noref"] <= r["score_noref_ci95"][1]
        assert r["library_cost"] <= 0.0  # nolib is 1.0 for every molecule here, so the library can only cost
    assert list(rows) == sorted(rows, key=lambda k: -rows[k]["share_of_lost_score"])  # the largest loss first
    assert rows["CHO"]["score_noref"] < rows["CHNO"]["score_noref"]
    ordered = W.cut(frame, "crowding", n_boot=200, order=(*W.CROWD_LABELS, W.NOT_AMONG))
    assert list(ordered) == [k for k in (*W.CROWD_LABELS, W.NOT_AMONG) if k in ordered]
    assert ordered[W.NOT_AMONG]["molecules"] == 5 and ordered[W.NOT_AMONG]["answer_not_among_the_candidates"] == 1.0


def test_class_gap_keeps_its_sign_inside_cells_and_by_dataset():
    frame = _frame(600)
    for column, labels in (("known_isomers", W.ISOMER_LABELS), ("crowding", W.CROWD_LABELS)):
        cells = W.class_gap_inside_cells(frame, n_boot=300, crowding=column)
        assert cells and all(c["gap"] < 0 and c["ci95"][0] <= c["gap"] <= c["ci95"][1] for c in cells)
        assert all(c["cho_molecules"] >= 10 and c["chno_molecules"] >= 10 and c["band"] in labels for c in cells)
        order = [(c["mass_half"], labels.index(c["band"])) for c in cells]
        assert order == sorted(order)  # by mass half, then from the least crowded band up
    by_ds = W.class_gap_by_dataset(frame, n_boot=300)
    assert set(by_ds) == {"enveda_natural_products", "public_natural_products"} and all(r["gap"] < 0 for r in by_ds.values())
    prof = W.class_profile(frame)
    assert prof["CHO"]["median_mass"] > prof["CHNO"]["median_mass"]  # CHO is 20 Da heavier in this frame
    assert prof["CHO"]["molecules"] + prof["CHNO"]["molecules"] == len(frame)
    text = " ".join(W._profile_lines({"class_profile": prof, "cho_against_chno_inside_equal_cells": W.class_gap_inside_cells(frame, n_boot=300)}))
    assert "CHO molecules are heavier than CHNO molecules" in text and "neither mass nor crowding explains the gap" in text
    mixed = [{"mass_half": "light", "band": "up to 100", "gap": -0.2, "ci95": [-0.3, -0.1]}, {"mass_half": "heavy", "band": "up to 100", "gap": 0.05, "ci95": [-0.1, 0.2]}]
    text = " ".join(W._profile_lines({"class_profile": prof, "cho_against_chno_inside_equal_cells": mixed}))
    assert "neither mass nor crowding" not in text and "CHO scores lower in 1 of the 2 cells" in text and "may explain part of it" in text


def test_probe_standard_error_matches_a_simulation_of_the_board():
    """The formula's noise model: the test's molecules are fixed and the board scores a random part of them."""
    rng = np.random.default_rng(5)
    n_test, n_board, f = 400, 125, 0.4
    kept = np.arange(n_test) < int(f * n_test)
    rr = np.where(kept, rng.random(n_test) < 0.40, rng.random(n_test) < 0.55).astype(float)  # an answer scores 1 or 0
    kept_mean, rest_mean = rr[kept].mean(), rr[~kept].mean()
    readings = []
    for _ in range(20000):
        scored = rng.choice(n_test, n_board, replace=False)
        s_kept = rr[scored][kept[scored]].sum() / n_board
        b = rr[scored].sum() / n_board
        readings.append(s_kept / f - (b - s_kept) / (1 - f))
    formula = W.probe_standard_error(kept_mean, rest_mean, kappa=1.0, kept_fraction=f, n_board=n_board, n_test=n_test)
    assert abs(np.mean(readings) - (kept_mean - rest_mean)) < 0.005  # the reading is unbiased for the difference of the two means
    assert abs(np.std(readings) / formula - 1.0) < 0.05


def test_board_probe_power_grows_with_the_gap():
    frame = _frame(600)
    board = {"score": 0.482, "place_1": 0.433, "places_2_to_25": 0.153}
    power = W.board_probe_power(frame, board)
    case = power["predicted_from"]["natural_products"]
    assert case["predicted_board_cho_score"] < board["score"] < case["predicted_board_other_score"]
    assert case["predicted_reading"] < 0 < case["expected_z"] and 0.05 < case["chance_at_5pct_one_sided"] <= 1.0
    share = power["assumed_cho_share_of_the_test"]  # the predicted scores add back up to the board's score
    assert abs(share * case["predicted_board_cho_score"] + (1 - share) * case["predicted_board_other_score"] - board["score"]) < 2e-3
    assert power["kept_fraction"] == 0.4 and W.board_probe_power(frame, board, kept_fraction=0.99)["kept_fraction"] == round(share, 3)
    equal = frame.assign(rr_noref=0.5)  # no gap between the classes: the probe has only its false-alarm rate
    flat = W.board_probe_power(equal, board)["predicted_from"]["natural_products"]
    assert flat["predicted_reading"] == 0.0 and abs(flat["chance_at_5pct_one_sided"] - 0.05) < 0.01
    assert W.board_probe_power(frame, None) is None
    assert abs(W._power(1.6449) - 0.5) < 1e-6


class _FakeIndex:
    """Stands in for the isomer index: every formula key k has k known structures."""

    def spans(self, keys):
        keys = np.asarray(keys, dtype=np.int64)
        return np.stack([np.zeros_like(keys), keys], axis=1)


def _tiny_cube(root: Path) -> Path:
    (root / "baselines").mkdir(parents=True)
    mol = pd.DataFrame({
        "molecule_id": ["a", "b", "c", "x"], "dataset": ["enveda_natural_products"] * 4, "fold": ["0", "1", "2", "external_check"],
        "neutral_mass": [180.0, 320.0, 700.0, 400.0], "is_light_le348": [True, True, False, False], "n_spectra": [1, 2, 5, 1],
        "polarity": ["both", "pos_only", "neg_only", "pos_only"], "regime": ["pos_mh"] * 4, "element_class": ["CHO", "CHNO", "CHO", "CHO"],
    })
    pq.write_table(pa.Table.from_pandas(mol), root / "molecules.parquet")
    cand = pd.DataFrame({
        "molecule_id": ["a", "a", "a", "b", "b", "c"], "formula_key": np.array([250, 250, 7, 2000, 9, 9], dtype=np.uint64),
        "is_answer": [True, False, False, True, False, False],  # molecule c's answer is not among its candidates
    })
    pq.write_table(pa.Table.from_pandas(cand), root / "base_candidates.parquet")
    pm = pd.DataFrame({"molecule_id": ["a", "b", "c", "x"]})
    for mode, places in (("noref", [2.0, 1.0, np.nan, 1.0]), ("twins", [1.0, 1.0, np.nan, 1.0]), ("nolib", [1.0, 1.0, np.nan, 1.0])):
        pm[f"place_{mode}"] = places
        pm[f"rr_{mode}"] = [1.0 / p if p == p else np.nan for p in places]
    pq.write_table(pa.Table.from_pandas(pm), root / "baselines" / "best_per_mol.parquet")
    manifest = {"built_utc": "2026-12-01T00:00:00Z", "files": {"molecules.parquet": {"sha256": DC.file_sha256(root / "molecules.parquet")}},
                "baselines": {"best": {"per_mol_sha256": DC.file_sha256(root / "baselines" / "best_per_mol.parquet")}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_load_frame_joins_the_cube_and_counts_the_isomers(tmp_path, monkeypatch):
    cube = _tiny_cube(tmp_path / "cube")
    monkeypatch.setattr(W, "Index", _FakeIndex)
    frame, source = W.load_frame(cube, "best")
    rows = frame.set_index("molecule_id")
    assert list(rows.index) == ["a", "b", "c"]  # the external-check molecule is left out
    assert rows.loc["a", "same_formula_candidates"] == 2 and rows.loc["b", "same_formula_candidates"] == 1
    assert rows.loc["a", "index_isomers"] == 250 and rows.loc["a", "known_isomers"] == "101 to 300"
    assert rows.loc["b", "index_isomers"] == 2000 and rows.loc["b", "known_isomers"] == "1,001 to 3,000"
    assert rows.loc["c", "crowding"] == W.NOT_AMONG and rows.loc["c", "known_isomers"] == W.NOT_AMONG
    assert rows.loc["c", "rr_noref"] == 0.0 and rows.loc["a", "rr_noref"] == 0.5  # an answer with no place scores zero
    assert list(rows["mass_band"]) == ["up to 200 Da", "300 to 348 Da", "over 600 Da"]
    assert list(rows["spectra"]) == ["1 spectrum", "2 spectra", "3 or more spectra"]
    assert rows.loc["a", "class_and_half"] == "CHO, light (348 Da or less)"
    assert source["element_class_from"] == "the cube's column" and source["known_isomers_from"]
    record = W.build_record(cube, "best", n_boot=50)
    all_row = record["pools"]["natural_products"]["all"]
    assert all_row["molecules"] == 3 and all_row["score_noref"] == 0.5 and all_row["answer_not_among_the_candidates"] == round(1 / 3, 4)
    assert "weakness map" in W.render(record)

    def no_index():
        raise FileNotFoundError("no index")

    monkeypatch.setattr(W, "Index", no_index)
    frame, source = W.load_frame(cube, "best")
    assert source["known_isomers_from"] is None and set(frame["known_isomers"]) == {"no index installed"}
    assert "Kept candidates with the answer's formula" in W.render(W.build_record(cube, "best", n_boot=50))
    with pytest.raises(ValueError, match="not frozen"):
        W.load_frame(cube, "another")
    (cube / "baselines" / "best_per_mol.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        W.load_frame(cube, "best")


@pytest.mark.slow
def test_committed_record_is_what_the_script_writes_now():
    """The page the roadmap cites must come from the installed cube's frozen baseline, not from an older run."""
    cube = DC.DEFAULT_SHARED_CUBE
    if not (cube / "manifest.json").is_file():
        pytest.skip(f"the dev04 feature cube is not installed ({cube})")
    committed = json.loads(RECORD.read_text(encoding="utf-8"))
    manifest = json.loads((cube / "manifest.json").read_text(encoding="utf-8"))
    src = committed["source"]
    same_cube = (manifest.get("baselines", {}).get(src["baseline"], {}).get("per_mol_sha256") == src["baseline_per_mol_sha256"]
                 and manifest.get("files", {}).get("molecules.parquet", {}).get("sha256") == src["molecules_parquet_sha256"])
    if not same_cube:
        pytest.skip("the installed cube is not the one the weakness map was written from: the integrator writes it again "
                    "(.venv/bin/python -I pipeline/evaluation/weakness_map.py --baseline <name> --out pipeline/results/weakness_map)")
    fresh = W.build_record(cube, src["baseline"], n_boot=committed["bootstrap_draws"])
    if fresh["source"]["known_isomers_from"] is None or fresh["source"]["element_class_from"] != src["element_class_from"]:
        pytest.skip("the isomer index or the evaluation catalog is not installed (pipeline/paths.py)")
    fresh["source"]["cube"] = src["cube"]  # the record names the cube, the run its path
    assert json.loads(json.dumps(fresh)) == committed
    page = (RECORD.parent / "README.md").read_text(encoding="utf-8")
    assert page == W.render(committed)
