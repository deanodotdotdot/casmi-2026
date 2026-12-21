"""The CASMI 2022 mapping (clean/casmi2022.py) on a hand-written fixture, and its conversion into the schema."""
from pathlib import Path

import numpy as np

from clean import casmi2022 as C
from clean.chem import normalize_many
from clean.convert import Context, convert, relative_intensities
from clean.schema import SCHEMA, to_table, validate
from clean.sources import SOURCES

FIX = Path(__file__).parent / "fixtures" / "casmi2022"


def test_key_and_scans_are_read():
    key, scans = C.read_archive(FIX)
    assert [r["number"] for r in key] == [1, 2, 3, 4] and key[1]["adduct"] == "[M+FA-H]-" and key[0]["rt"] == 2.0 and key[0]["mz"] == 195.0877
    assert set(scans) == {"T_M1_posPFP_01", "T_M1_negPFP_01"} and len(scans["T_M1_posPFP_01"]) == 6
    s = scans["T_M1_posPFP_01"][0]
    assert s["scan"] == 10 and s["rt"] == 1.99 and s["n_peaks"] == 3 and s["tic"] == 1500.0


def test_match_keeps_the_peak_and_reports_the_rest():
    key, scans = C.read_archive(FIX)
    records, per_row = C.match(key, scans)
    by = {r["number"]: r for r in per_row}
    # row 1: scans 10, 12, 14, 30 and 50 are within 10 ppm (40 is 11.8 ppm off); 10, 12 and 14 within 0.2 min.
    # The apex is scan 12 (the largest total); scan 14's total is below a tenth of it, so 10 and 12 are kept.
    assert by[1]["status"] == "matched" and by[1]["scans_within_ppm"] == 5 and by[1]["scans_within_rt_window"] == 3 and by[1]["scans_kept"] == 2
    assert by[1]["apex_scan"] == 12 and abs(by[1]["apex_drt"] - 0.01) < 1e-9
    kept = [r for r in records if r["number"] == 1]
    assert [r["scan"] for r in kept] == [10, 12] and [r["apex"] for r in kept] == [False, True] and kept[0]["n_kept"] == 2
    assert abs(kept[1]["tic_share"] - 1.0) < 1e-12 and abs(kept[0]["tic_share"] - 1500 / 12000) < 1e-12 and kept[0]["polarity"] == "positive"
    # row 2: one negative scan; the adduct keeps its spelling here (the conversion maps it)
    assert by[2]["status"] == "matched" and by[2]["scans_kept"] == 1 and [r["polarity"] for r in records if r["number"] == 2] == ["negative"]
    # row 3: the same precursor at 6.00 min has a scan 0.5 min away only
    assert by[3]["status"] == "no_scan_within_rt_window" and by[3]["scans_within_ppm"] == 5 and abs(by[3]["nearest_drt_within_ppm"] - 0.5) < 1e-9
    # row 4: nothing within 10 ppm
    assert by[4]["status"] == "no_scan_within_ppm" and by[4]["scans_within_ppm"] == 0
    assert len(records) == 3
    doc = C.summarise(key, scans, records, per_row)
    assert doc["rows"]["status"] == {"matched": 2, "no_scan_within_rt_window": 1, "no_scan_within_ppm": 1} and doc["records"]["kept_scans"] == 3
    assert doc["records"]["by_polarity"] == {"positive": 2, "negative": 1} and doc["archive"]["key_inchikey_first_blocks"] == 3


def test_records_convert_into_the_schema():
    src = SOURCES["casmi2022"]
    assert src.group == "held"
    recs = []
    for i, (meta, peaks) in enumerate(C.iter_casmi2022(FIX)):
        rec = src.fields(meta)
        rec.update(meta=meta, peaks=peaks, file="fixture", source_id=src.source_id(meta, i, "fixture"), flags=[], licence=src.licence, ingest_lib=src.ingest_lib)
        recs.append(rec)
    assert [r["source_id"] for r in recs] == ["casmi2022:T_M1_posPFP_01:10", "casmi2022:T_M1_posPFP_01:12", "casmi2022:T_M1_negPFP_01:20"]
    assert not relative_intensities(recs)  # absolute counts
    ctx = Context(normalize_many([r["smiles"] for r in recs]), None, False)
    rows = [convert(r, src, ctx) for r in recs]
    assert all(r is not None for r in rows) and ctx.dropped == {}
    caffeine, glucose = rows[1], rows[2]
    assert caffeine["molecule_key"] == "RYYVLZVUVIJVGH" and caffeine["adduct"] == "[M+H]+" and abs(caffeine["precursor_error_ppm"]) < 2 and caffeine["ionization_mode"] == "positive"
    assert caffeine["instrument_class"] == "Orbitrap" and caffeine["activation"] == "HCD" and caffeine["collision_energy_ev"] is None and caffeine["collision_energy_orig_units"] == "unknown"
    assert caffeine["base_peak_intensity"] == 8000.0 and caffeine["ms2_normalized_intensities"].max() == 1.0 and caffeine["ingest_lib"] == "casmi2022"
    assert glucose["adduct"] == "[M+CH2O2-H]-" and glucose["adduct_orig"] == "[M+FA-H]-" and glucose["ionization_mode"] == "negative" and abs(glucose["precursor_error_ppm"]) < 2
    table = to_table(rows)
    assert table.schema.equals(SCHEMA) and validate(table)["passes"]
    assert len(set(table.column("observation_key").to_pylist())) == 3


def test_chosen_scans_take_the_strongest_scan_of_each_cluster():
    from benchmark.casmi2022 import chosen_scans
    hi = np.array([[100.0, 1.0], [120.0, 0.5], [150.0, 0.2]])  # one fragmentation pattern
    lo = np.array([[200.0, 1.0], [180.0, 0.4]])  # another
    recs = [{"number": 1, "peaks": hi, "tic": 10.0, "scan": 1}, {"number": 1, "peaks": hi * [1, 0.9], "tic": 30.0, "scan": 2},
            {"number": 1, "peaks": lo, "tic": 5.0, "scan": 3}, {"number": 2, "peaks": lo, "tic": 1.0, "scan": 4}]
    out = chosen_scans(recs)
    assert [(r["number"], r["scan"], r["cluster_rank"], r["cluster_size"], r["n_clusters"]) for r in out] == [(1, 2, 1, 2, 2), (1, 3, 2, 1, 2), (2, 4, 1, 1, 1)]
    assert abs(out[0]["cluster_tic_share"] - 40 / 45) < 1e-12 and out[2]["cluster_tic_share"] == 1.0
