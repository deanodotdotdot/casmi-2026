"""Readers on tiny fixtures, and the whole conversion on them."""
from pathlib import Path

import numpy as np
import pytest

from clean import readers as R
from clean.chem import normalize_many
from clean.convert import Context, convert, relative_intensities
from clean.schema import SCHEMA, to_table, validate
from clean.sources import Source

FIX = Path(__file__).parent / "fixtures"


def test_mgf_reader():
    recs = list(R.iter_mgf(R.read_text(FIX / "mini.mgf")))
    assert len(recs) == 2
    meta, peaks = recs[0]
    f = R.mgf_fields(meta)
    assert f["smiles"] == "Cn1cnc2c1c(=O)n(C)c(=O)n2C" and f["adduct"] == "M+H" and f["polarity"] == "positive" and f["precursor_mz"] == 195.0877
    assert f["instrument"] == "LC-ESI-qTof" and f["ms_level"] == 2.0 and f["inchi"] is None and peaks.shape == (4, 2)
    f2 = R.mgf_fields(recs[1][0])
    assert f2["smiles"] is None and f2["adduct"] == "[M-H]-"
    boku = list(R.iter_mgf(R.read_text(FIX / "mini_boku.mgf")))
    f3 = R.mgf_fields(boku[0][0])
    assert f3["adduct"] == "[M+H]+" and f3["ce"] == "10 eV (absolute)" and f3["activation"] == "CID" and f3["polarity"] == "positive" and f3["inchikey"].startswith("RYYV")


def test_msp_reader():
    recs = list(R.iter_msp(R.read_text(FIX / "mini.msp")))
    assert len(recs) == 3
    f = R.msp_fields(recs[0][0])
    assert f["adduct"] == "[M+H]+" and f["ms_level"] == 2.0 and f["ce"] == "30 % (nominal)" and f["instrument"] == "LC-ESI-QFT" and f["polarity"] == "positive"
    assert R.msp_fields(recs[1][0])["ms_level"] == 1.0
    mona = list(R.iter_msp(R.read_text(FIX / "mini_mona.msp")))
    assert R.msp_fields(mona[0][0])["smiles"] == "OCC(=CCNC=1N=CNC2=NC=NC21)C"
    assert R.msp_fields(mona[1][0])["smiles"] == "OC/C(C)=C/CNc1ncnc2[nH]cnc12"  # the submitter's SMILES before the computed one
    cbio = list(R.iter_msp(R.read_text(FIX / "mini_cbio.msp")))
    f = R.msp_fields(cbio[1][0])
    assert f["inchi"].startswith("InChI=1S/C8H10N4O2") and f["smiles"] is None and f["precursor_mz"] == 195.0876


def _records(path, fmt, src):
    it, fields = (R.iter_mgf, R.mgf_fields) if fmt == "mgf" else (R.iter_msp, R.msp_fields)
    out = []
    for i, (meta, peaks) in enumerate(it(R.read_text(path))):
        rec = (src.fields or fields)(meta)
        rec.update(meta=meta, peaks=peaks, file=str(path), source_id=src.source_id(meta, i, str(path)), flags=[], licence=src.licence, ingest_lib=src.ingest_lib)
        out.append(rec)
    return out


def test_convert_mgf_source():
    src = Source("t", "yes", [], "CC0", "none", "t", lambda m, i, p: m.get("SPECTRUMID"), flags=lambda r: [f"library_quality={r['meta'].get('LIBRARYQUALITY')}"])
    recs = _records(FIX / "mini.mgf", "mgf", src)
    ctx = Context(normalize_many([r["smiles"] for r in recs]), None, relative_intensities(recs))
    rows = [convert(r, src, ctx) for r in recs]
    assert rows[1] is None and ctx.dropped == {"structure": 1}
    row = rows[0]
    assert row["adduct"] == "[M+H]+" and row["adduct_orig"] == "M+H" and row["ionization_mode"] == "positive" and abs(row["precursor_error_ppm"]) < 1
    assert row["instrument_class"] == "QTOF" and row["activation"] == "CID" and row["collision_energy_ev"] is None and row["collision_energy_orig_units"] == "unknown"
    assert row["base_peak_intensity"] == 1234.5 and row["num_peaks"] == 4 and row["ms2_normalized_intensities"].max() == 1.0 and list(row["ms2_mzs"]) == sorted(row["ms2_mzs"])
    assert row["label_flags"] == "library_quality=1" and row["source_id"] == "CCMSLIB00000000001" and row["licence"] == "CC0" and row["molecule_key"] == "RYYVLZVUVIJVGH"
    table = to_table([row])
    assert table.schema.equals(SCHEMA) and validate(table)["passes"]


def test_convert_msp_source():
    src = Source("t", "yes", [], "CC BY-SA 4.0", "general", "t", lambda m, i, p: m.get("DB#"))
    recs = _records(FIX / "mini.msp", "msp", src)
    assert relative_intensities(recs)  # every base peak is 999
    ctx = Context(normalize_many([r["smiles"] for r in recs]), None, True)
    rows = [convert(r, src, ctx) for r in recs]
    assert rows[1] is None and ctx.dropped == {"filters:ms_level_1": 1}
    assert rows[0]["collision_energy_ev"] == [11.7] and rows[0]["collision_energy_orig_units"] == "NCE" and rows[0]["base_peak_intensity"] is None
    assert rows[0]["instrument_class"] == "Orbitrap" and rows[0]["activation"] == "HCD"
    berberine = rows[2]  # a permanently charged structure with [M]+: charges kept, the ion mass is the structure's mass
    assert berberine is not None and berberine["adduct"] == "[M]+" and abs(berberine["precursor_error_ppm"]) < 5 and "charged_structure" in berberine["label_flags"]
    assert berberine["collision_energy_ev"] is None and berberine["collision_energy_orig"] == "40"


def test_convert_drops():
    src = Source("t", "yes", [], "CC0", "none", "t", lambda m, i, p: "x")
    base = {"smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "inchi": None, "inchikey": None, "name": None, "precursor_mz": 195.0877, "adduct": "[M+H]+", "polarity": "positive",
            "instrument": "Orbitrap", "ce": None, "activation": None, "ms_level": 2.0, "peaks": np.array([[138.0662, 100.0]]), "meta": {}, "source_id": "x",
            "licence": "CC0", "ingest_lib": "t", "flags": []}
    chem = normalize_many([base["smiles"]])
    for change, stage in [({"precursor_mz": 196.0877}, "precursor"), ({"adduct": "[M+O+H]+"}, "adduct:unmapped"), ({"adduct": None}, "adduct:missing"),
                          ({"activation": "EAD"}, "filters:activation_EAD"), ({"instrument": "GC-EI-TOF"}, "filters:ionisation"), ({"peaks": None}, "peaks:empty"),
                          ({"ms_level": 1.0}, "filters:ms_level_1"), ({"precursor_mz": None}, "precursor:missing")]:
        ctx = Context(chem, None, False)
        assert convert({**base, **change}, src, ctx) is None and ctx.dropped == {stage: 1}, change
    ctx = Context(chem, None, False)
    row = convert({**base, "polarity": "negative"}, src, ctx)
    assert row["ionization_mode"] == "positive" and ctx.polarity_conflicts == 1
    inferred = convert({**base, "adduct": None}, Source("t", "yes", [], "CC0", "none", "t", lambda m, i, p: "x", infer_adduct=True), Context(chem, None, False))
    assert inferred["adduct"] == "[M+H]+" and inferred["adduct_orig"] is None
