"""The registry: one entry per source with its files, reader, licence, identifier, energy rule, instrument, filters
and caveat flags (docs/handoff/cleaning_handoff.md sections 5 and 6, data/DATA_AUDIT.md section 4). Train is the entry
`train`; `YES_ORDER` and `FLAGGED_ORDER` are the ingestion (and deduplication precedence) orders."""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from clean import BUILD, DATA
from clean import readers as R

LICENCE_URLS = {"by-sa/4.0": "CC BY-SA 4.0", "by/4.0": "CC BY 4.0", "by-nc-sa/4.0": "CC BY-NC-SA 4.0", "by-nc/4.0": "CC BY-NC 4.0",
                "by-nd/4.0": "CC BY-ND 4.0", "by-nc-nd/4.0": "CC BY-NC-ND 4.0", "publicdomain/zero": "CC0", "by-sa/3.0": "CC BY-SA 3.0", "by/3.0": "CC BY 3.0",
                "dl-de/by-2-0": "DL-DE-BY 2.0"}


@dataclass
class Source:
    name: str
    group: str  # train | yes | flagged | held (cleaned and reported, never combined)
    files: list  # (path, archive member or None, format: mgf | msp | tims | snyder | margherita | train)
    licence: str | Callable
    energy: str  # rule of clean.energy
    ingest_lib: str | Callable  # constant, or f(rec) -> name
    source_id: Callable  # f(meta, ordinal, path) -> identifier
    fields: Callable | None = None  # f(meta) -> raw fields; default by format
    filters: Callable | None = None  # f(rec) -> drop reason or None
    instrument: Callable | None = None  # f(rec) -> instrument string; default rec["instrument"]
    class_hint: str | None = None
    activation_override: str | None = None
    flags: Callable | None = None  # f(rec) -> list of caveat tokens
    infer_adduct: bool = False
    structure_lookup: bool = False  # resolve InChIKeys through train, COCONUT and the PubChem cache
    relative_intensities: bool | None = None  # None: detect from the base peaks
    notes: str = ""


def _m(rec: dict, key: str, default=None):
    return rec["meta"].get(key, default)


# ---- lazily loaded side tables ----
@lru_cache(maxsize=None)
def massbank_licences() -> dict:
    """Accession -> licence from MassBank.json's Dataset objects (cached under build/clean/)."""
    cache = BUILD / "massbank_licences.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for obj in json.load(open(DATA / "massbank_2026.03" / "MassBank.json", encoding="utf-8")):
        if obj.get("@type") == "Dataset" and obj.get("identifier"):
            url = obj.get("license") or ""
            out[obj["identifier"]] = next((v for k, v in LICENCE_URLS.items() if k in url), url or "unspecified")
    BUILD.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


@lru_cache(maxsize=None)
def expolib_instrument(polarity_file: str) -> str:
    """The one instrument string of an ExpoLib JSON twin (asserted unique)."""
    vals = {f"{o.get('instrument')} ({o.get('instrument_type')})" for o in R.iter_jsonl(DATA / "expolib" / f"ExpoLib1.0_{polarity_file}.json")}
    assert len(vals) == 1, vals
    return vals.pop()


@lru_cache(maxsize=None)
def cembio_chimeric() -> dict:
    """(SOURCE_LIBRARY, NAME, PEPMASS to 3 decimals) -> QUALITY_CHIMERIC from merged_library.csv, for the records that carry one."""
    out = {}
    with zipfile.ZipFile(DATA / "cembio_oxylipins" / "MSMS_libraries.zip") as z:
        text = z.open("MSMS_libraries/merged_library.csv").read().decode("utf-8", "replace")
    for row in csv.DictReader(io.StringIO(text)):
        q = (row.get("QUALITY_CHIMERIC") or "").strip()
        if q:
            try:
                out[(row.get("SOURCE_LIBRARY", "").strip(), row.get("NAME", "").strip(), round(float(row.get("PEPMASS") or 0), 3))] = q
            except ValueError:
                continue
    return out


def _deuterated(name: str | None) -> bool:
    return bool(name) and bool(re.search(r"(?:^|[\s(,-])d\d{1,2}(?:[\s),;]|$)", name, flags=re.I))


# ---- registry ----
def _mgf(name, group, path, licence, energy, ingest_lib, **kw) -> Source:
    return Source(name, group, [(path, None, "mgf")], licence, energy, ingest_lib, kw.pop("source_id", lambda m, i, p: m.get("SPECTRUMID") or m.get("SPECTRUM_ID") or f"{Path(p).stem}:{i}"), **kw)


def _mona(export: str, group: str, licence: str, energy: str, class_hint: str | None, ingest=None, filters=None) -> Source:
    z = DATA / "mona_natural_products" / f"MoNA-export-{export}-msp.zip"
    short = export.replace("_2_1_mm", "")
    return Source(f"mona_natural_products:{short}", group, [(z, R.zip_member(z, ".msp"), "msp")], licence, energy,
                  ingest or f"mona_natural_products:{short}", lambda m, i, p: m.get("DB#") or f"{short}:{i}", class_hint=class_hint, filters=filters)


def _vfnpl_lib(rec: dict) -> str:
    t = (rec.get("instrument") or "").lower()
    return "mona_natural_products:VF-NPL-" + ("QE" if "qft" in t else "QTOF" if "qtof" in t else "LTQ" if "ion trap" in t else "other")


_GS = DATA / "gnps_small_libraries"
SOURCES: dict[str, Source] = {
    "train": Source("train", "train", [(DATA / "competition" / "train.parquet", None, "train")], "competition", "train", lambda r: r["ingest_lib"],
                    lambda m, i, p: f"train:{i}", notes="the organisers' file, re-run through the same conversions"),
    "massbank_2026.03": Source("massbank_2026.03", "yes", [(DATA / "massbank_2026.03" / "MassBank_NISTformat.msp", None, "msp")],
                               lambda r: massbank_licences().get(_m(r, "DB#"), "unspecified"), "general", "massbank_2026.03",
                               lambda m, i, p: m.get("DB#") or f"massbank:{i}",
                               notes="MS2 only; GC, EI and CI records excluded by the ionisation filter; licence per accession from the JSON"),
    "gnps_library": _mgf("gnps_library", "yes", DATA / "gnps_library" / "GNPS-LIBRARY.mgf", "CC0", "none", "gnps_library",
                         flags=lambda r: [f"library_quality={_m(r, 'LIBRARYQUALITY')}"] if _m(r, "LIBRARYQUALITY") else [],
                         notes="adduct from the NAME tail; SMILES N/A is no structure; LIBRARYQUALITY carried as a flag"),
    "gnps_reframe_orbitrap": Source("gnps_reframe_orbitrap", "yes", [(p, None, "mgf") for p in sorted((DATA / "gnps_reframe_orbitrap").glob("*.mgf"))],
                                    "CC0", "none", lambda r: f"gnps_reframe_orbitrap:{Path(r['file']).stem}", lambda m, i, p: m.get("SPECTRUMID") or f"{Path(p).stem}:{i}"),
    "gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION": _mgf("gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION", "yes",
                                                                       _GS / "TUEBINGEN-NATURAL-PRODUCT-COLLECTION.mgf", "CC0", "none",
                                                                       "gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION"),
    "multims2": _mgf("multims2", "yes", DATA / "multims2" / "multims2_spectra.mgf", "CC0", "ev", "multims2",
                     source_id=lambda m, i, p: m.get("SPECTRUM_ID") or f"multims2:{i}",
                     filters=lambda r: None if (r.get("activation") or "").upper() == "CID" else "activation_not_CID",
                     instrument=lambda r: "; ".join(x for x in (_m(r, "INSTRUMENT_TYPE"), _m(r, "INSTRUMENT_NAME")) if x),
                     flags=lambda r: ([] if _m(r, "QUALITY_CHIMERIC", "PASSED") == "PASSED" else ["chimeric"])
                     + ([] if (_m(r, "SPECTYPE") in (None, "SINGLE_SCAN") and _m(r, "MERGED_ACROSS_N_SAMPLES", "1") == "1") else ["merged_scans"]),
                     notes="CID only; in-source adducts fail the adduct mapping; energy [20.0] lists in eV"),
    "boku_flavonoids": _mgf("boku_flavonoids", "yes", DATA / "boku_flavonoids" / "in-house_MSMS_library.mgf", "CC BY 4.0", "ev", "boku_flavonoids",
                            source_id=lambda m, i, p: m.get("FEATURE_ID") or f"boku:{i}", notes="CID records are ion-trap CID on the IQ-X and get the ion_trap_cid flag"),
    "utrecht_endogenous": _mgf("utrecht_endogenous", "yes", DATA / "utrecht_endogenous" / "UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf", "CC BY 4.0", "nce",
                               "utrecht_endogenous", notes="30.0 is NCE on a Q Exactive HF"),
    "expolib": Source("expolib", "yes", [(DATA / "expolib" / "ExpoLib1.0_ESI+.msp", None, "msp"), (DATA / "expolib" / "ExpoLib1.0_ESI-.msp", None, "msp")],
                      "CC BY 4.0", "v", lambda r: "expolib:" + ("ESI+" if "ESI+" in r["file"] else "ESI-"), lambda m, i, p: f"{Path(p).stem}:{i}",
                      instrument=lambda r: expolib_instrument("ESI+" if "ESI+" in r["file"] else "ESI-"), activation_override="CID",
                      notes="instrument from the JSON twin; 'HCD' on a SCIEX ZenoTOF is beam CID; [40.0] is V"),
    "cbio_inhouse": Source("cbio_inhouse", "yes", [(DATA / "cbio_inhouse" / "CBIO_Standards.msp", None, "msp")], "CC0", "ev", "cbio_inhouse",
                           lambda m, i, p: f"CBIO:{i}", instrument=lambda r: "; ".join(x for x in (_m(r, "INSTRUMENT_TYPE"), _m(r, "INSTRUMENT")) if x),
                           infer_adduct=True, structure_lookup=True, notes="MS2 only; structure from InChI or an InChIKey lookup; adduct inferred within 10 ppm"),
    "cembio_oxylipins": Source("cembio_oxylipins", "yes", [(DATA / "cembio_oxylipins" / "MSMS_libraries.zip", "MSMS_libraries/merged_library.mgf", "mgf")],
                               "CC BY 4.0", "cembio", "cembio_oxylipins",
                               lambda m, i, p: f"{m.get('SOURCE_LIBRARY', 'cembio')}:{m.get('SPECTRUM_ID') or m.get('SPECTRUMID') or m.get('FEATURE_ID') or i}",
                               filters=lambda r: "chimeric" if cembio_chimeric().get((_m(r, "SOURCE_LIBRARY", ""), _m(r, "NAME", ""), round(float(_m(r, "PEPMASS") or 0), 3)), "PASSED") != "PASSED" else None,
                               instrument=lambda r: _m(r, "INSTRUMENT") or _m(r, "SOURCE_INSTRUMENT") or _m(r, "INSTRUMENT_TYPE"),
                               notes="cluster adducts fail the adduct mapping; chimeric-flagged records dropped; energy units per instrument"),
    "mona_natural_products:BEH_C18_Natural_Products_Pos": _mona("BEH_C18_2_1_mm_Natural_Products_Pos", "yes", "unspecified", "none", None),
    "mona_natural_products:BEH_C18_Natural_Products_Neg": _mona("BEH_C18_2_1_mm_Natural_Products_Neg", "yes", "unspecified", "none", None),
    "mona_natural_products:HCD_natural_product_library": _mona("HCD_natural_product_library", "yes", "unspecified", "none", "Orbitrap"),
    "mona_natural_products:Alkaloids_QE_pos": _mona("Alkaloids_QE_pos", "yes", "unspecified", "none", "Orbitrap"),
    "mona_natural_products:Alkaloids_QE_neg": _mona("Alkaloids_QE_neg", "yes", "unspecified", "none", "Orbitrap"),
    "mona_natural_products:TOF_alkaloids_pos": _mona("TOF_alkaloids_pos", "yes", "unspecified", "none", "QTOF"),
    "mona_natural_products:TOF_alkaloids_neg": _mona("TOF_alkaloids_neg", "yes", "unspecified", "none", "QTOF"),
    "mona_natural_products:Dipeptide_pos": _mona("Dipeptide_pos", "yes", "unspecified", "none", None),
    "mona_natural_products:Dipeptide_neg": _mona("Dipeptide_neg", "yes", "unspecified", "none", None),
    "mona_natural_products:Vaniya-Fiehn_Natural_Products_Library": _mona("Vaniya-Fiehn_Natural_Products_Library", "yes", "unspecified", "vfnpl", None, ingest=_vfnpl_lib),
    "tims_bench:plant_spikein_lib": Source("tims_bench:plant_spikein_lib", "yes", [(DATA / "tims_bench" / "data_clean_2026-06-23.zip", None, "tims")], "CC BY 4.0", "none",
                                           "tims_bench:plant_spikein_lib", lambda m, i, p: f"plant_spikein_lib:{m['ROW']}",
                                           fields=lambda m: {"smiles": None, "inchi": None, "inchikey": m["INCHIKEY"] or None, "name": m["NAME"], "precursor_mz": float(m["PRECURSOR_MZ"]),
                                                             "adduct": None, "polarity": None, "instrument": "timsTOF (TIMS-Bench)", "ce": None, "activation": None, "ms_level": 2.0},
                                           infer_adduct=True, structure_lookup=True, relative_intensities=True,
                                           notes="structures through the InChIKey; adduct only by a unique match within 10 ppm; the rest stay unlabelled"),
    # optional, flagged
    "gnps_small_libraries:N-ACYL-DIPEPTIDES": _mgf("gnps_small_libraries:N-ACYL-DIPEPTIDES", "flagged", _GS / "N-ACYL-DIPEPTIDES.mgf", "CC0", "nce",
                                                   "gnps_small_libraries:N-ACYL-DIPEPTIDES",
                                                   flags=lambda r: ["isomers_unresolved"] + (["conflicting_annotations"] if "onflicting" in (r.get("name") or "") else [])),
    "gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES": _mgf("gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES", "flagged", _GS / "GNPS-SYNTHESIS-CARNITINES.mgf", "CC0", "general",
                                                           "gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES", flags=lambda r: ["synthetic_mixture", "isomers_unresolved"]),
    "gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB": _mgf("gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB", "flagged",
                                                                      _GS / "GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB.mgf", "CC BY 4.0", "general",
                                                                      "gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB",
                                                                      filters=lambda r: "deuterated" if _deuterated(r.get("name")) else None),
    # admitted 28 October 2026: the user accepted their licences, the only reason they were flagged
    "mona_natural_products:MetaboBASE": _mona("MetaboBASE", "yes", "CC BY-NC-SA 4.0", "ev", "QTOF", filters=lambda r: None if r.get("ms_level") == 2.0 else "not_ms2"),
    "snyder_ms2": Source("snyder_ms2", "yes", [(p, None, "snyder") for p in sorted((DATA / "snyder_ms2").glob("*.rda"))], "unspecified", "nce",
                         lambda r: f"snyder_ms2:{Path(r['file']).stem}", lambda m, i, p: f"{Path(p).stem}:{m['LAB_ID']}:{m['COLLISION_ENERGY']}",
                         fields=lambda m: {"smiles": R._clean(m["SMILES"]), "inchi": None, "inchikey": R._clean(m["INCHIKEY"]), "name": m["NAME"],
                                           "precursor_mz": R._num(m["PRECURSOR_MZ"]), "adduct": m["ADDUCT"], "polarity": m["IONMODE"],
                                           "instrument": "Q Exactive Plus (package metadata)", "ce": m["COLLISION_ENERGY"], "activation": "HCD", "ms_level": 2.0},
                         flags=lambda r: ["licence_unspecified"], notes="needs `uv run --with rdata`; hydrochloride entries are desalted by the largest-fragment step"),
    "casmi2022": Source("casmi2022", "held", [(DATA / "casmi2022" / "casmi_2022.tgz", None, "casmi2022")], "CC BY 4.0 (Zenodo 8399738)", "none", "casmi2022",
                        lambda m, i, p: f"casmi2022:{m['FILE']}:{m['SCAN']}", fields=lambda m: __import__("clean.casmi2022", fromlist=["fields"]).fields(m),
                        notes="the 500-row answer key matched to the runs' DDA scans (clean/casmi2022.py: 10 ppm, 0.2 min, the chromatographic peak's scans); "
                              "held out of combined.parquet (group held); Thermo Orbitrap family by the .raw native ids, model and energies not in this copy"),
    "margherita": Source("margherita", "yes", [(DATA / "margherita" / "margheRita-0.6.tar.gz", None, "margherita")], "unspecified (GPL-3 package)", "none",
                         "margherita", lambda m, i, p: f"margherita:{m['ID']}",
                         fields=lambda m: {"smiles": R._clean(m["SMILES"]), "inchi": None, "inchikey": None, "name": m["NAME"], "precursor_mz": R._num(m["PRECURSOR_MZ"]),
                                           "adduct": m["ADDUCT"] or None, "polarity": m["IONMODE"] or None, "instrument": None, "ce": m["COLLISION_ENERGY"],
                                           "activation": None, "ms_level": 2.0},
                         flags=lambda r: ["instrument_unknown", "licence_unspecified"], notes="needs `uv run --with rdata`; SWATH-derived, instrument and energy units unknown"),
}
YES_ORDER = ["massbank_2026.03", "gnps_reframe_orbitrap", "gnps_library", "multims2", "boku_flavonoids",
             "mona_natural_products:Vaniya-Fiehn_Natural_Products_Library", "gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION",
             "cembio_oxylipins", "expolib", "utrecht_endogenous", "cbio_inhouse",
             "mona_natural_products:BEH_C18_Natural_Products_Pos", "mona_natural_products:BEH_C18_Natural_Products_Neg",
             "mona_natural_products:HCD_natural_product_library", "mona_natural_products:Alkaloids_QE_pos", "mona_natural_products:Alkaloids_QE_neg",
             "mona_natural_products:TOF_alkaloids_pos", "mona_natural_products:TOF_alkaloids_neg", "mona_natural_products:Dipeptide_pos",
             "mona_natural_products:Dipeptide_neg", "tims_bench:plant_spikein_lib",
             "mona_natural_products:MetaboBASE", "snyder_ms2", "margherita"]
FLAGGED_ORDER = ["gnps_small_libraries:N-ACYL-DIPEPTIDES", "gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES",
                 "gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB"]
HELD_ORDER = ["casmi2022"]  # cleaned and reported, never combined: held out as evaluation data (results/benchmark/casmi2022/README.md)
assert set(YES_ORDER) == {k for k, s in SOURCES.items() if s.group == "yes"} and set(FLAGGED_ORDER) == {k for k, s in SOURCES.items() if s.group == "flagged"}
assert set(HELD_ORDER) == {k for k, s in SOURCES.items() if s.group == "held"}


def output_name(name: str) -> str:
    """File stem of a source's outputs (build/clean/<stem>.parquet, results/clean/<stem>.json)."""
    return name.replace(":", "__")
