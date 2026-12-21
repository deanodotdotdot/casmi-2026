"""Readers for the raw formats: MGF (GNPS `KEY=value` and RMassBank `KEY: value`), NIST-style MSP, JSON lines, text
members of zip and tar archives, TIMS-Bench's parquet-in-zip, the R-format libraries (metid .rda, margheRita .rds).
Every reader yields (meta, peaks): the record's fields as a dict with upper-case keys, and an (n, 2) float array or
None. `mgf_fields` and `msp_fields` then map the vendor keys onto the common raw-record fields. Files are read as
data only; nothing here executes or unpickles anything from data/.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np

PAIR = re.compile(r"^\s*([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)[\s:,;\t]+([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)")
INCHIKEY = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


def read_text(path: Path, member: str | None = None) -> str:
    """Text of a file, gzip file or archive member."""
    if member is not None:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z, z.open(member) as f:
                return f.read().decode("utf-8", "replace")
        with tarfile.open(path) as t:
            return t.extractfile(member).read().decode("utf-8", "replace")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return f.read().decode("utf-8", "replace")


def iter_mgf(text: str):
    """Records of an MGF: one per BEGIN IONS block; keys upper-cased; `KEY=value` or `KEY: value` lines."""
    for block in re.split(r"\nBEGIN IONS\s*\n", "\n" + text)[1:]:
        meta, peaks = {}, []
        for line in block.split("END IONS")[0].splitlines():
            line = line.strip()
            if not line:
                continue
            if line[0].isdigit():
                m = PAIR.match(line)
                if m:
                    peaks.append((float(m.group(1)), float(m.group(2))))
            else:
                k, _, v = line.partition("=") if "=" in line.split(":")[0] or ":" not in line else line.partition(":")
                meta[k.strip().upper()] = v.strip().strip('"')
        yield meta, (np.array(peaks, dtype=float) if peaks else None)


def iter_msp(text: str):
    """Records of a NIST-style MSP: `Key: value` lines, then `Num Peaks: N` and N peak lines."""
    lines = text.splitlines()
    i, meta, peaks = 0, {}, []
    while i < len(lines):
        line = lines[i]
        low = line.lower()
        if low.startswith("num peaks") or low.startswith("num_peaks"):
            n = int(re.search(r"(\d+)", line).group(1))
            for j in range(i + 1, min(i + 1 + n, len(lines))):
                for m in re.finditer(r"([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)[\s:]+([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)", lines[j]):
                    peaks.append((float(m.group(1)), float(m.group(2))))
            yield meta, (np.array(peaks, dtype=float) if peaks else None)
            meta, peaks = {}, []
            i += n + 1
        else:
            if ":" in line:
                k, _, v = line.partition(":")
                k = k.strip().upper()
                if k in meta and k in ("SYNON", "COMMENTS", "COMMENT"):
                    meta[k] += " | " + v.strip()
                else:
                    meta[k] = v.strip()
            i += 1


def iter_jsonl(path: Path):
    """Objects of a JSON-lines file (ExpoLib)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _clean(v):
    return None if v is None or str(v).strip() in ("", "N/A", "n/a", "NA", "-", "--", "nan", "None") else str(v).strip()


def _num(x):
    if x is None:
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x))
    return float(m.group(0)) if m else None


def polarity_of(x) -> str | None:
    """'positive' / 'negative' from the spellings met (POSITIVE, P, +, 1+, Positive, negative, N, -, 1-)."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("positive", "pos", "p", "+", "1+", "2+", "3+") or s.startswith("pos"):
        return "positive"
    if s in ("negative", "neg", "n", "-", "1-", "2-", "3-") or s.startswith("neg"):
        return "negative"
    return None


def adduct_from_name(name: str | None) -> str | None:
    """The adduct at the tail of a GNPS NAME: '... M+H', '... [M-H]-', '... M+Cl-'."""
    if not name:
        return None
    m = re.search(r"(\[\d?M[^\]]*\]\d?[+-]?)\s*$", name) or re.search(r"(?:^|\s)(\d?M(?:[+-][A-Za-z0-9]+)+[+-]?|M\+)\s*$", name)
    return m.group(1) if m else None


def mgf_fields(meta: dict) -> dict:
    """Common raw-record fields from an MGF record's keys (GNPS, GNPS2, MultiMS2, BOKU, Utrecht, CEMBIO)."""
    g = meta.get
    name = _clean(g("NAME") or g("COMPOUND_NAME") or g("SYS_NAME") or (g("TITLE", "") or "").split(";")[0])
    adduct = _clean(g("ADDUCT") or g("PRECURSOR_TYPE") or g("PRECURSORTYPE")) or adduct_from_name(_clean(g("NAME")))
    inchikey = _clean(g("INCHIKEY"))
    if not inchikey and INCHIKEY.match((g("INCHIAUX") or "").strip()):
        inchikey = g("INCHIAUX").strip()
    inchi = _clean(g("INCHI"))
    if inchi and not inchi.startswith("InChI="):
        inchi = "InChI=" + inchi if inchi.startswith("1S/") else None
    pol = g("IONMODE") or g("POLARITY") or g("ION_MODE")
    if not pol and g("CHARGE"):
        pol = "negative" if "-" in g("CHARGE") else "positive"
    return {"smiles": _clean(g("SMILES")), "inchi": inchi, "inchikey": inchikey, "name": name,
            "precursor_mz": _num(g("PRECURSOR_MZ") or g("PEPMASS")), "adduct": adduct, "polarity": polarity_of(pol),
            "instrument": _clean(g("INSTRUMENT_TYPE") or g("SOURCE_INSTRUMENT") or g("INSTRUMENT") or g("INSTRUMENT_NAME")),
            "ce": _clean(g("COLLISION_ENERGY") or g("CE") or g("COLLISIONENERGY")),
            "activation": _clean(g("FRAGMENTATION_METHOD") or g("METHOD") or g("FRAGMENTATION_MODE")),
            "ms_level": _num(g("MSLEVEL"))}


def msp_fields(meta: dict) -> dict:
    """Common raw-record fields from an MSP record's keys (MassBank, MoNA, ExpoLib, CBIO)."""
    g = meta.get
    comments = g("COMMENTS", "") or g("COMMENT", "") or ""
    smiles = _clean(g("SMILES"))
    if not smiles:  # MoNA: the submitter's SMILES, then the computed one, live in Comments
        found = re.findall(r'"(?:computed )?SMILES=([^"]+)"', comments)
        smiles = found[0].strip() if found else None
    inchi = _clean(g("INCHI"))
    if inchi and not inchi.startswith("InChI="):
        inchi = "InChI=" + inchi if inchi.startswith("1S/") else None
    st = (g("SPECTRUM_TYPE") or "").strip().upper()
    ms_level = 2.0 if st in ("MS2", "2") else (1.0 if st in ("MS1", "MS", "1") else (_num(g("MSLEVEL")) if g("MSLEVEL") else (3.0 if st.startswith("MS") else None)))
    return {"smiles": smiles, "inchi": inchi, "inchikey": _clean(g("INCHIKEY")), "name": _clean(g("NAME")),
            "precursor_mz": _num(g("PRECURSORMZ") or g("PRECURSOR_MZ")), "adduct": _clean(g("PRECURSOR_TYPE") or g("PRECURSORTYPE") or g("ADDUCT")),
            "polarity": polarity_of(g("ION_MODE") or g("IONMODE") or g("POLARITY")),
            "instrument": _clean(g("INSTRUMENT_TYPE") or g("INSTRUMENT")), "ce": _clean(g("COLLISION_ENERGY") or g("COLLISIONENERGY") or g("CE")),
            "activation": _clean(g("METHOD") or g("FRAGMENTATION_MODE") or g("FRAGMENTATION_METHOD")), "ms_level": ms_level}


def zip_member(path: Path, suffix: str) -> str:
    """The first member of a zip with the given suffix."""
    with zipfile.ZipFile(path) as z:
        return next(n for n in z.namelist() if n.endswith(suffix))


def iter_tims_bench_plant(path: Path):
    """TIMS-Bench plant spike-in library: (meta, peaks) with the InChIKey and the feature-level precursor m/z."""
    import pyarrow.parquet as pq
    with zipfile.ZipFile(path) as z:
        t = pq.read_table(io.BytesIO(z.open("data_clean_tmp/library_spectra/plant_spikein_lib.pq").read())).to_pandas()
    for i, r in t.iterrows():
        mz = json.loads(r["normalized_mzs"]) if isinstance(r["normalized_mzs"], str) else list(r["normalized_mzs"])
        it = json.loads(r["normalized_intensities"]) if isinstance(r["normalized_intensities"], str) else list(r["normalized_intensities"])
        meta = {"INCHIKEY": str(r.get("inchikey_2d") or ""), "NAME": str(r.get("metabolite_name") or ""), "PRECURSOR_MZ": str(r["precursor_mz"]), "ROW": str(i)}
        yield meta, (np.column_stack([np.asarray(mz, float), np.asarray(it, float)]) if len(mz) else None)


def iter_snyder(path: Path):
    """metid databaseClass .rda (Snyder lab): one record per compound, polarity and NCE; needs the `rdata` package."""
    import rdata
    obj = next(iter(rdata.conversion.convert(rdata.parser.parse_file(path)).values()))
    info = getattr(obj, "spectra.info").set_index("Lab.ID")
    data = getattr(obj, "spectra.data")
    for pol_key, polarity, adduct, mzcol in (("Spectra.positive", "positive", "[M+H]+", "mz.pos"), ("Spectra.negative", "negative", "[M-H]-", "mz.neg")):
        for lab_id, energies in data.get(pol_key, {}).items():
            row = info.loc[lab_id] if lab_id in info.index else None
            for nce, df in energies.items():
                meta = {"SMILES": str(row["SMILES.ID"]) if row is not None else "", "INCHIKEY": str(row["INCHIKEY.ID"]) if row is not None else "",
                        "NAME": str(row["Compound.name"]) if row is not None else str(lab_id), "ADDUCT": adduct, "IONMODE": polarity,
                        "PRECURSOR_MZ": str(row[mzcol]) if row is not None else "", "COLLISION_ENERGY": str(nce), "LAB_ID": str(lab_id)}
                yield meta, np.column_stack([np.asarray(df["mz"], float), np.asarray(df["intensity"], float)])


def iter_margherita(path: Path):
    """margheRita's mRlib_peaks_list.rds joined to mRlib_precursors.rds by compound name; needs `rdata`."""
    import pandas as pd
    import rdata
    with tarfile.open(path) as t:
        def load(name):
            m = next(m for m in t.getmembers() if m.name.endswith(name))
            return rdata.conversion.convert(rdata.parser.parse_data(t.extractfile(m).read()))
        peaks_list, prec = load("mRlib_peaks_list.rds"), load("mRlib_precursors.rds")
    prec = prec.assign(_name=prec["Name"].astype(str).str.strip().str.lower()).drop_duplicates("_name").set_index("_name")
    for key, e in peaks_list.items():
        name = str(np.asarray(e["Name"]).ravel()[0]).strip()
        p = prec.loc[name.lower()] if name.lower() in prec.index else None
        pm = float(np.asarray(e["PrecursorMZ"]).ravel()[0])
        polarity = adduct = ""
        if p is not None:
            for col, pol, add in (("POS", "positive", "[M+H]+"), ("NEG", "negative", "[M-H]-")):
                if pd.notna(p[col]) and abs(float(p[col]) - pm) < 0.01:
                    polarity, adduct = pol, add
        meta = {"SMILES": str(p["SMILES"]) if p is not None else "", "NAME": name, "PRECURSOR_MZ": str(pm), "ADDUCT": adduct, "IONMODE": polarity,
                "COLLISION_ENERGY": str(np.asarray(e["Collision_energy"]).ravel()[0]), "ID": str(key)}
        yield meta, np.asarray(e["peaks"], float)[:, :2]
