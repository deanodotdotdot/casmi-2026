"""Audit every raw library under data/ against the train.parquet schema: which fields each source carries, how
its vocabularies look, whether its structures parse, whether its precursor m/z agrees with its structure and
adduct, how many of its molecules train already has, and what its peak lists look like.

Reads the files as data only. For each source a sample of up to --n records (file order) is parsed in full; the
total record count is taken by streaming the whole file. Writes results/data_audit/audit.json and prints a table.

Run: uv run --with rdata --no-sync python -I scripts/audit_raw.py [--n 15000] [--only name,name]
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sqlite3
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "data_audit"
PAIR = re.compile(r"^\s*([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)[\s:,;\t]+([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)")
FIELDS = ["smiles", "inchi", "inchikey", "name", "formula", "precursor_mz", "adduct", "polarity", "instrument",
          "ce", "ce_units", "activation", "ms_level"]

# ---- the adduct table of README.md (exact ion masses) and the spellings seen in the wild ----
PROTON, ELECTRON, NH4, NA, K, CL, H2O, HCOOH, CH3COOH = 1.007276, 0.000549, 18.033823, 22.989218, 38.963158, 34.969402, 18.010565, 46.005479, 60.021129
ADDUCTS = {  # canonical name -> (charge, n_M, shift)
    "[M+H]+": (1, 1, PROTON), "[M+NH4]+": (1, 1, NH4), "[M-H2O+H]+": (1, 1, PROTON - H2O), "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+Na]+": (1, 1, NA), "[M+K]+": (1, 1, K), "[M-H]-": (-1, 1, -PROTON), "[M-H2O-H]-": (-1, 1, -PROTON - H2O),
    "[M+CH2O2-H]-": (-1, 1, HCOOH - PROTON), "[M+Cl]-": (-1, 1, CL), "[2M+H]+": (1, 2, PROTON), "[2M+Na]+": (1, 2, NA),
    "[2M-H]-": (-1, 2, -PROTON), "[M]+": (1, 1, -ELECTRON), "[M+C2H4O2-H]-": (-1, 1, CH3COOH - PROTON), "[M+2H]2+": (2, 1, 2 * PROTON),
    "[2M+NH4]+": (1, 2, NH4), "[2M+K]+": (1, 2, K), "[M-2H]2-": (-2, 1, -2 * PROTON), "[M+Li]+": (1, 1, 7.015455),
}
TEST_ADDUCTS = list(ADDUCTS)[:10]
SYNONYMS = {
    "[M+H4N]+": "[M+NH4]+", "[M+NH3+H]+": "[M+NH4]+", "[M+HCOO]-": "[M+CH2O2-H]-", "[M+CHO2]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-", "[M+CH2O2]-": "[M+CH2O2-H]-", "[M+FORMATE]-": "[M+CH2O2-H]-", "[M+HAC-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+C2H3O2]-": "[M+C2H4O2-H]-", "[M+ACETATE]-": "[M+C2H4O2-H]-", "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+", "[M-HO]+": "[M-H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+", "[M-H3O2]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-", "[M-H3O]-": "[M-H2O-H]-", "[M-H20-H]-": "[M-H2O-H]-", "[CAT]+": "[M]+", "[M+H2]2+": "[M+2H]2+",
    "[2M+H4N]+": "[2M+NH4]+", "[M+H]": "[M+H]+", "[M-H]": "[M-H]-", "[M+NA]+": "[M+Na]+", "[M+CL]-": "[M+Cl]-",
}


def norm_adduct(raw) -> str | None:
    """Map a raw adduct spelling onto the canonical vocabulary; None when unknown."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip().replace(" ", "")
    m = re.search(r"(\[\d?M[^\]]*\]\d?[+-]?)", s)  # take the bracketed part out of e.g. "name [M+H]+"
    if m:
        s = m.group(1)
    elif re.fullmatch(r"\d?M[+-].*", s):  # "M+H", "M-H", "2M+Na"
        sign = "-" if re.search(r"-H$|-H\b", s) and "+" not in s else "+"
        s = f"[{s}]{sign}"
    if s in ADDUCTS:
        return s
    up = s.upper()
    for k, v in SYNONYMS.items():
        if up == k.upper():
            return v
    # "[M+H]+" written as "[M+H]1+" or with charge count
    s2 = re.sub(r"\](\d)([+-])$", r"]\2", s)
    return s2 if s2 in ADDUCTS else None


def precursor_from_mass(mass: float, adduct: str) -> float:
    """Predicted precursor m/z of a neutral monoisotopic mass for a canonical adduct."""
    z, n_m, shift = ADDUCTS[adduct]
    return (n_m * mass + shift) / abs(z)


# ---- record readers: each yields dicts with FIELDS plus "peaks" (array) and "raw_keys" ----
def _num(x):
    """First float in a string, or None."""
    if x is None:
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x))
    return float(m.group(0)) if m else None


def _pol(x):
    """Polarity spellings -> 'positive' / 'negative' / None."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("positive", "pos", "p", "+", "1+", "2+", "3+") or s.startswith("pos"):
        return "positive"
    if s in ("negative", "neg", "n", "-", "1-", "2-") or s.startswith("neg"):
        return "negative"
    return s or None


def _ce(x):
    """A collision-energy string -> (value, units) with the units guessed from the text."""
    if x is None:
        return None, None
    s = str(x).strip()
    if not s:
        return None, None
    units = "NCE" if re.search(r"nce|%|nominal|\(nominal\)", s, re.I) else ("V" if re.search(r"\bV\b", s) and "eV" not in s else ("eV" if "eV" in s or "ev" in s else "unknown"))
    nums = re.findall(r"[-+]?\d*\.?\d+", s)
    return (float(nums[0]) if nums else None), units


def parse_mgf(text: str):
    """GNPS-style MGF (KEY=value, also KEY: value), one record per BEGIN IONS block."""
    for block in re.split(r"\nBEGIN IONS\s*\n", "\n" + text)[1:]:
        meta, peaks = {}, []
        for line in block.split("END IONS")[0].splitlines():
            if not line.strip():
                continue
            if line[0].isdigit():
                m = PAIR.match(line)
                if m:
                    peaks.append((float(m.group(1)), float(m.group(2))))
            else:
                k, _, v = line.partition("=") if "=" in line.split(":")[0] or ":" not in line else line.partition(":")
                meta[k.strip().upper()] = v.strip().strip('"')
        yield mgf_record(meta, peaks)


def mgf_record(meta: dict, peaks: list) -> dict:
    """Map MGF metadata keys onto the audit fields."""
    g = meta.get
    title = g("TITLE", "") or ""
    name = g("NAME") or g("COMPOUND_NAME") or g("SYS_NAME") or (title.split(";")[0] if title else None)
    adduct = g("ADDUCT") or g("PRECURSOR_TYPE") or g("PRECURSORTYPE")
    if not adduct:
        src = (g("NAME", "") or "") + " " + title
        m = re.search(r"(\[\d?M[^\]]*\]\d?[+-])", src) or re.search(r"\b(\d?M[+-][A-Za-z0-9+-]+)\s*$", g("NAME", "") or "")
        adduct = m.group(1) if m else None
    ce_raw = g("COLLISION_ENERGY") or g("CE") or g("COLLISIONENERGY")
    if ce_raw is None and "CE:" in title:
        ce_raw = title.split("CE:")[1].split(";")[0]
    ce, units = _ce(ce_raw)
    inchikey = g("INCHIKEY") or (g("INCHIAUX") if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", (g("INCHIAUX") or "").strip()) else None)
    inchi = g("INCHI") if (g("INCHI") or "").startswith("InChI=") else None
    pol = g("IONMODE") or g("POLARITY") or g("ION_MODE")
    charge = g("CHARGE", "") or ""
    if not pol and charge:
        pol = "negative" if "-" in charge else "positive"
    return {"smiles": g("SMILES") if g("SMILES") not in (None, "", "N/A", "n/a") else None, "inchi": inchi, "inchikey": inchikey, "name": name,
            "formula": g("FORMULA"), "precursor_mz": _num(g("PRECURSOR_MZ") or g("PEPMASS")), "adduct": adduct, "polarity": _pol(pol),
            "instrument": g("INSTRUMENT_TYPE") or g("SOURCE_INSTRUMENT") or g("INSTRUMENT") or g("INSTRUMENT_NAME"),
            "ce": ce, "ce_units": units, "activation": g("FRAGMENTATION_METHOD") or g("METHOD"), "ms_level": _num(g("MSLEVEL")),
            "peaks": np.array(peaks) if peaks else None, "raw_keys": list(meta)}


def parse_msp(text: str, default_polarity: str | None = None):
    """NIST-style MSP: `Key: value` lines then `Num Peaks: N` and N peak lines."""
    lines = text.splitlines()
    i, meta, peaks = 0, {}, []
    base = {"_DEFAULT_POLARITY": default_polarity} if default_polarity else {}
    meta = dict(base)
    while i < len(lines):
        line = lines[i]
        low = line.lower()
        if low.startswith("num peaks") or low.startswith("num_peaks"):
            n = int(re.search(r"(\d+)", line).group(1))
            for j in range(i + 1, min(i + 1 + n, len(lines))):
                for m in re.finditer(r"([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)[\s:]+([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)", lines[j]):
                    peaks.append((float(m.group(1)), float(m.group(2))))
            yield msp_record(meta, peaks)
            meta, peaks = dict(base), []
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


def msp_record(meta: dict, peaks: list) -> dict:
    """Map MSP metadata keys onto the audit fields (MassBank, MoNA, ExpoLib, CBIO, CleaD, CASMI)."""
    g = meta.get
    comments = g("COMMENTS", "") or g("COMMENT", "") or ""
    smiles = g("SMILES")
    if not smiles:
        m = re.search(r'"?(?:computed )?SMILES=([^"\s]+)"?', comments)
        smiles = m.group(1) if m else None
    inchi = g("INCHI") if (g("INCHI") or "").startswith("InChI=") else (("InChI=" + g("INCHI")) if (g("INCHI") or "").startswith("1S/") else None)
    ce, units = _ce(g("COLLISION_ENERGY") or g("COLLISIONENERGY") or g("CE"))
    st = (g("SPECTRUM_TYPE") or "").upper()
    ms_level = 2.0 if st in ("MS2", "2") else (1.0 if st in ("MS1", "1") else (_num(g("MSLEVEL")) if g("MSLEVEL") else None))
    pol = g("ION_MODE") or g("IONMODE") or g("POLARITY") or g("_DEFAULT_POLARITY")
    adduct = g("PRECURSOR_TYPE") or g("PRECURSORTYPE") or g("ADDUCT")
    pm, mw = _num(g("PRECURSORMZ") or g("PRECURSOR_MZ")), _num(g("MW"))
    if not adduct and pm and mw and mw > 50:  # CleaD: monoisotopic MW and precursor m/z, no ion type -> infer the adduct
        for cand, (z, n_m, shift) in ADDUCTS.items():
            if n_m == 1 and abs(z) == 1 and abs(pm - mw - shift) < 0.01 and ((z > 0) == (_pol(pol) != "negative")):
                adduct = cand
                break
    return {"smiles": smiles, "inchi": inchi, "inchikey": g("INCHIKEY"), "name": g("NAME"), "formula": g("FORMULA"),
            "precursor_mz": pm, "adduct": adduct,
            "polarity": _pol(pol), "instrument": g("INSTRUMENT_TYPE") or g("INSTRUMENT"), "ce": ce, "ce_units": units,
            "activation": g("METHOD") or g("FRAGMENTATION_MODE") or g("FRAGMENTATION_METHOD"), "ms_level": ms_level,
            "peaks": np.array(peaks) if peaks else None, "raw_keys": list(meta)}


def parse_sirius_ms(text: str) -> dict:
    """One SIRIUS .ms file (MassBank Human): accession, adduct, parent mass, MS2 peaks."""
    meta, peaks, inside = {}, [], False
    for line in text.splitlines():
        if line.startswith(">"):
            k, _, v = line[1:].partition(" ")
            meta[k.lower()] = v.strip()
            inside = k.lower().startswith(("ms2", "collision"))
        elif inside and line[:1].isdigit():
            m = PAIR.match(line)
            if m:
                peaks.append((float(m.group(1)), float(m.group(2))))
    ion = meta.get("ionization")
    return {"smiles": None, "inchi": None, "inchikey": None, "name": meta.get("compound"), "formula": meta.get("formula"),
            "precursor_mz": _num(meta.get("parentmass")), "adduct": ion, "polarity": ("negative" if ion and ion.endswith("-") else "positive" if ion else None),
            "instrument": None, "ce": None, "ce_units": None, "activation": None, "ms_level": 2.0,
            "peaks": np.array(peaks) if peaks else None, "raw_keys": list(meta)}


def read_text(path: Path, member: str | None = None, limit: int | None = None) -> str:
    """Text of a file, gzip file or archive member."""
    if member is not None:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z, z.open(member) as f:
                return (f.read(limit) if limit else f.read()).decode("utf-8", "replace")
        with tarfile.open(path) as t:
            f = t.extractfile(member)
            return (f.read(limit) if limit else f.read()).decode("utf-8", "replace")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return (f.read(limit) if limit else f.read()).decode("utf-8", "replace")


def count_records(path: Path, member: str | None, marker: re.Pattern) -> int:
    """Number of records in a (possibly archived) text file, counting lines that match `marker`."""
    n = 0
    if member is not None and path.suffix == ".zip":
        with zipfile.ZipFile(path) as z, z.open(member) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                n += bool(marker.match(line))
        return n
    if member is not None:
        with tarfile.open(path) as t:
            for line in io.TextIOWrapper(t.extractfile(member), encoding="utf-8", errors="replace"):
                n += bool(marker.match(line))
        return n
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
            n += bool(marker.match(line))
    return n


MGF_MARK, MSP_MARK = re.compile(r"^BEGIN IONS"), re.compile(r"^num[ _]peaks", re.I)
SAMPLE_BYTES = 200_000_000


def polarity_from_name(name: str) -> str | None:
    """'pos' / 'neg' in a file or member name -> polarity (CleaD members, CASMI run files)."""
    low = name.lower()
    return "positive" if re.search(r"pos", low) else ("negative" if re.search(r"neg", low) else None)


def text_source(path: Path, fmt: str, member: str | None = None):
    """(records iterator over the first SAMPLE_BYTES, total count) for an MGF or MSP file."""
    text = read_text(path, member, SAMPLE_BYTES)
    if len(text) >= SAMPLE_BYTES - 10:  # cut at the last complete record
        text = text[: text.rfind("\nBEGIN IONS") if fmt == "mgf" else text.rfind("\n\n")]
    if fmt == "mgf":
        return parse_mgf(text), count_records(path, member, MGF_MARK)
    return parse_msp(text, polarity_from_name(member or path.name)), count_records(path, member, MSP_MARK)


def mzvault_source(path: Path):
    """Records of an mzVault SQLite library; the adduct is inferred from precursor minus neutral mass."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    comp = {r[0]: r[1:] for r in con.execute("select CompoundId, Name, Formula, InChiKey, CASId, HMDBId from CompoundTable")}
    rows = con.execute("select CompoundId, PrecursorMass, NeutralMass, CollisionEnergy, Polarity, FragmentationMode, InstrumentName, "
                       "PrecursorIonType, blobMass, blobIntensity from SpectrumTable").fetchall()
    con.close()

    def gen():
        for cid, pm, nm, ce, pol, frag, inst, ptype, bm, bi in rows:
            name, formula, ik, cas, hmdb = comp.get(cid, (None,) * 5)
            adduct = ptype or None
            if not adduct and pm and nm:
                d = pm - nm
                for cand, (z, n_m, shift) in ADDUCTS.items():
                    if n_m == 1 and abs(z) == 1 and abs(d - shift) < 0.01:
                        adduct = cand
                        break
            peaks = np.column_stack([np.frombuffer(bm, "<f8"), np.frombuffer(bi, "<f8")]) if bm and bi else None
            yield {"smiles": None, "inchi": None, "inchikey": ik or None, "name": name, "formula": formula, "precursor_mz": pm,
                   "adduct": adduct, "polarity": {"+": "positive", "-": "negative"}.get(pol, pol), "instrument": inst,
                   "ce": _num(ce), "ce_units": "NCE", "activation": frag, "ms_level": 2.0, "peaks": peaks,
                   "raw_keys": ["CompoundTable", "SpectrumTable", f"CAS:{bool(cas)}", f"HMDB:{bool(hmdb)}"]}
    return gen(), len(rows)


def snyder_source(path: Path, rdata):
    """Records of a metid databaseClass .rda (Snyder lab)."""
    obj = next(iter(rdata.conversion.convert(rdata.parser.parse_file(path)).values()))
    info = getattr(obj, "spectra.info").set_index("Lab.ID")
    data = getattr(obj, "spectra.data")
    recs = []
    for pol_key, polarity, adduct, mzcol in (("Spectra.positive", "positive", "[M+H]+", "mz.pos"), ("Spectra.negative", "negative", "[M-H]-", "mz.neg")):
        for lab_id, energies in data.get(pol_key, {}).items():
            row = info.loc[lab_id] if lab_id in info.index else None
            for nce, df in energies.items():
                recs.append({"smiles": (row["SMILES.ID"] if row is not None else None), "inchi": None,
                             "inchikey": (row["INCHIKEY.ID"] if row is not None else None), "name": (row["Compound.name"] if row is not None else lab_id),
                             "formula": (row["Formula"] if row is not None else None), "precursor_mz": (float(row[mzcol]) if row is not None and pd.notna(row[mzcol]) else None),
                             "adduct": adduct, "polarity": polarity, "instrument": "Q Exactive Plus Orbitrap (metadata of the package)", "ce": _num(nce), "ce_units": "NCE",
                             "activation": "HCD", "ms_level": 2.0, "peaks": np.column_stack([np.asarray(df["mz"], float), np.asarray(df["intensity"], float)]),
                             "raw_keys": list(info.columns)[:12]})
    return iter(recs), len(recs)


def margherita_source(path: Path, rdata):
    """Records of margheRita's mRlib_peaks_list.rds joined to mRlib_precursors.rds by ID."""
    with tarfile.open(path) as t:
        def load(name):
            m = next(m for m in t.getmembers() if m.name.endswith(name))
            return rdata.conversion.convert(rdata.parser.parse_data(t.extractfile(m).read()))
        peaks_list, prec = load("mRlib_peaks_list.rds"), load("mRlib_precursors.rds")
    # the peak list ids (M1, M2, ...) and the precursor ids (L1, L2, ...) are different id spaces: join on the name
    prec = prec.assign(_name=prec["Name"].astype(str).str.strip().str.lower()).drop_duplicates("_name").set_index("_name")
    recs = []
    for key, e in peaks_list.items():
        rid = str(np.asarray(e["Name"]).ravel()[0]).strip().lower()
        p = prec.loc[rid] if rid in prec.index else None
        pm = float(np.asarray(e["PrecursorMZ"]).ravel()[0])
        polarity = adduct = None
        if p is not None:
            for col, pol, add in (("POS", "positive", "[M+H]+"), ("NEG", "negative", "[M-H]-")):
                if pd.notna(p[col]) and abs(float(p[col]) - pm) < 0.01:
                    polarity, adduct = pol, add
        recs.append({"smiles": (p["SMILES"] if p is not None else None), "inchi": None, "inchikey": None,
                     "name": str(np.asarray(e["Name"]).ravel()[0]), "formula": str(np.asarray(e["Formula"]).ravel()[0]), "precursor_mz": pm,
                     "adduct": adduct, "polarity": polarity, "instrument": None, "ce": float(np.asarray(e["Collision_energy"]).ravel()[0]),
                     "ce_units": "unknown", "activation": None, "ms_level": 2.0, "peaks": np.asarray(e["peaks"], float)[:, :2], "raw_keys": list(e)})
    return iter(recs), len(recs)


def tims_bench_sources(path: Path):
    """The two annotated TIMS-Bench libraries and the study MGFs."""
    with zipfile.ZipFile(path) as z:
        smiles_map = {k[:14]: v for k, v in json.loads(z.open("data_clean_tmp/cache/inchikey_smiles_map.json").read()).items()}
        csv = pd.read_csv(io.BytesIO(z.open("data_clean_tmp/library_spectra/reframe_smiles_list.csv").read()))
        smiles_map.update({str(k)[:14]: s for k, s in zip(csv["canonical_ikey"], csv["smile"]) if isinstance(s, str)})
        for member in ("data_clean_tmp/library_spectra/plant_spikein_lib.pq", "data_clean_tmp/library_spectra/reframe_spikein_lib.pq"):
            t = pq.read_table(io.BytesIO(z.open(member).read())).to_pandas()
            recs = []
            for _, r in t.iterrows():
                mz = json.loads(r["normalized_mzs"]) if isinstance(r["normalized_mzs"], str) else list(r["normalized_mzs"])
                it = json.loads(r["normalized_intensities"]) if isinstance(r["normalized_intensities"], str) else list(r["normalized_intensities"])
                ik = r.get("inchikey_2d")
                recs.append({"smiles": smiles_map.get(str(ik)[:14]), "inchi": None, "inchikey": ik, "name": r.get("metabolite_name"),
                             "formula": None, "precursor_mz": float(r["precursor_mz"]), "adduct": None, "polarity": None, "instrument": "timsTOF (TIMS-Bench)",
                             "ce": None, "ce_units": None, "activation": None, "ms_level": 2.0,
                             "peaks": np.column_stack([np.asarray(mz, float), np.asarray(it, float)]) if len(mz) else None, "raw_keys": list(t.columns)})
            yield f"tims_bench: {Path(member).name}", iter(recs), len(recs)
        mgfs = [m for m in z.namelist() if m.endswith("_iimn_fbmn.mgf")]
        for m in mgfs[:2]:
            text = z.open(m).read().decode("utf-8", "replace")
            yield f"tims_bench study: {Path(m).name}", parse_mgf(text), len(re.findall(r"^BEGIN IONS", text, flags=re.M))


def massbank_human_source(dirpath: Path, n_zips: int = 3):
    """Records of the first few HSA*.zip files; the total is every .ms file in every zip."""
    zips = sorted(dirpath.glob("HSA*.zip"))
    total = 0
    for z in zips:
        with zipfile.ZipFile(z) as zz:
            total += sum(1 for n in zz.namelist() if n.endswith(".ms"))

    def gen():
        for z in zips[:n_zips]:
            with zipfile.ZipFile(z) as zz:
                for n in zz.namelist():
                    if n.endswith(".ms"):
                        yield parse_sirius_ms(zz.open(n).read().decode("utf-8", "replace"))
    return gen(), total


def casmi2022_source(path: Path):
    """CASMI 2022: every per-run MSP (no structures) plus the answer key as a separate record set."""
    with tarfile.open(path) as t:
        msps = [m for m in t.getnames() if m.endswith(".msp")]
        csv = next(m for m in t.getnames() if m.endswith("all_meta_results.csv"))
        key = pd.read_csv(io.BytesIO(t.extractfile(csv).read()), skiprows=1)
    def gen():
        with tarfile.open(path) as t:
            for m in msps:
                yield from parse_msp(t.extractfile(m).read().decode("utf-8", "replace"), polarity_from_name(Path(m).name))
    total = sum(count_records(path, m, MSP_MARK) for m in msps)
    return gen(), total, key


def all_sources(rdata):
    """Yield (name, records, total[, extra]) for every source under data/."""
    d = DATA
    yield "massbank_2026.03", *text_source(d / "massbank_2026.03/MassBank_NISTformat.msp", "msp")
    yield "gnps_library", *text_source(d / "gnps_library/GNPS-LIBRARY.mgf", "mgf")
    for f in sorted((d / "gnps_small_libraries").glob("*.mgf")):
        yield f"gnps_small: {f.stem}", *text_source(f, "mgf")
    for f in sorted((d / "gnps_reframe_orbitrap").glob("*.mgf")):
        yield f"reframe: {f.stem}", *text_source(f, "mgf")
    yield "multims2", *text_source(d / "multims2/multims2_spectra.mgf", "mgf")
    yield "boku_flavonoids", *text_source(d / "boku_flavonoids/in-house_MSMS_library.mgf", "mgf")
    yield "utrecht_endogenous", *text_source(d / "utrecht_endogenous/UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf", "mgf")
    yield "expolib: ESI+", *text_source(d / "expolib/ExpoLib1.0_ESI+.msp", "msp")
    yield "expolib: ESI-", *text_source(d / "expolib/ExpoLib1.0_ESI-.msp", "msp")
    yield "cbio_inhouse", *text_source(d / "cbio_inhouse/CBIO_Standards.msp", "msp")
    cz = d / "cembio_oxylipins/MSMS_libraries.zip"
    with zipfile.ZipFile(cz) as z:
        members = [m for m in z.namelist() if m.endswith(".mgf")]
    for m in members:
        yield f"cembio: {Path(m).name}", *text_source(cz, "mgf", m)
    for z in sorted((d / "mona_natural_products").glob("*-msp.zip")):
        with zipfile.ZipFile(z) as zz:
            m = next(n for n in zz.namelist() if n.endswith(".msp"))
        yield f"mona: {z.name.replace('MoNA-export-', '').replace('-msp.zip', '')}", *text_source(z, "msp", m)
    clead = d / "clead/Library .msp.zip"
    with zipfile.ZipFile(clead) as z:
        for m in [n for n in z.namelist() if n.endswith(".msp")]:
            yield f"clead: {Path(m).name}", *text_source(clead, "msp", m)
    recs, total, key = casmi2022_source(d / "casmi2022/casmi_2022.tgz")
    yield "casmi2022 (spectra)", recs, total, {"answer_key_rows": int(len(key)), "answer_key_columns": list(key.columns),
                                               "answer_key_adducts": key["Adduct"].value_counts().to_dict() if "Adduct" in key else {}}
    yield "massbank_human", *massbank_human_source(d / "massbank_human")
    yield "luebeck_ms2", *mzvault_source(d / "luebeck_ms2/MS2_library.db")
    yield "plant_metabolite_library", *mzvault_source(d / "plant_metabolite_library/Creation of a Plant Metabolite Spectral Library for Untargeted and targeted Metabolomics.db")
    if rdata is not None:
        for f in sorted((d / "snyder_ms2").glob("*.rda")):
            yield f"snyder: {f.stem}", *snyder_source(f, rdata)
        yield "margherita", *margherita_source(d / "margherita/margheRita-0.6.tar.gz", rdata)
    yield from tims_bench_sources(d / "tims_bench/data_clean_2026-06-23.zip")


# ---- analysis ----
def train_keys() -> set[str]:
    """Distinct inchikey14 values of train.parquet."""
    col = pq.read_table(DATA / "competition" / "train.parquet", columns=["inchikey14"]).column("inchikey14")
    return set(col.unique().to_pylist())


def analyse(name: str, records, total: int, n_max: int, tkeys: set, extra: dict | None = None) -> dict:
    """Field availability, vocabularies, structure checks, train overlap and peak statistics of one source."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    rows, raw_keys = [], Counter()
    n_peaks, above1, dense, ppm_errors, keys14, mol_cache = [], [], 0, [], [], {}
    smiles_tried = smiles_ok = 0
    sample_names = []
    for r in records:
        if len(rows) >= n_max:
            break
        raw_keys.update(r.get("raw_keys") or [])
        pk = r.get("peaks")
        if pk is not None and len(pk):
            it = pk[:, 1]
            if it.max() > 0:
                n_peaks.append(len(pk))
                above1.append(int((it >= 0.01 * it.max()).sum()))
                dense += len(pk) > 500
        row = {k: r.get(k) for k in FIELDS}
        row["has_peaks"] = pk is not None and len(pk) > 0
        row["adduct_norm"] = norm_adduct(r.get("adduct"))
        # structure: parse SMILES (cached), derive key14 and exact mass
        key14 = None
        ik = r.get("inchikey")
        if isinstance(ik, str) and re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", ik.strip()):
            key14 = ik.strip()[:14]
        smi = r.get("smiles")
        mass = None
        if isinstance(smi, str) and smi and smi not in ("N/A", "n/a"):
            if smi not in mol_cache:
                smiles_tried += 1
                mol = Chem.MolFromSmiles(smi)
                mol_cache[smi] = (Chem.MolToInchiKey(mol)[:14], ExactMolWt(mol), Chem.GetFormalCharge(mol)) if mol is not None else None
            cached = mol_cache[smi]
            if cached is not None:
                if key14 is None:
                    key14 = cached[0]
                if cached[2] == 0:
                    mass = cached[1]
        row["key14"] = key14
        if mass is not None and row["adduct_norm"] in ADDUCTS and r.get("precursor_mz"):
            pred = precursor_from_mass(mass, row["adduct_norm"])
            ppm_errors.append((r["precursor_mz"] - pred) / pred * 1e6)
        if key14:
            keys14.append(key14)
        if r.get("name") and len(sample_names) < 60:
            sample_names.append(str(r["name"])[:80])
        rows.append(row)
    df = pd.DataFrame(rows)
    n = len(df)
    if n == 0:
        return {"source": name, "sampled": 0, "total": total}
    avail = {f: float(df[f].notna().mean()) if f in df else 0.0 for f in FIELDS}
    avail["peaks"] = float(df["has_peaks"].mean())
    avail["adduct_canonical"] = float(df["adduct_norm"].notna().mean())
    avail["adduct_in_test_ten"] = float(df["adduct_norm"].isin(TEST_ADDUCTS).mean())
    avail["structure_key"] = float(df["key14"].notna().mean())
    uniq = set(k for k in keys14)
    smiles_ok = sum(1 for v in mol_cache.values() if v is not None)
    ppm = np.array(ppm_errors)
    out = {
        "source": name, "sampled": n, "total": total, "availability": avail,
        "vocab": {"adduct_raw_top": Counter(df["adduct"].dropna().astype(str)).most_common(12),
                  "adduct_canonical_top": Counter(df["adduct_norm"].dropna()).most_common(12),
                  "polarity": Counter(df["polarity"].dropna().astype(str).str.lower()).most_common(6),
                  "instrument_top": Counter(df["instrument"].dropna().astype(str)).most_common(6),
                  "activation": Counter(df["activation"].dropna().astype(str).str.upper()).most_common(6),
                  "ce_units": Counter(df["ce_units"].dropna().astype(str)).most_common(5),
                  "ce_examples": sorted(set(df["ce"].dropna().round(1).tolist()))[:12],
                  "ms_level": Counter(df["ms_level"].dropna()).most_common(4),
                  "raw_keys": raw_keys.most_common(40)},
        "structures": {"smiles_distinct_tried": smiles_tried, "smiles_parse_rate": (smiles_ok / smiles_tried if smiles_tried else None),
                       "distinct_molecules": len(uniq), "molecules_in_train": (len(uniq & tkeys) / len(uniq) if uniq else None),
                       "spectra_of_train_molecules": (float(np.mean([k in tkeys for k in keys14])) if keys14 else None)},
        "precursor_check": {"n": int(len(ppm)), "median_abs_ppm": (float(np.median(np.abs(ppm))) if len(ppm) else None),
                            "within_20ppm": (float((np.abs(ppm) <= 20).mean()) if len(ppm) else None),
                            "beyond_1000ppm": (float((np.abs(ppm) > 1000).mean()) if len(ppm) else None)},
        "peaks": {"n": len(n_peaks), "p50": (int(np.median(n_peaks)) if n_peaks else None), "p90": (int(np.percentile(n_peaks, 90)) if n_peaks else None),
                  "share_gt500": (dense / len(n_peaks) if n_peaks else None), "real_peaks_p50": (int(np.median(above1)) if above1 else None)},
        "sample_names": sample_names[:40],
    }
    if extra:
        out["extra"] = extra
    return out


def main() -> None:
    """Run the audit over every source and write the JSON and a summary table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=50000, help="records parsed per source")
    ap.add_argument("--only", default="", help="comma-separated substrings of source names")
    args = ap.parse_args()
    try:
        import rdata
    except ImportError:
        rdata = None
        print("rdata not installed: Snyder and margheRita skipped (run with `uv run --with rdata`)", file=sys.stderr)
    tkeys = train_keys()
    print(f"train: {len(tkeys):,} distinct inchikey14", file=sys.stderr)
    results = []
    for item in all_sources(rdata):
        name, records, total = item[0], item[1], item[2]
        extra = item[3] if len(item) > 3 else None
        if args.only and not any(s in name for s in args.only.split(",")):
            continue
        if total and total > args.n:  # spread the sample over the file instead of taking its head
            import itertools
            records = itertools.islice(records, 0, None, max(1, total // args.n))
        try:
            r = analyse(name, records, total, args.n, tkeys, extra)
        except Exception as e:  # noqa: BLE001 - keep auditing the others
            r = {"source": name, "error": f"{type(e).__name__}: {e}"}
        results.append(r)
        a = r.get("availability", {})
        s = r.get("structures", {})
        print(f"{name:44s} total {r.get('total', 0):>8,} sampled {r.get('sampled', 0):>6,} | smiles {a.get('smiles', 0):4.0%} ikey {a.get('inchikey', 0):4.0%} "
              f"prec {a.get('precursor_mz', 0):4.0%} adduct {a.get('adduct_canonical', 0):4.0%} pol {a.get('polarity', 0):4.0%} ce {a.get('ce', 0):4.0%} "
              f"| mols {s.get('distinct_molecules', 0):>6,} in-train {s.get('molecules_in_train') if s.get('molecules_in_train') is None else round(s['molecules_in_train'], 2)}"
              + (f" | ERROR {r['error']}" if "error" in r else ""), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only and (OUT / "audit.json").exists():  # merge a partial run into the existing results
        old = {r["source"]: r for r in json.loads((OUT / "audit.json").read_text())}
        old.update({r["source"]: r for r in results})
        results = list(old.values())
    (OUT / "audit.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    print(f"wrote {OUT / 'audit.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
