"""CASMI 2022 (data/casmi2022/casmi_2022.tgz, MassFormer's copy of the challenge data): the answer key's 500 rows
matched to the DDA scans of the per-run MSPs, so that the challenge's labelled spectra go through the cleaning like
any other source (clean/sources.py `casmi2022`, group `held`: cleaned and reported, never combined into the library).

The MSPs hold every MS2 scan of every run (precursor m/z, retention time, scan number; polarity only in the file
name, `posPFP` / `negPFP`); the key gives, per compound, the run (`File`), the retention time, the precursor m/z, the
adduct, the InChIKey and the SMILES. A key row's scans are the scans of its run whose precursor is within PPM of the
key's precursor and whose retention time is within RT_WINDOW minutes of the key's; among them the apex is the scan of
the largest total ion current, and a scan is kept when its total ion current is at least TIC_SHARE of the apex's (the
body of the chromatographic peak, not its tails or the run's later re-triggers of the same mass). The choices and
their measurements are in results/benchmark/casmi2022/README.md.

  .venv/bin/python -I clean/casmi2022.py            # the mapping record: results/clean/casmi2022_mapping.{json,csv}
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from clean import DATA, RESULTS  # noqa: E402
from clean import readers as R  # noqa: E402

ARCHIVE = DATA / "casmi2022" / "casmi_2022.tgz"
PPM = 10.0  # precursor m/z tolerance between a scan and its key row
RT_WINDOW = 0.2  # minutes around the key's retention time
TIC_SHARE = 0.1  # a scan is kept when its total ion current is at least this share of the apex scan's
KEY_MEMBER = "all_meta_results.csv"
KEY_COLUMNS = {"Compound Number": "number", "File": "file", "RT [min]": "rt", "Precursor m/z (Da)": "mz", "Priority/Bonus": "priority",
               "Adduct": "adduct", "InChIKey": "inchikey", "SMILES": "smiles", "Collection": "collection", "Formula": "formula",
               "Monoisotopic Mass": "mass", "Mix or Set Number": "mix"}
INSTRUMENT = "Orbitrap (Thermo; model not recorded in this copy)"  # data/casmi2022/SOURCE.md, "Instrument and energies"
_SCAN = re.compile(r"scan=(\d+)")


def parse_key(text: str) -> list[dict]:
    """The key's rows (the file's first line is a sharing notice, the second the header)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Compound Number"))
    rows = []
    for raw in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        if not any((v or "").strip() for v in raw.values()):
            continue
        row = {KEY_COLUMNS[k]: (v or "").strip() for k, v in raw.items() if k in KEY_COLUMNS}
        row["number"] = int(row["number"])
        row["rt"], row["mz"], row["mass"] = float(row["rt"]), float(row["mz"]), float(row["mass"])
        rows.append(row)
    return rows


def polarity_of_file(name: str) -> str | None:
    s = name.lower()
    return "positive" if "pos" in s else ("negative" if "neg" in s else None)


def parse_scans(text: str, file: str) -> list[dict]:
    """The MS2 scans of one run's MSP: precursor m/z, retention time, scan number, peaks and their total."""
    out = []
    for meta, pk in R.iter_msp(text):
        m = _SCAN.search(meta.get("COMMENTS", "") or "")
        out.append({"file": file, "scan": int(m.group(1)) if m else None, "mz": float(meta["PRECURSORMZ"]), "rt": float(meta["RETENTIONTIME"]),
                    "peaks": pk, "tic": float(pk[:, 1].sum()) if pk is not None else 0.0, "n_peaks": 0 if pk is None else int(len(pk))})
    return out


def read_archive(path=ARCHIVE) -> tuple[list[dict], dict[str, list[dict]]]:
    """(key rows, scans by run) from the tgz (members casmi_2022/all_meta_results.csv and casmi_2022/all/<run>.msp) or
    from an extracted directory of the same layout (the tests' fixture)."""
    path = Path(path)
    key, scans = None, {}
    if path.is_dir():
        key = parse_key((path / KEY_MEMBER).read_text(encoding="utf-8", errors="replace"))
        for f in sorted((path / "all").glob("*.msp")):
            scans[f.stem] = parse_scans(f.read_text(encoding="utf-8", errors="replace"), f.stem)
        return key, scans
    with tarfile.open(path) as t:
        for member in sorted(t.getmembers(), key=lambda m: m.name):
            if not member.isfile():
                continue
            name = Path(member.name)
            text = t.extractfile(member).read().decode("utf-8", "replace")
            if name.name == KEY_MEMBER:
                key = parse_key(text)
            elif name.suffix == ".msp" and name.parent.name == "all":
                scans[name.stem] = parse_scans(text, name.stem)
    if key is None:
        raise ValueError(f"{path}: no {KEY_MEMBER}")
    return key, scans


def match(key: list[dict], scans: dict[str, list[dict]], ppm: float = PPM, rt_window: float = RT_WINDOW, tic_share: float = TIC_SHARE) -> tuple[list[dict], list[dict]]:
    """(matched records, one row per key row). A matched record is a kept scan with its key row's fields, its ppm and
    retention-time offsets, its share of the apex's total ion current and whether it is the apex."""
    records, per_row = [], []
    for row in key:
        run = scans.get(row["file"], [])
        in_ppm = [s for s in run if abs(s["mz"] - row["mz"]) / row["mz"] * 1e6 <= ppm]
        in_rt = [s for s in in_ppm if abs(s["rt"] - row["rt"]) <= rt_window]
        status = "matched" if in_rt else ("no_scan_within_rt_window" if in_ppm else ("no_scan_within_ppm" if run else "run_not_in_archive"))
        summary = {"number": row["number"], "file": row["file"], "adduct": row["adduct"], "status": status, "scans_in_run": len(run),
                   "scans_within_ppm": len(in_ppm), "scans_within_rt_window": len(in_rt), "scans_kept": 0, "apex_scan": None, "apex_drt": None,
                   "apex_ppm": None, "apex_tic": None, "kept_drt_min": None, "kept_drt_max": None,
                   "nearest_drt_within_ppm": (min(abs(s["rt"] - row["rt"]) for s in in_ppm) if in_ppm else None)}
        if in_rt:
            apex = max(in_rt, key=lambda s: (s["tic"], -abs(s["rt"] - row["rt"])))
            kept = [s for s in in_rt if s["tic"] >= tic_share * apex["tic"]] if apex["tic"] > 0 else [apex]
            kept.sort(key=lambda s: s["rt"])
            for s in kept:
                records.append({**row, "scan": s["scan"], "scan_mz": s["mz"], "scan_rt": s["rt"], "peaks": s["peaks"], "tic": s["tic"], "n_peaks": s["n_peaks"],
                                "drt": s["rt"] - row["rt"], "ppm_error": (s["mz"] - row["mz"]) / row["mz"] * 1e6, "tic_share": s["tic"] / apex["tic"] if apex["tic"] else 1.0,
                                "apex": s is apex, "n_kept": len(kept), "polarity": polarity_of_file(row["file"])})
            summary.update(scans_kept=len(kept), apex_scan=apex["scan"], apex_drt=round(apex["rt"] - row["rt"], 4), apex_ppm=round((apex["mz"] - row["mz"]) / row["mz"] * 1e6, 3),
                           apex_tic=apex["tic"], kept_drt_min=round(kept[0]["rt"] - row["rt"], 4), kept_drt_max=round(kept[-1]["rt"] - row["rt"], 4))
        per_row.append(summary)
    return records, per_row


def iter_casmi2022(path=ARCHIVE):
    """(meta, peaks) per kept scan, for clean.clean_source.load_records: the key row's fields and the scan's, upper-case
    keys like the other readers' records."""
    key, scans = read_archive(path)
    records, _ = match(key, scans)
    for r in records:
        meta = {"NAME": f"CASMI2022-{r['number']} {r['file']} scan {r['scan']}", "SMILES": r["smiles"], "INCHIKEY": r["inchikey"], "PRECURSOR_TYPE": r["adduct"],
                "PRECURSORMZ": r["scan_mz"], "RETENTIONTIME": r["scan_rt"], "FILE": r["file"], "SCAN": r["scan"], "COMPOUND_NUMBER": r["number"],
                "PRIORITY": r["priority"], "COLLECTION": r["collection"], "FORMULA": r["formula"], "MONOISOTOPIC_MASS": r["mass"], "MIX": r["mix"],
                "KEY_RT": r["rt"], "KEY_MZ": r["mz"], "DRT": r["drt"], "PPM": r["ppm_error"], "TIC": r["tic"], "TIC_SHARE": r["tic_share"], "APEX": r["apex"],
                "N_KEPT": r["n_kept"], "POLARITY": r["polarity"]}
        yield meta, r["peaks"]


def fields(meta: dict) -> dict:
    """The common raw-record fields of a CASMI 2022 record (clean.sources.Source.fields)."""
    return {"smiles": R._clean(meta["SMILES"]), "inchi": None, "inchikey": R._clean(meta["INCHIKEY"]), "name": meta["NAME"], "precursor_mz": float(meta["PRECURSORMZ"]),
            "adduct": R._clean(meta["PRECURSOR_TYPE"]), "polarity": meta["POLARITY"], "instrument": INSTRUMENT, "ce": None, "activation": None, "ms_level": 2.0}


def source_id(meta: dict, i: int, path: str) -> str:
    return f"casmi2022:{meta['FILE']}:{meta['SCAN']}"


def summarise(key: list[dict], scans: dict[str, list[dict]], records: list[dict], per_row: list[dict], ppm: float = PPM, rt_window: float = RT_WINDOW,
              tic_share: float = TIC_SHARE) -> dict:
    """The mapping record's counts and distributions."""
    def pct(values, qs=(10, 50, 90)):
        a = np.asarray([v for v in values if v is not None], float)
        return {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs} | {"min": round(float(a.min()), 4), "max": round(float(a.max()), 4), "n": int(len(a))} if len(a) else {"n": 0}
    matched = [r for r in per_row if r["status"] == "matched"]
    keys = {r["inchikey"] for r in key}
    return {"parameters": {"ppm": ppm, "rt_window_min": rt_window, "tic_share": tic_share},
            "archive": {"runs": len(scans), "scans": sum(len(v) for v in scans.values()), "key_rows": len(key), "key_inchikeys": len(keys),
                        "key_inchikey_first_blocks": len({k[:14] for k in keys}), "key_runs": len({r["file"] for r in key}),
                        "key_runs_missing_from_archive": sorted({r["file"] for r in key} - set(scans)), "key_adducts": dict(Counter(r["adduct"] for r in key)),
                        "key_collections": dict(Counter(r["collection"] for r in key)), "key_priority": dict(Counter(r["priority"] for r in key))},
            "rows": {"status": dict(Counter(r["status"] for r in per_row)), "unmatched": [r for r in per_row if r["status"] != "matched"],
                     "scans_within_ppm": pct([r["scans_within_ppm"] for r in per_row]), "scans_within_rt_window": pct([r["scans_within_rt_window"] for r in matched]),
                     "scans_kept": pct([r["scans_kept"] for r in matched]), "apex_drt_min": pct([r["apex_drt"] for r in matched]),
                     "apex_abs_drt_min": pct([abs(r["apex_drt"]) for r in matched]), "apex_ppm": pct([r["apex_ppm"] for r in matched]),
                     "nearest_drt_within_ppm": pct([r["nearest_drt_within_ppm"] for r in per_row]),
                     "kept_span_min": pct([r["kept_drt_max"] - r["kept_drt_min"] for r in matched])},
            "records": {"kept_scans": len(records), "apex_scans": sum(r["apex"] for r in records), "peaks_per_scan": pct([r["n_peaks"] for r in records]),
                        "tic_share": pct([r["tic_share"] for r in records]), "abs_drt_min": pct([abs(r["drt"]) for r in records]), "ppm_error": pct([r["ppm_error"] for r in records]),
                        "by_adduct": dict(Counter(r["adduct"] for r in records)), "by_polarity": dict(Counter(r["polarity"] for r in records))}}


def main() -> None:
    key, scans = read_archive()
    records, per_row = match(key, scans)
    doc = summarise(key, scans, records, per_row)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "casmi2022_mapping.json").write_text(json.dumps(doc, indent=1) + "\n")
    with open(RESULTS / "casmi2022_mapping.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_row[0]))
        w.writeheader()
        w.writerows(per_row)
    print(json.dumps({"rows": doc["rows"]["status"], "kept_scans": doc["records"]["kept_scans"], "scans_kept_per_row": doc["rows"]["scans_kept"],
                      "apex_abs_drt": doc["rows"]["apex_abs_drt_min"]}))


if __name__ == "__main__":
    main()
