"""The timsTOF precursor calibration (results/rankers/window/README.md): the library's own timsTOF rows (the Kaggle
training library, ingest_lib enveda-180, the test set's instrument and source) read their precursor m/z high by a
margin that falls with m/z. Per molecule the median of its rows' precursor_error_ppm (the cleaned table's column: the
measured precursor against the annotated structure under the row's adduct), then per precursor-m/z band the median
over molecules: the ppm a spectrum of that band is corrected by (m/z times 1 - ppm 1e-6; predict.merge.calibrated_precursor);
the same per adduct (by_adduct) for every adduct with at least MIN_ADDUCT_MOLECULES molecules, since the margin differs
by adduct ([M+H]+ about 2.2 ppm, [M-H]- 0.8, [M+Na]+ 1.0); a band without molecules takes its nearest filled band's value.

  .venv/bin/python -I rankers/window/calibration.py     # writes rankers/window/calibration_timstof.json and results/rankers/window/calibration.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

COMBINED = ROOT / "build/clean/combined.parquet"
INSTRUMENT, SOURCE = "timsTOF", "enveda-180"
EDGES = [0.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 600.0, 800.0, 1e9]  # the last band is open
MIN_ADDUCT_MOLECULES = 300
OUT = ROOT / "rankers/window/calibration_timstof.json"
RECORD = ROOT / "results/rankers/window/calibration.json"


def main() -> None:
    t0 = time.time()
    t = pq.read_table(COMBINED, columns=["ingest_lib", "precursor_mz", "precursor_error_ppm", "adduct", "molecule_key"],
                      filters=[("instrument_type", "==", INSTRUMENT), ("ingest_lib", "==", SOURCE)]).to_pandas()
    def table(frame: pd.DataFrame, keys: list) -> tuple[list, list]:
        m = frame.groupby(keys).agg(ppm=("precursor_error_ppm", "median"), mz=("precursor_mz", "median"))
        band = pd.cut(m["mz"], EDGES, right=False, labels=False)
        rows, bands = [], []
        for i in range(len(EDGES) - 1):
            s = m["ppm"][band == i]
            ppm = round(float(s.median()), 3) if len(s) else None
            rows.append({"lo": EDGES[i], "hi": EDGES[i + 1], "molecules": int(len(s)), "median_ppm": ppm,
                         "q25": round(float(s.quantile(0.25)), 3) if len(s) else None, "q75": round(float(s.quantile(0.75)), 3) if len(s) else None})
        filled = [r["median_ppm"] for r in rows]  # a band without molecules takes its nearest filled neighbour's value (the open ends)
        for i, r in enumerate(rows):
            if r["median_ppm"] is None:
                near = min((j for j in range(len(rows)) if filled[j] is not None), key=lambda j: abs(j - i))
                r["median_ppm"], r["from_band"] = filled[near], near
            bands.append([r["lo"], r["hi"], r["median_ppm"]])
        return rows, bands

    m = t.groupby("molecule_key").agg(ppm=("precursor_error_ppm", "median"), mz=("precursor_mz", "median"), rows=("precursor_mz", "size"))
    rows, bands = table(t, ["molecule_key"])
    by_adduct, by_adduct_rows = {}, {}
    for adduct, g in t.groupby("adduct"):
        if g["molecule_key"].nunique() >= MIN_ADDUCT_MOLECULES:
            by_adduct_rows[adduct], by_adduct[adduct] = table(g, ["molecule_key"])
    block = {"instrument": INSTRUMENT, "bands": bands, "by_adduct": by_adduct}
    OUT.write_text(json.dumps(block, indent=1) + "\n")
    rec = {"what": f"the precursor calibration of {INSTRUMENT} spectra from the library's {SOURCE} rows (rankers/window/calibration.py)",
           "source": str(COMBINED.relative_to(ROOT)), "rows": int(len(t)), "molecules": int(len(m)),
           "overall": {"median_ppm": round(float(m["ppm"].median()), 3), "q05": round(float(m["ppm"].quantile(0.05)), 3),
                       "q95": round(float(m["ppm"].quantile(0.95)), 3), "share_positive": round(float((m["ppm"] > 0).mean()), 3)},
           "by_adduct": {a: {"rows": int(len(g)), "median_ppm": round(float(g["precursor_error_ppm"].median()), 3)}
                         for a, g in t.groupby("adduct") if len(g) >= 1000},
           "bands": rows, "by_adduct_bands": by_adduct_rows, "min_adduct_molecules": MIN_ADDUCT_MOLECULES, "block": block,
           "seconds": round(time.time() - t0, 1)}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
