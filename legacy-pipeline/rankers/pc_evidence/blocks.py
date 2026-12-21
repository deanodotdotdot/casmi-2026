"""pc-evidence: query-level evidence-strength columns for the quick screen (round of 7 November 2026).

Seven columns per list, the same value on every row of a list, computed from the molecule's stored query spectra
(build/benchmark/tier{1,2}_queries.parquet: ms2_mzs, ms2_normalized_intensities, precursor_mz), per spectrum then
aggregated over the molecule's spectra:

  q_peaks_mean, q_peaks_min, q_peaks_max  peaks per spectrum
  q_top5_share       share of total intensity in the five most intense peaks (mean over spectra)
  q_entropy          Shannon entropy (natural log) of the intensities normalised to sum 1 (mean over spectra)
  q_below_precursor  share of total intensity at m/z < precursor_mz - 1.5 (mean over spectra)
  q_peaks_total      peaks summed over spectra

Spectra are used as stored (no re-cleaning). NaN only where a molecule has no stored spectrum (or, for the
intensity shares, where a spectrum's total intensity is zero). The columns read only the query spectra: never the
candidate tables' is_answer, tier_b or documentation columns, so the resampled tables' donor rule does not apply
(these are not documentation columns). All conditions of a molecule share its query spectra, so a value depends on
molecule_id only.

  python -I rankers/pc_evidence/blocks.py --out build/pc_evidence/blocks
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
TABLES = {
    "t2_ordinary": (BUNDLE / "candidates_t2_ordinary/candidates.parquet", "tier2"),
    "t2_resampled": (BUNDLE / "candidates_t2_resampled/candidates.parquet", "tier2"),
    "t1_ordinary": (INPUT / "build/merge/rerank_t1_top300.parquet", "tier1"),
    "t1_kept": (INPUT / "build/merge/rerank_t1_retier_top300.parquet", "tier1"),
    "t1_resampled": (INPUT / "build/merge/rerank_t1_retier_resample_top300.parquet", "tier1"),
}
KEY = ["condition", "molecule_id", "candidate_key"]
COLUMNS = ["q_peaks_mean", "q_peaks_min", "q_peaks_max", "q_top5_share", "q_entropy", "q_below_precursor",
           "q_peaks_total"]


def spectrum_stats(mzs, intens, precursor_mz: float) -> tuple[int, float, float, float]:
    mz = np.asarray(mzs if mzs is not None else [], dtype=float)
    it = np.asarray(intens if intens is not None else [], dtype=float)
    n = int(len(mz))
    total = float(it.sum()) if n else 0.0
    if n == 0 or not np.isfinite(total) or total <= 0:
        return n, np.nan, np.nan, np.nan
    p = it / total
    top5 = float(np.sort(p)[::-1][:5].sum())
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    below = float(p[mz < precursor_mz - 1.5].sum()) if np.isfinite(precursor_mz) else np.nan
    return n, top5, entropy, below


def molecule_features(path: Path) -> pd.DataFrame:
    q = pd.read_parquet(path, columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
    stats = [spectrum_stats(m, i, float(pm)) for m, i, pm in
             zip(q["ms2_mzs"], q["ms2_normalized_intensities"], q["precursor_mz"])]
    s = pd.DataFrame(stats, columns=["n", "top5", "entropy", "below"])
    s["molecule_id"] = q["molecule_id"].to_numpy()
    g = s.groupby("molecule_id")
    out = pd.DataFrame({
        "q_peaks_mean": g["n"].mean(), "q_peaks_min": g["n"].min(), "q_peaks_max": g["n"].max(),
        "q_top5_share": g["top5"].mean(), "q_entropy": g["entropy"].mean(), "q_below_precursor": g["below"].mean(),
        "q_peaks_total": g["n"].sum(),
    }).astype("float64")
    return out, {"spectra": int(len(s)), "molecules": int(out.shape[0]), "empty_spectra": int((s["n"] == 0).sum()),
                 "zero_total_spectra": int(s["top5"].isna().sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    feats, counts = {}, {}
    for tier in ("tier1", "tier2"):
        feats[tier], counts[tier] = molecule_features(INPUT / f"build/benchmark/{tier}_queries.parquet")
    summary = {"queries": counts, "blocks": {}}
    for name, (path, tier) in TABLES.items():
        rows = pd.read_parquet(path, columns=KEY)  # keys only: no is_answer, tier_b or documentation column is read
        block = rows.join(feats[tier], on="molecule_id")
        assert list(block.columns) == KEY + COLUMNS
        vals = block[COLUMNS].to_numpy()
        assert not np.isinf(vals).any()
        block.to_parquet(args.out / f"{name}.parquet", index=False)
        summary["blocks"][name] = {"rows": int(len(block)), "molecules": int(rows["molecule_id"].nunique()),
                                   "molecules_without_spectrum": int(block.loc[block["q_peaks_mean"].isna(),
                                                                               "molecule_id"].nunique()),
                                   "nan_rows": {c: int(block[c].isna().sum()) for c in COLUMNS}}
        print(name, summary["blocks"][name], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
