"""How much GLACIER's simulated spectrum changes with the collision energy, beside how much measured spectra change.

The molecules, the measured spectra and the comparison are those of FIORA's energy read
(pipeline/results/fiora/scripts/fiora_check.py, `energy`; its [M+H]+ half, the same seeded 300): MSnLib molecules
measured at a normalised energy of 20 and of 60 under [M+H]+. Two readings:

- `matched`: GLACIER (Orbitrap, as the measurements) at each measured spectrum's own energy in eV (the cleaned table's
  collision_energy_ev: NCE x precursor m/z / 500). Does the low-energy simulation fit the low-energy measurement better
  than the high-energy simulation does, and the reverse?
- `fixed`: GLACIER (QTOF, as pipeline/glacier/bulk.py runs it) at 20, 35 and 60 eV: how alike the three simulations of
  one structure are.

Cosines are the archive's, below the precursor (precursor m/z - 1.5); the precursor's share of the summed intensity and
the peaks at or above 1 % of the base peak are read on the whole spectrum (a simulation: its 256 strongest peaks).

  .venv/bin/python -I pipeline/results/glacier/scripts/energy_response.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "fiora" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fiora_check as F  # noqa: E402  peaks_of, cosine, boot_mean: the archive's comparison, as FIORA's check copied it
from pipeline.glacier import CHECKPOINT, load, simulate, strongest  # noqa: E402

N, FIXED = 300, (20.0, 35.0, 60.0)


def main() -> None:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    t0 = time.time()
    t = ds.dataset(F.COMBINED).to_table(
        columns=["molecule_key", "normalized_smiles", "adduct", "precursor_mz", "collision_energy_orig", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        filter=(pc.field("ingest_lib") == "pluskal_ms2") & pc.field("adduct").isin(["[M+H]+", "[M-H]-"]) & pc.field("collision_energy_orig").isin(["20.0", "60.0"])).to_pandas()
    t["ev"] = t["collision_energy_ev"].map(lambda v: float(v[0]))
    t = t.sort_values(["molecule_key", "adduct", "collision_energy_orig"]).groupby(["molecule_key", "adduct", "collision_energy_orig"], sort=True).head(1)
    w = t.pivot(index=["molecule_key", "adduct"], columns="collision_energy_orig", values=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "normalized_smiles", "ev"]).dropna()
    sub = w[w.index.get_level_values("adduct") == "[M+H]+"]
    pick = sub.iloc[np.sort(np.random.default_rng(F.SEED).choice(len(sub), N, replace=False))]  # FIORA's read drew these first
    model = load(CHECKPOINT, threads=4)

    def sim(smiles, energy, instrument):
        s = simulate(model, [smiles], [float(energy)], "[M+H]+", instrument, batch_size=1)[0]
        return None if s is None else strongest(s.mz, s.intensity)

    def cos(a, b, pmz):
        pk = F.peaks_of(a[0], a[1], pmz, "[M+H]+")
        return np.nan if pk is None else F.cosine(pk[0], pk[1], pk[2], np.asarray(b[0], np.float64), np.asarray(b[1], np.float64))

    def share(s, pmz):
        mz, it = np.asarray(s[0], np.float64), np.asarray(s[1], np.float64)
        return float(it[np.abs(mz - pmz) <= 0.02].sum() / it.sum())

    def peaks(s):
        it = np.asarray(s[1], np.float64)
        return int((it >= 0.01 * it.max()).sum())

    rows = []
    for (key, _), r in pick.iterrows():
        smiles, pmz = r[("normalized_smiles", "20.0")], float(r[("precursor_mz", "20.0")])
        e_lo, e_hi = float(r[("ev", "20.0")]), float(r[("ev", "60.0")])
        g_lo, g_hi = sim(smiles, e_lo, "Orbitrap"), sim(smiles, e_hi, "Orbitrap")
        fx = [sim(smiles, e, "QTOF") for e in FIXED]
        if g_lo is None or g_hi is None or any(x is None for x in fx):
            continue
        m_lo, m_hi = (r[("ms2_mzs", "20.0")], r[("ms2_normalized_intensities", "20.0")]), (r[("ms2_mzs", "60.0")], r[("ms2_normalized_intensities", "60.0")])
        rows.append({"ev_low": e_lo, "ev_high": e_hi,
                     "measured_low_vs_high": cos(m_lo, m_hi, pmz), "glacier_low_vs_high": cos(g_lo, g_hi, pmz),
                     "measured_low_glacier_low": cos(m_lo, g_lo, pmz), "measured_low_glacier_high": cos(m_lo, g_hi, pmz),
                     "measured_high_glacier_high": cos(m_hi, g_hi, pmz), "measured_high_glacier_low": cos(m_hi, g_lo, pmz),
                     "measured_precursor_share_low": share(m_lo, pmz), "measured_precursor_share_high": share(m_hi, pmz),
                     "glacier_precursor_share_low": share(g_lo, pmz), "glacier_precursor_share_high": share(g_hi, pmz),
                     "measured_peaks_low": peaks(m_lo), "measured_peaks_high": peaks(m_hi), "glacier_peaks_low": peaks(g_lo), "glacier_peaks_high": peaks(g_hi),
                     "fixed_20_vs_35": cos(fx[0], fx[1], pmz), "fixed_35_vs_60": cos(fx[1], fx[2], pmz), "fixed_20_vs_60": cos(fx[0], fx[2], pmz),
                     "fixed_precursor_share_20": share(fx[0], pmz), "fixed_precursor_share_35": share(fx[1], pmz), "fixed_precursor_share_60": share(fx[2], pmz),
                     "fixed_peaks_20": peaks(fx[0]), "fixed_peaks_35": peaks(fx[1]), "fixed_peaks_60": peaks(fx[2])})
    df = pd.DataFrame(rows)
    doc = {"what": "GLACIER's response to the collision energy beside the measured one: MSnLib molecules at NCE 20 and NCE 60, [M+H]+ (FIORA's read's molecules)",
           "written": time.strftime("%Y-%m-%d %H:%M"), "molecules": len(df), "means": {c: round(float(df[c].mean()), 4) for c in df.columns}}
    for a, b, name in (("measured_high_glacier_high", "measured_high_glacier_low", "matched_minus_mismatched_at_high"),
                       ("measured_low_glacier_low", "measured_low_glacier_high", "matched_minus_mismatched_at_low")):
        d = (df[a] - df[b]).dropna().to_numpy()
        doc[name] = {"spectra": len(d), "mean": round(float(d.mean()), 4), "ci": F.boot_mean(d)}
    doc["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(doc, indent=1))
    (Path(__file__).resolve().parents[1] / "energy_response.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
