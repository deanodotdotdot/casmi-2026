"""The failure study, part `spectrum`, question 4: the ceiling from real spectra. For each molecule of one dataset's
capture (spectrum_capture.py), every reference spectrum (build/isomer_rank/reference, read-only) of the answer and of
every other candidate of the answer's formula, compared with each of the molecule's query spectra:

  cosine     the stage's library cosine (cosine.py: every peak, 0.01 Da)
  entropy    the entropy similarity of the analogue search (analogue.modified_cosine: below each precursor minus
             LOSS_MIN; peaks matched directly or shifted by the precursor difference, which is 0 for the same ion)
  glacier_style  GLACIER's term's comparison (simulated.cosine) with the reference spectrum in place of the simulation,
             unshifted: what a simulator that reproduced this real spectrum would score (NaN for a query GLACIER's term
             does not compare)
  glacier_term_from_mh  for an [M+H]+ reference spectrum only: GLACIER's term's comparison exactly as the term makes it
             with its [M+H]+ simulation (moved by -2 protons for a negative-mode query): what a perfect [M+H]+ simulator
             would score against this query
  twin       the reference spectrum is one of the query's own twins (the evaluation's hide_twins.parquet): the
             board-like condition hides it
  the reference spectrum's adduct, ionisation mode, instrument class and library (the cleaned table, by observation key)

Writes build/failure_study/spectrum/<dataset>_reference_pairs.parquet.

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_reference.py DATASET
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.isomer_rank import CLEANED_TABLE, REFERENCE_DIR  # noqa: E402
from pipeline.isomer_rank.analogue import modified_cosine  # noqa: E402
from pipeline.isomer_rank.cosine import cosine  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402
from spectrum_capture import OUT, SAVED, spectra_path  # noqa: E402


def main():
    ds = sys.argv[1]
    t0 = time.time()
    saved = SAVED[ds]
    rec = json.loads((saved / "record.json").read_text())
    twins = pd.read_parquet(saved.parent / "hide_twins.parquet", columns=["molecule_id", "observation_key"])
    cap = pd.read_parquet(OUT / f"{ds}_all.parquet", columns=["molecule_id", "key", "formula_key", "is_answer", "shortlisted", "rank"])
    ans = cap[cap.is_answer].sort_values("rank").drop_duplicates("molecule_id")
    same = cap.merge(ans[["molecule_id", "formula_key"]], on=["molecule_id", "formula_key"])  # the answer's formula's candidates
    ref = Reference(REFERENCE_DIR)
    ki = ref.key_index(same.key.tolist())
    same = same[ki >= 0].assign(ki=ki[ki >= 0])
    print(f"[{ds}] {len(same):,} candidates of the answers' formulas with reference spectra, {same.molecule_id.nunique()} molecules; "
          f"answers with a reference: {int(same.is_answer.sum())} ({time.time() - t0:.0f} s)", flush=True)
    # each key's spectra: the reference file is sorted by key
    sk = np.asarray(ref.spectrum_key, np.int64)
    k_start = np.searchsorted(sk, np.arange(len(ref.keys) + 1))
    obs = np.asarray(ref.spectrum_observation_key)
    rows_needed = np.unique(np.concatenate([np.arange(k_start[k], k_start[k + 1]) for k in same.ki.unique()])) if len(same) else np.zeros(0, np.int64)
    want = pa.array([o.decode() for o in obs[rows_needed]], pa.string())
    meta = pq.read_table(CLEANED_TABLE, columns=["observation_key", "instrument_class", "ingest_lib", "ionization_mode"],
                         filters=pc.field("observation_key").isin(want)).to_pandas().drop_duplicates("observation_key").set_index("observation_key")
    print(f"[{ds}] {len(rows_needed):,} reference spectra, their metadata read ({time.time() - t0:.0f} s)", flush=True)
    twin_set = set(zip(twins.molecule_id, twins.observation_key))
    q = pq.read_table(spectra_path(rec), columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "instrument_type"]).to_pandas()
    q["adduct"] = q.adduct.map(norm_adduct)
    q["position"] = q.groupby("molecule_id").cumcount()
    qs = {m: g for m, g in q.groupby("molecule_id")}
    out = []
    for r in same.itertuples(index=False):
        rows = np.arange(k_start[r.ki], k_start[r.ki + 1])
        for qr in qs[r.molecule_id].itertuples(index=False):
            qm, qi, qp = np.asarray(qr.ms2_mzs, float), np.asarray(qr.ms2_normalized_intensities, float), float(qr.precursor_mz)
            comp = simulated.comparable(qm, qi, qp, qr.adduct)  # the query as GLACIER's term compares it (None: [M+Na]+, [M+K]+)
            for j in rows:
                a, b = int(ref.spectrum_peak_starts[j]), int(ref.spectrum_peak_starts[j + 1])
                rm, ri = np.asarray(ref.peak_mz[a:b]), np.asarray(ref.peak_intensity[a:b])
                rp = float(ref.spectrum_precursor_mz[j])
                c = cosine(qm, qi, rm, ri)
                _, e, n = modified_cosine(qm, qi, qp, rm, ri, rp)
                g = simulated.cosine(comp[0], comp[1], comp[2], rm, ri) if comp is not None else np.nan  # the reference as a perfect simulation
                ra = ref.adducts[int(ref.spectrum_adduct[j])]
                gt = simulated.cosine(comp[0], comp[1], comp[2], rm + comp[3], ri) if comp is not None and ra == "[M+H]+" else np.nan  # as the term reads [M+H]+
                ok = obs[j].decode()
                m = meta.loc[ok] if ok in meta.index else None
                out.append((r.molecule_id, int(qr.position), qr.adduct, r.key, bool(r.is_answer), int(j), ok, ra,
                            "+" if ADDUCTS.get(ra, (0,))[0] > 0 else "-", None if m is None else m.instrument_class, None if m is None else m.ingest_lib,
                            (r.molecule_id, ok) in twin_set, c, e, n, g, gt))
    t = pd.DataFrame(out, columns=["molecule_id", "position", "query_adduct", "key", "is_answer", "ref_row", "observation_key", "ref_adduct", "ref_mode",
                                   "ref_instrument", "ref_library", "twin", "cosine", "entropy", "matched", "glacier_style", "glacier_term_from_mh"])
    t.to_parquet(OUT / f"{ds}_reference_pairs.parquet", index=False)
    print(f"[{ds}] wrote {len(t):,} (query spectrum, reference spectrum) pairs; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
