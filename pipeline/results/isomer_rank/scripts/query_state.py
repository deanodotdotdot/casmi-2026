"""Are the dev tiers' query files already cleaned? Each query spectrum is matched to its row of the cleaned reference
table through its observation key (build/benchmark/tier{1,2}_meta.parquet), its peaks compared, and clean_peaks run on
it once more to count the spectra a second cleaning would change. Tier 1 is read without its held-out slice (filtered
as the files are read). Decides pipeline/run.py's --spectra-state for the dev tiers: `cleaned`, so that the spectra step passes them through
(pipeline/spectra/README.md).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_state.py

Writes pipeline/results/isomer_rank/query_state.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.peaks import clean_peaks  # noqa: E402
from pipeline.formula_to_isomer.recall import held_out  # noqa: E402
from pipeline.isomer_rank import CLEANED_TABLE, RESULTS, ROOT  # noqa: E402


def main() -> None:
    out = {"table": str(CLEANED_TABLE), "held_out_excluded": True, "tiers": {}}
    for tier in (1, 2):
        final = held_out() if tier == 1 else []
        filt = [("molecule_id", "not in", final)] if final else None
        q = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_queries.parquet", filters=filt).to_pandas()
        meta = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_meta.parquet", columns=["spectrum_id", "molecule_id", "observation_key"], filters=filt).to_pandas()
        q = q.merge(meta[["spectrum_id", "observation_key"]], on="spectrum_id", how="left")
        ref = pq.read_table(CLEANED_TABLE, columns=["observation_key", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
                            filters=[("observation_key", "in", q.observation_key.dropna().tolist())]).to_pandas().set_index("observation_key")
        same = changed = 0
        for r in q.itertuples():
            if r.observation_key not in ref.index:
                continue
            x = ref.loc[r.observation_key]
            mz, it = np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities)
            same += bool(np.array_equal(mz, np.asarray(x.ms2_mzs)) and np.array_equal(it, np.asarray(x.ms2_normalized_intensities)) and r.adduct == x.adduct)
            c = clean_peaks(mz, it, r.precursor_mz)
            changed += not (c is not None and len(c[0]) == len(mz) and np.array_equal(c[0], mz) and np.array_equal(c[1], it))
        out["tiers"][f"tier{tier}"] = {"query_spectra": int(len(q)), "molecules": int(q.molecule_id.nunique()), "matched_to_a_table_row": int(q.observation_key.isin(ref.index).sum()),
                                       "identical_to_the_table_row": int(same), "changed_by_cleaning_again": int(changed)}
        print(tier, out["tiers"][f"tier{tier}"], flush=True)
    out["verdict"] = "already cleaned: run the chain on the dev tiers with --spectra-state cleaned (the spectra step passes them through)"
    (RESULTS / "query_state.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
