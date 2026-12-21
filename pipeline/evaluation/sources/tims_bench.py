"""TIMS-Bench plant spike-in standards: only the allowlisted member data_clean_tmp/library_spectra/plant_spikein_lib.pq,
recovered on its own (data/tims_bench_plant/SOURCE.md). The NIST-derived all_sorted_library_spectra.parquet elsewhere in
the distribution is never opened; the adapter refuses any other file name.

Each row carries a precursor m/z (TIMS-Bench's feature-level value from its harmonised timsTOF runs: measured), the
InChIKey of the spiked standard and its name, and the published peak list (JSON strings, relative intensities). No
adduct, polarity or collision energy is published. The structure is resolved later from the InChIKey only, exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation.sources import decimals_of_float, instrument_fields, new_record, peaks_fields

ALLOWED_MEMBER = "plant_spikein_lib.pq"


def _list(value):
    if value is None:
        return []
    return json.loads(value) if isinstance(value, str) else list(value)


def records(path, sha256: str):
    path = Path(path)
    if path.name != ALLOWED_MEMBER:
        raise ValueError(f"only the allowlisted TIMS-Bench member {ALLOWED_MEMBER} may be read, not {path.name}")
    t = pq.read_table(path).to_pydict()
    for i in range(len(t["precursor_mz"])):
        mz, it = _list(t["normalized_mzs"][i]), _list(t["normalized_intensities"][i])
        pk = peaks_fields(np.column_stack([np.asarray(mz, float), np.asarray(it, float)]) if len(mz) else None)
        pm = t["precursor_mz"][i]
        yield new_record(
            adapter="timsbench_plant", source_study="tims_bench:plant_spikein_lib", source_subcollection="plant_spikein_lib",
            source_record_id=f"plant_spikein_lib:{i}", raw_file=str(path), raw_sha256=sha256, raw_member=None, record_ordinal=i,
            locator=f"{ALLOWED_MEMBER}:{i}", source_inchikey=t["inchikey_2d"][i] or None, name=t["metabolite_name"][i] or None,
            precursor_text=repr(float(pm)) if pm is not None else None, precursor_mz=float(pm) if pm is not None else None,
            precursor_decimals=decimals_of_float(pm), precursor_origin="measured",
            precursor_origin_evidence="TIMS-Bench feature-level precursor m/z from its harmonised timsTOF runs",
            polarity=None, polarity_evidence=None, **instrument_fields("timsTOF (TIMS-Bench)"), ms_level=2.0,
            energy_text=None, energy_ev=None, energy_units="unknown", energy_merged=None, energy_conversion="no energy published",
            **pk, publisher_preprocessing="TIMS-Bench harmonised library spectra: normalized_mzs / normalized_intensities as published",
            source_flags="", extra={})
