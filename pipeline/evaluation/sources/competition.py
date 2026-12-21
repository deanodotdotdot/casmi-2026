"""Raw competition train rows: the organiser-designated `enveda-np-examples` acquisitions and the GNPS uploads the
existing instrument rule classes as timsTOF (train's gnps `ToF`, clean.instruments.instrument_class).

Rows are read from data/competition/train.parquet by their row ordinal, before any cleaning; the locator is
`train.parquet:<row>`, the same source id the cleaned library gives the row (`train:<row>`), which is how query
acquisitions are matched to their reference twins. The publisher's processing is the organisers' (intensities divided by
the base peak, normalized_smiles as distributed). The precursor of the Enveda rows is the provider's timsTOF measurement;
the GNPS uploads do not document theirs (unknown). Adducts are the rows' reported labels (train's canonical spelling,
with adduct_orig kept); energies are the eV lists as distributed, a list of several values being one merged spectrum.
"""
from __future__ import annotations

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from clean.instruments import instrument_class
from pipeline.evaluation.sources import (adduct_fields, decimals_of_float, instrument_fields, new_record, peaks_fields,
                                         polarity_fields)

COLUMNS = ["ingest_lib", "normalized_smiles", "inchikey", "inchikey14", "ionization_mode", "instrument_type", "adduct",
           "adduct_orig", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "num_peaks", "base_peak_intensity",
           "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]
ENVEDA = "enveda-np-examples"


def select_rows(train_path) -> dict:
    """{adapter: sorted row ordinals}: the Enveda rows and the GNPS timsTOF rows of train."""
    t = pq.read_table(train_path, columns=["ingest_lib", "instrument_type"])
    lib = t.column("ingest_lib").to_numpy(zero_copy_only=False)
    inst = t.column("instrument_type").to_numpy(zero_copy_only=False)
    classes = {s: instrument_class(s) for s in set(inst[lib == "gnps"]) if isinstance(s, str)}
    gnps = (lib == "gnps") & np.array([classes.get(s) == "timsTOF" for s in inst])
    return {"enveda_np_examples": np.flatnonzero(lib == ENVEDA), "gnps_timstof": np.flatnonzero(gnps),
            "instrument_rule": {s: classes[s] for s in sorted(classes) if classes[s] == "timsTOF"}}


def iter_rows(train_path, rows: np.ndarray):
    """(row ordinal, dict of COLUMNS) for the given ordinals, reading only the row groups that hold them."""
    f = pq.ParquetFile(train_path)
    wanted = np.sort(np.asarray(rows, np.int64))
    start = 0
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(wanted, [start, start + n])
        if hi > lo:
            local = wanted[lo:hi] - start
            t = f.read_row_group(g, columns=COLUMNS).take(local)
            d = t.to_pydict()
            for i, row in enumerate(wanted[lo:hi]):
                yield int(row), {c: d[c][i] for c in COLUMNS}
        start += n


def records(train_path, train_sha256: str, adapter: str, rows):
    """Acquisition records of the selected train rows."""
    study = {"enveda_np_examples": "competition:enveda-np-examples", "gnps_timstof": "competition:gnps_timstof"}[adapter]
    for row, r in iter_rows(train_path, rows):
        ev = r["collision_energy_ev"]
        energy_ev = [float(x) for x in ev] if ev is not None and len(ev) else None
        add = adduct_fields(r["adduct"], "train.parquet adduct (train's canonical spelling of the uploaded label)")
        pk = peaks_fields(np.column_stack([np.asarray(r["ms2_mzs"], float), np.asarray(r["ms2_normalized_intensities"], float)])
                          if r["ms2_mzs"] is not None and len(r["ms2_mzs"]) else None)
        pk["base_peak_raw"] = r["base_peak_intensity"]  # the absolute base peak the organisers kept beside the normalised list
        enveda = adapter == "enveda_np_examples"
        yield new_record(
            adapter=adapter, source_study=study, source_subcollection=r["ingest_lib"], source_record_id=f"train:{row}",
            raw_file=str(train_path), raw_sha256=train_sha256, raw_member=None, record_ordinal=row, locator=f"train.parquet:{row}",
            structure_smiles=r["normalized_smiles"], source_inchikey=r["inchikey"], name=None,
            precursor_text=repr(float(r["precursor_mz"])) if r["precursor_mz"] is not None else None,
            precursor_mz=float(r["precursor_mz"]) if r["precursor_mz"] is not None else None,
            precursor_decimals=decimals_of_float(r["precursor_mz"]),
            precursor_origin="measured" if enveda else "unknown",
            precursor_origin_evidence=("provider timsTOF acquisition (organiser-designated closest library to the test); "
                                       "values carry full float precision" if enveda else
                                       "GNPS community upload; no documentation of measured versus calculated precursor"),
            **add, **polarity_fields(add["adduct_reported"], r["ionization_mode"], "train_ionization_mode"),
            **instrument_fields(r["instrument_type"]), ms_level=2.0,
            energy_text=r["collision_energy_orig"], energy_ev=energy_ev, energy_units=r["collision_energy_orig_units"] or "unknown",
            energy_merged=(len(energy_ev) > 1) if energy_ev else None, energy_conversion="as distributed in train.parquet",
            **pk,
            publisher_preprocessing="organiser train.parquet: intensities normalised to the base peak (base_peak_intensity kept), "
                                    "structures as normalized_smiles, adduct spelling canonicalised (adduct_orig kept)",
            extra={"adduct_orig": r["adduct_orig"], "num_peaks": r["num_peaks"]})
