"""The target table: train.parquet's columns, types and conventions plus the provenance and quality columns added
by the cleaning (docs/handoff/cleaning_handoff.md section 3), and the acceptance checks of section 9."""
from __future__ import annotations

import numpy as np
import pyarrow as pa

from clean import adducts as A

TRAIN_COLUMNS = ["ingest_lib", "normalized_smiles", "inchikey", "inchikey14", "molecular_formula", "ionization_mode", "instrument_type",
                 "adduct", "adduct_orig", "precursor_mz", "precursor_error_ppm", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
                 "base_peak_intensity", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]
ADDED_COLUMNS = ["source_id", "licence", "instrument_class", "activation", "peak_discarded_share", "peak_count_raw", "label_flags",
                 "molecule_key", "observation_key"]
SCHEMA = pa.schema([
    ("ingest_lib", pa.string()), ("normalized_smiles", pa.string()), ("inchikey", pa.string()), ("inchikey14", pa.string()),
    ("molecular_formula", pa.string()), ("ionization_mode", pa.string()), ("instrument_type", pa.string()), ("adduct", pa.string()),
    ("adduct_orig", pa.string()), ("precursor_mz", pa.float64()), ("precursor_error_ppm", pa.float64()),
    ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float64())), ("num_peaks", pa.int64()),
    ("base_peak_intensity", pa.float64()), ("collision_energy_ev", pa.list_(pa.float64())), ("collision_energy_orig", pa.string()),
    ("collision_energy_orig_units", pa.string()),
    ("source_id", pa.string()), ("licence", pa.string()), ("instrument_class", pa.string()), ("activation", pa.string()),
    ("peak_discarded_share", pa.float64()), ("peak_count_raw", pa.int64()), ("label_flags", pa.string()), ("molecule_key", pa.string()),
    ("observation_key", pa.string()),
])
PPM_LIMIT = 20.0


def _list_column(values: list) -> pa.Array:
    """A list<double> column from per-row float arrays (never null) built through offsets, without Python lists."""
    lengths = np.fromiter((len(v) for v in values), dtype=np.int64, count=len(values))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    flat = np.concatenate([np.asarray(v, dtype=float) for v in values]) if len(values) else np.array([], dtype=float)
    return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()) if offsets[-1] < 2**31 else pa.array(offsets, type=pa.int64()), pa.array(flat, type=pa.float64()))


def to_table(rows: list[dict]) -> pa.Table:
    """Rows (dicts with the schema's keys) -> an arrow table in the exact schema."""
    arrays = []
    for name in SCHEMA.names:
        values = [r.get(name) for r in rows]
        if name in ("ms2_mzs", "ms2_normalized_intensities") and rows:
            arr = _list_column(values)
            if arr.type != SCHEMA.field(name).type:
                arr = arr.cast(SCHEMA.field(name).type)
        else:
            arr = pa.array([list(map(float, v)) if isinstance(v, (list, tuple, np.ndarray)) else v for v in values] if name == "collision_energy_ev" else values,
                           type=SCHEMA.field(name).type)
        arrays.append(arr)
    return pa.table(arrays, schema=SCHEMA)


def validate(table: pa.Table) -> dict:
    """Counts of rows violating each acceptance check (section 9, point 2); all zero means the table passes."""
    out = {"rows": table.num_rows, "schema_matches": table.schema.equals(SCHEMA)}
    if table.num_rows == 0:
        return out
    d = table.to_pydict() if table.num_rows < 200000 else None
    mzs = table.column("ms2_mzs").combine_chunks()
    its = table.column("ms2_normalized_intensities").combine_chunks()
    off = mzs.offsets.to_numpy()
    flat_mz = mzs.flatten().to_numpy(zero_copy_only=False)
    flat_it = its.flatten().to_numpy(zero_copy_only=False)
    n = np.diff(off)
    # ascending m/z: no negative step inside any list
    step_ok = np.ones(len(flat_mz), bool)
    step_ok[1:] = np.diff(flat_mz) >= 0
    step_ok[off[:-1]] = True  # the first element of each list has no predecessor
    out["mz_not_ascending"] = int((np.add.reduceat(~step_ok, off[:-1]) > 0)[n > 0].sum()) if len(flat_mz) else 0
    maxes = np.maximum.reduceat(flat_it, off[:-1]) if len(flat_it) else np.array([])
    out["intensity_max_not_1"] = int(((maxes != 1.0) & (n > 0)).sum()) + int((n == 0).sum())
    out["num_peaks_mismatch"] = int((table.column("num_peaks").to_numpy() != n).sum())
    adduct = table.column("adduct").to_pylist()
    mode = table.column("ionization_mode").to_pylist()
    out["ionization_inconsistent"] = sum(1 for a, m in zip(adduct, mode) if a not in A.ADDUCTS or A.polarity(a) != m)
    ppm = table.column("precursor_error_ppm").to_numpy(zero_copy_only=False)
    out["precursor_beyond_20ppm"] = int((~np.isfinite(ppm) | (np.abs(ppm) > PPM_LIMIT)).sum())
    out["missing_structure"] = int(table.column("normalized_smiles").null_count + table.column("inchikey14").null_count)
    act = table.column("activation").to_pylist()
    out["non_collisional_activation"] = sum(1 for a in act if a not in ("CID", "HCD", "unknown"))
    out["passes"] = out["schema_matches"] and all(v == 0 for k, v in out.items() if k not in ("rows", "schema_matches", "passes"))
    return out
