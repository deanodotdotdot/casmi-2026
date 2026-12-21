"""Read-only input contracts for the MA-0B CPU audit; no evaluation loader side effects."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq
from pipeline.paths import INPUTS

LOCKS = {"casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False}
LOCK_PROVIDER = None
FOLDS = ["0", "1", "2", "3", "4"]
DATASETS = ("enveda_natural_products", "timsbench_plant_standards",
            "public_natural_products", "gnps_timstof_stress")
RES = Path(__file__).resolve().parent
WORK = ROOT / "build/w15_ma0b_hygiene"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj, *, lock_flags=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags=lock_flags if lock_flags is not None else (LOCK_PROVIDER() if LOCK_PROVIDER else LOCKS)
    path.write_text(json.dumps({**obj, **flags}, indent=2, allow_nan=False) + "\n")


def dev_molecules():
    """Predicate pushdown: never materialize an external-check molecule."""
    return pq.read_table(INPUTS / "dev04_cube/molecules.parquet", filters=[
        ("is_dev04", "==", True), ("fold", "in", FOLDS)], use_threads=False).to_pandas()


def dev_base(molecules, columns=None):
    ids = molecules["molecule_id"].astype(str).tolist()
    return pq.read_table(INPUTS / "dev04_cube/base_candidates.parquet", columns=columns,
                         filters=[("molecule_id", "in", ids)], use_threads=False).to_pandas()


def evaluation_entry(dataset):
    if dataset not in DATASETS:
        raise PermissionError("dataset is outside the four permitted dev collections")
    return json.loads((INPUTS / "evaluation/index.json").read_text())["datasets"][dataset]


def dev_answers(dataset):
    """Population carries folds; answers inherit the allowlist inside their read."""
    entry = evaluation_entry(dataset)
    pop = pq.read_table(entry["population"], columns=["case_id", "fold"],
                        filters=[("fold", "in", FOLDS)], use_threads=False).to_pandas()
    ids = pop["case_id"].astype(str).tolist()
    return pq.read_table(entry["answers"], filters=[("case_id", "in", ids)],
                         use_threads=False).to_pandas()


def dev_spectra(dataset, ids):
    return pq.read_table(evaluation_entry(dataset)["queries"]["up_to_3_spectra"],
                         filters=[("molecule_id", "in", list(ids))],
                         use_threads=False).to_pandas()
