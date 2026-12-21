"""The answer key of the competition's placeholder test.parquet, whose 1,213 rows are copies of train's enveda-180
rows (other_data.md, section 3): each placeholder spectrum is matched to the train rows with the same adduct,
precursor m/z and raw peak list, and the molecule's answer is the matched rows' structure(s). Scoring a submission
on the placeholder with benchmark/scorer.py then checks the whole prediction path end to end, cleaning included:
a library search must put every placeholder molecule's own structure first.

Run: .venv/bin/python -I scripts/placeholder_answers.py   -> build/predict/placeholder_answers.parquet
"""
from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean import DATA  # noqa: E402
from predict import BUILD, TEST_PARQUET  # noqa: E402

OUT = BUILD / "placeholder_answers.parquet"


def fingerprints(table) -> list[str]:
    """One hash per row of (adduct, precursor m/z, the raw m/z list)."""
    mz = table.column("ms2_mzs").combine_chunks()
    off, flat = mz.offsets.to_numpy(), mz.flatten().to_numpy(zero_copy_only=False)
    adducts, prec = table.column("adduct").to_pylist(), table.column("precursor_mz").to_pylist()
    return [hashlib.sha1(f"{adducts[i]}|{prec[i]!r}|".encode() + flat[off[i]:off[i + 1]].tobytes()).hexdigest() for i in range(table.num_rows)]


def main() -> None:
    test = pq.read_table(TEST_PARQUET, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs"])
    train = pq.read_table(DATA / "competition" / "train.parquet", columns=["ingest_lib", "adduct", "precursor_mz", "ms2_mzs", "normalized_smiles"])
    train = train.filter(pc.equal(train.column("ingest_lib"), "enveda-180"))
    by_fp = defaultdict(set)
    for fp, smi in zip(fingerprints(train), train.column("normalized_smiles").to_pylist()):
        by_fp[fp].add(smi)
    answers, unmatched = defaultdict(set), 0
    for mid, fp in zip(test.column("molecule_id").to_pylist(), fingerprints(test)):
        if fp in by_fp:
            answers[mid] |= by_fp[fp]
        else:
            unmatched += 1
    ids = test.column("molecule_id").unique().to_pylist()
    missing = [m for m in ids if m not in answers]
    ambiguous = sum(len(s) > 1 for s in answers.values())
    BUILD.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"molecule_id": [m for m in ids if m in answers], "smiles": [";".join(sorted(answers[m])) for m in ids if m in answers]}), OUT)
    print(f"placeholder: {test.num_rows} spectra, {len(ids)} molecules; unmatched spectra {unmatched}; molecules without an answer {len(missing)}; "
          f"molecules with several matched structures {ambiguous}; wrote {OUT}")


if __name__ == "__main__":
    main()
