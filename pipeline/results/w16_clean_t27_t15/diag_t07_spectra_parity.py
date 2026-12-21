"""Wave 16 Exp 3, task 3: `diag_t07_spectra_parity` hygiene check (0 CU, read-only).

Question: `pipeline/isomer_rank/stage.py:read_spectra` (lines 128-131) drops every scan whose adduct does not
normalise into `clean.adducts.ADDUCTS` BEFORE the subformula-ranker scorer (MA-1A / W13-C1) sees it. So the
`w13c1_infer_missing_adduct=True` path (scorer.py ~355) can only ever fire on adducts that ARE in `ADDUCTS` but
encode to the model vocabulary's `unknown` id. This script counts, on the public `test.parquet` placeholder and on
the dev04 (folds 0-4) spectra tables:
  - scans with a missing / blank adduct string,
  - scans whose adduct does not normalise into `ADDUCTS` (dropped by `read_spectra`),
  - scans that survive `read_spectra` but encode to the model's `unknown` adduct id (where inference fires),
  - molecules losing at least one scan, and molecules losing ALL scans (read_spectra would then raise).

Reads raw `data/` only through pyarrow (never executes or unpickles). No CASMI, no sealed, no external_check reads.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank.stage import resolve  # noqa: E402
from pipeline.paths import INPUTS, main_checkout  # noqa: E402
from pipeline.subformula_ranker.data import UNKNOWN_ADDUCT_ID, encode_adduct_id  # noqa: E402

OUT = Path(__file__).resolve().parent / "diag_t07_spectra_parity.json"
TEST_PQ = (main_checkout() or ROOT) / "data" / "competition" / "test.parquet"


def audit(mids: list, adducts: list, label: str) -> dict:
    raw_ct: Counter = Counter()
    missing = dropped = unk_model = 0
    mol_total: Counter = Counter()
    mol_dropped: Counter = Counter()
    mol_unk: Counter = Counter()
    dropped_raw: Counter = Counter()
    unk_raw: Counter = Counter()
    for mid, a in zip(mids, adducts):
        raw_ct[repr(a)] += 1
        mol_total[mid] += 1
        if a is None or (isinstance(a, str) and not a.strip()):
            missing += 1
        na = norm_adduct(a)
        if na not in ADDUCTS:
            dropped += 1
            mol_dropped[mid] += 1
            dropped_raw[repr(a)] += 1
            continue
        if encode_adduct_id(na) == UNKNOWN_ADDUCT_ID:
            unk_model += 1
            mol_unk[mid] += 1
            unk_raw[na] += 1
    all_dropped = [m for m in mol_total if mol_dropped[m] == mol_total[m]]
    return {
        "label": label,
        "n_rows": int(sum(mol_total.values())),
        "n_molecules": int(len(mol_total)),
        "rows_missing_or_blank_adduct": int(missing),
        "rows_dropped_by_read_spectra": int(dropped),
        "rows_kept_but_model_unknown_adduct": int(unk_model),
        "molecules_with_any_dropped_row": int(len(mol_dropped)),
        "molecules_with_all_rows_dropped": int(len(all_dropped)),
        "molecules_with_model_unknown_row": int(len(mol_unk)),
        "dropped_raw_adducts": dict(dropped_raw.most_common(20)),
        "model_unknown_adducts": dict(unk_raw.most_common(20)),
        "raw_adduct_counts": dict(raw_ct.most_common(30)),
    }


def main() -> int:
    res: dict = {"schema_version": "w16_diag_t07_spectra_parity/v1", "casmi_files_read": 0, "sealed_1_3_read": False}
    t = pq.read_table(TEST_PQ, columns=["molecule_id", "adduct"])
    res["public_test_parquet"] = audit(
        [str(x) for x in t.column("molecule_id").to_pylist()], t.column("adduct").to_pylist(), "public test.parquet placeholder"
    )
    _, mols, _, _ = DC.load_cube(INPUTS / "dev04_cube", channels=[])
    mols = mols[mols["dataset"].isin(DC.DEV_DATASETS)]
    mols = mols[(mols["is_dev04"] == True) & mols["fold"].astype(str).isin({"0", "1", "2", "3", "4"})]  # noqa: E712
    res["dev04"] = {}
    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower()
        keep = set(mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str))
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"
        tt = pq.read_table(resolve(sp), columns=["molecule_id", "adduct"])
        mids = [str(x) for x in tt.column("molecule_id").to_pylist()]
        ads = tt.column("adduct").to_pylist()
        sel = [i for i, m in enumerate(mids) if m in keep]
        res["dev04"][ds] = audit([mids[i] for i in sel], [ads[i] for i in sel], f"{ds} dev04 (folds 0-4)")
    res["read_spectra_rule"] = "stage.py:128-131 `a = norm_adduct(a); if a not in ADDUCTS: counts['unknown_adduct'] += 1; continue`"
    res["n_canonical_adducts"] = len(ADDUCTS)
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    for k, v in [("test", res["public_test_parquet"]), *res["dev04"].items()]:
        print(k, {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
