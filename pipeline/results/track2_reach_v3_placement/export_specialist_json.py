"""Export the frozen Reach v2 production specialist's trees to pure-NumPy JSON (Idea #15 (d)).

Reads the read-only production specialist (`monotone_logistic.json`, `monotone_hgbr.joblib`) from
the main checkout's `build/`, writes a joblib-free copy to this checkout's
`build/track2_reach_v3_placement/production_specialist_json/`, and checks that the NumPy trees give
the same probabilities as scikit-learn (max |dp| on 50,000 random rows around the training
distribution). Writes `export_specialist_json.json` beside this script.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/export_specialist_json.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

SRC = INPUTS / "track2_deep_reach_wide" / "production_specialist"
DST = OUT / "track2_reach_v3_placement" / "production_specialist_json"
RES = Path(__file__).resolve().parent


def main() -> None:
    import sklearn

    rec = LIR.export_specialist_dir_to_json(SRC, DST, n_random_probe=50_000, seed=2026)
    files = {}
    for fn in ("monotone_logistic.json", "monotone_hgbr.json", "specialist.record.json"):
        p = DST / fn
        files[fn] = {"path": str(p), "bytes": p.stat().st_size, "sha256": LIR._sha256_file(p)}
    out = {
        "source_dir": str(SRC),
        "source_joblib_sha256": rec["hgbr_json_export"]["source_joblib_sha256"],
        "fitted_sklearn_version": rec["hgbr_json_export"]["fitted_sklearn_version"],
        "local_sklearn_version": sklearn.__version__,
        "n_trees": rec["hgbr_json_export"]["n_trees"],
        "parity_random_rows": rec["hgbr_json_export"]["parity_random_rows"],
        "parity_random_max_abs_dp": rec["hgbr_json_export"]["parity_random_max_abs_dp"],
        "feature_schema": rec["feature_schema"],
        "files": files,
    }
    (RES / "export_specialist_json.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
