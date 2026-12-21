"""MA-0A: full-stack single-view oracle on the board simulator (dev_2_3), from saved per-observation results (0 CU).

Reads `build/w15_ma0a_killtest/board_obs/{a_flat,view_00..view_15}.json` (written by guarded `run_boardsim.py` runs on
identical boards). For each board observation it takes the best FINAL reciprocal rank over flat pooling and every
single-view cache, i.e. the label-using per-molecule choice of one view (or flat) judged on the final board ranks of
the reduced stack (stages 1-4 with T07/T08/T27, shipped Reach specialists; T15/T35 not refit). Pairs it against
`a_flat` with `run_boardsim.paired_board_stats` (10,000 congener-cluster resamples). Writes
`boardsim_dev_2_3_oracle.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w15_ma0a_killtest.run_boardsim import paired_board_stats  # noqa: E402

RES = Path(__file__).resolve().parent
OBS = OUT / "w15_ma0a_killtest" / "board_obs"


def main() -> int:
    base = json.loads((OBS / "a_flat.json").read_text(encoding="utf-8"))
    views = sorted(p.stem for p in OBS.glob("view_*.json"))
    runs = {v: json.loads((OBS / f"{v}.json").read_text(encoding="utf-8")) for v in views}
    for v, obs in runs.items():
        assert len(obs) == len(base)
        for a, b in zip(obs, base):
            assert a["mol_key"] == b["mol_key"] and a["board_id"] == b["board_id"], f"board mismatch in {v}"
    oracle = []
    for i, b in enumerate(base):
        cands = [b] + [runs[v][i] for v in views]
        best = max(cands, key=lambda o: float(o["mrr"]))
        oracle.append({**b, "mrr": float(best["mrr"]), "top1_final_hit": any(bool(o["top1_final_hit"]) for o in cands)})
    out = {
        "schema": "w15_ma0a_board_oracle/v1", "split": "dev_2_3", "views": views,
        "casmi_files_read": 0, "sealed_1_3_read": False,
        "oracle_vs_a_flat": paired_board_stats(oracle, base),
        "per_view_vs_a_flat_m6_sub1": {v: paired_board_stats(runs[v], base)["expected_board_mrr"]["m6_sub1_calibrated"] for v in views},
    }
    (RES / "boardsim_dev_2_3_oracle.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    e = out["oracle_vs_a_flat"]["expected_board_mrr"]["m6_sub1_calibrated"]
    print(f"board full-stack single-view oracle m6_sub1 {e['delta']:+.6f} {e['ci95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
