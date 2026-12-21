"""Fit the production specialist that the kept change ships: the shipped pool, schema v1, the tier policy chosen on
all five development folds.

Phase 2 measured the tiered placement with specialists refit out of fold on the shipped (`live`) pool: `wide` plus
glyco and MMP candidates at the production settings. The frozen production specialist was fitted on the `wide` pool
alone, so the kept change ships a specialist refit the same way on all of folds 0 to 4: Condition B (answer deleted),
noref, NP weight 2.0 and GNPS 1.0, `random_state = 42`, schema v1. Its policy is the Reach v2 policy with the tier
thresholds that the nested selection chose on all five folds (`placement_selection.json`, `live_v1`, `all`, `final`).
No molecule whose answer is on the held-out list (`legacy-pipeline/benchmark/frozen/final_slice_t1.txt`) is trained
on, and the `external_check` fold is never used. Writes to `build/track2_reach_v3_placement/production_specialist_live_tiered/`
(`monotone_logistic.json`, `monotone_hgbr.json` with its NumPy parity check, `specialist.record.json`, and the legacy
joblib) and `fit_production_live.json` here.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/fit_production_live.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

OUT_DIR = OUT / "track2_reach_v3_placement" / "production_specialist_live_tiered"
HELD_OUT = WT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"


def _load_r():
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", HERE / "run_phase2_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    R = _load_r()
    LIR = R.LIR
    cache = R.DEFAULT_CACHE
    inputs = R.score_inputs(cache, require_manifest=True)
    st = R.load_static(cache)
    items = R.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1)

    held_ids = {ln.strip() for ln in HELD_OUT.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    ans = pq.read_table(INPUTS / "benchmark" / "tier1_answers.parquet", columns=["molecule_id", "inchikey14"]).to_pandas()
    held_keys = set(ans.loc[ans["molecule_id"].astype(str).isin(held_ids), "inchikey14"].astype(str))
    excluded = [it["molecule_id"] for it in items if it["fold"] in R.FOLDS and {str(k)[:14] for k in it["tkeys"]} & held_keys]
    tr = [it for it in items if it["fold"] in R.FOLDS and it["molecule_id"] not in set(excluded) and len(it["XB"]) > 0]
    X = np.vstack([it["XB"] for it in tr])
    y = np.concatenate([it["yB"] for it in tr])
    w = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])

    pick = json.loads((HERE / "placement_selection.json").read_text(encoding="utf-8"))["live_v1"]["picks"]["all"]["final"]
    policy = replace(
        R.REACH_V2_POLICY,
        prob_threshold_slot1=pick["prob_threshold_slot1"], prob_threshold_slot2=pick["prob_threshold_slot1"],
        tier3_prob=pick["tier3_prob"], tier3_margin=pick["tier3_margin"],
        tier2_prob=pick["tier2_prob"], tier2_margin=pick["tier2_margin"],
    )
    policy.validate()
    commit = subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=WT, capture_output=True, text=True).stdout.strip()
    provenance = {
        "train_mode": "noref_mB_live_pool_v1",
        "pool": R.POOLS["live"],
        "folds": list(R.FOLDS),
        "external_check_fold_used": False,
        "np_weight": 2.0, "gnps_weight": 1.0,
        "n_molecules": len(tr), "n_rows": int(len(y)), "n_positive": int(y.sum()),
        "held_out_list": str(HELD_OUT.relative_to(WT)), "held_out_keys": len(held_keys),
        "molecules_excluded_for_held_out_answer": len(excluded),
        "policy_source": "placement_selection.json live_v1 picks.all.final (nested selection on folds 0-4)",
        "score_cache_manifest_sha256": _sha(cache / "score_cache_manifest.json"),
        "score_files": inputs["files"],
        "code_commit": commit,
    }
    spec, rec = LIR.fit_production_specialist(
        X, y, sample_weight=w, out_dir=OUT_DIR, policy=policy, provenance=provenance,
        random_state=42, feature_schema=LIR.FEATURE_SCHEMA_V1,
    )
    feats = LIR.FEATURES_BY_SCHEMA[LIR.FEATURE_SCHEMA_V1]
    mono = LIR.MONOTONE_BY_SCHEMA[LIR.FEATURE_SCHEMA_V1]
    min_w = min(float(spec.logit_.w_[j]) for j, f in enumerate(feats) if f in mono)
    files = {p.name: {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in sorted(OUT_DIR.iterdir()) if p.is_file()}
    out = {
        "out_dir": str(OUT_DIR.relative_to(OUT.parent)),
        "policy": asdict(policy),
        "provenance": provenance,
        "logit_converged": bool(spec.logit_.converged_),
        "min_monotone_logit_weight": min_w,
        "all_monotone_logit_weights_ge_0": min_w >= -1e-12,
        "hgbr_json_parity_max_abs_dp": (rec or {}).get("hgbr_json_parity_max_abs_dp"),
        "files": files,
    }
    (HERE / "fit_production_live.json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("policy", "logit_converged", "min_monotone_logit_weight", "hgbr_json_parity_max_abs_dp")}, indent=1, default=str))
    print(json.dumps({k: provenance[k] for k in ("n_molecules", "n_rows", "n_positive", "held_out_keys", "molecules_excluded_for_held_out_answer")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
