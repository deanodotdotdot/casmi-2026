"""INFORMATION ONLY: the exact policy that ships, applied with the out-of-fold specialists, against `live_v1_reachv2`.

The kept change ships one tier policy, chosen on all five development folds (`placement_selection.json`, `live_v1`,
`picks.all.final`): admission threshold 0.16, place 3 at specialist probability >= 0.70, place 2 at >= 0.90 with a 1.5
margin. Phase 2 measured the nested choice (fold f's policy chosen without fold f). This script reads the shipped policy
itself on the same out-of-fold specialists (`run_phase2_eval.run_oof`, deterministic: the same models as Phase 2), on the
shipped (`live`) pool with schema v1, in noref and twins, against the baseline `live_v1_reachv2` (the same
probabilities under the Reach v2 placement). The thresholds were chosen on all folds, so this is an in-sample reading
of the thresholds: it changes no decision. It shows whether the shipped policy behaves like the nested choice.

It also writes, for the wiring check (`live_wiring_check.py compare`), Condition A lists of the shipped specialist
(`production_specialist_live_tiered`, fitted on folds 0 to 4, so in-sample here too) with the shipped policy
(variant `shipped_production_spec`).

Writes `shipped_policy_reading.json` and `judge_lao_shipped_policy_oof_{noref,twins}_dev04.json` here (judge with
`--no-log`, as for every harness variant), and the lists under `build/track2_reach_v3_placement/variants/`.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/shipped_policy_reading.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

import numpy as np  # noqa: E402

from pipeline.paths import OUT  # noqa: E402

SHIPPED_SPEC_DIR = OUT / "track2_reach_v3_placement" / "production_specialist_live_tiered"
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")


def _load_r():
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", HERE / "run_phase2_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gen_per_place(res) -> dict[int, int]:
    out: dict[int, int] = {}
    for adm in res["admA"]:
        for r in adm:
            if r.get("is_generated") and int(r["rank"]) <= 25:
                out[int(r["rank"])] = out.get(int(r["rank"]), 0) + 1
    return dict(sorted(out.items()))


def main() -> int:
    R = _load_r()
    LIR = R.LIR
    cache = R.DEFAULT_CACHE
    inputs = R.score_inputs(cache, require_manifest=True)
    st = R.load_static(cache)
    masks = st["masks"]
    phase2 = json.loads((HERE / "phase2_report.json").read_text(encoding="utf-8"))
    pick = json.loads((HERE / "placement_selection.json").read_text(encoding="utf-8"))["live_v1"]["picks"]["all"]["final"]
    shipped = replace(
        R.REACH_V2_POLICY,
        prob_threshold_slot1=pick["prob_threshold_slot1"], prob_threshold_slot2=pick["prob_threshold_slot1"],
        tier3_prob=pick["tier3_prob"], tier3_margin=pick["tier3_margin"],
        tier2_prob=pick["tier2_prob"], tier2_margin=pick["tier2_margin"],
    )
    shipped.validate()
    spec_prod, pol_prod, _ = LIR.load_production_specialist(SHIPPED_SPEC_DIR)
    if asdict(pol_prod) != asdict(shipped):
        raise RuntimeError(f"the policy saved with {SHIPPED_SPEC_DIR} differs from the all-fold pick: {asdict(pol_prod)}")

    out = {
        "label": "INFORMATION ONLY: the thresholds were chosen on all five folds, so this reading is in-sample for them; it changes no decision.",
        "policy": asdict(shipped), "score_inputs": inputs["files"], "modes": {},
    }
    for mode in R.MODES:
        items = R.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        pA, pB, diag = R.run_oof(items, LIR.FEATURE_SCHEMA_V1)
        base = R.apply_policy(items, pA, pB, R.REACH_V2_POLICY)
        ship = R.apply_policy(items, pA, pB, shipped)
        f_base = R.per_molecule_frame(st, base, mode)
        f_ship = R.per_molecule_frame(st, ship, mode)
        s_base = R.slice_summary(f_base, masks)
        s_ship = R.slice_summary(f_ship, masks)
        # The out-of-fold models must be Phase 2's: the baseline reproduces Phase 2's reading exactly.
        ref = phase2["variants"]["live_v1_reachv2"][mode]
        repro = all(abs(s_base[s]["net25"] - ref[s]["net25"]) < 1e-12 for s in SLICES if s_base[s].get("n"))
        if not repro:
            raise RuntimeError(f"{mode}: the baseline does not reproduce Phase 2's live_v1_reachv2")
        root = R.write_variant_dirs(st, "shipped_policy_oof", mode, items, ship)
        rec = R.judge_lao("shipped_policy_oof", root, mode)
        paired = R.paired_table(f_ship, f_base, masks)
        nested = phase2["paired"]["live_v1_nested_t3t2__vs__live_v1_reachv2"][mode]
        out["modes"][mode] = {
            "oof_mean_np_auroc": diag["mean_np_auroc"],
            "baseline_reproduces_phase2": repro,
            "judge_lao_verdict": rec["verdict"],
            "slices_shipped_policy": {s: s_ship[s] for s in SLICES},
            "paired_vs_live_v1_reachv2": {s: paired[s] for s in SLICES if s in paired},
            "nested_choice_paired_vs_live_v1_reachv2": {s: {k: nested[s][k] for k in ("delta_net25", "delta_net25_ci95", "n_better", "n_worse")} for s in SLICES if s in nested},
            "generated_per_place_cond_a": _gen_per_place(ship),
            "generated_at_place_1": _gen_per_place(ship).get(1, 0),
        }
        if mode == "noref":
            pA_p = [spec_prod.predict_proba(it["XA"]) if len(it["XA"]) else np.zeros(0) for it in items]
            pB_p = [spec_prod.predict_proba(it["XB"]) if len(it["XB"]) else np.zeros(0) for it in items]
            R.write_variant_dirs(st, "shipped_production_spec", mode, items, R.apply_policy(items, pA_p, pB_p, shipped))
        p = out["modes"][mode]["paired_vs_live_v1_reachv2"]
        print(mode, rec["verdict"], {s: (p[s]["delta_net25"], p[s]["delta_net25_ci95"]) for s in ("np_annotated", "enveda_0_4", "np_cho", "dev_pubchem_only", "timsbench")}, flush=True)
    (HERE / "shipped_policy_reading.json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
