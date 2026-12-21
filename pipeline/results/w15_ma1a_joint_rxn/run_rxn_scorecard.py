"""Run zero-MRR orthogonal scorecard (S_sel) on w15-ma1a-joint-rxn and calibrated multi-checkpoint blends."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import orthogonal_scorecard as OS


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read_scores(path: Path, ids: list[str]) -> pd.DataFrame:
    return pq.read_table(
        path,
        columns=[*OS.KEY_COLS, "h2", "h1_bce"],
        filters=[("molecule_id", "in", ids)],
    ).to_pandas()


def _summarize(res: dict[str, Any]) -> str:
    ac = res["axis_c"]
    bf = ac["B_full|native|S"]["union"]["population"]
    bf_rn = ac["B_full|rank_normal|S"]["union"]["population"]
    bs = ac["B_spec|native|S"]["union"]["population"]
    ko = ac["knockoff"]
    ab = res.get("axis_b", {})
    r2 = ab.get("one_minus_r2_nl_B_full", {}).get("one_minus_r2_nl")
    if r2 is None:
        r2 = ko.get("fit", {}).get("one_minus_r2_nl", float("nan"))
    q95 = ko.get("q95", float("nan"))
    sig_rn = ko.get("signal_np_eq_dnll", float("nan"))
    ratio = (sig_rn / q95) if (q95 and q95 > 0) else float("nan")
    return (
        f"NP_eq(B_full)={bf['np_eq']['point']:+.4f} [{bf['np_eq']['lo']:+.4f},{bf['np_eq']['hi']:+.4f}] "
        f"(p={bf['np_eq'].get('p_le0', float('nan')):.4f}) | "
        f"RN={bf_rn['np_eq']['point']:+.4f} | "
        f"B_spec={bs['np_eq']['point']:+.4f} | "
        f"Env={bf['enveda_0_4']['point']:+.4f} "
        f"PubNP={bf['public_np_0_4']['point']:+.4f} "
        f"TIMS={bf['timsbench']['point']:+.4f} "
        f"GNPS={bf['gnps_0_4']['point']:+.4f} | "
        f"1-R2={r2:.4f} | "
        f"KO={ratio:.2f}x ({ko.get('pass')})"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rxn-pq", type=Path, required=True)
    ap.add_argument("--joint-pq", type=Path, default=Path("/home/dean/mass-spec-6-513da9-ma1a-joint/build/w15_ma1a_joint/eval_joint_v2/ma1a_dev_scores.parquet"))
    ap.add_argument("--ro-pq", type=Path, default=Path("/home/dean/mass-spec-6-513da9-ma1a-w13c1-mv/build/w15_ma1a_lite/eval_realonly/ma1a_dev_scores.parquet"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    _log("Loading dev04 S_sel universe...")
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    ids = sorted(U.molecules["molecule_id"].astype(str).unique().tolist())
    _log(f"Loaded S_sel: {len(ids)} mols, {len(U.rows)} same-formula rows")

    rxn_df = _read_scores(args.rxn_pq, ids)
    j_df = _read_scores(args.joint_pq, ids)
    ro_df = _read_scores(args.ro_pq, ids)

    m = rxn_df.merge(j_df, on=list(OS.KEY_COLS), suffixes=("_rxn", "_jt")).merge(
        ro_df.rename(columns={"h2": "h2_ro", "h1_bce": "h1_ro"}), on=list(OS.KEY_COLS)
    )
    stds = {k: float(m[f"h2_{k}"].std()) for k in ("rxn", "jt", "ro")}
    max_ratio = max(stds.values()) / max(min(stds.values()), 1e-12)
    _log(f"Score stds: rxn={stds['rxn']:.4f}, joint_v2={stds['jt']:.4f}, realonly={stds['ro']:.4f}, max_ratio={max_ratio:.3f}x")

    def _per_mol_z(col: str) -> pd.Series:
        g = m.groupby("molecule_id")[col]
        return ((m[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)

    if max_ratio > 1.25:
        _log("Using per-query z-score calibration for blends (std ratio > 1.25x)")
        b_rxn_jt = 0.5 * (_per_mol_z("h2_rxn") + _per_mol_z("h2_jt"))
        b_rxn_ro = 0.5 * (_per_mol_z("h2_rxn") + _per_mol_z("h2_ro"))
        b_3way = (_per_mol_z("h2_rxn") + _per_mol_z("h2_jt") + _per_mol_z("h2_ro")) / 3.0
    else:
        b_rxn_jt = 0.5 * (m["h2_rxn"] + m["h2_jt"])
        b_rxn_ro = 0.5 * (m["h2_rxn"] + m["h2_ro"])
        b_3way = (m["h2_rxn"] + m["h2_jt"] + m["h2_ro"]) / 3.0

    jobs = [
        ("joint_rxn_h2_rep", rxn_df[[*OS.KEY_COLS, "h2"]].rename(columns={"h2": "score"}), ("w13_t07_h2",)),
        ("joint_rxn_h2_inc", rxn_df[[*OS.KEY_COLS, "h2"]].rename(columns={"h2": "score"}), ()),
        ("joint_rxn_h1_rep", rxn_df[[*OS.KEY_COLS, "h1_bce"]].rename(columns={"h1_bce": "score"}), ("w13_t07_h1",)),
        ("ens_rxn_jointv2_h2_rep", pd.concat([m[list(OS.KEY_COLS)], b_rxn_jt.rename("score")], axis=1), ("w13_t07_h2",)),
        ("ens_rxn_ro_h2_rep", pd.concat([m[list(OS.KEY_COLS)], b_rxn_ro.rename("score")], axis=1), ("w13_t07_h2",)),
        ("ens_rxn_jointv2_ro_h2_rep", pd.concat([m[list(OS.KEY_COLS)], b_3way.rename("score")], axis=1), ("w13_t07_h2",)),
    ]

    out: dict[str, Any] = {}
    if args.out_json.is_file():
        out = json.loads(args.out_json.read_text(encoding="utf-8"))
    out["meta"] = {
        "rxn_pq": str(args.rxn_pq),
        "stds": stds,
        "max_ratio": max_ratio,
        "blend_calibrated_z": bool(max_ratio > 1.25),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    for name, sdf, excl in jobs:
        if name in out:
            _log(f"SKIP {name} (already saved): {_summarize(out[name])}")
            continue
        _log(f"Evaluating {name} (exclude={excl})...")
        res = OS.evaluate_signal(U, sdf, name=name, exclude_from_basis=excl, n_knockoffs=20, n_boot=2000, seed=0)
        out[name] = res
        args.out_json.write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")
        _log(f"RESULT {name}: {_summarize(res)}")
    _log(f"Done. Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
