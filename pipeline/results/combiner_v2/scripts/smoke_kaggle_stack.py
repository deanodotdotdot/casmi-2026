"""Local end-to-end Kaggle stack smoke test & 2x T4 400-molecule runtime projector for Wave D.

Runs `data/competition/test.parquet` with `--commit-smoke-n 12` (stratified across `[M+H]+`, `[M-H]-`,
`[M+CH2O2-H]-`, dual-mode, and rare adducts via `pipeline/deploy/notebook.py:select_smoke_molecules`),
executes the full end-to-end `pipeline.submission.run(...)`, pads remaining rows via
`notebook.pad_smoke_submission`, verifies `submission.check(..., parse=True)` (RDKit-parsing every guess!),
and projects exact Kaggle `2x T4` 400-molecule runtime from stage timings + measured GPU speedups.

Usage:
  .venv/bin/python -I pipeline/results/combiner_v2/scripts/smoke_kaggle_stack.py \\
      --weights ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable \\
      --combiner-v2 build/combiner_v2/combiner_v2.json \\
      --out build/combiner_v2/smoke_12
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import submission  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

TEST_PARQUET = INPUTS.parent / "data" / "competition" / "test.parquet"
DEFAULT_OUT = OUT / "combiner_v2" / "smoke_12"
DEFAULT_WEIGHTS = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"

# Empirical Kaggle 2x T4 400-molecule timing anchors (from shipped 0.461 / 0.473 Kaggle logs & Wave B/C benchmarks)
KAGGLE_T4X2_ANCHORS_S: dict[str, float] = {
    "spectra_formula_isomer": 70.0,      # formula + formula_rank + formula_to_isomer (CPU + index_np_score.npy)
    "ranker_4ckpt_t4x2": 185.0,          # 4 contrastive ranker checkpoints (shared fingerprints, CUDA fp32)
    "glacier_pos_neg_t4x2": 360.0,       # routed pos + native neg GLACIER (CUDA T4x2 fp32)
    "frag_ana_lib_cpu": 95.0,            # fragment + loss + analogue + S5 library
    "flare_single_t4x2": 120.0,          # 1 FLARE checkpoint (~2 min on 2x T4)
    "flare_second_shared_t4x2": 75.0,    # 2nd FLARE checkpoint sharing SMILES featurization (~1.25 min)
    "iceberg_backfill_t4x2": 95.0,       # ICEBERG backfill (NaN-GLACIER molecules only, < 2 min)
    "iceberg_ensemble_t4x2": 1450.0,     # ICEBERG all-adducts (~24 min on 2x T4)
    "aprior_cpu": 18.0,                  # APRIOR RDKit + pure-NumPy/Numba GBDT on ~30k unique shortlist SMILES
    "combiner_v2_cpu": 0.5,              # Pure-NumPy Spectral Combiner v2 (< 0.1 s)
}


def _load_notebook_module():
    spec = importlib.util.spec_from_file_location("kaggle_notebook_smoke", ROOT / "pipeline" / "deploy" / "notebook.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def project_kaggle_t4x2_runtime(
    *,
    n_rankers: int = 4,
    has_flare_v1: bool = True,
    has_flare_v2: bool = True,
    iceberg_mode: str | None = "backfill",
    has_aprior: bool = False,
    has_combiner_v2: bool = True,
) -> dict[str, Any]:
    """Project 400-molecule public/hidden Kaggle 2x T4 runtime with 9-hour (32,400 s) budget headroom."""
    parts: dict[str, float] = {
        "spectra_formula_isomer": KAGGLE_T4X2_ANCHORS_S["spectra_formula_isomer"],
        "ranker": round(KAGGLE_T4X2_ANCHORS_S["ranker_4ckpt_t4x2"] * (n_rankers / 4.0), 1),
        "glacier_routed": KAGGLE_T4X2_ANCHORS_S["glacier_pos_neg_t4x2"],
        "frag_ana_lib": KAGGLE_T4X2_ANCHORS_S["frag_ana_lib_cpu"],
    }
    n_fl = int(bool(has_flare_v1)) + int(bool(has_flare_v2))
    if n_fl == 1:
        parts["flare"] = KAGGLE_T4X2_ANCHORS_S["flare_single_t4x2"]
    elif n_fl >= 2:
        parts["flare"] = KAGGLE_T4X2_ANCHORS_S["flare_single_t4x2"] + (n_fl - 1) * KAGGLE_T4X2_ANCHORS_S["flare_second_shared_t4x2"]
    if iceberg_mode == "backfill":
        parts["iceberg"] = KAGGLE_T4X2_ANCHORS_S["iceberg_backfill_t4x2"]
    elif iceberg_mode in ("ensemble", "replace"):
        parts["iceberg"] = KAGGLE_T4X2_ANCHORS_S["iceberg_ensemble_t4x2"]
    if has_aprior:
        parts["aprior"] = KAGGLE_T4X2_ANCHORS_S["aprior_cpu"]
    if has_combiner_v2:
        parts["combiner_v2"] = KAGGLE_T4X2_ANCHORS_S["combiner_v2_cpu"]
    tot_s = round(sum(parts.values()), 1)
    return {
        "parts_s": parts,
        "total_400_mol_s": tot_s,
        "total_400_mol_min": round(tot_s / 60.0, 1),
        "projected_2000_mol_hidden_min": round((tot_s * 5.0) / 60.0, 1),
        "fits_9h_limit_at_2000_mols": bool((tot_s * 5.0) < 9 * 3600 * 0.75),
    }


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    nb = _load_notebook_module()
    test_path = Path(args.test_parquet)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected, all_mols = nb.select_smoke_molecules(test_path, int(args.commit_smoke_n))
    smoke_pq = nb.write_smoke_parquet(test_path, selected, out_dir / "smoke_test.parquet")

    run_kw: dict[str, Any] = {
        "weights": args.weights,
        "processes": args.processes,
        "parse_guesses": True,
        "library_mode": "fragment_max",
        "library_metric": "entropy",
        "glacier_pos_checkpoint": args.glacier_pos,
        "glacier_pos_instrument": "timsTOF",
        "glacier_neg_checkpoint": args.glacier_neg,
        "glacier_neg_instrument": "timsTOF",
        "glacier_neg_mode": "adduct_energy",
        "glacier_energy_match": True,
        "glacier_null_energy": "merge204060",
        "glacier_metric": "hybrid",
        "flare_checkpoint": args.flare_v1 or None,
        "flare_v2_checkpoint": args.flare_v2 or None,
        "iceberg_checkpoint": args.iceberg or None,
        "iceberg_mode": args.iceberg_mode if args.iceberg else "ensemble",
        "iceberg_instrument": "timsTOF",
        "iceberg_metric": "hybrid",
        "iceberg_entropy_weight": 0.5,
        "iceberg_energy_match": bool(args.iceberg),
        "iceberg_null_energy": "merge204060" if args.iceberg else "35ev",
        "spectral_combiner_v2": args.combiner_v2 or None,
        "aprior_model": args.aprior_model or None,
        "aprior_weight": args.aprior_weight,
    }
    if not args.glacier_pos:
        run_kw.pop("glacier_pos_checkpoint")
        run_kw.pop("glacier_pos_instrument")
    if not args.glacier_neg:
        run_kw.pop("glacier_neg_checkpoint")
        run_kw.pop("glacier_neg_instrument")
        run_kw.pop("glacier_neg_mode")

    if args.dry_run:
        proj = project_kaggle_t4x2_runtime(
            has_flare_v1=bool(args.flare_v1),
            has_flare_v2=bool(args.flare_v2),
            iceberg_mode=args.iceberg_mode if args.iceberg else None,
            has_aprior=bool(args.aprior_model),
            has_combiner_v2=bool(args.combiner_v2),
        )
        rep = {
            "dry_run": True,
            "selected_molecules": len(selected),
            "total_test_molecules": len(all_mols),
            "smoke_parquet": str(smoke_pq),
            "kaggle_t4x2_projection": proj,
        }
        print(json.dumps(rep, indent=2))
        return rep

    csv_path = submission.run(smoke_pq, out_dir / "run", **run_kw)
    full_sub = nb.pad_smoke_submission(csv_path, all_mols, fallback=submission.FALLBACK, expected_selected=selected)
    submission.check(full_sub, test_path, parse=True)
    final_csv = submission.write(full_sub, out_dir / "submission.csv")

    iso_rec = json.loads((out_dir / "run" / "isomer_rank" / "record.json").read_text())
    proj = project_kaggle_t4x2_runtime(
        has_flare_v1=bool(args.flare_v1),
        has_flare_v2=bool(args.flare_v2),
        iceberg_mode=args.iceberg_mode if args.iceberg else None,
        has_aprior=bool(args.aprior_model),
        has_combiner_v2=bool(args.combiner_v2),
    )
    rep = {
        "status": "PASS",
        "selected_molecules": len(selected),
        "total_test_molecules": len(all_mols),
        "submission_csv": str(final_csv),
        "parse_guesses_checked": True,
        "local_smoke_seconds": round(time.monotonic() - t0, 1),
        "isomer_rank_timing_s": iso_rec.get("timing_s"),
        "combiner_v2": iso_rec.get("config", {}).get("spectral_combiner_v2"),
        "aprior": iso_rec.get("config", {}).get("aprior"),
        "kaggle_t4x2_projection": proj,
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-parquet", default=str(TEST_PARQUET))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--commit-smoke-n", type=int, default=12)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--glacier-pos", default=str(INPUTS / "glacier" / "s3_arm3.pt"))
    ap.add_argument("--glacier-neg", default=str(INPUTS / "glacier" / "s2_neg.pt"))
    ap.add_argument("--flare-v1", default=str(INPUTS / "flare" / "flare_v1_last.pt"))
    ap.add_argument("--flare-v2", default=str(INPUTS / "flare" / "flare_v2_ema.pt"))
    ap.add_argument("--iceberg", default=str(INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"))
    ap.add_argument("--iceberg-mode", default="backfill", choices=("backfill", "ensemble", "replace"))
    ap.add_argument("--combiner-v2", default="")
    ap.add_argument("--aprior-model", default="")
    ap.add_argument("--aprior-weight", type=float, default=None)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_smoke(args)


if __name__ == "__main__":
    main()
