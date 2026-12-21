"""Fast 0-CU post-train kill-gate (`PG-04` protocol) for Wave 14-4 Task Card T29.

Evaluates held-out `IK14`-disjoint `Tanimoto >= 0.50` CHO pair accuracy comparing
`w13c1_subformula_v2_last.pt` vs the T29 post-trained checkpoint. Must gain `>= +0.015`
before spending compute on full `dev04_cube` / `boardsim_ac` evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402
from pipeline.subformula_ranker.dpo_train import (  # noqa: E402
    DEFAULT_INIT_CKPT,
    eval_killgate_cho_pairs,
)

DEFAULT_SLATE_DIR = OUT / "w14_t29_w13c1_dpo_cho" / "slates"
DEFAULT_OUT_DIR = OUT / "w14_t29_w13c1_dpo_cho"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    ap.add_argument("--post-ckpt", type=Path, default=DEFAULT_OUT_DIR / "best_ema.pt")
    ap.add_argument("--slate-dir", type=Path, default=DEFAULT_SLATE_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_DIR / "killgate_cho_pairs.json")
    ap.add_argument("--min-gain", type=float, default=0.015)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args(argv)

    res = eval_killgate_cho_pairs(
        args.base_ckpt,
        args.post_ckpt,
        args.slate_dir / "val_cho_slates.parquet",
        args.slate_dir / "slate_molecules.parquet",
        args.slate_dir / "slate_fp5286_packed.npy",
        out_json=args.out_json,
        min_gain=float(args.min_gain),
        device=args.device,
    )
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
