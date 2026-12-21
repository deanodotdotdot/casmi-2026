"""One default-config fit on every real episode (after the source-symmetry guard), saved with its model_health record.

    OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/health_check.py --epochs 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import model as M  # noqa: E402
from pipeline.c3_placer import train as T  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="full")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, a.threads)))
    q = pd.read_parquet(OUT_DIR / f"queries_{a.episodes}.parquet")
    c = pd.read_parquet(OUT_DIR / f"cands_{a.episodes}.parquet")
    c, _ = EP.check_source_symmetry(q, c)
    q = EP.refresh_query_counts(q, c)
    EP.leakage_audit(q, c)
    # patience = epochs: the health check reads a full schedule (early stopping would hide a no-op module).
    mdl, info = T.fit_model(q, c, epochs=a.epochs, patience=a.epochs, seed=7, log=print)
    tag = f"health_{a.episodes}_e{a.epochs}"
    ck = OUT_DIR / f"c3_placer_{tag}.pt"
    M.save_checkpoint(ck, mdl, {"episodes": a.episodes, "tag": tag})
    rec = M.health_record(mdl, info["init_params"], {"episodes": a.episodes, "epochs": a.epochs,
                                                     "history": info["history"], "best_val_loss": info["best_val_loss"]})
    rp = HERE / f"c3_placer_{tag}.record.json"
    rp.write_text(json.dumps(rec, indent=2) + "\n")
    r = subprocess.run([sys.executable, "-I", str(ROOT / "pipeline/model_health.py"), str(rp)], capture_output=True,
                       text=True)
    print(r.stdout, r.stderr)
    print(json.dumps({"min_rel_l2": min(rec["rel_l2"].values()), "rel_l2": rec["rel_l2"],
                      "conditioning_norms": rec["conditioning_norms"], "model_health_exit": r.returncode}, indent=1))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
