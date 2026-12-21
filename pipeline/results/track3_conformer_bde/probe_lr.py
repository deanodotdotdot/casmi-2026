"""The learning-rate probe of exp-w5-conformer-bde, on the real model and the real pack (CPU).

The GPU run must leave every tensor meant to adapt moved by at least 1% on the checkpoint that is read (health gate 1;
the primary checkpoint is the best EMA among the validations whose EMA passes the gates). This probe runs the trainer
itself on the CPU, with ranker B and a fixed random subset of the pack (the same subset for every rate), and records, at
each validation, every tensor's relative movement (the EMA's and the live weights'), the zero-initialised layer's norm
against its reference, and the validation gain. The schedule is the run's (warm-up, then cosine), over fewer steps: at
every step the probe's rate is at most the run's, and its EMA has had fewer updates, so a rate that passes here passes
with margin in the run (the caveat: the probe's subset is smaller, so it repeats its items more often).

Writes pipeline/results/track3_conformer_bde/probe_lr.json; the runs go to this worktree's build/.

  OMP_NUM_THREADS=3 nice -n 10 .venv/bin/python -I pipeline/results/track3_conformer_bde/probe_lr.py --threads 3
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank import conformer_bde as C  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP = "track3_conformer_bde"
HERE = Path(__file__).resolve().parent
WORK = OUT / EXP / "probe_lr"
BASE = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def trainer():
    spec = importlib.util.spec_from_file_location("confbde_trainer", HERE / "train_conformer_bde.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summarise(run_dir: Path) -> dict:
    st = json.loads((run_dir / "status.json").read_text())
    vals = []
    for ln in (run_dir / "train_log.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if "validation" in r:
            v = r["validation"]
            vals.append({"step": v["step"], "ema_health_ok": v["ema_health_ok"], "ema_below": v["ema_below"],
                         "ema_rel_l2": {k: (round(x, 5) if x is not None else None) for k, x in v["ema_rel_l2"].items()},
                         "live_rel_l2": {k: (round(x, 5) if x is not None else None) for k, x in v["live_rel_l2"].items()},
                         "ema_out_norm": round(v["ema_out_norm"], 5),
                         "ema_out_rel_to_reference": round(v["ema_out_norm"] / C.zero_init_reference((1024, C.HIDDEN)), 5),
                         "gain": round(v["ema_validation"]["gain"], 6), "gain_cho": v["ema_validation"]["gain_cho"],
                         "std_ratio": round(v["ema_validation"]["std_ratio"], 5)})
    steps = [json.loads(ln) for ln in (run_dir / "train_log.jsonl").read_text().splitlines() if '"loss"' in ln]
    return {"status": st["status"], "reason": st.get("reason"), "best": st.get("best"), "step0_gain": st["step0_validation"]["gain"],
            "step0_bit_exact": st["step0_validation"]["bit_exact_scores"], "base_mrr25": st["step0_validation"]["base"]["mrr25"],
            "validations": vals, "first_passing_step": next((v["step"] for v in vals if v["ema_health_ok"]), None),
            "loss_first": steps[0]["loss"] if steps else None, "loss_last": steps[-1]["loss"] if steps else None,
            "elapsed_s": st.get("elapsed_s"), "items_train": st.get("items_train"), "items_val": st.get("items_val")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=OUT / EXP / "train_pack")
    ap.add_argument("--lrs", default="1e-3,3e-4")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--train-items", type=int, default=4000)
    ap.add_argument("--val-items", type=int, default=300)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--record", type=Path, default=HERE / "probe_lr.json")
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    T = trainer()
    out = {"what": "CPU learning-rate probe on ranker B and the real pack", "pack_manifest_sha256": C.sha256_file(a.pack / "manifest.json"),
           "base_sha256": C.sha256_file(BASE), "steps": a.steps, "val_every": a.val_every, "batch": a.batch, "train_items": a.train_items,
           "val_items": a.val_items, "ema": 0.999, "warmup": 300, "planned_run": {"steps": 10000, "batch": 256, "lr": 1e-3, "ema": 0.999},
           "min_rel_l2": C.MIN_REL_MOVE, "runs": {}}
    cache = work / "spectra_cache.pt"
    for lr in [s.strip() for s in a.lrs.split(",") if s.strip()]:
        run_dir = work / f"lr_{lr}_{time.strftime('%Y%m%dT%H%M%S')}"
        log(f"probe lr={lr} -> {run_dir}")
        rc = T.main(["run", "--pack", str(a.pack), "--base", str(BASE), "--out", str(run_dir), "--device", "cpu", "--threads", str(a.threads),
                     "--steps", str(a.steps), "--lr", lr, "--batch", str(a.batch), "--val-every", str(a.val_every), "--warmup", "300",
                     "--ema", "0.999", "--max-train-items", str(a.train_items), "--max-val-items", str(a.val_items), "--no-verify",
                     "--max-seconds", "36000", "--spectra-cache", str(cache)])
        out["runs"][lr] = {"exit": rc, "dir": str(run_dir), **summarise(run_dir)}
        log(json.dumps(out["runs"][lr]["validations"][-1] if out["runs"][lr]["validations"] else out["runs"][lr], default=str))
    out["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.record).write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
