"""0-CU verification record on the REAL installed packs, for the probe, lite and lite real-only configurations.

With `--run`, each configuration's `train_multiview.py --check-data-only` (CPU) is built from the launcher's OWN remote
arguments (`launch.remote_args`, remote paths replaced by the local installed packs, warm start, simulable mask and
banned file), so the record carries exactly the sampler configuration a launch uses (validation size 256 for lite).
The check loads the real packs, materialises one training micro-batch, builds the validation groups and batches and
runs `evaluate_val` on one validation batch. Then the launcher's own `require_data_check` gate (bound to
`expected_data_check_config`) runs on each record, and the dry-run plan (0 CU) is recorded.

    nice -n 10 .venv/bin/python -I pipeline/results/w15_ma1a_lite/verify_real_packs.py --run

Without `--run`, the saved data checks are gated again and the dry-run plans refreshed; the `check_run` timings of
the last `--run` are kept.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import subprocess
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIGS = (("probe", False), ("lite", False), ("lite", True))


def _launcher():
    spec = importlib.util.spec_from_file_location("_w15_launch", HERE / "launch_ma1a_probe_and_lite.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_w15_launch"] = mod
    spec.loader.exec_module(mod)
    return mod


def local_check_argv(L, mode: str, real_only: bool, mask: Path, banned: Path) -> list[str]:
    local = {L.REMOTE["w13"]: str(INPUTS / "w13_unified_timstof_pack"), L.REMOTE["t25"]: str(INPUTS / "w14_t25_iceberg_alkali_pack"),
             L.REMOTE["warm"]: str(INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"),
             L.REMOTE["mask"]: str(mask), L.REMOTE["banned"]: str(banned),
             L.REMOTE["out"]: str(L.data_check_dir(mode, real_only))}
    args = L.remote_args(mode, real_only=real_only)
    assert args[:2] == ["python3", "-I"]
    script = str(ROOT / "pipeline" / "subformula_ranker" / "train_multiview.py")
    return [sys.executable, "-I", script, *[local.get(a, a) for a in args[3:]], "--check-data-only", "--device", "cpu",
            "--num-workers", "0"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="(re)run the three CPU data checks first")
    a = ap.parse_args(argv)
    L = _launcher()
    mask, banned = OUT / "w15_ma1a_lite" / "simulable_mask.npy", OUT / "w15_ma1a_lite" / "banned_ik14.txt"
    runs: dict[str, dict] = {}
    record = HERE / "real_pack_check.json"
    if not a.run and record.is_file():
        runs = {k: v.get("check_run") for k, v in json.loads(record.read_text(encoding="utf-8"))["configs"].items()}
    if a.run:
        for mode, real_only in CONFIGS:
            cmd = local_check_argv(L, mode, real_only, mask, banned)
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if r.returncode != 0:
                raise RuntimeError(f"data check {mode} real_only={real_only} failed: {r.stderr[-3000:]}")
            runs[f"{mode}{'_realonly' if real_only else ''}"] = {
                "wall_s": round(time.time() - t0, 1),
                "children_maxrss_gb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2),
                "argv": [x.replace(str(INPUTS), "<INPUTS>").replace(str(ROOT), "<worktree>") for x in cmd[2:]]}
    out: dict = {"schema_version": "w15_ma1a_real_pack_check/v1", "compute_units": 0.0, "casmi_files_read": 0,
                 "inputs_sha256": {"simulable_mask": L.sha256_file(mask), "banned_ik14_file": L.sha256_file(banned)},
                 "configs": {}}
    for mode, real_only in CONFIGS:
        name = f"{mode}{'_realonly' if real_only else ''}"
        rec_path = L.data_check_dir(mode, real_only) / "data_check.json"
        rec = L.require_data_check(rec_path, mode, real_only, mask, banned,
                                   expected_config=L.expected_data_check_config(mode, real_only))
        plan = L.launch(mode, out_dir=OUT / "w15_ma1a_lite" / "dry_run", dry_run=True, real_only=real_only,
                        simulable_mask=mask, banned_file=banned)
        out["configs"][name] = {
            "gate_require_data_check": "PASS",
            "bucket_sizes": rec["bucket_sizes"], "fractions": rec["fractions"], "probe_pool": rec["probe_pool"],
            "first_batch": rec.get("first_batch"), "config": rec.get("config"), "validation": rec.get("validation"),
            "check_run": runs.get(name),
            "dataset_stats": {k: v for k, v in rec["dataset_stats"].items() if isinstance(v, (int, float))},
            "dry_run": {k: plan.get(k) for k in ("gpus", "session", "timeout_seconds", "segment_timeout_seconds",
                                                 "segment_budget", "cumulative_cu_check", "download_files",
                                                 "checkpoint_sync_interval_seconds", "static_pack_datasets",
                                                 "kaggle_pull_tried", "remote_cmd")},
        }
    record.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: v[kk] for kk in ("bucket_sizes", "probe_pool")} for k, v in out["configs"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
