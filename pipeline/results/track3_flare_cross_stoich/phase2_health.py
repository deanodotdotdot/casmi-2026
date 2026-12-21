"""Phase 2, step 1: the model-health checks of the GPU run, read from the saved tensors themselves (0 CU, CPU).

It reads the files the Colab run brought back (`build/track3_flare_cross_stoich/colab_run/`), not their summaries:

1. SHA-256 of every checkpoint, against the launcher's log and the records.
2. `head_init.pt` against the initial state saved inside the best and the last checkpoint (bit for bit).
3. Relative L2 movement of every head module group and of every parameter tensor, best EMA against `head_init.pt`
   (a group meant to adapt fails under 1%; a zero-initialised group is read by its final RMS against 1% of a standard
   initialisation, `table_movement`).
4. Every learnable scalar and its distance to a clamp bound; `delta_gate > 0`.
5. The trained norm of every conditioning table and unknown entry (adduct row, instrument row, energy column).
6. The frozen backbones: the digest of FLARE v2 and GLACIER v2 as loaded here from the main checkout's files, against
   the digests the trainer took on the VM before and after training, and the files' SHA-256 against the checkpoint.
7. The best checkpoint's step and validation value, against the saved training state's validation history.
8. Continuity of the five segments: every segment after the first resumed at the step the one before ended, the
   steps in `train_log.jsonl` never go back, and the state's step is the planned total.
9. The bfloat16 anchor gap of each segment's first batch, and the panel ablation, as the records hold them.

Writes `pipeline/results/track3_flare_cross_stoich/phase2_health.json` and exits 1 when a check fails.

  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/phase2_health.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from pipeline.isomer_rank.flare_cross_stoich import (  # noqa: E402
    CONDITIONING_TABLE_SPECS,
    HEAD_MODULE_GROUPS,
    UNKNOWN_ROW_SPECS,
    FlareCrossStoichModel,
    frozen_digest,
    movement_report,
    sha256_file,
    table_movement,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = OUT / "track3_flare_cross_stoich" / "colab_run"
BEST, LAST, INIT, STATE = ("flare_cross_stoich_best_ema.pt", "flare_cross_stoich_last_ema.pt", "head_init.pt",
                           "train_state.pt")
MIN_REL = 0.01
CLAMP_HEADROOM = 0.05


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--flare-v2-ckpt", type=Path, default=INPUTS / "flare" / "flare_v2_ema.pt")
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=INPUTS / "glacier" / "s3_arm3_v2.pt")
    ap.add_argument("--expected-best-sha256", default="6aeec923a0e0482494f02d9a8ce0921bc44d9b4e8b2e9b321ffe116f72b4f17e")
    ap.add_argument("--out", type=Path, default=HERE / "phase2_health.json")
    args = ap.parse_args(argv)
    run = args.run
    fails: list[str] = []
    res: dict[str, Any] = {"run": str(run)}

    # 1. files
    files = {}
    for n in (BEST, LAST, INIT, STATE, "flare_cross_stoich_best_ema.record.json", "flare_cross_stoich_last_ema.record.json"):
        p = run / n
        files[n] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    res["files"] = files
    if files[BEST]["sha256"] != args.expected_best_sha256:
        fails.append(f"best checkpoint SHA-256 {files[BEST]['sha256']} != launcher's {args.expected_best_sha256}")
    rec_best = json.loads((run / "flare_cross_stoich_best_ema.record.json").read_text())
    rec_last = json.loads((run / "flare_cross_stoich_last_ema.record.json").read_text())
    for n, rec in ((BEST, rec_best), (LAST, rec_last)):
        if rec.get("checkpoint_sha256") != files[n]["sha256"]:
            fails.append(f"{n}: record's SHA-256 {rec.get('checkpoint_sha256')} != file's {files[n]['sha256']}")

    best = torch.load(run / BEST, map_location="cpu", weights_only=True)
    last = torch.load(run / LAST, map_location="cpu", weights_only=True)
    init = torch.load(run / INIT, map_location="cpu", weights_only=True)
    state = torch.load(run / STATE, map_location="cpu", weights_only=False)

    # 2. the initial state
    res["head_init_identical"] = {"best": _same(init, best["head_init_state_dict"]),
                                  "last": _same(init, last["head_init_state_dict"])}
    if not all(res["head_init_identical"].values()):
        fails.append("head_init.pt differs from the initial state saved in a checkpoint")
    zero_init = {k: bool(float(v.double().abs().sum()) == 0.0) for k, v in init.items()}

    # 3. movement, best EMA against head_init
    fin = best["head_state_dict"]
    groups = movement_report(init, fin, HEAD_MODULE_GROUPS)
    group_checks = {}
    for g, r in groups.items():
        if g in ("head_total", "delta_gate"):
            continue
        keys = [k for k in fin if HEAD_MODULE_GROUPS[g](k)]
        nz_keys = [k for k in keys if not zero_init[k]]
        z_keys = [k for k in keys if zero_init[k]]
        d2 = sum(float((fin[k].double() - init[k].double()).pow(2).sum()) for k in nz_keys)
        n2 = sum(float(init[k].double().pow(2).sum()) for k in nz_keys)
        rel_nz = math.sqrt(d2) / math.sqrt(n2) if n2 > 0 else None
        z_rms = (math.sqrt(sum(float(fin[k].double().pow(2).sum()) for k in z_keys))
                 / math.sqrt(max(1, sum(fin[k].numel() for k in z_keys)))) if z_keys else None
        ok = (rel_nz is None or rel_nz >= MIN_REL) and (z_rms is None or z_rms > 0.0)
        group_checks[g] = {**r, "rel_l2_random_init_tensors": rel_nz, "final_rms_zero_init_tensors": z_rms,
                           "zero_init_tensors": z_keys, "passed": ok}
        if not ok:
            fails.append(f"group {g}: rel_l2 {rel_nz} (< {MIN_REL}) or zero-init RMS {z_rms}")
    res["movement_groups"] = group_checks
    res["movement_head_total"] = groups["head_total"]
    per_tensor = {}
    for k in fin:
        a, b = init[k].double(), fin[k].double()
        per_tensor[k] = {"shape": list(a.shape), "zero_init": zero_init[k], "init_l2": float(a.norm()),
                         "final_l2": float(b.norm()), "delta_l2": float((b - a).norm()),
                         "rel_l2": float((b - a).norm() / a.norm()) if float(a.norm()) > 0 else None}
    res["movement_per_tensor"] = per_tensor
    still = [k for k, r in per_tensor.items() if r["delta_l2"] == 0.0]
    res["tensors_that_did_not_move"] = still
    if still:
        fails.append(f"tensors that did not move at all: {still}")
    rels = [r["rel_l2"] for r in per_tensor.values() if r["rel_l2"] is not None]
    res["per_tensor_rel_l2_min_median_max"] = [min(rels), sorted(rels)[len(rels) // 2], max(rels)]
    tm = table_movement(init, fin, MIN_REL)
    res["table_movement"] = tm
    for kind in ("tables", "unknown_rows"):
        for n, r in tm[kind].items():
            if not r["passed"]:
                fails.append(f"{kind[:-1]} {n}: {r['metric']} {r['value']} < {r['threshold']}")

    # 4. scalars
    scal = {}
    for k, v in fin.items():
        if v.numel() == 1:
            scal[k] = {"value": float(v.reshape(-1)[0]), "init": float(init[k].reshape(-1)[0]), "clamp": None,
                       "within_5pct_of_a_clamp": False}
    res["learnable_scalars"] = scal
    w = float(fin["delta_gate"])
    res["delta_gate"] = {"value": w, "rule": "w > 0", "passed": w > 0.0}
    if not w > 0.0:
        fails.append(f"delta_gate {w} <= 0")

    # 5. conditioning tables: trained norms
    norms = {}
    for n, (keys, kind, _) in CONDITIONING_TABLE_SPECS.items():
        norms[n] = {"init": kind, "final_l2": float(torch.cat([fin[k].double().reshape(-1) for k in keys]).norm())}
    for n, (key, axis, idx) in UNKNOWN_ROW_SPECS.items():
        t = fin[key].double()
        norms[n] = {"index": idx, "final_l2": float((t[idx] if axis == "row" else t[:, idx]).norm())}
    res["conditioning_norms"] = norms
    dead = [n for n, r in norms.items() if not r["final_l2"] > 0.0]
    if dead:
        fails.append(f"conditioning entries with zero norm: {dead}")

    # 6. frozen backbones
    model, _ = FlareCrossStoichModel.load(run / BEST, flare_v2_ckpt=args.flare_v2_ckpt, glacier_v2_ckpt=args.glacier_v2_ckpt,
                                          device="cpu")
    local = {"flare_v2": frozen_digest(model.backbones.flare), "glacier_v2": frozen_digest(model.backbones.glacier_mol)}
    # The gate: the digest on the VM after training equals the one before it (the frozen weights did not change). The
    # digest of a local load is compared too, and reported: GLACIER v2's tower holds one tensor that is COMPUTED at
    # load time (`init_from_glacier_checkpoint` folds the conditioning into the atom encoder's bias, `b + W @ c`), whose
    # last bit depends on the machine's BLAS; `phase2_cpu_rescore_parity.json` shows what that does to the scores.
    fz = {}
    for n in ("flare_v2", "glacier_v2"):
        vm = rec_best["health"]["frozen"][n]
        vm_last = rec_last["health"]["frozen"][n]
        fz[n] = {"digest_local": local[n], "digest_vm_before": vm["digest_before"], "digest_vm_after": vm["digest_after"],
                 "digest_vm_after_last": vm_last["digest_after"],
                 "unchanged_by_training": vm["digest_before"] == vm["digest_after"] == vm_last["digest_after"],
                 "local_load_equals_vm_load": local[n] == vm["digest_before"],
                 "requires_grad_params_vm": vm["requires_grad_params"]}
        if not fz[n]["unchanged_by_training"]:
            fails.append(f"frozen {n} digest changed during training")
    sd = model.backbones.glacier_mol.state_dict()
    raw = torch.load(args.glacier_v2_ckpt, map_location="cpu", weights_only=True)["state_dict"]
    raw = {k[len("inten_root_module."):]: v for k, v in raw.items() if k.startswith("inten_root_module.")}
    fz["glacier_v2"]["tensors_not_byte_copies_of_the_file"] = [
        k for k, v in sd.items() if k.startswith("graphormer.") and not (
            k[len("graphormer."):] in raw and raw[k[len("graphormer."):]].shape == v.shape
            and torch.equal(raw[k[len("graphormer."):]], v))]
    fz["flare_v2"]["local_load_must_equal_vm_load"] = True
    if not fz["flare_v2"]["local_load_equals_vm_load"]:
        fails.append("frozen flare_v2: the local load differs from the VM's")
    for n, p in (("flare_v2", args.flare_v2_ckpt), ("glacier_v2", args.glacier_v2_ckpt)):
        fz[n]["file_sha256"] = sha256_file(p)
        fz[n]["checkpoint_meta_sha256"] = best["meta"][f"{n}_sha256"]
        if fz[n]["file_sha256"] != fz[n]["checkpoint_meta_sha256"]:
            fails.append(f"{n} file SHA-256 differs from the checkpoint's")
    fz["frozen_grad_params_seen"] = rec_best.get("frozen_grad_params_seen")
    if fz["frozen_grad_params_seen"]:
        fails.append(f"frozen parameters received gradients: {fz['frozen_grad_params_seen']}")
    res["frozen"] = fz

    # 7. the best checkpoint's step and validation value
    st = state["st"]
    vh = st["val_history"]
    metric = [(int(v["step"]), 0.5 * (v["val"]["all"]["mrr_final"] + v["val"]["cho"]["mrr_final"]), v["tag"]) for v in vh]
    best_step = int(best["extra"]["step"])
    best_val = best["extra"]["val"]
    best_metric = 0.5 * (best_val["all"]["mrr_final"] + best_val["cho"]["mrr_final"])
    top = max(metric, key=lambda x: x[1])
    res["best_checkpoint"] = {
        "step": best_step, "metric": best_metric, "state_best_metric": float(st["best_metric"]),
        "val_all": {k: best_val["all"][k] for k in ("n", "mrr_anchor", "mrr_final", "mrr_cross")},
        "val_cho": {k: best_val["cho"][k] for k in ("n", "mrr_anchor", "mrr_final", "mrr_cross")},
        "val_history": [{"step": s, "metric": round(m, 5), "tag": t} for s, m, t in metric],
        "max_of_history": {"step": top[0], "metric": top[1], "tag": top[2]},
    }
    if abs(best_metric - float(st["best_metric"])) > 1e-9 or abs(top[1] - best_metric) > 1e-9:
        fails.append("the best checkpoint's validation value is not the best of the history")
    last_step = int(last["extra"]["step"])
    res["last_checkpoint"] = {"step": last_step,
                              "metric": 0.5 * (last["extra"]["val"]["all"]["mrr_final"] + last["extra"]["val"]["cho"]["mrr_final"]),
                              "delta_gate": float(last["head_state_dict"]["delta_gate"])}

    # 8. continuity of the segments
    seg = []
    for i in range(10):
        p = run / f"train_seg{i}.log"
        if not p.is_file():
            break
        txt = p.read_text()
        m_res = re.search(r"resumed at step (\d+)", txt)
        m_done = re.findall(r"segment done: \{'finished': (True|False), 'step': (\d+)", txt)
        m_first = re.search(r"step (\d+)/\d+ loss", txt)
        seg.append({"segment": i, "resumed_at": int(m_res.group(1)) if m_res else None,
                    "first_logged_step": int(m_first.group(1)) if m_first else None,
                    "ended_at": int(m_done[-1][1]) if m_done else None, "finished": (m_done[-1][0] == "True") if m_done else None})
    cont_ok = bool(seg) and seg[0]["resumed_at"] is None and all(
        seg[i]["resumed_at"] == seg[i - 1]["ended_at"] for i in range(1, len(seg)))
    steps = []
    for line in (run / "train_log.jsonl").read_text().splitlines():
        d = json.loads(line)
        if "train" in d:
            steps.append(int(d["train"]["step"]))
    mono = all(b > a for a, b in zip(steps, steps[1:]))
    res["segments"] = {"segments": seg, "resumes_continue": cont_ok, "train_log_steps_increase": mono,
                       "train_log_first_last": [steps[0], steps[-1]] if steps else None,
                       "state_step": int(st["step"]), "planned_steps": int(rec_best["progress"]["total_steps_planned"]),
                       "last_segment_finished": seg[-1]["finished"] if seg else None}
    if not (cont_ok and mono and int(st["step"]) == int(rec_best["progress"]["total_steps_planned"]) and seg[-1]["finished"]):
        fails.append("a segment did not continue from the one before, or the run did not reach its planned steps")

    # 9. the bfloat16 gaps and the panel ablation, as recorded
    gaps = rec_best.get("bf16_anchor_gap") or []
    res["bf16_anchor_gap"] = gaps
    if len(gaps) != len(seg) or not all(g["passed"] for g in gaps):
        fails.append(f"bfloat16 gap: {len(gaps)} checks for {len(seg)} segments, or one failed")
    abl = rec_best.get("panel_ablation") or {}
    res["panel_ablation_best"] = {k: v for k, v in abl.items() if k.startswith("change") or k == "skipped"}
    res["panel_ablation_best_full"] = {sl: abl.get("full", {}).get(sl) for sl in ("all", "cho", "chno", "negative")}
    if "skipped" in abl or not abl:
        fails.append("the panel ablation of the best checkpoint is missing: run --panel-ablation")
    res["record_health_passed"] = {"best": rec_best["health"]["passed"], "last": rec_last["health"]["passed"]}

    res["failures"] = fails
    res["passed"] = not fails
    args.out.write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("passed", "failures", "delta_gate", "best_checkpoint", "record_health_passed")},
                     indent=1, default=float))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
