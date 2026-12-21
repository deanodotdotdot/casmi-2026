"""Two-stage S_sel / S_conf scorer for F7-AnaCross: local preparation, GPU forward pass on Colab, local reconstruction.

Stage 1 (local CPU, 0 CU): `score_s_sel.prepare` builds every context (real, P1 donors, P2 twin groups, stereo), the
stores, the units (query spectrum, candidate row) and the slate jobs, and writes them as one numeric .npz bundle
(allow_pickle=False). The bundle holds query and reference peaks, relative masses and identity hashes, candidate
Tanimotos and slate membership only: no answer label, no S_conf row, no CASMI path.

Stage 2 (Colab GPU; never run without the coordinator's approval): `--remote` loads the bundle and each checkpoint
(`--ckpt` then every `--extra-ckpt`, one session) and computes the unit vectors once and every slate's z
(scoring.score_bundle), plus the P3 blind z of every real job (every query peak removed); writes z_out_<i>.npz per
checkpoint and meta.json. Fallback L4 -> T4 with a retry on allocation failure; the session is always stopped
(run_colab_job).

Stage 3 (local): the checkpoints' z values are averaged with the AGENTS.md spread-ratio calibration
(scoring.ensemble_z: rescaled to the mean spread when max / min spread > 1.25), then `score_s_sel.finish` turns them
into potentials, P1 / P2 / P3 controls, the exposure difference-in-differences and the orthogonal scorecard.

`--population conf` scores the frozen S_conf confirmation (files s_conf_*; coordinator approval only). `--reuse-bundle
BUNDLE` skips stage 1 and only scores further checkpoints on an existing bundle (z_out files, no scorecard);
`--from-z-outs Z [Z ...]` skips stage 2 and combines saved z_out files (0 CU).

    .venv/bin/python -I pipeline/orth_anacross/eval_colab_s_sel.py --ckpt CKPT --out-dir OUT -s orth-anacross-e1
    .venv/bin/python -I pipeline/orth_anacross/eval_colab_s_sel.py --ckpt CKPT --extra-ckpt CKPT2 --out-dir OUT -s orth-anacross-e2
    .venv/bin/python -I pipeline/orth_anacross/eval_colab_s_sel.py --ckpt CKPT3 --reuse-bundle OUT/s_sel_bundle.npz --out-dir OUT3 -s orth-anacross-e3
    .venv/bin/python -I pipeline/orth_anacross/eval_colab_s_sel.py --ckpt CKPT --out-dir OUT --from-z-outs OUT/z_out_0.npz OUT3/z_out_0.npz
    .venv/bin/python -I pipeline/orth_anacross/eval_colab_s_sel.py --ckpt CKPT --out-dir OUT --local-only --max-molecules 20
    .venv/bin/python -I pipeline/orth_anacross/eval_colab_s_sel.py --ckpt CKPT --out-dir OUT --dry-run --max-molecules 20
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

REMOTE_BUNDLE = "/content/s_sel_bundle.npz"
REMOTE_CKPT = "/content/ckpt_{i}.pt"
REMOTE_OUT = "/content/eval_out"
REMOTE_BATCH_UNITS = 2048
LOCAL_BATCH_UNITS = 512


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def z_out_name(i: int) -> str:
    return f"z_out_{i}.npz"


def remote_main(bundle: Path, ckpts: Sequence[Path], out: Path, batch_units: int, workers: int) -> int:
    """Stage 2 (GPU): per checkpoint, the unit vectors once, every slate's z, the blind z of every real job."""
    from pipeline.orth_anacross import scoring as SC

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ident = SC.bundle_identity(bundle)  # refuses a bundle without an identity or whose arrays do not match it
    st, uq, uc, ju, extra = SC.load_bundle(bundle)
    nr = int(extra["n_real_jobs"][0])
    tag = {"population": np.array([ident["population"]]), "bundle_digest": np.array([ident["bundle_digest"]])}
    out.mkdir(parents=True, exist_ok=True)
    meta = {"n_units": int(len(uq)), "n_jobs": int(len(ju)), "n_real_jobs": nr, "device": str(device),
            "population": ident["population"], "bundle_digest": ident["bundle_digest"],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "checkpoints": []}
    used = np.unique(ju[:nr][ju[:nr] >= 0])
    remap = np.full(len(uq), -1, np.int64)
    remap[used] = np.arange(len(used))
    blind_jobs = np.where(ju[:nr] >= 0, remap[np.maximum(ju[:nr], 0)], -1)
    for i, ckpt in enumerate(ckpts):
        t1 = time.time()
        model = SC.load_model(ckpt, device)
        log(f"[remote] checkpoint {i} {ckpt}: device={device} units={len(uq):,} jobs={len(ju):,} real_jobs={nr:,}")
        z_out = SC.score_bundle(model, st, uq, uc, ju, device, batch_units=batch_units, workers=workers, log=log)
        t2 = time.time()
        z_blind = SC.score_bundle(model, st, uq[used], uc[used], blind_jobs, device, no_peaks=True,
                                  batch_units=batch_units, workers=workers, log=log)
        vb = z_blind[np.isfinite(z_blind)]
        blind_max = float(np.max(np.abs(vb))) if len(vb) else 0.0
        np.savez_compressed(out / z_out_name(i), z_out=z_out, z_blind=z_blind, blind_max_abs=np.array([blind_max]),
                            **tag)
        meta["checkpoints"].append({"index": i, "file": z_out_name(i), "seconds_real": round(t2 - t1, 1),
                                    "seconds_blind": round(time.time() - t2, 1), "blind_max_abs": blind_max})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meta["seconds"] = round(time.time() - t0, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"[remote] DONE {json.dumps(meta)}")
    return 0


def build_argparser() -> argparse.ArgumentParser:
    from pipeline.orth_anacross import score_s_sel as SS

    ap = SS.build_argparser()
    ap.description = __doc__.splitlines()[0]
    ap.add_argument("-s", "--session", default="orth-anacross-e1")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4")
    ap.add_argument("--timeout-seconds", type=int, default=2400)
    ap.add_argument("--max-cu-budget", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=4, help="collation workers (remote)")
    ap.add_argument("--local-only", action="store_true", help="score on this machine (smoke runs)")
    ap.add_argument("--reuse-bundle", type=Path, default=None,
                    help="score the checkpoint(s) on this existing bundle, write their z_out files and stop (no CPU "
                         "preparation, no scorecard; combine later with --from-z-outs)")
    ap.add_argument("--dry-run", action="store_true", help="prepare and validate the Colab plan (0 CU)")
    ap.set_defaults(batch_units=None)  # unset: LOCAL_BATCH_UNITS here, REMOTE_BATCH_UNITS on Colab; set: forwarded
    return ap


def remote_command(n_ckpts: int, timeout_seconds: int, workers: int, batch_units: int) -> str:
    ck = " ".join(REMOTE_CKPT.format(i=i) for i in range(n_ckpts))
    return (f"cd /content/code && timeout --signal=TERM --kill-after=30 {max(300, timeout_seconds - 240)} "
            f"python -u -I pipeline/orth_anacross/eval_colab_s_sel.py --remote --bundle {REMOTE_BUNDLE} "
            f"--ckpt {ck} --remote-out {REMOTE_OUT} --workers {workers} --batch-units {int(batch_units)}")


def score_z_outs(args: argparse.Namespace, bundle: Path, out_dir: Path) -> tuple[list[Path], dict]:
    """Stage 2 for every checkpoint: locally (--local-only) or in one Colab session. Returns the z_out files and the
    remote meta ({"dry_run": plan} on a dry run)."""
    from pipeline.colab_job import run_colab_job
    from pipeline.orth_anacross import score_s_sel as SS

    ckpts = [p.resolve() for p in SS.checkpoints(args)]
    if args.local_only:
        rc = remote_main(bundle, ckpts, out_dir / "local_eval", args.batch_units or LOCAL_BATCH_UNITS, 0)
        assert rc == 0
        files = [out_dir / "local_eval" / z_out_name(i) for i in range(len(ckpts))]
        return files, json.loads((out_dir / "local_eval" / "meta.json").read_text())
    fb = [x.strip() for x in args.fallback_gpu.split(",") if x.strip()]
    remote_cmd = remote_command(len(ckpts), int(args.timeout_seconds), args.workers,
                                args.batch_units or REMOTE_BATCH_UNITS)
    files = [out_dir / z_out_name(i) for i in range(len(ckpts))]
    res = run_colab_job(
        session=args.session, remote_cmd=remote_cmd, out_dir=out_dir, gpu=args.gpu, fallback_gpu=fb,
        timeout_seconds=int(args.timeout_seconds), stall_timeout_seconds=600, max_cu_budget=float(args.max_cu_budget),
        max_active_sessions=6, extra_include_dirs=("pipeline/orth_anacross",),
        upload_files=[(bundle, REMOTE_BUNDLE)] + [(c, REMOTE_CKPT.format(i=i)) for i, c in enumerate(ckpts)],
        download_artifacts=[(f"{REMOTE_OUT}/{z_out_name(i)}", f) for i, f in enumerate(files)]
        + [(f"{REMOTE_OUT}/meta.json", out_dir / "remote_meta.json")],
        sync_checkpoints_during_poll=False, job_prefix="/content/job/anacross_eval", dry_run=args.dry_run, root=ROOT)
    if args.dry_run:
        res["remote_cmd"] = remote_cmd
        return files, {"dry_run": res}
    return files, json.loads((out_dir / "remote_meta.json").read_text())


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if "--remote" in argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--remote", action="store_true")
        ap.add_argument("--bundle", type=Path, default=Path(REMOTE_BUNDLE))
        ap.add_argument("--ckpt", type=Path, nargs="+", default=[Path(REMOTE_CKPT.format(i=0))])
        ap.add_argument("--remote-out", type=Path, default=Path(REMOTE_OUT))
        ap.add_argument("--batch-units", type=int, default=REMOTE_BATCH_UNITS)
        ap.add_argument("--workers", type=int, default=4)
        a = ap.parse_args(argv)
        return remote_main(a.bundle, a.ckpt, a.remote_out, a.batch_units, a.workers)

    from pipeline.orth_anacross import score_s_sel as SS
    from pipeline.orth_anacross import scoring as SC

    args = build_argparser().parse_args(argv)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_bundle is not None:
        if args.from_z_outs:
            raise SystemExit("--reuse-bundle scores checkpoints; --from-z-outs combines saved z values: pick one")
        bundle = Path(args.reuse_bundle).resolve()
        ident = SC.bundle_identity(bundle)
        if ident["population"] != args.population:
            raise SystemExit(f"--reuse-bundle {bundle} holds population {ident['population']!r}, not "
                             f"--population {args.population!r}")
        log(f"reusing bundle {bundle}: population {ident['population']}, digest {ident['bundle_digest'][:12]}..., "
            f"{len(ident['job_units']):,} jobs")
        files, meta = score_z_outs(args, bundle, out_dir)
        if args.dry_run:
            (out_dir / "eval_dry_run.json").write_text(json.dumps(meta["dry_run"], indent=1, sort_keys=True, default=str))
            log(f"dry run (reuse bundle {bundle}): 0 CU; plan in {out_dir / 'eval_dry_run.json'}")
            return 0
        log(f"z values of {len(files)} checkpoint(s) on {bundle}: {[str(f) for f in files]}; combine them with "
            f"--from-z-outs (0 CU)")
        return 0
    pop = args.population
    prep = SS.prepare(args)
    recon = SS.reconstruction_digest(prep)
    digest = SC.bundle_digest(pop, prep["n_real_jobs"], prep["units_q"], prep["units_c"], prep["job_units"],
                              prep["stores"], recon_digest=recon)
    bundle = SC.save_bundle(out_dir / SS.out_name(pop, "bundle.npz"), prep["stores"], prep["units_q"], prep["units_c"],
                            prep["job_units"], {"n_real_jobs": np.array([prep["n_real_jobs"]], np.int64),
                                                "population": np.array([pop]), "bundle_digest": np.array([digest]),
                                                "recon_digest": np.array([recon])})
    log(f"bundle {bundle} ({bundle.stat().st_size / 2**20:.1f} MiB)")
    extra = {"bundle_bytes": bundle.stat().st_size, "bundle_digest": digest}
    if args.from_z_outs:
        files = [Path(p) for p in args.from_z_outs]
        extra["z_source"] = "from_z_outs"
    else:
        files, meta = score_z_outs(args, bundle, out_dir)
        if args.dry_run:
            (out_dir / "eval_dry_run.json").write_text(json.dumps(meta["dry_run"], indent=1, sort_keys=True, default=str))
            log(f"dry run: {meta['dry_run'].get('status', 'ok')} (0 CU); plan in {out_dir / 'eval_dry_run.json'}")
            return 0
        extra["z_source"] = "local" if args.local_only else "colab"
        extra["remote_meta"] = meta
    z_out, z_blind, ens = SS.load_z_outs(files, job_units=prep["job_units"], n_real_jobs=prep["n_real_jobs"],
                                         bundle_digest=digest, population=pop, allow_legacy=args.allow_legacy_z_out)
    extra["ensemble"] = ens
    SS.finish(prep, z_out, z_blind, args, {**extra, "total_seconds": round(time.time() - t0, 1)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
