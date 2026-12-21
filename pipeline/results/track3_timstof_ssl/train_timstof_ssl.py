"""Trainer of #14a (exp-w5-timstof-ssl): `stage_a` (DreaMS's self-supervised objective on unlabelled timsTOF spectra
with replay), `stage_b` (the contrastive re-alignment against ranker B's frozen structure tower) and `probe` (the CPU
learning-rate probe on the real model). Run on the GPU by the Colab launcher (colab_timstof_ssl.py, the coordinator
only) and on the CPU for the smoke run and the probe. The model code is pipeline/isomer_rank/timstof_ssl.py.

No frozen model runs in the training loop. Stage B embeds every structure of the pack once, at the start of the job,
with ranker B's frozen structure tower (dense log1p fingerprints, float32, rounded through float16 as the shipped
ranker does) and keeps the vectors on the device; Stage A has no frozen model at all. Each pack's spectra are
featurised once (featurise.preprocess_spectrum: top 100 peaks, the precursor row at 1.1) and kept on the device.

Every run:
  * refuses an output directory that already holds a checkpoint or a status (no silent restart, no resume);
  * starts at step 0 from the given ranker checkpoint, switched to the key mask (timstof_ssl.prepare_from_ranker);
  * times its first `--speed-steps` steps (after `--speed-skip`), writes `SPEED_PROJECTION {json}` to its log and the
    projection to status.json, and shortens the run to the steps that fit `--max-train-seconds` (when at least
    `--min-step-fraction` of the plan fits; the cosine schedule is recomputed) or stops (status `stopped_speed`, exit
    code 3);
  * stops at `--max-train-seconds` (its own clock from the process start) and on SIGTERM, SIGINT or SIGHUP, at the next
    step, then validates and saves what it has;
  * validates the EMA every `--val-every` steps and at the end, with the health gates on the EMA's weights; the
    primary checkpoint (`<stage>_best_ema.pt`) is the best EMA by the validation metric among the validations whose
    EMA passes every health gate (fixed before the run; Stage A: the lowest held-out masked-peak loss; Stage B: the
    highest panel MRR); the last EMA is saved too (`<stage>_last_ema.pt`); each has its `.record.json`;
  * exits 2 with status `failed_health` (files kept) when no validated EMA passes the gates, or when the last one does
    not; 3 on the speed stop; 0 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
if os.environ.get("TSSL_CODE_ROOT"):
    sys.path.insert(0, os.environ["TSSL_CODE_ROOT"])
else:
    sys.path.insert(0, str(HERE.parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.isomer_rank import timstof_ssl as T  # noqa: E402
from pipeline.isomer_rank.contrastive import adduct_weights  # noqa: E402
from pipeline.isomer_rank.featurise import N_ENERGY_BINS, UNKNOWN_ID, Batch, preprocess_spectrum  # noqa: E402
from pipeline.isomer_rank.fingerprint import FP_BITS  # noqa: E402
from pipeline.isomer_rank.model import PairModel  # noqa: E402

STATUS = "status.json"
LOG = "train_log.jsonl"
ADDUCT_TABLE = "formate_equal"
B_SHA256_PREFIX = "6aa0d7ef2b46"
EXIT_HEALTH, EXIT_SPEED = 2, 3


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _plain(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_plain) + "\n")
    tmp.replace(path)


class StopFlag:
    """SIGTERM, SIGINT and SIGHUP set the flag; the loop stops at the next step and saves (the handlers are installed
    explicitly, so a parent that started this process with SIGINT ignored cannot leave it deaf to SIGTERM)."""

    def __init__(self) -> None:
        self.signal: int | None = None
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self._set)

    def _set(self, signum, frame) -> None:
        self.signal = int(signum)

    def __bool__(self) -> bool:
        return self.signal is not None


# --------------------------------------------------------------------------------------------- featurisation on device


def energy_rows(bits: np.ndarray) -> np.ndarray:
    """(n, N_ENERGY_BINS + 1) float32 multi-hot rows from the packs' bit fields (bit i = bin i; unknown = bit 30)."""
    bits = np.asarray(bits, np.int64)
    out = ((bits[:, None] >> np.arange(N_ENERGY_BINS + 1)[None, :]) & 1).astype(np.float32)
    none = out.sum(1) == 0
    out[none, N_ENERGY_BINS] = 1.0
    return out


def featurise(off: np.ndarray, n: np.ndarray, mz: np.ndarray, it: np.ndarray, prec: np.ndarray) -> torch.Tensor:
    """(rows, 101, 2) float32 with the ranker's featurisation (preprocess_spectrum) of each row's peaks."""
    out = np.zeros((len(off), 101, 2), np.float32)
    for i, (a, k, p) in enumerate(zip(off.tolist(), n.tolist(), prec.tolist())):
        out[i] = preprocess_spectrum(mz[a:a + k].astype(np.float64), it[a:a + k].astype(np.float64), p)
    return torch.from_numpy(out)


class SpectraOnDevice:
    def __init__(self, meta: pd.DataFrame, mz: np.ndarray, it: np.ndarray, device: torch.device):
        self.n = len(meta)
        self.spec = featurise(meta.off.to_numpy(np.int64), meta.n_peaks.to_numpy(np.int64), mz, it, meta.precursor_mz.to_numpy(np.float64)).to(device)
        self.adduct = torch.as_tensor(meta.adduct_id.to_numpy(np.int64).copy(), device=device)
        self.energy = torch.as_tensor(energy_rows(meta.energy_bits.to_numpy(np.int64)), device=device)
        self.instrument = torch.full((self.n,), UNKNOWN_ID["instrument"], dtype=torch.long, device=device)

    def batch(self, idx: torch.Tensor, *, p_adduct: float = 0.0, p_energy: float = 0.0, generator: torch.Generator | None = None) -> Batch:
        spec, add, en, ins = self.spec[idx], self.adduct[idx], self.energy[idx], self.instrument[idx]
        if p_adduct > 0 or p_energy > 0:
            u = torch.rand(len(idx), 2, generator=generator).to(spec.device)
            add = torch.where(u[:, 0] < p_adduct, torch.full_like(add, UNKNOWN_ID["adduct"]), add)
            unk = torch.zeros_like(en[:1])
            unk[0, UNKNOWN_ID["energy"]] = 1.0
            en = torch.where((u[:, 1] < p_energy)[:, None], unk.expand_as(en), en)
        return Batch(spec, add, ins, en)


# ----------------------------------------------------------------------------------------------- common run plumbing


class Run:
    """Output directory, status, log, the speed projection and the clock."""

    def __init__(self, out: Path, stage: str, args: argparse.Namespace):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        clash = [p.name for p in self.out.iterdir() if p.suffix in (".pt",) or p.name in (STATUS, LOG)]
        if clash:
            raise SystemExit(f"{self.out} already holds {clash}: a run never restarts or resumes; choose another --out")
        self.stage, self.args = stage, args
        self.t0 = time.monotonic()
        self.status: dict[str, Any] = {"stage": stage, "status": "running", "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "args": vars(args)}
        self.flush()

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def flush(self) -> None:
        write_json(self.out / STATUS, self.status)

    def event(self, rec: dict[str, Any]) -> None:
        rec = {"t": round(self.elapsed(), 1), **rec}
        with open(self.out / LOG, "a") as f:
            f.write(json.dumps(rec, default=_plain) + "\n")

    def speed(self, step_times: list[float], steps_planned: int, val_seconds: float, n_val: int) -> dict[str, Any]:
        a = self.args
        sps = float(np.mean(step_times))
        left_steps = steps_planned - a.speed_steps
        projected = self.elapsed() + left_steps * sps + n_val * val_seconds + a.save_seconds
        sp = {"seconds_per_step": round(sps, 4), "timed_steps": len(step_times), "elapsed_s": round(self.elapsed(), 1),
              "steps_planned": steps_planned, "projected_train_s": round(projected, 1), "max_train_seconds": a.max_train_seconds,
              "validation_seconds_each": round(val_seconds, 1)}
        if projected <= a.max_train_seconds:
            sp.update({"action": "continue", "steps": steps_planned})
        else:
            room = a.max_train_seconds - self.elapsed() - a.save_seconds
            fit = a.speed_steps + int(max(0.0, room - n_val * val_seconds) / sps)
            if fit >= a.min_step_fraction * steps_planned:
                sp.update({"action": f"shortened to {fit} steps", "steps": fit})
            else:
                sp.update({"action": "stop", "steps": a.speed_steps, "fit_steps": fit})
        print("SPEED_PROJECTION " + json.dumps(sp), flush=True)
        self.status["speed"] = sp
        self.flush()
        return sp


def load_start(path: Path, device: torch.device, *, expect_b: bool) -> tuple[PairModel, str]:
    sha = sha256_file(path)
    if expect_b and not sha.startswith(B_SHA256_PREFIX):
        raise SystemExit(f"{path}: SHA-256 {sha[:12]}..., not ranker B's {B_SHA256_PREFIX}...")
    base, _ = PairModel.load(path, "cpu")
    model = T.prepare_from_ranker(base)
    return model, sha


def autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def check_bf16(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu"}
    ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    info = {"device": torch.cuda.get_device_name(0), "bf16_native": ok}
    if not ok:
        raise SystemExit(f"no native bfloat16 on {info['device']}: this plan runs on an L4 only")
    return info


def finish(run: Run, model: PairModel, ema: T.EMA, *, best: dict | None, last_rec: dict, stage: str, provenance: dict) -> int:
    """Saves the last EMA (always) and reports; the best EMA was saved when it was found. Exit code by the gates."""
    ema.swap()
    last_p = run.out / f"{stage}_last_ema.pt"
    sha = T.save_ranker(model, last_p, stage=stage, provenance={**provenance, "checkpoint": "last_ema"}, health=last_rec)
    ema.swap()
    write_json(last_p.with_suffix(".record.json"), {**last_rec, "checkpoint": last_p.name, "sha256": sha, "bytes": last_p.stat().st_size})
    run.status.update({"last": {"path": last_p.name, "sha256": sha, "step": last_rec["step"], "ok": last_rec["ok"]}, "best": best})
    if best is None or not last_rec["ok"]:
        run.status["status"] = "failed_health"
        run.status["reason"] = "no validated EMA passed the health gates" if best is None else "the last EMA fails the health gates"
        run.flush()
        log(f"FAILED HEALTH: {run.status['reason']}; files kept")
        return EXIT_HEALTH
    run.status["status"] = "done"
    run.flush()
    log(f"done: best {best}")
    return 0


def save_best(run: Run, model: PairModel, ema: T.EMA, rec: dict, metric: dict, stage: str, provenance: dict) -> dict:
    ema.swap()
    p = run.out / f"{stage}_best_ema.pt"
    sha = T.save_ranker(model, p, stage=stage, provenance={**provenance, "checkpoint": "best_ema", "validation": metric}, health=rec)
    ema.swap()
    write_json(p.with_suffix(".record.json"), {**rec, "validation": metric, "checkpoint": p.name, "sha256": sha, "bytes": p.stat().st_size})
    return {"path": p.name, "sha256": sha, "step": rec["step"], "validation": metric}


# ------------------------------------------------------------------------------------------------------------ Stage A


class PackA:
    def __init__(self, d: Path, device: torch.device, *, limit: int = 0):
        self.dir = Path(d)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        um = pq.read_table(self.dir / "unl_meta.parquet").to_pandas()
        rm = pq.read_table(self.dir / "rep_meta.parquet").to_pandas()
        if limit:
            um = pd.concat([um[um.split == "train"].head(limit), um[um.split == "val"].head(max(64, limit // 8))])
            rm = pd.concat([rm[rm.split == "train"].head(limit), rm[rm.split == "val"].head(max(64, limit // 8))])
        self.unl = SpectraOnDevice(um, np.load(self.dir / "unl_mz.npy"), np.load(self.dir / "unl_int.npy"), device)
        self.rep = SpectraOnDevice(rm, np.load(self.dir / "rep_mz.npy"), np.load(self.dir / "rep_int.npy"), device)
        self.u_split = um.split.to_numpy()
        self.r_split = rm.split.to_numpy()
        self.u_run = um.run_id.to_numpy(np.int64)
        self.u_rt = um.rt_s.to_numpy(np.float64)
        self.u_train = np.flatnonzero(self.u_split == "train")
        self.u_val = np.flatnonzero(self.u_split == "val")
        self.r_train = np.flatnonzero(self.r_split == "train")
        self.r_val = np.flatnonzero(self.r_split == "val")
        self.by_run = {r: np.flatnonzero((self.u_run == r) & (self.u_split == "train")) for r in np.unique(self.u_run[self.u_train])}

    def pairs(self, rng: np.random.Generator, n_pairs: int, pool: np.ndarray, by_run: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """n_pairs (anchor, partner) of distinct spectra of the same run, anchors drawn from `pool`."""
        a = rng.choice(pool, size=n_pairs, replace=len(pool) < n_pairs)
        b = np.empty_like(a)
        for i, x in enumerate(a.tolist()):
            cand = by_run[int(self.u_run[x])]
            j = x
            while j == x and len(cand) > 1:
                j = int(cand[rng.integers(len(cand))])
            b[i] = j
        return a, b


def stage_a_batch(pack: PackA, rng: np.random.Generator, n_pairs: int, n_rep: int, *, val: bool = False):
    if val:
        by_run = {r: np.flatnonzero((pack.u_run == r) & (pack.u_split == "val")) for r in np.unique(pack.u_run[pack.u_val])}
        a, b = pack.pairs(rng, n_pairs, pack.u_val, by_run)
        r = rng.choice(pack.r_val, size=n_rep, replace=len(pack.r_val) < n_rep)
    else:
        a, b = pack.pairs(rng, n_pairs, pack.u_train, pack.by_run)
        r = rng.choice(pack.r_train, size=n_rep, replace=False)
    dev = pack.unl.spec.device
    ia, ib, ir = (torch.as_tensor(x, device=dev) for x in (a, b, r))
    ub = pack.unl.batch(torch.cat([ia, ib]))
    rb = pack.rep.batch(ir)
    batch = Batch(torch.cat([ub.spec, rb.spec]), torch.cat([ub.adduct, rb.adduct]), torch.cat([ub.instrument, rb.instrument]), torch.cat([ub.energy, rb.energy]))
    pa_ = torch.arange(n_pairs, device=dev)
    label = torch.as_tensor(pack.u_rt[a] < pack.u_rt[b], device=dev)
    return batch, pa_, pa_ + n_pairs, label


@torch.no_grad()
def validate_a(model: PairModel, heads: T.SSLHeads, pack: PackA, args, device, b_vecs: torch.Tensor | None, drift_idx: torch.Tensor) -> dict[str, Any]:
    enc = model.spectrum_encoder
    enc.eval()
    heads.eval()
    rng = np.random.default_rng(args.seed + 999)
    g = torch.Generator().manual_seed(args.seed + 999)
    sums = {"mpm": 0.0, "mpm_top1": 0.0, "ro": 0.0, "ro_acc": 0.0}
    n = 0
    for _ in range(args.val_batches):
        batch, pa_, pb, lab = stage_a_batch(pack, rng, args.pairs, args.replay, val=True)
        with autocast(device):
            _, st = T.ssl_loss(enc, heads, batch, pair_a=pa_, pair_b=pb, ro_label=lab, generator=g, augment=False)
        for k in sums:
            sums[k] += float(st.get(k, 0.0))
        n += 1
    out = {k: round(v / max(1, n), 5) for k, v in sums.items()}
    out["objective"] = round((1 - T.DREAMS_SSL["ret_order_loss_w"]) * out["mpm"] + T.DREAMS_SSL["ret_order_loss_w"] * out["ro"], 5)
    if b_vecs is not None:
        with autocast(device):
            v = enc(pack.unl.batch(drift_idx)).float()
        out["precursor_vector_cosine_to_start"] = round(float((v * b_vecs).sum(-1).mean()), 5)
    enc.train()
    heads.train()
    return out


def stage_a(args) -> int:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    stop = StopFlag()
    run = Run(args.out, "stage_a", args)
    run.status["hardware"] = check_bf16(device)
    model, base_sha = load_start(Path(args.base), device, expect_b=not args.allow_other_base)
    heads, hp = T.SSLHeads.from_dreams(args.dreams, expected_sha256=None if args.allow_other_dreams else T.DREAMS_SSL_SHA256)
    model.spectrum_encoder.to(device)
    heads.to(device)
    if device.type == "cuda":
        model.configure_fast_path(sparse_front_end=False, ff_fourier_bf16=False, use_sdpa=True)
    pack = PackA(Path(args.pack), device, limit=args.limit)
    log(f"pack A: {len(pack.u_train):,} unlabelled training spectra in {len(pack.by_run)} runs, {len(pack.u_val):,} held out; "
        f"{len(pack.r_train):,} replay, {len(pack.r_val):,} held out")
    init = T.flat_state(model, heads)
    ranker_b = {k: v for k, v in init.items() if not k.startswith("heads.")}
    groups, adapt = T.param_groups(model, heads, lr_enc=args.lr_enc, lr_tables=args.lr_tables, lr_heads=args.lr_heads, small_mult=args.small_mult)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    base_lr = [g["lr"] for g in groups]
    trainable = [p for g in groups for p in g["params"]]
    ema = T.EMA(trainable, args.ema)
    named = {**dict(model.named_parameters()), **{f"heads.{n}": p for n, p in heads.named_parameters()}}
    mgroups = T.module_groups(model, heads)
    drift_idx = torch.as_tensor(pack.u_val[: min(2000, len(pack.u_val))], device=device)
    model.spectrum_encoder.eval()
    with torch.no_grad(), autocast(device):
        b_vecs = model.spectrum_encoder(pack.unl.batch(drift_idx)).float()
    model.spectrum_encoder.train()
    heads.train()
    prov = {"experiment": "exp-w5-timstof-ssl", "stage": "stage_a", "base": str(args.base), "base_sha256": base_sha,
            "dreams_ssl_sha256": T.DREAMS_SSL_SHA256 if not args.allow_other_dreams else sha256_file(args.dreams),
            "pack_a_manifest_sha256": sha256_file(Path(args.pack) / "manifest.json"), "seed": args.seed, "dreams_hparams": {k: hp.get(k) for k in T.DREAMS_SSL}}
    v0 = validate_a(model, heads, pack, args, device, b_vecs, drift_idx)
    run.event({"step": 0, "validation": v0})
    log(f"step 0 validation: {v0}")
    steps = args.steps
    best, best_metric, last_rec = None, math.inf, None
    times: list[float] = []
    val_seconds = 0.0
    step = 0
    while step < steps:
        if stop or run.elapsed() > args.max_train_seconds:
            run.status["stopped_at_step"] = step
            run.status["stop_reason"] = f"signal {stop.signal}" if stop else "max_train_seconds"
            log(f"stopping at step {step}: {run.status['stop_reason']}")
            break
        t_s = time.monotonic()
        head_only = step < args.head_warmup
        for gi, g in enumerate(groups):
            f = T.lr_factor(step, args.warmup, steps) if not head_only else min(1.0, (step + 1) / max(1, args.head_warmup))
            g["lr"] = 0.0 if (head_only and g["name"] != "heads") else base_lr[gi] * f
        batch, pa_, pb, lab = stage_a_batch(pack, rng, args.pairs, args.replay)
        with autocast(device):
            loss, st = T.ssl_loss(model.spectrum_encoder, heads, batch, pair_a=pa_, pair_b=pb, ro_label=lab, generator=gen, augment=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:  # the backward pass reaches every group even while only the heads step
            gn = T.grad_norms(named, mgroups)
            run.event({"step": step, "grad_norms": gn})
            dead = [g for g in adapt if not (gn.get(g, 0.0) > 0)]
            if dead:
                run.status.update({"status": "failed_health", "reason": f"no gradient in {dead} at step 0"})
                run.flush()
                log(f"FAILED: no gradient in {dead}")
                return EXIT_HEALTH
        if head_only:  # the heads' warm-up: only they step (their clip is not scaled by the encoder's gradients)
            for g in groups:
                if g["name"] != "heads":
                    for p in g["params"]:
                        p.grad = None
        torch.nn.utils.clip_grad_norm_([p for p in trainable if p.grad is not None], args.clip)
        opt.step()
        ema.update()
        step += 1
        if device.type == "cuda" and step <= args.speed_steps:
            torch.cuda.synchronize()
        dt = time.monotonic() - t_s
        if args.speed_skip < step <= args.speed_steps:
            times.append(dt)
        if step % args.log_every == 0:
            run.event({"step": step, "loss": float(loss.detach()), **st, "lr_enc": groups[0]["lr"]})
        if step == args.speed_steps and times:
            tv = time.monotonic()
            _ = validate_a(model, heads, pack, args, device, None, drift_idx)
            val_seconds = time.monotonic() - tv
            sp = run.speed(times, steps, val_seconds, max(1, steps // args.val_every))
            if sp["action"] == "stop":
                run.status.update({"status": "stopped_speed"})
                run.flush()
                return EXIT_SPEED
            if sp["steps"] != steps:
                steps = int(sp["steps"])
        if step % args.val_every == 0 or step == steps:
            best, best_metric, last_rec = _validate_and_keep_a(run, model, heads, ema, pack, args, device, b_vecs, drift_idx, init, ranker_b, adapt,
                                                                step, best, best_metric, prov)
    if last_rec is None or last_rec["step"] != step:
        best, best_metric, last_rec = _validate_and_keep_a(run, model, heads, ema, pack, args, device, b_vecs, drift_idx, init, ranker_b, adapt,
                                                            step, best, best_metric, prov)
    run.status["steps_done"] = step
    return finish(run, model, ema, best=best, last_rec=last_rec, stage="stage_a", provenance=prov)


def _validate_and_keep_a(run, model, heads, ema, pack, args, device, b_vecs, drift_idx, init, ranker_b, adapt, step, best, best_metric, prov):
    ema.swap()
    v = validate_a(model, heads, pack, args, device, b_vecs, drift_idx)
    rec = T.health_record(init, ranker_b, model, heads, adapt, step=step)
    ema.swap()
    run.event({"step": step, "validation_ema": v, "health_ok": rec["ok"], "below_1pct": rec["modules_below_1pct"]})
    log(f"step {step}: EMA validation {v}; health {'ok' if rec['ok'] else 'FAIL ' + str(rec['modules_below_1pct'])}")
    if rec["ok"] and v["objective"] < best_metric:
        best_metric = v["objective"]
        best = save_best(run, model, ema, rec, v, "stage_a", prov)
        run.status["best"] = best
        run.flush()
    return best, best_metric, {**rec, "validation": v}


# ------------------------------------------------------------------------------------------------------------ Stage B


class PackB:
    def __init__(self, d: Path, device: torch.device, *, limit: int = 0):
        self.dir = Path(d)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        it = pq.read_table(self.dir / "items.parquet").to_pandas()
        va = pq.read_table(self.dir / "val_spectra.parquet").to_pandas()
        if limit:
            it = it.sample(n=min(limit, len(it)), random_state=0).sort_values("item")
            keep_v = np.sort(va.val_index.unique())[: max(16, limit // 16)]
            va = va[va.val_index.isin(keep_v)]
        self.items = SpectraOnDevice(it, np.load(self.dir / "peaks_mz.npy", mmap_mode="r"), np.load(self.dir / "peaks_int.npy", mmap_mode="r"), device)
        self.val = SpectraOnDevice(va, np.load(self.dir / "val_mz.npy"), np.load(self.dir / "val_int.npy"), device)
        self.struct = torch.as_tensor(it.struct.to_numpy(np.int64).copy(), device=device)
        self.pool_row = torch.as_tensor(it.pool_row.to_numpy(np.int64).copy(), device=device)
        self.pools = torch.as_tensor(np.load(self.dir / "pools.npy").astype(np.int64), device=device)
        self.cands = np.load(self.dir / "val_cands.npy").astype(np.int64)
        self.val_index = va.val_index.to_numpy(np.int64).copy()
        self.val_weight = adduct_weights(va.adduct.astype(str).tolist(), ADDUCT_TABLE)
        self.val_cls = va.groupby("val_index").el_class.first()
        self.val_tims = va.groupby("val_index").is_real_timstof.any()
        self.is_sim = it.is_sim.to_numpy(bool)
        self.fp_off = np.load(self.dir / "fp_off.npy")
        self.fp_idx = np.load(self.dir / "fp_idx.npy", mmap_mode="r")
        self.fp_cnt = np.load(self.dir / "fp_cnt.npy", mmap_mode="r")
        if limit:
            self._compact(device)

    def _compact(self, device: torch.device) -> None:
        """Smoke runs: keep only the structures the kept items and panel molecules use, renumbered."""
        pools = self.pools.cpu().numpy()
        rows = np.unique(self.pool_row.cpu().numpy())
        need = np.unique(np.r_[self.struct.cpu().numpy(), pools[rows][pools[rows] >= 0], self.cands[self.cands >= 0]])
        new = np.full(len(self.fp_off) - 1, -1, np.int64)
        new[need] = np.arange(len(need))
        remap = lambda a: np.where(a >= 0, new[np.clip(a, 0, None)], -1)  # noqa: E731
        self.struct = torch.as_tensor(remap(self.struct.cpu().numpy()), device=device)
        self.pools = torch.as_tensor(remap(pools), device=device)
        self.cands = remap(self.cands)
        lens = np.diff(self.fp_off)[need]
        idx = np.concatenate([np.asarray(self.fp_idx[self.fp_off[s]:self.fp_off[s + 1]]) for s in need]) if len(need) else np.zeros(0, np.uint16)
        cnt = np.concatenate([np.asarray(self.fp_cnt[self.fp_off[s]:self.fp_off[s + 1]]) for s in need]) if len(need) else np.zeros(0, np.uint8)
        self.fp_off, self.fp_idx, self.fp_cnt = np.r_[0, np.cumsum(lens)].astype(np.int64), idx, cnt


@torch.no_grad()
def structure_cache(model: PairModel, pack: PackB, device: torch.device, chunk: int = 32768) -> torch.Tensor:
    """(n_structures, d) float16 on the device: ranker B's frozen structure tower over dense log1p fingerprints in
    float32, rounded through float16 (contrastive.Ranker.embed_dense)."""
    enc = model.structure_encoder.to(device).eval()
    n = len(pack.fp_off) - 1
    out = torch.empty((n, model.spectrum_encoder.d_model), dtype=torch.float16, device=device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        a, b = int(pack.fp_off[s]), int(pack.fp_off[e])
        rows = torch.as_tensor(np.repeat(np.arange(e - s), np.diff(pack.fp_off[s:e + 1])), device=device)
        cols = torch.as_tensor(pack.fp_idx[a:b].astype(np.int64), device=device)
        vals = torch.log1p(torch.as_tensor(pack.fp_cnt[a:b].astype(np.float32), device=device))
        dense = torch.zeros((e - s, FP_BITS), dtype=torch.float32, device=device)
        dense[rows, cols] = vals
        out[s:e] = enc(dense).float().to(torch.float16)
    enc.to("cpu")
    return out


def stage_b_candidates(pack: PackB, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 1 + POOL + B) structure ids: the answer, its pool's decoys, the other items' answers; valid mask (no padding,
    no structure equal to the item's answer)."""
    ans = pack.struct[idx]
    dec = pack.pools[pack.pool_row[idx]]
    inb = ans[None, :].expand(len(idx), -1)
    c = torch.cat([ans[:, None], dec, inb], dim=1)
    valid = c >= 0
    valid[:, 1:] &= c[:, 1:] != ans[:, None]
    return c.clamp(min=0), valid


def stage_b_cosines(v: torch.Tensor, svec: torch.Tensor, pack: PackB, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosines of stage_b_candidates without gathering the in-batch vectors once per item: (B, 1 + POOL + B)."""
    c, valid = stage_b_candidates(pack, idx)
    n_own = 1 + pack.pools.shape[1]
    v = v.float()
    own = torch.einsum("bd,bkd->bk", v, svec[c[:, :n_own]].float())
    inb = v @ svec[c[0, n_own:]].float().T
    return torch.cat([own, inb], dim=1), valid


@torch.no_grad()
def validate_b(model: PairModel, pack: PackB, svec: torch.Tensor, device, batch: int = 512) -> dict[str, Any]:
    """The panel (molecules B never trained on): each spectrum's cosine to its molecule's candidates (the answer and
    its same-formula pool), averaged over the molecule's spectra with the shipped adduct weights; MRR of the answer."""
    enc = model.spectrum_encoder
    enc.eval()
    vecs = []
    for s in range(0, pack.val.n, batch):
        idx = torch.arange(s, min(pack.val.n, s + batch), device=device)
        with autocast(device):
            vecs.append(enc(pack.val.batch(idx)).float())
    v = torch.cat(vecs)
    enc.train()
    cands = torch.as_tensor(pack.cands, device=device)
    cv = svec[cands.clamp(min=0)].float()
    cos = torch.einsum("nd,nkd->nk", v, cv[torch.as_tensor(pack.val_index, device=device)])
    w = torch.as_tensor(pack.val_weight, device=device)
    n_mol = len(pack.cands)
    num = torch.zeros((n_mol, cands.shape[1]), device=device).index_add_(0, torch.as_tensor(pack.val_index, device=device), cos * w[:, None])
    den = torch.zeros(n_mol, device=device).index_add_(0, torch.as_tensor(pack.val_index, device=device), w)
    have = den > 0
    score = num / den.clamp(min=1e-12)[:, None]
    score = score.masked_fill(cands < 0, -float("inf"))
    rank = (score > score[:, :1]).sum(1) + 1
    rr = (1.0 / rank.float())[have].cpu().numpy()
    mol = np.flatnonzero(have.cpu().numpy())
    cls = pack.val_cls.reindex(mol).to_numpy()
    tims = pack.val_tims.reindex(mol).to_numpy(bool)
    out = {"mrr": round(float(rr.mean()), 5), "molecules": int(len(rr)), "hit1": round(float((rr == 1).mean()), 5),
           "mrr_cho": round(float(rr[cls == "CHO"].mean()), 5) if (cls == "CHO").any() else None,
           "mrr_real_timstof": round(float(rr[tims].mean()), 5) if tims.any() else None}
    return out


def stage_b(args) -> int:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    stop = StopFlag()
    run = Run(args.out, "stage_b", args)
    run.status["hardware"] = check_bf16(device)
    model, start_sha = load_start(Path(args.start), device, expect_b=args.arm == "b0" and not args.allow_other_base)
    if args.arm == "ssl":
        ck = torch.load(args.start, map_location="cpu", weights_only=True)
        ex = ck.get("extra") or {}
        prov_b = str((ex.get("provenance") or {}).get("base_sha256") or "")
        if ex.get("stage") != "stage_a" or not (ex.get("health") or {}).get("ok") or not (prov_b.startswith(B_SHA256_PREFIX) or args.allow_other_base):
            raise SystemExit(f"{args.start}: not a healthy Stage A checkpoint of ranker B ({ex.get('stage')}, ok {(ex.get('health') or {}).get('ok')})")
        del ck
    # ranker B itself (arm b0: the start): its weights for the movement from B and its reading on the panel. Arm ssl
    # runs without it (one upload less): the movement from B and B's panel reading come from the b0 run and the
    # evaluation on the box, which also checks that the structure tower is B's, tensor for tensor
    if args.base is not None:
        b_model, b_sha = load_start(Path(args.base), device, expect_b=not args.allow_other_base)
        sd_b, sd_m = b_model.structure_encoder.state_dict(), model.structure_encoder.state_dict()
        if any(not torch.equal(sd_b[k], sd_m[k]) for k in sd_b):
            raise SystemExit("the start checkpoint's structure tower is not ranker B's")
    else:
        b_model, b_sha = None, None
    pack = PackB(Path(args.pack), device, limit=args.limit)
    log(f"pack B: {pack.items.n:,} items ({int(pack.is_sim.sum()):,} simulated), {len(pack.cands):,} panel molecules, "
        f"{len(pack.fp_off) - 1:,} structures")
    t_c = time.monotonic()
    svec = structure_cache(model, pack, device)  # the start's structure tower: ranker B's (checked above or by its provenance)
    run.status["structure_cache_seconds"] = round(time.monotonic() - t_c, 1)
    log(f"structure cache: {svec.shape[0]:,} vectors in {run.status['structure_cache_seconds']} s")
    model.spectrum_encoder.to(device)
    if device.type == "cuda":
        model.configure_fast_path(sparse_front_end=False, ff_fourier_bf16=False, use_sdpa=True)
    init = T.flat_state(model)
    ranker_b = T.flat_state(b_model) if b_model is not None else None
    del b_model
    groups, adapt = T.param_groups(model, None, lr_enc=args.lr_enc, lr_tables=args.lr_tables, lr_heads=None, small_mult=args.small_mult)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    base_lr = [g["lr"] for g in groups]
    trainable = [p for g in groups for p in g["params"]]
    ema = T.EMA(trainable, args.ema)
    named = dict(model.named_parameters())
    mgroups = T.module_groups(model)
    # reference readings on the panel: ranker B as shipped (legacy mask) and the run's start
    v_b = None
    if args.base is not None:
        b_legacy, _ = PairModel.load(args.base, "cpu")
        b_legacy.spectrum_encoder.to(device)
        v_b = validate_b(b_legacy, pack, svec, device)
        del b_legacy
    v0 = validate_b(model, pack, svec, device)
    run.status["panel_ranker_b_shipped"] = v_b
    run.status["panel_step0"] = v0
    run.event({"step": 0, "validation": v0, "ranker_b_shipped": v_b})
    log(f"panel: ranker B as shipped {v_b}; the start (key mask) {v0}")
    prov = {"experiment": "exp-w5-timstof-ssl", "stage": "stage_b", "arm": args.arm, "start": str(args.start), "start_sha256": start_sha,
            "base_sha256": b_sha, "pack_b_manifest_sha256": sha256_file(Path(args.pack) / "manifest.json"), "seed": args.seed,
            "temperature_fixed": T.B_TEMPERATURE, "panel_ranker_b_shipped": v_b, "panel_step0": v0}
    model.spectrum_encoder.train()
    steps = args.steps
    n_items = pack.items.n
    perm = torch.randperm(n_items, generator=gen)
    pos = 0
    best, best_metric, last_rec = None, -math.inf, None
    times: list[float] = []
    step = 0
    while step < steps:
        if stop or run.elapsed() > args.max_train_seconds:
            run.status["stopped_at_step"] = step
            run.status["stop_reason"] = f"signal {stop.signal}" if stop else "max_train_seconds"
            log(f"stopping at step {step}: {run.status['stop_reason']}")
            break
        t_s = time.monotonic()
        for gi, g in enumerate(groups):
            g["lr"] = base_lr[gi] * T.lr_factor(step, args.warmup, steps)
        if pos + args.batch > n_items:
            perm = torch.randperm(n_items, generator=gen)
            pos = 0
        idx = perm[pos:pos + args.batch].to(device)
        pos += args.batch
        b = pack.items.batch(idx, p_adduct=args.p_adduct, p_energy=args.p_energy, generator=gen)
        with autocast(device):
            v = model.spectrum_encoder(b)
        cos, valid = stage_b_cosines(v, svec, pack, idx)
        loss, rank = T.info_nce_cos(cos, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step in (0, 1):
            gn = T.grad_norms(named, mgroups)
            run.event({"step": step, "grad_norms": gn})
            dead = [g for g in adapt if not (gn.get(g, 0.0) > 0)]
            if dead and step == 1:
                run.status.update({"status": "failed_health", "reason": f"no gradient in {dead}"})
                run.flush()
                log(f"FAILED: no gradient in {dead}")
                return EXIT_HEALTH
        torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        ema.update()
        step += 1
        if device.type == "cuda" and step <= args.speed_steps:
            torch.cuda.synchronize()
        dt = time.monotonic() - t_s
        if args.speed_skip < step <= args.speed_steps:
            times.append(dt)
        if step % args.log_every == 0:
            run.event({"step": step, "loss": float(loss.detach()), "train_top1": float((rank == 0).float().mean()), "lr_enc": groups[0]["lr"]})
        if step == args.speed_steps and times:
            tv = time.monotonic()
            _ = validate_b(model, pack, svec, device)
            sp = run.speed(times, steps, time.monotonic() - tv, max(1, steps // args.val_every))
            if sp["action"] == "stop":
                run.status.update({"status": "stopped_speed"})
                run.flush()
                return EXIT_SPEED
            steps = int(sp["steps"])
        if step % args.val_every == 0 or step == steps:
            best, best_metric, last_rec = _validate_and_keep_b(run, model, ema, pack, svec, device, init, ranker_b, adapt, step, best, best_metric, prov, v_b)
    if last_rec is None or last_rec["step"] != step:
        best, best_metric, last_rec = _validate_and_keep_b(run, model, ema, pack, svec, device, init, ranker_b, adapt, step, best, best_metric, prov, v_b)
    run.status["steps_done"] = step
    run.status["items_seen"] = int(step * args.batch)
    return finish(run, model, ema, best=best, last_rec=last_rec, stage=f"stage_b_{args.arm}", provenance=prov)


def _validate_and_keep_b(run, model, ema, pack, svec, device, init, ranker_b, adapt, step, best, best_metric, prov, v_b):
    ema.swap()
    v = validate_b(model, pack, svec, device)
    v["gain_over_ranker_b_shipped"] = round(v["mrr"] - v_b["mrr"], 5) if v_b else None
    rec = T.health_record(init, ranker_b, model, None, adapt, step=step)
    ema.swap()
    run.event({"step": step, "validation_ema": v, "health_ok": rec["ok"], "below_1pct": rec["modules_below_1pct"]})
    log(f"step {step}: EMA panel {v}; health {'ok' if rec['ok'] else 'FAIL ' + str(rec['modules_below_1pct'])}")
    if rec["ok"] and v["mrr"] > best_metric:
        best_metric = v["mrr"]
        best = save_best(run, model, ema, rec, v, f"stage_b_{prov['arm']}", prov)
        run.status["best"] = best
        run.flush()
    return best, best_metric, {**rec, "validation": v}


# -------------------------------------------------------------------------------------------------------- the probe


def schedule_mass(steps: int, warmup: int, frozen: int, ema: float) -> dict[str, float]:
    """How much movement the planned schedule gives the encoder, in steps at the peak rate: `linear` = sum over steps of
    the rate factor times the step's weight in the EMA at the end (1 - ema^(T - s)); `sqrt` = the square root of the sum
    of their squares (a random walk). The encoder is frozen for the first `frozen` steps (Stage A's head warm-up)."""
    s = np.arange(steps)
    f = np.array([0.0 if i < frozen else T.lr_factor(int(i), warmup, steps) for i in s])
    w = 1.0 - np.power(ema, steps - s)
    return {"linear": float((f * w).sum()), "sqrt": float(np.sqrt(((f * w) ** 2).sum()))}


def probe(args) -> int:
    """The learning-rate probe (CPU, the real model): `--probe-steps` steps of one stage at its peak rates, from ranker
    B. Each group's movement is read at a quarter, half and all of the probe; its growth from half to all gives an
    exponent (0.5: a random walk, 1: a steady direction). The movement of the saved EMA at the end of the planned run is
    projected three ways from the probe's per-step movement and the schedule's mass (`schedule_mass`): linear, with the
    fitted exponent, and as a random walk (the lowest)."""
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model, _ = load_start(Path(args.base), device, expect_b=not args.allow_other_base)
    heads = None
    if args.stage == "a":
        heads, _ = T.SSLHeads.from_dreams(args.dreams, expected_sha256=None if args.allow_other_dreams else T.DREAMS_SSL_SHA256)
        pack = PackA(Path(args.pack), device, limit=args.limit or 4000)
        groups, adapt = T.param_groups(model, heads, lr_enc=args.lr_enc, lr_tables=args.lr_tables, lr_heads=args.lr_heads, small_mult=args.small_mult)
    else:
        packb = PackB(Path(args.pack), device, limit=args.limit or 4000)
        svec = structure_cache(model, packb, device)
        groups, adapt = T.param_groups(model, None, lr_enc=args.lr_enc, lr_tables=args.lr_tables, lr_heads=None, small_mult=args.small_mult)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    trainable = [p for g in groups for p in g["params"]]
    init = T.flat_state(model, heads)
    mgroups = T.module_groups(model, heads)
    model.spectrum_encoder.train()
    k = int(args.probe_steps)
    marks = sorted({max(1, k // 4), max(1, k // 2), k})
    seen: dict[int, dict[str, float]] = {}
    t0 = time.time()
    for step in range(1, k + 1):
        if args.stage == "a":
            batch, pa_, pb, lab = stage_a_batch(pack, rng, args.pairs, args.replay)
            loss, _ = T.ssl_loss(model.spectrum_encoder, heads, batch, pair_a=pa_, pair_b=pb, ro_label=lab, generator=gen)
        else:
            idx = torch.as_tensor(rng.choice(packb.items.n, size=args.batch, replace=False))
            v = model.spectrum_encoder(packb.items.batch(idx, p_adduct=args.p_adduct, p_energy=args.p_energy, generator=gen))
            cos, valid = stage_b_cosines(v, svec, packb, idx)
            loss, _ = T.info_nce_cos(cos, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        if step in marks:
            seen[step] = T.relative_movement(init, T.flat_state(model, heads), mgroups)
            log(f"probe step {step}: loss {float(loss.detach()):.4f}")
    mv = seen[k]
    half = seen[marks[-2]] if len(marks) > 1 else mv
    frozen = int(getattr(args, "head_warmup", 0) or 0) if args.stage == "a" else 0
    mass = schedule_mass(int(args.steps), int(args.warmup), frozen, float(args.ema))
    alpha = {g: (float(np.clip(math.log(mv[g] / half[g]) / math.log(k / marks[-2]), 0.0, 1.0)) if half[g] > 0 and mv[g] > 0 and marks[-2] < k else 0.5)
             for g in mv}
    per_step = {g: mv[g] / k for g in mv}
    rec = {"stage": args.stage, "probe_steps": k, "marks": marks, "seconds": round(time.time() - t0, 1),
           "pack_manifest_sha256": sha256_file(Path(args.pack) / "manifest.json"), "base_sha256": sha256_file(Path(args.base)),
           "batch": args.batch if args.stage == "b" else args.pairs * 2 + args.replay,
           "lr_enc": args.lr_enc, "lr_small": args.lr_enc * args.small_mult, "lr_tables": args.lr_tables,
           "lr_heads": args.lr_heads if args.stage == "a" else None,
           "planned": {"steps": args.steps, "warmup": args.warmup, "frozen_head_warmup": frozen, "ema": args.ema, "schedule_mass": mass},
           "groups_meant_to_adapt": adapt,
           "movement_at_marks": {str(m): {g: round(v, 6) for g, v in seen[m].items()} for m in marks},
           "growth_exponent_half_to_all": {g: round(v, 3) for g, v in alpha.items()},
           "projected_ema_linear": {g: round(per_step[g] * mass["linear"], 4) for g in mv},
           "projected_ema_fitted": {g: round(mv[g] * (mass["linear"] / k) ** alpha[g], 4) for g in mv},
           "projected_ema_random_walk": {g: round(mv[g] / math.sqrt(k) * mass["sqrt"], 4) for g in mv}}
    for rule in ("linear", "fitted", "random_walk"):
        rec[f"min_over_adapting_{rule}"] = min(rec[f"projected_ema_{rule}"][g] for g in adapt if g in mv)
    rec["all_adapting_reach_1pct_fitted"] = bool(rec["min_over_adapting_fitted"] >= T.MIN_MOVEMENT)
    rec["all_adapting_reach_1pct_random_walk"] = bool(rec["min_over_adapting_random_walk"] >= T.MIN_MOVEMENT)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(args.out), rec)
    log("probe: " + json.dumps({k2: rec[k2] for k2 in ("min_over_adapting_linear", "min_over_adapting_fitted", "min_over_adapting_random_walk", "seconds")}))
    return 0


# ------------------------------------------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, *, steps, lr_enc, lr_tables, batch, warmup, val_every, small_mult, base_required=True):
        p.add_argument("--pack", type=Path, required=True)
        p.add_argument("--base", type=Path, required=base_required, default=None, help="ranker B's checkpoint")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--steps", type=int, default=steps)
        p.add_argument("--lr-enc", type=float, default=lr_enc)
        p.add_argument("--lr-tables", type=float, default=lr_tables)
        p.add_argument("--batch", type=int, default=batch)
        p.add_argument("--warmup", type=int, default=warmup)
        p.add_argument("--small-mult", type=float, default=small_mult, help="the rate of the peak MLP and the final norm: lr_enc times this "
                       "(Stage A 10, Stage B 30: the learning-rate probes, lr_probe_stage_*.json)")
        p.add_argument("--ema", type=float, default=0.999)
        p.add_argument("--clip", type=float, default=1.0)
        p.add_argument("--val-every", type=int, default=val_every)
        p.add_argument("--log-every", type=int, default=50)
        p.add_argument("--seed", type=int, default=1403)
        p.add_argument("--max-train-seconds", type=float, default=3000.0)
        p.add_argument("--save-seconds", type=float, default=120.0, help="the time the final validation and the saves take")
        p.add_argument("--speed-steps", type=int, default=100)
        p.add_argument("--speed-skip", type=int, default=20)
        p.add_argument("--min-step-fraction", type=float, default=0.6)
        p.add_argument("--limit", type=int, default=0, help="smoke runs: at most this many training spectra")
        p.add_argument("--allow-other-base", action="store_true", help="tests only: skip the ranker B SHA-256 check")

    a = sub.add_parser("stage_a")
    common(a, steps=4500, lr_enc=3e-5, lr_tables=1e-4, batch=256, warmup=500, val_every=900, small_mult=10.0)
    a.add_argument("--dreams", type=Path, required=True)
    a.add_argument("--allow-other-dreams", action="store_true")
    a.add_argument("--lr-heads", type=float, default=1e-4)
    a.add_argument("--head-warmup", type=int, default=300)
    a.add_argument("--pairs", type=int, default=77)
    a.add_argument("--replay", type=int, default=102)
    a.add_argument("--val-batches", type=int, default=16)
    b = sub.add_parser("stage_b")
    common(b, steps=4500, lr_enc=1.41421e-5, lr_tables=1e-4, batch=256, warmup=300, val_every=900, small_mult=30.0, base_required=False)
    b.add_argument("--start", type=Path, required=True, help="the Stage A checkpoint (arm ssl) or ranker B (arm b0)")
    b.add_argument("--arm", choices=("ssl", "b0"), required=True)
    b.add_argument("--p-adduct", type=float, default=0.10)
    b.add_argument("--p-energy", type=float, default=0.50, help="ranker B's own energy dropout (energy_dropout 0.5)")
    p = sub.add_parser("probe")
    common(p, steps=4500, lr_enc=3e-5, lr_tables=1e-4, batch=64, warmup=500, val_every=900, small_mult=10.0)
    p.add_argument("--stage", choices=("a", "b"), required=True)
    p.add_argument("--dreams", type=Path, default=None)
    p.add_argument("--allow-other-dreams", action="store_true")
    p.add_argument("--lr-heads", type=float, default=1e-4)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--replay", type=int, default=32)
    p.add_argument("--p-adduct", type=float, default=0.10)
    p.add_argument("--p-energy", type=float, default=0.50)
    p.add_argument("--probe-steps", type=int, default=24)
    p.add_argument("--head-warmup", type=int, default=300, help="Stage A: the steps during which only the heads move")
    p.add_argument("--threads", type=int, default=4)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "stage_a":
        return stage_a(args)
    if args.cmd == "stage_b":
        return stage_b(args)
    return probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
