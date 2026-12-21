"""Trainer of the conformer residual on ranker B (exp-w5-conformer-bde, Deep Research idea #28). GPU on Colab; CPU for
the smoke run and the learning-rate probe.

  python3 train_conformer_bde.py run --pack PACK --base ranker_v2_v2_B_best_ema.pt --out OUT --device cuda --max-seconds S

One process, two phases:
  1. CACHE. Ranker B is frozen whole: its spectrum tower runs once over every spectrum of the pack (float32, TF32 and
     autocast off, as the shipped scorer runs it on a GPU) and its structure tower once over every structure (the pre-normalisation vector p = net(fingerprint)). No
     frozen model runs in the training loop. Each item's hard decoys are mined under B's own score (its group's
     structures, the answer left out, highest B cosine first, at most HARD_POOL).
  2. TRAIN. Only the branch (pipeline/isomer_rank/conformer_bde.py: ConformerBranch, 0.86M parameters) learns:
       t'_c  = normalize(p_c + ||p_c|| * branch(x3d_c, ok_c))        (B's vector exactly while the branch's last layer is 0)
       q     = adduct-weighted mean of B's spectrum vectors of the item's spectra (formate_equal: the shipped weights)
       loss  = cross-entropy of the answer among (answer, K_DECOYS decoys) with logits q.t'_c / T, T B's own (fixed)
     A step: BATCH items, real ones with probability P_REAL; an item uses all its spectra with probability 0.5, else a
     random subset (each kept with probability 0.6, at least one), as the cube's views keep up to 3; K_DECOYS decoys
     drawn from its hard decoys; each candidate's features replaced by the branch's `unknown` row with probability
     P_UNKNOWN (so that the row a molecule without a conformer uses is trained). AdamW (weight decay on the linear
     weights), linear warm-up then cosine to 10%, gradient clipping at 1.0, EMA of the weights.

Validation (every VAL_EVERY steps, and at step 0): the validation items (molecules B never trained on), all their
spectra, each item's whole group; MRR@25 and hit@1 of the residual against B's own on the same cached vectors. At step
0 the gain must be exactly 0 (else the run fails). The EMA is validated, its health gates computed
(conformer_bde.health: every tensor meant to adapt moved at least 1%, the zero-initialised layer left zero, the
`unknown` row alive); THE PRIMARY CHECKPOINT is the EMA with the best validation gain among the validations whose EMA
passes the health gates (`conf_best_ema.pt`); the last EMA is kept too (`conf_last_ema.pt`). Each has a `.record.json`
(the health record, the validation, the gradient checks, the score scale).

Failure is loud: a failed step-0 check, a tensor meant to adapt that never gets a gradient by step GRAD_CHECK_LAST, no
EMA passing the health gates, or a primary checkpoint failing them writes status `failed_*` in status.json and exits
non-zero; the files stay for inspection. A directory that already holds a status refuses a new run (no silent restart).
SIGTERM, SIGINT and SIGHUP stop the run cleanly (status `interrupted`, files kept, exit 130). No resume state is written.

The speed check: after SPEED_CACHE_BATCHES batches of the cache and after 100 training steps the trainer projects the
job's end and writes it to status.json (`speed`); when the projection passes --max-seconds it shortens the run to the
steps that fit (if at least 60% of the plan fit) or stops (status `stopped_speed`, exit 4).
Whatever the projection said, the loop stops by itself once --max-seconds less --overhead-s have passed (`stopped_early` in
status.json) and still validates and saves the last EMA: the remote `timeout` is never the way the job ends.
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

try:
    import pipeline  # noqa: F401  (on the VM the code bundle is on PYTHONPATH)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.isomer_rank import conformer_bde as C  # noqa: E402

ADDUCT_TABLE = "formate_equal"
K_DECOYS = 31
HARD_POOL = 47
S_MAX = 6
BATCH = 256
P_REAL = 0.5
P_ALL_SPECTRA = 0.5
P_KEEP_SPECTRUM = 0.6
P_UNKNOWN = 0.05
VAL_EVERY = 500
GRAD_CHECK_STEPS = (1, 20, 50)
GRAD_CHECK_LAST = 50
SPEED_CACHE_BATCHES = 20
SPEED_STEPS = 100
SPEED_SKIP = 20
MIN_STEP_FRACTION = 0.6
STATUS_DONE = "finished"
EXIT = {"finished": 0, "error": 1, "failed_step0": 2, "failed_health": 3, "stopped_speed": 4, "failed_gradient": 5, "refused": 6, "interrupted": 130}


class Stop(Exception):
    pass


def _tensor(a) -> torch.Tensor:
    """A tensor of its own memory (pandas and memory-mapped arrays are read-only)."""
    return torch.from_numpy(np.array(a, copy=True))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jsonable(o: Any) -> Any:
    return str(o) if isinstance(o, Path) else float(o)


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_jsonable) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------- the pack


def load_pack(pack: Path, *, verify: bool = True, max_train_items: int = 0, max_val_items: int = 0, seed: int = 0) -> dict[str, Any]:
    man = json.loads((pack / "manifest.json").read_text())
    if verify:
        for n, rec in man["files"].items():
            if C.sha256_file(pack / n) != rec["sha256"]:
                raise RuntimeError(f"{pack / n} does not match the pack's manifest")
    if man.get("feature_spec_sha256") != C.feature_spec_digest():
        raise RuntimeError("the pack's features are of another definition than this code's")
    items = pq.read_table(pack / "items.parquet").to_pandas()
    groups = pq.read_table(pack / "groups.parquet").to_pandas()
    st = pq.read_table(pack / "structures.parquet").to_pandas()
    sp = pq.read_table(pack / "spectra.parquet").to_pandas()
    if max_train_items or max_val_items:  # the smoke run and the probe only
        rng = np.random.default_rng(seed)
        keep = []
        for split, cap in (("train", max_train_items), ("val", max_val_items)):
            ids = items.index[items.split == split].to_numpy()
            if cap and len(ids) > cap:
                ids = np.sort(rng.choice(ids, cap, replace=False))
            keep.append(ids)
        items = items.loc[np.concatenate(keep)].reset_index(drop=True)
    return {"manifest": man, "items": items, "groups": groups, "structures": st, "spectra": sp,
            "peaks_mz": np.load(pack / "peaks_mz.npy", mmap_mode="r"), "peaks_int": np.load(pack / "peaks_int.npy", mmap_mode="r"),
            "fp_off": np.load(pack / "fp_off.npy"), "fp_idx": np.load(pack / "fp_idx.npy"), "fp_cnt": np.load(pack / "fp_cnt.npy"),
            "x3d": np.load(pack / "x3d.npy"), "status": np.load(pack / "x3d_status.npy")}


def dense_fps(pk: dict[str, Any], rows: np.ndarray) -> np.ndarray:
    from pipeline.isomer_rank.fingerprint import FP_BITS
    off, idx, cnt = pk["fp_off"], pk["fp_idx"], pk["fp_cnt"]
    out = np.zeros((len(rows), FP_BITS), np.float32)
    for i, r in enumerate(rows):
        a, b = off[r], off[r + 1]
        out[i, idx[a:b].astype(np.int64)] = np.log1p(cnt[a:b].astype(np.float32))
    return out


def spectrum_batch(pk: dict[str, Any], rows: np.ndarray, intensity_transform: str = "linear"):
    from pipeline.isomer_rank.featurise import N_ENERGY_BINS, Batch, adduct_id, instrument_id, preprocess_spectrum
    sp = pk["spectra"]
    mz_all, it_all = pk["peaks_mz"], pk["peaks_int"]
    spec, add, inst, en = [], [], [], []
    nb = N_ENERGY_BINS + 1
    for r in rows:
        o, n = int(sp.peak_off.iat[r]), int(sp.n_peaks.iat[r])
        spec.append(preprocess_spectrum(np.asarray(mz_all[o:o + n], np.float64), np.asarray(it_all[o:o + n], np.float64),
                                        float(sp.precursor_mz.iat[r]), intensity_transform=intensity_transform))
        add.append(adduct_id(str(sp.adduct.iat[r])))
        inst.append(instrument_id(str(sp.instrument.iat[r])))
        bits = int(sp.energy_bits.iat[r])
        en.append([(bits >> i) & 1 for i in range(nb)])
    return Batch(_tensor(np.stack(spec)), torch.tensor(add, dtype=torch.long), torch.tensor(inst, dtype=torch.long),
                 torch.tensor(np.asarray(en, np.float32)))


# ---------------------------------------------------------------------------------------------------- the cache


def build_cache(model, pk: dict[str, Any], device: str, *, spec_batch: int, intensity_transform: str = "linear", log=log, on_speed=None,
                spectra_cache: Path | None = None, cache_key: dict | None = None) -> dict[str, Any]:
    """B's frozen outputs: e (spectra, d) float16 and p (structures, d) float32 on `device`. `on_speed(done, total, s)`
    is called after SPEED_CACHE_BATCHES batches of spectra. `spectra_cache` (the CPU learning-rate probe only; the
    launcher never passes it): a file of the spectrum vectors, read when its key (base, pack, rows) matches, else
    computed and written."""
    items = pk["items"]
    sp = pk["spectra"]
    need = np.zeros(len(sp), bool)
    for r0, n in zip(items.spec_row.to_numpy(np.int64), items.n_spec.to_numpy(np.int64)):
        need[r0:r0 + min(n, S_MAX)] = True
    rows = np.flatnonzero(need)
    d = model.spectrum_encoder.d_model
    e = torch.zeros((len(sp), d), dtype=torch.float16, device=device)
    t0 = time.time()
    key = dict(cache_key or {}, rows_sha256=hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest())
    if spectra_cache is not None and Path(spectra_cache).is_file():
        z = torch.load(spectra_cache, map_location="cpu", weights_only=True)
        if z.get("key") != key:
            raise RuntimeError(f"{spectra_cache}: a cache of other spectra, base or pack")
        e[_tensor(rows).to(device)] = z["e"].to(device)
        log(f"spectra cache read: {spectra_cache} ({len(rows):,} spectra)")
        rows_todo = rows[:0]
    else:
        rows_todo = rows
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        for bi, a in enumerate(range(0, len(rows_todo), spec_batch)):
            r = rows_todo[a:a + spec_batch]
            b = spectrum_batch(pk, r, intensity_transform).to(device)
            e[_tensor(r).to(device)] = model.encode_spectra(b).to(torch.float16)
            if on_speed is not None and bi + 1 == SPEED_CACHE_BATCHES:
                on_speed(a + len(r), len(rows), time.time() - t0)
    if spectra_cache is not None and len(rows_todo):
        torch.save({"key": key, "e": e[_tensor(rows).to(device)].cpu()}, spectra_cache)
    t_spec = time.time() - t0
    # structures: every structure an item or a group needs
    st = pk["structures"]
    p = torch.zeros((len(st), d), dtype=torch.float32, device=device)
    t1 = time.time()
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        for a in range(0, len(st), 4096):
            r = np.arange(a, min(a + 4096, len(st)))
            p[a:a + len(r)] = C.pre_norm(model.structure_encoder, _tensor(dense_fps(pk, r)).to(device))
    no_fp = ~st.fp_ok.to_numpy(bool)
    return {"e": e, "p": p, "spectra_embedded": int(len(rows)), "seconds_spectra": round(t_spec, 1),
            "spectra_per_s": round(len(rows) / max(t_spec, 1e-9), 1), "structures": int(len(st)), "seconds_structures": round(time.time() - t1, 1),
            "structures_without_fingerprint": int(no_fp.sum()), "e_finite": bool(torch.isfinite(e[_tensor(rows).to(device)].float()).all()),
            "p_finite_with_fp": bool(torch.isfinite(p[_tensor(np.flatnonzero(~no_fp)).to(device)]).all())}


def item_tables(pk: dict[str, Any], device: str) -> dict[str, torch.Tensor]:
    from pipeline.isomer_rank import contrastive
    items, sp, groups = pk["items"], pk["spectra"], pk["groups"]
    n = len(items)
    sidx = np.full((n, S_MAX), -1, np.int64)
    for i, (r0, k) in enumerate(zip(items.spec_row.to_numpy(np.int64), items.n_spec.to_numpy(np.int64))):
        k = min(int(k), S_MAX)
        sidx[i, :k] = np.arange(r0, r0 + k)
    w_spec = contrastive.adduct_weights(sp.adduct.astype(str).tolist(), ADDUCT_TABLE)
    w = np.where(sidx >= 0, w_spec[np.maximum(sidx, 0)], 0.0).astype(np.float32)
    g_max = int(groups.sids.map(len).max())
    gt = np.full((len(groups), g_max), -1, np.int64)
    for i, s in enumerate(groups.sids):
        gt[i, :len(s)] = np.asarray(s, np.int64)
    gid = items.group_id.to_numpy(np.int64).copy()
    if (groups.group_id.to_numpy(np.int64) != np.arange(len(groups))).any():
        raise RuntimeError("groups are not indexed 0..n-1")
    return {"sidx": _tensor(sidx).to(device), "w": _tensor(w).to(device), "groups": _tensor(gt).to(device),
            "gid": _tensor(gid).to(device), "answer": _tensor(items.answer_sid.to_numpy(np.int64).copy()).to(device)}


def item_queries(e: torch.Tensor, sidx: torch.Tensor, w: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """(n, d) float32: sum_j m_j w_j e_j / sum_j m_j w_j (the shipped cosine is linear in the spectrum vector)."""
    m = (sidx >= 0).float() if mask is None else mask.float() * (sidx >= 0).float()
    ww = w * m
    v = e[sidx.clamp(min=0)].float()
    return (ww.unsqueeze(-1) * v).sum(1) / ww.sum(1, keepdim=True).clamp(min=1e-12)


def hard_decoys(q: torch.Tensor, t_base: torch.Tensor, groups: torch.Tensor, answer: torch.Tensor, gid: torch.Tensor, k: int = HARD_POOL) -> torch.Tensor:
    """(n, k) structure ids: each item's group less its answer, by B's score, highest first; -1 padding."""
    g = groups[gid]  # (n, G)
    valid = (g >= 0) & (g != answer.unsqueeze(1))
    s = torch.einsum("nd,ngd->ng", q, t_base[g.clamp(min=0)])
    s = torch.where(valid, s, torch.full_like(s, -1e9))
    kk = min(k, g.shape[1])
    top = torch.topk(s, kk, dim=1)
    out = torch.where(top.values > -1e8, g.gather(1, top.indices), torch.full_like(top.indices, -1))
    return out


# ------------------------------------------------------------------------------------------------- validation


def ranks(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Rank of column 0 (the answer) among the valid columns: 1 + #(valid score > the answer's)."""
    a = scores[:, :1]
    return 1 + ((scores > a) & valid).sum(1)


@torch.no_grad()
def validate(branch, q_val, cand, valid, p, x, ok, is_cho) -> dict[str, Any]:
    """cand (n, G) structure ids with the answer in column 0. MRR@25 and hit@1 of B and of the residual."""
    pc = p[cand.clamp(min=0)]
    sh = pc.shape
    g = branch(x[cand.clamp(min=0)].reshape(-1, x.shape[1]), ok[cand.clamp(min=0)].reshape(-1)).reshape(sh)
    t_new = C.residual_vectors(pc, g)
    t_old = C.residual_vectors(pc, torch.zeros_like(g))
    s_new = torch.einsum("nd,ngd->ng", q_val, t_new)
    s_old = torch.einsum("nd,ngd->ng", q_val, t_old)
    out = {}
    for name, s in (("base", s_old), ("new", s_new)):
        r = ranks(s, valid).float()
        rr = torch.where(r <= 25, 1.0 / r, torch.zeros_like(r))
        out[name] = {"mrr25": float(rr.mean()), "hit1": float((r == 1).float().mean()),
                     "mrr25_cho": float(rr[is_cho].mean()) if bool(is_cho.any()) else None}
        out[f"rr_{name}"] = rr
    d = out["rr_new"] - out.pop("rr_base")
    out.pop("rr_new")
    out["gain"] = float(d.mean())
    out["gain_cho"] = float(d[is_cho].mean()) if bool(is_cho.any()) else None
    out["n_up"], out["n_down"] = int((d > 0).sum()), int((d < 0).sum())
    out["bit_exact_scores"] = bool(torch.equal(s_new, s_old))
    # the score scale (gate 4): the mean within-group std of the residual's scores against B's
    def wstd(s):
        sm = torch.where(valid, s, torch.zeros_like(s))
        n = valid.sum(1).clamp(min=2).float()
        mu = sm.sum(1) / n
        v = (torch.where(valid, (s - mu.unsqueeze(1)) ** 2, torch.zeros_like(s))).sum(1) / (n - 1)
        return float(v.sqrt().mean())
    out["within_group_std_base"], out["within_group_std_new"] = wstd(s_old), wstd(s_new)
    out["std_ratio"] = out["within_group_std_new"] / max(out["within_group_std_base"], 1e-12)
    out["mean_abs_delta"] = float((s_new - s_old)[valid].abs().mean())
    return out


# ------------------------------------------------------------------------------------------------- training


class EMA:
    def __init__(self, module, decay: float):
        import copy
        self.decay = float(decay)
        self.module = copy.deepcopy(module).eval()
        for q in self.module.parameters():
            q.requires_grad_(False)

    @torch.no_grad()
    def update(self, module) -> None:
        for e, p in zip(self.module.parameters(), module.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for e, b in zip(self.module.buffers(), module.buffers()):
            e.copy_(b)


def lr_at(step: int, steps: int, warmup: int, lr: float) -> float:
    if step <= warmup:
        return lr * step / max(warmup, 1)
    prog = (step - warmup) / max(steps - warmup, 1)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))


def run(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status_p = out / "status.json"
    if status_p.exists():
        print(f"REFUSED: {status_p} exists: this directory holds an earlier run (no silent restart)", flush=True)
        return EXIT["refused"]
    t_job = time.time()
    status: dict[str, Any] = {"status": "running", "phase": "start", "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
    write_json(status_p, status)
    log_f = open(out / "train_log.jsonl", "a")

    def stop_handler(signum, frame):
        raise Stop(f"signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop_handler)

    def finish(code_name: str, **extra) -> int:
        status.update(extra)
        status["status"] = code_name
        status["elapsed_s"] = round(time.time() - t_job, 1)
        status["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(status_p, status)
        log(f"STATUS {code_name}: {json.dumps({k: status.get(k) for k in ('reason', 'best', 'elapsed_s')}, default=str)}")
        return EXIT[code_name]

    try:
        return _run(args, out, status, status_p, log_f, t_job, finish)
    except Stop as e:
        return finish("interrupted", reason=str(e))
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return finish("error", reason=repr(e))
    finally:
        log_f.close()


def _run(args, out: Path, status: dict, status_p: Path, log_f, t_job: float, finish) -> int:
    from pipeline.isomer_rank.model import PairModel
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # the shipped scorer's precision (contrastive.py)
        torch.backends.cudnn.allow_tf32 = False
        status["gpu"] = torch.cuda.get_device_name(0)
    else:
        torch.set_num_threads(int(args.threads))
    base_sha = C.sha256_file(args.base)
    if args.expect_base_sha256 and base_sha != args.expect_base_sha256:
        return finish("error", reason=f"base SHA-256 {base_sha[:12]}... is not the expected {args.expect_base_sha256[:12]}...")
    model, rec = PairModel.load(args.base, device)
    for q in model.parameters():
        q.requires_grad_(False)
    ck = torch.load(args.base, map_location="cpu", weights_only=True)
    temperature = float(math.exp(float(ck["state_dict"]["temperature.log_t"])))
    del ck
    sdig = C.structure_digest(model.structure_encoder)
    if model.structure_kind != "fingerprint" or model.strip_stereo:
        return finish("error", reason="the base is not a fingerprint ranker without stereo stripping (the pack's fingerprints keep stereo)")
    intensity_transform = str(rec.get("intensity_transform") or (rec.get("config") or {}).get("intensity_transform") or "linear")
    pk = load_pack(Path(args.pack), verify=not args.no_verify, max_train_items=args.max_train_items, max_val_items=args.max_val_items, seed=args.seed)
    items = pk["items"]
    status.update({"phase": "cache", "base_sha256": base_sha, "base_structure_digest": sdig, "temperature": temperature,
                   "pack_manifest_sha256": C.sha256_file(Path(args.pack) / "manifest.json"),
                   "items_train": int((items.split == "train").sum()), "items_val": int((items.split == "val").sum())})
    write_json(status_p, status)
    log(f"base {base_sha[:12]}... T={temperature:.5f}; {status['items_train']:,} training items, {status['items_val']:,} validation items; device {device}")
    plan_steps = int(args.steps)

    def on_cache_speed(done, total, secs):
        rate = done / max(secs, 1e-9)
        proj_cache = total / rate
        proj = (time.time() - t_job) + (proj_cache - secs) + args.expected_step_s * plan_steps + args.overhead_s
        spd = {"phase": "cache", "spectra_per_s": round(rate, 1), "spectra": int(total), "projected_cache_s": round(proj_cache, 1),
               "projected_job_s": round(proj, 1), "max_seconds": args.max_seconds, "elapsed_s": round(time.time() - t_job, 1)}
        spd["action"] = "continue" if proj <= args.max_seconds else "stop"
        status["speed_cache"] = spd
        write_json(status_p, status)
        log(f"SPEED_PROJECTION cache: {json.dumps(spd)}")
        if spd["action"] == "stop":
            raise RuntimeError("STOP_SPEED_CACHE")

    try:
        cache = build_cache(model, pk, device, spec_batch=args.spec_batch, intensity_transform=intensity_transform, on_speed=on_cache_speed,
                            spectra_cache=args.spectra_cache, cache_key={"base_sha256": base_sha, "pack_manifest_sha256": status["pack_manifest_sha256"],
                                                                         "max_train_items": args.max_train_items, "max_val_items": args.max_val_items, "seed": args.seed})
    except RuntimeError as e:
        if "STOP_SPEED_CACHE" in str(e):
            return finish("stopped_speed", reason="the cache's projection passes --max-seconds")
        raise
    cmeta = {k: v for k, v in cache.items() if k not in ("e", "p")}
    write_json(out / "cache_meta.json", cmeta)
    log(f"cache: {json.dumps(cmeta)}")
    if not (cmeta["e_finite"] and cmeta["p_finite_with_fp"]):
        return finish("error", reason=f"non-finite frozen outputs: {cmeta}")
    e, p = cache["e"], cache["p"]
    tabs = item_tables(pk, device)
    st = pk["structures"]
    x = _tensor(np.asarray(pk["x3d"], np.float32)).to(device)
    ok_np = C.features_ok(pk["status"]) & st.fp_ok.to_numpy(bool)
    ok = _tensor(ok_np).to(device)
    t_base = F.normalize(p, dim=-1)
    is_tr = _tensor((items.split == "train").to_numpy()).to(device)
    tr_idx = torch.nonzero(is_tr).squeeze(1)
    va_idx = torch.nonzero(~is_tr).squeeze(1)
    is_real = _tensor((~items.is_simulated.to_numpy(bool))).to(device)
    is_cho = _tensor((items.el_class.astype(str) == "CHO").to_numpy()).to(device)
    # hard decoys of the training items, under B with all their spectra
    q_all = item_queries(e, tabs["sidx"], tabs["w"])
    hard = torch.full((len(items), HARD_POOL), -1, dtype=torch.long, device=device)
    for a in range(0, len(tr_idx), 4096):
        ii = tr_idx[a:a + 4096]
        hd = hard_decoys(q_all[ii], t_base, tabs["groups"], tabs["answer"][ii], tabs["gid"][ii])
        hard[ii, :hd.shape[1]] = hd
    n_hard = (hard >= 0).sum(1)
    # B's own order on the training items: its answer above all its hard decoys?
    s_ans = (q_all[tr_idx] * t_base[tabs["answer"][tr_idx]]).sum(-1)
    s_top = torch.einsum("nd,nd->n", q_all[tr_idx], t_base[hard[tr_idx, 0].clamp(min=0)])
    status["base_on_training"] = {"answer_first_share": float((s_ans > s_top).float().mean()), "mean_hard_decoys": float(n_hard[tr_idx].float().mean())}
    # validation tensors: answer first, then the group less the answer
    vg = tabs["groups"][tabs["gid"][va_idx]]
    va_ans = tabs["answer"][va_idx]
    rest = torch.where(vg == va_ans.unsqueeze(1), torch.full_like(vg, -1), vg)
    v_cand = torch.cat([va_ans.unsqueeze(1), rest], 1)
    v_valid = v_cand >= 0
    q_val = q_all[va_idx]
    cho_val = is_cho[va_idx]
    # the branch, its feature statistics from the training structures with features
    branch = C.new_branch(seed=args.seed, out_dim=int(p.shape[1])).to(device)
    tr_struct = st.in_train.to_numpy(bool) & ok_np
    mean, std = C.feature_stats(np.asarray(pk["x3d"])[tr_struct], np.ones(int(tr_struct.sum()), bool))
    branch.set_feature_stats(mean, std)
    init_sd = {k: v.detach().clone().cpu() for k, v in branch.state_dict().items()}
    ema = EMA(branch, args.ema)
    decay, no_decay = [], []
    for n_, q in branch.named_parameters():
        (decay if n_ in ("inp.weight", "mid.weight", "out.weight") else no_decay).append(q)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.999))
    v0 = validate(branch, q_val, v_cand, v_valid, p, x, ok, cho_val)
    status["step0_validation"] = v0
    log(f"step 0 validation: base MRR@25 {v0['base']['mrr25']:.4f}, gain {v0['gain']:+.6f}, bit-exact {v0['bit_exact_scores']}")
    if v0["gain"] != 0.0 or not v0["bit_exact_scores"]:
        return finish("failed_step0", reason=f"step-0 gain {v0['gain']} (bit-exact {v0['bit_exact_scores']}): the zero-initialised branch is not B")
    status["phase"] = "train"
    write_json(status_p, status)
    real_tr = tr_idx[is_real[tr_idx]]
    sim_tr = tr_idx[~is_real[tr_idx]]
    grad_seen = {k: False for k in C.ADAPTING}
    grad_checks: dict[str, Any] = {}
    best: dict[str, Any] | None = None
    t_steps = None
    step = 0
    steps = plan_steps
    gen = torch.Generator(device=device).manual_seed(args.seed)
    while step < steps:
        step += 1
        if step == SPEED_SKIP + 1:
            if device == "cuda":
                torch.cuda.synchronize()
            t_steps = time.time()
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, steps, args.warmup, args.lr)
        # the batch
        n_real = int((torch.rand(args.batch, generator=gen, device=device) < P_REAL).sum()) if len(real_tr) and len(sim_tr) else (args.batch if len(real_tr) else 0)
        pick = []
        if n_real:
            pick.append(real_tr[torch.randint(len(real_tr), (n_real,), generator=gen, device=device)])
        if args.batch - n_real:
            pick.append(sim_tr[torch.randint(len(sim_tr), (args.batch - n_real,), generator=gen, device=device)])
        bi = torch.cat(pick)
        sidx, w = tabs["sidx"][bi], tabs["w"][bi]
        keep = torch.rand(sidx.shape, generator=gen, device=device) < P_KEEP_SPECTRUM
        keep = keep | (torch.rand((len(bi), 1), generator=gen, device=device) < P_ALL_SPECTRA)
        keep = keep & (sidx >= 0)
        none = ~keep.any(1)
        keep[none, 0] = True
        q = item_queries(e, sidx, w, keep)
        hd = hard[bi]
        nh = (hd >= 0).sum(1)
        u = torch.rand((len(bi), HARD_POOL), generator=gen, device=device)
        u = torch.where(hd >= 0, u, torch.full_like(u, 2.0))
        order = torch.argsort(u, dim=1)[:, :K_DECOYS]
        dec = hd.gather(1, order)
        cand = torch.cat([tabs["answer"][bi].unsqueeze(1), dec], 1)
        valid = cand >= 0
        valid[:, 0] = True
        cc = cand.clamp(min=0)
        okc = ok[cc] & (torch.rand(cc.shape, generator=gen, device=device) >= P_UNKNOWN)
        g = branch(x[cc].reshape(-1, x.shape[1]), okc.reshape(-1)).reshape(*cc.shape, -1)
        t_new = C.residual_vectors(p[cc], g)
        logits = torch.einsum("nd,ngd->ng", q, t_new) / temperature
        logits = torch.where(valid, logits, torch.full_like(logits, -1e4))
        loss = F.cross_entropy(logits, torch.zeros(len(bi), dtype=torch.long, device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = {n_: (float(q_.grad.norm()) if q_.grad is not None else 0.0) for n_, q_ in branch.named_parameters()}
        for k in C.ADAPTING:
            if gn.get(k, 0.0) > 0:
                grad_seen[k] = True
        if step in GRAD_CHECK_STEPS:
            grad_checks[str(step)] = gn
        if step == GRAD_CHECK_LAST and not all(grad_seen.values()):
            status["grad_checks"] = grad_checks
            return finish("failed_gradient", reason=f"no gradient by step {step} for {[k for k, v in grad_seen.items() if not v]}")
        torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0)
        opt.step()
        ema.update(branch)
        if step % 50 == 0 or step == 1:
            log_f.write(json.dumps({"step": step, "loss": float(loss.detach()), "lr": opt.param_groups[0]["lr"], "n_real": n_real,
                                    "mean_hard": float(nh.float().mean()), "t": round(time.time() - t_job, 1)}) + "\n")
            log_f.flush()
        if step == SPEED_STEPS and t_steps is not None:
            if device == "cuda":
                torch.cuda.synchronize()
            sps = (time.time() - t_steps) / max(SPEED_STEPS - SPEED_SKIP, 1)
            n_val = steps // args.val_every + 1
            val_s = float(status.get("val_seconds", 2.0))
            proj = (time.time() - t_job) + sps * (steps - step) + n_val * val_s + args.overhead_s
            spd = {"phase": "train", "seconds_per_step": round(sps, 5), "steps_planned": steps, "projected_job_s": round(proj, 1),
                   "max_seconds": args.max_seconds, "elapsed_s": round(time.time() - t_job, 1)}
            if proj <= args.max_seconds:
                spd["action"] = "continue"
            else:
                fit = int((args.max_seconds - (time.time() - t_job) - n_val * val_s - args.overhead_s) / sps) + step
                if fit >= MIN_STEP_FRACTION * steps:
                    steps = fit
                    spd["action"] = f"shortened to {steps} steps"
                else:
                    spd["action"] = "stop"
            status["speed"] = spd
            write_json(status_p, status)
            log(f"SPEED_PROJECTION train: {json.dumps(spd)}")
            if spd["action"] == "stop":
                return finish("stopped_speed", reason=f"the training projection passes --max-seconds: {spd}")
        if step % args.val_every == 0 or step == steps:
            tv = time.time()
            ema_sd = {k: v.detach().cpu() for k, v in ema.module.state_dict().items()}
            hv = C.health(init_sd, ema_sd)
            vr = validate(ema.module, q_val, v_cand, v_valid, p, x, ok, cho_val)
            live = C.health(init_sd, {k: v.detach().cpu() for k, v in branch.state_dict().items()})
            status["val_seconds"] = round(time.time() - tv, 2)
            entry = {"step": step, "ema_validation": {k: vr[k] for k in ("gain", "gain_cho", "n_up", "n_down", "std_ratio", "mean_abs_delta")} | {"new": vr["new"], "base": vr["base"]},
                     "ema_health_ok": hv["ok"], "ema_below": hv["below_threshold"],
                     "ema_rel_l2": {k: hv["movement"][k]["rel_l2"] for k in C.ADAPTING}, "live_rel_l2": {k: live["movement"][k]["rel_l2"] for k in C.ADAPTING},
                     "ema_out_norm": hv["movement"]["out.weight"]["norm_final"]}
            log_f.write(json.dumps({"validation": entry}) + "\n")
            log_f.flush()
            log(f"step {step}: EMA gain {vr['gain']:+.5f} (CHO {vr['gain_cho'] if vr['gain_cho'] is None else round(vr['gain_cho'], 5)}), up {vr['n_up']} down {vr['n_down']}, "
                f"health {'ok' if hv['ok'] else 'below ' + str(hv['below_threshold'])}, loss {float(loss.detach()):.4f}")
            if hv["ok"] and (best is None or vr["gain"] > best["gain"]):
                best = {"step": step, "gain": vr["gain"], "gain_cho": vr["gain_cho"]}
                save(out / "conf_best_ema.pt", ema.module, init_sd, hv, vr, step, base_sha, sdig, temperature, status, grad_checks, args, "best")
            status["best"] = best
            status["last_validation_step"] = step
            write_json(status_p, status)
        if time.time() - t_job > args.max_seconds - args.overhead_s and step < steps:
            # the job's own clock: stop training in time for the closing validation and the saves (never left to `timeout`)
            status["stopped_early"] = {"at_step": step, "planned_steps": steps, "reason": "--max-seconds less --overhead-s reached"}
            log(f"stopping at step {step} of {steps}: {status['stopped_early']['reason']}")
            break
    # the last EMA and the closing checks
    ema_sd = {k: v.detach().cpu() for k, v in ema.module.state_dict().items()}
    hl = C.health(init_sd, ema_sd)
    vl = validate(ema.module, q_val, v_cand, v_valid, p, x, ok, cho_val)
    save(out / "conf_last_ema.pt", ema.module, init_sd, hl, vl, step, base_sha, sdig, temperature, status, grad_checks, args, "last")
    status["grad_checks"] = grad_checks
    status["steps_done"] = step
    if best is None:
        return finish("failed_health", reason="no validated EMA passed the health gates")
    rec = json.loads((out / "conf_best_ema.record.json").read_text())
    if not rec["health"]["ok"]:
        return finish("failed_health", reason="the primary checkpoint fails the health gates")
    return finish(STATUS_DONE, reason="ok")


def save(path: Path, module, init_sd, hv, vr, step, base_sha, sdig, temperature, status, grad_checks, args, which: str) -> None:
    meta = {"which": which, "step": int(step), "validation": {k: v for k, v in vr.items()}, "pack_manifest_sha256": status.get("pack_manifest_sha256"),
            "seed": int(args.seed), "lr": float(args.lr), "ema": float(args.ema), "batch": int(args.batch), "k_decoys": K_DECOYS,
            "p_real": P_REAL, "p_unknown": P_UNKNOWN}
    sha = C.save_checkpoint(path, module, base_sha256=base_sha, base_structure_digest=sdig, temperature=temperature, meta=meta)
    rec = {"checkpoint": path.name, "sha256": sha, "bytes": path.stat().st_size, "which": which, "step": int(step),
           "health": {k: v for k, v in hv.items()}, "validation": vr, "grad_checks": grad_checks,
           "base_sha256": base_sha, "base_structure_digest": sdig, "temperature": temperature, "frozen": "ranker B whole (both towers): no gradient, not saved",
           "score_scale": {"within_group_std_base": vr["within_group_std_base"], "within_group_std_new": vr["within_group_std_new"],
                           "std_ratio": vr["std_ratio"], "rule": ("gate 4: the residual enters the ensemble through the shipped zscore_mean, which z-scores every "
                                                                                     "column per molecule (the calibration the gate asks for); the ratio is recorded")},
           "feature_spec_sha256": C.feature_spec_digest(), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(path.with_suffix(".record.json"), rec)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("run",))
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=VAL_EVERY)
    ap.add_argument("--spec-batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=28)
    ap.add_argument("--max-seconds", type=float, default=3000.0, help="the whole job: cache, training, validations, saves")
    ap.add_argument("--expected-step-s", type=float, default=0.02, help="for the cache-phase projection only")
    ap.add_argument("--overhead-s", type=float, default=120.0, help="loading, hard decoys, closing validation and saves")
    ap.add_argument("--expect-base-sha256", default="")
    ap.add_argument("--no-verify", action="store_true", help="skip the pack's SHA-256 check (the launcher checks on upload)")
    ap.add_argument("--max-train-items", type=int, default=0, help="smoke run and probe only")
    ap.add_argument("--max-val-items", type=int, default=0, help="smoke run and probe only")
    ap.add_argument("--spectra-cache", type=Path, default=None, help="the CPU learning-rate probe only: reuse the spectrum vectors between runs")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
