"""Trainer of PrePool-MultiSpec (exp-w5-prepool-multispec): two stages, `cache` and `train`. Run on the GPU by the
Colab launcher (colab_prepool_multispec.py, the coordinator only), and on the CPU for the smoke run.

  cache  Ranker B's frozen towers, ONCE, before training: every spectrum of the pack through B's spectrum tower (the
         shipped featurisation, top 100 peaks; float32, TF32 on CUDA) and every structure of the pack through B's
         structure tower (dense log1p fingerprints; rounded through float16 as contrastive.Ranker.embed_dense does).
         Writes `frozen_cache.pt` (tensors only) with the digests of the pack and of B's checkpoint. B's temperature
         (`temperature.log_t`, training only) is read from the checkpoint here and stored with the cache.
  train  The training loop. It reads the cache and never runs a frozen model: B's per-candidate cosine s_B and B's
         pooled direction ebar are computed from the cached vectors of the spectra the item uses. The PrePool
         encoder (a trainable copy of B's spectrum tower) and the zero gate are the only modules that run forward.

The loss, per group: the answer and C-1 same-formula decoys (another block than the answer's), logits
(s_B + delta) / T with T fixed at B's converged temperature, softmax cross-entropy on the answer. Decoys: the cache
stage ranks each training group's pool (up to 64 structures) by ranker B's own score with the group's pooled direction
and keeps the HARD_K hardest; an item draws its C-1 decoys at random among them (B's confusions are what the residual
can fix; with random same-formula decoys B is right on most items). Validation uses each validation group's whole
pool (no selection by B).
An item: K' spectra drawn from the group's (2 <= K' <= min(K, K_MAX)), random distinct slot ids; condition dropout
(the encoder's input only): adduct unknown with p_adduct, polarity unknown with p_polarity, energy unknown with p_energy.

Speed check (the brief): after `--speed-steps` steps the trainer times the steps since `--speed-skip`, projects the
time of the planned steps plus the validations, prints `SPEED_PROJECTION {json}` and writes it to status.json. When
the projection passes `--max-train-seconds`, it shortens the run to the steps that fit if that keeps at least
`--min-step-fraction` of the plan (the cosine schedule is recomputed; the speed check falls inside the warm-up); if not,
it stops at once with status `stopped_speed_projection` and exit code 3. `--max-train-seconds` is also a hard stop.

No silent restart: a fresh run refuses an output directory that holds `train_state.pt`; `--resume` refuses one that
does not, and continues at the saved step (logged as `resumed_from_step`). The health record (`*.record.json`) holds:
per-group relative weight movement, the conditioning tables' norms (unknown rows included), the scalars (none clamped;
T fixed), the gradient norm of every group at step 1 (only the gate) and after the gate opened (all groups), and the
validation of B alone and of B + delta on the internal panel (molecules B never trained on).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
if os.environ.get("PREPOOL_CODE_ROOT"):
    sys.path.insert(0, os.environ["PREPOOL_CODE_ROOT"])
else:
    sys.path.insert(0, str(HERE.parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.isomer_rank import prepool_multispec as P  # noqa: E402
from pipeline.isomer_rank.contrastive import adduct_weights  # noqa: E402
from pipeline.isomer_rank.featurise import N_ENERGY_BINS, ENERGY_BIN_EV, query_batch  # noqa: E402
from pipeline.isomer_rank.model import PairModel  # noqa: E402

ADDUCT_TABLE = "formate_equal"
STATUS = "status.json"
STATE = "train_state.pt"
LOG = "train_log.jsonl"
BEST = "prepool_best_ema.pt"
LAST = "prepool_last_ema.pt"
CACHE = "frozen_cache.pt"
HARD_K = 47


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(path)


def energies_from_bits(bits: int) -> list[float] | None:
    """Bin centres of the marked 5 eV bins (energy_multihot maps each back to its bin); None for the unknown bin."""
    vals = [ENERGY_BIN_EV * i + ENERGY_BIN_EV / 2 for i in range(N_ENERGY_BINS) if (int(bits) >> i) & 1]
    return vals or None


# ------------------------------------------------------------------------------------------------------- the pack


class Pack:
    def __init__(self, d: Path):
        self.dir = Path(d)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        g = pq.read_table(self.dir / "groups.parquet").to_pandas()
        self.g_block = g.block.astype(str).to_numpy()
        self.g_sid = g.struct_id.to_numpy(np.int64)
        self.g_fk = g.formula_key.to_numpy(np.uint64)
        if g.formula_key.dtype != np.uint64:
            raise TypeError("groups.formula_key is not uint64")
        self.g_split = g.split.astype(str).to_numpy()
        self.g_source = g.source.astype(str).to_numpy()
        self.g_off = g.spec_off.to_numpy(np.int64)
        self.g_n = g.n_spec.to_numpy(np.int64)
        self.g_npol = g.n_pol.to_numpy(np.int64)
        self.g_cls = g.element_class.astype(str).to_numpy()
        self.g_inst = g.instrument_class.astype(str).to_numpy()
        s = pq.read_table(self.dir / "spectra.parquet").to_pandas()
        self.prec = s.precursor_mz.to_numpy(np.float64)
        self.adduct = s.adduct.astype(str).tolist()
        self.pol = s.polarity.to_numpy(np.int64)
        self.ebits = s.energy_bits.to_numpy(np.int64)
        self.poff = s.peak_off.to_numpy(np.int64)
        self.npk = s.n_peaks.to_numpy(np.int64)
        # the shipped weights (contrastive.adduct_weights: an adduct outside the table weighs DEFAULT_ADDUCT_WEIGHT)
        self.w = adduct_weights(self.adduct, ADDUCT_TABLE)
        self.mz = np.load(self.dir / "peaks_mz.npy", mmap_mode="r")
        self.it = np.load(self.dir / "peaks_int.npy", mmap_mode="r")
        self.n_struct = pq.read_metadata(self.dir / "structures.parquet").num_rows
        pools = pq.read_table(self.dir / "pools.parquet").to_pandas()
        if pools.formula_key.dtype != np.uint64:
            raise TypeError("pools.formula_key is not uint64")
        self.pool_tr = {int(k): np.asarray(v, np.int64) for k, v in zip(pools.formula_key.to_numpy(np.uint64).tolist(), pools.train_struct_ids)}
        self.pool_va = {int(k): np.asarray(v, np.int64) for k, v in zip(pools.formula_key.to_numpy(np.uint64).tolist(), pools.val_struct_ids)}
        self.train_idx = np.flatnonzero(self.g_split == "train")
        self.val_idx = np.flatnonzero(self.g_split == "val")

    def spectrum(self, j: int, *, drop_adduct=False, drop_pol=False, drop_energy=False) -> dict[str, Any]:
        a, n = int(self.poff[j]), int(self.npk[j])
        ad = None if drop_adduct else self.adduct[j]
        mode = None if drop_pol else ("positive" if self.pol[j] == 0 else "negative")
        return {"mz": np.asarray(self.mz[a:a + n], np.float64), "intensity": np.asarray(self.it[a:a + n], np.float64),
                "precursor_mz": float(self.prec[j]), "adduct": ad, "ionization_mode": mode,
                "energies": None if drop_energy else energies_from_bits(int(self.ebits[j]))}

        self.hard: np.ndarray | None = None  # (groups, HARD_K) from the cache; -1 padded

    def decoys(self, gi: int, split: str) -> np.ndarray:
        if split == "train" and self.hard is not None:
            h = self.hard[gi]
            return h[h >= 0].astype(np.int64)
        pool = (self.pool_va if split == "val" else self.pool_tr).get(int(self.g_fk[gi]), np.zeros(0, np.int64))
        return pool[pool != self.g_sid[gi]]  # split "train_pool": the whole training pool


def make_item(pack: Pack, gi: int, rng: np.random.Generator, *, train: bool, n_cand: int, budget: int, k_max: int,
              p_adduct: float, p_pol: float, p_energy: float) -> dict[str, np.ndarray]:
    n = int(pack.g_n[gi])
    off = int(pack.g_off[gi])
    if train:
        k = int(rng.integers(2, min(n, k_max) + 1))
        chosen = np.sort(rng.choice(n, size=k, replace=False))
        slots = rng.choice(k_max, size=k, replace=False)
    else:
        k = min(n, k_max)
        chosen = np.arange(k)
        slots = np.arange(k)
    sids = off + chosen
    items = []
    for j in sids.tolist():
        if train:
            items.append(pack.spectrum(j, drop_adduct=rng.random() < p_adduct, drop_pol=rng.random() < p_pol, drop_energy=rng.random() < p_energy))
        else:
            items.append(pack.spectrum(j))
    w = pack.w[sids]
    lay = P.layout(items, weights=w.tolist(), budget=budget, k_max=k_max, slots=slots.tolist())
    spec_ids = np.full(k_max, -1, np.int64)
    spec_w = np.zeros(k_max, np.float32)
    spec_ids[:k] = sids
    spec_w[:k] = w
    dec = pack.decoys(gi, "train" if train else "val")
    if train and len(dec) > n_cand - 1:
        dec = rng.choice(dec, size=n_cand - 1, replace=False)
    dec = dec[:n_cand - 1]
    cand = np.full(n_cand, -1, np.int64)
    cand[0] = pack.g_sid[gi]
    cand[1:1 + len(dec)] = dec
    lay.update({"spec_ids": spec_ids, "spec_w": spec_w, "cand": cand, "group": np.array([gi], np.int64)})
    return lay


ITEM_KEYS = P.LAYOUT_KEYS + ("spec_ids", "spec_w", "cand", "group")


def collate(items: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    out = {k: torch.from_numpy(np.stack([it[k] for it in items])) for k in ITEM_KEYS}
    out["k"] = out["k"].view(-1)
    out["group"] = out["group"].view(-1)
    return out


class TrainSet(torch.utils.data.IterableDataset):
    """An endless stream of training items; each worker its own seed (step-dependent, so a resume does not replay)."""

    def __init__(self, pack: Pack, seed: int, start_step: int, batch: int, kw: dict[str, Any], p_sim: float):
        self.pack, self.seed, self.start_step, self.batch, self.kw, self.p_sim = pack, seed, start_step, batch, kw, p_sim

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, self.start_step, wid])
        tr = self.pack.train_idx
        real = tr[self.pack.g_source[tr] == "real"]
        sim = tr[self.pack.g_source[tr] == "sim"]
        while True:
            items = []
            for _ in range(self.batch):
                src = sim if (len(sim) and (rng.random() < self.p_sim or not len(real))) else real
                gi = int(src[rng.integers(len(src))])
                items.append(make_item(self.pack, gi, rng, train=True, **self.kw))
            yield collate(items)


def _worker_init(_wid: int) -> None:
    # the sibling's finding: threading_guard.mp_worker_initializer can freeze forked DataLoader workers; set the
    # thread caps only (no numba)
    from pipeline.threading_guard import configure_worker_threads
    configure_worker_threads(1, set_numba=False)


# --------------------------------------------------------------------------------------------------- the cache


def build_cache(args) -> dict[str, Any]:
    """B's frozen towers over the pack, once."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    pack = Pack(Path(args.pack))
    model, rec = PairModel.load(args.base, "cpu")
    ck = torch.load(args.base, map_location="cpu", weights_only=True)
    if "temperature.log_t" not in ck["state_dict"]:
        raise SystemExit(f"{args.base} holds no temperature.log_t: the trainer's temperature is B's own")
    log_t = float(ck["state_dict"]["temperature.log_t"])
    del ck
    model.to(dev).eval()
    t0 = time.time()
    n_spec = len(pack.prec)
    d = model.spectrum_encoder.d_model
    spec_vec = torch.empty((n_spec, d), dtype=torch.float32)
    bs = int(args.cache_batch)
    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, n_spec, bs):
            e = min(s + bs, n_spec)
            js = range(s, e)
            b = query_batch([np.asarray(pack.mz[pack.poff[j]:pack.poff[j] + pack.npk[j]], np.float64) for j in js],
                            [np.asarray(pack.it[pack.poff[j]:pack.poff[j] + pack.npk[j]], np.float64) for j in js],
                            [float(pack.prec[j]) for j in js], [pack.adduct[j] for j in js], ["unknown"] * (e - s),
                            [energies_from_bits(int(pack.ebits[j])) for j in js])
            spec_vec[s:e] = model.encode_spectra(b.to(dev)).float().cpu()
            if (s // bs) % 200 == 0:
                log(f"  cache: spectra {e:,} of {n_spec:,} ({time.time() - t0:.0f} s)")
    t1 = time.time()
    fp_off = np.load(Path(args.pack) / "fp_off.npy")
    fp_idx = np.load(Path(args.pack) / "fp_idx.npy")
    fp_cnt = np.load(Path(args.pack) / "fp_cnt.npy")
    n_st = len(fp_off) - 1
    struct_vec = torch.empty((n_st, d), dtype=torch.float16)
    sb = 4096
    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, n_st, sb):
            e = min(s + sb, n_st)
            dense = np.zeros((e - s, 4096), np.float32)
            a, b_ = fp_off[s], fp_off[e]
            rows = np.repeat(np.arange(e - s), np.diff(fp_off[s:e + 1]))
            dense[rows, fp_idx[a:b_].astype(np.int64)] = np.log1p(fp_cnt[a:b_].astype(np.float32))
            v = model.encode_structures(torch.from_numpy(dense).to(dev)).float().cpu()
            struct_vec[s:e] = v.to(torch.float16)
    t2 = time.time()
    hard, hard_stats = mine_hard(pack, spec_vec, struct_vec, dev, HARD_K)
    finite_s = torch.isfinite(spec_vec).all(dim=1)
    meta = {"hard_k": HARD_K, "hard": hard_stats, "hard_seconds": round(time.time() - t2, 1), "base": str(args.base), "base_sha256": sha256_file(Path(args.base)), "pack_manifest_sha256": sha256_file(Path(args.pack) / "manifest.json"),
            "temperature": math.exp(log_t), "log_t": log_t, "n_spectra": n_spec, "n_structures": n_st, "spectra_seconds": round(t1 - t0, 1),
            "structures_seconds": round(t2 - t1, 1), "device": str(dev), "precision": "float32 (TF32 on CUDA); structures rounded through float16",
            "spectra_not_finite": int((~finite_s).sum())}
    torch.save({"spec_vec": spec_vec, "struct_vec": struct_vec, "hard": torch.from_numpy(hard), "meta": meta}, out_dir / CACHE)
    write_json(out_dir / "cache_meta.json", meta)
    log(f"cache written: {n_spec:,} spectra, {n_st:,} structures ({meta['spectra_seconds']} + {meta['structures_seconds']} s)")
    return meta


def mine_hard(pack: Pack, spec_vec: torch.Tensor, struct_vec: torch.Tensor, dev: torch.device, k: int,
              batch: int = 512) -> tuple[np.ndarray, dict[str, Any]]:
    """For every training group: its pool's decoys ordered by ranker B's own score (the group's pooled direction over
    all its spectra, the shipped adduct weights), the k highest kept. Validation groups: -1 (they use their pool)."""
    n_g = len(pack.g_sid)
    hard = np.full((n_g, k), -1, np.int32)
    tr = pack.train_idx
    above = []
    n_pool = []
    for s in range(0, len(tr), batch):
        gis = tr[s:s + batch]
        pools = [pack.decoys(int(gi), "train_pool") for gi in gis]
        width = max(1, max(len(p) for p in pools))
        P_ = np.full((len(gis), width), -1, np.int64)
        for i, p in enumerate(pools):
            P_[i, :len(p)] = p
        ids = [np.arange(pack.g_off[gi], pack.g_off[gi] + pack.g_n[gi]) for gi in gis]
        kmax = max(len(x) for x in ids)
        S = np.full((len(gis), kmax), -1, np.int64)
        for i, x in enumerate(ids):
            S[i, :len(x)] = x
        S_t = torch.from_numpy(S)
        w = torch.from_numpy(np.where(S >= 0, pack.w[np.clip(S, 0, None)], 0.0).astype(np.float32))
        w = torch.where(w.sum(1, keepdim=True) > 0, w, (S_t >= 0).float())
        E = spec_vec[S_t.clamp(min=0)].float()
        ebar = F.normalize((E * w.unsqueeze(-1)).sum(1), dim=-1).to(dev)
        P_t = torch.from_numpy(P_)
        t = struct_vec[P_t.clamp(min=0)].to(dev).float()
        sc = torch.einsum("bd,bcd->bc", ebar, t).masked_fill(P_t.to(dev) < 0, float("-inf"))
        ta = struct_vec[torch.from_numpy(pack.g_sid[gis])].to(dev).float()
        s_ans = (ebar * ta).sum(-1, keepdim=True)
        above.append(((sc >= s_ans) & (P_t.to(dev) >= 0)).sum(1).cpu().numpy())
        order = torch.argsort(sc, dim=1, descending=True)[:, :k].cpu().numpy()
        for i in range(len(gis)):
            o = [P_[i, j] for j in order[i] if P_[i, j] >= 0]
            hard[gis[i], :len(o)] = o
            n_pool.append(len(pools[i]))
    above = np.concatenate(above) if above else np.zeros(0)
    stats = {"train_groups": int(len(tr)), "mean_pool": float(np.mean(n_pool)) if n_pool else 0.0,
             "mean_hard": float((hard[tr] >= 0).sum(1).mean()) if len(tr) else 0.0,
             "b_answer_first_in_pool_share": float((above == 0).mean()) if len(above) else None,
             "b_decoys_at_or_above_answer_mean": float(above.mean()) if len(above) else None}
    return hard, stats


# --------------------------------------------------------------------------------------------------- training


def base_terms(b: dict[str, torch.Tensor], spec_vec: torch.Tensor, struct_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(s_B (B, C), ebar (B, d), t (B, C, d), cand mask (B, C)) from the cache."""
    ids = b["spec_ids"]
    dev = ids.device
    present = ids >= 0
    E = spec_vec[ids.clamp(min=0).to(spec_vec.device)].to(dev, non_blocking=True).float()  # (B, K, d)
    w = b["spec_w"].float() * present.float()
    ebar = F.normalize((E * w.unsqueeze(-1)).sum(1), dim=-1)
    cand = b["cand"]
    cm = cand >= 0
    t = struct_vec[cand.clamp(min=0).to(struct_vec.device)].to(dev, non_blocking=True).float()  # (B, C, d)
    cos = torch.einsum("bkd,bcd->bkc", E, t)
    s_b = (cos * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-12)
    return s_b, ebar, t, cm


def rank_metrics(scores: torch.Tensor, cm: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(reciprocal rank at cut 25, top-1) of the answer (column 0); ties count against the answer."""
    s = scores.masked_fill(~cm, float("-inf"))
    ans = s[:, :1]
    place = (s[:, 1:] >= ans).sum(1) + 1
    rr = torch.where(place <= 25, 1.0 / place.float(), torch.zeros_like(place, dtype=torch.float32))
    return rr.cpu().numpy(), (place == 1).cpu().numpy()


def amp_dtype(dev: torch.device) -> torch.dtype | None:
    """bfloat16 where the GPU supports it (L4), float16 with a GradScaler otherwise (T4), nothing on the CPU."""
    if dev.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def validate(model: P.PrePoolResidual, pack: Pack, spec_vec, struct_vec, dev, kw: dict[str, Any], batch: int, max_groups: int | None = None) -> dict[str, Any]:
    model.eval()
    idx = pack.val_idx if max_groups is None else pack.val_idx[:max_groups]
    rng = np.random.default_rng(0)
    rr_b, rr_m, t1_b, t1_m, gis = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            items = [make_item(pack, int(gi), rng, train=False, **kw) for gi in idx[s:s + batch]]
            b = {k: v.to(dev) for k, v in collate(items).items()}
            s_b, ebar, t, cm = base_terms(b, spec_vec, struct_vec)
            ad = amp_dtype(dev)
            with torch.autocast(device_type=dev.type, dtype=ad or torch.bfloat16, enabled=ad is not None):
                d = model(b, ebar, t)
            r0, a0 = rank_metrics(s_b, cm)
            r1, a1 = rank_metrics(s_b + d.float(), cm)
            rr_b.append(r0); rr_m.append(r1); t1_b.append(a0); t1_m.append(a1); gis.append(b["group"].cpu().numpy())
    model.train()
    rr_b, rr_m, t1_b, t1_m, gis = map(np.concatenate, (rr_b, rr_m, t1_b, t1_m, gis))
    out: dict[str, Any] = {"n": int(len(gis)), "mrr_base": float(rr_b.mean()), "mrr_model": float(rr_m.mean()),
                           "gain": float((rr_m - rr_b).mean()), "top1_base": float(t1_b.mean()), "top1_model": float(t1_m.mean()),
                           "better": int((rr_m > rr_b).sum()), "worse": int((rr_m < rr_b).sum())}
    subsets = {"both_polarities": pack.g_npol[gis] == 2, "cho": pack.g_cls[gis] == "CHO", "timsTOF": pack.g_inst[gis] == "timsTOF",
               "k_ge_3": pack.g_n[gis] >= 3}
    for name, m in subsets.items():
        out[name] = {"n": int(m.sum()), "gain": float((rr_m[m] - rr_b[m]).mean()) if m.any() else None,
                     "mrr_base": float(rr_b[m].mean()) if m.any() else None}
    return out


def param_groups(model: P.PrePoolResidual, args) -> list[dict[str, Any]]:
    new_ids = {id(p) for g in P.ZERO_INIT_GROUPS if g != "gate" for p in P.module_groups(model)[g]}
    gate_ids = {id(model.gate.weight)}
    enc_decay, enc_nodecay, new, gate = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in gate_ids:
            gate.append(p)
        elif id(p) in new_ids:
            new.append(p)
        elif p.ndim >= 2:
            enc_decay.append(p)
        else:
            enc_nodecay.append(p)
    return [{"params": enc_decay, "lr": args.lr_enc, "weight_decay": args.wd, "name": "encoder"},
            {"params": enc_nodecay, "lr": args.lr_enc, "weight_decay": 0.0, "name": "encoder_nodecay"},
            {"params": new, "lr": args.lr_new, "weight_decay": 0.0, "name": "new_tables"},
            {"params": gate, "lr": args.lr_gate, "weight_decay": 0.0, "name": "gate"}]


def lr_factor(step: int, total: int, warmup: int, floor: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))


def speed_decision(per_step: float, elapsed: float, step: int, total: int, val_every: int, val_seconds: float,
                   max_train_seconds: float, min_step_fraction: float) -> dict[str, Any]:
    """The projection after the timed steps: the planned steps' time (validations included) against the limit.
    `continue` when it fits; `shortened` to the steps that fit when they are at least `min_step_fraction` of the plan;
    `stop` otherwise."""
    n_val = max(1, total // max(1, val_every))
    proj = elapsed + per_step * (total - step) + n_val * val_seconds
    fit = int((max_train_seconds - elapsed - n_val * val_seconds) / per_step) + step if per_step > 0 else total
    rec = {"seconds_per_step": round(per_step, 4), "elapsed_s": round(elapsed, 1), "planned_steps": int(total),
           "projected_train_s": round(proj, 1), "max_train_seconds": float(max_train_seconds), "steps_that_fit": int(fit),
           "min_step_fraction": float(min_step_fraction),
           "projected_end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + max(0.0, proj - elapsed)))}
    if proj <= max_train_seconds:
        rec.update({"action": "continue", "new_total": int(total)})
    elif fit >= min_step_fraction * total:
        rec.update({"action": f"shortened to {fit} steps", "new_total": int(fit)})
    else:
        rec.update({"action": "stop", "new_total": int(step)})
    return rec


def group_grad_norms(model: P.PrePoolResidual) -> dict[str, float]:
    out = {}
    for g, ps in P.module_groups(model).items():
        out[g] = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum()) for p in ps if p.grad is not None))
    return out


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for n, p in model.named_parameters():
            self.shadow[n].mul_(self.decay).add_(p.detach().float(), alpha=1 - self.decay)

    def swap(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Load the EMA weights into the model; return the raw ones."""
        raw = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(self.shadow[n].to(p.dtype))
        return raw

    @staticmethod
    def restore(model: torch.nn.Module, raw: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(raw[n])


def health_record(model, init_state, temperature, grad_first, grad_open, val0, val, args, extra) -> dict[str, Any]:
    mv = P.movement_report(model, init_state)
    adapt = [g for g in mv if g.startswith("layer_")] + ["front_end", "base_condition_tokens"]
    low = [g for g in adapt if mv[g].get("rel_l2") is not None and mv[g]["rel_l2"] < 0.01]
    zero_left = [g for g in P.ZERO_INIT_GROUPS if mv[g]["final_l2"] == 0.0]
    cn = P.conditioning_norms(model)
    dead = [k for k, v in cn.items() if v.get("norm", 1.0) == 0.0 or v.get("unknown_row_norm", 1.0) == 0.0
            or any(r == 0.0 for r in v.get("row_norms", []))]
    return {"schema": P.SCHEMA, "movement": mv, "modules_meant_to_adapt": adapt, "modules_below_1pct": low,
            "zero_init_groups_still_zero": zero_left, "conditioning_norms": cn, "dead_tables_or_rows": dead,
            "scalars": P.scalar_report(model, temperature), "grad_norms_step1": grad_first, "grad_norms_after_gate_opened": grad_open,
            "groups_without_gradient_after_gate_opened": [g for g, v in (grad_open or {}).items() if v == 0.0],
            "validation_step0_base_only": val0, "validation": val,
            "gate_1_no_silent_noop": not low and not zero_left, "gate_2_no_dead_tables": not dead,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, **extra}


def train(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_p = out / STATE
    if args.resume and not state_p.exists():
        raise SystemExit(f"--resume: {state_p} does not exist (no silent restart from step 0)")
    if not args.resume and state_p.exists():
        raise SystemExit(f"{state_p} exists: pass --resume to continue it, or choose another --out (no silent restart)")
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    t_start = time.time()
    pack = Pack(Path(args.pack))
    cache = torch.load(Path(args.cache), map_location="cpu", weights_only=True, mmap=True)  # mapped, not copied: about 8 GB
    meta = cache["meta"]
    if meta["pack_manifest_sha256"] != sha256_file(Path(args.pack) / "manifest.json"):
        raise SystemExit("the cache was built from another pack")
    base_sha = sha256_file(Path(args.base))
    if meta["base_sha256"] != base_sha:
        raise SystemExit("the cache was built from another base checkpoint")
    # the caches stay in host memory (a T4 has 16 GB); each step gathers its rows and moves them to the device
    spec_vec = cache["spec_vec"]
    struct_vec = cache["struct_vec"]
    pack.hard = cache["hard"].numpy() if "hard" in cache else None
    if pack.hard is None:
        raise SystemExit("the cache holds no mined decoys: rebuild it with this trainer's `cache` stage")
    del cache
    temperature = float(meta["temperature"]) if args.temperature is None else float(args.temperature)
    base, _ = PairModel.load(args.base, "cpu")
    model = P.build_from_ranker(base, k_max=args.k_max, sigma=args.sigma, k1_mode="base")
    del base
    model.encoder.gradient_checkpointing = bool(args.grad_ckpt)
    model.to(dev).train()
    init_state = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(param_groups(model, args), betas=(0.9, 0.98), eps=1e-8)
    ema = EMA(model, args.ema)
    adt = amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=adt == torch.float16)
    step = 0
    total = int(args.steps)
    history: list[dict[str, Any]] = []
    best = {"gain": -1e9, "step": -1}
    grad_first = grad_open = None
    kw = {"n_cand": args.n_cand, "budget": args.budget, "k_max": args.k_max, "p_adduct": args.p_adduct, "p_pol": args.p_pol, "p_energy": args.p_energy}
    vkw = dict(kw)
    vkw["n_cand"] = args.n_cand_val
    if args.resume:
        st = torch.load(state_p, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        ema.shadow = {k: v.to(torch.float32) for k, v in st["ema"].items()}
        init_state = st["init_state"]
        step, total, best, history = int(st["step"]), int(st["total"]), st["best"], st["history"]
        grad_first, grad_open = st.get("grad_first"), st.get("grad_open")
        log(f"resumed_from_step {step} (total {total})")
        if step <= 0:
            raise SystemExit("the saved state is at step 0: refusing a silent restart")
    status: dict[str, Any] = {"status": "running", "step": step, "total": total, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "resumed_from_step": step if args.resume else None}
    write_json(out / STATUS, status)
    val0 = None
    if not args.resume:
        val0 = validate(model, pack, spec_vec, struct_vec, dev, vkw, args.val_batch, args.val_max)
        log(f"step 0 validation (B alone; the gate is zero): {json.dumps({k: val0[k] for k in ('n', 'mrr_base', 'mrr_model', 'gain')})}")
        if abs(val0["gain"]) > 0:
            raise SystemExit("the zero gate changed the validation: delta is not exactly 0 at initialisation")
    else:
        val0 = st.get("val0")
    ds = TrainSet(pack, args.seed, step, args.batch, kw, args.p_sim)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.workers, worker_init_fn=_worker_init if args.workers else None,
                                     persistent_workers=bool(args.workers), prefetch_factor=4 if args.workers else None)
    it = iter(dl)
    stop_flag = {"sig": None}

    def _on_signal(signum, _frame):
        stop_flag["sig"] = signum
    signal.signal(signal.SIGTERM, _on_signal)
    t_loop = time.time()
    t_speed0 = None
    speed_done = args.resume
    logf = open(out / LOG, "a")
    try:
        while step < total:
            if stop_flag["sig"] is not None:
                status.update({"status": "stopped_signal", "signal": stop_flag["sig"]})
                break
            if time.time() - t_start > args.max_train_seconds:
                status.update({"status": "stopped_time_limit"})
                log(f"time limit ({args.max_train_seconds} s) at step {step}")
                break
            b = {k: v.to(dev, non_blocking=True) for k, v in next(it).items()}
            f = lr_factor(step, total, args.warmup, args.lr_floor)
            for g in opt.param_groups:
                g["lr"] = g.setdefault("base_lr", g["lr"]) * f
            s_b, ebar, t, cm = base_terms(b, spec_vec, struct_vec)
            with torch.autocast(device_type=dev.type, dtype=adt or torch.bfloat16, enabled=adt is not None):
                d = model(b, ebar, t)
            logits = ((s_b + d.float()) / temperature).masked_fill(~cm, float("-inf"))
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if step == 0:
                grad_first = group_grad_norms(model)
            if grad_open is None and step >= args.grad_check_step:
                grad_open = group_grad_norms(model)
                missing = [g for g, v in grad_open.items() if v == 0.0]
                log(f"gradient flow at step {step}: groups without gradient {missing}")
                if missing:
                    status.update({"status": "failed_gradient_flow", "groups_without_gradient": missing})
                    break
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            step += 1
            if not torch.isfinite(loss):
                status.update({"status": "failed_nonfinite_loss"})
                break
            if step == args.speed_skip:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_speed0 = time.time()
            if not speed_done and step == args.speed_steps:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                per = (time.time() - t_speed0) / max(1, args.speed_steps - args.speed_skip)
                rec = speed_decision(per, time.time() - t_start, step, total, args.val_every, args.val_seconds_estimate,
                                     args.max_train_seconds, args.min_step_fraction)
                print("SPEED_PROJECTION " + json.dumps(rec), flush=True)
                status["speed"] = rec
                write_json(out / STATUS, status)
                if rec["action"] == "stop":
                    status.update({"status": "stopped_speed_projection"})
                    break
                total = int(rec["new_total"])
                speed_done = True
            if step % args.log_every == 0:
                rec = {"step": step, "loss": float(loss.detach()), "grad_norm": float(gn), "lr_enc": opt.param_groups[0]["lr"],
                       "gate_norm": float(model.gate.weight.detach().norm()), "delta_abs_mean": float(d.detach().abs().mean()),
                       "elapsed_s": round(time.time() - t_start, 1)}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                log(json.dumps(rec))
            if step % args.val_every == 0 or step == total:
                raw = ema.swap(model)
                val = validate(model, pack, spec_vec, struct_vec, dev, vkw, args.val_batch, args.val_max)
                history.append({"step": step, **{k: val[k] for k in ("mrr_base", "mrr_model", "gain", "better", "worse")}})
                log(f"validation step {step} (EMA): gain {val['gain']:+.4f} (B {val['mrr_base']:.4f} -> {val['mrr_model']:.4f}); "
                    f"both polarities {val['both_polarities']['gain']}, CHO {val['cho']['gain']}")
                if val["gain"] > best["gain"]:
                    best = {"gain": val["gain"], "step": step, "val": val}
                    rec = health_record(model, init_state, temperature, grad_first, grad_open, val0, val, args,
                                        {"step": step, "total": total, "base_sha256": base_sha, "temperature": temperature})
                    P.save_checkpoint(out / BEST, model, {"base_sha256": base_sha, "token_budget": args.budget, "step": step,
                                                          "temperature": temperature, "ema": args.ema, "selected_by": "internal validation gain"})
                    write_json(out / (BEST.replace(".pt", ".record.json")), rec)
                EMA.restore(model, raw)
                status.update({"step": step, "total": total, "best": {"step": best["step"], "gain": best["gain"]}})
                write_json(out / STATUS, status)
            if step % args.state_every == 0 and step < total:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema.shadow, "init_state": init_state, "step": step,
                            "total": total, "best": best, "history": history, "grad_first": grad_first, "grad_open": grad_open, "val0": val0},
                           out / STATE)
        else:
            status["status"] = "finished"
    finally:
        logf.close()
    # the last EMA, its record, and the final status
    raw = ema.swap(model)
    rec = health_record(model, init_state, temperature, grad_first, grad_open, val0, history[-1] if history else None, args,
                        {"step": step, "total": total, "base_sha256": base_sha, "temperature": temperature, "best": {"step": best["step"], "gain": best["gain"]},
                         "history": history})
    if step > 0 and status.get("status") not in ("failed_gradient_flow", "failed_nonfinite_loss", "stopped_speed_projection"):
        P.save_checkpoint(out / LAST, model, {"base_sha256": base_sha, "token_budget": args.budget, "step": step, "temperature": temperature,
                                              "ema": args.ema, "selected_by": "last"})
    write_json(out / LAST.replace(".pt", ".record.json"), rec)
    EMA.restore(model, raw)
    status.update({"step": step, "total": total, "best": {"step": best["step"], "gain": best["gain"]}, "seconds": round(time.time() - t_start, 1),
                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if status.get("status") == "running":
        status["status"] = "finished"
    write_json(out / STATUS, status)
    log(f"done: {status['status']} at step {step}; best validation gain {best['gain']:+.4f} at step {best['step']}")
    return 3 if status["status"] == "stopped_speed_projection" else (1 if status["status"].startswith("failed") else 0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--pack", required=True)
    c.add_argument("--base", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    c.add_argument("--cache-batch", type=int, default=256)
    t = sub.add_parser("train")
    t.add_argument("--pack", required=True)
    t.add_argument("--base", required=True)
    t.add_argument("--cache", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--seed", type=int, default=17)
    t.add_argument("--steps", type=int, default=9000)
    t.add_argument("--batch", type=int, default=48)
    t.add_argument("--n-cand", type=int, default=32)
    t.add_argument("--n-cand-val", type=int, default=65, help="answer + the whole validation pool (up to 64)")
    t.add_argument("--budget", type=int, default=P.TOKEN_BUDGET)
    t.add_argument("--k-max", type=int, default=P.K_MAX)
    t.add_argument("--sigma", type=float, default=P.SHIFT_SIGMA_DA)
    t.add_argument("--p-sim", type=float, default=0.3)
    t.add_argument("--p-adduct", type=float, default=0.1)
    t.add_argument("--p-pol", type=float, default=0.05)
    t.add_argument("--p-energy", type=float, default=0.1)
    t.add_argument("--lr-enc", type=float, default=1e-5)
    t.add_argument("--lr-new", type=float, default=1e-4)
    t.add_argument("--lr-gate", type=float, default=1e-4)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--warmup", type=int, default=300)
    t.add_argument("--lr-floor", type=float, default=0.1)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--temperature", type=float, default=None, help="default: B's own (from the cache)")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--grad-ckpt", action="store_true")
    t.add_argument("--grad-check-step", type=int, default=20)
    t.add_argument("--val-every", type=int, default=1000)
    t.add_argument("--val-batch", type=int, default=64)
    t.add_argument("--val-max", type=int, default=None)
    t.add_argument("--val-seconds-estimate", type=float, default=40.0)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--state-every", type=int, default=2000)
    t.add_argument("--speed-skip", type=int, default=20)
    t.add_argument("--speed-steps", type=int, default=100)
    t.add_argument("--max-train-seconds", type=float, default=3000.0)
    t.add_argument("--min-step-fraction", type=float, default=0.6)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    log(f"code: {P.__file__}; torch {torch.__version__}; device {a.device}")
    if a.cmd == "cache":
        build_cache(a)
        return 0
    return train(a)


if __name__ == "__main__":
    raise SystemExit(main())
