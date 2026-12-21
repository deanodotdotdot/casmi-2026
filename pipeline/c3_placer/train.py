"""Cluster-disjoint out-of-fold training and nested policy selection for the placer.

Folds: every episode of a congener cluster (all conditions of all its molecules) is in one fold,
fold = SHA-256(cluster_id) mod 5. For outer fold f:
  1. inner OOF: for each other fold g, fit on the training folds minus g and predict g;
  2. choose each policy's bars on those inner predictions only (fold f is never seen);
  3. fit the outer model on every training fold and predict fold f; apply the chosen policies.
The outer predictions of all five folds form the reading. No episode is ever predicted by a model that trained on its
cluster, and no policy bar is chosen on the episodes it is evaluated on.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from pipeline.c3_placer import features as FE
from pipeline.c3_placer import model as M
from pipeline.c3_placer import placement as P
from pipeline.c3_placer import schema as S
from pipeline.c3_placer.episodes import episodes_for_policy

N_FOLDS = 5
# Spectrum-blind ablation: every spectral score, every spectrum-derived provenance feature (parent retrieval:
# modcos, matched peaks, routes, parent rank), the known rows' spectral rank, and the spectrum-derived query features.
# What remains: formula LLR / formula probability, prior, generator structure (hops), set composition, mass, adduct.
SPECTRAL_BLIND = ("glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "ranker_z", "sp_neural", "w13c1_h2",
                  "w13c1_h1_bce", "anacross_pot", "lib_sim", "parent_modcos", "parent_n_matched", "n_routes",
                  "min_parent_rank", "gen_h1_z", "gen_h2", "log_p_editor", "editor_beam_rank", "deriv_prerank_score",
                  "known_rank", "promoted_row") + S.SPECTRAL_QUERY_FEATURES
ANCHOR_DATASETS = ("enveda_natural_products", "timsbench_plant_standards")


def cluster_fold(cluster_id: str, n: int = N_FOLDS) -> int:
    return int(hashlib.sha256(f"c3_placer:{cluster_id}".encode()).hexdigest(), 16) % n


def assign_folds(queries: pd.DataFrame, n: int = N_FOLDS) -> pd.DataFrame:
    q = queries.copy()
    q["cv_fold"] = [cluster_fold(c, n) for c in q["cluster_id"].astype(str)]
    return q


def _subset(queries: pd.DataFrame, cands: pd.DataFrame, mask: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = queries.loc[mask].reset_index(drop=True)
    c = cands[cands["episode_id"].isin(set(q["episode_id"]))]
    return q, c


def fit_model(queries: pd.DataFrame, cands: pd.DataFrame, *, cfg: M.PlacerConfig | None = None, epochs: int = 30,
              batch: int = 64, lr: float = 1e-3, wd: float = 1e-2, seed: int = 0, val_frac: float = 0.15,
              patience: int = 8, warmup_frac: float = 0.05, min_lr_frac: float = 0.05, blind: Sequence[str] = (), w_rr: float = 1.0, w_admit: float = 0.5,
              device: str = "cpu", log: Callable[[str], None] = lambda *_: None) -> tuple[M.C3Placer, dict[str, Any]]:
    """Fit one model; early stopping on a cluster-disjoint validation slice of the given (training) episodes."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    clusters = sorted(set(queries["cluster_id"].astype(str)))
    rng.shuffle(clusters)
    nval = max(1, int(round(val_frac * len(clusters)))) if len(clusters) > 4 else 0
    vset = set(clusters[:nval])
    vmask = queries["cluster_id"].astype(str).isin(vset).to_numpy()
    tq, tc = _subset(queries, cands, ~vmask)
    vq, vc = _subset(queries, cands, vmask)
    model = M.C3Placer(cfg)
    FE.fit_scalers(model, tq, tc)
    init = M.module_params(model)
    model.to(device)
    # Embeddings and the monotone skip get no weight decay (decay would pull rare rows to 0 between their updates).
    no_wd = {id(p) for n_, p in model.named_parameters() if n_.endswith("_emb.weight") or n_ in ("mono_raw", "pool_token")}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in no_wd], "weight_decay": wd},
        {"params": [p for p in model.parameters() if id(p) in no_wd], "weight_decay": 0.0}], lr=lr)
    steps_per_epoch = max(1, math.ceil(max(len(queries) - int(vmask.sum()), 1) / batch))
    total = max(1, int(epochs) * steps_per_epoch)
    warm = max(1, int(warmup_frac * total))

    def lr_at(step: int) -> float:  # linear warmup, then cosine decay to min_lr_frac
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm))
        return min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    pos = float(tq["truth_in_novel"].astype(bool).mean()) if len(tq) else 0.5
    pos_weight = float(np.clip((1 - pos) / max(pos, 1e-3), 1.0, 20.0))
    tb = FE.collate(tq, tc, blind=blind, device=device)
    vb = FE.collate(vq, vc, blind=blind, device=device) if len(vq) else None
    n = len(tq)
    best, best_state, bad, hist = math.inf, None, 0, []
    t0 = time.time()
    for ep in range(int(epochs)):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            idx = torch.as_tensor(perm[s:s + batch], device=tb["cand_x"].device)
            bb = {k: (v.index_select(0, idx) if torch.is_tensor(v) else v) for k, v in tb.items()}
            out = model(bb)
            ls = M.total_loss(out, bb, w_rr=w_rr, w_admit=w_admit, pos_weight=pos_weight)
            opt.zero_grad()
            ls["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(ls["loss"].detach()) * len(idx)
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), "lr": float(sched.get_last_lr()[0])}
        if vb is not None:
            model.eval()
            with torch.no_grad():
                vo = model(vb)
                vl = M.total_loss(vo, vb, w_rr=w_rr, w_admit=w_admit, pos_weight=pos_weight)
            rec["val_loss"] = float(vl["loss"])
            if rec["val_loss"] < best - 1e-4:
                best, best_state, bad = rec["val_loss"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
        hist.append(rec)
        log(f"    epoch {ep}: " + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"))
        if vb is not None and bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu").eval()
    info = {"history": hist, "best_val_loss": best if math.isfinite(best) else None, "n_train": int(len(tq)),
            "n_val": int(len(vq)), "pos_weight": pos_weight, "seconds": round(time.time() - t0, 1),
            "blind": list(blind), "init_params": init}
    return model, info


@torch.no_grad()
def predict(model: M.C3Placer, queries: pd.DataFrame, cands: pd.DataFrame, *, blind: Sequence[str] = (),
            batch: int = 256) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """(episode_id -> probabilities over the episode's candidates in slot order, episode_id -> P(answer generated))."""
    model.eval()
    probs: dict[str, np.ndarray] = {}
    adm: dict[str, float] = {}
    for s in range(0, len(queries), batch):
        q = queries.iloc[s:s + batch]
        c = cands[cands["episode_id"].isin(set(q["episode_id"]))]
        b = FE.collate(q, c, blind=blind)
        out = model(b)
        p = torch.softmax(out["logits"], -1)[:, 1:].numpy()
        a = torch.sigmoid(out["admit"]).numpy()
        for i, e in enumerate(b["episode_id"]):
            n = len(b["keys"][i])
            probs[e] = p[i, :n].astype(np.float64)
            adm[e] = float(a[i])
    return probs, adm


ADMIT_GATES = (0.0, 0.3, 0.5, 0.7)
POLICY_GRIDS = ("v1", "v2")
# Selection rules: name -> (placement mode, inner H_top1 cap, Cond-A guard on each anchor dataset). `rank13_safe`
# places like `rank13_cal` but is chosen under a tighter inner cap and with no mean loss on Enveda natural products'
# and TIMS Bench plant standards' Cond A (A_noref) separately (coordinator #262).
SELECTIONS: dict[str, tuple[str, float, bool]] = {
    "rank4plus": ("rank4plus", 0.0, False), "rank23_strict": ("rank23_strict", 0.0, False),
    "rank13_cal": ("rank13_cal", 0.002, False), "rank13_safe": ("rank13_cal", 0.001, True)}
SELECT_MODES: tuple[str, ...] = tuple(SELECTIONS)
NO_SLOT1 = 2.0  # theta1 > 1: slot 1 is never written, so a rank13_cal policy places exactly as rank23_strict


def policy_grid(mode: str, version: str = "v2") -> list[P.Policy]:
    """Bars swept per mode, including the admission head's gate (`admit_gate` on P(answer is generated)).

    v1 (Phase 0 to Phase 2 readings): rank13_cal swept theta (0.35, 0.5), theta1 (0.6, 0.75, 0.9) only, so it had no
    policy that keeps slot 1 closed; when every slot-1 policy broke the inner H_top1 cap it fell back to `noop`.
    v2 (#262): rank13_cal also holds, for every rank23_strict policy, its twin with theta1 = 2.0 (slot 1 closed),
    so rank13_cal can never do worse than rank23_strict on the episodes it is chosen on."""
    if version not in POLICY_GRIDS:
        raise ValueError(f"unknown policy grid {version!r}")
    if mode == "rank4plus":
        return [P.Policy(mode, theta=t, kmax_top=k, admit_gate=a)
                for t, k, a in itertools.product((0.2, 0.35, 0.5, 0.65), (1, 2), ADMIT_GATES)]
    if mode == "rank23_strict":
        return [P.Policy(mode, theta=t, gamma=g, kmax_top=k, admit_gate=a)
                for t, g, k, a in itertools.product((0.2, 0.35, 0.5, 0.65), (0.75, 1.0, 1.5, 2.5), (1, 2), ADMIT_GATES)]
    if mode != "rank13_cal":
        raise ValueError(f"unknown placement mode {mode!r}")
    if version == "v1":
        return [P.Policy(mode, theta=t, gamma=g, theta1=t1, gamma1=g1, kmax_top=k, admit_gate=a)
                for t, g, t1, g1, k, a in itertools.product((0.35, 0.5), (1.0, 1.5, 2.5), (0.6, 0.75, 0.9),
                                                            (1.5, 3.0, 6.0), (1, 2), ADMIT_GATES)]
    open1 = [P.Policy(mode, theta=t, gamma=g, theta1=t1, gamma1=g1, kmax_top=k, admit_gate=a)
             for t, g, t1, g1, k, a in itertools.product((0.2, 0.35, 0.5), (0.75, 1.0, 1.5, 2.5),
                                                         (0.70, 0.75, 0.80, 0.85, 0.90, 0.95), (1.5, 3.0, 6.0, 12.0),
                                                         (1, 2), (0.0, 0.3, 0.5))]
    closed1 = [P.Policy(mode, theta=x.theta, gamma=x.gamma, theta1=NO_SLOT1, gamma1=2.0, kmax_top=x.kmax_top,
                        admit_gate=x.admit_gate) for x in policy_grid("rank23_strict", version)]
    return open1 + closed1


class _PolicyScorer:
    """Exact fast scoring of many policies on one episode set: the stratum-weighted expected-MRR difference, H_top1
    and the anchor guards of `placement.summarize` / `select_policy`. An episode whose best generated probability is
    below `theta`, or whose admission probability is below `admit_gate`, is left unchanged by the policy (difference
    0, no harm), so only the other episodes are re-placed. The weighted difference is the same linear function of the
    per-episode differences as in `summarize` (molecules present in every weighted condition)."""

    def __init__(self, episodes: list[dict[str, Any]], weights: Mapping[str, float]) -> None:
        self.eps = episodes
        n = len(episodes)
        self.maxp = np.array([max((float(e["probs"].get(k, 0.0)) for k in e["novel_keys"]), default=-1.0)
                              for e in episodes])
        self.padm = np.array([float(e.get("p_admit", 1.0)) for e in episodes])
        self.base = np.array([P.mrr(list(e["base"]), e["truth"]) for e in episodes])
        self.indb = np.array([bool(e["in_db"]) for e in episodes])
        conds = {e["condition"] for e in episodes}
        st2c = {st: c for c, st in S.COND_TO_STRATUM.items()}
        wc = {st2c[st]: float(w) for st, w in weights.items() if st in st2c and st2c[st] in conds}
        mols: dict[tuple[str, str], set[str]] = {}
        for e in episodes:
            if e["condition"] in wc:
                mols.setdefault((e["dataset"], e["molecule_id"]), set()).add(e["condition"])
        full = {m for m, cs in mols.items() if cs == set(wc)}
        ws = sum(wc.values()) or 1.0
        self.coef = np.array([wc[e["condition"]] / ws / max(len(full), 1)
                              if e["condition"] in wc and (e["dataset"], e["molecule_id"]) in full else 0.0
                              for e in episodes])
        self.has_weighted = bool(wc)
        self.anchor = {ds: np.array([e["dataset"] == ds for e in episodes]) for ds in ANCHOR_DATASETS}
        self.anchor_a = {ds: m & np.array([e["condition"] == "A_noref" for e in episodes])
                         for ds, m in self.anchor.items()}
        self.n = n

    def score(self, pol: P.Policy) -> tuple[float, float, np.ndarray]:
        d = np.zeros(self.n)
        h = np.zeros(self.n, dtype=bool)
        idx = np.nonzero((self.maxp >= pol.theta) & (self.padm >= pol.admit_gate))[0]
        if len(idx):
            rows = P.evaluate_episodes([self.eps[i] for i in idx], pol)
            d[idx] = [r["mrr_new"] - r["mrr_base"] for r in rows]
            h[idx] = [r["h_top1"] for r in rows]
        hrate = float(h[self.indb].mean()) if self.indb.any() else 0.0
        return float(self.coef @ d) if self.has_weighted else 0.0, hrate, d

    def anchors_ok(self, d: np.ndarray, cond_a: bool) -> bool:
        masks = [self.anchor] + ([self.anchor_a] if cond_a else [])
        return all(d[m].mean() >= -1e-12 for mm in masks for m in mm.values() if m.any())


def select_policy(episodes: list[dict[str, Any]], mode: str, *, weights: Mapping[str, float],
                  max_h_top1: float = 0.0, cond_a_guard: bool = False, grid: str = "v1"
                  ) -> tuple[P.Policy, dict[str, Any]]:
    """Best policy of `mode` on `episodes` by stratum-weighted expected MRR gain, subject to H_top1 <= max_h_top1
    and no mean regression on EITHER anchor dataset separately (Enveda natural products, TIMS Bench plant standards);
    with `cond_a_guard`, also no mean regression on each anchor dataset's Cond A (A_noref). Ties keep the earlier
    policy in grid order; `noop` (admits nothing) is the last resort."""
    sc = _PolicyScorer(episodes, weights)
    best: tuple[float, P.Policy, dict[str, Any]] | None = None
    noop = P.Policy(mode, theta=2.0)  # theta > 1: never admits
    n_ok = 0
    for pol in policy_grid(mode, grid) + [noop]:
        gain, hrate, d = sc.score(pol)
        if hrate > max_h_top1 + 1e-12 or not sc.anchors_ok(d, cond_a_guard):
            continue
        n_ok += 1
        if best is None or gain > best[0] + 1e-12:
            best = (gain, pol, {"weighted_gain": gain, "H_top1": hrate})
    assert best is not None
    best[2]["n_admissible"] = n_ok
    best[2]["is_noop"] = bool(best[1].theta > 1.0)
    return best[1], best[2]


def select(episodes: list[dict[str, Any]], name: str, *, weights: Mapping[str, float], grid: str = "v1",
           max_h_top1: Mapping[str, float] | None = None) -> tuple[P.Policy, dict[str, Any]]:
    """`select_policy` under the named selection rule of `SELECTIONS`."""
    mode, cap, guard = SELECTIONS[name]
    cap = (max_h_top1 or {}).get(name, cap)
    return select_policy(episodes, mode, weights=weights, max_h_top1=cap, cond_a_guard=guard, grid=grid)


def _fold_job(f: int, q: pd.DataFrame, cands: pd.DataFrame, *, weights: Mapping[str, float], modes: Sequence[str],
              inner: bool, fit_kw: Mapping[str, Any], blind: Sequence[str], max_h: Mapping[str, float],
              fixed_policies: Mapping[str, P.Policy] | None, grid: str, threads: int | None,
              log: Callable[[str], None]) -> dict[str, Any] | None:
    """One outer fold: inner OOF predictions on the training folds, policy selection on them, the outer model and
    its predictions on the held-out fold. Seeds depend on the fold only, so serial and parallel runs agree."""
    if threads:
        torch.set_num_threads(int(threads))
    tr = (q["cv_fold"] != f).to_numpy()
    tq, tc = _subset(q, cands, tr)
    eq, ec = _subset(q, cands, ~tr)
    if not len(eq):
        return None
    pols: dict[str, Any] = {}
    if fixed_policies:
        pols = {m: {"policy": fixed_policies[m].to_dict(), "inner": None} for m in modes}
    elif inner:
        ip: dict[str, np.ndarray] = {}
        ia: dict[str, float] = {}
        for g in sorted(set(tq["cv_fold"]) - {f}):
            gtr = (tq["cv_fold"] != g).to_numpy()
            gq, gc = _subset(tq, tc, gtr)
            hq, hc = _subset(tq, tc, ~gtr)
            mdl, _ = fit_model(gq, gc, seed=100 * f + g, blind=blind, **fit_kw)
            p, a = predict(mdl, hq, hc, blind=blind)
            ip.update(p)
            ia.update(a)
            log(f"  fold {f} inner {g}: {len(gq)} train / {len(hq)} held-out episodes")
        ieps = episodes_for_policy(tq, tc, ip, ia)
        for m in modes:
            pol, info = select(ieps, m, weights=weights, grid=grid, max_h_top1=max_h)
            pols[m] = {"policy": pol.to_dict(), "inner": info}
    mdl, info = fit_model(tq, tc, seed=1000 + f, blind=blind, **fit_kw)
    p, a = predict(mdl, eq, ec, blind=blind)
    return {"fold": f, "pols": pols, "probs": p, "admit": a, "model": mdl, "info": info, "n_train": len(tq),
            "n_test": len(eq)}


def _fold_job_star(kw: dict[str, Any]) -> dict[str, Any] | None:
    return _fold_job(log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True), **kw)


def nested_oof(queries: pd.DataFrame, cands: pd.DataFrame, *, weights: Mapping[str, float], modes: Sequence[str] = P.MODES,
               inner: bool = True, fit_kw: Mapping[str, Any] | None = None, blind: Sequence[str] = (),
               max_h_top1: Mapping[str, float] | None = None, log: Callable[[str], None] = print,
               fixed_policies: Mapping[str, P.Policy] | None = None, grid: str = "v1", workers: int = 1
               ) -> dict[str, Any]:
    """Outer OOF probabilities for every episode plus the per-fold chosen policies (see the module docstring).
    `modes` are selection names of `SELECTIONS`; `workers > 1` runs the outer folds in separate processes (one
    torch thread each)."""
    fit_kw = dict(fit_kw or {})
    max_h = {m: SELECTIONS[m][1] for m in SELECTIONS} | dict(max_h_top1 or {})
    q = assign_folds(queries)
    kw = dict(q=q, cands=cands, weights=dict(weights), modes=tuple(modes), inner=inner, fit_kw=fit_kw,
              blind=tuple(blind), max_h=max_h, fixed_policies=fixed_policies, grid=grid)
    if workers > 1:
        import concurrent.futures as cf
        import multiprocessing as mp

        with cf.ProcessPoolExecutor(max_workers=min(workers, N_FOLDS), mp_context=mp.get_context("spawn")) as ex:
            outs = list(ex.map(_fold_job_star, [dict(kw, f=f, threads=1) for f in range(N_FOLDS)]))
    else:
        outs = [_fold_job(f=f, threads=None, log=log, **kw) for f in range(N_FOLDS)]
    oof_p: dict[str, np.ndarray] = {}
    oof_a: dict[str, float] = {}
    chosen: dict[int, dict[str, Any]] = {}
    models: list[tuple[M.C3Placer, dict[str, Any]]] = []
    for o in outs:
        if o is None:
            continue
        oof_p.update(o["probs"])
        oof_a.update(o["admit"])
        chosen[o["fold"]] = o["pols"]
        models.append((o["model"], o["info"]))
        log(f"fold {o['fold']}: trained on {o['n_train']} episodes, predicted {o['n_test']}; policies "
            + "; ".join(f"{m}={v['policy']}" for m, v in o["pols"].items()))
    return {"oof_probs": oof_p, "oof_admit": oof_a, "chosen": chosen, "queries": q, "models": models, "grid": grid}


def apply_chosen(res: Mapping[str, Any], cands: pd.DataFrame, mode: str) -> list[dict[str, Any]]:
    """Per-episode readings with each outer fold's own chosen policy of `mode`."""
    q = res["queries"]
    rows: list[dict[str, Any]] = []
    for f, pols in res["chosen"].items():
        if mode not in pols:
            continue
        pol = P.Policy(**pols[mode]["policy"])
        fq = q[q["cv_fold"] == f]
        eps = episodes_for_policy(fq, cands[cands["episode_id"].isin(set(fq["episode_id"]))], res["oof_probs"],
                                  res["oof_admit"])
        rows += P.evaluate_episodes(eps, pol)
    return rows
