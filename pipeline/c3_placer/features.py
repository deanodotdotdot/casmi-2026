"""Episode tables -> padded tensors for the placer.

An episode is one row of the query table plus its candidate rows (both pandas frames keyed by `episode_id`). The
derived features are computed here, label-free and per episode:
  * `z_<score>`: z-score of the raw score over the episode's candidates that have it (known and generated alike);
  * `delta_<score>`: the candidate's score minus the known rank-1 row's score (masked when either is missing).
Labels (`is_truth`) are only read into `target` / `truth_novel`, never into a feature.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from pipeline.c3_placer import schema as S

RAW_CAND = S.SCORE_FEATURES + S.PROVENANCE_FEATURES + S.PLUGIN_FEATURES + S.KNOWN_FEATURES
Z_FEATURES = S.SCORE_FEATURES[:-2]
N_NOVEL_IDX = S.QUERY_FEATURES.index("n_novel")


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), np.nan, np.float64)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(np.float64)


def episode_arrays(cands: pd.DataFrame, *, blind: Sequence[str] = ()) -> tuple[np.ndarray, np.ndarray]:
    """(x, m) [n, len(CAND_FEATURES)] for one episode's candidate rows (rows in set order).

    `blind`: raw score names forced missing (ablations: e.g. every spectral score for the spectrum-blind check)."""
    n = len(cands)
    F = len(S.CAND_FEATURES)
    x = np.zeros((n, F), np.float32)
    m = np.zeros((n, F), np.float32)
    raw = {f: _col(cands, f) for f in RAW_CAND}
    for f in blind:
        raw[f] = np.full(n, np.nan)
    idx = {f: i for i, f in enumerate(S.CAND_FEATURES)}
    for f in RAW_CAND:
        v = raw[f]
        ok = np.isfinite(v)
        x[ok, idx[f]] = v[ok]
        m[ok, idx[f]] = 1.0
    for f in Z_FEATURES:
        v = raw[f]
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            mu, sd = float(v[ok].mean()), float(v[ok].std())
            if sd > 1e-9:
                x[ok, idx[f"z_{f}"]] = ((v[ok] - mu) / sd).astype(np.float32)
                m[ok, idx[f"z_{f}"]] = 1.0
    kr = _col(cands, "known_rank")
    top = np.flatnonzero(kr == 1)
    if len(top):
        t = int(top[0])
        for f in S.DELTA_FEATURES:
            v = raw[f]
            if np.isfinite(v[t]):
                ok = np.isfinite(v)
                x[ok, idx[f"delta_{f}"]] = (v[ok] - v[t]).astype(np.float32)
                m[ok, idx[f"delta_{f}"]] = 1.0
    return x, m


def query_arrays(q: pd.Series, *, blind: Sequence[str] = ()) -> tuple[np.ndarray, np.ndarray]:
    """(x, m) of the query features; names in `blind` are forced missing."""
    return S.feature_vector({k: (None if k in blind else q.get(k)) for k in S.QUERY_FEATURES}, S.QUERY_FEATURES)


def collate(queries: pd.DataFrame, cands: pd.DataFrame, *, max_set: int | None = None,
            blind: Sequence[str] = (), device: str | torch.device = "cpu") -> dict[str, Any]:
    """Padded batch of the episodes in `queries` (in its row order). Candidate rows must carry `episode_id`,
    `slot` (set order), `source`, `is_novel` and, for training, `is_truth`."""
    by = {k: g.sort_values("slot") for k, g in cands.groupby("episode_id", sort=False)}
    eps = queries["episode_id"].tolist()
    L = max([len(by[e]) if e in by else 1 for e in eps] + [1])
    if max_set:
        L = min(L, int(max_set))
    B = len(eps)
    F, Q = len(S.CAND_FEATURES), len(S.QUERY_FEATURES)
    cx = np.zeros((B, L, F), np.float32)
    cm = np.zeros((B, L, F), np.float32)
    src = np.zeros((B, L), np.int64)
    valid = np.zeros((B, L), bool)
    novel = np.zeros((B, L), bool)
    qx = np.zeros((B, Q), np.float32)
    qm = np.zeros((B, Q), np.float32)
    add = np.zeros(B, np.int64)
    inst = np.zeros(B, np.int64)
    ce = np.zeros(B, np.int64)
    target = np.zeros(B, np.int64)
    tnov = np.zeros(B, np.float32)
    keys: list[list[str]] = []
    for i, (e, q) in enumerate(zip(eps, queries.itertuples(index=False))):
        qs = pd.Series(q._asdict())
        qx[i], qm[i] = query_arrays(qs, blind=blind)
        add[i] = S.adduct_index(qs.get("adduct"))
        inst[i] = S.instrument_index(qs.get("instrument"))
        ce[i] = int(qs.get("ce_bucket", 0) or 0)
        g = by.get(e)
        if g is None or not len(g):
            keys.append([])
            continue
        # n_novel from the rows actually present (after any source filter), never from the build-time count: a
        # dropped source (e.g. two-hop, Class 3 only) must not survive as a count difference (audit #157, 3a).
        if "n_novel" not in blind:
            qx[i, N_NOVEL_IDX] = float(np.log1p(int(g["is_novel"].astype(bool).sum())))
            qm[i, N_NOVEL_IDX] = 1.0
        g = g.iloc[:L]
        n = len(g)
        x, m = episode_arrays(g, blind=blind)
        cx[i, :n], cm[i, :n] = x, m
        src[i, :n] = [S.SOURCES.index(s) if s in S.SOURCES else S.SOURCES.index("other") for s in g["source"]]
        valid[i, :n] = True
        novel[i, :n] = g["is_novel"].astype(bool).to_numpy()
        keys.append(g["key"].astype(str).tolist())
        if "is_truth" in g.columns:
            tr = np.flatnonzero(g["is_truth"].astype(bool).to_numpy())
            if len(tr):
                target[i] = int(tr[0]) + 1
                tnov[i] = float(novel[i, tr[0]])
    t = lambda a, dt=None: torch.as_tensor(a, device=device) if dt is None else torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    return {"cand_x": t(cx), "cand_m": t(cm), "cand_src": t(src), "cand_valid": t(valid), "cand_novel": t(novel),
            "query_x": t(qx), "query_m": t(qm), "adduct": t(add), "instrument": t(inst), "ce": t(ce),
            "target": t(target), "truth_novel": t(tnov), "keys": keys, "episode_id": eps}


def fit_scalers(model, queries: pd.DataFrame, cands: pd.DataFrame) -> None:
    """Fit the model's fixed feature scalers (median / robust scale over observed entries) on TRAINING episodes."""
    b = collate(queries, cands)
    for scaler, x, m in ((model.cand_scaler, b["cand_x"].reshape(-1, b["cand_x"].shape[-1]),
                          b["cand_m"].reshape(-1, b["cand_m"].shape[-1])),
                         (model.query_scaler, b["query_x"], b["query_m"])):
        c = torch.zeros(x.shape[-1])
        s = torch.ones(x.shape[-1])
        for j in range(x.shape[-1]):
            v = x[m[:, j] > 0, j]
            if v.numel() >= 2:
                med = v.median()
                q75, q25 = torch.quantile(v, 0.75), torch.quantile(v, 0.25)
                iqr = float(q75 - q25)
                sd = float(v.std())
                c[j] = med
                s[j] = max(iqr / 1.349 if iqr > 1e-6 else sd, 1e-3)
        scaler.center.copy_(c)
        scaler.scale.copy_(s)
