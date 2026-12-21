"""Shared pieces of the class-3 scripts (rankers/class3/): the candidate tables, the molecule folds, the edit prior, the
scored lists and the channel's choice from a table, and the answer's position after an insertion."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from predict.class3.channel import COL, FEATURES, combo_label, ordered, select  # noqa: E402
from predict.class3.generate import Candidate  # noqa: E402

BUILD = ROOT / "build" / "rankers" / "class3"
RESULTS = ROOT / "results" / "rankers" / "class3"
FOLDS, SEED = 5, 0
PRIOR_ALPHA = 20.0  # the edit prior's smoothing: (answers + ALPHA p0) / (candidates + ALPHA)


def table(tier: int, mask: str) -> pd.DataFrame:
    return pd.read_parquet(BUILD / f"cands_t{tier}_{mask}.parquet")


def folds_of(ids, k: int = FOLDS, seed: int = SEED) -> dict:
    """molecule id -> fold (0..k-1): the sorted ids in one seeded permutation, dealt round robin."""
    u = sorted(set(map(str, ids)))
    perm = np.random.default_rng(seed).permutation(len(u))
    return {u[j]: i % k for i, j in enumerate(perm)}


def prior_table(df: pd.DataFrame, alpha: float = PRIOR_ALPHA) -> tuple[dict, float]:
    """(edit-combination label -> smoothed answer rate among the candidates it makes, the overall rate p0)."""
    p0 = float(df["is_answer"].mean()) if len(df) else 0.0
    n, h = {}, {}
    for combos, y in zip(df["combos"], df["is_answer"]):
        for c in json.loads(combos):
            n[c] = n.get(c, 0) + 1
            h[c] = h.get(c, 0) + int(y)
    return {c: (h[c] + alpha * p0) / (n[c] + alpha) for c in sorted(n)}, p0


def prior_column(df: pd.DataFrame, prior: dict, default: float) -> np.ndarray:
    """The edit_prior feature of a table's rows (predict.class3.channel.edit_prior's arithmetic, on the stored labels)."""
    return np.array([max((prior.get(c, default) for c in json.loads(cs)), default=default) for cs in df["combos"]], np.float64)


def candidates_of(df: pd.DataFrame) -> list[Candidate]:
    return [Candidate(s, float(m), provenance=[tuple(p[:2]) + (tuple(p[2]),) + tuple(p[3:]) for p in json.loads(pv)])
            for s, m, pv in zip(df["smiles"], df["mass"], df["provenance"])]


def scored_lists(df: pd.DataFrame, p: np.ndarray) -> dict:
    """{molecule_id: [(Candidate, P)] best first} of a table and its rows' P (predict.class3.channel.ordered)."""
    out = {}
    df = df.assign(_p=p)
    for mid, g in df.groupby("molecule_id", sort=False):
        out[mid] = ordered(candidates_of(g), g["_p"].to_numpy())
    return out


def pool_keys(tier) -> dict:
    """{pool key: its rows' exact masses} of the pool rows within 1 ppm of a table's candidates' masses (tier 1, 2 or
    "casmi"; predict.class3.generate.pool_rows_near, the served path's own reader), cached in pool_rows_<tier>.json."""
    from predict.class3.generate import pool_rows_near
    path = BUILD / f"pool_rows_{tier if tier == 'casmi' else f't{tier}'}.json"
    if not path.exists():
        name = "cands_casmi_served" if tier == "casmi" else f"cands_t{tier}_class3"
        masses = set()
        for stem in ([name] if tier == "casmi" else [name, f"cands_t{tier}_class1"]):
            masses |= set(np.round(pd.read_parquet(BUILD / f"{stem}.parquet", columns=["mass"])["mass"].to_numpy(), 6))
        path.write_text(json.dumps(pool_rows_near(ROOT / "build" / "pool" / "pool.parquet", sorted(masses))) + "\n")
    return json.loads(path.read_text())


def hits(tier: int, condition: str) -> dict:
    """molecule id -> its library hits' best mean cosine (rankers/class3/dump.py)."""
    d = pd.read_parquet(BUILD / f"hits_t{tier}_{condition}.parquet")
    return dict(zip(d["molecule_id"].astype(str), d["best_mean"].astype(float)))


def chosen(scored: dict, rule: dict, pool, forbidden, best_mean: dict, cutoff: float) -> dict:
    """{molecule_id: the chosen candidates} under a rule {"slots", "threshold", "gate_library"}: the channel's own select,
    and its library gate (best mean cosine >= cutoff: nothing chosen)."""
    out = {}
    for mid, s in scored.items():
        if rule.get("gate_library", True) and best_mean.get(mid, 0.0) >= cutoff:
            out[mid] = []
            continue
        out[mid] = select(s, float(rule["threshold"]), len(rule["slots"]), pool, forbidden)
    return out


def shifted(position: int, n_inserted: int, slots, limit: int = 25) -> int:
    """The base list's answer at `position` (1-based; 0 = not in the list) after `n_inserted` channel candidates at the
    first n_inserted `slots` (predict.merge.channel_insert's arithmetic; 0 when pushed beyond `limit`)."""
    if position <= 0:
        return 0
    from predict.merge import channel_insert
    base = list(range(1, max(position, limit) + 1))
    out = channel_insert(base, [-i - 1 for i in range(n_inserted)], slots, limit=limit)
    return out.index(position) + 1 if position in out else 0


__all__ = ["COL", "FEATURES", "combo_label"]
