"""Placement policies and exact readings for the isolated Class 3 placer.

The placer never reorders in-database rows among themselves and never feeds the one-hop specialist (graveyard #117).
It acts on the current pipeline's final list `base` (top 25, which may already hold one-hop rows the live specialist
admitted) and may move generated candidates into slots 1..3 (or slot 4 in the control). Every other row keeps its
relative order; displaced rows shift down by one.

Policies (one `Policy` each, swept by `sweep`):
  (a) `rank4plus`      control: an admitted generated row goes to slot 4 (never above). Shows the MRR Rank 4+ throws
                       away (1/4 at best).
  (b) `rank23_strict`  slots 2..3 only. Slot 1 is never touched, so the in-database rank-1 harm H_top1 is exactly 0
                       by construction (checked by `assert_rank1_locked`).
  (c) `rank13_cal`     slots 1..3, with a stricter calibrated bar for slot 1.
No policy ever displaces a library-promoted row.

A generated row `n` is admitted when its probability p_n clears `theta`. It takes slot r when p_n >= gamma_r x p of
the row currently at slot r (that row's probability from the same joint distribution; a row outside the scored set
has probability 0). At most `kmax_top` generated rows enter slots 1..3 per query.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

CUT = 25
MODES = ("rank4plus", "rank23_strict", "rank13_cal")


@dataclass(frozen=True)
class Policy:
    mode: str
    theta: float = 0.5          # admission bar on p_n
    gamma: float = 1.0          # slot 2..3 bar: p_n >= gamma * p(row at slot)
    gamma1: float = 2.0         # slot 1 bar (rank13_cal only)
    theta1: float = 0.6         # slot 1 absolute bar (rank13_cal only)
    kmax_top: int = 2
    admit_gate: float = 0.0     # optional bar on the admission head P(answer is generated)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown placement mode {self.mode!r}")
        if self.theta < 0 or self.gamma < 0 or self.gamma1 < 0 or self.theta1 < 0 or self.kmax_top < 0:
            raise ValueError("placement bars must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def place(base: Sequence[str], probs: Mapping[str, float], novel_keys: Iterable[str], policy: Policy, *,
          promoted_keys: Iterable[str] = (), p_admit: float = 1.0, cut: int = CUT) -> list[str]:
    """Final top-`cut` list after the policy. `probs`: key -> joint probability for every scored set member.

    Invariants (audit #157, blocker 5):
      * a library-promoted row (`promoted_keys`) keeps its exact slot: every insertion goes strictly below the
        lowest promoted row of the list, so no promoted row is ever shifted;
      * generated rows are admitted best-first and each later one goes strictly below the previous one, so a bar
        `gamma < 1` can never put a lower-probability generated row above a higher-probability one;
      * `rank4plus` never writes slots 1..3; `rank23_strict` never writes slot 1."""
    out = [str(k) for k in base][:cut]
    promoted = {str(k) for k in promoted_keys}
    if p_admit < policy.admit_gate:
        return out
    nov = sorted({str(k) for k in novel_keys}, key=lambda k: (-float(probs.get(k, 0.0)), k))
    cands = [k for k in nov if float(probs.get(k, 0.0)) >= policy.theta]
    if not cands:
        return out
    last_prom = max((i for i, k in enumerate(out) if k in promoted), default=-1)
    first_slot = {"rank4plus": 3, "rank23_strict": 1, "rank13_cal": 0}[policy.mode]
    min_slot = max(first_slot, last_prom + 1)
    placed = 0
    for k in cands:
        if placed >= policy.kmax_top or min_slot >= cut:
            break
        pk = float(probs.get(k, 0.0))
        cur = out.index(k) if k in out else None
        if cur is not None and cur < min_slot:
            continue  # already above every slot this policy may write: leave it
        slots = [min_slot] if policy.mode == "rank4plus" else range(min_slot, 3)
        for r in slots:
            if cur is not None and cur <= r:
                min_slot = max(min_slot, cur + 1)  # a later (lower-probability) row must stay below this one
                break  # already at or above this slot
            occupant = out[r] if r < len(out) else None
            p_occ = float(probs.get(occupant, 0.0)) if occupant is not None else 0.0
            if policy.mode != "rank4plus":
                if r == 0:
                    if pk < policy.theta1 or pk < policy.gamma1 * p_occ:
                        continue
                elif pk < policy.gamma * p_occ:
                    continue
            if cur is not None:
                out.pop(cur)
            out.insert(r, k)
            placed += 1
            min_slot = r + 1
            break
    return out[:cut]


def assert_rank1_locked(base: Sequence[str], final: Sequence[str]) -> None:
    if base and (not final or final[0] != base[0]):
        raise AssertionError("rank23_strict moved the rank-1 row")


def mrr(keys: Sequence[str], truth: Iterable[str], cut: int = CUT) -> float:
    t = set(truth)
    for i, k in enumerate(list(keys)[:cut], 1):
        if k in t:
            return 1.0 / i
    return 0.0


def rank_of(keys: Sequence[str], truth: Iterable[str], cut: int = CUT) -> int | None:
    t = set(truth)
    for i, k in enumerate(list(keys)[:cut], 1):
        if k in t:
            return i
    return None


def evaluate_episodes(episodes: Sequence[Mapping[str, Any]], policy: Policy) -> list[dict[str, Any]]:
    """Per-episode readings. Each episode: base (list), truth (set/list), probs (dict), novel_keys (list),
    promoted_keys (list), p_admit (float), condition, dataset, molecule_id, cluster_id, in_db (bool)."""
    rows = []
    for e in episodes:
        base = list(e["base"])
        fin = place(base, e["probs"], e["novel_keys"], policy, promoted_keys=e.get("promoted_keys", ()),
                    p_admit=float(e.get("p_admit", 1.0)))
        if policy.mode == "rank23_strict":
            assert_rank1_locked(base, fin)
        rb, rf = rank_of(base, e["truth"]), rank_of(fin, e["truth"])
        rows.append({
            "episode_id": e.get("episode_id"), "condition": e["condition"], "dataset": e["dataset"],
            "molecule_id": e["molecule_id"], "cluster_id": e["cluster_id"], "in_db": bool(e["in_db"]),
            "mrr_base": mrr(base, e["truth"]), "mrr_new": mrr(fin, e["truth"]),
            "rank_base": rb, "rank_new": rf,
            "h_top1": bool(e["in_db"] and rb == 1 and rf != 1),
            "rank1_gain": bool(rb != 1 and rf == 1),
            "n_moved": int(sum(1 for a, b in zip(base, fin) if a != b)),
        })
    return rows


def paired_cluster_bootstrap(diff: np.ndarray, clusters: Sequence[str], *, n_boot: int = 2000, seed: int = 20261207
                             ) -> tuple[float, float, float]:
    """Mean paired difference with a 95% cluster bootstrap interval (resampling clusters)."""
    diff = np.asarray(diff, np.float64)
    if len(diff) == 0:
        return 0.0, 0.0, 0.0
    if n_boot <= 0:
        return float(diff.mean()), float("nan"), float("nan")
    cl = np.asarray([str(c) for c in clusters])
    uniq, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1.0)
    return float(diff.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def summarize(rows: Sequence[Mapping[str, Any]], *, weights: Mapping[str, float] | None = None,
              cond_to_stratum: Mapping[str, str] | None = None, n_boot: int = 2000) -> dict[str, Any]:
    """Per-condition means, paired differences with cluster CIs, H_top1, and the stratum-weighted expectation."""
    out: dict[str, Any] = {"by_condition": {}}
    conds = sorted({r["condition"] for r in rows})
    for c in conds:
        rr = [r for r in rows if r["condition"] == c]
        d = np.array([r["mrr_new"] - r["mrr_base"] for r in rr])
        m, lo, hi = paired_cluster_bootstrap(d, [r["cluster_id"] for r in rr], n_boot=n_boot)
        out["by_condition"][c] = {
            "n": len(rr), "mrr_base": float(np.mean([r["mrr_base"] for r in rr])),
            "mrr_new": float(np.mean([r["mrr_new"] for r in rr])), "diff": m, "ci95": [lo, hi],
            "n_improved": int((d > 0).sum()), "n_harmed": int((d < 0).sum()),
            "h_top1_count": int(sum(r["h_top1"] for r in rr)),
            "h_top1": float(np.mean([r["h_top1"] for r in rr])) if rr else 0.0,
            "rank1_gain_count": int(sum(r["rank1_gain"] for r in rr)),
        }
    indb = [r for r in rows if r["in_db"]]
    out["H_top1"] = float(np.mean([r["h_top1"] for r in indb])) if indb else 0.0
    out["H_top1_count"] = int(sum(r["h_top1"] for r in indb))
    if weights and cond_to_stratum:
        # Expected board MRR: sum over strata of weight x mean MRR of the condition replaying it, over the
        # molecules present in every weighted condition (paired by molecule; cluster bootstrap on the molecule sum).
        st2c = {s: c for c, s in cond_to_stratum.items()}
        wc = {st2c[s]: float(w) for s, w in weights.items() if s in st2c and st2c[s] in conds}
        if wc:
            per_mol: dict[tuple[str, str], dict[str, tuple[float, float, str]]] = {}
            for r in rows:
                if r["condition"] in wc:
                    per_mol.setdefault((r["dataset"], r["molecule_id"]), {})[r["condition"]] = (
                        r["mrr_base"], r["mrr_new"], r["cluster_id"])
            full = {k: v for k, v in per_mol.items() if set(v) == set(wc)}
            ws = sum(wc.values())
            b = np.array([sum(wc[c] * v[c][0] for c in wc) / ws for v in full.values()])
            n = np.array([sum(wc[c] * v[c][1] for c in wc) / ws for v in full.values()])
            cl = [next(iter(v.values()))[2] for v in full.values()]
            m, lo, hi = paired_cluster_bootstrap(n - b, cl, n_boot=n_boot)
            out["weighted"] = {"n_molecules": len(full), "base": float(b.mean()) if len(b) else 0.0,
                               "new": float(n.mean()) if len(n) else 0.0, "diff": m, "ci95": [lo, hi],
                               "weights": wc}
    return out
