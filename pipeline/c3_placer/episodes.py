"""Assemble placer episodes from a `replay.replay_molecule` output plus isolated generator pools.

Candidate set of one episode (in this order; `slot` is the position):
  1. the top-`N_KNOWN` in-database rows in base order (`known_rank` 1..N, the condition's deletions applied);
  2. every generated row of the base list (rows the live one-hop specialist already admitted), then the best
     remaining one-hop rows, up to `m_reach`: by live specialist probability (`reach_order="specialist"`, Phase 1)
     or by the raw spectral sum `sp_neural` (`reach_order="sp_neural"`, Phase 2: the specialist was fitted
     in-sample on folds 0-4, so ordering by it selects answers optimistically);
  3. rows of other isolated generators (two-hop beam, editor, derivative, de novo), best first by their own score,
     up to `m_other` per source, deduplicated by key against everything above and against known index keys.

All scores are like-for-like: the same column name carries the same scorer and the same scale for known and generated
rows (graveyard #122). W13-C1 values come from one cache family (T07 flags) for every row; a row without a value is
masked, never imputed from another scale.

`check_source_symmetry` drops every generated source that is not present in BOTH an in-database condition and a
Class 3 condition: a source seen only where the answer was deleted would teach "this source is the answer".
"""
from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.c3_placer import schema as S

KNOWN_COLS = {"glacier_v2": "glacier_v2", "flare_v1": "flare_v1", "flare_v2": "flare_v2", "iceberg_bf": "iceberg_bf",
              "ranker_z": "cos_ens4", "formula_llr": "formula_llr", "prior": "prior"}
REACH_COLS = ("glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "sp_neural")
REACH_ORDERS = ("specialist", "sp_neural")


def blind_top3(df: pd.DataFrame) -> list[tuple[int, float]]:
    """Top-3 formulas of a condition's surviving known rows by formula LLR (label-free; the same rule as the Big 1B-SYM
    two-hop pools, `sym_pools.blind_top3`). A generator's rows are kept only on these formulas, so the formula sets
    of an in-database condition and a Class 3 condition are built the same way."""
    if df is None or df.empty:
        return []
    fg = df.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False, kind="stable")
    return [(int(k), float(v)) for k, v in fg.iloc[:3].items()]


def _f(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def build_episode(rep: Mapping[str, Any], *, condition: str, episode_id: str, cluster_id: str, fold: str,
                  raw_sp: Mapping[str, float], w13c1: Mapping[str, tuple[float, float]],
                  w13c1_novel: Mapping[str, tuple[float, float]] | None = None,
                  anacross: Mapping[str, float] | None = None,
                  other_pools: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
                  query_meta: Mapping[str, Any] | None = None, m_reach: int = 12, m_other: int = 12,
                  n_known: int = S.N_KNOWN, reach_order: str = "specialist") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(query row, candidate rows) of one episode. `raw_sp`: key -> combiner spectral sum WITHOUT the W13-C1 blend
    (the scale of a generated row's `sp_neural`). `w13c1`: key -> (h2, h1_bce), T07 family, of the KNOWN rows only.
    `w13c1_novel`: key -> (h2, h1_bce) of generated rows, from the generated-row scoring of the same checkpoint and
    flags. The two maps are never mixed: the known-candidate cache also holds the deleted answer's score, so reading
    it for a generated row would mark the answer by its mask bit. `anacross`: key -> potential of this episode's
    context (optional). `other_pools`: source -> generated rows."""
    w13c1_novel = w13c1_novel or {}
    if reach_order not in REACH_ORDERS:
        raise ValueError(f"unknown reach_order {reach_order!r}; expected one of {REACH_ORDERS}")
    if condition not in S.CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    df = rep["df"]
    truth = set(rep["truth_keys"])
    base = list(rep["base"])
    anacross = anacross or {}
    qm = dict(query_meta or {})
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    known_rows = list(rep.get("known_rows") or [])
    if not known_rows and len(df):
        perm = rep["perm"]
        known_rows = [{"key": str(df["key"].iat[int(i)]), "rank": r, "row": int(i), "promoted": bool(rep["prom"][int(i)]),
                       "sp_plus_f": float(df["sp_plus_f"].iat[int(i)]), "formula_key": int(df["formula_key"].iat[int(i)])}
                      for r, i in enumerate(perm[:25], 1)]
    fk_llr: dict[int, float] = {}
    if len(df):
        for fk, llr in zip(df["formula_key"].to_numpy(np.uint64), df["formula_llr"].to_numpy(np.float64)):
            fk_llr.setdefault(int(fk), float(llr))
    lib = rep.get("lib")
    for kr in known_rows[:n_known]:
        i = int(kr["row"])
        k = str(kr["key"])
        r = {"key": k, "smiles": str(df["smiles"].iat[i]), "formula_key": int(df["formula_key"].iat[i]),
             "source": "known", "is_novel": False, "known_rank": int(kr["rank"]), "promoted_row": float(kr["promoted"])}
        for dst, src in KNOWN_COLS.items():
            r[dst] = _f(df[src].iat[i]) if src in df.columns else float("nan")
        r["sp_neural"] = _f(raw_sp.get(k))
        h = w13c1.get(k)
        r["w13c1_h2"], r["w13c1_h1_bce"] = (_f(h[0]), _f(h[1])) if h else (float("nan"), float("nan"))
        r["anacross_pot"] = _f(anacross.get(k))
        r["lib_sim"] = _f(lib[i]) if lib is not None and len(lib) > i else float("nan")
        rows.append(r)
        seen.add(k)
    known_index_keys = set(df["key"].astype(str)) if len(df) else set()
    # One-hop rows: those in the base list first (the live ranking holds them), then by `reach_order`.
    novels = list(rep.get("novels") or [])
    in_base = {k: i for i, k in enumerate(base)}
    if reach_order == "specialist":
        probs = np.asarray(rep.get("probs", np.zeros(0)), np.float64)
        score = [float(probs[j]) if j < len(probs) else 0.0 for j in range(len(novels))]
    else:
        probs = np.zeros(0)
        score = [_f(g.get("sp_neural")) for g in novels]
        score = [x if math.isfinite(x) else -np.inf for x in score]
    order = sorted(range(len(novels)), key=lambda j: (0 if str(novels[j]["key"]) in in_base else 1,
                                                      in_base.get(str(novels[j]["key"]), 99),
                                                      -score[j], str(novels[j]["key"])))
    n_reach = 0
    for j in order:
        g = novels[j]
        k = str(g["key"])
        if k in seen or k in known_index_keys:
            continue
        if n_reach >= m_reach and k not in in_base:
            continue
        fk = int(g.get("formula_key", 0) or 0)
        r = {"key": k, "smiles": str(g.get("smiles", "")), "formula_key": fk, "source": "reach1hop", "is_novel": True,
             "ranker_z": _f(g.get("ranker_z")), "formula_llr": fk_llr.get(fk, float("nan")),
             "parent_modcos": _f(g.get("parent_modcos")), "parent_n_matched": _f(g.get("parent_n_matched")),
             "n_routes": _f(g.get("n_routes")), "min_parent_rank": _f(g.get("min_seed_rank")), "edit_hops": 1.0}
        if reach_order == "specialist":  # stored for the Phase-1 record only; never a model input (EXCLUDED_STORED)
            r["specialist_prob"] = _f(probs[j]) if j < len(probs) else float("nan")
        for c in REACH_COLS:
            r[c] = _f(g.get(c))
        h = w13c1_novel.get(k)
        r["w13c1_h2"], r["w13c1_h1_bce"] = (_f(h[0]), _f(h[1])) if h else (float("nan"), float("nan"))
        r["anacross_pot"] = _f(anacross.get(k))
        rows.append(r)
        seen.add(k)
        n_reach += 1
    for src, pool in (other_pools or {}).items():
        if src not in S.NOVEL_SOURCES or src == "reach1hop":
            raise ValueError(f"other_pools source {src!r} is not an isolated generator source")
        cands = [S.PluginCandidate.from_mapping({**p, "source": src}) for p in pool]
        n = 0
        for c in cands:
            if n >= m_other:
                break
            if c.key in seen or c.key in known_index_keys:
                continue
            r = {"key": c.key, "smiles": c.smiles, "formula_key": c.formula_key, "source": src, "is_novel": True}
            r.update(c.scores)
            r.setdefault("formula_llr", fk_llr.get(c.formula_key, float("nan")))
            h = w13c1_novel.get(c.key)
            if h:
                r["w13c1_h2"], r["w13c1_h1_bce"] = _f(h[0]), _f(h[1])
            if c.key in anacross:
                r["anacross_pot"] = _f(anacross[c.key])
            rows.append(r)
            seen.add(c.key)
            n += 1
    for s, r in enumerate(rows):
        r.update(episode_id=episode_id, slot=s, is_truth=r["key"] in truth, base_pos=(in_base.get(r["key"], -1) + 1))
    # Query context.
    kn = known_rows
    sp = [float(x["sp_plus_f"]) for x in kn if math.isfinite(float(x["sp_plus_f"]))]
    margin = (sp[0] - sp[1]) if len(sp) >= 2 else 0.0
    top1_sp_rank = 1 + sum(1 for x in sp[1:] if sp and x > sp[0])
    top_fk = int(kn[0]["formula_key"]) if kn else 0
    sl = df[df["in_shortlist"].astype(bool)] if len(df) else df
    llrs = sl.groupby("formula_key")["formula_llr"].max() if len(sl) else pd.Series(dtype=float)
    if len(llrs):
        v = llrs.to_numpy(np.float64)
        v = np.nan_to_num(v, nan=-30.0)
        p = np.exp(v - v.max())
        p = p / p.sum()
        top_p = float(p[list(llrs.index.astype(np.uint64)).index(np.uint64(top_fk))]) if np.uint64(top_fk) in set(llrs.index.astype(np.uint64)) else 0.0
        n_iso = int((sl["formula_key"].astype(np.uint64) == np.uint64(top_fk)).sum())
    else:
        top_p, n_iso = 0.0, 0
    pm = [_f(g.get("parent_modcos")) for g in novels]
    pm = [x for x in pm if math.isfinite(x)]
    libv = np.asarray(lib if lib is not None else [], np.float64)
    libv = libv[np.isfinite(libv)]
    n_nov = sum(1 for r in rows if r["is_novel"])
    q = {"episode_id": episode_id, "dataset": rep["dataset"], "molecule_id": rep["molecule_id"], "condition": condition,
         "cluster_id": cluster_id, "fold": str(fold), "in_db": condition in S.IN_DB_CONDITIONS,
         "promoted": float(rep["promoted"]), "known_spectral_margin": float(margin),
         "top1_spectral_vs_prior_gap": float(np.log1p(top1_sp_rank - 1)), "top1_formula_prob": top_p,
         "n_known_isomers": float(np.log1p(n_iso)), "max_parent_modcos": float(max(pm)) if pm else 0.0,
         "n_novel": float(np.log1p(n_nov)), "log_neutral_mass": float(np.log(max(_f(qm.get("neutral_mass")), 1.0)))
         if math.isfinite(_f(qm.get("neutral_mass"))) else float("nan"),
         "n_spectra": float(np.log1p(_f(qm.get("n_spectra")))) if math.isfinite(_f(qm.get("n_spectra"))) else float("nan"),
         "has_pos": float(bool(qm.get("has_pos"))), "has_neg": float(bool(qm.get("has_neg"))),
         "max_lib_sim": float(libv.max()) if len(libv) else 0.0,
         "adduct": str(qm.get("adduct") or ""), "instrument": str(qm.get("instrument") or ""),
         "ce_bucket": S.ce_bucket(qm.get("collision_energy_ev")),
         "base_json": json.dumps(base), "truth_json": json.dumps(sorted(truth)),
         "promoted_json": json.dumps([str(x["key"]) for x in kn if x.get("promoted")]),
         "truth_in_known": any(r["is_truth"] and not r["is_novel"] for r in rows),
         "truth_in_novel": any(r["is_truth"] and r["is_novel"] for r in rows),
         "excluded_json": json.dumps(sorted(rep.get("excluded_keys") or []))}
    return q, rows


def check_source_symmetry(queries: pd.DataFrame, cands: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop generated sources absent from either side (in-database conditions vs Class 3 conditions)."""
    cond = queries.set_index("episode_id")["condition"]
    c = cands.copy()
    c["_cond"] = c["episode_id"].map(cond)
    report: dict[str, Any] = {}
    keep = np.ones(len(c), bool)
    for src in sorted(set(c.loc[c["is_novel"].astype(bool), "source"])):
        m = (c["source"] == src).to_numpy()
        conds = set(c.loc[m, "_cond"])
        has_a = bool(conds & set(S.IN_DB_CONDITIONS))
        has_b = bool(conds & set(S.CLASS3_CONDITIONS))
        report[src] = {"in_db_conditions": sorted(conds & set(S.IN_DB_CONDITIONS)),
                       "class3_conditions": sorted(conds & set(S.CLASS3_CONDITIONS)), "kept": has_a and has_b,
                       "rows": int(m.sum())}
        if not (has_a and has_b):
            keep &= ~m
    out = c.loc[keep].drop(columns=["_cond"])
    out["slot"] = out.groupby("episode_id").cumcount()
    return out.reset_index(drop=True), report


def refresh_query_counts(queries: pd.DataFrame, cands: pd.DataFrame) -> pd.DataFrame:
    """`n_novel` and `truth_in_novel` recomputed from the candidate rows present (after `check_source_symmetry`)."""
    q = queries.copy()
    nov = cands[cands["is_novel"].astype(bool)]
    n = nov.groupby("episode_id").size()
    t = nov[nov["is_truth"].astype(bool)].groupby("episode_id").size()
    q["n_novel"] = np.log1p(q["episode_id"].map(n).fillna(0).astype(float))
    q["truth_in_novel"] = q["episode_id"].map(t).fillna(0).astype(int) > 0
    return q


MASK_GAP_MAX = 0.15


def leakage_audit(queries: pd.DataFrame, cands: pd.DataFrame) -> dict[str, Any]:
    """Mechanical leakage checks on assembled episodes. Raises on any violation."""
    q = queries.set_index("episode_id")
    errs: list[str] = []
    for eid, g in cands.groupby("episode_id"):
        qq = q.loc[eid]
        excl = set(json.loads(qq["excluded_json"]))
        truth = set(json.loads(qq["truth_json"]))
        kn = g[~g["is_novel"].astype(bool)]
        if qq["condition"] in S.CLASS3_CONDITIONS:
            bad = set(kn["key"]) & (excl | truth)
            if bad:
                errs.append(f"{eid}: deleted in-database rows in the known set {sorted(bad)[:3]}")
        nov = g[g["is_novel"].astype(bool)]
        dup = set(nov["key"]) & set(kn["key"])
        if dup:
            errs.append(f"{eid}: generated key duplicates a known row {sorted(dup)[:3]}")
    for c in S.FORBIDDEN_INPUTS:
        if c in S.CAND_FEATURES or c in S.QUERY_FEATURES:
            errs.append(f"forbidden input {c}")
    # Mask-bit leak: a score that is present on (almost) every answer row of a generated source but (almost) absent
    # on its other rows would identify the answer through its mask (e.g. a known-candidate cache read for a
    # generated row: that cache holds the deleted answer's score).
    # Two-sided (audit #157, 2): a score present far more OR far less often on answer rows than on the other rows of
    # the same source is a mask-bit oracle either way. Checked on GENERATED rows, whose scores this experiment
    # builds offline. Known rows carry the live pipeline's own evidence: e.g. `lib_sim` is present when the visible
    # library holds the row's spectrum, which is true more often for the answer (twins) on the hidden board as well.
    mask_report: dict[str, Any] = {}
    for src, g in cands[cands["is_novel"].astype(bool)].groupby("source"):
        t = g[g["is_truth"].astype(bool)]
        o = g[~g["is_truth"].astype(bool)]
        if len(t) < 5 or not len(o):
            continue
        for f in S.SCORE_FEATURES + S.PROVENANCE_FEATURES + S.PLUGIN_FEATURES:
            if f not in g.columns:
                continue
            pt = float(pd.to_numeric(t[f], errors="coerce").notna().mean())
            po = float(pd.to_numeric(o[f], errors="coerce").notna().mean())
            mask_report[f"{src}:{f}"] = [round(pt, 4), round(po, 4)]
            if abs(pt - po) >= MASK_GAP_MAX:
                errs.append(f"mask-bit leak: {src}.{f} present on {pt:.0%} of answer rows, {po:.0%} of others")
    if errs:
        raise AssertionError("episode leakage audit failed:\n  " + "\n  ".join(errs[:20]))
    return {"episodes": int(len(queries)), "candidates": int(len(cands)), "violations": 0,
            "mask_presence_answer_vs_other": mask_report}


def episodes_for_policy(queries: pd.DataFrame, cands: pd.DataFrame, probs: Mapping[str, np.ndarray],
                        p_admit: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Episode dicts for `placement.evaluate_episodes`. `probs`: episode_id -> joint probabilities over the
    episode's candidate rows in slot order (null excluded)."""
    by = {k: g.sort_values("slot") for k, g in cands.groupby("episode_id", sort=False)}
    out = []
    for q in queries.itertuples(index=False):
        g = by.get(q.episode_id)
        pr = probs.get(q.episode_id)
        keys = g["key"].astype(str).tolist() if g is not None else []
        pmap = {k: float(p) for k, p in zip(keys, pr)} if pr is not None else {}
        nov = g.loc[g["is_novel"].astype(bool), "key"].astype(str).tolist() if g is not None else []
        out.append({"episode_id": q.episode_id, "base": json.loads(q.base_json), "truth": json.loads(q.truth_json),
                    "probs": pmap, "novel_keys": nov, "promoted_keys": json.loads(q.promoted_json),
                    "p_admit": float((p_admit or {}).get(q.episode_id, 1.0)), "condition": q.condition,
                    "dataset": q.dataset, "molecule_id": q.molecule_id, "cluster_id": q.cluster_id,
                    "in_db": bool(q.in_db)})
    return out
