"""Live Wide 1-Round `GLACIER v2 + W13-C1 h2` Search Engine with Track O5 Adaptive Routing
(`pipeline.c3_placer.live_glacier_search`, plug-in `"other"` of `live_stage.GENERATORS`).

Wires the audited Wall #1 + Wall #2 breakthroughs into the live production pipeline behind the
default-OFF `c3_placer` plug-in architecture:
  1. Track O5 causal adaptive routing (`pipeline.glacier_search.adaptive_router`):
     - Hard safety gate: any `promoted == True` query or `Tier 0 (SKIP)` query receives ZERO search
       rows (`0.0000` harm, `0` GPU compute).
     - `allocate_batch_budgets` + `WallClockDeadlineController` dynamically scale per-tier widths
       and halt cleanly before timeout on any private test batch size (`N = 400..4,000`).
  2. 100% test-time exact-formula Round-0 seed assembly (ZERO offline seed tables):
     - Source 1: Live exact-formula BRICS + acyclic ester/amide/ether/glycoside 2-piece
       recombination over retrieved spectral parent analogues (reusing `shared_ctx["parent_top_by_mol"]`
       from `live_twohop` when available, else building `ParentPool` once and freeing in `finally`).
     - Source 2: Live 1-hop Reach (`capture["novels_ready_by_mol"]`) + live 2-hop
       (`plug_so_far["twohop"]`) novel candidates matching the molecule's blind Top-K formulas.
     - Source 3: Shortlist-isomer exact-formula unary backfill if Sources 1+2 yield `< r0_keep`.
     - Tier-1 pre-rank: `union_75_25` of `ens4` + `W13-C1 h1_bce` via `pipeline.tier1_fast`.
  3. Live Wide 1-Round `GLACIER v2 + W13-C1 h2` evolutionary search (`R0 -> R1`, ZERO Round-2
     dilution):
     - Round 0 scored with live `GLACIER v2` (pos/neg routed, `merge204060`, hardware-aware AMP)
       + `W13-C1 v2 h2` (T07 flags: `per_candidate_formula=True, infer_missing_adduct=True`).
     - Parent selection: top `parents_top` by `guide_score` + greedy Morgan-FP diverse picks up to
       `parents_per_round`.
     - Round 1 expansion: unary exact-formula mutations (`tier1_fast.mutator`, C++20/OpenMP with
       automatic pure-Python RDKit fallback) + exact-formula genetic BRICS crossover
       (`operators.crossover_exact_formula`), deduplicated against Round 0 and full-index known keys.
     - Tier-1 pre-rank (`union_75_25`) -> keep top `r1_keep`, score with `GLACIER v2 + W13-C1 h2`.
     - Emit top `top_k` (`12`) unique stereo-free novel candidates from `R0 U R1` with valid
       `PluginCandidate` fields for `live_stage.py`'s Stage-2 stack + `C3Placer`.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from pipeline.glacier_search import adaptive_router as AR
from pipeline.glacier_search import operators as OP

DEFAULTS: dict[str, Any] = {
    "routing_policy_file": "$ROOT/pipeline/results/w16_o5_adaptive_routing/routing_policy_v1.json",
    "policy_name": "r50",
    "budget_minutes": 150.0,
    "hard_stop_margin_s": 120.0,
    "ms_per_candidate": AR.ASSUMED_W1A_MS_PER_CAND_2XT4,
    "fixed_query_overhead_s": AR.PLANNING_FIXED_QUERY_OVERHEAD_S,
    "min_cands_routed": 40,
    "score_chunk_size": 64,
    "formula_weight_guide": 0.0,
    "ens4_frac": 0.75,
    "max_brics_per_formula": 600,
    "max_unary_per_parent": 400,
    "max_crossover_per_formula": 400,
    "backfill_top_shortlist": 5,
    "glacier_batch_size": 64,
    "deep": {
        "r0_keep": 250,
        "r1_keep": 350,
        "parents_per_round": 32,
        "parents_top": 24,
        "top_formulas": 5,
        "k_parents": 60,
        "top_k": 12,
    },
    "standard": {
        "r0_keep": 120,
        "r1_keep": 150,
        "parents_per_round": 16,
        "parents_top": 12,
        "top_formulas": 3,
        "k_parents": 40,
        "top_k": 12,
    },
    "coconut_enz": {
        "enabled": False,
        "store_file": "$INPUTS/w12_coconut_glacier_parents/coconut_glacier_parents.parquet",
        "extra_store_file": None,
        "fail_open": False,
        "cache_store": True,
        "deep": {"top_formulas": 10, "top_modcos": 100, "top_ens4": 300, "max_products": 800},
        "standard": {"top_formulas": 5, "top_modcos": 50, "top_ens4": 150, "max_products": 400},
    },
}

_ELEM_Z: dict[str, int] = {
    "C": 6,
    "H": 1,
    "N": 7,
    "O": 8,
    "S": 16,
    "P": 15,
    "F": 9,
    "Cl": 17,
    "Br": 35,
    "I": 53,
}


# ----------------------------------------------------------------------------- helpers


def _finite_or_nan(val: Any) -> float:
    if val is None:
        return math.nan
    try:
        x = float(val)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _fstr(fk: int) -> str:
    """Return RDKit-compatible Hill-order molecular formula string for packed `formula_key`."""
    from pipeline.formula import rules

    return str(rules.formula_string(rules.unpack_keys([int(fk)])[0]))


def _formula_counts_for_key(fk: int) -> dict[int, int]:
    from pipeline.formula import rules

    counts = rules.unpack_keys([int(fk)])[0]
    out: dict[int, int] = {}
    for sym, cnt in zip(rules.ELEMENTS, counts):
        c = int(cnt)
        if c > 0 and sym in _ELEM_Z:
            out[_ELEM_Z[sym]] = c
    return out


def zscore_1d(vals: Sequence[float] | np.ndarray) -> np.ndarray:
    """Finite-safe 1D z-score (NaN preserved; constant/singleton finite -> 0.0)."""
    a = np.asarray(vals, dtype=np.float64)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(a)
    if not np.any(fin):
        return out
    mu = float(np.mean(a[fin]))
    sd = float(np.std(a[fin]))
    if sd <= 1e-8:
        out[fin] = 0.0
    else:
        out[fin] = (a[fin] - mu) / sd
    return out


def compute_guide_scores(
    glacier_vals: np.ndarray,
    h2_vals: np.ndarray,
    formula_llrs: np.ndarray | None = None,
    *,
    formula_weight_guide: float = 0.0,
) -> np.ndarray:
    """Compute per-query `guide_score = 0.5 * z(glacier_v2) + 0.5 * z(w13c1_h2) + fw * delta(formula_llr)`."""
    n = len(glacier_vals)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    z_gl = zscore_1d(glacier_vals)
    z_h2 = zscore_1d(h2_vals)
    has_gl = np.isfinite(z_gl)
    has_h2 = np.isfinite(z_h2)
    out = np.full(n, -1e9, dtype=np.float64)
    both = has_gl & has_h2
    only_gl = has_gl & ~has_h2
    only_h2 = ~has_gl & has_h2
    out[both] = 0.5 * z_gl[both] + 0.5 * z_h2[both]
    out[only_gl] = z_gl[only_gl]
    out[only_h2] = z_h2[only_h2]

    fw = float(formula_weight_guide)
    if fw != 0.0 and formula_llrs is not None and len(formula_llrs) == n:
        f_arr = np.asarray(formula_llrs, dtype=np.float64)
        fin_f = np.isfinite(f_arr)
        if np.any(fin_f):
            f_max = float(np.max(f_arr[fin_f]))
            delta_f = np.where(fin_f, f_arr - f_max, 0.0)
            valid = has_gl | has_h2
            out[valid] += fw * delta_f[valid]
    return out


def blind_top_k(df, k: int) -> list[tuple[int, float]]:
    """Top-K formulas of the molecule's candidate rows ranked by max `formula_llr`."""
    if df is None or len(df) == 0 or k <= 0:
        return []
    fg = df.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False, kind="stable")
    return [(int(fk), float(v)) for fk, v in fg.iloc[: int(k)].items()]


def batch_competition_keys(smiles: Sequence[str], *, n_threads: int = 4) -> list[str]:
    """Stereo-free competition keys using `fast_chem` when native is available, else RDKit fallback."""
    if not smiles:
        return []
    use_native = False
    try:
        import pipeline.fast_chem as fc

        use_native = bool(fc.is_available())
    except Exception:  # noqa: BLE001
        use_native = False

    if use_native:
        import pipeline.fast_chem as fc

        raw = fc.batch_competition_keys(list(smiles), n_threads=max(1, int(n_threads)))
        return [str(k) if k else "" for k in raw]

    from pipeline.formula_to_isomer import structures

    out: list[str] = []
    for smi in smiles:
        try:
            k = structures.competition_key(smi) if smi else ""
        except Exception:  # noqa: BLE001
            k = ""
        out.append(str(k) if k else "")
    return out


def _load_protected_keys() -> frozenset[str]:
    try:
        from pipeline.evaluation import identity
        from pipeline.paths import ROOT

        frozen = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
        if frozen.is_dir():
            return frozenset(str(k) for k in identity.load_protected(frozen)["keys"])
    except Exception:  # noqa: BLE001
        pass
    return frozenset()


def _merge_tier_cfg(defaults: Mapping[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    out = dict(defaults)
    if isinstance(override, Mapping):
        for k, v in override.items():
            out[k] = v
    return out


def _merge_coconut_enz_cfg(override: Mapping[str, Any] | None) -> dict[str, Any]:
    base_d = DEFAULTS["coconut_enz"]
    out = {
        "enabled": bool(base_d["enabled"]),
        "store_file": base_d["store_file"],
        "extra_store_file": base_d["extra_store_file"],
        "fail_open": bool(base_d["fail_open"]),
        "cache_store": bool(base_d["cache_store"]),
        "deep": dict(base_d["deep"]),
        "standard": dict(base_d["standard"]),
    }
    if isinstance(override, Mapping):
        for k, v in override.items():
            if k in ("deep", "standard") and isinstance(v, Mapping):
                out[k] = _merge_tier_cfg(base_d[k], v)
            else:
                out[k] = v
    return out


# ----------------------------------------------------------------------------- Track O5 routing


def load_routing_policy(
    policy_path: Path,
    *,
    policy_name: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[AR.AdaptiveRouterPolicy, str]:
    """Load an `AdaptiveRouterPolicy` from JSON (raises `ValueError` on unknown `policy_name`)."""
    data = json.loads(Path(policy_path).read_text())
    raw_pol: Mapping[str, Any] | None = None
    source_key = "policy"
    req = str(policy_name).strip() if policy_name is not None else ""

    if not req or req == "policy":
        if isinstance(data.get("policy"), Mapping):
            raw_pol = data["policy"]
            source_key = "policy"
        elif "tau_skip" in data:
            raw_pol = data
            source_key = "root"
    else:
        if isinstance(data.get("policies"), Mapping) and req in data["policies"]:
            raw_pol = data["policies"][req]
            source_key = f"policies.{req}"
        elif isinstance(data.get(req), Mapping):
            raw_pol = data[req]
            source_key = req
        elif isinstance(data.get("policy"), Mapping):
            pol_name = str(data["policy"].get("name") or "")
            op_pt = data.get("recommended_operating_point")
            op_tag = f"r{int(round(float(op_pt) * 100))}" if isinstance(op_pt, (int, float)) else ""
            if req == pol_name or f"_{req}_" in pol_name or pol_name.endswith(f"_{req}") or (op_tag and req == op_tag):
                raw_pol = data["policy"]
                source_key = f"policy({req})"

    if raw_pol is None:
        avail = sorted(
            set(
                (["policy"] if isinstance(data.get("policy"), Mapping) else [])
                + (list(data["policies"].keys()) if isinstance(data.get("policies"), Mapping) else [])
            )
        )
        raise ValueError(
            f"Unknown routing policy_name {policy_name!r} in {policy_path} (available: {avail})"
        )
    merged = dict(raw_pol)
    if overrides:
        for k in ("tau_skip", "tau_deep", "skip_promoted"):
            if k in overrides and overrides[k] is not None:
                merged[k] = overrides[k]
    return AR.AdaptiveRouterPolicy.from_dict(merged), source_key


def extract_live_routing_features(
    mid: str,
    pre_rows: Sequence[Mapping[str, Any]] | None,
    frame_df: Any,
) -> AR.QueryConfidenceFeatures:
    """Extract strictly causal Track O5 routing features from live `pre[mid]` + `frames[mid]`."""
    rows = list(pre_rows or ())
    n_db = len(rows)
    promoted = any(bool(r.get("promoted", False)) for r in rows[:25])
    if n_db == 0:
        return AR.QueryConfidenceFeatures(
            query_id=str(mid),
            is_promoted=promoted,
            n_known_candidates=0,
        )

    top1 = rows[0]
    top1_score = _finite_or_nan(top1.get("score"))
    if n_db >= 2:
        s2 = _finite_or_nan(rows[1].get("score"))
        margin_12 = (top1_score - s2) if (math.isfinite(top1_score) and math.isfinite(s2)) else math.nan
    else:
        margin_12 = math.inf if math.isfinite(top1_score) else math.nan

    top1_g2 = math.nan
    top1_f2 = math.nan
    if frame_df is not None and len(frame_df) > 0:
        top1_key = str(top1.get("key") or "")
        if top1_key and "key" in frame_df.columns:
            matches = frame_df.loc[frame_df["key"].astype(str) == top1_key]
            if len(matches) > 0:
                if "glacier_v2" in matches.columns:
                    top1_g2 = _finite_or_nan(matches["glacier_v2"].iat[0])
                if "flare_v2" in matches.columns:
                    top1_f2 = _finite_or_nan(matches["flare_v2"].iat[0])
        if math.isnan(top1_g2) and "simulated" in top1:
            top1_g2 = _finite_or_nan(top1.get("simulated"))

    return AR.QueryConfidenceFeatures(
        query_id=str(mid),
        is_promoted=promoted,
        n_known_candidates=n_db,
        top1_score=top1_score,
        margin_12=margin_12,
        top1_glacier_v2=top1_g2,
        top1_flare_v2=top1_f2,
    )


def route_live_batch(
    molecules: Sequence[str],
    pre: Mapping[str, Sequence[Mapping[str, Any]]],
    frames: Mapping[str, Any],
    policy: AR.AdaptiveRouterPolicy,
) -> tuple[list[AR.QueryConfidenceFeatures], list[AR.RouteDecision]]:
    """Route every molecule with the hard promoted safety gate enforced."""
    feats: list[AR.QueryConfidenceFeatures] = []
    decs: list[AR.RouteDecision] = []
    for mid in molecules:
        m = str(mid)
        feat = extract_live_routing_features(m, pre.get(m), frames.get(m))
        feats.append(feat)
        # Hard safety gate: promoted queries ALWAYS get Tier 0 SKIP regardless of policy flags.
        if feat.is_promoted:
            decs.append(
                AR.RouteDecision(
                    query_id=m,
                    tier=AR.TIER_SKIP,
                    tier_name=AR.TIER_NAMES[AR.TIER_SKIP],
                    confidence_score=float(policy.z_clip) * 2.0,
                    uncertainty_score=0.0,
                    reason="hard_gate_promoted",
                )
            )
        else:
            decs.append(AR.route_query(feat, policy))
    return feats, decs


# ----------------------------------------------------------------------------- Round-0 Seed Source 1 (BRICS)


class _DeadlineExpired(Exception):
    """Internal control-flow signal raised when `WallClockDeadlineController` expires mid-setup."""


def brics_exact_formula_recombine(
    parents: Sequence[Mapping[str, Any]],
    target_formulas: Sequence[tuple[int, float]],
    *,
    max_per_formula: int = 600,
    deadline: AR.WallClockDeadlineController | None = None,
) -> list[dict[str, Any]]:
    """Live exact-formula BRICS + acyclic ester/amide/ether/glycoside 2-piece recombination.

    Cuts each retrieved parent analogue at BRICS + acyclic linker single bonds, indexes
    dummy-tagged halves by exact atom-count tuple, and hash-joins complementary pairs
    whose combined counts match each target blind formula `F` (`capped(A) + capped(B) - H2 = F`).
    """
    if not parents or not target_formulas or max_per_formula <= 0:
        return []
    if deadline is not None and deadline.should_stop():
        return []

    # Map counts_key -> list of (dummy_smi, anchor_z, parent_idx)
    by_counts: dict[tuple[tuple[int, int], ...], list[tuple[str, int, int]]] = {}
    seen_frag_parent: set[tuple[str, int]] = set()
    parent_meta: list[Mapping[str, Any]] = []

    for p_idx, p in enumerate(parents):
        if deadline is not None and deadline.should_stop():
            return []
        smi = str(p.get("parent_smiles") or "")
        mol = OP.prepare(smi)
        if mol is None:
            parent_meta.append(p)
            continue
        parent_meta.append(p)
        for b_idx in OP._cuttable_single_bonds(mol):
            for frag_smi, anchor_z, ckey in OP._split_bond_to_halves(mol, b_idx):
                if (frag_smi, p_idx) in seen_frag_parent:
                    continue
                seen_frag_parent.add((frag_smi, p_idx))
                by_counts.setdefault(ckey, []).append((frag_smi, anchor_z, p_idx))

    if not by_counts:
        return []

    out_rows: list[dict[str, Any]] = []
    for f_rank, (fk, llr) in enumerate(target_formulas, start=1):
        if deadline is not None and deadline.should_stop():
            break
        target_str = _fstr(int(fk))
        target_counts = _formula_counts_for_key(int(fk))
        if not target_str or not target_counts:
            continue

        by_smi: dict[str, dict[str, Any]] = {}
        visited_pairs: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = set()

        for ck_a, list_a in by_counts.items():
            if len(by_smi) >= max_per_formula or (deadline is not None and deadline.should_stop()):
                break
            da = dict(ck_a)
            if any(z not in target_counts for z in da):
                continue
            db: dict[int, int] = {}
            ok = True
            for z, tc in target_counts.items():
                rem = tc - da.get(z, 0)
                if rem < 0:
                    ok = False
                    break
                if rem > 0:
                    db[z] = rem
            if not ok or not db:
                continue
            ck_b = OP._counts_key(db)
            if ck_b not in by_counts:
                continue
            pair_key = (ck_a, ck_b) if ck_a <= ck_b else (ck_b, ck_a)
            if pair_key in visited_pairs:
                continue
            visited_pairs.add(pair_key)

            list_b = by_counts[ck_b]
            for smi_a, za, pa in list_a:
                if len(by_smi) >= max_per_formula:
                    break
                for smi_b, zb, pb in list_b:
                    if len(by_smi) >= max_per_formula:
                        break
                    if pa == pb:
                        continue
                    if za != 6 and zb != 6:
                        continue
                    joined = OP._join_dummy_halves(smi_a, smi_b, target_str)
                    if joined is None:
                        continue
                    p_a = parent_meta[pa]
                    p_b = parent_meta[pb]
                    rank_a = int(p_a.get("parent_rank", 999))
                    rank_b = int(p_b.get("parent_rank", 999))
                    best_p = p_a if rank_a <= rank_b else p_b
                    min_rank = min(rank_a, rank_b)
                    modcos = max(float(p_a.get("parent_modcos", 0.0)), float(p_b.get("parent_modcos", 0.0)))
                    n_matched = max(int(p_a.get("parent_n_matched", 0)), int(p_b.get("parent_n_matched", 0)))
                    cur = by_smi.get(joined)
                    if cur is None:
                        by_smi[joined] = {
                            "smiles": joined,
                            "formula_key": int(fk),
                            "formula_rank": int(f_rank),
                            "formula_llr": float(llr),
                            "edit_hops": 2.0,
                            "n_routes": 1.0,
                            "parent_modcos": modcos,
                            "parent_n_matched": float(n_matched),
                            "min_parent_rank": float(min_rank),
                            "best_parent_key": str(best_p.get("parent_key", "")),
                            "seed_source": "brics_recomb",
                        }
                    else:
                        cur["n_routes"] += 1.0
                        if min_rank < cur["min_parent_rank"]:
                            cur["min_parent_rank"] = float(min_rank)
                            cur["best_parent_key"] = str(best_p.get("parent_key", ""))
                        if modcos > cur["parent_modcos"]:
                            cur["parent_modcos"] = modcos
                        if float(n_matched) > cur["parent_n_matched"]:
                            cur["parent_n_matched"] = float(n_matched)

        out_rows.extend(by_smi.values())

    return out_rows


# ----------------------------------------------------------------------------- Diverse parent selection


def select_diverse_parents(
    records: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
    *,
    parents_top: int,
    parents_per_round: int,
) -> list[int]:
    """Select top `parents_top` by `scores` desc + greedy Morgan-FP diverse picks up to `parents_per_round`."""
    n = len(records)
    if n == 0 or parents_per_round <= 0:
        return []
    target_n = min(n, int(parents_per_round))
    top_n = min(target_n, max(1, int(parents_top)))

    safe = np.where(np.isfinite(scores), scores, -1e9)
    order = np.argsort(-safe, kind="mergesort").tolist()
    selected = list(order[:top_n])
    if len(selected) >= target_n:
        return selected

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    fps: dict[int, Any] = {}
    for idx in order:
        smi = str(records[idx].get("smiles") or "")
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is not None:
            fps[idx] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)

    rem = [idx for idx in order[top_n:] if idx in fps]
    sel_fps = [fps[idx] for idx in selected if idx in fps]
    if not sel_fps or not rem:
        return order[:target_n]

    max_sim: dict[int, float] = {}
    for idx in rem:
        sims = DataStructs.BulkTanimotoSimilarity(fps[idx], sel_fps)
        max_sim[idx] = max(sims) if sims else 0.0

    while len(selected) < target_n and rem:
        # Pick candidate minimizing max similarity to selected (tie-break by higher guide score).
        best_pos = min(range(len(rem)), key=lambda pos: (max_sim[rem[pos]], -safe[rem[pos]]))
        chosen = rem.pop(best_pos)
        selected.append(chosen)
        chosen_fp = fps[chosen]
        if rem:
            rem_fps = [fps[i] for i in rem]
            new_sims = DataStructs.BulkTanimotoSimilarity(chosen_fp, rem_fps)
            for idx, s_val in zip(rem, new_sims):
                if s_val > max_sim[idx]:
                    max_sim[idx] = float(s_val)

    return selected


# ----------------------------------------------------------------------------- Live scorers bundle


class _LiveGlacierScorer:
    """Loads GLACIER v2 pos + neg checkpoints ONCE and clears per-query caches after each molecule."""

    def __init__(
        self,
        pos_ckpt: Path | None,
        neg_ckpt: Path | None,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        threads: int = 4,
    ) -> None:
        from pipeline.glacier import timstof

        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.pos_model = (
            timstof.load_checkpoint(pos_ckpt, threads=threads, device=device).eval()
            if pos_ckpt is not None and Path(pos_ckpt).is_file()
            else None
        )
        self.neg_model = (
            timstof.load_checkpoint(neg_ckpt, threads=threads, device=device).eval()
            if neg_ckpt is not None and Path(neg_ckpt).is_file()
            else None
        )
        self._routed_specs: dict[str, list] = {}
        self._pos_cache: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self._neg_cache: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.n_sims_run = 0

    def clear_per_query_cache(self) -> None:
        self._pos_cache.clear()
        self._neg_cache.clear()

    def load_routed_spectra(self, spectra_path: Path, mids: Sequence[str], opts: Mapping[str, Any]) -> None:
        from pipeline.isomer_rank import simulated

        if not mids:
            return
        routed, _ = simulated.query_spectra_routed(
            Path(spectra_path),
            list(mids),
            null_policy=str(opts.get("glacier_null_energy", "merge204060")),
            merge_mode="bpi",
            energy_match=bool(opts.get("glacier_energy_match", True)),
            neg_mode=str(opts.get("glacier_neg_mode", "adduct_energy")),
            neg_instrument=str(opts.get("glacier_neg_instrument", "timsTOF")),
            pos_mode=str(opts.get("glacier_pos_mode", "mh")),
            neg_null_policy=str(opts.get("glacier_neg_null_energy", "35ev")),
        )
        for local_i, mid in enumerate(mids):
            self._routed_specs[str(mid)] = routed.get(local_i, [])

    def score_query(self, mid: str, smiles: Sequence[str], opts: Mapping[str, Any]) -> np.ndarray:
        from pipeline.isomer_rank import simulated

        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        specs = self._routed_specs.get(str(mid), [])
        if not specs:
            return np.full(n, np.nan, dtype=np.float64)

        pos_energies: set[float] = set()
        neg_settings: set[tuple[str, float, str]] = set()
        pos_inst = str(opts.get("glacier_pos_instrument", "timsTOF"))
        for entry in specs:
            fam, plan = entry[4], entry[5]
            if fam == "N":
                neg_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M-H]-"
                neg_inst = entry[7] if len(entry) >= 8 and entry[7] is not None else "timsTOF"
                for ev, _wt in plan:
                    neg_settings.add((str(neg_ad), float(ev), str(neg_inst)))
            else:
                for ev, _wt in plan:
                    pos_energies.add(float(ev))

        uniq_smis = list(dict.fromkeys(smiles))

        if pos_energies and self.pos_model is not None:
            pos_jobs: list[tuple[str, list[tuple[str, float, str]]]] = []
            for smi in uniq_smis:
                miss_st = [
                    ("[M+H]+", ev, pos_inst)
                    for ev in sorted(pos_energies)
                    if smi not in self._pos_cache.get(ev, {})
                ]
                if miss_st:
                    pos_jobs.append((smi, miss_st))
            if pos_jobs:
                res = simulated._simulate_multi_buckets(
                    self.pos_model,
                    pos_jobs,
                    device=self.device,
                    batch_size=self.batch_size,
                    log=None,
                    is_timstof=True,
                )
                for st, tup in res:
                    raw_s, _c, mz, it, _merged, _err = tup
                    ev = float(st[1])
                    self._pos_cache.setdefault(ev, {})[raw_s] = (
                        np.asarray(mz, dtype=np.float64),
                        np.asarray(it, dtype=np.float64),
                    )
                    self.n_sims_run += 1

        if neg_settings and self.neg_model is not None:
            neg_jobs: list[tuple[str, list[tuple[str, float, str]]]] = []
            for smi in uniq_smis:
                miss_st = [st for st in sorted(neg_settings) if smi not in self._neg_cache.get(st, {})]
                if miss_st:
                    neg_jobs.append((smi, miss_st))
            if neg_jobs:
                res = simulated._simulate_multi_buckets(
                    self.neg_model,
                    neg_jobs,
                    device=self.device,
                    batch_size=self.batch_size,
                    log=None,
                    is_timstof=True,
                )
                for st, tup in res:
                    raw_s, _c, mz, it, _merged, _err = tup
                    self._neg_cache.setdefault(st, {})[raw_s] = (
                        np.asarray(mz, dtype=np.float64),
                        np.asarray(it, dtype=np.float64),
                    )
                    self.n_sims_run += 1

        metric = str(opts.get("glacier_metric", "hybrid"))
        metric_scope = str(opts.get("glacier_metric_scope", "all"))
        entropy_weight = float(opts.get("glacier_entropy_weight", 0.5))

        out = np.full(n, np.nan, dtype=np.float64)
        for i, smi in enumerate(smiles):
            try:
                val = simulated.candidate_routed_similarity(
                    specs,
                    smi,
                    self._pos_cache,
                    {},
                    metric=metric,
                    metric_scope=metric_scope,
                    entropy_weight=entropy_weight,
                    neg_sims_by_key=self._neg_cache if neg_settings else None,
                )
                if np.isfinite(val):
                    out[i] = float(val)
            except KeyError:
                out[i] = np.nan
        return out


def resolve_tier1_cuda_precision(device: str | torch.device) -> str:
    """Resolve hardware-aware Tier-1 CUDA precision via `pipeline.amp_utils.resolve_amp_dtype`.

    Guarantees T4 (SM 7.5) selects `"fp16"` (never emulated BF16) and Ampere+ (SM >= 8.0) selects `"bf16"`.
    """
    from pipeline import amp_utils

    dt = amp_utils.resolve_amp_dtype(device, use_amp=True)
    if dt == torch.bfloat16:
        return "bf16"
    if dt == torch.float16:
        return "fp16"
    return "fp32"


def resolve_ens4_paths(opts: Mapping[str, Any], *, base: Path | None = None) -> tuple[Path, ...]:
    """Resolve the 4 production `ens4` ranker checkpoints across both Kaggle and local layouts.

    Search order per checkpoint basename:
      1. `opts["ranker"]` (directory or sibling directory if file path)
      2. `Path(opts["subformula_ranker_file"]).parent` (Kaggle `/tmp/ranker` or dataset dir)
      3. `/tmp/ranker` (Kaggle notebook staging directory)
      4. `live_stage.resolve_file(name, base)` (config dir + `/kaggle/input/**`)
      5. Local `tier1_fast.scorer.default_ens4_paths()` (`RANKER_DIR`)
    """
    from pipeline.c3_placer.live_stage import resolve_file
    from pipeline.tier1_fast.scorer import ENS4_RANKER_FILES, default_ens4_paths

    candidate_dirs: list[Path] = []
    if opts.get("ranker"):
        rp = Path(str(opts["ranker"]))
        candidate_dirs.append(rp if rp.is_dir() else rp.parent)
    if opts.get("subformula_ranker_file"):
        candidate_dirs.append(Path(str(opts["subformula_ranker_file"])).parent)
    if base is not None:
        candidate_dirs.append(Path(base))
    candidate_dirs.append(Path("/tmp/ranker"))

    local_defaults = {p.name: p for p in default_ens4_paths()}
    resolved: list[Path] = []
    for name in ENS4_RANKER_FILES:
        found: Path | None = None
        for d in candidate_dirs:
            cand = d / name
            if cand.is_file():
                found = cand
                break
        if found is None:
            try:
                found = resolve_file(name, base)
            except FileNotFoundError:
                found = None
        if found is None:
            dp = local_defaults.get(name)
            if dp is not None and dp.is_file():
                found = dp
        if found is None:
            raise FileNotFoundError(
                f"live_glacier_search: cannot resolve ens4 checkpoint {name!r} "
                f"(searched {[str(d) for d in candidate_dirs]}, /kaggle/input, and RANKER_DIR)"
            )
        resolved.append(found)
    return tuple(resolved)


class _LiveTier1AndTier2Bundle:
    """Holds the loaded Tier-1 (`ens4` + `W13-C1 h1_bce`) and Tier-2 (`GLACIER v2` + `W13-C1 h2`)
    scorers for one routed batch, with clean `clear_per_query_cache()` and `close()`."""

    def __init__(
        self,
        *,
        routed_mids: Sequence[str],
        spectra_path: Path,
        spectra_by_mol: Mapping[str, list[dict[str, Any]]],
        opts: Mapping[str, Any],
        device: str,
        n_threads: int,
        glacier_batch_size: int = 64,
        base: Path | None = None,
        deadline: AR.WallClockDeadlineController | None = None,
    ) -> None:
        from pipeline.glacier_search.fast_h1 import FastW13H1Scorer
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank.stage import read_spectra
        from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
        from pipeline.tier1_fast.scorer import Tier1FastScorer

        self.device = device
        self.n_threads = max(1, int(n_threads))
        self.opts = opts
        self.spectra_by_mol = spectra_by_mol
        self.tier1 = None
        self.w13 = None
        self.fast_h1 = None
        self.glacier = None

        if deadline is not None and deadline.should_stop():
            raise _DeadlineExpired("before ens4 load")

        # 1. Load 4 production ens4 rankers (Kaggle-aware path resolution!), precompute routed query
        #    spectrum vectors ONCE, then pass structure encoders into Tier1FastScorer.
        ens4_paths = resolve_ens4_paths(opts, base=base)
        rankers = []
        for p in ens4_paths:
            if deadline is not None and deadline.should_stop():
                raise _DeadlineExpired("during ens4 load")
            rankers.append(CON.Ranker(p, device=device, threads=self.n_threads, log=lambda *_: None))
        self._ens4_q: dict[str, tuple[list[np.ndarray], np.ndarray] | None] = {}
        if routed_mids:
            if deadline is not None and deadline.should_stop():
                raise _DeadlineExpired("before ens4 query encode")
            spec = read_spectra(Path(spectra_path), list(routed_mids), ranker_columns=True)
            has_peaks = np.diff(spec["off"]) > 0
            smol = np.asarray(spec["mol"], dtype=np.int64)
            w_all = CON.adduct_weights(spec["adduct"], None)
            q_in = CON.query_inputs(spec)
            q_embs = [np.asarray(r.embed_spectra(*q_in), dtype=np.float32) for r in rankers]
            finite_all = np.ones(len(smol), dtype=bool)
            for qe in q_embs:
                if len(qe):
                    finite_all &= np.isfinite(qe).all(axis=1)
            for local_m, mid in enumerate(routed_mids):
                sp_idx = np.flatnonzero(smol == local_m)
                if not len(sp_idx):
                    self._ens4_q[str(mid)] = None
                    continue
                use = CON.used_spectra(has_peaks[sp_idx], finite_all[sp_idx])
                if not np.any(use):
                    self._ens4_q[str(mid)] = None
                    continue
                sp_used = sp_idx[use]
                self._ens4_q[str(mid)] = ([qe[sp_used] for qe in q_embs], w_all[sp_used].astype(np.float32))

        struct_encoders = [r.model.structure_encoder for r in rankers]
        del rankers
        cuda_prec = resolve_tier1_cuda_precision(device)
        self.tier1 = Tier1FastScorer(
            structure_encoders=struct_encoders,
            device=device,
            bit_exact=False,
            cuda_precision=cuda_prec,
            n_threads=self.n_threads,
        )

        # 2. Load W13-C1 v2 ONCE (shared by FastW13H1Scorer for Tier-1 h1_bce and Tier-2 h2).
        if deadline is not None and deadline.should_stop():
            raise _DeadlineExpired("before w13c1 load")
        w13_path = opts.get("subformula_ranker_file")
        if not w13_path or not Path(w13_path).is_file():
            raise FileNotFoundError(f"live_glacier_search needs subformula_ranker_file: {w13_path}")
        self.w13 = SubformulaRankerScorer(Path(w13_path), device=device, use_amp=False, spec_batch_size=16)
        self.fast_h1 = FastW13H1Scorer(scorer=self.w13, n_threads=self.n_threads, use_mp_fallback=False)

        # 3. Load GLACIER v2 pos + neg ONCE.
        if deadline is not None and deadline.should_stop():
            raise _DeadlineExpired("before glacier load")
        pos_p = Path(opts["glacier_pos_checkpoint"]) if opts.get("glacier_pos_checkpoint") else None
        neg_p = Path(opts["glacier_neg_checkpoint"]) if opts.get("glacier_neg_checkpoint") else None
        self.glacier = _LiveGlacierScorer(
            pos_p,
            neg_p,
            device=device,
            batch_size=glacier_batch_size,
            threads=self.n_threads,
        )
        self.glacier.load_routed_spectra(Path(spectra_path), routed_mids, opts)

    def score_tier1(
        self,
        mid: str,
        smiles: Sequence[str],
        formula_strs: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(ens4_scores, h1_bce_scores)` for `smiles` against molecule `mid`."""
        n = len(smiles)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z
        spec_recs = self.spectra_by_mol.get(str(mid), [])
        h1_scores = self.fast_h1.score_candidates_h1(
            str(mid), spec_recs, smiles, list(formula_strs), infer_missing_adduct=True
        )
        q_pair = self._ens4_q.get(str(mid))
        if q_pair is None:
            ens4_scores = np.full(n, np.nan, dtype=np.float64)
        else:
            q_vecs, add_w = q_pair
            feat = self.tier1.featurize_smiles(smiles, include_compkey=False, query_fp_logits=None)
            lens, idx, cnt = feat["ens4"]
            ens4_scores = self.tier1.score_ens4_from_sparse(
                lens, idx, cnt, q_vecs, adduct_weights=add_w, pooling="weighted-mean"
            )
        return np.asarray(ens4_scores, dtype=np.float64), np.asarray(h1_scores, dtype=np.float64)

    def score_ens4_only(
        self,
        mid: str,
        smiles: Sequence[str],
    ) -> np.ndarray:
        """Return `ens4` cosine scores for `smiles` against molecule `mid` (skips `W13-C1 h1_bce`)."""
        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        q_pair = self._ens4_q.get(str(mid))
        if q_pair is None:
            return np.full(n, np.nan, dtype=np.float64)
        q_vecs, add_w = q_pair
        feat = self.tier1.featurize_smiles(smiles, include_compkey=False, query_fp_logits=None)
        lens, idx, cnt = feat["ens4"]
        ens4_scores = self.tier1.score_ens4_from_sparse(
            lens, idx, cnt, q_vecs, adduct_weights=add_w, pooling="weighted-mean"
        )
        return np.asarray(ens4_scores, dtype=np.float64)

    def score_tier2(
        self,
        mid: str,
        smiles: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(glacier_v2, w13c1_h2, w13c1_h1_bce)` for `smiles` against molecule `mid`."""
        n = len(smiles)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z
        gl_vals = self.glacier.score_query(str(mid), smiles, self.opts)
        spec_recs = self.spectra_by_mol.get(str(mid), [])
        if spec_recs:
            sc = self.w13.score_shortlist(
                mol_short=np.zeros(n, dtype=np.int64),
                smiles_short=list(smiles),
                mol_spectra={0: spec_recs},
                n_mol=1,
                per_candidate_formula=True,
                infer_missing_adduct=True,
            )
            h2_vals = np.asarray(sc["h2"], dtype=np.float64)
            h1_vals = np.asarray(sc["h1_bce"], dtype=np.float64)
        else:
            h2_vals = np.full(n, np.nan, dtype=np.float64)
            h1_vals = np.full(n, np.nan, dtype=np.float64)
        return gl_vals, h2_vals, h1_vals

    def clear_per_query_cache(self) -> None:
        if self.glacier is not None:
            self.glacier.clear_per_query_cache()
        if self.fast_h1 is not None:
            self.fast_h1.clear_per_query_cache()
            if hasattr(self.fast_h1, "_spec_cache") and isinstance(self.fast_h1._spec_cache, dict):
                self.fast_h1._spec_cache.clear()
        if self.w13 is not None and hasattr(self.w13, "_smi_cache") and isinstance(self.w13._smi_cache, dict):
            self.w13._smi_cache.clear()

    def close(self) -> None:
        self.clear_per_query_cache()
        if self.fast_h1 is not None:
            self.fast_h1.close()
        if self.glacier is not None:
            self.glacier.pos_model = None
            self.glacier.neg_model = None
        if self.tier1 is not None:
            self.tier1.encoders.clear()


# ----------------------------------------------------------------------------- Per-molecule search


def _assemble_round0_seeds(
    mid: str,
    *,
    target_formulas: Sequence[tuple[int, float]],
    parents: Sequence[Mapping[str, Any]],
    pre_rows: Sequence[Mapping[str, Any]],
    reach_rows: Sequence[Mapping[str, Any]],
    twohop_rows: Sequence[Mapping[str, Any]],
    known_by_fk: Mapping[int, frozenset[str]],
    shortlist_keys: frozenset[str],
    protected_keys: frozenset[str],
    excluded_backfill_keys: frozenset[str],
    r0_keep: int,
    max_brics_per_formula: int,
    backfill_top_shortlist: int,
    n_threads: int,
    deadline: AR.WallClockDeadlineController | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Assemble deduplicated exact-formula Round-0 novel seeds from Sources 1 + 2 + 3."""
    from pipeline.tier1_fast import mutator as T1M

    fk_meta: dict[int, tuple[int, float]] = {
        int(fk): (fr, float(llr)) for fr, (fk, llr) in enumerate(target_formulas, start=1)
    }
    target_fk_set = set(fk_meta.keys())

    # Map competition_key -> best seed dict
    seeds_by_key: dict[str, dict[str, Any]] = {}
    counts = {"brics_raw": 0, "reach_twohop_raw": 0, "backfill_raw": 0, "r0_unique": 0}
    if deadline is not None and deadline.should_stop():
        return [], counts

    def _ingest(rows: Sequence[Mapping[str, Any]], count_key: str) -> None:
        if not rows:
            return
        counts[count_key] += len(rows)
        smis = [str(r.get("smiles") or "") for r in rows]
        keys = batch_competition_keys(smis, n_threads=n_threads)
        for r, ck in zip(rows, keys):
            if not ck:
                continue
            fk = int(r["formula_key"])
            if fk not in target_fk_set:
                continue
            if ck in known_by_fk.get(fk, ()) or ck in shortlist_keys or ck in protected_keys:
                continue
            fr, llr = fk_meta[fk]
            cur = seeds_by_key.get(ck)
            if cur is None:
                seeds_by_key[ck] = {
                    "key": ck,
                    "smiles": str(r["smiles"]),
                    "formula_key": fk,
                    "formula_rank": int(r.get("formula_rank") or fr),
                    "formula_llr": float(r.get("formula_llr") if r.get("formula_llr") is not None else llr),
                    "edit_hops": float(r.get("edit_hops", 2.0)),
                    "n_routes": float(r.get("n_routes", 1.0)),
                    "parent_modcos": float(r.get("parent_modcos", 0.0)),
                    "parent_n_matched": float(r.get("parent_n_matched", 0.0)),
                    "min_parent_rank": float(r.get("min_parent_rank", 99.0)),
                    "seed_source": str(r.get("seed_source", "other")),
                    "search_round": 0,
                }
            else:
                cur["n_routes"] += float(r.get("n_routes", 1.0))
                pm = float(r.get("parent_modcos", 0.0))
                if pm > cur["parent_modcos"]:
                    cur["parent_modcos"] = pm
                pn = float(r.get("parent_n_matched", 0.0))
                if pn > cur["parent_n_matched"]:
                    cur["parent_n_matched"] = pn
                mr = float(r.get("min_parent_rank", 99.0))
                if mr < cur["min_parent_rank"]:
                    cur["min_parent_rank"] = mr
                eh = float(r.get("edit_hops", 2.0))
                if eh < cur["edit_hops"]:
                    cur["edit_hops"] = eh

    # Seed Source 1: Live Exact-Formula BRICS + Acyclic Linker 2-Piece Recombination
    brics_rows = brics_exact_formula_recombine(
        parents, target_formulas, max_per_formula=max_brics_per_formula, deadline=deadline
    )
    _ingest(brics_rows, "brics_raw")
    if deadline is not None and deadline.should_stop():
        seeds = sorted(seeds_by_key.values(), key=lambda r: (r["formula_rank"], -r["parent_modcos"], r["key"]))
        counts["r0_unique"] = len(seeds)
        return seeds, counts

    # Seed Source 2: Live 1-Hop Reach + Live 2-Hop Candidates
    src2_rows: list[dict[str, Any]] = []
    for r in reach_rows:
        if int(r.get("formula_key", -1)) in target_fk_set and r.get("smiles"):
            src2_rows.append(
                {
                    "smiles": str(r["smiles"]),
                    "formula_key": int(r["formula_key"]),
                    "formula_rank": r.get("formula_rank"),
                    "formula_llr": r.get("formula_llr"),
                    "edit_hops": float(r.get("edit_hops", 1.0)),
                    "n_routes": float(r.get("n_routes", 1.0)),
                    "parent_modcos": float(r.get("parent_modcos", 0.0)),
                    "parent_n_matched": float(r.get("parent_n_matched", 0.0)),
                    "min_parent_rank": float(r.get("min_parent_rank") or r.get("min_seed_rank") or 1.0),
                    "seed_source": "reach1hop",
                }
            )
    for r in twohop_rows:
        if int(r.get("formula_key", -1)) in target_fk_set and r.get("smiles"):
            src2_rows.append(
                {
                    "smiles": str(r["smiles"]),
                    "formula_key": int(r["formula_key"]),
                    "formula_rank": r.get("formula_rank"),
                    "formula_llr": r.get("formula_llr"),
                    "edit_hops": float(r.get("edit_hops", 2.0)),
                    "n_routes": float(r.get("n_routes", 1.0)),
                    "parent_modcos": float(r.get("parent_modcos", 0.0)),
                    "parent_n_matched": float(r.get("parent_n_matched", 0.0)),
                    "min_parent_rank": float(r.get("min_parent_rank", 1.0)),
                    "seed_source": "twohop",
                }
            )
    _ingest(src2_rows, "reach_twohop_raw")
    if deadline is not None and deadline.should_stop():
        seeds = sorted(seeds_by_key.values(), key=lambda r: (r["formula_rank"], -r["parent_modcos"], r["key"]))
        counts["r0_unique"] = len(seeds)
        return seeds, counts

    # Seed Source 3: Shortlist-Isomer Exact-Formula Unary Backfill (only if Sources 1+2 < r0_keep)
    if len(seeds_by_key) < r0_keep and pre_rows and backfill_top_shortlist > 0:
        backfill_seeds: list[tuple[str, int, int]] = []
        for rnk, r in enumerate(pre_rows, start=1):
            if len(backfill_seeds) >= backfill_top_shortlist:
                break
            k = str(r.get("key") or "")
            smi = str(r.get("smiles") or "")
            fk = int(r.get("formula_key", -1))
            if not smi or fk not in target_fk_set:
                continue
            if k in excluded_backfill_keys or k[:14] in excluded_backfill_keys:
                continue
            backfill_seeds.append((smi, fk, rnk))

        if backfill_seeds:
            mut = T1M.mutate_seeds(
                [s for s, _, _ in backfill_seeds],
                max_products_per_seed=200,
                dedup_across_seeds=True,
                sort_output=True,
                n_threads=n_threads,
            )
            bf_rows: list[dict[str, Any]] = []
            for p_smi, s_idx in zip(mut["smiles"], mut["seed_idx"].tolist()):
                _, fk, rnk = backfill_seeds[int(s_idx)]
                fr, llr = fk_meta[fk]
                bf_rows.append(
                    {
                        "smiles": p_smi,
                        "formula_key": fk,
                        "formula_rank": fr,
                        "formula_llr": llr,
                        "edit_hops": 1.0,
                        "n_routes": 1.0,
                        "parent_modcos": 0.0,
                        "parent_n_matched": 0.0,
                        "min_parent_rank": float(rnk),
                        "seed_source": "shortlist_unary_backfill",
                    }
                )
            _ingest(bf_rows, "backfill_raw")

    seeds = sorted(seeds_by_key.values(), key=lambda r: (r["formula_rank"], -r["parent_modcos"], r["key"]))
    counts["r0_unique"] = len(seeds)
    return seeds, counts


class _ChunkTimingTracker:
    """Batch-wide observed chunk-timing state shared across all molecules, rounds, and tiers."""

    def __init__(self) -> None:
        self.max_chunk_s: float = 0.0
        self.obs_s_per_cand_t1: float = 0.0
        self.obs_s_per_cand_t2: float = 0.0
        self.obs_s_per_cand_ens4: float = 0.0
        self.has_observed: bool = False
        self.has_observed_ens4: bool = False


def _get_chunk_tracker(deadline: AR.WallClockDeadlineController) -> _ChunkTimingTracker:
    tracker = getattr(deadline, "_live_chunk_tracker", None)
    if tracker is None:
        tracker = _ChunkTimingTracker()
        setattr(deadline, "_live_chunk_tracker", tracker)
    return tracker


def _size_next_chunk(
    *,
    remaining_items: int,
    chunk_size: int,
    deadline: AR.WallClockDeadlineController | None,
    is_tier1: bool,
) -> int:
    """Return bounded next chunk size `>= 1` that fits inside `deadline.remaining_seconds()`, or `0` to stop."""
    this_cs = min(max(1, int(chunk_size)), int(remaining_items))
    if deadline is None:
        return this_cs
    rem_s = deadline.remaining_seconds()
    if rem_s <= 0.0:
        return 0
    tracker = _get_chunk_tracker(deadline)
    if tracker.max_chunk_s > 0.0 and rem_s < tracker.max_chunk_s:
        return 0
    if not tracker.has_observed:
        # Cap the very first uncalibrated probe chunk so even extreme per-candidate latency cannot blow the budget.
        this_cs = min(this_cs, 4)
    tier_rate = tracker.obs_s_per_cand_t1 if is_tier1 else tracker.obs_s_per_cand_t2
    rate_s = max(deadline.effective_ms_per_cand / 1000.0, tier_rate)
    if rate_s > 0.0:
        max_fit = int(math.floor(rem_s / rate_s))
        if max_fit <= 0:
            return 0
        this_cs = min(this_cs, max_fit)
        est = max(tracker.max_chunk_s, float(this_cs) * rate_s)
        if est > rem_s:
            return 0
    return this_cs


def _record_chunk_timing(
    deadline: AR.WallClockDeadlineController | None,
    n_items: int,
    dt_s: float,
    *,
    is_tier1: bool,
) -> None:
    if deadline is None or n_items <= 0:
        return
    tracker = _get_chunk_tracker(deadline)
    tracker.has_observed = True
    dt = max(0.0, float(dt_s))
    if dt > 0.0:
        tracker.max_chunk_s = max(tracker.max_chunk_s, dt)
        inst_s = dt / float(n_items)
        if is_tier1:
            tracker.obs_s_per_cand_t1 = max(tracker.obs_s_per_cand_t1, inst_s)
        else:
            tracker.obs_s_per_cand_t2 = max(tracker.obs_s_per_cand_t2, inst_s)
        deadline.record_observation(n_items, dt)


def _score_ens4_chunked(
    scorer_bundle: Any,
    mid: str,
    smiles: Sequence[str],
    deadline: AR.WallClockDeadlineController | None = None,
    chunk_size: int = 512,
) -> tuple[np.ndarray, bool]:
    """Score `ens4`-only parent SMILES in bounded chunks that cannot overrun `deadline`."""
    n = len(smiles)
    out = np.full(n, np.nan, dtype=np.float64)
    s0 = 0
    while s0 < n:
        this_cs = min(max(1, int(chunk_size)), n - s0)
        if deadline is not None:
            rem_s = deadline.remaining_seconds()
            if rem_s <= 0.0:
                return out, True
            tracker = _get_chunk_tracker(deadline)
            if tracker.max_chunk_s > 0.0 and rem_s < tracker.max_chunk_s:
                return out, True
            if not tracker.has_observed_ens4:
                this_cs = min(this_cs, 4)
            rate_s = tracker.obs_s_per_cand_ens4
            if rate_s > 0.0:
                max_fit = int(math.floor(rem_s / rate_s))
                if max_fit <= 0:
                    return out, True
                this_cs = min(this_cs, max_fit)
                est = max(tracker.max_chunk_s, float(this_cs) * rate_s)
                if est > rem_s:
                    return out, True
        s1 = s0 + this_cs
        t0 = deadline.elapsed_seconds() if deadline is not None else 0.0
        sub = smiles[s0:s1]
        if hasattr(scorer_bundle, "score_ens4_only"):
            vals = scorer_bundle.score_ens4_only(mid, sub)
        elif hasattr(scorer_bundle, "score_tier1"):
            vals, _ = scorer_bundle.score_tier1(mid, sub, [""] * len(sub))
        else:
            vals = np.full(len(sub), np.nan, dtype=np.float64)
        out[s0:s1] = np.asarray(vals, dtype=np.float64)
        if deadline is not None:
            dt = max(0.0, float(deadline.elapsed_seconds() - t0))
            tracker = _get_chunk_tracker(deadline)
            tracker.has_observed = True
            tracker.has_observed_ens4 = True
            if dt > 0.0:
                tracker.max_chunk_s = max(tracker.max_chunk_s, dt)
                tracker.obs_s_per_cand_ens4 = max(tracker.obs_s_per_cand_ens4, dt / float(this_cs))
        s0 = s1
    return out, False


def _score_tier1_chunked(
    scorer_bundle: Any,
    mid: str,
    smiles: Sequence[str],
    formula_strs: Sequence[str],
    *,
    deadline: AR.WallClockDeadlineController | None,
    chunk_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Score Tier-1 (`ens4`, `h1_bce`) in bounded chunks, never launching a chunk expected to overrun `deadline`."""
    n = len(smiles)
    e_out = np.full(n, np.nan, dtype=np.float64)
    h_out = np.full(n, np.nan, dtype=np.float64)
    s0 = 0
    while s0 < n:
        this_cs = _size_next_chunk(remaining_items=n - s0, chunk_size=chunk_size, deadline=deadline, is_tier1=True)
        if this_cs <= 0:
            return e_out, h_out, True
        s1 = s0 + this_cs
        t0 = deadline.elapsed_seconds() if deadline is not None else 0.0
        e_c, h_c = scorer_bundle.score_tier1(mid, smiles[s0:s1], formula_strs[s0:s1])
        e_out[s0:s1] = e_c
        h_out[s0:s1] = h_c
        if deadline is not None:
            _record_chunk_timing(deadline, this_cs, deadline.elapsed_seconds() - t0, is_tier1=True)
        s0 = s1
    return e_out, h_out, False


def _score_tier2_chunked(
    scorer_bundle: Any,
    mid: str,
    smiles: Sequence[str],
    *,
    deadline: AR.WallClockDeadlineController | None,
    chunk_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """Score Tier-2 (`glacier_v2`, `w13c1_h2`, `w13c1_h1_bce`) in bounded chunks sized to remaining budget."""
    n = len(smiles)
    gl_out = np.full(n, np.nan, dtype=np.float64)
    h2_out = np.full(n, np.nan, dtype=np.float64)
    h1_out = np.full(n, np.nan, dtype=np.float64)
    scored = 0
    s0 = 0
    while s0 < n:
        this_cs = _size_next_chunk(remaining_items=n - s0, chunk_size=chunk_size, deadline=deadline, is_tier1=False)
        if this_cs <= 0:
            return gl_out, h2_out, h1_out, scored, True
        s1 = s0 + this_cs
        t0 = deadline.elapsed_seconds() if deadline is not None else 0.0
        gl_c, h2_c, h1_c = scorer_bundle.score_tier2(mid, smiles[s0:s1])
        gl_out[s0:s1] = gl_c
        h2_out[s0:s1] = h2_c
        h1_out[s0:s1] = h1_c
        scored += this_cs
        if deadline is not None:
            _record_chunk_timing(deadline, this_cs, deadline.elapsed_seconds() - t0, is_tier1=False)
        s0 = s1
    return gl_out, h2_out, h1_out, scored, False


def _search_one_molecule(
    mid: str,
    *,
    tier_name: str,
    tier_cfg: Mapping[str, Any],
    r0_keep: int,
    r1_keep: int,
    target_formulas: Sequence[tuple[int, float]],
    parents: Sequence[Mapping[str, Any]],
    pre_rows: Sequence[Mapping[str, Any]],
    reach_rows: Sequence[Mapping[str, Any]],
    twohop_rows: Sequence[Mapping[str, Any]],
    known_by_fk: Mapping[int, frozenset[str]],
    shortlist_keys: frozenset[str],
    protected_keys: frozenset[str],
    excluded_backfill_keys: frozenset[str],
    scorer_bundle: Any,
    g: Mapping[str, Any],
    n_threads: int,
    deadline: AR.WallClockDeadlineController | None = None,
    coconut_store: Any = None,
    coconut_tier_cfg: Mapping[str, Any] | None = None,
    coconut_target_formulas: Sequence[tuple[int, float]] | None = None,
    coconut_query_ms2: Sequence[tuple[np.ndarray, np.ndarray, float, str]] | None = None,
    coconut_excluded_parent_keys: frozenset[str] = frozenset(),
    coconut_excluded_candidate_keys: frozenset[str] | None = None,
    coconut_max_products: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], bool]:
    """Run Live Wide 1-Round `GLACIER v2 + W13-C1 h2` Search (`R0 -> R1`, ZERO Round-2 dilution).

    Returns `(emitted_rows, stats, hit_deadline)`.
    """
    from pipeline.tier1_fast import mutator as T1M
    from pipeline.tier1_fast.scorer import select_union_75_25

    ens4_frac = float(g["ens4_frac"])
    fw_guide = float(g["formula_weight_guide"])
    chunk_sz = max(1, int(g.get("score_chunk_size", 64)))
    top_k = int(tier_cfg["top_k"])
    parents_per_round = int(tier_cfg["parents_per_round"])
    parents_top = int(tier_cfg["parents_top"])
    use_coco = coconut_store is not None and coconut_tier_cfg is not None

    if deadline is not None and deadline.should_stop():
        empty_stats = {"r0_kept": 0, "r1_raw": 0, "r1_kept": 0, "t2_scored": 0, "emitted": 0}
        if use_coco:
            empty_stats.update(
                coconut_parents_cand=0,
                coconut_parents_scored=0,
                coconut_parents_selected=0,
                coconut_prods_raw=0,
                coconut_prods_gen=0,
                coconut_prods_t2_scored=0,
                coconut_emitted=0,
            )
        return [], empty_stats, True

    # 1. Assemble Round-0 seeds (Sources 1 + 2 + 3)
    r0_raw, stats = _assemble_round0_seeds(
        mid,
        target_formulas=target_formulas,
        parents=parents,
        pre_rows=pre_rows,
        reach_rows=reach_rows,
        twohop_rows=twohop_rows,
        known_by_fk=known_by_fk,
        shortlist_keys=shortlist_keys,
        protected_keys=protected_keys,
        excluded_backfill_keys=excluded_backfill_keys,
        r0_keep=r0_keep,
        max_brics_per_formula=int(g["max_brics_per_formula"]),
        backfill_top_shortlist=int(g["backfill_top_shortlist"]),
        n_threads=n_threads,
        deadline=deadline,
    )
    stats.update(r0_kept=0, r1_raw=0, r1_kept=0, t2_scored=0, emitted=0)
    if use_coco:
        stats.update(
            coconut_parents_cand=0,
            coconut_parents_scored=0,
            coconut_parents_selected=0,
            coconut_prods_raw=0,
            coconut_prods_gen=0,
            coconut_prods_t2_scored=0,
            coconut_emitted=0,
        )
    if not r0_raw and not use_coco:
        return [], stats, False
    if deadline is not None and deadline.should_stop():
        return [], stats, True

    # 2. Tier-1 pre-rank Round 0 (`ens4 + W13-C1 h1_bce`, `union_75_25`) in bounded chunks
    fstr_cache: dict[int, str] = {int(fk): _fstr(int(fk)) for fk, _ in target_formulas}
    if use_coco and coconut_target_formulas:
        for fk, _ in coconut_target_formulas:
            fstr_cache.setdefault(int(fk), _fstr(int(fk)))
    hit_deadline = False
    if len(r0_raw) > r0_keep:
        r0_smis = [r["smiles"] for r in r0_raw]
        r0_fstrs = [fstr_cache[int(r["formula_key"])] for r in r0_raw]
        e0, h1_0, stopped_t1 = _score_tier1_chunked(
            scorer_bundle, mid, r0_smis, r0_fstrs, deadline=deadline, chunk_size=chunk_sz
        )
        if stopped_t1:
            return [], stats, True
        sel0 = select_union_75_25(e0, h1_0, top_k=r0_keep, ens4_frac=ens4_frac)["selected"]
        r0_kept = [r0_raw[int(i)] for i in sel0]
    else:
        r0_kept = list(r0_raw)
    stats["r0_kept"] = len(r0_kept)

    # 2b. Optional opt-in unannotated COCONUT enzymatic expansion (BYPASSES Tier-1 truncation!)
    if use_coco:
        from pipeline.c3_placer.live_coconut_enz import generate_coconut_enz_candidates

        coco_forms = list(coconut_target_formulas) if coconut_target_formulas is not None else list(target_formulas)
        eff_coco_max = (
            int(coconut_tier_cfg["max_products"]) if coconut_max_products is None else int(coconut_max_products)
        )
        coco_excl_cand = (
            excluded_backfill_keys
            if coconut_excluded_candidate_keys is None
            else coconut_excluded_candidate_keys
        )
        coco_cands, coco_stats, hit_dl_coco = generate_coconut_enz_candidates(
            mid,
            store=coconut_store,
            target_formulas=coco_forms,
            query_ms2=coconut_query_ms2 or (),
            scorer_bundle=scorer_bundle,
            known_by_fk=known_by_fk,
            shortlist_keys=shortlist_keys,
            protected_keys=protected_keys,
            excluded_backfill_keys=coco_excl_cand,
            excluded_parent_keys=coconut_excluded_parent_keys | excluded_backfill_keys,
            seen_keys={r["key"] for r in r0_kept},
            top_formulas=int(coconut_tier_cfg["top_formulas"]),
            top_modcos=int(coconut_tier_cfg["top_modcos"]),
            top_ens4=int(coconut_tier_cfg["top_ens4"]),
            max_products=eff_coco_max,
            n_threads=n_threads,
            deadline=deadline,
            score_ens4_fn=_score_ens4_chunked,
        )
        stats.update(coco_stats)
        if hit_dl_coco:
            hit_deadline = True
        r0_to_score = r0_kept + coco_cands
        if not r0_to_score:
            return [], stats, hit_deadline
    else:
        r0_to_score = r0_kept

    # 3. Round-0 Tier-2 scoring (`GLACIER v2 + W13-C1 h2`) in bounded chunks
    gl0, h2_0, h1_t2_0, n_sc0, stopped_r0 = _score_tier2_chunked(
        scorer_bundle, mid, [r["smiles"] for r in r0_to_score], deadline=deadline, chunk_size=chunk_sz
    )
    stats["t2_scored"] += n_sc0
    r0_scored = r0_to_score[:n_sc0]
    if use_coco:
        stats["coconut_prods_t2_scored"] = sum(1 for r in r0_scored if r.get("seed_source") == "coconut_enz")
    for rec, gv, hv, h1v in zip(r0_scored, gl0[:n_sc0], h2_0[:n_sc0], h1_t2_0[:n_sc0]):
        rec["glacier_v2_search"] = float(gv) if math.isfinite(gv) else math.nan
        rec["w13c1_h2_search"] = float(hv) if math.isfinite(hv) else math.nan
        rec["w13c1_h1_search"] = float(h1v) if math.isfinite(h1v) else math.nan

    pool: list[dict[str, Any]] = list(r0_scored)
    seen_keys: set[str] = {r["key"] for r in r0_scored}
    if stopped_r0 or (deadline is not None and deadline.should_stop()):
        hit_deadline = True

    # 4. Round-1 expansion (ONLY 1 round — ZERO Round-2 dilution; skipped if deadline hit!)
    if not hit_deadline and r1_keep > 0 and len(r0_scored) > 0:
        guide0 = compute_guide_scores(
            gl0[:n_sc0],
            h2_0[:n_sc0],
            np.array([r["formula_llr"] for r in r0_scored], dtype=np.float64),
            formula_weight_guide=fw_guide,
        )
        parent_idxs = select_diverse_parents(
            r0_scored, guide0, parents_top=parents_top, parents_per_round=parents_per_round
        )
        sel_parents = [r0_scored[i] for i in parent_idxs]

        r1_by_key: dict[str, dict[str, Any]] = {}

        # 4a. Unary exact-formula mutations (`tier1_fast.mutator`, C++20/OpenMP or Python fallback)
        if deadline is not None and deadline.should_stop():
            hit_deadline = True
        else:
            mut = T1M.mutate_seeds(
                [p["smiles"] for p in sel_parents],
                max_products_per_seed=int(g["max_unary_per_parent"]),
                dedup_across_seeds=True,
                sort_output=True,
                n_threads=n_threads,
            )
            if mut["smiles"]:
                u_keys = batch_competition_keys(mut["smiles"], n_threads=n_threads)
                for p_smi, s_idx, ck in zip(mut["smiles"], mut["seed_idx"].tolist(), u_keys):
                    if not ck or ck in seen_keys or ck in shortlist_keys or ck in protected_keys:
                        continue
                    par = sel_parents[int(s_idx)]
                    fk = int(par["formula_key"])
                    if ck in known_by_fk.get(fk, ()):
                        continue
                    cur = r1_by_key.get(ck)
                    if cur is None:
                        r1_by_key[ck] = {
                            "key": ck,
                            "smiles": p_smi,
                            "formula_key": fk,
                            "formula_rank": int(par["formula_rank"]),
                            "formula_llr": float(par["formula_llr"]),
                            "edit_hops": min(3.0, float(par["edit_hops"]) + 1.0),
                            "n_routes": 1.0,
                            "parent_modcos": float(par["parent_modcos"]),
                            "parent_n_matched": float(par["parent_n_matched"]),
                            "min_parent_rank": float(par["min_parent_rank"]),
                            "seed_source": "r1_unary",
                            "search_round": 1,
                        }
                    else:
                        cur["n_routes"] += 1.0

        # 4b. Exact-formula genetic BRICS crossover among selected parents (grouped by formula)
        if not hit_deadline:
            by_fk_parents: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for p in sel_parents:
                by_fk_parents[int(p["formula_key"])].append(p)
            for fk, plist in by_fk_parents.items():
                if deadline is not None and deadline.should_stop():
                    hit_deadline = True
                    break
                if len(plist) < 2:
                    continue
                f_str = fstr_cache.get(fk) or _fstr(fk)
                xo = OP.crossover_exact_formula(
                    [p["smiles"] for p in plist],
                    f_str,
                    max_products=int(g["max_crossover_per_formula"]),
                )
                if not xo:
                    continue
                xo_smis = [s for s, _ in xo]
                xo_keys = batch_competition_keys(xo_smis, n_threads=n_threads)
                best_p = plist[0]
                for p_smi, ck in zip(xo_smis, xo_keys):
                    if not ck or ck in seen_keys or ck in shortlist_keys or ck in protected_keys:
                        continue
                    if ck in known_by_fk.get(fk, ()):
                        continue
                    cur = r1_by_key.get(ck)
                    if cur is None:
                        r1_by_key[ck] = {
                            "key": ck,
                            "smiles": p_smi,
                            "formula_key": fk,
                            "formula_rank": int(best_p["formula_rank"]),
                            "formula_llr": float(best_p["formula_llr"]),
                            "edit_hops": 2.0,
                            "n_routes": 1.0,
                            "parent_modcos": float(best_p["parent_modcos"]),
                            "parent_n_matched": float(best_p["parent_n_matched"]),
                            "min_parent_rank": float(best_p["min_parent_rank"]),
                            "seed_source": "r1_crossover",
                            "search_round": 1,
                        }
                    else:
                        cur["n_routes"] += 1.0

        r1_raw = sorted(r1_by_key.values(), key=lambda r: (r["formula_rank"], r["key"]))
        stats["r1_raw"] = len(r1_raw)

        if r1_raw and not hit_deadline:
            if len(r1_raw) > r1_keep:
                r1_smis = [r["smiles"] for r in r1_raw]
                r1_fstrs = [fstr_cache.get(int(r["formula_key"])) or _fstr(int(r["formula_key"])) for r in r1_raw]
                e1, h1_1, stopped_r1_t1 = _score_tier1_chunked(
                    scorer_bundle, mid, r1_smis, r1_fstrs, deadline=deadline, chunk_size=chunk_sz
                )
                if stopped_r1_t1:
                    hit_deadline = True
                    r1_kept = []
                else:
                    sel1 = select_union_75_25(e1, h1_1, top_k=r1_keep, ens4_frac=ens4_frac)["selected"]
                    r1_kept = [r1_raw[int(i)] for i in sel1]
            else:
                r1_kept = list(r1_raw)
            stats["r1_kept"] = len(r1_kept)

            if r1_kept and not hit_deadline:
                gl1, h2_1, h1_t2_1, n_sc1, stopped_r1 = _score_tier2_chunked(
                    scorer_bundle, mid, [r["smiles"] for r in r1_kept], deadline=deadline, chunk_size=chunk_sz
                )
                stats["t2_scored"] += n_sc1
                if stopped_r1:
                    hit_deadline = True
                r1_scored = r1_kept[:n_sc1]
                for rec, gv, hv, h1v in zip(r1_scored, gl1[:n_sc1], h2_1[:n_sc1], h1_t2_1[:n_sc1]):
                    rec["glacier_v2_search"] = float(gv) if math.isfinite(gv) else math.nan
                    rec["w13c1_h2_search"] = float(hv) if math.isfinite(hv) else math.nan
                    rec["w13c1_h1_search"] = float(h1v) if math.isfinite(h1v) else math.nan
                pool.extend(r1_scored)

    if not pool:
        return [], stats, hit_deadline

    # 5. Final top-K selection over combined R0 U R1 by `guide_score`
    gl_all = np.array([r["glacier_v2_search"] for r in pool], dtype=np.float64)
    h2_all = np.array([r["w13c1_h2_search"] for r in pool], dtype=np.float64)
    h1_all = np.array([r["w13c1_h1_search"] for r in pool], dtype=np.float64)
    fllr_all = np.array([r["formula_llr"] for r in pool], dtype=np.float64)
    guide_all = compute_guide_scores(gl_all, h2_all, fllr_all, formula_weight_guide=fw_guide)
    h1_z_all = zscore_1d(h1_all)

    order = np.argsort(-guide_all, kind="mergesort").tolist()
    emitted: list[dict[str, Any]] = []
    seen_emit: set[str] = set()
    for idx in order:
        if len(emitted) >= top_k:
            break
        r = pool[idx]
        if r["key"] in seen_emit:
            continue
        seen_emit.add(r["key"])
        row_out = {
            "key": str(r["key"]),
            "smiles": str(r["smiles"]),
            "formula_key": int(r["formula_key"]),
            "formula_rank": int(r["formula_rank"]),
            "formula_llr": float(r["formula_llr"]),
            "edit_hops": float(r["edit_hops"]),
            "n_routes": float(r["n_routes"]),
            "parent_modcos": float(r["parent_modcos"]),
            "parent_n_matched": float(r["parent_n_matched"]),
            "min_parent_rank": float(r["min_parent_rank"]),
            "gen_h2": float(h2_all[idx]) if math.isfinite(h2_all[idx]) else 0.0,
            "gen_h1_z": float(h1_z_all[idx]) if math.isfinite(h1_z_all[idx]) else 0.0,
            "gen_rank": len(emitted) + 1,
            "gen_score": float(guide_all[idx]),
            "search_round": int(r["search_round"]),
            "search_tier": tier_name,
            "seed_source": str(r["seed_source"]),
        }
        if r.get("operator"):
            row_out["operator"] = str(r["operator"])
        emitted.append(row_out)
    stats["emitted"] = len(emitted)
    if use_coco:
        stats["coconut_emitted"] = sum(1 for r in emitted if r.get("seed_source") == "coconut_enz")
    return emitted, stats, hit_deadline


# ----------------------------------------------------------------------------- Main plug-in entrypoint


def generate(
    gcfg: Mapping[str, Any],
    *,
    molecules: Sequence[str],
    frames: Mapping[str, Any],
    pre: Mapping[str, Sequence[Mapping[str, Any]]],
    capture: Mapping[str, Any],
    opts: Mapping[str, Any],
    spectra_path: Path,
    processes: int | None = None,
    device=None,
    log=print,
    shared_ctx: dict[str, Any] | None = None,
    plug_so_far: Mapping[str, Mapping[str, list[dict[str, Any]]]] | None = None,
    _scorer_bundle: Any = None,
    _clock: Callable[[], float] | None = None,
    _coconut_store: Any = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Plug-in generator `"other"` for `live_stage.GENERATORS`."""
    from pipeline.c3_placer import live_twohop as L2H
    from pipeline.c3_placer.live_stage import resolve_file
    from pipeline.c3_placer.parent_pool import ik14, retrieve
    from pipeline.isomer_rank.contrastive import resolve_device

    t_start = time.time()
    tm: dict[str, float] = {}
    g = {**DEFAULTS, **{k: v for k, v in gcfg.items() if not k.startswith("_")}}
    deep_cfg = _merge_tier_cfg(DEFAULTS["deep"], gcfg.get("deep"))
    std_cfg = _merge_tier_cfg(DEFAULTS["standard"], gcfg.get("standard"))
    coco_cfg = _merge_coconut_enz_cfg(gcfg.get("coconut_enz"))
    coco_enabled = bool(coco_cfg.get("enabled", False))
    base = Path(gcfg.get("_base", "."))

    # Start the monotonic deadline controller immediately at entry to cover setup, parents, and scorers.
    deadline = AR.WallClockDeadlineController(
        target_minutes=float(g["budget_minutes"]),
        hard_stop_margin_s=float(g["hard_stop_margin_s"]),
        initial_ms_per_cand=float(g["ms_per_candidate"]),
        clock=_clock if _clock is not None else time.monotonic,
    )

    # 1. Load Track O5 routing policy + route every molecule
    t0 = time.time()
    policy_path = resolve_file(g["routing_policy_file"], base)
    policy, policy_source = load_routing_policy(
        policy_path,
        policy_name=g.get("policy_name"),
        overrides={k: g.get(k) for k in ("tau_skip", "tau_deep", "skip_promoted") if k in gcfg},
    )
    mids = [str(m) for m in molecules]
    _feats, decisions = route_live_batch(mids, pre, frames, policy)

    if coco_enabled:
        deep_budget_nom = (
            int(deep_cfg["r0_keep"]) + int(coco_cfg["deep"]["max_products"]) + int(deep_cfg["r1_keep"])
        )
        std_budget_nom = (
            int(std_cfg["r0_keep"]) + int(coco_cfg["standard"]["max_products"]) + int(std_cfg["r1_keep"])
        )
    else:
        deep_budget_nom = int(deep_cfg["r0_keep"]) + int(deep_cfg["r1_keep"])
        std_budget_nom = int(std_cfg["r0_keep"]) + int(std_cfg["r1_keep"])
    tier2_mult = max(1.0, float(deep_budget_nom) / float(max(1, std_budget_nom)))
    target_min = float(g["budget_minutes"])
    setup_overhead_s = float(
        g.get("batch_setup_overhead_s", min(AR.PLANNING_BATCH_SETUP_OVERHEAD_S, max(0.0, target_min * 60.0 * 0.1)))
    )
    budget_cfg = AR.BudgetConfig(
        target_minutes=target_min,
        ms_per_candidate=float(g["ms_per_candidate"]),
        fixed_query_overhead_s=float(g["fixed_query_overhead_s"]),
        batch_setup_overhead_s=setup_overhead_s,
        tier2_multiplier=tier2_mult,
        min_cands_routed=int(g["min_cands_routed"]),
        max_cands_per_query=max(deep_budget_nom, std_budget_nom, int(g["min_cands_routed"])),
    )
    plan = AR.allocate_batch_budgets(decisions, budget_cfg)
    tm["routing"] = round(time.time() - t0, 3)

    tier_counts = {
        "SKIP": int(plan.n_skip),
        "STANDARD": int(plan.n_standard),
        "DEEP": int(plan.n_deep),
        "SHED": int(plan.n_shed),
    }

    # Priority order: DEEP before STANDARD, skip Tier 0.
    active_allocs = [
        a for a in plan.allocations if a.effective_tier != AR.TIER_SKIP and a.candidate_budget > 0
    ]
    active_allocs.sort(key=lambda a: (0 if a.effective_tier == AR.TIER_DEEP else 1, a.query_id))
    routed_mids = [a.query_id for a in active_allocs]

    if not routed_mids or deadline.should_stop():
        n_stop_init = len(routed_mids) if deadline.should_stop() else 0
        info = {
            "policy_file": str(policy_path),
            "policy_name": policy.name,
            "policy_source": policy_source,
            "molecules": len(mids),
            "tier_counts": tier_counts,
            "budget_plan": plan.summary_dict(),
            "routed_executed": 0,
            "stopped_by_deadline": n_stop_init,
            "rows": 0,
            "molecules_skipped": {},
            "timing_s": tm,
        }
        log(f"  c3_placer other (W1-A): 0 routed queries executed (routed={len(routed_mids)}, stopped={n_stop_init})")
        return {}, info

    # 2. Optional emulation exclusions (parity / Cond B eval runs only)
    emulate: dict[str, dict[str, list[str]]] = {}
    if g.get("emulate_file"):
        emulate = json.loads(resolve_file(g["emulate_file"], base).read_text())

    # 3. Parent analogues for routed molecules: reuse shared_ctx from live_twohop when available,
    #    else build ParentPool once and free immediately in finally.
    t0 = time.time()
    spectra_by_mol = L2H._spectra_records(Path(spectra_path), routed_mids) if Path(spectra_path).is_file() else {}
    excl_parent = {
        m: {ik14(k) for k in capture.get("excluded_parent_keys_by_mol", {}).get(m, ())}
        | {ik14(k) for k in emulate.get(m, {}).get("exclude_parent", ())}
        for m in routed_mids
    }
    short_ik = {
        m: (
            {ik14(k) for k in frames[m].loc[frames[m]["in_shortlist"].astype(bool), "key"].astype(str)}
            if m in frames and len(frames[m])
            else set()
        )
        for m in routed_mids
    }

    parent_top_by_mol: dict[str, list[dict[str, Any]]] = {}
    reused_parents = False
    if shared_ctx is not None and isinstance(shared_ctx.get("parent_top_by_mol"), Mapping):
        raw_top = shared_ctx["parent_top_by_mol"]
        parent_top_by_mol = {m: list(raw_top.get(m, ())) for m in routed_mids}
        reused_parents = True
    elif opts.get("deep_reach_predicted_parent_store") and capture.get("pidx") is not None and capture.get("ref") is not None:
        if not deadline.should_stop():
            max_k_parents = max(int(deep_cfg["k_parents"]), int(std_cfg["k_parents"]))
            pool = L2H._pool(opts, capture, log)
            try:
                if not deadline.should_stop():
                    parent_top_by_mol = retrieve(
                        pool,
                        {m: spectra_by_mol.get(m, []) for m in routed_mids},
                        {m: short_ik[m] | excl_parent[m] for m in routed_mids},
                        top_out=max_k_parents,
                    )
            finally:
                del pool
                L2H._POOL.clear()
    tm["parents"] = round(time.time() - t0, 3)

    # 4. Load optional CoconutEnzStore (ONLY when coconut_enz.enabled == True) and live Tier-1 + Tier-2 scorer bundle.
    if deadline.should_stop():
        info = {
            "policy_file": str(policy_path),
            "policy_name": policy.name,
            "policy_source": policy_source,
            "molecules": len(mids),
            "tier_counts": tier_counts,
            "budget_plan": plan.summary_dict(),
            "reused_parent_retrieval": reused_parents,
            "routed_executed": 0,
            "stopped_by_deadline": len(active_allocs),
            "rows": 0,
            "counts": {},
            "emulation": bool(emulate),
            "molecules_skipped": {},
            "effective_ms_per_cand": round(deadline.effective_ms_per_cand, 3),
            "timing_s": tm,
        }
        return {}, info

    coconut_store = None
    owns_coco_store = False
    coco_store_path: Path | None = None
    coco_extra_store_path: Path | None = None
    coco_n_coconut_parents = 0
    coco_n_extra_parents = 0
    coco_n_total_parents = 0
    query_ms2_by_mol: dict[str, list[tuple[np.ndarray, np.ndarray, float, str]]] = {}
    if coco_enabled:
        from pipeline.c3_placer import live_coconut_enz as LCE

        t_coco = time.time()
        coco_fail_open = bool(coco_cfg.get("fail_open", False))
        coco_use_cache = bool(coco_cfg.get("cache_store", True))
        try:
            if _coconut_store is not None:
                coconut_store = _coconut_store
                coco_store_path = getattr(_coconut_store, "path", None)
                coco_extra_store_path = getattr(_coconut_store, "extra_path", None)
            else:
                coco_store_path = LCE.resolve_coconut_store_path(
                    coco_cfg.get("store_file"), opts=opts, base=base
                )
                extra_ref = coco_cfg.get("extra_store_file")
                if extra_ref:
                    try:
                        coco_extra_store_path = LCE.resolve_extra_parent_store_path(extra_ref, base=base)
                    except (FileNotFoundError, OSError) as exc:
                        if not coco_fail_open:
                            raise
                        log(f"  c3_placer other (W1-A): WARNING coconut_enz extra_store_file fail-open ({exc})")
                        coco_extra_store_path = None
                coconut_store = LCE.get_coconut_enz_store(
                    coco_store_path,
                    extra_store_path=coco_extra_store_path,
                    should_stop=deadline.should_stop,
                    use_cache=coco_use_cache,
                )
                owns_coco_store = not coco_use_cache
            coco_n_coconut_parents = int(getattr(coconut_store, "n_coconut_parents", coconut_store.n_parents))
            coco_n_extra_parents = int(getattr(coconut_store, "n_extra_parents", 0))
            coco_n_total_parents = int(getattr(coconut_store, "n_total_parents", coconut_store.n_parents))
            query_ms2_by_mol = LCE.extract_query_ms2_from_records(spectra_by_mol)
        except TimeoutError:
            tm["coconut_load"] = round(time.time() - t_coco, 3)
            info = {
                "policy_file": str(policy_path),
                "policy_name": policy.name,
                "policy_source": policy_source,
                "molecules": len(mids),
                "tier_counts": tier_counts,
                "budget_plan": plan.summary_dict(),
                "reused_parent_retrieval": reused_parents,
                "routed_executed": 0,
                "stopped_by_deadline": len(active_allocs),
                "rows": 0,
                "counts": {},
                "emulation": bool(emulate),
                "molecules_skipped": {},
                "effective_ms_per_cand": round(deadline.effective_ms_per_cand, 3),
                "coconut_enz_enabled": True,
                "timing_s": tm,
            }
            return {}, info
        except (FileNotFoundError, OSError) as exc:
            if not coco_fail_open:
                raise
            log(f"  c3_placer other (W1-A): WARNING coconut_enz fail-open ({exc}); continuing without coconut_enz")
            coconut_store = None
            coco_enabled = False
        tm["coconut_load"] = round(time.time() - t_coco, 3)

    n_threads = max(1, int(processes or 4))
    eff_device = resolve_device(str(device) if device is not None else "auto")
    protected_keys = _load_protected_keys()
    idx = capture.get("idx")
    known_cache: dict[int, frozenset[str]] = {}
    novels_reach = capture.get("novels_ready_by_mol") or {}
    twohop_by_mol = (plug_so_far or {}).get("twohop") or {}

    t0 = time.time()
    owns_bundle = _scorer_bundle is None
    try:
        bundle = (
            _LiveTier1AndTier2Bundle(
                routed_mids=routed_mids,
                spectra_path=Path(spectra_path),
                spectra_by_mol=spectra_by_mol,
                opts=opts,
                device=eff_device,
                n_threads=n_threads,
                glacier_batch_size=int(g["glacier_batch_size"]),
                base=base,
                deadline=deadline,
            )
            if owns_bundle
            else _scorer_bundle
        )
    except _DeadlineExpired:
        if owns_coco_store and coconut_store is not None and hasattr(coconut_store, "close"):
            coconut_store.close()
        tm["load_scorers"] = round(time.time() - t0, 3)
        info = {
            "policy_file": str(policy_path),
            "policy_name": policy.name,
            "policy_source": policy_source,
            "molecules": len(mids),
            "tier_counts": tier_counts,
            "budget_plan": plan.summary_dict(),
            "reused_parent_retrieval": reused_parents,
            "routed_executed": 0,
            "stopped_by_deadline": len(active_allocs),
            "rows": 0,
            "counts": {},
            "emulation": bool(emulate),
            "molecules_skipped": {},
            "effective_ms_per_cand": round(deadline.effective_ms_per_cand, 3),
            "timing_s": tm,
        }
        if coco_enabled:
            info["coconut_enz_enabled"] = True
        return {}, info
    tm["load_scorers"] = round(time.time() - t0, 3)

    out: dict[str, list[dict[str, Any]]] = {}
    skipped: dict[str, str] = {}
    agg_stats: dict[str, int] = defaultdict(int)
    n_executed = 0
    n_stopped_deadline = 0
    t_search = time.time()

    try:
        routed_remaining = len(active_allocs)
        for alloc in active_allocs:
            mid = alloc.query_id
            if deadline.should_stop():
                n_stopped_deadline += 1
                routed_remaining = max(0, routed_remaining - 1)
                continue

            q_cap = deadline.cap_candidates_for_query(
                alloc.candidate_budget,
                fixed_query_overhead_s=float(g["fixed_query_overhead_s"]),
                remaining_routed_queries=max(1, routed_remaining),
            )
            if q_cap <= 0:
                n_stopped_deadline += 1
                routed_remaining = max(0, routed_remaining - 1)
                continue

            tcfg = deep_cfg if alloc.effective_tier == AR.TIER_DEEP else std_cfg
            tname = AR.TIER_NAMES[alloc.effective_tier]
            nom_r0 = int(tcfg["r0_keep"])
            nom_r1 = int(tcfg["r1_keep"])
            if coco_enabled:
                coco_tcfg = coco_cfg["deep"] if alloc.effective_tier == AR.TIER_DEEP else coco_cfg["standard"]
                nom_coco = int(coco_tcfg["max_products"])
                nom_tot = max(1, nom_r0 + nom_coco + nom_r1)
                scale = min(1.0, float(q_cap) / float(nom_tot))
                eff_r0 = max(1, int(math.floor(nom_r0 * scale)))
                eff_coco = max(0, min(nom_coco, int(math.floor(nom_coco * scale)), int(q_cap) - eff_r0))
                eff_r1 = max(0, min(nom_r1, int(q_cap) - eff_r0 - eff_coco))
            else:
                coco_tcfg = None
                eff_coco = None
                nom_tot = max(1, nom_r0 + nom_r1)
                scale = min(1.0, float(q_cap) / float(nom_tot))
                eff_r0 = max(1, int(math.floor(nom_r0 * scale)))
                eff_r1 = max(0, min(nom_r1, int(q_cap) - eff_r0))

            q_t0 = deadline.elapsed_seconds()
            try:
                df = frames.get(mid)
                target_formulas = blind_top_k(df, int(tcfg["top_formulas"]))
                if not target_formulas:
                    routed_remaining = max(0, routed_remaining - 1)
                    continue
                coco_target_formulas = (
                    blind_top_k(df, int(coco_tcfg["top_formulas"])) if coco_enabled and coco_tcfg is not None else None
                )

                deleted = set(emulate.get(mid, {}).get("delete_known", ()))
                excl_bf = frozenset(
                    deleted
                    | set(emulate.get(mid, {}).get("exclude_parent", ()))
                    | {ik14(k) for k in emulate.get(mid, {}).get("exclude_parent", ())}
                )
                eff_known: dict[int, frozenset[str]] = {}
                all_fks = [fk for fk, _ in target_formulas]
                if coco_target_formulas:
                    all_fks.extend(fk for fk, _ in coco_target_formulas)
                for fk in dict.fromkeys(all_fks):
                    if fk not in known_cache:
                        if idx is not None:
                            known_cache[fk] = frozenset(idx.entries(fk)["key"].to_pylist())
                        else:
                            known_cache[fk] = frozenset()
                    eff_known[fk] = (known_cache[fk] - deleted) if (deleted & known_cache[fk]) else known_cache[fk]

                shortlist_keys = (
                    frozenset(df["key"].astype(str).tolist()) - deleted
                    if df is not None and len(df)
                    else frozenset()
                )
                raw_pars = parent_top_by_mol.get(mid, [])
                parents = L2H.condition_parents(raw_pars, short_ik[mid] | excl_parent[mid], int(tcfg["k_parents"]))

                search_kw: dict[str, Any] = {}
                if coco_enabled and coconut_store is not None and coco_tcfg is not None:
                    del_norm = deleted | {ik14(k) for k in deleted}
                    coco_excl_parent = frozenset(excl_parent[mid] | excl_bf | del_norm)
                    coco_excl_cand = frozenset(
                        (excl_bf - del_norm) | set(emulate.get(mid, {}).get("exclude_candidate", ()))
                    )
                    search_kw.update(
                        coconut_store=coconut_store,
                        coconut_tier_cfg=coco_tcfg,
                        coconut_target_formulas=coco_target_formulas,
                        coconut_query_ms2=query_ms2_by_mol.get(mid, ()),
                        coconut_excluded_parent_keys=coco_excl_parent,
                        coconut_excluded_candidate_keys=coco_excl_cand,
                        coconut_max_products=eff_coco,
                    )

                rows, q_stats, hit_dl = _search_one_molecule(
                    mid,
                    tier_name=tname,
                    tier_cfg=tcfg,
                    r0_keep=eff_r0,
                    r1_keep=eff_r1,
                    target_formulas=target_formulas,
                    parents=parents,
                    pre_rows=pre.get(mid, ()),
                    reach_rows=novels_reach.get(mid, ()),
                    twohop_rows=twohop_by_mol.get(mid, ()),
                    known_by_fk=eff_known,
                    shortlist_keys=shortlist_keys,
                    protected_keys=protected_keys,
                    excluded_backfill_keys=excl_bf,
                    scorer_bundle=bundle,
                    g=g,
                    n_threads=n_threads,
                    deadline=deadline,
                    **search_kw,
                )
                if rows:
                    out[mid] = rows
                for k, v in q_stats.items():
                    agg_stats[k] += int(v)
                n_executed += 1
                if hit_dl:
                    n_stopped_deadline += 1
            except Exception as e:  # noqa: BLE001 - per-molecule fail-closed isolation
                skipped[mid] = f"{type(e).__name__}: {e}"
            finally:
                if hasattr(bundle, "clear_per_query_cache"):
                    bundle.clear_per_query_cache()
                routed_remaining = max(0, routed_remaining - 1)
    finally:
        known_cache.clear()
        if owns_coco_store and coconut_store is not None and hasattr(coconut_store, "close"):
            coconut_store.close()
        del coconut_store
        if owns_bundle and hasattr(bundle, "close"):
            bundle.close()
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tm["search"] = round(time.time() - t_search, 3)
    tm["total"] = round(time.time() - t_start, 3)

    info: dict[str, Any] = {
        "policy_file": str(policy_path),
        "policy_name": policy.name,
        "policy_source": policy_source,
        "molecules": len(mids),
        "tier_counts": tier_counts,
        "budget_plan": plan.summary_dict(),
        "reused_parent_retrieval": reused_parents,
        "routed_executed": n_executed,
        "stopped_by_deadline": n_stopped_deadline,
        "rows": int(sum(len(v) for v in out.values())),
        "counts": dict(agg_stats),
        "emulation": bool(emulate),
        "molecules_skipped": skipped,
        "effective_ms_per_cand": round(deadline.effective_ms_per_cand, 3),
        "timing_s": tm,
    }
    if coco_enabled:
        info["coconut_enz_enabled"] = True
        if coco_store_path is not None:
            info["coconut_store_file"] = str(coco_store_path)
        if coco_extra_store_path is not None:
            info["coconut_extra_store_file"] = str(coco_extra_store_path)
        info["coconut_telemetry"] = {
            "n_coconut_parents": coco_n_coconut_parents,
            "n_extra_parents": coco_n_extra_parents,
            "n_total_parents": coco_n_total_parents,
            "coconut_parents_scored": int(agg_stats.get("coconut_parents_scored", 0)),
            "coconut_prods_gen": int(agg_stats.get("coconut_prods_gen", 0)),
            "coconut_prods_t2_scored": int(agg_stats.get("coconut_prods_t2_scored", 0)),
            "coconut_emitted": int(agg_stats.get("coconut_emitted", 0)),
        }
    for m, why in list(skipped.items())[:5]:
        log(f"  c3_placer other (W1-A): WARNING molecule {m} skipped ({why})")
    log(
        f"  c3_placer other (W1-A): {info['rows']} rows for {len(out)}/{n_executed} routed molecules "
        f"(tiers={tier_counts}, stopped={n_stopped_deadline}, counts={dict(agg_stats)}); {tm}"
    )
    return out, info
