"""Unified Track 2 / Track 3.5 deeper reach stage & zero-harm allocator (`deep_reach_stage.py`).

Combines three complementary novel-candidate sources inside ONE `kmax <= 2` zero-prior
allocator on top of `wave_d_s4_t1a` (`0.486`):
  1. `vnp_1step`  — Track 2A 1-step parent-grounded virtual NPs (`F_query = F_parent + ΔF`)
  2. `vnp_2step`  — 2-step parent-grounded biosynthetic chains (`F_query = F_parent + ΔF_1 + ΔF_2`)
  3. `regio_swap` — Scaffold-preserving `ΔF = 0` regioisomer + paired substituent-swap expansion

Hard zero-harm invariants enforced unconditionally (per `pipeline/docs/graveyard.jsonl`):
  - `1 <= kmax <= 2` (`mean_gen_in_top25 <= 2.0`).
  - Places `1 .. protect_top_m` (`protect_top_m >= 2`) AND all library-promoted knowns
    (`promoted=True`) are unconditionally protected -> `H_top1 == 0.0000` guaranteed.
  - ZERO database prior, ZERO parent prior, ZERO NP_Score on generated candidates (`prior = 0.0`).
  - `parent_modcos`, `route_weight`, and `multi_source_bonus` are used STRICTLY to order
    eligible generated candidates among themselves, NEVER for placement against known candidates.
  - Placement among unpromoted knowns at ranks >= `min_place` uses pure zero-prior spectral
    insertion (`sp_plus_f > known_sp_plus_f + sp_slot_margin`; known wins ties).

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import INDEX_DIR, Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import combiner, contrastive, scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

CUT = 25
LOG2 = math.log(2.0)
MAX_TRACK2_KMAX = 2
MIN_TRACK2_PROTECT_TOP_M = 2
MIN_TRACK2_PLACE = 3
LOCAL_SCORE_CAP = 10_000


@dataclass(frozen=True)
class UnifiedAdmissionPolicy:
    """Zero-harm unified allocator policy across `vnp_1step`, `vnp_2step`, and `regio_swap`."""
    kmax: int = 2
    protect_top_m: int = 2
    min_place: int = 4  # 1-based; >= 3 protects Rank 1 & Rank 2 unconditionally
    protect_library_hits: bool = True

    # Source enablement flags
    enable_vnp1: bool = True
    enable_vnp2: bool = True
    enable_regio: bool = True

    # Per-source admission gates (evaluated on raw zero-prior `sp_plus_f` vs `max_known_sp_top5`)
    min_vnp1_modcos: float = 0.65
    min_vnp1_matched: int = 2
    vnp1_sp_margin: float = -2.0

    min_vnp2_modcos: float = 0.68
    min_vnp2_matched: int = 2
    vnp2_sp_margin: float = -1.0

    # Tighter gate on regio_swap to prevent PubChem-only drag
    regio_sp_margin: float = 1.5
    regio_min_routes: int = 1

    # Pure zero-prior spectral insertion margin vs known unpromoted slots
    sp_slot_margin: float = 1.0

    # Intra-generated ordering weights ONLY (NEVER used against known candidates!)
    modcos_tier_weight: float = 6.0
    route_weight: float = 0.5
    multi_source_bonus: float = 1.0

    def validate(self) -> None:
        if isinstance(self.kmax, bool) or not (1 <= int(self.kmax) <= MAX_TRACK2_KMAX):
            raise ValueError(f"kmax must be in [1, {MAX_TRACK2_KMAX}], got {self.kmax!r}")
        if isinstance(self.protect_top_m, bool) or int(self.protect_top_m) < MIN_TRACK2_PROTECT_TOP_M:
            raise ValueError(f"protect_top_m must be >= {MIN_TRACK2_PROTECT_TOP_M}, got {self.protect_top_m!r}")
        if isinstance(self.min_place, bool) or int(self.min_place) < MIN_TRACK2_PLACE:
            raise ValueError(f"min_place must be >= {MIN_TRACK2_PLACE}, got {self.min_place!r}")
        if not (0.0 <= float(self.min_vnp1_modcos) <= 1.0):
            raise ValueError(f"min_vnp1_modcos out of [0, 1]: {self.min_vnp1_modcos!r}")
        if not (0.0 <= float(self.min_vnp2_modcos) <= 1.0):
            raise ValueError(f"min_vnp2_modcos out of [0, 1]: {self.min_vnp2_modcos!r}")
        for name, val in (
            ("vnp1_sp_margin", self.vnp1_sp_margin),
            ("vnp2_sp_margin", self.vnp2_sp_margin),
            ("regio_sp_margin", self.regio_sp_margin),
            ("sp_slot_margin", self.sp_slot_margin),
            ("modcos_tier_weight", self.modcos_tier_weight),
            ("route_weight", self.route_weight),
            ("multi_source_bonus", self.multi_source_bonus),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if float(self.modcos_tier_weight) < 0.0 or float(self.route_weight) < 0.0 or float(self.multi_source_bonus) < 0.0:
            raise ValueError("intra-generated ordering weights must be >= 0.0")


def known_pure_sp_plus_f(row: Mapping[str, Any]) -> float:
    """Exact pure zero-prior neural spectral + formula score for a known `wave_d_s4_t1a` row.

    Matches `combiner_v2`'s `new_sp + formula_llr` to `1.4e-14` (subtracting `fragment` and `analogue`
    from `spectral` when present so known and novel candidates are compared on identical channels).
    """
    if "sp_plus_f" in row and row["sp_plus_f"] is not None:
        v = float(row["sp_plus_f"])
        if math.isfinite(v):
            return v
    sp = float(row.get("spectral", 0.0) or 0.0)
    frag = float(row.get("fragment", 0.0) or 0.0)
    ana = float(row.get("analogue", 0.0) or 0.0)
    fm = float(row.get("formula", 0.0) or 0.0)
    return (sp - frag - ana) + fm


def admit_unified_candidates(
    known_rows: Sequence[Mapping[str, Any]],
    novel_rows: Sequence[Mapping[str, Any]],
    policy: UnifiedAdmissionPolicy,
    *,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
    """Admit up to `policy.kmax` (<= 2) novel candidates from the unified 3-source pool.

    Enforces all Track 2 / graveyard zero-harm invariants:
      1. Places `1..max(protect_top_m, min_place - 1)` AND all library-promoted knowns are NEVER displaced.
      2. At most `policy.kmax` (<= 2) generated candidates appear in the top `top_k`.
      3. Generated candidates carry `prior = 0.0`, `is_generated = True`, `promoted = False`.
      4. `parent_modcos`, `route_weight`, and `multi_source_bonus` are used STRICTLY to order
         eligible generated candidates among themselves, NEVER for placement against known candidates.
      5. Placement against unpromoted knowns uses pure zero-prior `sp_plus_f > known_sp + sp_slot_margin`
         (known wins ties).
    """
    policy.validate()
    if not known_rows:
        return []

    known_list: list[dict[str, Any]] = []
    known_sp_list: list[float] = []
    for r in known_rows:
        rec = dict(r)
        rec["key"] = str(rec["key"])
        rec["is_generated"] = False
        rec["promoted"] = bool(rec.get("promoted", False))
        rec.setdefault("source", "index")
        sp_k = known_pure_sp_plus_f(rec)
        known_list.append(rec)
        known_sp_list.append(sp_k)

    if not novel_rows:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    # Reference pure-spectral ceiling from known top-5 (zero database prior!)
    fin_top5 = [x for x in known_sp_list[:5] if math.isfinite(x)]
    fin_all = [x for x in known_sp_list if math.isfinite(x)]
    ref_sp_top5 = max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0)
    max_known_sp = max(fin_all) if fin_all else 0.0

    known_keys = {r["key"] for r in known_list}
    seen_gen_keys: set[str] = set()
    eligible: list[tuple[float, float, str, dict[str, Any]]] = []

    for g in novel_rows:
        gk = str(g["key"])
        if gk in known_keys or gk in seen_gen_keys:
            continue
        sp_v = float(g.get("sp_plus_f", np.nan))
        if not math.isfinite(sp_v):
            continue

        has_v1 = bool(g.get("has_vnp1", False)) or bool(g.get("has_glyco_parent", False)) or bool(g.get("has_mmp_parent", False))
        has_v2 = bool(g.get("has_vnp2", False))
        has_rg = bool(g.get("has_regio", False)) or bool(g.get("has_glyco_core", False)) or bool(g.get("has_mmp_seed", False))
        modcos = max(float(g.get("parent_modcos", 0.0) or 0.0), float(g.get("mmp_parent_modcos", 0.0) or 0.0))
        n_mp = int(g.get("parent_n_matched", 0) or g.get("matched_peaks", 0) or 0)
        n_rt = int(g.get("n_routes", 1) or 1)
        n_src = int(has_v1) + int(has_v2) + int(has_rg)

        # Source-specific precision admission gate (zero route/modcos boost vs knowns!)
        pass_v1 = (
            policy.enable_vnp1
            and has_v1
            and modcos >= policy.min_vnp1_modcos
            and n_mp >= policy.min_vnp1_matched
            and (not fin_all or sp_v >= max_known_sp + policy.vnp1_sp_margin)
        )
        pass_v2 = (
            policy.enable_vnp2
            and has_v2
            and modcos >= policy.min_vnp2_modcos
            and n_mp >= policy.min_vnp2_matched
            and (not fin_all or sp_v >= max_known_sp + policy.vnp2_sp_margin)
        )
        pass_rg = (
            policy.enable_regio
            and has_rg
            and n_rt >= policy.regio_min_routes
            and (not fin_top5 or sp_v >= ref_sp_top5 + policy.regio_sp_margin)
        )
        if not (pass_v1 or pass_v2 or pass_rg):
            continue

        seen_gen_keys.add(gk)

        # Intra-generated ordering ONLY (NEVER compared against knowns!)
        tier_score = (
            sp_v
            + (policy.modcos_tier_weight * modcos if (pass_v1 or pass_v2) else 0.0)
            + policy.route_weight * (math.log1p(n_rt) - LOG2)
            + (policy.multi_source_bonus if n_src >= 2 else 0.0)
        )

        # Determine primary winning source tag
        if pass_v1 and pass_rg:
            src_tag = "deep_reach_v1_regio"
        elif pass_v1:
            src_tag = "deep_reach_vnp1"
        elif pass_v2:
            src_tag = "deep_reach_vnp2"
        else:
            src_tag = "deep_reach_regio"

        rec_g = {
            "molecule_id": str(g.get("molecule_id", known_list[0].get("molecule_id", ""))),
            "key": gk,
            "smiles": str(g.get("smiles", "")),
            "formula_key": int(g.get("formula_key", 0)),
            "formula_rank": int(g.get("formula_rank", 1)),
            "score": sp_v,           # strictly raw pure zero-prior sp_plus_f
            "prior": 0.0,            # ZERO database/parent prior!
            "formula": float(g.get("formula", 0.0) or 0.0),
            "spectral": float(g.get("sp_neural", sp_v)),
            "fragment": 0.0,
            "analogue": 0.0,
            "library_cosine": np.nan,
            "library_spectra": 0,
            "promoted": False,
            "source": src_tag,
            "is_generated": True,
            "simulated": float(g.get("glacier_v2", np.nan)),
            "parent_modcos": modcos,
            "n_routes": n_rt,
            "best_reaction": str(g.get("best_reaction", "")),
            "_sp_raw": sp_v,
        }
        eligible.append((tier_score, sp_v, gk, rec_g))

    if not eligible:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    eligible.sort(key=lambda x: (-x[0], -x[1], x[2]))
    chosen = [x[3] for x in eligible[: int(policy.kmax)]]

    # Partition known candidates: protected prefix + library-promoted hits stay untouched
    min_idx = max(int(policy.protect_top_m), int(policy.min_place) - 1)
    head = known_list[:min_idx]
    rem = list(zip(known_list[min_idx:], known_sp_list[min_idx:]))
    if policy.protect_library_hits:
        k_prom = [r for r, _ in rem if r["promoted"]]
        rem_unp = [(r, sp_k) for r, sp_k in rem if not r["promoted"]]
    else:
        k_prom = []
        rem_unp = rem

    # Pure zero-prior spectral_insert: insert chosen generated candidate ahead of unpromoted known `k`
    # ONLY when raw `sp_plus_f > k_sp + sp_slot_margin` (known wins ties; zero modcos/route boost!).
    # Chosen generated candidates are ordered by raw sp_raw desc for insertion so monotonicity holds.
    chosen_ins = sorted(chosen, key=lambda d: (-d["_sp_raw"], d["key"]))
    tail: list[dict[str, Any]] = []
    gi = 0
    ki = 0
    n_g = len(chosen_ins)
    n_k = len(rem_unp)
    margin = float(policy.sp_slot_margin)
    while gi < n_g and ki < n_k:
        g_sp = float(chosen_ins[gi]["_sp_raw"])
        k_sp = float(rem_unp[ki][1])
        if g_sp > k_sp + margin:
            item_g = dict(chosen_ins[gi])
            item_g.pop("_sp_raw", None)
            tail.append(item_g)
            gi += 1
        else:
            tail.append(rem_unp[ki][0])
            ki += 1
    while ki < n_k:
        tail.append(rem_unp[ki][0])
        ki += 1
    # If room remains under top_k, append remaining chosen generated candidates at the tail
    while gi < n_g and (len(head) + len(k_prom) + len(tail)) < top_k:
        item_g = dict(chosen_ins[gi])
        item_g.pop("_sp_raw", None)
        tail.append(item_g)
        gi += 1

    merged = (head + k_prom + tail)[:top_k]
    for rnk, item in enumerate(merged, 1):
        item["rank"] = rnk
    return merged


# ---------------------------------------------------------------------------
# Fast Stage-1 Contrastive Pre-Filter (`ens4_AB_ema`) for `regio_swap`
# ---------------------------------------------------------------------------

def prefilter_regio_with_ens4(
    ds: str,
    mols: Sequence[str],
    regio_by_mol: Mapping[str, list[dict[str, Any]]],
    spectra_path: Path,
    rk_stats: Sequence[Mapping[str, Any]] | None,
    max_known_rk_by_mol: Mapping[str, float],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_keep_per_mol: int = 2,
    min_rk_vs_known_top: float = -0.015,
    route_prefilter_weight: float = 0.015,
    ens4_cache: dict[tuple[str, str], float] | None = None,
    exact_key_cache: dict[tuple[str, int], str | None] | None = None,
    cfg: combiner.Configuration | None = None,
    ranker: Any = None,
    threads: int | None = None,
    processes: int = 7,
    multispec_pool_mode: str | None = None,
    log=print,
) -> dict[str, list[dict[str, Any]]]:
    """Pre-filter `regio_swap` candidates using `ens4_AB_ema` contrastive ranker + exact-key verification.

    Uses optional cross-mode/cross-condition `ens4_cache` and `exact_key_cache` so repeated
    `(mol_id, smiles)` pairs across `(noref/twins, Cond A/B)` are scored and tautomer-canonicalized
    only ONCE per dataset.
    """
    from pipeline.isomer_rank.stage import read_spectra
    import torch

    t0 = time.time()
    flat_rows: list[dict[str, Any]] = []
    mol_to_idx = {str(m): i for i, m in enumerate(mols)}
    for mid in mols:
        m = str(mid)
        for r in regio_by_mol.get(m, ()):
            flat_rows.append(r)

    if not flat_rows:
        return {str(m): [] for m in mols}

    if ens4_cache is None:
        ens4_cache = {}
    if exact_key_cache is None:
        exact_key_cache = {}

    # Score ONLY cache-miss (mol_id, smiles) pairs with ens4_AB_ema (or runtime cfg.ranker)
    miss_rows = [r for r in flat_rows if (str(r["molecule_id"]), str(r["smiles"])) not in ens4_cache]
    if miss_rows:
        vmol = np.array([mol_to_idx[str(r["molecule_id"])] for r in miss_rows], dtype=np.int64)
        vsmis = [str(r["smiles"]) for r in miss_rows]
        uniq_smis, inv_codes = np.unique(np.asarray(vsmis, dtype=object), return_inverse=True)
        uniq_list = uniq_smis.tolist()

        n_threads = threads if threads is not None else min(7, max(1, processes))
        torch.set_num_threads(max(1, int(n_threads)))
        spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

        mp = contrastive.lse_v1_params(multispec_pool_mode)
        if cfg is not None and cfg.ranker and cfg.ranker.get("ranker_files"):
            folder = scorers.checkpoint_folder(ranker)
            rk_files = list(cfg.ranker["ranker_files"])
            rk_shas = list(cfg.ranker.get("ranker_sha256s") or [None] * len(rk_files))
            aw_table = (
                contrastive.resolve_adduct_weights(mp["adduct_weights"])
                if mp["active"]
                else (
                    contrastive.resolve_adduct_weights(cfg.ranker["adduct_weights"])
                    if cfg.ranker.get("adduct_weights")
                    else "formate_equal"
                )
            )
            pooling = cfg.ranker.get("pooling") or "weighted-mean"
            inst_ov = cfg.ranker.get("instrument_override")
            eff_lse_tau = cfg.ranker.get("lse_tau") if cfg.ranker.get("lse_tau") is not None else mp["ens4_tau"]
            eff_default_aw = (
                cfg.ranker.get("unknown_adduct_weight")
                if cfg.ranker.get("unknown_adduct_weight") is not None
                else (mp["unknown_adduct_weight"] if mp["active"] else None)
            )
            rk_models = [
                contrastive.Ranker(
                    scorers.resolve_ranker_checkpoint(fn, folder),
                    threads=n_threads,
                    expected_sha256=sha,
                    log=lambda *_: None,
                )
                for fn, sha in zip(rk_files, rk_shas)
            ]
        else:
            w_ship = combiner.resolve(VNS.ENS4_WEIGHT_SET)
            rk_files = list(w_ship["ranker_files"])
            folder = scorers.checkpoint_folder(ranker) if ranker is not None else None
            rk_paths = [scorers.resolve_ranker_checkpoint(fn, folder) for fn in rk_files]
            aw_table = mp["adduct_weights"] if mp["active"] else "formate_equal"
            pooling = "weighted-mean"
            inst_ov = None
            eff_lse_tau = mp["ens4_tau"]
            eff_default_aw = mp["unknown_adduct_weight"] if mp["active"] else None
            rk_models = [contrastive.Ranker(p, threads=min(6, max(1, n_threads)), log=lambda *_: None) for p in rk_paths]

        rk_res = contrastive.cosines_of_several(
            rk_models,
            vmol,
            inv_codes.astype(np.int64),
            lambda codes: [uniq_list[int(c)] for c in codes],
            spec_rk,
            len(mols),
            weights=aw_table,
            processes=processes,
            pooling=pooling,
            instrument_override=inst_ov,
            lse_tau=eff_lse_tau,
            default_adduct_weight=eff_default_aw,
            log=lambda *_: None,
        )
        cos_parts = [np.asarray(r["cosine"], np.float64) for r in rk_res]
        had_cuda = any(getattr(m, "_is_cuda", False) for m in rk_models)
        del rk_models
        if had_cuda:
            torch.cuda.empty_cache()
        if rk_stats is not None:
            rk_z_miss = VNS._map_virtual_ranker_zscore(cos_parts, vmol, rk_stats)
        else:
            rk_z_miss = np.mean(np.stack(cos_parts, axis=0), axis=0)
        for r, rz in zip(miss_rows, rk_z_miss):
            ens4_cache[(str(r["molecule_id"]), str(r["smiles"]))] = float(rz)

    # Group by molecule, filter by `rk_z >= max_known_rk + min_rk_vs_known_top`, buffer top `max_keep + 1`
    by_mol_scored: dict[str, list[tuple[float, dict[str, Any]]]] = {str(m): [] for m in mols}
    for r in flat_rows:
        mid = str(r["molecule_id"])
        rz = ens4_cache.get((mid, str(r["smiles"])), float("nan"))
        if not math.isfinite(rz):
            continue
        k_top = max_known_rk_by_mol.get(mid, -1e9)
        if k_top > -1e8 and rz < k_top + min_rk_vs_known_top:
            continue
        n_rt = int(r.get("n_routes", 1) or 1)
        pf_score = rz + route_prefilter_weight * (math.log1p(n_rt) - LOG2)
        rc = dict(r)
        rc["ens4_rk_z"] = rz
        by_mol_scored[mid].append((pf_score, rc))

    # Buffer top `max_keep + 1` per molecule for LPT exact competition_key verification
    buf_by_mol: dict[str, list[dict[str, Any]]] = {}
    pairs_to_verify: list[tuple[str, int]] = []
    needed_fkeys: set[int] = set()
    for mid, items in by_mol_scored.items():
        if not items:
            buf_by_mol[mid] = []
            continue
        items.sort(key=lambda x: (-x[0], x[1]["key"]))
        kept = [x[1] for x in items[: max_keep_per_mol + 1]]
        buf_by_mol[mid] = kept
        for r in kept:
            pair = (str(r["smiles"]), int(r["formula_key"]))
            if pair not in exact_key_cache:
                pairs_to_verify.append(pair)
            needed_fkeys.add(int(r["formula_key"]))

    # LPT parallel exact competition_key verification ONLY for cache misses
    if pairs_to_verify:
        new_keys = RG.resolve_exact_keys(pairs_to_verify, workers=min(processes, 7))
        exact_key_cache.update(new_keys)

    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    out: dict[str, list[dict[str, Any]]] = {}
    n_out = 0
    for mid in mols:
        m = str(mid)
        del_k = deleted_keys_by_mol.get(m, set()) if deleted_keys_by_mol else set()
        seen_ck: set[str] = set()
        verified: list[dict[str, Any]] = []
        for r in buf_by_mol.get(m, ()):
            fk = int(r["formula_key"])
            ckey = exact_key_cache.get((str(r["smiles"]), fk))
            if not ckey or ckey in seen_ck:
                continue
            if ckey in known_by_fkey.get(fk, set()) and ckey not in del_k:
                continue
            seen_ck.add(ckey)
            rc = dict(r)
            rc["key"] = ckey
            verified.append(rc)
            if len(verified) >= max_keep_per_mol:
                break
        out[m] = verified
        n_out += len(verified)

    log(
        f"  [{ds}] ens4 regio pre-filter: {len(flat_rows):,} (ens4_miss={len(miss_rows):,}) -> "
        f"{n_out:,} exact-key verified (key_miss={len(pairs_to_verify):,}) in {time.time() - t0:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# Full Dev04 Runner (Condition A & Condition B on wave_d_s4_t1a)
# ---------------------------------------------------------------------------

def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    if rows:
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def run_dev04_deep_reach(
    out_root: Path,
    *,
    profile: str = "wave_d_s4_t1a",
    tier: str = "dev04",
    modes: Sequence[str] = ("noref", "twins"),
    policy: UnifiedAdmissionPolicy = UnifiedAdmissionPolicy(),
    min_gen_vnp1_modcos: float = 0.58,
    max_vnp1_per_mol: int = 4,
    min_gen_vnp2_modcos: float = 0.62,
    max_vnp2_per_mol: int = 2,
    max_regio_keep_per_mol: int = 2,
    min_regio_rk_vs_top: float = -0.015,
    score_mode: str = "auto",
    processes: int = 7,
    log=print,
) -> dict[str, Any]:
    """Run full dev04 Condition A & Condition B generation, scoring, and admission on `wave_d_s4_t1a`."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import frozen_baselines as FB
    from pipeline.evaluation import judge as J

    t_all = time.time()
    policy.validate()
    out_root = Path(out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs(profile, DC.DEV_DATASETS, modes)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    log(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)")

    # Phase 1: Generate & pre-filter across all 4 dev datasets (cached per dataset/mode!)
    ds_payloads: dict[str, dict[str, Any]] = {}
    total_unique_pairs = 0

    for ds in DC.DEV_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier=tier)
        mols = known["mols"]
        if not mols:
            continue
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)

        # Compute max known ens4 rk_z per molecule from dev04_cube (for regio pre-filter)
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        spec_w = J.preset_arrangement("wave_d_s4")
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        max_known_rk: dict[str, float] = {}
        for mi, mid in enumerate(mols):
            rows_m = known["order_m"][known["starts_m"][mi] : known["ends_m"][mi]]
            vals = rk_z_all[rows_m]
            fin = vals[np.isfinite(vals)]
            max_known_rk[mid] = float(np.max(fin)) if len(fin) else -1e9

        # Load frozen baseline ranked tables per mode
        fb_by_mode: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame]]] = {}
        for mode in modes:
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            fb_by_mode[mode] = (mols_df, by_mid)

        merged_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        merged_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        ds_unique: dict[tuple[str, str], dict[str, Any]] = {}
        ds_ens4_cache: dict[tuple[str, str], float] = {}
        ds_exact_key_cache: dict[tuple[str, int], str | None] = {}

        for mode in modes:
            gen_cache_p = cache_dir / f"{ds}_{mode}_gen_v1.json"
            if gen_cache_p.is_file():
                gdata = json.loads(gen_cache_p.read_text(encoding="utf-8"))
                mA, mB = gdata["mA"], gdata["mB"]
            else:
                _, by_mid = fb_by_mode[mode]
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)
                del_map = {m: set(truth.get(m, set())) for m in mols}

                # Build top-5 seeds for Condition A and Condition B from wave_d_s4_t1a baseline
                seeds_A: dict[str, list[dict[str, Any]]] = {}
                seeds_B: dict[str, list[dict[str, Any]]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        seeds_A[mid], seeds_B[mid] = [], []
                        continue
                    seeds_A[mid] = [
                        {
                            "smiles": str(r["smiles"]),
                            "formula_key": int(r["formula_key"]),
                            "rank": i,
                            "score": float(r["score"]),
                            "key": str(r["key"]),
                        }
                        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
                    ]
                    df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                    seeds_B[mid] = [
                        {
                            "smiles": str(r["smiles"]),
                            "formula_key": int(r["formula_key"]),
                            "rank": i,
                            "score": float(r["score"]),
                            "key": str(r["key"]),
                        }
                        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                    ]

                # Source 1: Track 2A 1-step (Cond A & Cond B)
                p1A, _ = VNG.find_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, max_parents_per_mol=12, min_modcos=min_gen_vnp1_modcos,
                )
                v1A, _ = VNG.generate_grounded_virtual_candidates(
                    p1A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=max_vnp1_per_mol, processes=processes,
                )
                p1B, _ = VNG.find_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    max_parents_per_mol=12, min_modcos=min_gen_vnp1_modcos,
                )
                v1B, _ = VNG.generate_grounded_virtual_candidates(
                    p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=max_vnp1_per_mol, processes=processes,
                )

                # Source 2: 2-step biosynthetic chains (Cond A & Cond B)
                p2A, _ = DRG.find_grounded_2step_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, max_parents_per_mol=6, min_modcos=min_gen_vnp2_modcos,
                )
                v2A, _ = DRG.generate_grounded_2step_candidates(
                    p2A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=max_vnp2_per_mol, processes=processes,
                )
                p2B, _ = DRG.find_grounded_2step_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    max_parents_per_mol=6, min_modcos=min_gen_vnp2_modcos,
                )
                v2B, _ = DRG.generate_grounded_2step_candidates(
                    p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=max_vnp2_per_mol, processes=processes,
                )

                # Source 3: Scaffold-preserving regio + paired FG swap -> fast ens4 pre-filter + exact keys
                vrA_raw, _ = DRG.generate_regio_swap_candidates(
                    seeds_A, idx, deleted_keys_by_mol=None,
                    max_candidates_per_mol=120, paired_cap_per_seed=16, include_paired=True,
                    key_mode="plain_ik14", processes=processes,
                )
                vrA = prefilter_regio_with_ens4(
                    ds, mols, vrA_raw, spectra_path, known["rk_stats"], max_known_rk, idx,
                    deleted_keys_by_mol=None, max_keep_per_mol=max_regio_keep_per_mol,
                    min_rk_vs_known_top=min_regio_rk_vs_top,
                    ens4_cache=ds_ens4_cache, exact_key_cache=ds_exact_key_cache,
                    processes=processes, log=log,
                )
                vrB_raw, _ = DRG.generate_regio_swap_candidates(
                    seeds_B, idx, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=120, paired_cap_per_seed=16, include_paired=True,
                    key_mode="plain_ik14", processes=processes,
                )
                vrB = prefilter_regio_with_ens4(
                    ds, mols, vrB_raw, spectra_path, known["rk_stats"], max_known_rk, idx,
                    deleted_keys_by_mol=del_map, max_keep_per_mol=max_regio_keep_per_mol,
                    min_rk_vs_known_top=min_regio_rk_vs_top,
                    ens4_cache=ds_ens4_cache, exact_key_cache=ds_exact_key_cache,
                    processes=processes, log=log,
                )

                mA = DRG.merge_three_sources(mols, v1A, v2A, vrA)
                mB = DRG.merge_three_sources(mols, v1B, v2B, vrB)
                DC._atomic_write_json(gen_cache_p, {"mA": mA, "mB": mB})

            merged_A_by_mode[mode] = mA
            merged_B_by_mode[mode] = mB
            for md in (mA, mB):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}

        total_unique_pairs += len(ds_unique)
        log(f"[{ds}] Phase 1 complete: {len(ds_unique):,} unique novel (mol, key) pairs for Stage-2 scoring")
        ds_payloads[ds] = {
            "known": known,
            "mols": mols,
            "spectra_path": spectra_path,
            "fb_by_mode": fb_by_mode,
            "merged_A_by_mode": merged_A_by_mode,
            "merged_B_by_mode": merged_B_by_mode,
            "unique_to_score": list(ds_unique.values()),
        }

    log(f"TOTAL unique novel (mol, key) pairs across dev04: {total_unique_pairs:,} (local cap={LOCAL_SCORE_CAP:,})")

    # Guard: if > 10,000 candidates and score_mode in ("auto", "plan"), build Colab plan and stop cleanly!
    if score_mode == "plan" or (score_mode == "auto" and total_unique_pairs > LOCAL_SCORE_CAP):
        plan_dir = out_root / "colab_plan"
        plan_dir.mkdir(parents=True, exist_ok=True)
        plans: dict[str, Any] = {}
        for ds, pl in ds_payloads.items():
            cand_df = pd.DataFrame(pl["unique_to_score"])
            ds_pdir = plan_dir / ds
            ds_pdir.mkdir(parents=True, exist_ok=True)
            cand_p = ds_pdir / "candidates.parquet"
            DC._atomic_write_parquet(cand_p, cand_df)
            plans[ds] = CBS.build_plan(cand_p, ds_pdir, dataset=ds, profile=profile)
        plan_summary = {
            "status": "PRE_RUN_REVIEW_NEEDED",
            "total_unique_pairs": total_unique_pairs,
            "local_score_cap": LOCAL_SCORE_CAP,
            "plan_dir": str(plan_dir),
            "plans": plans,
        }
        DC._atomic_write_json(out_root / "colab_plan_summary.json", plan_summary)
        log(f"Exceeded {LOCAL_SCORE_CAP:,} cap -> wrote Colab --mode plan to {plan_dir}. Stopping for pre-run review.")
        return plan_summary

    # Phase 2: Local Stage-2 Neural Scoring (cached in worktree build/)
    score_maps_by_ds: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for ds, pl in ds_payloads.items():
        mols = pl["mols"]
        known = pl["known"]
        score_df = VNS.score_virtual_candidates_live(
            ds,
            mols,
            pl["unique_to_score"],
            pl["spectra_path"],
            cache_path=cache_dir / f"{ds}_stage2_scores.parquet",
            processes=processes,
            log=log,
        )
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        vmol = score_df["molecule_id"].astype(str).map(mol_to_idx).to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [
                score_df["cos_A_ema"].to_numpy(np.float64),
                score_df["cos_B_ema"].to_numpy(np.float64),
                score_df["cos_sim67"].to_numpy(np.float64),
                score_df["cos_final30B"].to_numpy(np.float64),
            ],
            vmol,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vmol,
            rk_v,
            score_df["glacier_v2"].to_numpy(np.float64),
            score_df["flare_v1"].to_numpy(np.float64),
            score_df["flare_v2"].to_numpy(np.float64),
            score_df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        smap: dict[tuple[str, str], dict[str, float]] = {}
        for mid_s, key_s, sp_val, gl_val in zip(
            score_df["molecule_id"].astype(str),
            score_df["key"].astype(str),
            sp_v,
            score_df["glacier_v2"].to_numpy(np.float64),
        ):
            smap[(mid_s, key_s)] = {"sp_neural": float(sp_val), "glacier_v2": float(gl_val)}
        score_maps_by_ds[ds] = smap

    # Helper to materialize Cond A / Cond B ranked_dirs for any UnifiedAdmissionPolicy
    def emit_for_policy(pol: UnifiedAdmissionPolicy, dest_root: Path) -> None:
        for ds, pl in ds_payloads.items():
            smap = score_maps_by_ds[ds]
            for mode in modes:
                mols_df, by_mid = pl["fb_by_mode"][mode]
                all_mids = mols_df["molecule_id"].astype(str).tolist()
                for cond, gen_map in (("A", pl["merged_A_by_mode"][mode]), ("B", pl["merged_B_by_mode"][mode])):
                    out_rows: list[dict[str, Any]] = []
                    for mid in all_mids:
                        df_m = by_mid.get(mid)
                        if df_m is None or df_m.empty:
                            continue
                        if cond == "B":
                            tkeys = truth.get(mid, set())
                            df_base = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True)
                        else:
                            df_base = df_m
                        known_rows = df_base.to_dict(orient="records")
                        # Map formula_key -> (formula_llr, formula_rank) from known rows
                        fk_to_f: dict[int, tuple[float, int]] = {}
                        for kr in known_rows:
                            fki = int(kr["formula_key"])
                            if fki not in fk_to_f:
                                fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                        default_f = fk_to_f[int(known_rows[0]["formula_key"])] if known_rows else (0.0, 1)

                        novels: list[dict[str, Any]] = []
                        for g in gen_map.get(mid, ()):
                            sc_d = smap.get((mid, str(g["key"])))
                            if sc_d is None or not math.isfinite(sc_d["sp_neural"]):
                                continue
                            f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), default_f)
                            gc = dict(g)
                            gc["sp_neural"] = sc_d["sp_neural"]
                            gc["formula"] = f_val
                            gc["formula_rank"] = f_rnk
                            gc["sp_plus_f"] = sc_d["sp_neural"] + f_val
                            gc["glacier_v2"] = sc_d["glacier_v2"]
                            novels.append(gc)

                        merged_m = admit_unified_candidates(known_rows, novels, pol, top_k=CUT)
                        out_rows.extend(merged_m)

                    sub_dir = dest_root / f"cond_{cond.lower()}" / mode / ds
                    _write_ranked_dir(sub_dir, mols_df, out_rows)

    emit_for_policy(policy, out_root / "unified")
    # Also emit apples-to-apples standalone Track 2A on wave_d_s4_t1a for exact paired comparison!
    t2a_policy = UnifiedAdmissionPolicy(
        kmax=1,
        protect_top_m=2,
        min_place=4,
        enable_vnp1=True,
        enable_vnp2=False,
        enable_regio=False,
        min_vnp1_modcos=0.65,
        min_vnp1_matched=2,
        vnp1_sp_margin=-2.0,
        sp_slot_margin=1.0,
        modcos_tier_weight=6.0,
        route_weight=0.0,
        multi_source_bonus=0.0,
    )
    emit_for_policy(t2a_policy, out_root / "standalone_t2a")

    summary = {
        "status": "SCORED_AND_EMITTED",
        "profile": profile,
        "total_unique_pairs": total_unique_pairs,
        "policy": asdict(policy),
        "standalone_t2a_policy": asdict(t2a_policy),
        "unified_dir": str(out_root / "unified"),
        "standalone_t2a_dir": str(out_root / "standalone_t2a"),
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    DC._atomic_write_json(out_root / "run_summary.json", summary)
    log(f"Finished dev04 deep reach in {summary['elapsed_seconds']}s")
    return summary


def _specialist_tier_kwargs(opts: Mapping[str, Any]) -> dict[str, Any]:
    """Optional Reach v3/v4 tiered-placement & adaptive-tail fields of `SpecialistAdmissionPolicy` (absent -> legacy path)."""
    out: dict[str, Any] = {}
    for opt, field, cast in (
        ("deep_reach_specialist_tier3_prob", "tier3_prob", float),
        ("deep_reach_specialist_tier3_margin", "tier3_margin", float),
        ("deep_reach_specialist_tier2_prob", "tier2_prob", float),
        ("deep_reach_specialist_tier2_margin", "tier2_margin", float),
        ("deep_reach_specialist_tier1_prob", "tier1_prob", float),
        ("deep_reach_specialist_tier1_margin", "tier1_margin", float),
        ("deep_reach_tail_kmax", "tail_kmax", int),
        ("deep_reach_tail_prob_threshold", "tail_prob_threshold", float),
        ("deep_reach_tail_min_place", "tail_min_place", int),
        ("deep_reach_tail_slot_margin", "tail_slot_margin", float),
    ):
        val = opts.get(opt)
        if val is not None:
            out[field] = cast(val)
    return out


def _finite_or_zero(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


def merge_reach_v2_sources(
    mol_ids: Sequence[str],
    base_merged: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    glyco_by_mol: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    mmp_by_mol: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Merge optional Reach v2 sources (`glyco_recomb`, `mmp_edit`) into `base_merged` per molecule by exact `key`.

    The merged rows also carry the largest `mmp_count` (MMP rule support) and `ms2_support` (glyco
    MS2 evidence) seen for each key. Specialist feature schema v1 reads neither, so v1 scores do not
    change; schema v2 reads `mmp_count`.
    """
    if glyco_by_mol is None and mmp_by_mol is None:
        return {str(m): [dict(r) for r in base_merged.get(str(m), ())] for m in mol_ids}

    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mol_ids:
        m = str(mid)
        agg: dict[str, dict[str, Any]] = {}
        for r in base_merged.get(m, ()):
            rc = dict(r)
            rc.setdefault("molecule_id", m)
            rc.setdefault("sources", [])
            rc.setdefault("has_vnp1", False)
            rc.setdefault("has_vnp2", False)
            rc.setdefault("has_regio", False)
            rc.setdefault("has_glyco_parent", False)
            rc.setdefault("has_glyco_core", False)
            rc.setdefault("has_mmp_parent", False)
            rc.setdefault("has_mmp_seed", False)
            rc.setdefault("regio_subfamily", "")
            rc.setdefault("parent_modcos", 0.0)
            rc.setdefault("parent_n_matched", 0)
            rc.setdefault("best_parent_key", "")
            rc.setdefault("best_reaction", "")
            rc.setdefault("n_routes", 1)
            rc.setdefault("min_seed_rank", 99)
            agg[str(rc["key"])] = rc

        if glyco_by_mol is not None:
            for g in glyco_by_mol.get(m, ()):
                k = str(g["key"])
                has_gp = bool(g.get("has_glyco_parent", False)) or ("glyco_parent" in (g.get("sources") or ()))
                has_gc = bool(g.get("has_glyco_core", False)) or ("glyco_core" in (g.get("sources") or ()))
                modcos = float(g.get("parent_modcos", 0.0) or 0.0)
                n_mp = int(g.get("parent_n_matched", 0) or 0)
                n_rt = int(g.get("n_routes", 1) or 1)
                seed_r = int(g.get("min_seed_rank", 99) or 99)
                ms2_sup = _finite_or_zero(g.get("ms2_support"))
                rec = agg.get(k)
                if rec is None:
                    srcs = list(g.get("sources") or ([]))
                    if has_gp and "glyco_parent" not in srcs:
                        srcs.append("glyco_parent")
                    if has_gc and "glyco_core" not in srcs:
                        srcs.append("glyco_core")
                    agg[k] = {
                        "molecule_id": m,
                        "key": k,
                        "smiles": str(g["smiles"]),
                        "formula_key": int(g["formula_key"]),
                        "sources": srcs,
                        "primary_source": srcs[0] if srcs else "glyco_parent",
                        "has_vnp1": False,
                        "has_vnp2": False,
                        "has_regio": False,
                        "has_glyco_parent": has_gp,
                        "has_glyco_core": has_gc,
                        "has_mmp_parent": False,
                        "has_mmp_seed": False,
                        "regio_subfamily": "",
                        "parent_modcos": modcos,
                        "parent_n_matched": n_mp,
                        "best_parent_key": str(g.get("best_parent_key", "")),
                        "best_reaction": str(g.get("best_reaction", "")),
                        "n_routes": n_rt,
                        "min_seed_rank": seed_r,
                        "ms2_support": ms2_sup,
                    }
                else:
                    if ms2_sup > float(rec.get("ms2_support", 0.0) or 0.0):
                        rec["ms2_support"] = ms2_sup
                    if has_gp and "glyco_parent" not in rec["sources"]:
                        rec["sources"].append("glyco_parent")
                    if has_gc and "glyco_core" not in rec["sources"]:
                        rec["sources"].append("glyco_core")
                    rec["has_glyco_parent"] = bool(rec["has_glyco_parent"]) or has_gp
                    rec["has_glyco_core"] = bool(rec["has_glyco_core"]) or has_gc
                    rec["n_routes"] = int(rec["n_routes"]) + n_rt
                    if modcos > float(rec["parent_modcos"]):
                        rec["parent_modcos"] = modcos
                        rec["parent_n_matched"] = n_mp
                        rec["best_parent_key"] = str(g.get("best_parent_key", ""))
                        rec["best_reaction"] = str(g.get("best_reaction", ""))
                    if seed_r < int(rec["min_seed_rank"]):
                        rec["min_seed_rank"] = seed_r

        if mmp_by_mol is not None:
            for r in mmp_by_mol.get(m, ()):
                k = str(r["key"])
                srcs_in = list(r.get("sources") or ())
                has_mp = bool(r.get("has_mmp_parent", False)) or ("mmp_ref_parent" in srcs_in) or (r.get("source") == "mmp_ref_parent")
                has_ms = bool(r.get("has_mmp_seed", False)) or ("mmp_seed_df0" in srcs_in) or (r.get("source") == "mmp_seed_df0")
                modcos = max(float(r.get("parent_modcos", 0.0) or 0.0), float(r.get("mmp_parent_modcos", 0.0) or 0.0))
                n_mp = int(r.get("parent_n_matched", 0) or r.get("matched_peaks", 0) or (2 if has_mp and modcos > 0.0 else 0))
                n_rt = int(r.get("n_routes", 1) or 1)
                seed_r = int(r.get("min_seed_rank", r.get("seed_rank", 99)) or 99)
                mmp_cnt = max(0, int(_finite_or_zero(r.get("mmp_count"))))
                rec = agg.get(k)
                if rec is None:
                    srcs: list[str] = []
                    if has_mp:
                        srcs.append("mmp_ref_parent")
                    if has_ms:
                        srcs.append("mmp_seed_df0")
                    agg[k] = {
                        "molecule_id": m,
                        "key": k,
                        "smiles": str(r["smiles"]),
                        "formula_key": int(r["formula_key"]),
                        "sources": srcs,
                        "primary_source": srcs[0] if srcs else "mmp_ref_parent",
                        "has_vnp1": False,
                        "has_vnp2": False,
                        "has_regio": False,
                        "has_glyco_parent": False,
                        "has_glyco_core": False,
                        "has_mmp_parent": has_mp,
                        "has_mmp_seed": has_ms,
                        "regio_subfamily": "",
                        "parent_modcos": modcos,
                        "parent_n_matched": n_mp,
                        "best_parent_key": str(r.get("best_parent_key", r.get("parent_key", ""))),
                        "best_reaction": str(r.get("best_reaction", r.get("mmp_tx", r.get("mmp_type", "mmp_edit")))),
                        "n_routes": n_rt,
                        "min_seed_rank": seed_r,
                        "mmp_count": mmp_cnt,
                    }
                else:
                    if mmp_cnt > int(rec.get("mmp_count", 0) or 0):
                        rec["mmp_count"] = mmp_cnt
                    if has_mp and "mmp_ref_parent" not in rec["sources"]:
                        rec["sources"].append("mmp_ref_parent")
                    if has_ms and "mmp_seed_df0" not in rec["sources"]:
                        rec["sources"].append("mmp_seed_df0")
                    rec["has_mmp_parent"] = bool(rec["has_mmp_parent"]) or has_mp
                    rec["has_mmp_seed"] = bool(rec["has_mmp_seed"]) or has_ms
                    rec["n_routes"] = int(rec["n_routes"]) + n_rt
                    if modcos > float(rec["parent_modcos"]):
                        rec["parent_modcos"] = modcos
                        rec["parent_n_matched"] = n_mp
                        rec["best_parent_key"] = str(r.get("best_parent_key", r.get("parent_key", "")))
                        rec["best_reaction"] = str(r.get("best_reaction", r.get("mmp_tx", r.get("mmp_type", "mmp_edit"))))
                    if seed_r < int(rec["min_seed_rank"]):
                        rec["min_seed_rank"] = seed_r

        out[m] = list(agg.values())
    return out


def _build_predicted_parent_fallback_policy(
    min_place: int,
    *,
    min_sp_minus_maxk: float = -3.0,
    sp_slot_margin: float = 1.0,
    regio_slot_margin: float = 2.5,
):
    """Build strict zero-displacement isolated-fallback admission policy for #59 predicted parents."""
    from pipeline.isomer_rank import local_isomer_reranker as LIR

    mp = max(4, min(25, int(min_place)))
    if mp >= 8:
        pol = LIR.SpecialistAdmissionPolicy(
            kmax=1,
            protect_top_m=3,
            min_place=mp,
            protect_library_hits=True,
            prob_threshold_slot1=0.999,
            prob_threshold_slot2=0.999,
            min_sp_minus_maxk=float(min_sp_minus_maxk),
            sp_slot_margin=float(sp_slot_margin),
            regio_slot_margin=float(regio_slot_margin),
            tail_kmax=5,
            tail_prob_threshold=0.04,
            tail_min_place=mp,
            tail_slot_margin=0.0,
        )
    else:
        pol = LIR.SpecialistAdmissionPolicy(
            kmax=2,
            protect_top_m=3,
            min_place=mp,
            protect_library_hits=True,
            prob_threshold_slot1=0.12,
            prob_threshold_slot2=0.12,
            min_sp_minus_maxk=float(min_sp_minus_maxk),
            sp_slot_margin=float(sp_slot_margin),
            regio_slot_margin=float(regio_slot_margin),
            tail_kmax=5,
            tail_prob_threshold=0.04,
            tail_min_place=max(8, mp),
            tail_slot_margin=0.0,
        )
    pol.validate()
    return pol


def _apply_predicted_parent_fallback(
    *,
    molecules: Sequence[str],
    admitted_by_mol: dict[str, list[dict[str, Any]]],
    known_rows_by_mol: Mapping[str, list[dict[str, Any]]],
    known_keys_by_mol: Mapping[str, set[str]],
    merged_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    top_formulas: Mapping[str, list[int]],
    mol_fk_to_f: Mapping[tuple[str, int], tuple[float, int]],
    known_ch_max: Mapping[str, dict[str, float]],
    ranked_cols: Mapping[str, list[Any]],
    mol_to_ridx: Mapping[str, list[int]],
    idx: Index,
    spectra_path: Path,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None,
    predicted_parent_store: Path | str,
    min_modcos: float,
    top_k_per_mol: int,
    min_place: int,
    top_k_window: int,
    specialist_model: Any,
    specialist_policy: Any,
    cfg: Mapping[str, Any],
    opts: Mapping[str, Any],
    ranker: Any,
    glacier: Any,
    combiner_v2_cfg: Any,
    rk_stats: Any,
    comb_offsets: Any,
    eff_neg_null_energy: str,
    threads: int | None,
    processes: int,
    metric: str = "modcos",
    max_parents_per_mol: int = 12,
    virtual_scorer_fn: Any = None,
    log=print,
) -> dict[str, Any]:
    """Run #59 GLACIER v2 predicted-parent isolated fallback (`!promoted` & `n_live_admitted < 2`).

    Strict zero-displacement: never runs on promoted queries or molecules where live Reach already
    admitted >= 2 generated candidates, never modifies top-3 known rows, and scores candidates
    strictly with the frozen live specialist (zero training dilution).
    """
    from pipeline.formula_to_isomer import predicted_parent_index as PPI
    from pipeline.isomer_rank import local_isomer_reranker as LIR

    fb_mids: list[str] = []
    for mid in molecules:
        krows = known_rows_by_mol.get(mid)
        if not krows:
            continue
        cur = admitted_by_mol.get(mid, krows)
        if any(bool(r.get("promoted", False)) for r in cur):
            continue
        n_live = sum(1 for r in cur if bool(r.get("is_generated", False)))
        if n_live >= 2:
            continue
        if top_formulas.get(mid):
            fb_mids.append(mid)

    stats: dict[str, Any] = {
        "store": str(predicted_parent_store),
        "metric": str(metric),
        "max_parents_per_mol": int(max_parents_per_mol),
        "min_modcos": float(min_modcos),
        "top_k_per_mol": int(top_k_per_mol),
        "min_place": int(min_place),
        "n_fb_mols": len(fb_mids),
        "n_grounded_mols": 0,
        "n_prefiltered": 0,
        "n_scored": 0,
        "n_admitted": 0,
    }
    if not fb_mids:
        return stats

    pp_idx = PPI.PredictedParentIndex(Path(predicted_parent_store), polarities=("pos", "neg"))
    flat_spec_fb = VNS.load_flat_spectra(spectra_path, fb_mids)
    parents_fb, pst = PPI.find_predicted_grounded_parents(
        fb_mids,
        {m: top_formulas.get(m, []) for m in fb_mids},
        flat_spec_fb,
        pp_idx,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        max_parents_per_mol=int(max_parents_per_mol),
        min_modcos=float(min_modcos),
        min_matched_peaks=4,
        metric=str(metric),
    )
    stats["n_grounded_mols"] = int(pst.get("molecules_with_grounded_parent", 0))
    # Immediately release the 839k predicted-parent index before candidate generation and GPU/neural scoring
    del pp_idx, flat_spec_fb
    pa.default_memory_pool().release_unused()
    gc.collect()
    cands_fb, _ = PPI.generate_predicted_parent_candidates(
        parents_fb,
        idx=idx,
        max_virtual_per_mol=64,
        max_products_per_parent=12,
    )

    raw_fb: list[dict[str, Any]] = []
    for mid in fb_mids:
        kset = known_keys_by_mol.get(mid, set())
        lset = {str(r["key"]) for r in merged_by_mol.get(mid, ())}
        seen: set[str] = set()
        for c in cands_fb.get(mid, ()):
            ck = str(c["key"])
            if ck in kset or ck in lset or ck in seen:
                continue
            seen.add(ck)
            raw_fb.append(
                {
                    **c,
                    "molecule_id": mid,
                    "has_vnp1": True,
                    "has_vnp2": False,
                    "has_regio": False,
                    "n_routes": 1,
                    "source": "predicted_vnp1",
                }
            )
    if not raw_fb:
        return stats

    # Pre-filter top-K per molecule with FLARE v2 (`strip_stereo=False`) when checkpoint is available
    flare_v2_ckpt = opts.get("flare_v2_checkpoint")
    if flare_v2_ckpt is not None and Path(flare_v2_ckpt).is_file():
        from pipeline.flare import scorer as flare_scorer
        from pipeline.isomer_rank.stage import read_spectra, resolve

        u_mids = sorted({str(r["molecule_id"]) for r in raw_fb})
        m2i = {m: i for i, m in enumerate(u_mids)}
        vmol = np.array([m2i[str(r["molecule_id"])] for r in raw_fb], dtype=np.int64)
        vsmis = [str(r["smiles"]) for r in raw_fb]
        spec_rk = read_spectra(resolve(spectra_path), u_mids, ranker_columns=True)
        mp = contrastive.lse_v1_params(opts.get("multispec_pool_mode"))
        fl_out = flare_scorer.score_shortlist(
            Path(flare_v2_ckpt),
            vmol,
            np.arange(len(vsmis), dtype=np.int64),
            vsmis,
            spec_rk,
            len(u_mids),
            adduct_weights_table=(mp["adduct_weights"] if mp["active"] else (opts.get("flare_v2_adduct_weights") or "formate_equal")),
            pooling="weighted-mean",
            lse_tau=mp["flare_v2_tau"],
            flare_mode="combined",
            strip_stereo=bool(opts.get("flare_strip_stereo", False)),
            instrument_override=opts.get("flare_instrument_override"),
            threads=threads,
            processes=max(1, int(processes)),
            cache_dir=False,
            log=lambda *_: None,
        )
        for rec, sc in zip(raw_fb, np.asarray(fl_out["flare_score"], dtype=np.float64).tolist()):
            rec["_fb_pre"] = float(sc) if math.isfinite(sc) else -1e9
    else:
        for rec in raw_fb:
            rec["_fb_pre"] = float(rec.get("parent_modcos", 0.0) or 0.0)

    by_mid_raw: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_fb:
        by_mid_raw.setdefault(str(rec["molecule_id"]), []).append(rec)
    flat_fb: list[dict[str, Any]] = []
    for mid in fb_mids:
        rows = by_mid_raw.get(mid)
        if not rows:
            continue
        rows.sort(key=lambda r: (-float(r["_fb_pre"]), -float(r.get("parent_modcos", 0.0) or 0.0), str(r["key"])))
        flat_fb.extend(rows[: int(top_k_per_mol)])

    stats["n_prefiltered"] = len(flat_fb)
    if not flat_fb:
        return stats

    score_details: dict[str, np.ndarray] | None = None
    if virtual_scorer_fn is not None:
        v_res = virtual_scorer_fn(flat_fb, rk_stats=rk_stats, comb_offsets=comb_offsets)
        if isinstance(v_res, tuple) and len(v_res) == 3:
            sp_v, gl_v, score_details = v_res
        else:
            sp_v, gl_v = v_res
        sp_v = np.asarray(sp_v, np.float64)
        gl_v = np.asarray(gl_v, np.float64)
    else:
        sp_v, gl_v, score_details = VNS._score_virtual_candidates_runtime(
            molecules=list(molecules),
            virt_rows=flat_fb,
            spectra_path=spectra_path,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=max(1, int(processes)),
            return_details=True,
            log=log,
        )
    stats["n_scored"] = int(np.isfinite(sp_v).sum())

    scored_fb_by_mol: dict[str, list[dict[str, Any]]] = {}
    for idx_n, (nr, sv, gv) in enumerate(zip(flat_fb, sp_v.tolist(), gl_v.tolist())):
        if not math.isfinite(sv):
            continue
        mid = str(nr["molecule_id"])
        rec_sc = {**nr, "sp_neural": float(sv), "glacier_v2": float(gv)}
        if score_details is not None:
            for dkey in ("rk_v", "flare_v1", "flare_v2", "iceberg_bf", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
                if dkey in score_details:
                    rec_sc[dkey] = float(score_details[dkey][idx_n])
        ridxs = mol_to_ridx.get(mid, [])
        def_f = (
            (float(ranked_cols["formula"][ridxs[0]] or 0.0), int(ranked_cols["formula_rank"][ridxs[0]] or 1))
            if ridxs
            else (0.0, 1)
        )
        f_val, f_rnk = mol_fk_to_f.get((mid, int(nr["formula_key"])), def_f)
        f_val = float(f_val) if math.isfinite(float(f_val)) else 0.0
        rec_sc["formula"] = f_val
        rec_sc["formula_rank"] = int(f_rnk)
        rec_sc["sp_plus_f"] = float(sv) + f_val
        scored_fb_by_mol.setdefault(mid, []).append(rec_sc)

    fb_policy = _build_predicted_parent_fallback_policy(
        min_place,
        min_sp_minus_maxk=getattr(specialist_policy, "min_sp_minus_maxk", -3.0),
        sp_slot_margin=getattr(specialist_policy, "sp_slot_margin", 1.0),
        regio_slot_margin=getattr(specialist_policy, "regio_slot_margin", 2.5),
    )
    spec_schema = getattr(specialist_model, "feature_schema", LIR.FEATURE_SCHEMA_V1)
    n_fb_admitted = 0
    for mid, nov59 in scored_fb_by_mol.items():
        if not nov59:
            continue
        krows = known_rows_by_mol[mid]
        k_sp_vals = [float(kr["sp_plus_f"]) for kr in krows if math.isfinite(float(kr["sp_plus_f"]))]
        k_top5 = k_sp_vals[:5]
        k_ctx = {
            **known_ch_max.get(mid, {}),
            "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
            "top5_known_sp": max(k_top5) if k_top5 else (max(k_sp_vals) if k_sp_vals else 0.0),
            "med_known_sp": float(np.median(k_sp_vals)) if k_sp_vals else 0.0,
            "top1_known_sp": k_sp_vals[0] if k_sp_vals else 0.0,
        }
        if spec_schema != LIR.FEATURE_SCHEMA_V1:
            k_ctx.update(LIR.known_rank_context(k_sp_vals))
        X59 = LIR.extract_pool_features(nov59, k_ctx, schema=spec_schema)
        p59 = specialist_model.predict_proba(X59)
        cur_adm = admitted_by_mol.get(mid, krows)
        live_gen_by_key = {str(r["key"]): r for r in cur_adm if bool(r.get("is_generated", False))}
        n_before = len(live_gen_by_key)
        raw_new_adm = LIR.admit_specialist_candidates(cur_adm, nov59, p59, fb_policy, top_k=top_k_window)
        # Preserve original metadata & `is_generated=True` for any already-admitted live generated candidates
        # (LIR.admit_specialist_candidates marks all rows from its first argument as `is_generated=False`).
        new_adm = [
            (dict(live_gen_by_key[str(r["key"])]) if (not r.get("is_generated") and str(r["key"]) in live_gen_by_key) else r)
            for r in raw_new_adm
        ]
        n_after = sum(1 for r in new_adm if bool(r.get("is_generated", False)))
        if n_after > n_before:
            admitted_by_mol[mid] = new_adm
            n_fb_admitted += n_after - n_before

    stats["n_admitted"] = int(n_fb_admitted)
    return stats


def _resolve_formula_stage_dirs(c_record: Mapping[str, Any] | None) -> tuple[Path | None, Path | None]:
    """Return `(formula_dir, formula_rank_dir)` from `c_record` when present on disk."""
    inp = c_record.get("input") if isinstance(c_record, Mapping) else None
    scores_raw = inp.get("scores") if isinstance(inp, Mapping) else None
    if not scores_raw:
        return None, None
    fr_rec_p = _resolve_record_path(scores_raw)
    if fr_rec_p is None:
        return None, None
    fr_dir = fr_rec_p.parent
    fr_rec = json.loads(fr_rec_p.read_text(encoding="utf-8"))
    fr_inp = fr_rec.get("input") or {}
    formulas_raw = fr_inp.get("formulas") if isinstance(fr_inp, Mapping) else None
    f_dir = None
    if formulas_raw:
        f_rec_p = _resolve_record_path(formulas_raw)
        if f_rec_p is not None:
            f_dir = f_rec_p.parent
    return f_dir, fr_dir


def _apply_formula_rescue_fallback(
    *,
    molecules: Sequence[str],
    admitted_by_mol: dict[str, list[dict[str, Any]]],
    known_rows_by_mol: Mapping[str, list[dict[str, Any]]],
    known_keys_by_mol: Mapping[str, set[str]],
    merged_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    top_formulas: Mapping[str, list[int]],
    mol_fk_to_f: Mapping[tuple[str, int], tuple[float, int]],
    known_ch_max: Mapping[str, dict[str, float]],
    ranked_cols: Mapping[str, list[Any]],
    mol_to_ridx: Mapping[str, list[int]],
    idx: Index,
    ref: Reference,
    pidx: Any,
    spectra_path: Path,
    c_record: Mapping[str, Any] | None,
    mode_hide: Path | str | None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None,
    min_modcos: float,
    cap_per_mol: int,
    min_place: int,
    top_k_window: int,
    specialist_model: Any,
    specialist_policy: Any,
    cfg: Mapping[str, Any],
    opts: Mapping[str, Any],
    ranker: Any,
    glacier: Any,
    combiner_v2_cfg: Any,
    rk_stats: Any,
    comb_offsets: Any,
    eff_neg_null_energy: str,
    threads: int | None,
    processes: int,
    virtual_scorer_fn: Any = None,
    log=print,
) -> dict[str, Any]:
    """Run #22 parent-grounded formula rescue strictly in isolated fallback (`!promoted` & `n_live_admitted < 2`).

    Zero external files: reuses the existing `RefParentIndex` (already `#51a` e180-filtered), `Index`,
    and v1 `coconut_mmp_lib.json`. Strict zero-displacement: never runs on promoted queries or molecules
    where live Reach (+ `#59` if enabled) already admitted >= 2 generated candidates, never promotes to
    Place 1 (`tier1_prob=None` -> `H_top1=0.0000`), and preserves `is_generated=True` on prior winners.
    """
    from pipeline.formula_to_isomer import formula_rescue_gen as FRG
    from pipeline.formula_to_isomer import glyco_recomb as GR
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.isomer_rank import local_isomer_reranker as LIR

    _FAM_FLAGS = {
        "vnp1": ("vnp_1step", "has_vnp1"),
        "vnp2": ("vnp_2step", "has_vnp2"),
        "glyco": ("glyco_parent", "has_glyco_parent"),
        "mmp": ("mmp_ref_parent", "has_mmp_parent"),
    }

    fb_mids: list[str] = []
    n_live_by_mol: dict[str, int] = {}
    for mid in molecules:
        krows = known_rows_by_mol.get(mid)
        if not krows:
            continue
        cur = admitted_by_mol.get(mid, krows)
        if any(bool(r.get("promoted", False)) for r in cur):
            continue
        n_live = sum(1 for r in cur if bool(r.get("is_generated", False)))
        if n_live >= 2:
            continue
        fb_mids.append(mid)
        n_live_by_mol[mid] = n_live

    stats: dict[str, Any] = {
        "min_modcos": float(min_modcos),
        "cap_per_mol": int(cap_per_mol),
        "min_place": int(min_place),
        "n_fb_mols": len(fb_mids),
        "n_raw_candidates": 0,
        "n_prefiltered": 0,
        "n_scored": 0,
        "n_admitted": 0,
    }
    if not fb_mids:
        return stats

    f_dir, fr_dir = _resolve_formula_stage_dirs(c_record)
    windows = (
        FRG.formula_windows_from_stage(f_dir, fb_mids)
        if (f_dir is not None and (f_dir / "molecules.parquet").is_file())
        else None
    )
    ranking_by_mol: dict[str, list[int]] | None = None
    if fr_dir is not None and (fr_dir / "scores.parquet").is_file():
        scores_pq = fr_dir / "scores.parquet"
        fb_set = set(fb_mids)
        try:
            sc = pq.read_table(
                scores_pq,
                columns=["molecule_id", "formula_key", "llr"],
                filters=[("molecule_id", "in", fb_mids)],
            ).to_pandas()
        except Exception:
            sc = pq.read_table(
                scores_pq,
                columns=["molecule_id", "formula_key", "llr"],
            ).to_pandas()
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        sc = sc[sc["molecule_id"].isin(fb_set)]
        ranking_by_mol = {}
        for mid, g in sc.groupby("molecule_id", sort=False):
            fk = g["formula_key"].to_numpy(np.uint64)
            llr = g["llr"].to_numpy(np.float64)
            spans = idx.spans(fk)
            n_iso = (spans[:, 1] - spans[:, 0]).astype(np.int64)
            ranking_by_mol[str(mid)] = FRG.condition_safe_formula_ranking(fk, llr, n_iso, None)
        for m in fb_mids:
            ranking_by_mol.setdefault(m, [])
    else:
        ranking_by_mol = {}
        for m in fb_mids:
            seen_fk: list[int] = []
            for kr in known_rows_by_mol.get(m, ()):
                fki = int(kr["formula_key"])
                if fki not in seen_fk:
                    seen_fk.append(fki)
            ranking_by_mol[m] = seen_fk

    mode = (
        FRG.MODE_BOTH
        if (windows is not None and ranking_by_mol is not None)
        else (FRG.MODE_PARENT_DELTA if windows is not None else FRG.MODE_RANK_WINDOW)
    )
    ppm = float(opts.get("ppm", 10.0) or 10.0)
    fr_cfg = FRG.FormulaRescueConfig(
        enabled=True,
        mode=mode,
        min_modcos=float(min_modcos),
        min_matched=3,
        ppm=ppm,
        rank_lo=3,
        rank_hi=8,
        families=FRG.ALL_FAMILIES,
        mmp_top_n_deltas=120,
        max_parents_per_mol=24,
        max_raw_per_family=32,
        max_candidates_per_mol=10_000,
    )

    mmp_lib_path = opts.get("deep_reach_mmp_lib")
    mmp_lib = (
        MEG.MMPLibrary.from_json(Path(mmp_lib_path))
        if (mmp_lib_path is not None and Path(mmp_lib_path).is_file())
        else None
    )
    mass_index = FRG.ParentFormulaMassIndex(pidx) if windows is not None else None
    flat_all = VNS.load_flat_spectra(spectra_path, fb_mids)
    ms2_ev = GR.detect_ms2_conjugate_evidence(fb_mids, flat_all)
    covered = {m: top_formulas.get(m, []) for m in fb_mids}

    pool: dict[str, list[dict[str, Any]]] = {}
    for c0 in range(0, len(fb_mids), 150):
        chunk = fb_mids[c0 : c0 + 150]
        hid_c = read_hide(mode_hide, chunk, ref)[0] if mode_hide is not None else None
        pool_c, _ = FRG.run_formula_rescue_stage1(
            chunk,
            VNS.load_flat_spectra(spectra_path, chunk),
            ref,
            pidx,
            idx,
            fr_cfg,
            windows_by_mol=windows,
            ranking_by_mol=ranking_by_mol,
            covered_by_mol=covered,
            hidden=hid_c,
            excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
            deleted_keys_by_mol=None,
            mass_index=mass_index,
            mmp_lib=mmp_lib,
            ms2_evidence_by_mol=ms2_ev,
            processes=max(1, int(processes)),
        )
        pool.update(pool_c)

    stats["n_raw_candidates"] = int(sum(len(v) for v in pool.values()))

    # Prefilter: first min(cap_per_mol, max(0, 32 - n_live_pool)) net-new rows per molecule
    flat_fb: list[dict[str, Any]] = []
    for mid in fb_mids:
        rows = pool.get(mid, ())
        if not rows:
            continue
        kset = known_keys_by_mol.get(mid, set())
        lset = {str(r["key"]) for r in merged_by_mol.get(mid, ())}
        cset = {str(r["key"]) for r in admitted_by_mol.get(mid, ())}
        allowed = max(0, min(int(cap_per_mol), 32 - len(lset)))
        if allowed <= 0:
            continue
        seen: set[str] = set()
        kept = 0
        for r in rows:
            ck = str(r["key"])
            if ck in kset or ck in lset or ck in cset or ck in seen:
                continue
            seen.add(ck)
            fams = list(r.get("families") or ([r["family"]] if r.get("family") else []))
            rec: dict[str, Any] = {
                "molecule_id": mid,
                "key": ck,
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "sources": [_FAM_FLAGS[f][0] for f in fams if f in _FAM_FLAGS],
                "has_vnp1": False,
                "has_vnp2": False,
                "has_regio": False,
                "has_glyco_parent": False,
                "has_glyco_core": False,
                "has_mmp_parent": False,
                "has_mmp_seed": False,
                "parent_modcos": float(r.get("parent_modcos", 0.0) or 0.0),
                "parent_n_matched": int(r.get("parent_n_matched", 0) or 0),
                "n_routes": int(r.get("n_routes", 1) or 1),
                "min_seed_rank": 99,
                "best_parent_key": str(r.get("parent_key", "") or ""),
                "best_reaction": str(r.get("best_reaction", "") or ""),
            }
            for f in fams:
                if f in _FAM_FLAGS:
                    rec[_FAM_FLAGS[f][1]] = True
            flat_fb.append(rec)
            kept += 1
            if kept >= allowed:
                break

    stats["n_prefiltered"] = len(flat_fb)
    if not flat_fb:
        return stats

    score_details: dict[str, np.ndarray] | None = None
    if virtual_scorer_fn is not None:
        v_res = virtual_scorer_fn(flat_fb, rk_stats=rk_stats, comb_offsets=comb_offsets)
        if isinstance(v_res, tuple) and len(v_res) == 3:
            sp_v, gl_v, score_details = v_res
        else:
            sp_v, gl_v = v_res
        sp_v = np.asarray(sp_v, np.float64)
        gl_v = np.asarray(gl_v, np.float64)
    else:
        sp_v, gl_v, score_details = VNS._score_virtual_candidates_runtime(
            molecules=list(molecules),
            virt_rows=flat_fb,
            spectra_path=spectra_path,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=max(1, int(processes)),
            return_details=True,
            log=log,
        )
    stats["n_scored"] = int(np.isfinite(sp_v).sum())

    scored_fb_by_mol: dict[str, list[dict[str, Any]]] = {}
    for idx_n, (nr, sv, gv) in enumerate(zip(flat_fb, sp_v.tolist(), gl_v.tolist())):
        if not math.isfinite(sv):
            continue
        mid = str(nr["molecule_id"])
        rec_sc = {**nr, "sp_neural": float(sv), "glacier_v2": float(gv)}
        if score_details is not None:
            for dkey in ("rk_v", "flare_v1", "flare_v2", "iceberg_bf", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
                if dkey in score_details:
                    rec_sc[dkey] = float(score_details[dkey][idx_n])
        ridxs = mol_to_ridx.get(mid, [])
        def_f = (
            (float(ranked_cols["formula"][ridxs[0]] or 0.0), int(ranked_cols["formula_rank"][ridxs[0]] or 1))
            if ridxs
            else (0.0, 1)
        )
        f_val, f_rnk = mol_fk_to_f.get((mid, int(nr["formula_key"])), def_f)
        f_val = float(f_val) if math.isfinite(float(f_val)) else 0.0
        rec_sc["formula"] = f_val
        rec_sc["formula_rank"] = int(f_rnk)
        rec_sc["sp_plus_f"] = float(sv) + f_val
        scored_fb_by_mol.setdefault(mid, []).append(rec_sc)

    spec_schema = getattr(specialist_model, "feature_schema", LIR.FEATURE_SCHEMA_V1)
    n_fb_admitted = 0
    for mid, nov22 in scored_fb_by_mol.items():
        if not nov22:
            continue
        krows = known_rows_by_mol[mid]
        k_sp_vals = [float(kr["sp_plus_f"]) for kr in krows if math.isfinite(float(kr["sp_plus_f"]))]
        k_top5 = k_sp_vals[:5]
        k_ctx = {
            **known_ch_max.get(mid, {}),
            "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
            "top5_known_sp": max(k_top5) if k_top5 else (max(k_sp_vals) if k_sp_vals else 0.0),
            "med_known_sp": float(np.median(k_sp_vals)) if k_sp_vals else 0.0,
            "top1_known_sp": k_sp_vals[0] if k_sp_vals else 0.0,
        }
        if spec_schema != LIR.FEATURE_SCHEMA_V1:
            k_ctx.update(LIR.known_rank_context(k_sp_vals))
        X22 = LIR.extract_pool_features(nov22, k_ctx, schema=spec_schema)
        p22 = specialist_model.predict_proba(X22)
        cur_adm = admitted_by_mol.get(mid, krows)
        live_gen_by_key = {str(r["key"]): r for r in cur_adm if bool(r.get("is_generated", False))}
        n_before = len(live_gen_by_key)
        rem_slots = max(0, 2 - n_before)
        if rem_slots <= 0:
            continue
        use_tiered = int(min_place) <= 4 and getattr(specialist_policy, "tier3_prob", None) is not None
        fb_pol = LIR.SpecialistAdmissionPolicy(
            kmax=rem_slots,
            protect_top_m=max(2, int(min_place) - 1),
            min_place=int(min_place),
            protect_library_hits=True,
            prob_threshold_slot1=float(getattr(specialist_policy, "prob_threshold_slot1", 0.12)),
            prob_threshold_slot2=float(getattr(specialist_policy, "prob_threshold_slot2", 0.12)),
            min_sp_minus_maxk=float(getattr(specialist_policy, "min_sp_minus_maxk", -3.0)),
            sp_slot_margin=float(getattr(specialist_policy, "sp_slot_margin", 1.0)),
            regio_slot_margin=getattr(specialist_policy, "regio_slot_margin", 2.5),
            tier3_prob=getattr(specialist_policy, "tier3_prob", None) if use_tiered else None,
            tier2_prob=getattr(specialist_policy, "tier2_prob", None) if use_tiered else None,
            tier2_margin=float(getattr(specialist_policy, "tier2_margin", 1.5)),
            tier1_prob=None,  # NEVER place-1 promote fallback candidates
            tier1_margin=2.5,
            tail_kmax=None,
        )
        raw_new_adm = LIR.admit_specialist_candidates(cur_adm, nov22, p22, fb_pol, top_k=top_k_window)
        new_adm = [
            (dict(live_gen_by_key[str(r["key"])]) if (not r.get("is_generated") and str(r["key"]) in live_gen_by_key) else r)
            for r in raw_new_adm
        ]
        n_after = sum(1 for r in new_adm if bool(r.get("is_generated", False)))
        if n_after > n_before:
            admitted_by_mol[mid] = new_adm
            n_fb_admitted += n_after - n_before

    stats["n_admitted"] = int(n_fb_admitted)
    return stats


def _compute_known_channel_max_by_mol(
    molecules: Sequence[str],
    mol: np.ndarray,
    short: np.ndarray | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
) -> dict[str, dict[str, float]]:
    """Compute per-molecule known shortlist maxima for GLACIER, ranker, FLARE v1, and FLARE v2."""
    n_mol = len(molecules)
    out: dict[str, dict[str, float]] = {
        str(m): {
            "max_known_glacier_v2": 0.0,
            "max_known_rk_v": 0.0,
            "max_known_flare_v1": 0.0,
            "max_known_flare_v2": 0.0,
        }
        for m in molecules
    }
    if short is None or len(short) == 0:
        return out
    sl_mol = mol[short]
    order_sl = np.argsort(sl_mol, kind="mergesort")
    sorted_sl = sl_mol[order_sl]
    starts_sl = np.searchsorted(sorted_sl, np.arange(n_mol))
    ends_sl = np.r_[starts_sl[1:], len(order_sl)]

    rk_sl = np.asarray(raw_ranker_cos_before_flare[short], np.float64) if raw_ranker_cos_before_flare is not None else None
    gl_sl = np.asarray(raw_glacier_before_iceberg[short], np.float64) if raw_glacier_before_iceberg is not None else None
    f1_sl = np.asarray(raw_fl_v1_short, np.float64) if raw_fl_v1_short is not None else None
    f2_sl = np.asarray(raw_fl_v2_short, np.float64) if raw_fl_v2_short is not None else None

    for mi, mid in enumerate(molecules):
        pos_m = order_sl[starts_sl[mi] : ends_sl[mi]]
        if len(pos_m) == 0:
            continue
        ctx = out[str(mid)]
        for key_name, arr in (
            ("max_known_rk_v", rk_sl),
            ("max_known_glacier_v2", gl_sl),
            ("max_known_flare_v1", f1_sl),
            ("max_known_flare_v2", f2_sl),
        ):
            if arr is None:
                continue
            vals = arr[pos_m]
            fin = vals[np.isfinite(vals)]
            if len(fin) > 0:
                ctx[key_name] = float(np.max(fin))
        if f1_sl is None and f2_sl is not None:
            ctx["max_known_flare_v1"] = ctx["max_known_flare_v2"]
    return out


def _load_e180_exclude_keys(opts: Mapping[str, Any]) -> frozenset[str] | None:
    """Load `e180_only_keys.npy` as a frozenset when `reach_exclude_e180_parents` is enabled (#51a).

    Fails closed with `FileNotFoundError` when enabled and the key file is missing.
    """
    if not bool(opts.get("reach_exclude_e180_parents", False)):
        return None
    raw_path = opts.get("e180_exclude_keys")
    p = Path(raw_path) if raw_path is not None else (INPUTS / "isomer_rank" / "e180_only_keys.npy")
    if not p.is_file():
        raise FileNotFoundError(f"reach_exclude_e180_parents=True requires existing e180_exclude_keys file: {p}")
    arr = np.load(p, allow_pickle=False)
    return frozenset(k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr)


def _resolve_record_path(raw: Any) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    if (p / "record.json").is_file():
        return p / "record.json"
    if not p.is_absolute():
        for base in (ROOT, INPUTS.parent):
            cand = base / p / "record.json"
            if cand.is_file():
                return cand
    return None


def _resolve_upstream_formula_config(
    c_record: Mapping[str, Any] | None,
    opts: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve exact `formula` (`ppm`, `timstof_ppm_offset`, `precision_decimals`) and `formula_rank`
    scorer options from the upstream `c_record -> formula_rank/record.json -> formula/record.json`
    chain (resolving relative paths against CWD, `ROOT`, and main checkout `INPUTS.parent`).

    Fails closed with `FileNotFoundError` when `c_record['input']['scores']` or
    `formula_rank['input']['formulas']` is present but unresolvable; falls back to `opts`
    only when `c_record` has no `input.scores` (standalone unit tests).
    """
    from pipeline.formula_rank import stage as frstage

    ppm = float(opts.get("ppm", 15.0))
    timstof_offset = float(opts.get("timstof_ppm_offset", 0.0))
    precision_decimals = opts.get("precision_decimals")

    fr_mode = opts.get("formula_rank_mode")
    chance_window = opts.get("chance_window")
    density_prior = opts.get("density_prior")
    ppm_free = opts.get("ppm_penalty_free")
    ppm_slope = opts.get("ppm_penalty_slope")
    ppm_cap = opts.get("ppm_penalty_cap")
    found_fr_rec = False

    inp = c_record.get("input") if isinstance(c_record, Mapping) else None
    scores_raw = inp.get("scores") if isinstance(inp, Mapping) else None
    if scores_raw:
        fr_rec_p = _resolve_record_path(scores_raw)
        if fr_rec_p is None:
            raise FileNotFoundError(
                f"upstream formula_rank record.json not found for c_record['input']['scores']={scores_raw!r}"
            )
        fr_rec = json.loads(fr_rec_p.read_text(encoding="utf-8"))
        fr_cfg = fr_rec.get("config") or {}
        found_fr_rec = True
        fr_mode = fr_cfg.get("formula_rank_mode", "legacy")
        chance_window = fr_cfg.get("chance_window")
        density_prior = fr_cfg.get("prior")
        ppm_pen = fr_cfg.get("ppm_penalty") or {}
        ppm_free = ppm_pen.get("free")
        ppm_slope = ppm_pen.get("slope")
        ppm_cap = ppm_pen.get("cap")

        fr_inp = fr_rec.get("input") or {}
        formulas_raw = fr_inp.get("formulas") if isinstance(fr_inp, Mapping) else None
        if formulas_raw:
            f_rec_p = _resolve_record_path(formulas_raw)
            if f_rec_p is None:
                raise FileNotFoundError(
                    f"upstream formula record.json not found for formula_rank input.formulas={formulas_raw!r}"
                )
            f_rec = json.loads(f_rec_p.read_text(encoding="utf-8"))
            f_cfg = f_rec.get("config") or {}
            if "ppm" in f_cfg and f_cfg["ppm"] is not None:
                ppm = float(f_cfg["ppm"])
            timstof_offset = float(f_cfg.get("timstof_ppm_offset", 0.0))
            precision_decimals = f_cfg.get("precision_decimals")

    if not found_fr_rec and fr_mode is None:
        fr_mode = "window5_prior_ppm"
    sc_cfg = frstage.resolve_scorer_options(
        str(fr_mode or "legacy"),
        chance_window,
        density_prior,
        ppm_free,
        ppm_slope,
        ppm_cap,
    )
    return {
        "ppm": ppm,
        "timstof_ppm_offset": timstof_offset,
        "precision_decimals": None if precision_decimals is None else int(precision_decimals),
        "scorer_cfg": sc_cfg,
    }


def _apply_novel_formula_rescue(
    molecules: Sequence[str],
    top_formulas: dict[str, list[int]],
    mol_fk_to_f: dict[tuple[str, int], tuple[float, int]],
    best_known_llr_by_mol: Mapping[str, float],
    spectra_path: Path,
    spec: Mapping[str, Any],
    ref: Reference,
    pidx: VNG.RefParentIndex,
    idx: Index,
    *,
    c_record: Mapping[str, Any] | None = None,
    opts: Mapping[str, Any],
    hidden: np.ndarray | None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None,
) -> tuple[int, int]:
    """Idea #51b: propose parent-grounded novel formulas `F_parent + ΔF` (>min_mass Da) and
    append up to `max_formulas` to `top_formulas[mid]` ONLY when `n_known_formulas == 0` OR
    `novel_llr > best_known_llr` (zero-harm gate, apples-to-apples penalized LLR).
    Returns `(n_mols_triggered, n_formulas_added)`."""
    from clean.adducts import ADDUCTS, norm_adduct
    from pipeline.formula import rules, stage as fstage
    from pipeline.formula_rank import score as fscore, spectra as fspec, stage as frstage
    from pipeline.formula_to_isomer import glyco_recomb as GR

    min_mass = float(opts.get("reach_novel_formula_min_mass", 400.0))
    min_modcos = float(opts.get("reach_novel_formula_min_modcos", 0.65))
    max_formulas = int(opts.get("reach_novel_formula_max_formulas", 2))

    up = _resolve_upstream_formula_config(c_record, opts)
    ppm = float(up["ppm"])
    timstof_offset = float(up["timstof_ppm_offset"])
    precision_decimals = up["precision_decimals"]
    sc_cfg = up["scorer_cfg"]
    use_ppm_pen = float(sc_cfg["ppm_penalty_slope"]) > 0.0 and float(sc_cfg["ppm_penalty_cap"]) > 0.0

    mol_set = {str(m) for m in molecules}
    schema_names = set(pq.read_schema(spectra_path).names)
    read_cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    has_inst = "instrument_type" in schema_names
    if has_inst:
        read_cols.append("instrument_type")
    spec_df = pq.read_table(spectra_path, columns=read_cols).to_pandas()
    spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(mol_set)]

    windows_by_mol: dict[str, list[tuple[float, float]]] = {}
    consensus_by_mol: dict[str, float] = {}
    spec_groups: dict[str, pd.DataFrame] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        spec_groups[mid_s] = g
        pairs: list[tuple[str, float, float]] = []  # (canonical_adduct, eff_mz, raw_mz)
        insts = g["instrument_type"].tolist() if has_inst else [""] * len(g)
        for raw_a, mz, inst in zip(g["adduct"].tolist(), g["precursor_mz"].tolist(), insts):
            na = norm_adduct(raw_a)
            if na is not None and na in ADDUCTS and mz is not None and math.isfinite(float(mz)):
                mz_raw = float(mz)
                is_tims = "timstof" in str(inst or "").lower()
                mz_eff = mz_raw / (1.0 + timstof_offset * 1e-6) if (is_tims and timstof_offset != 0.0) else mz_raw
                pairs.append((na, mz_eff, mz_raw))
        if not pairs:
            continue
        masses = [fstage.neutral_mass(mz_eff, a) for a, mz_eff, _ in pairs]
        consensus = float(np.median(masses))
        if consensus <= min_mass:
            continue
        consensus_by_mol[mid_s] = consensus
        dec = precision_decimals if precision_decimals is not None else fstage.molecule_decimals([mz_raw for _, _, mz_raw in pairs])
        wins: list[tuple[float, float]] = []
        for a, mz_eff, _ in pairs:
            m0 = fstage.neutral_mass(mz_eff, a)
            hw = fstage.half_width(mz_eff, a, ppm=ppm, precision=True, decimals=dec)
            lo, hi = max(0.0, m0 - hw), m0 + hw
            if hi > lo:
                wins.append((lo, hi))
        if wins:
            lo_arr = np.array([w[0] for w in wins], dtype=np.float64)
            hi_arr = np.array([w[1] for w in wins], dtype=np.float64)
            mlo, mhi = fstage.merge_windows(lo_arr, hi_arr)
            windows_by_mol[mid_s] = list(zip(mlo.tolist(), mhi.tolist()))

    if not windows_by_mol:
        return 0, 0

    glyco_deltas = tuple(sorted({r.delta for r in GR.CONJUGATE_REACTIONS}))
    all_deltas = list(dict.fromkeys(list(VNG.UNIQUE_DELTAS) + list(glyco_deltas)))
    proposed = VNG.propose_novel_formulas(
        molecules,
        windows_by_mol,
        spec,
        ref,
        pidx,
        known_formula_keys=idx.keys,
        hidden=hidden,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        deltas=all_deltas,
        min_modcos=min_modcos,
        min_matched_peaks=2,
    )

    llr_idx = fscore.SCORES.index("llr")
    n_mols_added = 0
    n_formulas_added = 0

    for mid in molecules:
        mid_s = str(mid)
        prop = proposed.get(mid_s)
        if not prop:
            continue
        fks = sorted(prop.keys())
        g = spec_groups.get(mid_s)
        llrs = np.full(len(fks), np.nan, dtype=np.float64)
        if g is not None and not g.empty:
            norm_specs = []
            for mzs_r, its_r, pmz_r, raw_a in zip(
                g["ms2_mzs"].tolist(),
                g["ms2_normalized_intensities"].tolist(),
                g["precursor_mz"].to_numpy(dtype=np.float64).tolist(),
                g["adduct"].tolist(),
            ):
                na = norm_adduct(raw_a)
                if na is not None:
                    norm_specs.append((mzs_r, its_r, pmz_r, na))
            usable = fspec.spectra_of_specs(norm_specs)
            if usable:
                counts = rules.unpack_keys(np.array(fks, dtype=np.uint64))
                sc = fscore.formula_scores(
                    counts,
                    usable,
                    window=sc_cfg["chance_window"],
                    prior=sc_cfg["density_prior"],
                )
                llrs = np.asarray(sc[:, llr_idx], dtype=np.float64)
                if use_ppm_pen:
                    cons = consensus_by_mol[mid_s]
                    ppm_dev = (rules.mass_of(counts) - cons) / cons * 1e6
                    pen = frstage.ppm_penalty(
                        ppm_dev,
                        sc_cfg["ppm_penalty_free"],
                        sc_cfg["ppm_penalty_slope"],
                        sc_cfg["ppm_penalty_cap"],
                    )
                    llrs = llrs - pen

        n_known_f = len(top_formulas.get(mid_s, ()))
        best_known_llr = float(best_known_llr_by_mol.get(mid_s, -1e9))
        accepted: list[tuple[float, float, int]] = []
        for fk, llr_raw in zip(fks, llrs.tolist()):
            if not math.isfinite(llr_raw):
                continue
            llr_val = float(llr_raw)
            if n_known_f == 0 or llr_val > best_known_llr:
                accepted.append((llr_val, float(prop[fk]["max_modcos"]), int(fk)))
        if not accepted:
            continue
        accepted.sort(key=lambda x: (-x[0], -x[1], x[2]))
        chosen = accepted[:max_formulas]
        existing = top_formulas.setdefault(mid_s, [])
        max_known_frank = max((rnk for (m_k, _), (_, rnk) in mol_fk_to_f.items() if m_k == mid_s), default=0)
        next_frank = 1 if n_known_f == 0 else (max_known_frank + 1)
        added_here = 0
        for llr_val, _, nfk in chosen:
            if (mid_s, nfk) not in mol_fk_to_f:
                mol_fk_to_f[(mid_s, nfk)] = (llr_val, next_frank)
                next_frank += 1
            if nfk not in existing:
                existing.append(nfk)
                added_here += 1
        if added_here > 0:
            n_mols_added += 1
            n_formulas_added += added_here

    return n_mols_added, n_formulas_added


def apply_deep_reach_post_stage(
    *,
    ranked: pa.Table,
    mt: pa.Table,
    molecules: list[str],
    mol: np.ndarray,
    keys,
    col: Mapping[str, np.ndarray],
    kept: np.ndarray,
    s: Mapping[str, Any],
    term: np.ndarray,
    short: np.ndarray | None,
    spec: Mapping[str, Any],
    spectra_path: Path,
    c_record: Mapping[str, Any],
    cfg: combiner.Configuration,
    opts: Mapping[str, Any],
    reference,
    mode_hide,
    ranker,
    glacier,
    combiner_v2_cfg: Mapping[str, Any] | None,
    cv2_new_sp_short: np.ndarray | None,
    per_ckpt_cos: Mapping[str, Any] | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    eff_neg_null_energy: str,
    keep: int,
    threads: int | None = None,
    processes: int | None = None,
    index_path: str | Path | None = None,
    virtual_scorer_fn=None,
    ann: np.ndarray | None = None,
    capture: dict[str, Any] | None = None,
    log=print,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Run Track 3 Item 5 unified deep reach (`vnp_1step` + `vnp_2step` + `regio_swap`) post-stage
    and inject up to `kmax <= 2` zero-prior candidates into `ranked` & `mt`.

    Enforces:
      - Zero leakage: honors `mode_hide` (`hidden` + `excluded_parent_keys_by_mol`) and `known_keys_by_mol`.
      - Zero harm: `UnifiedAdmissionPolicy(..., protect_top_m=2, protect_library_hits=True)` leaves ranks
        `1..max(2, min_place-1)` and all library-promoted hits unconditionally untouched (`H_top1 == 0.0000`).
      - Zero database prior (`prior = 0.0`) on all generated candidates.
      - Exact schema compatibility with `RANKED_SCHEMA`, `MOLECULE_SCHEMA`, and `pipeline/submission.py`.

    `capture` (default None: no effect on any output): a dict that receives this stage's internal per-molecule state
    (scored one-hop rows, parent index, calibration statistics) for a later post-stage (`pipeline/c3_placer/live_stage.py`).
    """
    from pipeline.isomer_rank.fusion import MAX_GUESSES, MOLECULE_SCHEMA, RANKED_SCHEMA

    t0 = time.time()
    policy = UnifiedAdmissionPolicy(
        kmax=int(opts.get("deep_reach_kmax", 2)),
        protect_top_m=2,
        min_place=int(opts.get("deep_reach_min_place", 4)),
        protect_library_hits=True,
        enable_vnp1=True,
        enable_vnp2=True,
        enable_regio=True,
        min_vnp1_modcos=float(opts.get("deep_reach_min_vnp1_modcos", 0.65)),
        min_vnp2_modcos=float(opts.get("deep_reach_min_vnp2_modcos", 0.68)),
        vnp1_sp_margin=float(opts.get("deep_reach_vnp1_sp_margin", -2.0)),
        vnp2_sp_margin=float(opts.get("deep_reach_vnp2_sp_margin", -1.0)),
        regio_sp_margin=float(opts.get("deep_reach_regio_sp_margin", 1.5)),
        sp_slot_margin=float(opts.get("deep_reach_sp_slot_margin", 1.0)),
    )
    policy.validate()
    stage1_mode = str(opts.get("deep_reach_stage1_mode", "ens4"))
    if stage1_mode not in ("ens4", "flare_v2"):
        raise ValueError(f"deep_reach_stage1_mode must be 'ens4' or 'flare_v2', got {stage1_mode!r}")
    vnp1_cap = int(opts.get("deep_reach_vnp1_cap", 4))
    vnp2_cap = int(opts.get("deep_reach_vnp2_cap", 2))
    regio_cap = int(opts.get("deep_reach_regio_cap", 2))
    use_glyco = bool(opts.get("deep_reach_glyco_recomb", False))
    use_mmp = bool(opts.get("deep_reach_mmp_edit", False))
    mmp_lib_opt = opts.get("deep_reach_mmp_lib")
    specialist_dir = opts.get("deep_reach_specialist_dir")
    specialist_prob_thr = float(opts.get("deep_reach_specialist_prob_threshold", 0.12))
    regio_slot_margin = float(opts.get("deep_reach_regio_slot_margin", 2.5))

    specialist_model = None
    specialist_policy = None
    shift_specialist_dir = opts.get("deep_reach_shift_specialist_dir")
    shift_blend_weight = float(opts.get("deep_reach_shift_blend_weight") if opts.get("deep_reach_shift_blend_weight") is not None else 0.5)
    shift_specialist_model = None
    multicond_specialist_dir = opts.get("deep_reach_multicond_specialist_dir")
    multicond_specialist_model = None
    multicond_specialist_policy = None
    multicond_specialist_blend_w = 1.0
    bayes_allocator_file = opts.get("deep_reach_bayes_allocator_file")
    bayes_allocator = None
    if multicond_specialist_dir is not None:
        from pipeline.isomer_rank import local_isomer_reranker as LIR
        from pipeline.isomer_rank import specialist_multicond as SM

        multicond_specialist_model, _mc_pol, _mc_rec = SM.load_multicond_specialist(multicond_specialist_dir)
        multicond_specialist_blend_w = float(((_mc_rec.get("provenance") or {}).get("blend_multicond_weight", 1.0)))
        _mc_pol_dict = asdict(_mc_pol)
        _mc_pol_dict["protect_library_hits"] = True
        multicond_specialist_policy = LIR.SpecialistAdmissionPolicy(**_mc_pol_dict)
        multicond_specialist_policy.validate()
    if bayes_allocator_file is not None:
        from pipeline.isomer_rank import bayes_slot_allocator as BSA

        bayes_allocator = BSA.BayesSlotAllocator.load_json(Path(bayes_allocator_file))
    predicted_parent_store = opts.get("deep_reach_predicted_parent_store")
    predicted_parent_min_modcos = float(opts.get("deep_reach_predicted_parent_min_modcos", 0.60))
    predicted_parent_k = int(opts.get("deep_reach_predicted_parent_k", 20))
    predicted_parent_min_place = int(opts.get("deep_reach_predicted_parent_min_place", 4))
    predicted_parent_metric = str(opts.get("deep_reach_predicted_parent_metric", "modcos") or "modcos")
    predicted_parent_max_parents = int(opts.get("deep_reach_predicted_parent_max_parents", 12))
    formula_rescue_enabled = bool(opts.get("deep_reach_formula_rescue", False))
    formula_rescue_min_modcos = float(opts.get("deep_reach_formula_rescue_min_modcos", 0.68))
    formula_rescue_cap = int(opts.get("deep_reach_formula_rescue_cap", 16))
    formula_rescue_min_place = int(opts.get("deep_reach_formula_rescue_min_place", 4))
    if specialist_dir is not None:
        from pipeline.isomer_rank import local_isomer_reranker as LIR

        specialist_model, base_sp_policy, _ = LIR.load_production_specialist(specialist_dir)
        specialist_policy = LIR.SpecialistAdmissionPolicy(
            kmax=policy.kmax,
            protect_top_m=2,
            min_place=policy.min_place,
            protect_library_hits=True,
            prob_threshold_slot1=specialist_prob_thr,
            prob_threshold_slot2=specialist_prob_thr,
            min_sp_minus_maxk=base_sp_policy.min_sp_minus_maxk,
            sp_slot_margin=policy.sp_slot_margin,
            regio_slot_margin=regio_slot_margin,
            **_specialist_tier_kwargs(opts),
        )
        specialist_policy.validate()
        if shift_specialist_dir is not None:
            shift_specialist_model, _, _ = LIR.load_production_specialist(shift_specialist_dir)
            if getattr(shift_specialist_model, "feature_schema", None) != LIR.FEATURE_SCHEMA_V1_SHIFT:
                raise ValueError(
                    f"deep_reach_shift_specialist_dir must use schema {LIR.FEATURE_SCHEMA_V1_SHIFT!r}, "
                    f"got {getattr(shift_specialist_model, 'feature_schema', None)!r}"
                )

    device = VNS._detect_runtime_device()
    n_mol = len(molecules)
    n_proc = max(1, int(processes or 1))

    def _telemetry(
        n_vnp1: int = 0,
        n_vnp2: int = 0,
        n_regio: int = 0,
        n_glyco: int = 0,
        n_mmp: int = 0,
        n_merged: int = 0,
        n_scored: int = 0,
        n_admitted: int = 0,
        admitted_by_source: dict[str, int] | None = None,
        e180_parents_excluded: int = 0,
        n_novel_formula_mols: int = 0,
        n_novel_formulas_proposed: int = 0,
        n_empty_shortlist_admitted: int = 0,
        shift_stats: dict[str, int] | None = None,
        predicted_parent_stats: dict[str, Any] | None = None,
        formula_rescue_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "enabled": True,
            "stage1_mode": stage1_mode,
            "caps": {"vnp1": vnp1_cap, "vnp2": vnp2_cap, "regio": regio_cap},
            "glyco_recomb": use_glyco,
            "mmp_edit": use_mmp,
            "specialist_enabled": specialist_model is not None,
            "specialist_dir": str(specialist_dir) if specialist_dir is not None else None,
            "shift_specialist_enabled": shift_specialist_model is not None,
            "shift_specialist_dir": str(shift_specialist_dir) if shift_specialist_dir is not None else None,
            "shift_blend_weight": shift_blend_weight if shift_specialist_model is not None else None,
            "multicond_specialist_enabled": multicond_specialist_model is not None,
            "multicond_specialist_dir": str(multicond_specialist_dir) if multicond_specialist_dir is not None else None,
            "multicond_specialist_schema": getattr(multicond_specialist_model, "feature_schema", None) if multicond_specialist_model is not None else None,
            "multicond_specialist_blend_weight": multicond_specialist_blend_w if multicond_specialist_model is not None else None,
            "bayes_allocator_enabled": bayes_allocator is not None,
            "shift_stats": dict(shift_stats) if shift_stats is not None else None,
            "predicted_parent_enabled": predicted_parent_store is not None,
            "predicted_parent_stats": dict(predicted_parent_stats) if predicted_parent_stats is not None else None,
            "formula_rescue_enabled": formula_rescue_enabled,
            "formula_rescue_stats": dict(formula_rescue_stats) if formula_rescue_stats is not None else None,
            "policy": (
                asdict(multicond_specialist_policy)
                if (multicond_specialist_policy is not None and bayes_allocator is None)
                else (asdict(specialist_policy) if specialist_policy is not None else asdict(policy))
            ),
            "e180_parents_excluded": int(e180_parents_excluded),
            "n_novel_formula_mols": int(n_novel_formula_mols),
            "n_novel_formulas_proposed": int(n_novel_formulas_proposed),
            "n_empty_shortlist_admitted": int(n_empty_shortlist_admitted),
            "n_vnp1_generated": int(n_vnp1),
            "n_vnp2_generated": int(n_vnp2),
            "n_regio_prefiltered": int(n_regio),
            "n_glyco_generated": int(n_glyco),
            "n_mmp_generated": int(n_mmp),
            "n_merged_novel": int(n_merged),
            "n_scored": int(n_scored),
            "n_admitted": int(n_admitted),
            "admitted_by_source": dict(admitted_by_source or {}),
            "mean_admitted_per_mol": round(float(n_admitted) / max(1, n_mol), 6),
            "seconds": round(time.time() - t0, 2),
            "device": device,
        }

    if n_mol == 0:
        return ranked, mt, _telemetry()

    idx_meta = c_record.get("index")
    resolved_idx_path = (
        Path(index_path)
        if index_path is not None
        else (Path(idx_meta["path"]) if isinstance(idx_meta, dict) and idx_meta.get("path") else INDEX_DIR)
    )
    idx = Index(resolved_idx_path)

    # Known candidate keys, top-2 formulas, and formula_key -> (formula_llr, formula_rank) per molecule
    keys_list = keys.to_pylist()
    fkeys = np.asarray(col["formula_key"], np.uint64)
    franks = np.asarray(col["formula_rank"], np.int64)
    f_scores = (
        np.nan_to_num(np.asarray(s["formula"], np.float64), nan=0.0)
        if s.get("formula") is not None
        else np.zeros(len(mol), np.float64)
    )
    order_m = np.argsort(mol, kind="mergesort")
    sorted_m = mol[order_m]
    starts_m = np.searchsorted(sorted_m, np.arange(n_mol))
    ends_m = np.r_[starts_m[1:], len(order_m)]

    known_keys_by_mol: dict[str, set[str]] = {}
    top_formulas: dict[str, list[int]] = {}
    mol_fk_to_f: dict[tuple[str, int], tuple[float, int]] = {}
    best_known_llr_by_mol: dict[str, float] = {}
    for mi, mid in enumerate(molecules):
        rows_m = order_m[starts_m[mi] : ends_m[mi]]
        known_keys_by_mol[mid] = {str(keys_list[r]) for r in rows_m}
        if len(rows_m) == 0:
            top_formulas[mid] = []
            continue
        f_m = f_scores[rows_m]
        fin_f = f_m[np.isfinite(f_m)]
        if len(fin_f):
            best_known_llr_by_mol[mid] = float(np.max(fin_f))
        o_fr = np.argsort(franks[rows_m], kind="mergesort")
        seen_f: list[int] = []
        for r in rows_m[o_fr]:
            fk = int(fkeys[r])
            fr_val = int(franks[r])
            if (mid, fk) not in mol_fk_to_f:
                mol_fk_to_f[(mid, fk)] = (float(f_scores[r]), fr_val)
            if fk not in seen_f:
                seen_f.append(fk)
                if len(seen_f) >= 2:
                    break
        top_formulas[mid] = seen_f

    # Calibration stats from known candidates (shared by regio prefilter & Stage-2 neural scoring)
    rk_stats = None
    if per_ckpt_cos is not None and "__ordered__" in per_ckpt_cos:
        rk_stats = VNS._compute_runtime_rk_stats(per_ckpt_cos["__ordered__"], mol, n_mol)
    comb_offsets = None
    if combiner_v2_cfg is not None and short is not None and cv2_new_sp_short is not None:
        rk_ref_all = (
            raw_ranker_cos_before_flare
            if raw_ranker_cos_before_flare is not None
            else np.zeros(len(mol), np.float64)
        )
        comb_offsets = VNS._compute_runtime_comb_offsets(
            combiner_v2_cfg,
            mol,
            short,
            n_mol,
            cv2_new_sp_short,
            rk_ref_all,
            raw_glacier_before_iceberg,
            raw_fl_v1_short,
            raw_fl_v2_short,
            raw_ice_short,
        )

    # Max known ranker z-score per molecule (for regio_swap Stage-1 pre-filter)
    max_known_rk: dict[str, float] = {}
    if raw_ranker_cos_before_flare is not None:
        rk_ref = np.asarray(raw_ranker_cos_before_flare, np.float64)
    elif per_ckpt_cos is not None and "__ordered__" in per_ckpt_cos:
        rk_ref = scorers.combine_checkpoint_cosines(per_ckpt_cos["__ordered__"], mol, mode="zscore_mean")
    else:
        rk_ref = None
    for mi, mid in enumerate(molecules):
        if rk_ref is None:
            max_known_rk[mid] = -1e9
            continue
        rows_m = order_m[starts_m[mi] : ends_m[mi]]
        vals = rk_ref[rows_m]
        fin = vals[np.isfinite(vals)]
        max_known_rk[mid] = float(np.max(fin)) if len(fin) else -1e9

    # Reference setup (shared by vnp1, vnp2, glyco_recomb, mmp_edit, and #51b novel-formula rescue)
    ref = None
    pidx = None
    hidden = None
    e180_parents_excluded = 0
    n_novel_formula_mols = 0
    n_novel_formulas_proposed = 0
    excluded_parent_keys_by_mol: dict[str, set[str]] = {}
    if reference is not None:
        ref = reference if isinstance(reference, Reference) else Reference(reference)
        pidx_exclude_keys = _load_e180_exclude_keys(opts)
        pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=pidx_exclude_keys)
        e180_parents_excluded = int(getattr(pidx, "n_excluded_keys", 0))
        if mode_hide is not None:
            hidden, _ = read_hide(mode_hide, molecules, ref)
            if hidden is not None and len(hidden) > 0:
                hm = hidden // ref.n
                hr = hidden % ref.n
                h_kidx = ref.spectrum_key[hr]
                for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                    mid_h = molecules[mi_h]
                    k_val = ref.keys[ki_h]
                    k_str = k_val.decode("ascii") if isinstance(k_val, (bytes, np.bytes_)) else str(k_val)
                    excluded_parent_keys_by_mol.setdefault(mid_h, set()).add(k_str)
        if bool(opts.get("reach_novel_formula_rescue", False)):
            n_novel_formula_mols, n_novel_formulas_proposed = _apply_novel_formula_rescue(
                molecules,
                top_formulas,
                mol_fk_to_f,
                best_known_llr_by_mol,
                spectra_path,
                spec,
                ref,
                pidx,
                idx,
                c_record=c_record,
                opts=opts,
                hidden=hidden,
                excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
            )

    # Map ranked table rows by molecule_id (preserving exact order)
    ranked_cols = {name: ranked.column(name).to_pylist() for name in RANKED_SCHEMA.names}
    mol_to_ridx: dict[str, list[int]] = {}
    for ri, mid in enumerate(ranked_cols["molecule_id"]):
        mol_to_ridx.setdefault(mid, []).append(ri)

    if capture is not None:
        capture.update(idx=idx, ref=ref, pidx=pidx, hidden=hidden, excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
                       top_formulas=top_formulas, mol_fk_to_f=mol_fk_to_f, known_keys_by_mol=known_keys_by_mol,
                       rk_stats=rk_stats, comb_offsets=comb_offsets, device=device, novels_ready_by_mol={})

    # Top-5 known seeds for regio_swap / glyco_core / mmp_seed_df0
    seeds: dict[str, list[dict[str, Any]]] = {}
    for mid in molecules:
        ridxs = mol_to_ridx.get(mid, [])
        seeds[mid] = [
            {
                "smiles": str(ranked_cols["smiles"][ri]),
                "formula_key": int(ranked_cols["formula_key"][ri]),
                "rank": i,
                "score": float(ranked_cols["score"][ri] or 0.0),
                "key": str(ranked_cols["key"][ri]),
            }
            for i, ri in enumerate(ridxs[:5], start=1)
        ]

    v1_by_mol: dict[str, list[dict[str, Any]]] = {mid: [] for mid in molecules}
    v2_by_mol: dict[str, list[dict[str, Any]]] = {mid: [] for mid in molecules}
    vr_by_mol: dict[str, list[dict[str, Any]]] = {mid: [] for mid in molecules}

    if stage1_mode == "flare_v2":
        from pipeline.isomer_rank import deep_reach_wide as DRW

        # The one cross-source Stage-1 budget of Reach v3 part (b) (`WideStage1Config.unified_total_cap`) was not
        # kept (track2_reach_v3_placement: `dirs` DROP); the live stage always uses the per-source caps.
        wide_cfg = DRW.WideStage1Config(
            vnp1_cap=vnp1_cap,
            vnp2_cap=vnp2_cap,
            regio_cap=regio_cap,
            use_flare_v2=(opts.get("flare_v2_checkpoint") is not None),
        )
        wide_cfg.validate()
        if ref is not None and pidx is not None:
            if vnp1_cap > 0:
                p1, _ = VNG.find_grounded_parents(
                    molecules,
                    top_formulas,
                    spec,
                    ref,
                    pidx,
                    hidden=hidden,
                    excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
                    max_parents_per_mol=wide_cfg.max_vnp1_parents,
                    min_modcos=wide_cfg.min_gen_vnp1_modcos,
                    min_matched_peaks=policy.min_vnp1_matched,
                )
                v1_raw, _ = VNG.generate_grounded_virtual_candidates(
                    p1, idx, deleted_keys_by_mol=None, max_virtual_per_mol=wide_cfg.max_raw_vnp1_per_mol, processes=n_proc,
                )
            else:
                v1_raw = {mid: [] for mid in molecules}
            if vnp2_cap > 0:
                p2, _ = DRW.find_grounded_2step_parents(
                    molecules,
                    top_formulas,
                    spec,
                    ref,
                    pidx,
                    hidden=hidden,
                    excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
                    max_parents_per_mol=wide_cfg.max_vnp2_parents,
                    min_modcos=wide_cfg.min_gen_vnp2_modcos,
                    min_matched_peaks=policy.min_vnp2_matched,
                )
                v2_raw, _ = DRW.generate_raw_2step_candidates(
                    p2, idx, deleted_keys_by_mol=None, max_virtual_per_mol=wide_cfg.max_raw_vnp2_per_mol, processes=n_proc,
                )
            else:
                v2_raw = {mid: [] for mid in molecules}
        else:
            v1_raw = {mid: [] for mid in molecules}
            v2_raw = {mid: [] for mid in molecules}

        if regio_cap > 0:
            vr_raw, _ = DRW.generate_raw_regio_swap_candidates(
                seeds,
                idx,
                deleted_keys_by_mol=None,
                max_candidates_per_mol=wide_cfg.max_raw_regio_per_mol,
                paired_cap_per_seed=wide_cfg.paired_cap_per_seed,
                include_paired=wide_cfg.include_paired,
                processes=n_proc,
            )
        else:
            vr_raw = {mid: [] for mid in molecules}

        if virtual_scorer_fn is not None and rk_stats is None:
            # Lightweight unit-test path when a mock scorer is supplied without real ens4/FLARE checkpoints
            pairs_to_verify: list[tuple[str, int]] = []
            for src_map, cap in ((v1_raw, vnp1_cap), (v2_raw, vnp2_cap), (vr_raw, regio_cap)):
                if cap <= 0:
                    continue
                for mid in molecules:
                    for r in src_map.get(mid, ())[: cap + 2]:
                        pairs_to_verify.append((str(r["smiles"]), int(r["formula_key"])))
            ek_map = RG.resolve_exact_keys(list(dict.fromkeys(pairs_to_verify)), workers=min(n_proc, 4)) if pairs_to_verify else {}
            for dst_map, src_map, cap in ((v1_by_mol, v1_raw, vnp1_cap), (v2_by_mol, v2_raw, vnp2_cap), (vr_by_mol, vr_raw, regio_cap)):
                for mid in molecules:
                    kset = known_keys_by_mol.get(mid, set())
                    seen_k: set[str] = set()
                    kept_r: list[dict[str, Any]] = []
                    for r in src_map.get(mid, ())[: cap + 2]:
                        ck = ek_map.get((str(r["smiles"]), int(r["formula_key"])))
                        if not ck or ck in kset or ck in seen_k:
                            continue
                        seen_k.add(ck)
                        rc = dict(r)
                        rc["key"] = ck
                        kept_r.append(rc)
                        if len(kept_r) >= cap:
                            break
                    dst_map[mid] = kept_r
            merged_base = DRW.merge_three_sources(molecules, v1_by_mol, v2_by_mol, vr_by_mol)
            n_vnp1 = sum(len(v) for v in v1_by_mol.values())
            n_vnp2 = sum(len(v) for v in v2_by_mol.values())
            n_regio = sum(len(v) for v in vr_by_mol.values())
        else:
            merged_base, _ = DRW.prefilter_wide_stage1(
                "live",
                molecules,
                v1_raw,
                v2_raw,
                vr_raw,
                spectra_path,
                rk_stats,
                max_known_rk,
                idx,
                wide_cfg,
                deleted_keys_by_mol=None,
                flare_v2_ckpt=opts.get("flare_v2_checkpoint"),
                flare_v2_adduct_weights=opts.get("flare_v2_adduct_weights"),
                cfg_ranker=cfg,
                ranker=ranker,
                multispec_pool_mode=opts.get("multispec_pool_mode", "linear"),
                threads=threads,
                processes=n_proc,
                log=log,
            )
            n_vnp1 = sum(1 for cl in merged_base.values() for r in cl if r.get("has_vnp1"))
            n_vnp2 = sum(1 for cl in merged_base.values() for r in cl if r.get("has_vnp2"))
            n_regio = sum(1 for cl in merged_base.values() for r in cl if r.get("has_regio"))
    else:
        # Legacy `ens4` Stage-1 path (100% bit-exact with `wave_d_s4_t1a_deep_reach` when caps=(4,2,2))
        if ref is not None and pidx is not None:
            if vnp1_cap > 0:
                min_gen_v1 = min(0.58, policy.min_vnp1_modcos)
                p1, _ = VNG.find_grounded_parents(
                    molecules,
                    top_formulas,
                    spec,
                    ref,
                    pidx,
                    hidden=hidden,
                    excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
                    max_parents_per_mol=12,
                    min_modcos=min_gen_v1,
                    min_matched_peaks=policy.min_vnp1_matched,
                )
                v1_by_mol, _ = VNG.generate_grounded_virtual_candidates(
                    p1, idx, deleted_keys_by_mol=None, max_virtual_per_mol=vnp1_cap, processes=n_proc,
                )
            if vnp2_cap > 0:
                min_gen_v2 = min(0.62, policy.min_vnp2_modcos)
                p2, _ = DRG.find_grounded_2step_parents(
                    molecules,
                    top_formulas,
                    spec,
                    ref,
                    pidx,
                    hidden=hidden,
                    excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
                    max_parents_per_mol=6,
                    min_modcos=min_gen_v2,
                    min_matched_peaks=policy.min_vnp2_matched,
                )
                v2_by_mol, _ = DRG.generate_grounded_2step_candidates(
                    p2, idx, deleted_keys_by_mol=None, max_virtual_per_mol=vnp2_cap, processes=n_proc,
                )

        if regio_cap > 0:
            vr_raw, _ = DRG.generate_regio_swap_candidates(
                seeds,
                idx,
                deleted_keys_by_mol=None,
                max_candidates_per_mol=120,
                paired_cap_per_seed=16,
                include_paired=True,
                key_mode="plain_ik14",
                processes=n_proc,
            )
            if virtual_scorer_fn is not None and rk_stats is None:
                # Lightweight unit-test path when a mock scorer is supplied without real ens4 checkpoints
                pairs_to_verify = []
                for mid in molecules:
                    for r in vr_raw.get(mid, ())[: regio_cap + 1]:
                        pairs_to_verify.append((str(r["smiles"]), int(r["formula_key"])))
                ek_map = RG.resolve_exact_keys(pairs_to_verify, workers=min(n_proc, 4)) if pairs_to_verify else {}
                for mid in molecules:
                    kset = known_keys_by_mol.get(mid, set())
                    seen_k = set()
                    kept_r = []
                    for r in vr_raw.get(mid, ())[: regio_cap + 1]:
                        ck = ek_map.get((str(r["smiles"]), int(r["formula_key"])))
                        if not ck or ck in kset or ck in seen_k:
                            continue
                        seen_k.add(ck)
                        rc = dict(r)
                        rc["key"] = ck
                        kept_r.append(rc)
                        if len(kept_r) >= regio_cap:
                            break
                    vr_by_mol[mid] = kept_r
            else:
                vr_by_mol = prefilter_regio_with_ens4(
                    "live",
                    molecules,
                    vr_raw,
                    spectra_path,
                    rk_stats,
                    max_known_rk,
                    idx,
                    deleted_keys_by_mol=None,
                    max_keep_per_mol=regio_cap,
                    min_rk_vs_known_top=-0.015,
                    cfg=cfg,
                    ranker=ranker,
                    threads=threads,
                    processes=n_proc,
                    multispec_pool_mode=opts.get("multispec_pool_mode", "linear"),
                    log=log,
                )

        n_vnp1 = sum(len(v) for v in v1_by_mol.values())
        n_vnp2 = sum(len(v) for v in v2_by_mol.values())
        n_regio = sum(len(v) for v in vr_by_mol.values())
        merged_base = DRG.merge_three_sources(molecules, v1_by_mol, v2_by_mol, vr_by_mol)

    # Optional Reach v2 Source 4: Glycoside & Acyl-Conjugate Recombination
    glyco_by_mol: dict[str, list[dict[str, Any]]] | None = None
    n_glyco = 0
    if use_glyco:
        from pipeline.formula_to_isomer import glyco_recomb as GR

        ms2_ev = GR.detect_ms2_conjugate_evidence(molecules, spec)
        gp_cands: dict[str, list[dict[str, Any]]] = {mid: [] for mid in molecules}
        if ref is not None and pidx is not None:
            gp_parents, _ = GR.find_grounded_conjugate_parents(
                molecules,
                top_formulas,
                spec,
                ref,
                pidx,
                hidden=hidden,
                excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
                max_parents_per_mol=8,
                min_modcos=0.55,
            )
            gp_cands, _ = GR.generate_conjugate_recomb_candidates(
                gp_parents,
                idx,
                ms2_evidence_by_mol=ms2_ev,
                deleted_keys_by_mol=None,
                max_virtual_per_mol=4,
                processes=n_proc,
            )
        gc_cands, _ = GR.generate_core_recomb_candidates(
            seeds,
            idx,
            deleted_keys_by_mol=None,
            max_candidates_per_mol=4,
            processes=n_proc,
        )
        glyco_by_mol = GR.merge_glyco_sources(molecules, gp_cands, gc_cands)
        n_glyco = sum(len(v) for v in glyco_by_mol.values())

    # Optional Reach v2 Source 5: COCONUT 2.0 MMP Exact-ΔFormula Edit Generator
    mmp_by_mol: dict[str, list[dict[str, Any]]] | None = None
    n_mmp = 0
    if use_mmp:
        from pipeline.formula_to_isomer import mmp_edit_gen as MEG

        resolved_mmp_lib = (
            Path(mmp_lib_opt)
            if mmp_lib_opt is not None
            else (INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
        )
        mmp_lib = MEG.MMPLibrary.from_json(resolved_mmp_lib)
        mp_cands: dict[str, list[dict[str, Any]]] = {mid: [] for mid in molecules}
        if ref is not None and pidx is not None:
            mp_parents, _ = MEG.find_mmp_grounded_parents(
                molecules,
                top_formulas,
                spec,
                ref,
                pidx,
                mmp_lib,
                hidden=hidden,
                excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
                max_parents_per_mol=12,
                min_modcos=0.50,
            )
            mp_cands, _ = MEG.generate_mmp_parent_edits(
                mp_parents,
                idx,
                mmp_lib,
                deleted_keys_by_mol=None,
                max_candidates_per_mol=4,
                max_products_per_parent=8,
            )
        ms_cands, _ = MEG.generate_mmp_seed_edits(
            seeds,
            idx,
            mmp_lib,
            deleted_keys_by_mol=None,
            max_candidates_per_mol=4,
            max_products_per_seed=12,
        )
        mmp_by_mol = MEG.merge_mmp_sources(molecules, mp_cands, ms_cands)
        n_mmp = sum(len(v) for v in mmp_by_mol.values())

    merged_by_mol = merge_reach_v2_sources(
        molecules,
        merged_base,
        glyco_by_mol=glyco_by_mol,
        mmp_by_mol=mmp_by_mol,
    )
    flat_novels: list[dict[str, Any]] = []
    for mid in molecules:
        kset = known_keys_by_mol.get(mid, set())
        for r in merged_by_mol.get(mid, ()):
            if str(r["key"]) in kset:
                continue
            flat_novels.append(r)

    n_merged = len(flat_novels)
    if n_merged == 0 and predicted_parent_store is None and not formula_rescue_enabled:
        tel = _telemetry(
            n_vnp1=n_vnp1, n_vnp2=n_vnp2, n_regio=n_regio,
            n_glyco=n_glyco, n_mmp=n_mmp, n_merged=0,
            e180_parents_excluded=e180_parents_excluded,
            n_novel_formula_mols=n_novel_formula_mols,
            n_novel_formulas_proposed=n_novel_formulas_proposed,
        )
        log(f"  Track 3 deep reach: 0 novel candidates ({tel['seconds']} s, device={device})")
        return ranked, mt, tel

    # Stage-2 live neural scoring (ens4_AB_ema + GLACIER v2 + FLARE v1+v2 + ICEBERG backfill)
    score_details: dict[str, np.ndarray] | None = None
    if n_merged == 0:
        sp_v = np.zeros(0, dtype=np.float64)
        gl_v = np.zeros(0, dtype=np.float64)
    elif virtual_scorer_fn is not None:
        v_res = virtual_scorer_fn(flat_novels, rk_stats=rk_stats, comb_offsets=comb_offsets)
        if isinstance(v_res, tuple) and len(v_res) == 3:
            sp_v, gl_v, score_details = v_res
        else:
            sp_v, gl_v = v_res
        sp_v = np.asarray(sp_v, np.float64)
        gl_v = np.asarray(gl_v, np.float64)
    elif specialist_model is not None:
        sp_v, gl_v, score_details = VNS._score_virtual_candidates_runtime(
            molecules=molecules,
            virt_rows=flat_novels,
            spectra_path=spectra_path,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=n_proc,
            return_details=True,
            log=log,
        )
    else:
        sp_v, gl_v = VNS._score_virtual_candidates_runtime(
            molecules=molecules,
            virt_rows=flat_novels,
            spectra_path=spectra_path,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=n_proc,
            log=log,
        )
    n_scored = int(np.isfinite(sp_v).sum())

    scored_by_mol: dict[str, list[dict[str, Any]]] = {}
    for idx_n, (nr, sv, gv) in enumerate(zip(flat_novels, sp_v.tolist(), gl_v.tolist())):
        mid = str(nr["molecule_id"])
        rec_sc = {**nr, "sp_neural": float(sv), "glacier_v2": float(gv)}
        if score_details is not None:
            for dkey in ("rk_v", "ranker_z", "flare_v1", "flare_v2", "iceberg_bf", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
                if dkey in score_details:
                    rec_sc[dkey] = float(score_details[dkey][idx_n])
            if "rk_v" in rec_sc and "ranker_z" not in rec_sc:
                rec_sc["ranker_z"] = rec_sc["rk_v"]
        scored_by_mol.setdefault(mid, []).append(rec_sc)

    known_ch_max = (
        _compute_known_channel_max_by_mol(
            molecules,
            mol,
            short,
            raw_ranker_cos_before_flare,
            raw_glacier_before_iceberg,
            raw_fl_v1_short,
            raw_fl_v2_short,
        )
        if (specialist_model is not None or multicond_specialist_model is not None or bayes_allocator is not None)
        else {}
    )

    # Pure zero-prior neural spectral score for known candidates (exact combiner_v2 sp on shortlist)
    known_sp_all = (
        np.nan_to_num(np.asarray(s["spectral"], np.float64), nan=0.0)
        if s.get("spectral") is not None
        else np.zeros(len(mol), np.float64)
    )
    if combiner_v2_cfg is not None and short is not None and cv2_new_sp_short is not None:
        known_sp_all = known_sp_all.copy()
        known_sp_all[short] = cv2_new_sp_short
    else:
        known_sp_all = known_sp_all + np.nan_to_num(np.asarray(term, np.float64), nan=0.0)
    kept_sp = known_sp_all[kept]

    top_k_window = min(MAX_GUESSES, int(keep))
    out_cols: dict[str, list[Any]] = {name: [] for name in RANKED_SCHEMA.names}
    n_admitted = 0
    n_empty_shortlist_admitted = 0
    admitted_by_source: dict[str, int] = {}
    new_n_written: dict[str, int] = {}

    # Pre-build novels_ready_by_mol so #36 live parent GLACIER v2 shift features can batch-simulate once
    novels_ready_by_mol: dict[str, list[dict[str, Any]]] = {}
    for mid in molecules:
        novels_m = scored_by_mol.get(mid, [])
        if not novels_m:
            continue
        ridxs = mol_to_ridx.get(mid, [])
        default_f = (
            (float(ranked_cols["formula"][ridxs[0]] or 0.0), int(ranked_cols["formula_rank"][ridxs[0]]))
            if ridxs
            else (0.0, 1)
        )
        nlist: list[dict[str, Any]] = []
        for nr in novels_m:
            sv = float(nr["sp_neural"])
            if not math.isfinite(sv):
                continue
            fk = int(nr["formula_key"])
            f_val, f_rnk = mol_fk_to_f.get((mid, fk), default_f)
            f_val = float(f_val) if math.isfinite(float(f_val)) else 0.0
            nlist.append({**nr, "formula": f_val, "formula_rank": int(f_rnk), "sp_plus_f": sv + f_val})
        if nlist:
            novels_ready_by_mol[mid] = nlist

    shift_stats: dict[str, int] | None = None
    if shift_specialist_model is not None and novels_ready_by_mol and ref is not None and pidx is not None:
        from pipeline.isomer_rank import parent_shift as PS

        parent_smiles_map = dict(zip(pidx.keys, pidx.smiles))
        q_specs_shift = PS.load_query_spectra_from_parquet(spectra_path, set(novels_ready_by_mol.keys()))
        shift_stats = PS.attach_live_shift_features(
            novels_ready_by_mol,
            q_specs_shift,
            ref,
            parent_smiles_map,
            hide_mol_pos={m: i for i, m in enumerate(molecules)},
            hide_codes=hidden,
            pos_ckpt=opts.get("glacier_pos_checkpoint"),
            neg_ckpt=opts.get("glacier_neg_checkpoint"),
            batch_size=int(opts.get("glacier_batch_size", 64)),
            device=device,
        )

    if capture is not None:
        capture.update(novels_ready_by_mol=novels_ready_by_mol, known_sp_all=known_sp_all)

    n_total_cands = len(mol)
    short_mask_full: np.ndarray | None = None
    rk_full_all: np.ndarray | None = None
    gl_full_all: np.ndarray | None = None
    fl1_full_all: np.ndarray | None = None
    fl2_full_all: np.ndarray | None = None
    ice_full_all: np.ndarray | None = None
    p_sm_map_all: dict[str, str] | None = None
    if bayes_allocator is not None or multicond_specialist_model is not None:
        if short is not None:
            short_arr = np.asarray(short)
            if short_arr.dtype == bool and len(short_arr) == n_total_cands:
                short_mask_full = short_arr
            else:
                short_mask_full = np.zeros(n_total_cands, dtype=bool)
                short_mask_full[short_arr.astype(np.int64, copy=False)] = True
        rk_full_all = (
            np.asarray(raw_ranker_cos_before_flare, dtype=np.float64)
            if raw_ranker_cos_before_flare is not None
            else np.full(n_total_cands, np.nan, dtype=np.float64)
        )
        gl_full_all = (
            np.asarray(raw_glacier_before_iceberg, dtype=np.float64)
            if raw_glacier_before_iceberg is not None
            else np.full(n_total_cands, np.nan, dtype=np.float64)
        )
        fl1_full_all = np.full(n_total_cands, np.nan, dtype=np.float64)
        if raw_fl_v1_short is not None and short is not None:
            fl1_full_all[short] = raw_fl_v1_short
        fl2_full_all = np.full(n_total_cands, np.nan, dtype=np.float64)
        if raw_fl_v2_short is not None and short is not None:
            fl2_full_all[short] = raw_fl_v2_short
        ice_full_all = np.full(n_total_cands, np.nan, dtype=np.float64)
        if raw_ice_short is not None and short is not None:
            ice_full_all[short] = raw_ice_short
        p_sm_map_all = dict(zip(pidx.keys, pidx.smiles)) if pidx is not None else None

    known_rows_by_mol: dict[str, list[dict[str, Any]]] = {}
    admitted_by_mol: dict[str, list[dict[str, Any]]] = {}
    for mi_idx, mid in enumerate(molecules):
        ridxs = mol_to_ridx.get(mid, [])
        novels_ready = novels_ready_by_mol.get(mid, [])
        known_rows: list[dict[str, Any]] = []
        for ri in ridxs:
            f_k = float(ranked_cols["formula"][ri] or 0.0)
            known_rows.append(
                {
                    "molecule_id": mid,
                    "key": str(ranked_cols["key"][ri]),
                    "promoted": bool(ranked_cols["promoted"][ri]),
                    "formula_key": int(ranked_cols["formula_key"][ri]),
                    "formula_rank": int(ranked_cols["formula_rank"][ri]),
                    "formula": f_k,
                    "sp_plus_f": float(kept_sp[ri]) + f_k,
                }
            )
        known_rows_by_mol[mid] = known_rows

        if not novels_ready and not (bayes_allocator is not None and merged_by_mol.get(mid)):
            admitted_by_mol[mid] = known_rows
            continue

        if not ridxs:
            # Zero-known-isomer query (#51b): rank finite neural-scored novel candidates directly.
            ordered_novels = sorted(
                novels_ready,
                key=lambda nr: (-float(nr["sp_plus_f"]), -float(nr.get("parent_modcos", 0.0) or 0.0), str(nr["key"])),
            )[:top_k_window]
            admitted = [
                {
                    "is_generated": True,
                    "key": str(nr["key"]),
                    "smiles": str(nr["smiles"]),
                    "formula_key": int(nr["formula_key"]),
                    "formula_rank": int(nr["formula_rank"]),
                    "score": float(nr["sp_plus_f"]),
                    "formula": float(nr["formula"]),
                    "spectral": float(nr["sp_neural"]),
                    "source": str(nr.get("primary_source") or nr.get("source") or "deep_reach"),
                    "simulated": float(nr.get("glacier_v2", float("nan"))),
                }
                for nr in ordered_novels
            ]
            n_empty_shortlist_admitted += 1
        elif bayes_allocator is not None and (novels_ready or merged_by_mol.get(mid)):
            from pipeline.isomer_rank import bayes_slot_allocator as BSA
            from pipeline.isomer_rank import local_isomer_reranker as LIR
            from pipeline.isomer_rank import specialist_multicond as SM

            # Build live shortlist arrays for this molecule (strictly over in_shortlist == True)
            rows_m = order_m[starts_m[mi_idx] : ends_m[mi_idx]]
            if short_mask_full is not None:
                sl_local = short_mask_full[rows_m] if len(rows_m) > 0 else np.zeros(0, dtype=bool)
            else:
                sl_local = np.ones(len(rows_m), dtype=bool)
            keys_local = [str(keys_list[int(r)]) for r in rows_m]
            fam_scores_local: dict[str, np.ndarray] = {}

            rk_full = rk_full_all
            gl_full = gl_full_all
            fl1_full = fl1_full_all
            fl2_full = fl2_full_all
            ice_full = ice_full_all
            assert rk_full is not None and gl_full is not None and fl1_full is not None and fl2_full is not None and ice_full is not None

            if raw_ranker_cos_before_flare is not None and len(rows_m) > 0:
                fam_scores_local["cos_ens4"] = rk_full[rows_m]
            if raw_glacier_before_iceberg is not None and len(rows_m) > 0:
                fam_scores_local["glacier_v2"] = gl_full[rows_m]
            if raw_fl_v2_short is not None and short is not None and len(rows_m) > 0:
                fam_scores_local["flare_v2"] = fl2_full[rows_m]
            w13_h2_arr = s.get("w13c1_h2")
            w13_h1_arr = s.get("w13c1_h1_bce")
            h2_local = np.asarray(w13_h2_arr[rows_m], dtype=np.float64) if w13_h2_arr is not None and len(rows_m) > 0 else None
            h1_local = np.asarray(w13_h1_arr[rows_m], dtype=np.float64) if w13_h1_arr is not None and len(rows_m) > 0 else None
            if h2_local is not None:
                fam_scores_local["w13c1_h2"] = h2_local

            consensus_local = BSA.compute_shortlist_consensus_by_key(
                keys_local,
                sl_local,
                fam_scores_local,
                w13c1_h2=h2_local,
                w13c1_h1_bce=h1_local,
            )

            # Map key -> candidate index in `rows_m` for real channel scores & annotation flags
            key_to_cand_idx = {str(keys_list[int(r)]): int(r) for r in rows_m}
            ann_arr = np.asarray(ann, dtype=bool) if ann is not None else None

            # Enrich known_rows with real annotation flags, library_cosine (RANKED_SCHEMA), and real channel scores
            prior_col = ranked_cols.get("prior")
            lib_col = ranked_cols.get("library_cosine")
            score_col = ranked_cols.get("score")
            live_known: list[dict[str, Any]] = []
            for pos_r, (kr, ri) in enumerate(zip(known_rows, ridxs), start=1):
                ks = str(kr["key"])
                ci = key_to_cand_idx.get(ks, -1)
                pr_v = float(prior_col[ri] or 0.0) if prior_col is not None else 0.0
                lib_v = float(lib_col[ri]) if (lib_col is not None and lib_col[ri] is not None) else 0.0
                sc_v = float(score_col[ri] or kr["sp_plus_f"]) if score_col is not None else float(kr["sp_plus_f"])
                is_ann = bool(ann_arr[ci]) if (ann_arr is not None and ci >= 0) else False
                sp_n_v = float(known_sp_all[ci]) if ci >= 0 else float(kr["sp_plus_f"]) - float(kr["formula"])
                live_known.append({
                    **kr,
                    "rank": pos_r,
                    "score": sc_v,
                    "prior": pr_v,
                    "is_annotated": is_ann,
                    "lib_sim": lib_v if math.isfinite(lib_v) else 0.0,
                    "sp_neural": sp_n_v,
                    "glacier_v2": float(gl_full[ci]) if ci >= 0 else float("nan"),
                    "cos_ens4": float(rk_full[ci]) if ci >= 0 else float("nan"),
                    "flare_v1": float(fl1_full[ci]) if ci >= 0 else float("nan"),
                    "flare_v2": float(fl2_full[ci]) if ci >= 0 else float("nan"),
                    "iceberg_bf": float(ice_full[ci]) if ci >= 0 else float("nan"),
                })

            # Slice strictly to top-25 known rows (exact offline parity with perm[:25])
            live_known_top25 = live_known[:25]

            # Build full-shortlist rows (in_shortlist == True, base rank >= 4) for live #78 vouching
            is_mol_promoted = any(bool(kr.get("promoted", False)) for kr in live_known_top25)
            live_vouched: list[dict[str, Any]] = []
            if not is_mol_promoted and merged_by_mol.get(mid):
                tot_full = np.asarray(s["score"], dtype=np.float64)
                tot_m_local = np.nan_to_num(tot_full[rows_m], nan=-1e9)
                franks_m_local = franks[rows_m]
                # Match offline/production tie-break order: score desc, formula_rank asc, contract row order asc
                ord_m = np.lexsort((np.arange(len(rows_m), dtype=np.int64), franks_m_local, -tot_m_local))
                known_by_k = {str(kr["key"]): kr for kr in live_known}
                full_sl_rows: list[dict[str, Any]] = []
                for b_rnk, loc_i in enumerate(ord_m, start=1):
                    if not bool(sl_local[int(loc_i)]):
                        continue
                    ci = int(rows_m[int(loc_i)])
                    ks = str(keys_list[ci])
                    kr_hit = known_by_k.get(ks)
                    f_val = float(f_scores[ci]) if ci < len(f_scores) else 0.0
                    sp_n_v = float(known_sp_all[ci])
                    full_sl_rows.append({
                        "key": ks,
                        "smiles": str(kr_hit.get("smiles", "")) if kr_hit is not None else "",
                        "formula_key": int(fkeys[ci]),
                        "formula_rank": int(franks[ci]),
                        "formula": f_val,
                        "sp_neural": sp_n_v,
                        "sp_plus_f": sp_n_v + f_val,
                        "score": float(tot_full[ci]),
                        "rank": b_rnk,
                        "is_annotated": bool(ann_arr[ci]) if ann_arr is not None else False,
                        "glacier_v2": float(gl_full[ci]),
                        "cos_ens4": float(rk_full[ci]),
                        "flare_v1": float(fl1_full[ci]),
                        "flare_v2": float(fl2_full[ci]),
                        "iceberg_bf": float(ice_full[ci]),
                    })
                live_vouched = BSA.extract_live_vouched_db_rows(merged_by_mol.get(mid, ()), full_sl_rows, min_base_rank=4)

            # Score novels and vouched rows via leak-free MultiCondSpecialist (or fallback specialist)
            if multicond_specialist_model is not None:
                import pandas as _pd

                sl_df_local = _pd.DataFrame({
                    "key": keys_local,
                    "in_shortlist": sl_local,
                    **({"w13c1_h2": h2_local} if h2_local is not None else {}),
                    **({"w13c1_h1_bce": h1_local} if h1_local is not None else {}),
                })
                mc_schema = multicond_specialist_model.feature_schema
                k_ctx_mc = SM.build_known_context(
                    live_known_top25,
                    shortlist_df=sl_df_local,
                    include_w13c1=(mc_schema == SM.FEATURE_SCHEMA_V3_W13C1),
                )
                # Ensure per-molecule known_ch_max values are populated (mapping max_known_rk_v -> max_known_ranker_z)
                _ch_alias = {"max_known_rk_v": "max_known_ranker_z"}
                for ck_name, ck_val in known_ch_max.get(mid, {}).items():
                    dst_k = _ch_alias.get(ck_name, ck_name)
                    if dst_k in k_ctx_mc and (not math.isfinite(float(k_ctx_mc[dst_k])) or float(k_ctx_mc[dst_k]) == 0.0):
                        if math.isfinite(float(ck_val)):
                            k_ctx_mc[dst_k] = float(ck_val)
                p_sm_map = p_sm_map_all
                probs_nov = (
                    multicond_specialist_model.predict_proba(
                        SM.extract_multicond_features(novels_ready, k_ctx_mc, schema=mc_schema, parent_smiles_map=p_sm_map)
                    )
                    if novels_ready
                    else np.zeros(0, dtype=np.float64)
                )
                probs_vouch = (
                    multicond_specialist_model.predict_proba(
                        SM.extract_multicond_features(live_vouched, k_ctx_mc, schema=mc_schema, parent_smiles_map=p_sm_map)
                    )
                    if live_vouched
                    else np.zeros(0, dtype=np.float64)
                )
                fb_pol = SM.default_tier_policy_grid()["mc_t1p70_m20_t2p50"]
            elif specialist_model is not None:
                k_sp_vals = [float(kr["sp_plus_f"]) for kr in live_known_top25 if math.isfinite(float(kr["sp_plus_f"]))]
                k_ctx = {
                    **known_ch_max.get(mid, {}),
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top5_known_sp": max(k_sp_vals[:5]) if k_sp_vals else 0.0,
                    "med_known_sp": float(np.median(k_sp_vals)) if k_sp_vals else 0.0,
                    "top1_known_sp": k_sp_vals[0] if k_sp_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                spec_schema = getattr(specialist_model, "feature_schema", LIR.FEATURE_SCHEMA_V1)
                probs_nov = (
                    specialist_model.predict_proba(LIR.extract_pool_features(novels_ready, k_ctx, schema=spec_schema))
                    if novels_ready
                    else np.zeros(0, dtype=np.float64)
                )
                probs_vouch = (
                    specialist_model.predict_proba(LIR.extract_pool_features(live_vouched, k_ctx, schema=spec_schema))
                    if live_vouched
                    else np.zeros(0, dtype=np.float64)
                )
                fb_pol = specialist_policy if specialist_policy is not None else LIR.SpecialistAdmissionPolicy(protect_library_hits=True)
            else:
                probs_nov = np.full(len(novels_ready), 0.5, dtype=np.float64)
                probs_vouch = np.full(len(live_vouched), 0.5, dtype=np.float64)
                fb_pol = LIR.SpecialistAdmissionPolicy(protect_library_hits=True)

            # On promoted library hits, preserve the specialist's exact admitted list (0 Cond A & 0 Cond B loss)
            alloc_k = min(25, top_k_window)
            prom_fb = (
                LIR.admit_specialist_candidates(live_known_top25, novels_ready, probs_nov, fb_pol, top_k=alloc_k)
                if (is_mol_promoted and novels_ready)
                else live_known_top25[:alloc_k]
            )
            admitted = bayes_allocator.allocate(
                live_known_top25,
                consensus_local,
                novel_rows=novels_ready,
                novel_spec_probs=probs_nov,
                vouched_rows=live_vouched,
                vouched_spec_probs=probs_vouch,
                promoted_fallback_rows=prom_fb if is_mol_promoted else None,
                top_k=alloc_k,
            )
        elif multicond_specialist_model is not None and multicond_specialist_policy is not None and novels_ready:
            import pandas as _pd
            from pipeline.isomer_rank import local_isomer_reranker as LIR
            from pipeline.isomer_rank import specialist_multicond as SM

            rows_m = order_m[starts_m[mi_idx] : ends_m[mi_idx]]
            if short_mask_full is not None:
                sl_local = short_mask_full[rows_m] if len(rows_m) > 0 else np.zeros(0, dtype=bool)
            else:
                sl_local = np.ones(len(rows_m), dtype=bool)
            keys_local = [str(keys_list[int(r)]) for r in rows_m]

            rk_full = rk_full_all
            gl_full = gl_full_all
            fl1_full = fl1_full_all
            fl2_full = fl2_full_all
            ice_full = ice_full_all
            assert rk_full is not None and gl_full is not None and fl1_full is not None and fl2_full is not None and ice_full is not None

            key_to_cand_idx = {str(keys_list[int(r)]): int(r) for r in rows_m}
            live_known_top25: list[dict[str, Any]] = []
            for pos_r, (kr, ri) in enumerate(zip(known_rows[:25], ridxs[:25]), start=1):
                ks = str(kr["key"])
                ci = key_to_cand_idx.get(ks, -1)
                live_known_top25.append({
                    **kr,
                    "rank": pos_r,
                    "glacier_v2": float(gl_full[ci]) if ci >= 0 else float("nan"),
                    "cos_ens4": float(rk_full[ci]) if ci >= 0 else float("nan"),
                    "flare_v1": float(fl1_full[ci]) if ci >= 0 else float("nan"),
                    "flare_v2": float(fl2_full[ci]) if ci >= 0 else float("nan"),
                    "iceberg_bf": float(ice_full[ci]) if ci >= 0 else float("nan"),
                })

            w13_h2_arr = s.get("w13c1_h2")
            w13_h1_arr = s.get("w13c1_h1_bce")
            h2_local = np.asarray(w13_h2_arr[rows_m], dtype=np.float64) if w13_h2_arr is not None and len(rows_m) > 0 else None
            h1_local = np.asarray(w13_h1_arr[rows_m], dtype=np.float64) if w13_h1_arr is not None and len(rows_m) > 0 else None
            sl_df_local = _pd.DataFrame({
                "key": keys_local,
                "in_shortlist": sl_local,
                **({"w13c1_h2": h2_local} if h2_local is not None else {}),
                **({"w13c1_h1_bce": h1_local} if h1_local is not None else {}),
            })
            mc_schema = multicond_specialist_model.feature_schema
            k_ctx_mc = SM.build_known_context(
                live_known_top25,
                shortlist_df=sl_df_local,
                include_w13c1=(mc_schema == SM.FEATURE_SCHEMA_V3_W13C1),
            )
            p_sm_map = dict(zip(pidx.keys, pidx.smiles)) if pidx is not None else None
            X_mc = SM.extract_multicond_features(novels_ready, k_ctx_mc, schema=mc_schema, parent_smiles_map=p_sm_map)
            probs_mc = multicond_specialist_model.predict_proba(X_mc)

            if multicond_specialist_blend_w < 1.0 and specialist_model is not None:
                k_sp_vals = [float(kr["sp_plus_f"]) for kr in live_known_top25 if math.isfinite(float(kr["sp_plus_f"]))]
                k_ctx_base = {
                    **known_ch_max.get(mid, {}),
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top5_known_sp": max(k_sp_vals[:5]) if k_sp_vals else 0.0,
                    "med_known_sp": float(np.median(k_sp_vals)) if k_sp_vals else 0.0,
                    "top1_known_sp": k_sp_vals[0] if k_sp_vals else 0.0,
                }
                spec_schema = getattr(specialist_model, "feature_schema", LIR.FEATURE_SCHEMA_V1)
                if spec_schema != LIR.FEATURE_SCHEMA_V1:
                    k_ctx_base.update(LIR.known_rank_context(k_sp_vals))
                probs_base = specialist_model.predict_proba(LIR.extract_pool_features(novels_ready, k_ctx_base, schema=spec_schema))
                if shift_specialist_model is not None:
                    probs_sh = shift_specialist_model.predict_proba(LIR.extract_pool_features(novels_ready, k_ctx_base, schema=LIR.FEATURE_SCHEMA_V1_SHIFT))
                    probs_base = (1.0 - shift_blend_weight) * probs_base + shift_blend_weight * probs_sh
                probs_m = multicond_specialist_blend_w * probs_mc + (1.0 - multicond_specialist_blend_w) * probs_base
            else:
                probs_m = probs_mc

            admitted = LIR.admit_specialist_candidates(
                live_known_top25, novels_ready, probs_m, multicond_specialist_policy, top_k=top_k_window
            )
        elif specialist_model is not None and specialist_policy is not None and novels_ready:
            from pipeline.isomer_rank import local_isomer_reranker as LIR

            k_sp_vals = [float(kr["sp_plus_f"]) for kr in known_rows if math.isfinite(float(kr["sp_plus_f"]))]
            k_top5 = k_sp_vals[:5]
            k_ctx = {
                **known_ch_max.get(mid, {}),
                "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                "top5_known_sp": max(k_top5) if k_top5 else (max(k_sp_vals) if k_sp_vals else 0.0),
                "med_known_sp": float(np.median(k_sp_vals)) if k_sp_vals else 0.0,
                "top1_known_sp": k_sp_vals[0] if k_sp_vals else 0.0,
            }
            spec_schema = getattr(specialist_model, "feature_schema", LIR.FEATURE_SCHEMA_V1)
            if spec_schema != LIR.FEATURE_SCHEMA_V1:
                k_ctx.update(LIR.known_rank_context(k_sp_vals))
            X_m = LIR.extract_pool_features(novels_ready, k_ctx, schema=spec_schema)
            probs_m = specialist_model.predict_proba(X_m)
            if shift_specialist_model is not None:
                X_sh = LIR.extract_pool_features(novels_ready, k_ctx, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                probs_sh = shift_specialist_model.predict_proba(X_sh)
                probs_m = (1.0 - shift_blend_weight) * probs_m + shift_blend_weight * probs_sh
            admitted = LIR.admit_specialist_candidates(
                known_rows, novels_ready, probs_m, specialist_policy, top_k=top_k_window
            )
        else:
            admitted = admit_unified_candidates(known_rows, novels_ready, policy, top_k=top_k_window)
        admitted_by_mol[mid] = admitted

    predicted_parent_stats: dict[str, Any] | None = None
    if predicted_parent_store is not None and specialist_model is not None:
        predicted_parent_stats = _apply_predicted_parent_fallback(
            molecules=molecules,
            admitted_by_mol=admitted_by_mol,
            known_rows_by_mol=known_rows_by_mol,
            known_keys_by_mol=known_keys_by_mol,
            merged_by_mol=merged_by_mol,
            top_formulas=top_formulas,
            mol_fk_to_f=mol_fk_to_f,
            known_ch_max=known_ch_max,
            ranked_cols=ranked_cols,
            mol_to_ridx=mol_to_ridx,
            idx=idx,
            spectra_path=spectra_path,
            excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
            predicted_parent_store=predicted_parent_store,
            min_modcos=predicted_parent_min_modcos,
            top_k_per_mol=predicted_parent_k,
            min_place=predicted_parent_min_place,
            metric=predicted_parent_metric,
            max_parents_per_mol=predicted_parent_max_parents,
            top_k_window=top_k_window,
            specialist_model=specialist_model,
            specialist_policy=specialist_policy,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=n_proc,
            virtual_scorer_fn=virtual_scorer_fn,
            log=log,
        )

    formula_rescue_stats: dict[str, Any] | None = None
    if formula_rescue_enabled and specialist_model is not None and ref is not None and pidx is not None:
        formula_rescue_stats = _apply_formula_rescue_fallback(
            molecules=molecules,
            admitted_by_mol=admitted_by_mol,
            known_rows_by_mol=known_rows_by_mol,
            known_keys_by_mol=known_keys_by_mol,
            merged_by_mol=merged_by_mol,
            top_formulas=top_formulas,
            mol_fk_to_f=mol_fk_to_f,
            known_ch_max=known_ch_max,
            ranked_cols=ranked_cols,
            mol_to_ridx=mol_to_ridx,
            idx=idx,
            ref=ref,
            pidx=pidx,
            spectra_path=spectra_path,
            c_record=c_record,
            mode_hide=mode_hide,
            excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
            min_modcos=formula_rescue_min_modcos,
            cap_per_mol=formula_rescue_cap,
            min_place=formula_rescue_min_place,
            top_k_window=top_k_window,
            specialist_model=specialist_model,
            specialist_policy=specialist_policy,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=n_proc,
            virtual_scorer_fn=virtual_scorer_fn,
            log=log,
        )

    n_reordered = 0
    for mid in molecules:
        ridxs = mol_to_ridx.get(mid, [])
        admitted = admitted_by_mol.get(mid, [])
        gen_in_admitted = [item for item in admitted if item.get("is_generated")]
        orig_keys = [str(ranked_cols["key"][ri]) for ri in ridxs]
        adm_keys = [str(item["key"]) for item in admitted]
        is_reordered = bool(adm_keys) and (adm_keys != orig_keys[: len(adm_keys)])
        if not gen_in_admitted and not is_reordered:
            for ri in ridxs:
                for name in RANKED_SCHEMA.names:
                    out_cols[name].append(ranked_cols[name][ri])
            new_n_written[mid] = len(ridxs)
            continue
        if is_reordered and not gen_in_admitted:
            n_reordered += 1

        n_admitted += len(gen_in_admitted)
        for item in gen_in_admitted:
            src_tag = str(item.get("source", "deep_reach"))
            admitted_by_source[src_tag] = admitted_by_source.get(src_tag, 0) + 1

        key_to_ridx = {str(ranked_cols["key"][ri]): ri for ri in ridxs}
        used_known_keys: set[str] = set()
        rank_counter = 0

        for item in admitted:
            rank_counter += 1
            if not item.get("is_generated") and str(item["key"]) in key_to_ridx:
                ri = key_to_ridx[str(item["key"])]
                used_known_keys.add(str(item["key"]))
                for name in RANKED_SCHEMA.names:
                    out_cols[name].append(rank_counter if name == "rank" else ranked_cols[name][ri])
            else:
                out_cols["molecule_id"].append(mid)
                out_cols["rank"].append(rank_counter)
                out_cols["key"].append(str(item["key"]))
                out_cols["smiles"].append(str(item.get("smiles", "")))
                out_cols["formula_key"].append(int(item["formula_key"]))
                out_cols["formula_rank"].append(int(item["formula_rank"]))
                out_cols["score"].append(float(item["score"]))
                out_cols["prior"].append(0.0)
                out_cols["formula"].append(float(item.get("formula", 0.0)))
                out_cols["spectral"].append(float(item.get("spectral", item.get("sp_neural", 0.0))))
                out_cols["fragment"].append(None)
                out_cols["analogue"].append(None)
                out_cols["library_cosine"].append(float("nan"))
                out_cols["library_spectra"].append(0)
                out_cols["promoted"].append(False)
                out_cols["source"].append(str(item.get("source", "deep_reach")))
                out_cols["simulated"].append(float(item.get("simulated", item.get("glacier_v2", float("nan")))))

        for ri in ridxs:
            if rank_counter >= keep:
                break
            k_str = str(ranked_cols["key"][ri])
            if k_str in used_known_keys:
                continue
            rank_counter += 1
            for name in RANKED_SCHEMA.names:
                out_cols[name].append(rank_counter if name == "rank" else ranked_cols[name][ri])
        new_n_written[mid] = rank_counter

    if n_admitted == 0 and n_reordered == 0:
        tel = _telemetry(
            n_vnp1=n_vnp1, n_vnp2=n_vnp2, n_regio=n_regio,
            n_glyco=n_glyco, n_mmp=n_mmp,
            n_merged=n_merged, n_scored=n_scored, n_admitted=0,
            e180_parents_excluded=e180_parents_excluded,
            n_novel_formula_mols=n_novel_formula_mols,
            n_novel_formulas_proposed=n_novel_formulas_proposed,
            n_empty_shortlist_admitted=n_empty_shortlist_admitted,
            shift_stats=shift_stats,
            predicted_parent_stats=predicted_parent_stats,
            formula_rescue_stats=formula_rescue_stats,
        )
        log(
            f"  Track 3 deep reach ({stage1_mode}): v1={n_vnp1}, v2={n_vnp2}, regio={n_regio}, "
            f"glyco={n_glyco}, mmp={n_mmp} -> {n_merged} merged, "
            f"{n_scored} scored, 0 admitted ({tel['seconds']} s, device={device})"
        )
        return ranked, mt, tel

    new_ranked = pa.table(
        {
            "molecule_id": pa.array(out_cols["molecule_id"], pa.string()),
            "rank": pa.array(out_cols["rank"], pa.int32()),
            "key": pa.array(out_cols["key"], pa.string()),
            "smiles": pa.array(out_cols["smiles"], pa.string()),
            "formula_key": pa.array(out_cols["formula_key"], pa.uint64()),
            "formula_rank": pa.array(out_cols["formula_rank"], pa.int32()),
            "score": pa.array(out_cols["score"], pa.float64()),
            "prior": pa.array(out_cols["prior"], pa.float64()),
            "formula": pa.array(out_cols["formula"], pa.float64()),
            "spectral": pa.array(out_cols["spectral"], pa.float64(), from_pandas=True),
            "fragment": pa.array(out_cols["fragment"], pa.float64(), from_pandas=True),
            "analogue": pa.array(out_cols["analogue"], pa.float64(), from_pandas=True),
            "library_cosine": pa.array(out_cols["library_cosine"], pa.float64(), from_pandas=True),
            "library_spectra": pa.array(out_cols["library_spectra"], pa.int32()),
            "promoted": pa.array(out_cols["promoted"], pa.bool_()),
            "source": pa.array(out_cols["source"], pa.string()),
            "simulated": pa.array(out_cols["simulated"], pa.float64(), from_pandas=True),
        },
        schema=RANKED_SCHEMA,
    )
    if new_ranked.column("smiles").null_count:
        raise RuntimeError("a kept or deep_reach candidate has no SMILES")

    mt_rows = mt.to_pylist()
    for row in mt_rows:
        nw = new_n_written.get(row["molecule_id"], 0)
        if nw > 0:
            row["status"] = "ranked"
            row["n_guesses"] = int(min(nw, MAX_GUESSES))
    new_mt = pa.Table.from_pylist(mt_rows, schema=MOLECULE_SCHEMA)

    tel = _telemetry(
        n_vnp1=n_vnp1,
        n_vnp2=n_vnp2,
        n_regio=n_regio,
        n_glyco=n_glyco,
        n_mmp=n_mmp,
        n_merged=n_merged,
        n_scored=n_scored,
        n_admitted=n_admitted,
        admitted_by_source=admitted_by_source,
        e180_parents_excluded=e180_parents_excluded,
        n_novel_formula_mols=n_novel_formula_mols,
        n_novel_formulas_proposed=n_novel_formulas_proposed,
        n_empty_shortlist_admitted=n_empty_shortlist_admitted,
        shift_stats=shift_stats,
        predicted_parent_stats=predicted_parent_stats,
        formula_rescue_stats=formula_rescue_stats,
    )
    log(
        f"  Track 3 deep reach ({stage1_mode}): v1={n_vnp1}, v2={n_vnp2}, regio={n_regio}, "
        f"glyco={n_glyco}, mmp={n_mmp} -> {n_merged} merged, "
        f"{n_scored} scored, {n_admitted} admitted ({admitted_by_source}, mean {tel['mean_admitted_per_mol']:.4f}/mol) "
        f"in {tel['seconds']} s (device={device})"
    )
    return new_ranked, new_mt, tel


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Unified Track 2 / Track 3.5 deeper reach stage on wave_d_s4_t1a.")
    p.add_argument("--out", type=Path, default=OUT / "track3_deep_reach")
    p.add_argument("--profile", default="wave_d_s4_t1a")
    p.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    p.add_argument("--score-mode", choices=("auto", "local", "plan"), default="auto")
    p.add_argument("--processes", type=int, default=7)
    p.add_argument("--kmax", type=int, default=2)
    p.add_argument("--min-place", type=int, default=4)
    p.add_argument("--regio-sp-margin", type=float, default=1.5)
    p.add_argument("--vnp2-modcos", type=float, default=0.68)
    args = p.parse_args(argv)

    pol = UnifiedAdmissionPolicy(
        kmax=args.kmax,
        min_place=args.min_place,
        regio_sp_margin=args.regio_sp_margin,
        min_vnp2_modcos=args.vnp2_modcos,
    )
    res = run_dev04_deep_reach(
        args.out,
        profile=args.profile,
        tier=args.tier,
        policy=pol,
        score_mode=args.score_mode,
        processes=args.processes,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
