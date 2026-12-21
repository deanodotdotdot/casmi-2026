"""Full dev04 Condition A & B Stage-2 LAO evaluation for `glyco_recomb` (standalone & stacked on `deep_reach`).

Strictly enforces all Track 2 / `graveyard.jsonl` zero-harm invariants:
  - `1 <= kmax <= 2`
  - Places `1..3` AND all library-promoted knowns unconditionally protected (`H_top1 == 0.0000`)
  - Zero DB/parent/NP_Score prior (`prior == 0.0`)
  - `parent_modcos`, `ms2_support`, `route_weight` strictly intra-generated (NEVER vs knowns)
  - Pure zero-prior `combiner_v2` `sp_plus_f` admission & `spectral_insert` placement
  - Zero reads of CASMI 2022 transfer or CASMI 2017; zero Colab GPU allocation
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import combiner, contrastive, scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

CUT = 25
LOG2 = math.log(2.0)
LOCAL_SCORE_CAP = 10_000


@dataclass(frozen=True)
class GlycoAdmissionPolicy:
    """Zero-harm allocator policy for `glyco_recomb` (standalone or stacked with `deep_reach`)."""
    kmax: int = 2
    protect_top_m: int = 2
    min_place: int = 4
    protect_library_hits: bool = True

    # Source enablement
    enable_vnp1: bool = False
    enable_vnp2: bool = False
    enable_regio: bool = False
    enable_glyco_parent: bool = True
    enable_glyco_core: bool = True

    # Gates for deep_reach sources (when stacked)
    min_vnp1_modcos: float = 0.65
    min_vnp1_matched: int = 2
    vnp1_sp_margin: float = -2.0

    min_vnp2_modcos: float = 0.68
    min_vnp2_matched: int = 2
    vnp2_sp_margin: float = -1.0

    regio_sp_margin: float = 1.5
    regio_min_routes: int = 1

    # Gates for glyco_recomb sources
    min_glyco_parent_modcos: float = 0.65
    min_glyco_parent_matched: int = 2
    glyco_parent_sp_margin: float = -1.5
    glyco_core_sp_margin: float = 1.5
    glyco_core_min_routes: int = 1

    # Pure zero-prior spectral_insert margin vs known unpromoted slots
    sp_slot_margin: float = 1.0

    # Intra-generated ordering weights ONLY (NEVER used vs knowns!)
    modcos_tier_weight: float = 6.0
    ms2_tier_weight: float = 1.0
    route_weight: float = 0.5
    multi_source_bonus: float = 1.0

    def validate(self) -> None:
        if isinstance(self.kmax, bool) or not (1 <= int(self.kmax) <= 2):
            raise ValueError(f"kmax must be in [1, 2], got {self.kmax!r}")
        if isinstance(self.protect_top_m, bool) or int(self.protect_top_m) < 2:
            raise ValueError(f"protect_top_m must be >= 2, got {self.protect_top_m!r}")
        if isinstance(self.min_place, bool) or int(self.min_place) < 3:
            raise ValueError(f"min_place must be >= 3, got {self.min_place!r}")
        for nm, v in (
            ("modcos_tier_weight", self.modcos_tier_weight),
            ("ms2_tier_weight", self.ms2_tier_weight),
            ("route_weight", self.route_weight),
            ("multi_source_bonus", self.multi_source_bonus),
        ):
            if not math.isfinite(float(v)) or float(v) < 0.0:
                raise ValueError(f"{nm} must be finite and >= 0, got {v!r}")


def known_pure_sp_plus_f(row: Mapping[str, Any]) -> float:
    if "sp_plus_f" in row and row["sp_plus_f"] is not None:
        v = float(row["sp_plus_f"])
        if math.isfinite(v):
            return v
    sp = float(row.get("spectral", 0.0) or 0.0)
    frag = float(row.get("fragment", 0.0) or 0.0)
    ana = float(row.get("analogue", 0.0) or 0.0)
    fm = float(row.get("formula", 0.0) or 0.0)
    return (sp - frag - ana) + fm


def admit_candidates(
    known_rows: Sequence[Mapping[str, Any]],
    novel_rows: Sequence[Mapping[str, Any]],
    policy: GlycoAdmissionPolicy,
    *,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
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
        known_list.append(rec)
        known_sp_list.append(known_pure_sp_plus_f(rec))

    if not novel_rows:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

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

        has_v1 = bool(g.get("has_vnp1", False))
        has_v2 = bool(g.get("has_vnp2", False))
        has_rg = bool(g.get("has_regio", False))
        has_gp = bool(g.get("has_glyco_parent", False))
        has_gc = bool(g.get("has_glyco_core", False))
        modcos = float(g.get("parent_modcos", 0.0) or 0.0)
        n_mp = int(g.get("parent_n_matched", 0) or 0)
        n_rt = int(g.get("n_routes", 1) or 1)
        ms2_sc = float(g.get("ms2_support", 0.0) or 0.0)
        n_src = int(has_v1) + int(has_v2) + int(has_rg) + int(has_gp) + int(has_gc)

        pass_v1 = (
            policy.enable_vnp1 and has_v1
            and modcos >= policy.min_vnp1_modcos and n_mp >= policy.min_vnp1_matched
            and (not fin_all or sp_v >= max_known_sp + policy.vnp1_sp_margin)
        )
        pass_v2 = (
            policy.enable_vnp2 and has_v2
            and modcos >= policy.min_vnp2_modcos and n_mp >= policy.min_vnp2_matched
            and (not fin_all or sp_v >= max_known_sp + policy.vnp2_sp_margin)
        )
        pass_rg = (
            policy.enable_regio and has_rg
            and n_rt >= policy.regio_min_routes
            and (not fin_top5 or sp_v >= ref_sp_top5 + policy.regio_sp_margin)
        )
        pass_gp = (
            policy.enable_glyco_parent and has_gp
            and modcos >= policy.min_glyco_parent_modcos and n_mp >= policy.min_glyco_parent_matched
            and (not fin_all or sp_v >= max_known_sp + policy.glyco_parent_sp_margin)
        )
        pass_gc = (
            policy.enable_glyco_core and has_gc
            and n_rt >= policy.glyco_core_min_routes
            and (not fin_top5 or sp_v >= ref_sp_top5 + policy.glyco_core_sp_margin)
        )
        if not (pass_v1 or pass_v2 or pass_rg or pass_gp or pass_gc):
            continue

        seen_gen_keys.add(gk)
        tier_score = (
            sp_v
            + (policy.modcos_tier_weight * modcos if (pass_v1 or pass_v2 or pass_gp) else 0.0)
            + (policy.ms2_tier_weight * ms2_sc if pass_gp else 0.0)
            + policy.route_weight * (math.log1p(n_rt) - LOG2)
            + (policy.multi_source_bonus if n_src >= 2 else 0.0)
        )
        if pass_gp:
            src_tag = "glyco_parent"
        elif pass_gc:
            src_tag = "glyco_core"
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
            "score": sp_v,
            "prior": 0.0,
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

    min_idx = max(int(policy.protect_top_m), int(policy.min_place) - 1)
    head = known_list[:min_idx]
    rem = list(zip(known_list[min_idx:], known_sp_list[min_idx:]))
    if policy.protect_library_hits:
        k_prom = [r for r, _ in rem if r["promoted"]]
        rem_unp = [(r, sp_k) for r, sp_k in rem if not r["promoted"]]
    else:
        k_prom = []
        rem_unp = rem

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
    while gi < n_g and (len(head) + len(k_prom) + len(tail)) < top_k:
        item_g = dict(chosen_ins[gi])
        item_g.pop("_sp_raw", None)
        tail.append(item_g)
        gi += 1

    merged = (head + k_prom + tail)[:top_k]
    for rnk, item in enumerate(merged, 1):
        item["rank"] = rnk
    return merged


def batch_score_ens4_for_core(
    ds: str,
    mols: Sequence[str],
    row_groups: Sequence[Mapping[str, list[dict[str, Any]]]],
    spectra_path: Path,
    rk_stats: Sequence[Mapping[str, Any]],
    *,
    processes: int = 5,
    log=print,
) -> dict[tuple[str, str], float]:
    """Score ALL unique `(mol, smiles)` across all `(mode, cond)` core pools in ONE `ens4` pass,
    encoding ONLY active molecules that actually have `glyco_core` candidates (~10-20x faster!)."""
    from pipeline.isomer_rank.stage import read_spectra
    import torch

    t0 = time.time()
    uniq_pairs: dict[tuple[str, str], tuple[str, str]] = {}
    for grp in row_groups:
        for mid, clist in grp.items():
            m = str(mid)
            for r in clist:
                pk = (m, str(r["smiles"]))
                if pk not in uniq_pairs:
                    uniq_pairs[pk] = pk
    if not uniq_pairs:
        return {}

    mol_to_full_idx = {str(m): i for i, m in enumerate(mols)}
    active_mols = sorted({m for m, _ in uniq_pairs}, key=lambda x: mol_to_full_idx[x])
    active_to_idx = {m: i for i, m in enumerate(active_mols)}
    pair_list = list(uniq_pairs.values())
    vmol_act = np.array([active_to_idx[m] for m, _ in pair_list], dtype=np.int64)
    vmol_full = np.array([mol_to_full_idx[m] for m, _ in pair_list], dtype=np.int64)
    vsmis = [s for _, s in pair_list]
    uniq_smis, inv_codes = np.unique(np.asarray(vsmis, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()

    torch.set_num_threads(min(5, max(1, processes)))
    w_ship = combiner.resolve(VNS.ENS4_WEIGHT_SET)
    rk_paths = [scorers.resolve_ranker_checkpoint(fn) for fn in w_ship["ranker_files"]]
    rk_models = [contrastive.Ranker(p, threads=min(5, max(1, processes))) for p in rk_paths]
    spec_rk = read_spectra(spectra_path, active_mols, ranker_columns=True)
    rk_res = contrastive.cosines_of_several(
        rk_models,
        vmol_act,
        inv_codes.astype(np.int64),
        lambda codes: [uniq_list[int(c)] for c in codes],
        spec_rk,
        len(active_mols),
        weights="formate_equal",
        processes=processes,
        pooling="weighted-mean",
        log=lambda *_: None,
    )
    cos_parts = [np.asarray(r["cosine"], np.float64) for r in rk_res]
    del rk_models
    rk_z = VNS._map_virtual_ranker_zscore(cos_parts, vmol_full, rk_stats)
    cache = {pk: float(rz) for pk, rz in zip(pair_list, rk_z)}
    log(
        f"  [{ds}] batched ens4 core scoring: {len(pair_list):,} unique pairs across "
        f"{len(active_mols):,}/{len(mols):,} active mols in {time.time()-t0:.1f}s"
    )
    return cache


def filter_core_with_ens4_cache(
    mols: Sequence[str],
    core_by_mol: Mapping[str, list[dict[str, Any]]],
    ens4_cache: Mapping[tuple[str, str], float],
    max_known_rk_by_mol: Mapping[str, float],
    *,
    max_keep_per_mol: int = 2,
    min_rk_vs_known_top: float = -0.015,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in mols}
    for mid in mols:
        m = str(mid)
        k_top = max_known_rk_by_mol.get(m, -1e9)
        scored: list[tuple[float, dict[str, Any]]] = []
        for r in core_by_mol.get(m, ()):
            rz = ens4_cache.get((m, str(r["smiles"])), float("nan"))
            if not math.isfinite(rz):
                continue
            if k_top > -1e8 and rz < k_top + min_rk_vs_known_top:
                continue
            n_rt = int(r.get("n_routes", 1) or 1)
            pf = rz + 0.015 * (math.log1p(n_rt) - LOG2)
            rc = dict(r)
            rc["ens4_rk_z"] = rz
            scored.append((pf, rc))
        scored.sort(key=lambda x: (-x[0], x[1]["key"]))
        out[m] = [x[1] for x in scored[:max_keep_per_mol]]
    return out


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _merge_deep_reach_and_glyco(
    mols: Sequence[str],
    dr_map: Mapping[str, Sequence[Mapping[str, Any]]],
    gr_map: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mols:
        m = str(mid)
        agg: dict[str, dict[str, Any]] = {}
        for r in dr_map.get(m, ()):
            k = str(r["key"])
            rc = dict(r)
            rc.setdefault("has_glyco_parent", False)
            rc.setdefault("has_glyco_core", False)
            rc.setdefault("ms2_support", 0.0)
            agg[k] = rc
        for r in gr_map.get(m, ()):
            k = str(r["key"])
            rec = agg.get(k)
            if rec is None:
                rc = dict(r)
                rc.setdefault("has_vnp1", False)
                rc.setdefault("has_vnp2", False)
                rc.setdefault("has_regio", False)
                agg[k] = rc
            else:
                rec["has_glyco_parent"] = bool(rec.get("has_glyco_parent", False)) or bool(r.get("has_glyco_parent", False))
                rec["has_glyco_core"] = bool(rec.get("has_glyco_core", False)) or bool(r.get("has_glyco_core", False))
                rec["ms2_support"] = max(float(rec.get("ms2_support", 0.0) or 0.0), float(r.get("ms2_support", 0.0) or 0.0))
                rec["n_routes"] = int(rec.get("n_routes", 1) or 1) + int(r.get("n_routes", 1) or 1)
                if float(r.get("parent_modcos", 0.0) or 0.0) > float(rec.get("parent_modcos", 0.0) or 0.0):
                    rec["parent_modcos"] = float(r["parent_modcos"])
                    rec["parent_n_matched"] = int(r.get("parent_n_matched", 0) or 0)
        out[m] = list(agg.values())
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT / "track2_glyco_recomb")
    p.add_argument(
        "--deep-reach-dir",
        type=Path,
        default=INPUTS / "track3_deep_reach",
        help="Path to deep_reach build directory containing score_cache/ (read-only).",
    )
    p.add_argument("--profile", default="wave_d_s4_t1a")
    p.add_argument("--score-mode", choices=("auto", "local", "plan"), default="auto")
    p.add_argument("--processes", type=int, default=5)
    args = p.parse_args(argv)
    deep_reach_cache = args.deep_reach_dir.expanduser().resolve() / "score_cache"

    t_all = time.time()
    out_root = args.out.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    modes = ("noref", "twins")

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs(args.profile, DC.DEV_DATASETS, modes)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)", flush=True)

    ds_payloads: dict[str, dict[str, Any]] = {}
    total_unique_glyco = 0
    total_uncached_pairs = 0

    for ds in DC.DEV_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        if not mols:
            continue
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        ms2_ev = GR.detect_ms2_conjugate_evidence(mols, flat_spec)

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

        # Load read-only deep_reach Stage-2 score cache to avoid re-scoring identical pairs
        dr_sc_p = deep_reach_cache / f"{ds}_stage2_scores.parquet"
        dr_sc_df = pq.read_table(dr_sc_p).to_pandas() if dr_sc_p.is_file() else pd.DataFrame()
        dr_cached_keys = (
            set(zip(dr_sc_df["molecule_id"].astype(str), dr_sc_df["key"].astype(str)))
            if not dr_sc_df.empty else set()
        )

        merged_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        merged_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        dr_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        dr_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        ds_unique: dict[tuple[str, str], dict[str, Any]] = {}
        ds_ens4_cache: dict[tuple[str, str], float] = {}

        # Generate raw parent & core candidates for uncached modes, then score ALL core pairs in ONE ens4 batch!
        pending_modes: dict[str, tuple[Any, Any, Any, Any]] = {}
        for mode in modes:
            dr_gen_p = deep_reach_cache / f"{ds}_{mode}_gen_v1.json"
            dr_gdata = json.loads(dr_gen_p.read_text(encoding="utf-8"))
            dr_A_by_mode[mode], dr_B_by_mode[mode] = dr_gdata["mA"], dr_gdata["mB"]

            gen_cache_p = cache_dir / f"{ds}_{mode}_glyco_gen_v1.json"
            if gen_cache_p.is_file():
                gdata = json.loads(gen_cache_p.read_text(encoding="utf-8"))
                merged_A_by_mode[mode], merged_B_by_mode[mode] = gdata["mA"], gdata["mB"]
            else:
                _, by_mid = fb_by_mode[mode]
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)
                del_map = {m: set(truth.get(m, set())) for m in mols}

                seeds_A: dict[str, list[dict[str, Any]]] = {}
                seeds_B: dict[str, list[dict[str, Any]]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        seeds_A[mid], seeds_B[mid] = [], []
                        continue
                    seeds_A[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
                    ]
                    df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                    seeds_B[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                    ]

                gpA, _ = GR.find_grounded_conjugate_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, max_parents_per_mol=8, min_modcos=0.58,
                )
                vpA, _ = GR.generate_conjugate_recomb_candidates(
                    gpA, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=None,
                    max_virtual_per_mol=4, processes=args.processes,
                )
                gpB, _ = GR.find_grounded_conjugate_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    max_parents_per_mol=8, min_modcos=0.58,
                )
                vpB, _ = GR.generate_conjugate_recomb_candidates(
                    gpB, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=del_map,
                    max_virtual_per_mol=4, processes=args.processes,
                )
                vcA_raw, _ = GR.generate_core_recomb_candidates(
                    seeds_A, idx, deleted_keys_by_mol=None, max_candidates_per_mol=32, processes=args.processes,
                )
                vcB_raw, _ = GR.generate_core_recomb_candidates(
                    seeds_B, idx, deleted_keys_by_mol=del_map, max_candidates_per_mol=32, processes=args.processes,
                )
                pending_modes[mode] = (vpA, vpB, vcA_raw, vcB_raw)

        if pending_modes:
            all_raw_cores = []
            for vpA, vpB, vcA_raw, vcB_raw in pending_modes.values():
                all_raw_cores.extend((vcA_raw, vcB_raw))
            ds_ens4_cache = batch_score_ens4_for_core(
                ds, mols, all_raw_cores, spectra_path, known["rk_stats"], processes=args.processes,
            )
            for mode, (vpA, vpB, vcA_raw, vcB_raw) in pending_modes.items():
                vcA = filter_core_with_ens4_cache(mols, vcA_raw, ds_ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                vcB = filter_core_with_ens4_cache(mols, vcB_raw, ds_ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                mA = GR.merge_glyco_sources(mols, vpA, vcA)
                mB = GR.merge_glyco_sources(mols, vpB, vcB)
                gen_cache_p = cache_dir / f"{ds}_{mode}_glyco_gen_v1.json"
                DC._atomic_write_json(gen_cache_p, {"mA": mA, "mB": mB})
                merged_A_by_mode[mode], merged_B_by_mode[mode] = mA, mB

        for mode in modes:
            for md in (merged_A_by_mode[mode], merged_B_by_mode[mode]):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}

        uncached = [v for pk, v in ds_unique.items() if pk not in dr_cached_keys]
        total_unique_glyco += len(ds_unique)
        total_uncached_pairs += len(uncached)
        print(f"[{ds}] glyco unique pairs={len(ds_unique):,} (uncached vs deep_reach={len(uncached):,})", flush=True)

        ds_payloads[ds] = {
            "known": known,
            "mols": mols,
            "spectra_path": spectra_path,
            "fb_by_mode": fb_by_mode,
            "merged_A_by_mode": merged_A_by_mode,
            "merged_B_by_mode": merged_B_by_mode,
            "dr_A_by_mode": dr_A_by_mode,
            "dr_B_by_mode": dr_B_by_mode,
            "dr_sc_df": dr_sc_df,
            "uncached_to_score": uncached,
            "all_glyco_unique": list(ds_unique.values()),
        }

    print(
        f"TOTAL glyco unique pairs={total_unique_glyco:,} | uncached={total_uncached_pairs:,} (local cap={LOCAL_SCORE_CAP:,})",
        flush=True,
    )

    if args.score_mode == "plan" or (args.score_mode == "auto" and total_uncached_pairs > LOCAL_SCORE_CAP):
        plan_dir = out_root / "colab_plan"
        plan_dir.mkdir(parents=True, exist_ok=True)
        plans = {}
        for ds, pl in ds_payloads.items():
            cand_df = pd.DataFrame(pl["uncached_to_score"])
            ds_pdir = plan_dir / ds
            ds_pdir.mkdir(parents=True, exist_ok=True)
            cand_p = ds_pdir / "candidates.parquet"
            DC._atomic_write_parquet(cand_p, cand_df)
            plans[ds] = CBS.build_plan(cand_p, ds_pdir, dataset=ds, profile=args.profile)
        plan_summary = {
            "status": "PRE_RUN_REVIEW_NEEDED",
            "total_unique_glyco": total_unique_glyco,
            "total_uncached_pairs": total_uncached_pairs,
            "plan_dir": str(plan_dir),
            "plans": plans,
        }
        DC._atomic_write_json(out_root / "colab_plan_summary.json", plan_summary)
        print(json.dumps(plan_summary, indent=2), flush=True)
        return 0

    # Phase 2: Score uncached pairs locally on CPU + merge read-only deep_reach scores
    score_maps_by_ds: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for ds, pl in ds_payloads.items():
        mols = pl["mols"]
        known = pl["known"]
        parts = []
        if not pl["dr_sc_df"].empty:
            parts.append(pl["dr_sc_df"])
        if pl["uncached_to_score"]:
            sc_new = VNS.score_virtual_candidates_live(
                ds,
                mols,
                pl["uncached_to_score"],
                pl["spectra_path"],
                cache_path=cache_dir / f"{ds}_glyco_stage2_scores.parquet",
                processes=args.processes,
            )
            parts.append(sc_new)
        if not parts:
            score_maps_by_ds[ds] = {}
            continue
        score_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="first")
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        valid_mask = score_df["molecule_id"].astype(str).isin(mol_to_idx)
        score_df = score_df[valid_mask].reset_index(drop=True)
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

    def emit_for_policy(pol: GlycoAdmissionPolicy, dest_root: Path, *, stack_dr: bool) -> None:
        for ds, pl in ds_payloads.items():
            smap = score_maps_by_ds[ds]
            for mode in modes:
                mols_df, by_mid = pl["fb_by_mode"][mode]
                all_mids = mols_df["molecule_id"].astype(str).tolist()
                if stack_dr:
                    gen_A = _merge_deep_reach_and_glyco(all_mids, pl["dr_A_by_mode"][mode], pl["merged_A_by_mode"][mode])
                    gen_B = _merge_deep_reach_and_glyco(all_mids, pl["dr_B_by_mode"][mode], pl["merged_B_by_mode"][mode])
                else:
                    gen_A = pl["merged_A_by_mode"][mode]
                    gen_B = pl["merged_B_by_mode"][mode]

                for cond, gen_map in (("A", gen_A), ("B", gen_B)):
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

                        merged_m = admit_candidates(known_rows, novels, pol, top_k=CUT)
                        out_rows.extend(merged_m)

                    sub_dir = dest_root / f"cond_{cond.lower()}" / mode / ds
                    _write_ranked_dir(sub_dir, mols_df, out_rows)

    pol_standalone = GlycoAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4,
        enable_vnp1=False, enable_vnp2=False, enable_regio=False,
        enable_glyco_parent=True, enable_glyco_core=True,
    )
    pol_stacked = GlycoAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4,
        enable_vnp1=True, enable_vnp2=True, enable_regio=True,
        enable_glyco_parent=True, enable_glyco_core=True,
    )

    emit_for_policy(pol_standalone, out_root / "standalone_glyco", stack_dr=False)
    emit_for_policy(pol_stacked, out_root / "stacked_dr_glyco", stack_dr=True)

    # Also copy frozen wave_d_s4_t1a base_a locally for apples-to-apples live_vs_cube_baseline: false
    for mode in modes:
        for ds in DC.DEV_DATASETS:
            bdir = base_dirs[(ds, mode)]
            dst = out_root / "base_a" / mode / ds
            dst.mkdir(parents=True, exist_ok=True)
            for fn in ("molecules.parquet", "ranked.parquet"):
                src_p = bdir / fn
                dst_p = dst / fn
                if not dst_p.exists():
                    dst_p.write_bytes(src_p.read_bytes())

    summary = {
        "status": "SCORED_AND_EMITTED",
        "total_unique_glyco": total_unique_glyco,
        "total_uncached_pairs": total_uncached_pairs,
        "standalone_dir": str(out_root / "standalone_glyco"),
        "stacked_dir": str(out_root / "stacked_dr_glyco"),
        "base_a_dir": str(out_root / "base_a"),
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    DC._atomic_write_json(out_root / "run_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
