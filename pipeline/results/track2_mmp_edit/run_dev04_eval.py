"""Step 3: Full dev04 Condition A & B Stage-2 LAO evaluation for `mmp_edit_gen` (standalone & stacked on `deep_reach`).

Strictly enforces all Track 2 / `graveyard.jsonl` zero-harm invariants:
  - `1 <= kmax <= 2`
  - Places `1..3` AND all library-promoted knowns unconditionally protected (`H_top1 == 0.0000`)
  - Zero DB/parent/NP_Score prior (`prior == 0.0`)
  - `parent_modcos` and `mmp_count` used strictly for intra-generated ordering (NEVER vs knowns)
  - Pure zero-prior `combiner_v2` `sp_plus_f` admission & `spectral_insert` placement
  - Automatic `LOCAL_SCORE_CAP = 10_000` guard: scores locally on CPU if `<= 10,000` net-new pairs,
    else writes `--mode plan` (`colab_plan_summary.json`) and stops cleanly at `0 CU`.
  - Zero reads of CASMI 2022 transfer or CASMI 2017; zero Colab GPU allocation.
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
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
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
DEV04_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
DEEP_REACH_DEFAULT_DIR = Path("/home/dean/mass-spec-exp-w1-t3-deep-reach/build/track3_deep_reach")


@dataclass(frozen=True)
class MMPAdmissionPolicy:
    """Zero-harm allocator policy for `mmp_edit_gen` (standalone or stacked with `deep_reach`)."""
    kmax: int = 2
    protect_top_m: int = 2
    min_place: int = 4
    protect_library_hits: bool = True

    enable_vnp1: bool = False
    enable_vnp2: bool = False
    enable_regio: bool = False
    enable_mmp_parent: bool = True
    enable_mmp_seed: bool = True

    # deep_reach source gates (when stacked)
    min_vnp1_modcos: float = 0.65
    min_vnp1_matched: int = 2
    vnp1_sp_margin: float = -2.0
    min_vnp2_modcos: float = 0.68
    min_vnp2_matched: int = 2
    vnp2_sp_margin: float = -1.0
    regio_sp_margin: float = 1.5
    regio_min_routes: int = 1

    # mmp_edit_gen source gates
    min_mmp_parent_modcos: float = 0.65
    mmp_parent_sp_margin: float = -1.5
    mmp_seed_sp_margin: float = 1.5

    # Pure zero-prior spectral_insert margin vs known unpromoted slots
    sp_slot_margin: float = 1.0

    # Intra-generated ordering weights ONLY (NEVER used vs knowns!)
    modcos_tier_weight: float = 6.0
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
            ("route_weight", self.route_weight),
            ("multi_source_bonus", self.multi_source_bonus),
        ):
            if not math.isfinite(float(v)) or float(v) < 0.0:
                raise ValueError(f"{nm} must be finite and >= 0, got {v!r}")


def _known_pure_sp_plus_f(row: Mapping[str, Any]) -> float:
    if "sp_plus_f" in row and row["sp_plus_f"] is not None:
        v = float(row["sp_plus_f"])
        if math.isfinite(v):
            return v
    sp = float(row.get("spectral", 0.0) or 0.0)
    fr = float(row.get("fragment", 0.0) or 0.0)
    an = float(row.get("analogue", 0.0) or 0.0)
    fm = float(row.get("formula", 0.0) or 0.0)
    return (sp - fr - an) + fm


def _allocate_one(
    mid: str,
    known_df: pd.DataFrame,
    gen_cands: Sequence[Mapping[str, Any]],
    score_map: Mapping[tuple[str, str], Mapping[str, float]],
    formula_logp_by_fk: Mapping[int, float],
    policy: MMPAdmissionPolicy,
    *,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
    policy.validate()
    k_rows: list[dict[str, Any]] = []
    known_keys: set[str] = set()
    known_sp: list[float] = []
    top_known_sp = -1e9

    if known_df is not None and not known_df.empty:
        for _, r in known_df.iterrows():
            k = str(r["key"])
            if k in known_keys:
                continue
            known_keys.add(k)
            sp_pf = _known_pure_sp_plus_f(r)
            known_sp.append(sp_pf)
            if sp_pf > top_known_sp:
                top_known_sp = sp_pf
            k_rows.append({
                "molecule_id": mid,
                "key": k,
                "smiles": str(r.get("smiles", "")),
                "formula_key": int(r["formula_key"]) if "formula_key" in r and pd.notna(r["formula_key"]) else 0,
                "score": float(r["score"]) if "score" in r and pd.notna(r["score"]) else 0.0,
                "sp_plus_f": sp_pf,
                "promoted": bool(r.get("promoted", False)),
                "source": "index",
                "is_generated": False,
                "prior": float(r["prior"]) if "prior" in r and pd.notna(r["prior"]) else 0.0,
            })

    if not gen_cands:
        out = k_rows[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    admitted: list[tuple[float, float, str, dict[str, Any]]] = []
    for cand in gen_cands:
        ck = str(cand["key"])
        if ck in known_keys:
            continue
        sc = score_map.get((mid, ck))
        if sc is None:
            continue
        sp_n = float(sc["sp_neural"])
        if not math.isfinite(sp_n):
            continue
        fk = int(cand["formula_key"])
        f_term = float(formula_logp_by_fk.get(fk, 0.0))
        sp_gen = sp_n + f_term
        srcs = set(cand.get("sources", ()))

        has_v1 = bool(cand.get("has_vnp1", False)) or ("vnp_1step" in srcs) or ("vnp1" in srcs)
        has_v2 = bool(cand.get("has_vnp2", False)) or ("vnp_2step" in srcs) or ("vnp2" in srcs)
        has_rg = bool(cand.get("has_regio", False)) or ("regio_swap" in srcs) or ("regio" in srcs)
        p_mc = float(cand.get("parent_modcos", 0.0) or 0.0)
        p_mp = int(cand.get("parent_n_matched", 0) or 0)
        n_rt = int(cand.get("n_routes", 1) or 1)
        mc_mmp = float(cand.get("mmp_parent_modcos", 0.0) or 0.0)

        pass_vnp1 = (
            policy.enable_vnp1 and has_v1
            and p_mc >= policy.min_vnp1_modcos and p_mp >= policy.min_vnp1_matched
            and (top_known_sp < -1e8 or sp_gen >= top_known_sp + policy.vnp1_sp_margin)
        )
        pass_vnp2 = (
            policy.enable_vnp2 and has_v2
            and p_mc >= policy.min_vnp2_modcos and p_mp >= policy.min_vnp2_matched
            and (top_known_sp < -1e8 or sp_gen >= top_known_sp + policy.vnp2_sp_margin)
        )
        pass_regio = (
            policy.enable_regio and has_rg
            and n_rt >= policy.regio_min_routes
            and (top_known_sp < -1e8 or sp_gen >= top_known_sp + policy.regio_sp_margin)
        )
        pass_mmp_p = (
            policy.enable_mmp_parent and ("mmp_ref_parent" in srcs)
            and mc_mmp >= policy.min_mmp_parent_modcos
            and (top_known_sp < -1e8 or sp_gen >= top_known_sp + policy.mmp_parent_sp_margin)
        )
        pass_mmp_s = (
            policy.enable_mmp_seed and ("mmp_seed_df0" in srcs)
            and (top_known_sp < -1e8 or sp_gen >= top_known_sp + policy.mmp_seed_sp_margin)
        )
        if not (pass_vnp1 or pass_vnp2 or pass_regio or pass_mmp_p or pass_mmp_s):
            continue

        best_mc = max(p_mc if (pass_vnp1 or pass_vnp2) else 0.0, mc_mmp if pass_mmp_p else 0.0)
        n_pass = int(pass_vnp1) + int(pass_vnp2) + int(pass_regio) + int(pass_mmp_p) + int(pass_mmp_s)
        intra_rank = (
            sp_gen
            + policy.modcos_tier_weight * best_mc
            + policy.route_weight * math.log1p(max(1, n_rt))
            + (policy.multi_source_bonus if n_pass >= 2 else 0.0)
        )
        src_tag = "+".join(sorted(s for s, flg in (
            ("vnp1", pass_vnp1), ("vnp2", pass_vnp2), ("regio", pass_regio),
            ("mmp_parent", pass_mmp_p), ("mmp_seed", pass_mmp_s),
        ) if flg))
        admitted.append((
            intra_rank,
            sp_gen,
            ck,
            {
                "molecule_id": mid,
                "key": ck,
                "smiles": str(cand["smiles"]),
                "formula_key": fk,
                "score": sp_gen,
                "sp_plus_f": sp_gen,
                "promoted": False,
                "source": src_tag,
                "is_generated": True,
                "prior": 0.0,
                "_sp_raw": sp_gen,
            },
        ))

    if not admitted:
        out = k_rows[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    admitted.sort(key=lambda x: (-x[0], -x[1], x[2]))
    chosen = [x[3] for x in admitted[: int(policy.kmax)]]

    protect_n = max(int(policy.protect_top_m), int(policy.min_place) - 1)
    head = k_rows[:protect_n]
    rem_known = k_rows[protect_n:]
    if policy.protect_library_hits:
        k_prom = [r for r in rem_known if r["promoted"]]
        k_rest = [r for r in rem_known if not r["promoted"]]
    else:
        k_prom, k_rest = [], rem_known

    chosen_ins = sorted(chosen, key=lambda x: (-x["_sp_raw"], x["key"]))
    tail: list[dict[str, Any]] = []
    ki = 0
    gi = 0
    while ki < len(k_rest) or gi < len(chosen_ins):
        if gi < len(chosen_ins) and (
            ki >= len(k_rest) or chosen_ins[gi]["_sp_raw"] >= k_rest[ki]["sp_plus_f"] + policy.sp_slot_margin
        ):
            item_g = dict(chosen_ins[gi])
            item_g.pop("_sp_raw", None)
            tail.append(item_g)
            gi += 1
        elif ki < len(k_rest):
            tail.append(k_rest[ki])
            ki += 1
    while gi < len(chosen_ins):
        item_g = dict(chosen_ins[gi])
        item_g.pop("_sp_raw", None)
        tail.append(item_g)
        gi += 1

    merged = (head + k_prom + tail)[:top_k]
    for rnk, item in enumerate(merged, 1):
        item["rank"] = rnk
    return merged


def _batch_score_ens4_for_seeds(
    ds: str,
    mols: Sequence[str],
    row_groups: Sequence[Mapping[str, list[dict[str, Any]]]],
    spectra_path: Path,
    rk_stats: Sequence[Mapping[str, Any]],
    *,
    processes: int = 4,
) -> dict[tuple[str, str], float]:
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

    torch.set_num_threads(min(4, max(1, processes)))
    w_ship = combiner.resolve(VNS.ENS4_WEIGHT_SET)
    rk_paths = [scorers.resolve_ranker_checkpoint(fn) for fn in w_ship["ranker_files"]]
    rk_models = [contrastive.Ranker(p, threads=min(4, max(1, processes))) for p in rk_paths]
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
    print(
        f"  [{ds}] batched ens4 seed-MMP scoring: {len(pair_list):,} unique pairs across "
        f"{len(active_mols):,}/{len(mols):,} active mols in {time.time()-t0:.1f}s",
        flush=True,
    )
    return cache


def _filter_seeds_with_ens4(
    mols: Sequence[str],
    seed_by_mol: Mapping[str, list[dict[str, Any]]],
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
        for r in seed_by_mol.get(m, ()):
            rz = ens4_cache.get((m, str(r["smiles"])), float("nan"))
            if not math.isfinite(rz):
                continue
            if k_top > -1e8 and rz < k_top + min_rk_vs_known_top:
                continue
            rc = dict(r)
            rc["ens4_rk_z"] = rz
            scored.append((rz, rc))
        scored.sort(key=lambda x: (-x[0], x[1]["key"]))
        out[m] = [x[1] for x in scored[:max_keep_per_mol]]
    return out


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _merge_dr_and_mmp(
    mols: Sequence[str],
    dr_map: Mapping[str, Sequence[Mapping[str, Any]]],
    mmp_map: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mols:
        m = str(mid)
        by_k: dict[str, dict[str, Any]] = {}
        for r in dr_map.get(m, ()):
            k = str(r["key"])
            rc = dict(r)
            rc["sources"] = list(r.get("sources", ()))
            by_k[k] = rc
        for r in mmp_map.get(m, ()):
            k = str(r["key"])
            if k in by_k:
                rec = by_k[k]
                for s in r.get("sources", ()):
                    if s not in rec["sources"]:
                        rec["sources"].append(s)
                rec["mmp_parent_modcos"] = max(float(rec.get("mmp_parent_modcos", 0.0) or 0.0), float(r.get("mmp_parent_modcos", 0.0) or 0.0))
                rec["n_routes"] = int(rec.get("n_routes", 1) or 1) + int(r.get("n_routes", 1) or 1)
            else:
                rc = dict(r)
                rc["sources"] = list(r.get("sources", ()))
                by_k[k] = rc
        out[m] = list(by_k.values())
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--score-mode", choices=("auto", "local", "plan"), default="auto")
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--profile", default="wave_d_s4_t1a")
    p.add_argument("--deep-reach-dir", type=Path, default=DEEP_REACH_DEFAULT_DIR)
    p.add_argument("--mmp-lib", type=Path, default=OUT / "track2_mmp_edit/coconut_mmp_lib.json")
    p.add_argument("--top-n-deltas", type=int, default=120)
    p.add_argument("--min-parent-modcos", type=float, default=0.60)
    args = p.parse_args()

    t0 = time.time()
    mmp_lib = MEG.MMPLibrary.from_json(args.mmp_lib)
    dr_cache = args.deep_reach_dir.expanduser().resolve() / "score_cache"
    out_root = OUT / "track2_mmp_edit"
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(__file__).resolve().parent

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DEV04_DATASETS, base=base)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    modes = ("noref", "twins")
    base_dirs = FB.resolve_baseline_dirs(args.profile, DEV04_DATASETS, modes)

    ds_payloads: dict[str, dict[str, Any]] = {}
    total_unique_mmp = 0
    total_uncached = 0

    for ds in DEV04_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        if not mols:
            continue
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)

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

        dr_sc_p = dr_cache / f"{ds}_stage2_scores.parquet"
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

        pending_modes: dict[str, tuple[Any, Any, Any, Any]] = {}
        for mode in modes:
            dr_gen_p = dr_cache / f"{ds}_{mode}_gen_v1.json"
            dr_gdata = json.loads(dr_gen_p.read_text(encoding="utf-8"))
            dr_A_by_mode[mode], dr_B_by_mode[mode] = dr_gdata["mA"], dr_gdata["mB"]

            gen_cache_p = cache_dir / f"{ds}_{mode}_mmp_gen_v1.json"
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

                # Mode B: spectrum-grounded parent MMP edits (tight modcos >= 0.60, max 3/mol)
                gpA, _ = MEG.find_mmp_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, mmp_lib,
                    hidden=hidden, top_n_deltas=args.top_n_deltas,
                    max_parents_per_mol=6, min_modcos=args.min_parent_modcos,
                )
                vpA, _ = MEG.generate_mmp_parent_edits(
                    gpA, idx, mmp_lib, deleted_keys_by_mol=None,
                    max_candidates_per_mol=3, max_products_per_parent=8,
                )
                gpB, _ = MEG.find_mmp_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, mmp_lib,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    top_n_deltas=args.top_n_deltas, max_parents_per_mol=6, min_modcos=args.min_parent_modcos,
                )
                vpB, _ = MEG.generate_mmp_parent_edits(
                    gpB, idx, mmp_lib, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=3, max_products_per_parent=8,
                )

                # Mode A: ΔF=0 seed MMP swaps (raw top-24 -> ens4 filter to top-1/mol above known top - 0.015)
                vcA_raw, _ = MEG.generate_mmp_seed_edits(
                    seeds_A, idx, mmp_lib, deleted_keys_by_mol=None,
                    max_candidates_per_mol=24, max_products_per_seed=12,
                )
                vcB_raw, _ = MEG.generate_mmp_seed_edits(
                    seeds_B, idx, mmp_lib, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=24, max_products_per_seed=12,
                )
                pending_modes[mode] = (vpA, vpB, vcA_raw, vcB_raw)

        if pending_modes:
            all_raw = []
            for vpA, vpB, vcA_raw, vcB_raw in pending_modes.values():
                all_raw.extend((vcA_raw, vcB_raw))
            ens4_cache = _batch_score_ens4_for_seeds(
                ds, mols, all_raw, spectra_path, known["rk_stats"], processes=args.processes,
            )
            for mode, (vpA, vpB, vcA_raw, vcB_raw) in pending_modes.items():
                vcA = _filter_seeds_with_ens4(mols, vcA_raw, ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                vcB = _filter_seeds_with_ens4(mols, vcB_raw, ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                mA = MEG.merge_mmp_sources(mols, vpA, vcA)
                mB = MEG.merge_mmp_sources(mols, vpB, vcB)
                DC._atomic_write_json(cache_dir / f"{ds}_{mode}_mmp_gen_v1.json", {"mA": mA, "mB": mB})
                merged_A_by_mode[mode], merged_B_by_mode[mode] = mA, mB

        for mode in modes:
            for md in (merged_A_by_mode[mode], merged_B_by_mode[mode]):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}

        uncached = [v for pk, v in ds_unique.items() if pk not in dr_cached_keys]
        total_unique_mmp += len(ds_unique)
        total_uncached += len(uncached)
        print(f"[{ds}] mmp unique pairs={len(ds_unique):,} (uncached vs deep_reach={len(uncached):,})", flush=True)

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
        }

    print(
        f"TOTAL mmp unique pairs={total_unique_mmp:,} | uncached={total_uncached:,} (local cap={LOCAL_SCORE_CAP:,})",
        flush=True,
    )

    # Guard: if > 10,000 uncached pairs (or --score-mode plan), emit Colab plan and stop cleanly at 0 CU!
    if args.score_mode == "plan" or (args.score_mode == "auto" and total_uncached > LOCAL_SCORE_CAP):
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
            "total_unique_mmp": total_unique_mmp,
            "total_uncached_pairs": total_uncached,
            "local_cap": LOCAL_SCORE_CAP,
            "plan_dir": str(plan_dir),
            "plans": plans,
        }
        DC._atomic_write_json(res_dir / "stage2_plan_dev04.json", plan_summary)
        print(json.dumps(plan_summary, indent=2), flush=True)
        return 0

    # Phase 2: Local CPU scoring (<= 10,000 net-new pairs) + official judge.py lao & dirs!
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
                cache_path=cache_dir / f"{ds}_mmp_stage2_scores.parquet",
                processes=args.processes,
            )
            parts.append(sc_new)
        if not parts:
            score_maps_by_ds[ds] = {}
            continue
        score_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="first")
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        score_df = score_df[score_df["molecule_id"].astype(str).isin(mol_to_idx)].reset_index(drop=True)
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
        smap = {
            (str(m_s), str(k_s)): {"sp_neural": float(sp_val), "glacier_v2": float(gl_val)}
            for m_s, k_s, sp_val, gl_val in zip(
                score_df["molecule_id"].astype(str),
                score_df["key"].astype(str),
                sp_v,
                score_df["glacier_v2"].to_numpy(np.float64),
            )
        }
        score_maps_by_ds[ds] = smap

    def _emit_dirs(pol: MMPAdmissionPolicy, dest_root: Path, *, stack_dr: bool) -> None:
        for ds, pl in ds_payloads.items():
            smap = score_maps_by_ds[ds]
            for mode in modes:
                mols_df, by_mid = pl["fb_by_mode"][mode]
                all_mids = mols_df["molecule_id"].astype(str).tolist()
                if stack_dr:
                    gen_A = _merge_dr_and_mmp(all_mids, pl["dr_A_by_mode"][mode], pl["merged_A_by_mode"][mode])
                    gen_B = _merge_dr_and_mmp(all_mids, pl["dr_B_by_mode"][mode], pl["merged_B_by_mode"][mode])
                else:
                    gen_A = pl["merged_A_by_mode"][mode]
                    gen_B = pl["merged_B_by_mode"][mode]
                rows_A: list[dict[str, Any]] = []
                rows_B: list[dict[str, Any]] = []
                for mid in all_mids:
                    df_m = by_mid.get(mid)
                    tk = truth.get(mid, set())
                    df_b = df_m[~df_m["key"].astype(str).isin(tk)] if (df_m is not None and not df_m.empty) else pd.DataFrame()
                    fk_to_f_a = {}
                    if df_m is not None and not df_m.empty:
                        for _, kr in df_m.iterrows():
                            fki = int(kr["formula_key"])
                            if fki not in fk_to_f_a:
                                fk_to_f_a[fki] = float(kr.get("formula", 0.0) or 0.0)
                    fk_to_f_b = {}
                    if not df_b.empty:
                        for _, kr in df_b.iterrows():
                            fki = int(kr["formula_key"])
                            if fki not in fk_to_f_b:
                                fk_to_f_b[fki] = float(kr.get("formula", 0.0) or 0.0)
                    rows_A.extend(_allocate_one(mid, df_m, gen_A.get(mid, ()), smap, fk_to_f_a, pol))
                    rows_B.extend(_allocate_one(mid, df_b, gen_B.get(mid, ()), smap, fk_to_f_b, pol))
                _write_ranked_dir(dest_root / f"condA_{mode}" / ds, mols_df, rows_A)
                _write_ranked_dir(dest_root / f"condB_{mode}" / ds, mols_df, rows_B)

    # Emit live base_a (exact apples-to-apples baseline for live_vs_cube_baseline=False!)
    base_a_root = out_root / "base_a"
    for ds, pl in ds_payloads.items():
        for mode in modes:
            mols_df, by_mid = pl["fb_by_mode"][mode]
            all_mids = mols_df["molecule_id"].astype(str).tolist()
            rows_base = []
            for mid in all_mids:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                for rnk, (_, r) in enumerate(df_m.head(CUT).iterrows(), 1):
                    rows_base.append({
                        "molecule_id": mid,
                        "key": str(r["key"]),
                        "rank": rnk,
                        "source": "index",
                        "is_generated": False,
                        "prior": float(r["prior"]) if "prior" in r and pd.notna(r["prior"]) else 0.0,
                    })
            _write_ranked_dir(base_a_root / mode / ds, mols_df, rows_base)

    pol_standalone = MMPAdmissionPolicy(enable_mmp_parent=True, enable_mmp_seed=True)
    pol_stacked = MMPAdmissionPolicy(
        enable_vnp1=True, enable_vnp2=True, enable_regio=True,
        enable_mmp_parent=True, enable_mmp_seed=True,
    )

    _emit_dirs(pol_standalone, out_root / "standalone_mmp", stack_dr=False)
    _emit_dirs(pol_stacked, out_root / "stacked_dr_mmp", stack_dr=True)

    # Run official judge.py lao & judge.py dirs
    import subprocess
    py = sys.executable

    def _run_judge(cmd: list[str]) -> None:
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    for label, root_d in (("standalone", out_root / "standalone_mmp"), ("stacked", out_root / "stacked_dr_mmp")):
        for mode in modes:
            _run_judge([
                py, "-I", str(ROOT / "pipeline/evaluation/judge.py"), "lao",
                "--tier", "dev04", "--mode", mode,
                "--branch", "exp-w4-mmp-edit", "--track", "track2",
                "--base-a-dir", str(base_a_root / mode),
                "--cond-a-dir", str(root_d / f"condA_{mode}"),
                "--cond-b-dir", str(root_d / f"condB_{mode}"),
                "--out-json", str(res_dir / f"judge_lao_{label}_{mode}_dev04.json"),
            ])
        # Condition A dirs check
        _run_judge([
            py, "-I", str(ROOT / "pipeline/evaluation/judge.py"), "dirs",
            "--tier", "dev04", "--baseline-profile", args.profile,
            "--branch", "exp-w4-mmp-edit", "--track", "track2",
            "--noref-dir", str(root_d / "condA_noref"),
            "--twins-dir", str(root_d / "condA_twins"),
            "--out-json", str(res_dir / f"judge_dirs_{label}_condA_dev04.json"),
        ])

    summary_run = {
        "total_unique_mmp": total_unique_mmp,
        "total_uncached_pairs": total_uncached,
        "policy_standalone": asdict(pol_standalone),
        "policy_stacked": asdict(pol_stacked),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    DC._atomic_write_json(out_root / "run_summary.json", summary_run)
    print(f"Finished full dev04 Stage-2 LAO evaluation in {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
