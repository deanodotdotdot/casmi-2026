"""W12 Bench 02 (0-CU): Stack #57 + #36 + Adaptive Tail kmax (4-6 in Places 6-25 on !promoted)
under the 4 December 2026 CI-Positive Bundling ruling.

Strict 5-fold nested OOF on #51a-filtered dev04 score_cache (145,377 pairs), apples-to-apples vs
reach_v3_p12_hygiene (plus continuity vs reach_v3_p12).
Zero CASMI reads; uses 12 CPU workers under nice -n 10 with OMP_NUM_THREADS=1; writes only to
this worktree's build/track2_w12_reach_v4_unlocked/ and pipeline/results/track2_w12_reach_v4_unlocked/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_reach_v4_unlocked"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_shift_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
N_WORKERS = 12
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _has_promoted_known(krows: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(r.get("promoted", False)) for r in krows)


def _is_multi_parent(g: Mapping[str, Any]) -> bool:
    n_routes = int(g.get("n_routes", 0) or 0)
    n_src = len(g.get("sources") or ())
    parents = g.get("parent_keys") or g.get("parents") or ()
    return n_routes >= 2 or n_src >= 2 or len(parents) >= 2


def build_or_load_shift_sims(items_by: Mapping[str, list[dict[str, Any]]], q_specs: Mapping[str, list[dict[str, Any]]]) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], dict[str, str], dict[str, Any]]:
    """Build or load #36 e35 GLACIER v2 simulations on 12 CPU workers + record exact throughput timing."""
    all_parent_keys: set[str] = set()
    cand_smiles: dict[str, str] = {}
    needed_pkeys_pol: set[tuple[str, str]] = set()
    needed_ckeys_pol: set[tuple[str, str]] = set()

    for mode in MODES:
        for it in items_by[mode]:
            mid = str(it["molecule_id"])
            pols = {qs["polarity"] for qs in q_specs.get(mid, [])}
            if not pols:
                continue
            for novs in (it["novA"], it["novB"]):
                if not novs:
                    continue
                sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                for idx in np.argsort(-sp_arr, kind="mergesort")[: P36.TOP_K_SIM]:
                    g = novs[int(idx)]
                    pk = g.get("best_parent_key")
                    if not pk:
                        continue
                    pk_s = str(pk)
                    ck_s = str(g["key"])
                    all_parent_keys.add(pk_s)
                    cand_smiles[ck_s] = str(g.get("smiles", "") or "")
                    for pol in pols:
                        needed_pkeys_pol.add((pk_s, pol))
                        needed_ckeys_pol.add((ck_s, pol))

    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_parent_keys))],
    )
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)

    needed: dict[tuple[str, str], str] = {}
    for pk, pol in needed_pkeys_pol:
        if pk in parent_smiles:
            needed[(pk, pol)] = parent_smiles[pk]
    for ck, pol in needed_ckeys_pol:
        if ck in cand_smiles and cand_smiles[ck]:
            needed[(ck, pol)] = cand_smiles[ck]

    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if SIM_CACHE_PATH.is_file():
        df = pq.read_table(SIM_CACHE_PATH).to_pandas()
        for r in df.itertuples(index=False):
            m = np.asarray(r.mz, dtype=np.float64)
            w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
            nrm = float(np.linalg.norm(w))
            if nrm > 0.0:
                w = w / nrm
            sims[(str(r.molecule_key), str(r.polarity))] = (m, w)
        _log(f"Loaded {len(sims):,} cached #36 sims from {SIM_CACHE_PATH}")

    missing = {kp: smi for kp, smi in needed.items() if kp not in sims}
    new_rows: list[tuple[str, str, list[float], list[float]]] = []
    if missing:
        for pol, sdir in (("pos", GLACIER_V2_POS_STORE / "timsTOF" / "e35"), ("neg", GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35")):
            want = {k for k, p in missing if p == pol}
            if not want or not sdir.is_dir():
                continue
            for pf in sorted(sdir.rglob("*.parquet")):
                t = pq.read_table(pf, columns=["molecule_key", "mz", "intensity"])
                mkeys = t["molecule_key"].to_pylist()
                hit_idx = [i for i, k in enumerate(mkeys) if str(k) in want and (str(k), pol) not in sims]
                if not hit_idx:
                    continue
                sub = t.take(hit_idx).to_pandas()
                for r in sub.itertuples(index=False):
                    k = str(r.molecule_key)
                    if (k, pol) in sims:
                        continue
                    mz_p, w_p = P36._prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
                    sims[(k, pol)] = (mz_p, w_p)
                    new_rows.append((k, pol, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}

    sim_timing = {"n_simulated": len(missing), "n_parents_unique": len(parent_smiles), "n_workers": N_WORKERS, "elapsed_s": 0.0}
    if missing:
        by_pol: dict[str, list[tuple[str, str]]] = {"pos": [], "neg": []}
        for (k, pol), smi in sorted(missing.items()):
            by_pol[pol].append((k, smi))
        tasks = []
        for pol in ("pos", "neg"):
            arr = by_pol[pol]
            if not arr:
                continue
            csz = max(32, (len(arr) + N_WORKERS * 6 - 1) // (N_WORKERS * 6))
            for i in range(0, len(arr), csz):
                tasks.append((pol, arr[i : i + csz]))
        _log(f"Simulating {len(missing):,} missing #36 SMILES on {N_WORKERS} CPU workers...")
        t_s = time.time()
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=mp_worker_initializer) as ex:
            for part in ex.map(P36._sim_worker, tasks):
                new_rows.extend(part)
                for k, pol, ml, il in part:
                    m = np.asarray(ml, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(il, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[(k, pol)] = (m, w)
        sim_timing["elapsed_s"] = round(time.time() - t_s, 1)
        _log(f"Simulated {len(missing):,} #36 SMILES in {sim_timing['elapsed_s']}s ({len(missing)/max(sim_timing['elapsed_s'],0.1):.1f} SMILES/s on {N_WORKERS} CPU cores)")

    if new_rows:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        seen = set()
        out_rows = []
        for k, pol, ml, il in new_rows:
            if (k, pol) not in seen:
                seen.add((k, pol))
                out_rows.append({"molecule_key": k, "polarity": pol, "mz": ml, "intensity": il})
        if SIM_CACHE_PATH.is_file():
            for r in pq.read_table(SIM_CACHE_PATH).to_pandas().itertuples(index=False):
                kp = (str(r.molecule_key), str(r.polarity))
                if kp not in seen:
                    seen.add(kp)
                    out_rows.append({"molecule_key": kp[0], "polarity": kp[1], "mz": list(r.mz), "intensity": list(r.intensity)})
        DC._atomic_write_parquet(SIM_CACHE_PATH, pd.DataFrame(out_rows))

    return sims, parent_smiles, sim_timing


def admit_reach_v4(
    krows: Sequence[Mapping[str, Any]],
    novs: Sequence[Mapping[str, Any]],
    probs: np.ndarray,
    base_policy: LIR.SpecialistAdmissionPolicy,
    *,
    tier1_prob: float | None = None,
    tier1_margin: float | None = None,
    tail_kmax: int = 2,
    tail_prob_thr: float = 0.12,
    tail_min_place: int = 6,
    tail_slot_margin: float = 0.0,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
    """Direct call into production `LIR.admit_specialist_candidates` (zero production-vs-benchmark divergence)."""
    pol = replace(
        base_policy,
        tier1_prob=tier1_prob,
        tier1_margin=2.5 if tier1_margin is None else float(tier1_margin),
        tail_kmax=int(tail_kmax) if int(tail_kmax) > int(base_policy.kmax) else None,
        tail_prob_threshold=float(tail_prob_thr),
        tail_min_place=int(tail_min_place),
        tail_slot_margin=float(tail_slot_margin),
    )
    return LIR.admit_specialist_candidates(krows, novs, probs, pol, top_k=top_k)


def eval_policy_on_items(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    **kw: Any,
) -> dict[str, Any]:
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        mA = admit_reach_v4(it["rows_A"], it["novA"], a, P1.REACH_V3_P12, **kw)
        mB = admit_reach_v4(it["rows_B"], it["novB"], b, P1.REACH_V3_P12, **kw)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def write_variant_dirs(st: Mapping[str, Any], name: str, mode: str, items, res) -> Path:
    root = WORK_DIR / "bench02_variants" / name
    by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, a, b in zip(items, res["admA"], res["admB"]):
        by_ds_A[it["dataset"]].extend(a)
        by_ds_B[it["dataset"]].extend(b)
    for ds in DC.DEV_DATASETS:
        mols_df = pq.read_table(st["base_dirs"][(ds, mode)] / "molecules.parquet").to_pandas()
        for cond, rows in (("cond_a", by_ds_A[ds]), ("cond_b", by_ds_B[ds])):
            d = root / cond / mode / ds
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet", compression="zstd")
            df = pd.DataFrame(rows)
            keep = [
                c for c in (
                    "molecule_id", "key", "rank", "source", "is_generated", "prior",
                    "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                ) if c in df.columns
            ]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = WORK_DIR / "base_a" / mode / ds
        ba.mkdir(parents=True, exist_ok=True)
        for fn in ("molecules.parquet", "ranked.parquet"):
            if not (ba / fn).is_file():
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())
    return root


def run_judge_lao(name: str, root: Path, mode: str) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_lao_{name}_{mode}_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(WORK_DIR / "base_a" / mode),
            "--cond-a-dir", str(root / "cond_a" / mode),
            "--cond-b-dir", str(root / "cond_b" / mode),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_judge_dirs(name: str, cand_root: Path, base_noref: Path, base_twins: Path, suffix: str = "condA_vs_hyg") -> dict[str, Any]:
    out_json = RES_DIR / f"judge_dirs_{name}_{suffix}_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
            "--base-noref-dir", str(base_noref),
            "--noref-dir", str(cand_root / "cond_a" / "noref"),
            "--base-twins-dir", str(base_twins),
            "--twins-dir", str(cand_root / "cond_a" / "twins"),
            "--tier", "dev04", "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.time()
    P36._register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()

    items_raw, items_hyg = {}, {}
    probs_raw, probs_hyg = {}, {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_raw[mode] = raw_it
        items_hyg[mode] = hyg_it
        pAr, pBr, _ = P2.run_oof(raw_it, LIR.FEATURE_SCHEMA_V1)
        pAh, pBh, _ = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_raw[mode] = (pAr, pBr)
        probs_hyg[mode] = (pAh, pBh)

    # Build/load #36 shift features on hygiene items
    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, sim_timing = build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {str(g.get("smiles", "")) for m in MODES for it in items_hyg[m] for novs in (it["novA"], it["novB"]) for g in novs if g.get("smiles")}
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, regio_diag = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_sh = {}
    for mode in MODES:
        pAs, pBs, ds_diag = P2.run_oof(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pAs, pBs)
        _log(f"OOF hyg/v1_shift/{mode}: AP={ds_diag['mean_np_ap']} mono_ok={ds_diag['all_monotone_logit_weights_ge_0']}")

    # Inner OOF for strict nested selection of adaptive tail kmax!
    _log("Running leak-free inner OOF for hyg_v1 and hyg_v1_shift (noref)...")
    inner_v1 = P2.run_inner_oof(items_hyg["noref"], LIR.FEATURE_SCHEMA_V1)
    inner_sh = P2.run_inner_oof(items_sh["noref"], P36.SHIFT_SCHEMA_NAME)
    P2.assert_no_selection_leak(inner_v1)
    P2.assert_no_selection_leak(inner_sh)
    _log("assert_no_selection_leak passed")

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    for mode in MODES:
        _reg("reach_v3_p12", mode, eval_policy_on_items(items_raw[mode], probs_raw[mode][0], probs_raw[mode][1]))
        _reg("reach_v3_p12_hygiene", mode, eval_policy_on_items(items_hyg[mode], probs_hyg[mode][0], probs_hyg[mode][1]))
        _reg("t1_v1", mode, eval_policy_on_items(items_hyg[mode], probs_hyg[mode][0], probs_hyg[mode][1], tier1_prob=0.96, tier1_margin=2.5))
        _reg("t1_v1_shift", mode, eval_policy_on_items(items_sh[mode], probs_sh[mode][0], probs_sh[mode][1], tier1_prob=0.96, tier1_margin=2.5))

    # Adaptive tail kmax sweep (Places 6-25 on !promoted) with strict 5-fold nested OOF!
    tail_grid = []
    for tk in (2, 3, 4, 5, 6):
        if tk == 2:
            tail_grid.append({"tail_kmax": 2, "tail_prob_thr": 0.12, "tail_min_place": 6, "tail_slot_margin": 1.0})
        else:
            for tp in (0.04, 0.06, 0.08, 0.10, 0.12):
                for tmp in (6, 8):
                    for tsm in (0.0, 1.0):
                        tail_grid.append({"tail_kmax": tk, "tail_prob_thr": tp, "tail_min_place": tmp, "tail_slot_margin": tsm})

    def _run_nested_tail(tag: str, it_by, pr_by, inner_n, *, use_t1: bool) -> dict[str, Any]:
        t1_kw = {"tier1_prob": 0.96, "tier1_margin": 2.5} if use_t1 else {}
        picks = {}
        grid_all = []
        for f in [*map(str, FOLDS), "all"]:
            it_s, pA_s, pB_s = P2.selection_inputs(f, it_by["noref"], pr_by["noref"][0], pr_by["noref"][1], inner_n)
            sel = np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f]) if f != "all" else np.isin(fold_arr, [str(x) for x in FOLDS])
            best_c = tail_grid[0]
            best_v = -1e9
            for cfg in tail_grid:
                r = eval_policy_on_items(it_s, pA_s, pB_s, **t1_kw, **cfg)
                fr = P2.per_molecule_frame(st, r, "noref")
                s = P2.slice_summary(fr, masks, sel)
                feas = (
                    s["dev_0_4"]["gen_A"] <= 3.5
                    and s["enveda_0_4"]["H_top1"] >= 0.0
                    and s["np_annotated"]["H_top1"] >= -0.0015
                    and s["dev_pubchem_only"]["H"] >= -0.004
                    and s["np_0_4"]["H"] >= -0.0008
                )
                if f == "all":
                    grid_all.append({
                        **cfg, "feasible": feas,
                        "np_ann_net25": round(s["np_annotated"]["net25"], 6),
                        "enveda_net25": round(s["enveda_0_4"]["net25"], 6),
                        "pubchem_net25": round(s["dev_pubchem_only"]["net25"], 6),
                        "np_0_4_H": round(s["np_0_4"]["H"], 6),
                        "np_H_top1": round(s["np_annotated"]["H_top1"], 6),
                        "gen_A": round(s["dev_0_4"]["gen_A"], 3),
                    })
                if feas and s["np_annotated"]["net25"] > best_v + 1e-12:
                    best_v = s["np_annotated"]["net25"]
                    best_c = cfg
            picks[f] = best_c
            _log(f"  [{tag}] fold={f} pick: {best_c} (sel np_ann={best_v:.6f})")

        for mode in MODES:
            out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
            for row_it, a, b in zip(it_by[mode], pr_by[mode][0], pr_by[mode][1]):
                cfg = picks[str(row_it["fold"])] if row_it["fold"] in FOLDS else picks["all"]
                r = eval_policy_on_items([row_it], [a], [b], **t1_kw, **cfg)
                for k in out:
                    out[k].extend(r[k])
            _reg(tag, mode, out)
        grid_all.sort(key=lambda r: (-int(r["feasible"]), -r["np_ann_net25"]))
        return {"picks": picks, "top15_all": grid_all[:15]}

    nested_info = {
        "tail_only_v1": _run_nested_tail("tail_only_v1", items_hyg, probs_hyg, inner_v1, use_t1=False),
        "t1_plus_tail_v1": _run_nested_tail("t1_plus_tail_v1", items_hyg, probs_hyg, inner_v1, use_t1=True),
        "t1_shift_plus_tail": _run_nested_tail("t1_shift_plus_tail", items_sh, probs_sh, inner_sh, use_t1=True),
    }

    paired = {}
    for cand in ("t1_v1", "t1_v1_shift", "tail_only_v1", "t1_plus_tail_v1", "t1_shift_plus_tail"):
        for ref_name in ("reach_v3_p12_hygiene", "reach_v3_p12"):
            paired[f"{cand}__vs__{ref_name}"] = {
                mode: P2.paired_table(frames[cand][mode], frames[ref_name][mode], masks)
                for mode in MODES
            }
        d_nr = paired[f"{cand}__vs__reach_v3_p12_hygiene"]["noref"]
        s_nr = P2.slice_summary(frames[cand]["noref"], masks)
        _log(
            f"[SUMMARY {cand:20s} vs hyg noref] np_ann={d_nr['np_annotated']['delta_net25']:+.4f} {d_nr['np_annotated']['delta_net25_ci95']} "
            f"| ev={d_nr['enveda_0_4']['delta_net25']:+.4f} {d_nr['enveda_0_4']['delta_net25_ci95']} "
            f"| pc={d_nr['dev_pubchem_only']['delta_net25']:+.4f} | genA={s_nr['dev_0_4']['gen_A']:.3f} | H_np={s_nr['np_0_4']['H']:.5f} | H_top1={s_nr['np_annotated']['H_top1']:.5f}"
        )

    # Judge top candidates
    hyg_root = None
    for mode in MODES:
        hyg_root = write_variant_dirs(st, "reach_v3_p12_hygiene", mode, items_hyg[mode], results["reach_v3_p12_hygiene"][mode])

    judge_out = {}
    for name, it_by in (("tail_only_v1", items_hyg), ("t1_plus_tail_v1", items_hyg), ("t1_shift_plus_tail", items_sh)):
        judge_out[name] = {}
        root_v = None
        for mode in MODES:
            root_v = write_variant_dirs(st, name, mode, it_by[mode], results[name][mode])
            rec = run_judge_lao(name, root_v, mode)
            judge_out[name][f"lao_{mode}"] = {"verdict": rec["verdict"], "slices": {s: rec["slices"][s] for s in SLICES if s in rec["slices"]}}
        rec_d = run_judge_dirs(name, root_v, hyg_root / "cond_a" / "noref", hyg_root / "cond_a" / "twins")
        judge_out[name]["dirs_vs_hyg"] = {"verdict": rec_d.get("verdict"), "reasons": rec_d.get("reasons")}
        _log(f"[JUDGE {name}] lao_nr={judge_out[name]['lao_noref']['verdict']} lao_tw={judge_out[name]['lao_twins']['verdict']} dirs_hyg={judge_out[name]['dirs_vs_hyg']['verdict']}")

    report = {
        "schema_version": "w12_bench02_adaptive_tail_tier1/v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "sim_timing": sim_timing,
        "regio_diag": regio_diag,
        "nested_info": nested_info,
        "variants": {n: {m: P2.slice_summary(frames[n][m], masks) for m in MODES} for n in frames},
        "paired": paired,
        "judge": judge_out,
    }
    out_p = RES_DIR / "bench_02_adaptive_tail_tier1.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
