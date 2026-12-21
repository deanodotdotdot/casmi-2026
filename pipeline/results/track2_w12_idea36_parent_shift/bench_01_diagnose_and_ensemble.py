"""W12 Idea #36 Bench 01 (0-CU): Build/cache #36 e35 GLACIER v2 shift sims, diagnose the exact
timsbench regression of `v1_shift` vs `reach_v4_unlocked`, and evaluate strict 5-fold OOF
`v1` + `v1_shift` ensembles (`(1-alpha)*p_v1 + alpha*p_v1_shift`) via production
`LIR.admit_specialist_candidates` (zero prod-vs-bench divergence, 0 CASMI reads).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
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
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_idea36_parent_shift"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_shift_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
N_WORKERS = 7

# Exact shipped reach_v4_unlocked policy (merged at 2afe4575)
REACH_V4_POLICY = replace(
    P1.REACH_V3_P12,
    tier1_prob=0.96,
    tier1_margin=2.5,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_or_load_shift_sims(
    items_by: Mapping[str, list[dict[str, Any]]],
    q_specs: Mapping[str, list[dict[str, Any]]],
) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], dict[str, str], dict[str, Any]]:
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
        _log(f"Simulated {len(missing):,} #36 SMILES in {sim_timing['elapsed_s']}s")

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


def eval_with_policy(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    policy: LIR.SpecialistAdmissionPolicy,
) -> dict[str, Any]:
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, policy, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, policy, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def blend_probs(p1: Sequence[np.ndarray], p2: Sequence[np.ndarray], alpha: float) -> list[np.ndarray]:
    return [(1.0 - alpha) * a + alpha * b for a, b in zip(p1, p2)]


def main() -> int:
    t0 = time.time()
    P36._register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]

    items_hyg: dict[str, list[dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        pA, pB, diag = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)
        _log(f"OOF hyg/v1/{mode}: AP={diag['mean_np_ap']} mono_ok={diag['all_monotone_logit_weights_ge_0']}")

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, sim_timing = build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {str(g.get("smiles", "")) for m in MODES for it in items_hyg[m] for novs in (it["novA"], it["novB"]) for g in novs if g.get("smiles")}
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, regio_diag = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pA, pB)
        _log(f"OOF hyg/v1_shift/{mode}: AP={diag['mean_np_ap']} mono_ok={diag['all_monotone_logit_weights_ge_0']}")

    # Evaluate baselines and alpha sweep of (1 - alpha) * p_v1 + alpha * p_v1_shift under REACH_V4_POLICY
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    alphas = (0.0, 0.25, 0.35, 0.50, 0.65, 0.75, 1.0)
    for mode in MODES:
        _reg("reach_v3_p12_hygiene", mode, eval_with_policy(items_hyg[mode], probs_v1[mode][0], probs_v1[mode][1], P1.REACH_V3_P12))
        for a in alphas:
            tag = "reach_v4_unlocked" if a == 0.0 else ("v1_shift_only" if a == 1.0 else f"ens_a{int(round(a * 100)):02d}")
            pA_b = blend_probs(probs_v1[mode][0], probs_sh[mode][0], a)
            pB_b = blend_probs(probs_v1[mode][1], probs_sh[mode][1], a)
            _reg(tag, mode, eval_with_policy(items_sh[mode], pA_b, pB_b, REACH_V4_POLICY))

    # Diagnose exact timsbench molecules where v1_shift_only differs from reach_v4_unlocked
    tb_diag: list[dict[str, Any]] = []
    res_v4_nr = results["reach_v4_unlocked"]["noref"]
    res_sh_nr = results["v1_shift_only"]["noref"]
    tb_mids = set(st["molecules"].loc[masks["timsbench"], "molecule_id"].astype(str).tolist())
    def _opt_int(v: Any) -> int | None:
        return None if (v is None or (isinstance(v, float) and np.isnan(v))) else int(v)

    for idx, it in enumerate(items_sh["noref"]):
        mid = str(it["molecule_id"])
        if mid not in tb_mids:
            continue
        pA_v4, pB_v4 = _opt_int(res_v4_nr["plA"][idx]), _opt_int(res_v4_nr["plB"][idx])
        pA_sh, pB_sh = _opt_int(res_sh_nr["plA"][idx]), _opt_int(res_sh_nr["plB"][idx])
        if pA_v4 != pA_sh or pB_v4 != pB_sh:
            tkeys = set(it["tkeys"])
            p1_B = probs_v1["noref"][1][idx]
            p2_B = probs_sh["noref"][1][idx]
            hit_info = []
            for j, g in enumerate(it["novB"]):
                if str(g["key"]) in tkeys:
                    hit_info.append({
                        "key": str(g["key"]),
                        "p_v1": round(float(p1_B[j]), 4),
                        "p_v1_shift": round(float(p2_B[j]), 4),
                        "sp_plus_f": round(float(g.get("sp_plus_f", 0.0)), 4),
                        "dd_composite": round(float(g.get("dd_composite", 0.0)), 4),
                        "dd_simile": round(float(g.get("dd_simile_shift_cos", 0.0)), 4),
                    })
            tb_diag.append({
                "molecule_id": mid,
                "v4_place_A": pA_v4,
                "sh_place_A": pA_sh,
                "v4_place_B": pB_v4,
                "sh_place_B": pB_sh,
                "truth_hits_in_novB": hit_info,
            })
    _log(f"TIMS-Bench diagnosis (v1_shift_only vs reach_v4_unlocked): {json.dumps(tb_diag)}")

    # Print full paired table vs BOTH reach_v3_p12_hygiene AND reach_v4_unlocked
    paired_vs_hyg: dict[str, Any] = {}
    paired_vs_v4: dict[str, Any] = {}
    tags = ["reach_v4_unlocked", "ens_a25", "ens_a35", "ens_a50", "ens_a65", "ens_a75", "v1_shift_only"]
    for tag in tags:
        paired_vs_hyg[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v3_p12_hygiene"][m], masks) for m in MODES}
        paired_vs_v4[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v4_unlocked"][m], masks) for m in MODES}
        d_hyg = paired_vs_hyg[tag]["noref"]
        d_v4 = paired_vs_v4[tag]["noref"]
        s_nr = P2.slice_summary(frames[tag]["noref"], masks)
        _log(
            f"[{tag:18s}] vs_hyg: np={d_hyg['np_annotated']['delta_net25']:+.4f}{d_hyg['np_annotated']['delta_net25_ci95']} "
            f"ev={d_hyg['enveda_0_4']['delta_net25']:+.4f}{d_hyg['enveda_0_4']['delta_net25_ci95']} "
            f"tb={d_hyg['timsbench']['delta_net25']:+.4f} "
            f"| vs_v4: np={d_v4['np_annotated']['delta_net25']:+.4f}{d_v4['np_annotated']['delta_net25_ci95']} "
            f"ev={d_v4['enveda_0_4']['delta_net25']:+.4f}{d_v4['enveda_0_4']['delta_net25_ci95']} "
            f"tb={d_v4['timsbench']['delta_net25']:+.4f} "
            f"| H_top1={s_nr['np_annotated']['H_top1']:.4f} genA={s_nr['dev_0_4']['gen_A']:.3f}"
        )

    out = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "sim_timing": sim_timing,
        "regio_diag": regio_diag,
        "timsbench_diagnosis": tb_diag,
        "variants": {n: {m: P2.slice_summary(frames[n][m], masks) for m in MODES} for n in frames},
        "paired_vs_hyg": paired_vs_hyg,
        "paired_vs_v4": paired_vs_v4,
    }
    DC._atomic_write_json(RES_DIR / "bench_01_diagnose_and_ensemble.json", out)
    _log(f"Saved bench_01_diagnose_and_ensemble.json in {out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
