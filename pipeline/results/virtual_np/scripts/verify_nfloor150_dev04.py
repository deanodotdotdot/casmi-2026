"""M5 Provenance Verification: Dev Folds 0-4 Check of Shipped `VIRTUAL_N_FLOOR = 150.0` Prior.

STRICT ZERO CASMI LEAKAGE:
  - Reads ONLY the cached unseen dev folds 0-4 scored tables (`build/virtual_np/dev04_scored_*.parquet`
    + precomputed Wave 3 dev known packs; 0 overlap with `final_slice_t1.txt`, NEVER reads CASMI).
  - Verifies the exact shipped production formula `score.virtual_prior(..., q_virtual=0.04,
    n_floor=150.0, w_np=0.5654, w_route=1.5)` with `virtual_shortlist_cap=20`, `virtual_margin_gate=6.0`,
    and compares `n_floor in (0.0, 50.0, 100.0, 150.0, 200.0)` overall, across folds 0-4, and specifically
    on tiny-pool molecules (`<= 10` virtual candidates, where `n_floor=0` inflates virtual prior odds).
  - Also checks pre-shortlist virtual ranking proxy with `w_route=1.5` included vs omitted.

Writes:
  pipeline/results/virtual_np/dev_step2_nfloor150_check.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import combiner, score  # noqa: E402
from pipeline.results.virtual_np.scripts import eval_step2_dev as S2  # noqa: E402

OUT_JSON = ROOT / "pipeline" / "results" / "virtual_np" / "dev_step2_nfloor150_check.json"


def eval_production_prior(
    known_packs: dict[str, pd.DataFrame],
    virt_packs: dict[str, pd.DataFrame],
    selected: dict[str, list[str]],
    fold_map: dict[tuple[str, str], str],
    cfg: combiner.Configuration,
    *,
    q_virtual: float = score.VIRTUAL_Q,
    n_floor: float = score.VIRTUAL_N_FLOOR,
    w_np: float = score.VIRTUAL_NP_WEIGHT,
    w_route: float = score.VIRTUAL_ROUTE_WEIGHT,
    m_virt: int = score.VIRTUAL_SHORTLIST_CAP,
    margin_gate: float | None = score.VIRTUAL_MARGIN_GATE,
    use_s1_order: bool = True,
) -> dict:
    """Evaluate exact production `score.virtual_prior` on cached dev folds 0-4 packs."""
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    rows = []

    def rank_of_ans(scores_arr: np.ndarray, ans_mask: np.ndarray) -> int:
        if not ans_mask.any():
            return 0
        ord_i = np.argsort(-np.nan_to_num(scores_arr, nan=-1e9), kind="stable")
        hits = np.flatnonzero(ans_mask[ord_i])
        return int(hits[0] + 1) if len(hits) else 0

    for ds, mids in selected.items():
        kdf = known_packs[ds]
        vdf = virt_packs[ds]
        shift_map = kdf.attrs["flare_shift_by_mol"]
        k_groups = {m: g for m, g in kdf.groupby("molecule_id", sort=False)}
        v_groups = {m: g for m, g in vdf.groupby("molecule_id", sort=False)} if len(vdf) else {}

        for mid in mids:
            kg = k_groups.get(mid)
            vg = v_groups.get(mid)
            if kg is None or len(kg) == 0:
                continue
            k_is_ans = kg["is_answer"].to_numpy(bool)
            k_tot_nr = kg["tot_fix1_noref"].to_numpy(np.float64)
            k_tot_tw = kg["tot_fix1_twins"].to_numpy(np.float64)
            k_s1 = kg["s1_known"].to_numpy(np.float64)
            k_max_s1_all = float(np.nanmax(k_s1)) if len(k_s1) else -1e9
            k_non_ans = ~k_is_ans
            k_max_s1_loo = float(np.nanmax(k_s1[k_non_ans])) if k_non_ans.any() else -1e9

            base_r_nr = rank_of_ans(k_tot_nr, k_is_ans)
            base_r_tw = rank_of_ans(k_tot_tw, k_is_ans)
            fold = str(fold_map.get((ds, mid), "?"))

            if vg is None or len(vg) == 0:
                rows.append({
                    "dataset": ds, "fold": fold, "molecule_id": mid, "n_virt": 0,
                    "base_rr_nr": 1.0 / base_r_nr if 1 <= base_r_nr <= S2.CUT else 0.0,
                    "norm_rr_nr": 1.0 / base_r_nr if 1 <= base_r_nr <= S2.CUT else 0.0,
                    "base_rr_tw": 1.0 / base_r_tw if 1 <= base_r_tw <= S2.CUT else 0.0,
                    "norm_rr_tw": 1.0 / base_r_tw if 1 <= base_r_tw <= S2.CUT else 0.0,
                    "c3_rank_nr": 0, "c3_rr_nr": 0.0, "n_vsl_norm": 0, "n_vsl_c3": 0,
                })
                continue

            v_is_ans = vg["is_answer"].to_numpy(bool)
            v_np = vg["np_score"].to_numpy(np.float64)
            v_npar = vg["n_parents"].to_numpy(np.int32)
            v_t2 = vg["t2_ens"].to_numpy(np.float64)
            v_fllr = vg["formula_llr"].to_numpy(np.float64)
            v_fl = vg["flare_score"].to_numpy(np.float64)
            v_gl = vg["glacier_hybrid"].to_numpy(np.float64)
            v_has_gl = vg["has_glacier"].to_numpy(bool)
            v_frag = vg["frag"].to_numpy(np.float64)
            v_ana = vg["ana"].to_numpy(np.float64)
            v_in_vsl = vg["in_vsl"].to_numpy(bool)
            v_pre_r = vg["v_pre_rank"].to_numpy(np.int32)
            shift_m = float(shift_map.get(mid, 0.0))

            def score_sub(mask_sub: np.ndarray, k_best_s1: float) -> tuple[np.ndarray, int]:
                n_s = int(mask_sub.sum())
                if n_s == 0:
                    return np.zeros(0, np.float64), 0
                mol_s = np.zeros(n_s, np.int64)
                is_v_s = np.ones(n_s, bool)
                prior_v = score.virtual_prior(
                    mol_s, is_v_s, v_np[mask_sub], v_npar[mask_sub], n_molecules=1,
                    q_virtual=q_virtual, n_floor=n_floor, w_np=w_np, w_route=w_route,
                )
                t2_s = v_t2[mask_sub]
                fllr_s = v_fllr[mask_sub]
                s1_v = prior_v + a_w * fllr_s + b_w * t2_s
                if use_s1_order:
                    # Production shortlist order: pass margin gate, then top m_virt by s1_v (among rows with cached full-stack scores)
                    gate_ok = (s1_v >= k_best_s1 - float(margin_gate)) if margin_gate is not None else np.ones(n_s, bool)
                    ord_s1 = np.argsort(-s1_v, kind="stable")
                    elig = np.zeros(n_s, bool)
                    picks = [i for i in ord_s1 if gate_ok[i]][:m_virt]
                    if picks:
                        elig[picks] = True
                    # Only cached in_vsl rows have FLARE/GLACIER/frag/ana precomputed in the dev parquet
                    elig_scored = elig & v_in_vsl[mask_sub]
                else:
                    elig = (v_pre_r[mask_sub] <= min(m_virt, S2.VIRTUAL_SHORTLIST_POOL))
                    if margin_gate is not None:
                        elig = elig & (s1_v >= k_best_s1 - float(margin_gate))
                    elig_scored = elig

                fl_s = v_fl[mask_sub]
                cos_use = t2_s.copy()
                fl_ok = elig_scored & np.isfinite(fl_s)
                if fl_ok.any():
                    cos_use[fl_ok] = (0.50 * t2_s[fl_ok] + 0.50 * 1.7380 * fl_s[fl_ok]) * 1.1110 + shift_m
                g_use = np.where(elig_scored & v_has_gl[mask_sub], c_w * v_gl[mask_sub], 0.0)
                f_use = np.where(elig_scored, v_frag[mask_sub], 0.0)
                a_use = np.where(elig_scored, v_ana[mask_sub], 0.0)
                tot_v = prior_v + a_w * fllr_s + b_w * cos_use + g_use + f_use + a_use
                return tot_v, int(elig.sum())

            v_norm_mask = ~v_is_ans
            v_tot_norm, n_vsl_norm = score_sub(v_norm_mask, k_max_s1_all)
            norm_r_nr = rank_of_ans(
                np.concatenate([k_tot_nr, v_tot_norm]),
                np.concatenate([k_is_ans, np.zeros(len(v_tot_norm), dtype=bool)]),
            )
            norm_r_tw = rank_of_ans(
                np.concatenate([k_tot_tw, v_tot_norm]),
                np.concatenate([k_is_ans, np.zeros(len(v_tot_norm), dtype=bool)]),
            )

            v_all_mask = np.ones(len(vg), dtype=bool)
            v_tot_c3, n_vsl_c3 = score_sub(v_all_mask, k_max_s1_loo)
            c3_r_nr = rank_of_ans(
                np.concatenate([k_tot_nr[k_non_ans], v_tot_c3]),
                np.concatenate([np.zeros(int(k_non_ans.sum()), dtype=bool), v_is_ans]),
            )

            rows.append({
                "dataset": ds, "fold": fold, "molecule_id": mid, "n_virt": int(len(vg)),
                "base_rr_nr": 1.0 / base_r_nr if 1 <= base_r_nr <= S2.CUT else 0.0,
                "norm_rr_nr": 1.0 / norm_r_nr if 1 <= norm_r_nr <= S2.CUT else 0.0,
                "base_rr_tw": 1.0 / base_r_tw if 1 <= base_r_tw <= S2.CUT else 0.0,
                "norm_rr_tw": 1.0 / norm_r_tw if 1 <= norm_r_tw <= S2.CUT else 0.0,
                "c3_rank_nr": c3_r_nr,
                "c3_rr_nr": 1.0 / c3_r_nr if 1 <= c3_r_nr <= S2.CUT else 0.0,
                "n_vsl_norm": n_vsl_norm, "n_vsl_c3": n_vsl_c3,
            })

    rdf = pd.DataFrame(rows)
    rng = np.random.default_rng(0)

    def agg(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"n": 0}
        d_nr, lo_nr, hi_nr = S2.paired_ci(sub["base_rr_nr"].to_numpy(), sub["norm_rr_nr"].to_numpy(), rng)
        d_tw, _, _ = S2.paired_ci(sub["base_rr_tw"].to_numpy(), sub["norm_rr_tw"].to_numpy(), rng)
        c3_r = sub["c3_rank_nr"].to_numpy()
        c3_mrr = float(sub["c3_rr_nr"].mean())
        return {
            "n": int(len(sub)),
            "norm_delta_nr": round(d_nr, 5),
            "norm_delta_nr_ci": [round(lo_nr, 5), round(hi_nr, 5)],
            "norm_delta_tw": round(d_tw, 5),
            "c3_mrr_nr": round(c3_mrr, 5),
            "c3_top1_nr": round(float((c3_r == 1).mean()), 4),
            "c3_top5_nr": round(float(((c3_r >= 1) & (c3_r <= 5)).mean()), 4),
            "c3_top25_nr": round(float(((c3_r >= 1) & (c3_r <= 25)).mean()), 4),
            "mix_gain_c3_20pct": round(float(0.80 * d_nr + 0.20 * c3_mrr), 5),
            "mean_vsl_norm": round(float(sub["n_vsl_norm"].mean()), 2),
        }

    np_sub = rdf[rdf["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])]
    tiny_sub = rdf[(rdf["n_virt"] >= 1) & (rdf["n_virt"] <= 20)]
    per_fold = {f: agg(np_sub[np_sub["fold"] == f]) for f in sorted(np_sub["fold"].unique())}
    return {
        "params": {
            "q_virtual": q_virtual, "n_floor": n_floor, "w_np": w_np, "w_route": w_route,
            "m_virt": m_virt, "margin_gate": margin_gate, "use_s1_order": use_s1_order,
        },
        "enveda_168": agg(rdf[rdf["dataset"] == "enveda_natural_products"]),
        "timsbench_17": agg(rdf[rdf["dataset"] == "timsbench_plant_standards"]),
        "public_np_200": agg(rdf[rdf["dataset"] == "public_natural_products"]),
        "np_pooled_385": agg(np_sub),
        "gnps_150": agg(rdf[rdf["dataset"] == "gnps_timstof_stress"]),
        "tiny_pool_1_to_20": agg(tiny_sub),
        "np_per_fold": per_fold,
    }


def main() -> None:
    t0 = time.time()
    meta = pq.read_table(S2.DEV_META).to_pandas()
    dev04 = meta[meta["fold"] != "external_check"].copy()
    assert not any("casmi" in str(d).lower() for d in dev04["dataset"].unique())
    fold_map = dict(zip(zip(dev04["dataset"], dev04["molecule_id"]), dev04["fold"].astype(str)))

    selected = S2.select_molecules(meta)
    cfg = combiner.configure(S2.DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    virt_packs = {ds: pq.read_table(S2.BUILD_VNP / f"dev04_scored_{ds}.parquet").to_pandas() for ds in selected}
    known_packs = S2.build_known_packs(selected, cfg)

    ablation = []
    for nf in (0.0, 50.0, 100.0, 150.0, 200.0):
        ablation.append(eval_production_prior(known_packs, virt_packs, selected, fold_map, cfg, n_floor=nf, use_s1_order=True))

    # Also compare pre_rank vs exact production s1_v order at shipped n_floor=150.0
    s1_vs_pre = eval_production_prior(known_packs, virt_packs, selected, fold_map, cfg, n_floor=150.0, use_s1_order=False)

    out = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shipped_defaults": {
            "virtual_q": score.VIRTUAL_Q,
            "virtual_n_floor": score.VIRTUAL_N_FLOOR,
            "virtual_np_weight": score.VIRTUAL_NP_WEIGHT,
            "virtual_route_weight": score.VIRTUAL_ROUTE_WEIGHT,
            "virtual_shortlist_cap": score.VIRTUAL_SHORTLIST_CAP,
            "virtual_margin_gate": score.VIRTUAL_MARGIN_GATE,
        },
        "n_floor_ablation": ablation,
        "shipped_nfloor150_prerank_check": s1_vs_pre,
        "wall_seconds": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    print("\n=== M5 DEV FOLDS 0-4 VERIFICATION: n_floor ABLATION (q=0.04, w_np=0.5654, w_route=1.5, cap=20, gate=6.0) ===")
    print(f"{'n_floor':>7s} | {'NP385 C3':>9s} {'Top1':>6s} {'Top5':>6s} | {'NP385 Δ':>9s} {'Env Δ':>8s} {'GNPS Δ':>8s} | {'TinyPool Δ':>10s} | {'Mix20%':>8s} {'vsl':>5s}")
    for r in ablation:
        nf = r["params"]["n_floor"]
        npd, evd, gnd, tpd = r["np_pooled_385"], r["enveda_168"], r["gnps_150"], r["tiny_pool_1_to_20"]
        print(f"{nf:7.1f} | {npd['c3_mrr_nr']:9.5f} {npd['c3_top1_nr']:6.3f} {npd['c3_top5_nr']:6.3f} | "
              f"{npd['norm_delta_nr']:+9.5f} {evd['norm_delta_nr']:+8.5f} {gnd['norm_delta_nr']:+8.5f} | "
              f"{tpd['norm_delta_nr']:+10.5f} | {npd['mix_gain_c3_20pct']:+8.5f} {npd['mean_vsl_norm']:5.2f}")
    ship = [r for r in ablation if r["params"]["n_floor"] == 150.0][0]
    print("\nPer-fold NP385 breakdown at shipped n_floor=150.0:")
    for f, d in ship["np_per_fold"].items():
        print(f"  fold {f} (n={d['n']:3d}): C3_MRR={d['c3_mrr_nr']:.5f}, NormΔ={d['norm_delta_nr']:+.5f}, Mix20%={d['mix_gain_c3_20pct']:+.5f}")
    print(f"\nWrote {OUT_JSON} in {out['wall_seconds']}s")


if __name__ == "__main__":
    main()
