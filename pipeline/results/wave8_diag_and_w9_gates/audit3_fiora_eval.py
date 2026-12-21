"""Audit 3 (Step 2): Idea #47 Pre-Gate — Strictly Unseen (`~pluskal_ms2`) `neg_only` FIORA Kill-Test.

Evaluates `fiora_OS_v1.0.0.pt` [M-H]- simulations on all 101 strictly unseen (`~pluskal_ms2`)
`neg_only` dev04 molecules (`99` `public_natural_products` + `2` `enveda_natural_products`)
on top of `wave_d_s4_t1a` (which uses `s3_neg_v2.pt` via `glacier_v2` channel) using 5-fold OOF
`w >= 0` at 0% shrinkage (both CLL/softmax and MRR grid-search OOF, plus fixed-w upper-bound sweep).

Kill gate (Round 4): DROP `#47` before any `2.0 CU` GPU retraining if unseen `neg_only` OOF delta
over `wave_d_s4_t1a` (`s3_neg_v2`) is `< +0.0080` MRR.

Strictly dev folds 0-4 only (zero CASMI files read).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import simulated as S
from pipeline.paths import INPUTS, OUT

OUT_DIR = Path(__file__).resolve().parent
WORK = OUT / "wave8_diag"
SIM_CACHE = INPUTS / "fiora" / "sim_cache" / "part-00000.parquet"
FIXED_NCE = (20.0, 35.0, 60.0)
ROUND_NCE, NCE_RANGE = 5.0, (10.0, 80.0)
KILL_GATE_MRR = 0.0080


def energy_steps(ev, precursor_mz) -> tuple[float, ...]:
    if ev is None or precursor_mz is None or not np.isfinite(precursor_mz) or precursor_mz <= 0:
        return ()
    out = []
    for v in np.atleast_1d(np.asarray(ev, dtype=object)):
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f) and f > 0:
            n = ROUND_NCE * np.floor(f * 500.0 / float(precursor_mz) / ROUND_NCE + 0.5)
            out.append(float(min(max(n, NCE_RANGE[0]), NCE_RANGE[1])))
    return tuple(sorted(set(out)))


def load_fiora_store(needed_smiles: set[str]) -> dict[tuple[str, float], tuple[np.ndarray, np.ndarray]]:
    store: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
    paths = sorted((WORK / "fiora_store").glob("part-*.parquet"))
    if SIM_CACHE.is_file():
        paths = [SIM_CACHE] + paths
    for p in paths:
        df = pd.read_parquet(p, columns=["smiles", "adduct", "energy", "mz", "intensity", "error"])
        df = df.loc[(df["adduct"] == "[M-H]-") & (df["smiles"].isin(needed_smiles))]
        for smi, en, mz, it, err in zip(df["smiles"], df["energy"], df["mz"], df["intensity"], df["error"]):
            if err:
                continue
            key = (str(smi), float(en))
            if key not in store and len(mz) > 0:
                store[key] = (np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64))
    return store


def merge_steps(store: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]], smi: str, steps: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray] | None:
    mzs_l, its_l = [], []
    for e in steps:
        v = store.get((smi, float(e)))
        if v is not None:
            mzs_l.append(v[0])
            its_l.append(v[1])
    if not mzs_l:
        return None
    if len(mzs_l) == 1:
        return mzs_l[0], its_l[0]
    mz = np.concatenate(mzs_l)
    it = np.concatenate(its_l)
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    # Merge peaks within 1e-4 Da (same fragment across energies)
    if len(mz) <= 1:
        return mz, it
    out_mz, out_it = [mz[0]], [it[0]]
    for k in range(1, len(mz)):
        if mz[k] - out_mz[-1] <= 1e-4:
            out_it[-1] += it[k]
        else:
            out_mz.append(mz[k])
            out_it.append(it[k])
    return np.asarray(out_mz, dtype=np.float64), np.asarray(out_it, dtype=np.float64)


def _rank_mrr(
    mols_order: list[str],
    mol_groups: dict[str, dict[str, Any]],
    weights_by_mol: dict[str, float],
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule (place, rr) under `mode` ('nolib' or 'noref') with `tot + w * fiora_cos`."""
    places = np.full(len(mols_order), np.nan, dtype=np.float64)
    rrs = np.zeros(len(mols_order), dtype=np.float64)
    for i, mid in enumerate(mols_order):
        g = mol_groups.get(mid)
        if g is None:
            continue
        w = float(weights_by_mol[mid])
        score = g["tot"] + w * g["fiora"]
        is_ans = g["is_answer"]
        if not np.any(is_ans):
            continue
        if mode == "noref":
            lib = g["lib_noref"]
            cut = g["eff_cut"]
            promoted = np.isfinite(lib) & (lib >= cut)
            # Match judge.py ordering: promoted first by lib desc, then unpromoted by score desc
            key1 = np.where(promoted, 1, 0)
            key2 = np.where(promoted, lib, score)
            perm = np.lexsort((-score, -key2, -key1))
        else:
            perm = np.argsort(-score, kind="stable")
        ans_pos = np.flatnonzero(is_ans[perm])
        if len(ans_pos):
            pl = float(ans_pos[0] + 1)
            places[i] = pl
            rrs[i] = 1.0 / pl if pl <= J.CUT else 0.0
    return places, rrs


def _fit_cll_weight(mol_groups: dict[str, dict[str, Any]], train_mids: list[str], l2: float = 1e-4) -> float:
    """Fit w >= 0 by conditional log-likelihood of the answer among candidates (0% shrinkage)."""
    items = []
    for mid in train_mids:
        g = mol_groups.get(mid)
        if g is None or not np.any(g["is_answer"]):
            continue
        # Only shortlisted candidates where FIORA was scored (matching fiora_term.py)
        mask = g["in_shortlist"]
        if not np.any(g["is_answer"][mask]):
            continue
        items.append((g["tot"][mask], g["fiora"][mask], g["is_answer"][mask]))

    def nll(w: float) -> float:
        loss = 0.5 * l2 * w * w
        for tot, f, is_a in items:
            s = tot + w * f
            m = float(np.max(s))
            lse = m + float(np.log(np.sum(np.exp(s - m))))
            # Log-sum-exp over answer rows (usually 1)
            sa = s[is_a]
            ma = float(np.max(sa))
            lse_a = ma + float(np.log(np.sum(np.exp(sa - ma))))
            loss += lse - lse_a
        return loss

    res = minimize_scalar(nll, bounds=(0.0, 40.0), method="bounded")
    return float(max(0.0, res.x))


def main() -> None:
    t0 = time.time()
    unseen = pd.read_parquet(WORK / "unseen_neg_only_molecules.parquet")
    unseen_mids = unseen["molecule_id"].astype(str).tolist()
    unseen_set = set(unseen_mids)
    fold_map = dict(zip(unseen["molecule_id"].astype(str), unseen["fold"].astype(str)))

    cdir = DC.resolve_cube_dir(None)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    need_chans = sorted(set(J.needed_channels_for_spec(spec)) | {"glacier_v2"})
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())

    # Extract exact wave_d_s4_t1a per-candidate scores using judge.py's internal scorer via a collector hook
    captured: dict[str, pd.DataFrame] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        if ctx["mode"] == "noref":
            sub = ctx["candidates"].copy()
            sub["tot"] = np.asarray(ctx["tot"], dtype=np.float64)
            sub["lib_noref"] = np.asarray(ctx["lib_sim"], dtype=np.float64) if ctx["lib_sim"] is not None else np.nan
            eff = ctx["lib_cut"]
            sub["eff_cut"] = np.asarray(eff, dtype=np.float64) if np.ndim(eff) > 0 else float(eff)
            captured[ds] = sub.loc[sub["molecule_id"].astype(str).isin(unseen_set)].copy()
        return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]

    J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=("noref",),
        hook=_capture_hook, cube_dir=cdir,
    )
    cand_df = pd.concat(captured.values(), ignore_index=True)

    # Also attach g2_neg_cos and g2_hybrid from glacier_v2 channel for standalone comparison
    g2 = channels["glacier_v2"]
    base_idx = base[["molecule_id", "key"]].copy()
    base_idx["g2_neg_cos"] = g2["g2_neg_cos"].to_numpy(np.float64)
    base_idx["g2_hybrid"] = g2["g2_hybrid"].to_numpy(np.float64)
    base_idx = base_idx.loc[base_idx["molecule_id"].astype(str).isin(unseen_set)].drop_duplicates(["molecule_id", "key"])
    cand_df = cand_df.drop(columns=["g2_neg_cos"], errors="ignore").merge(
        base_idx, on=["molecule_id", "key"], how="left"
    )

    # Load query spectra for unseen neg_only molecules
    query_specs: dict[str, list[tuple[float, np.ndarray, np.ndarray, tuple[float, ...]]]] = {}
    for ds in sorted(unseen["dataset"].astype(str).unique()):
        ds_mids = set(unseen.loc[unseen["dataset"] == ds, "molecule_id"].astype(str))
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        t = pq.read_table(
            sp_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        ).to_pandas()
        t = t.loc[t["molecule_id"].astype(str).isin(ds_mids)]
        for m, a, p, mz, it, ev in zip(
            t["molecule_id"].astype(str), t["adduct"], t["precursor_mz"],
            t["ms2_mzs"], t["ms2_normalized_intensities"], t["collision_energy_ev"],
        ):
            a_norm = norm_adduct(a)
            if a_norm not in S.FAMILY or S.FAMILY[a_norm] != "N":
                continue
            comp = S.comparable(mz, it, p, a_norm)
            if comp is None:
                continue
            steps = energy_steps(ev, p)
            query_specs.setdefault(m, []).append((comp[0], comp[1], comp[2], steps if steps else FIXED_NCE))

    # Load FIORA simulations
    needed_smiles = set(cand_df.loc[cand_df["in_shortlist"].to_numpy(bool), "smiles"].astype(str))
    fiora_store = load_fiora_store(needed_smiles)

    # Compute FIORA cosine for each candidate
    fiora_cos = np.zeros(len(cand_df), dtype=np.float64)
    has_fiora = np.zeros(len(cand_df), dtype=bool)
    merged_cache: dict[tuple[str, tuple[float, ...]], tuple[np.ndarray, np.ndarray] | None] = {}

    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    smis_arr = cand_df["smiles"].astype(str).to_numpy()
    sl_arr = cand_df["in_shortlist"].to_numpy(bool)

    for idx in range(len(cand_df)):
        if not sl_arr[idx]:
            continue
        mid = mids_arr[idx]
        sps = query_specs.get(mid)
        if not sps:
            continue
        smi = smis_arr[idx]
        vals = []
        for cut, mmz, mw, steps in sps:
            ck = (smi, steps)
            if ck not in merged_cache:
                merged_cache[ck] = merge_steps(fiora_store, smi, steps)
            sim = merged_cache[ck]
            if sim is not None:
                vals.append(S.cosine(cut, mmz, mw, sim[0], sim[1]))
        if vals:
            fiora_cos[idx] = float(np.mean(vals))
            has_fiora[idx] = True

    cand_df["fiora_cos"] = fiora_cos
    cand_df["has_fiora"] = has_fiora

    # Build per-molecule groups
    mol_groups: dict[str, dict[str, Any]] = {}
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mol_groups[str(mid)] = {
            "tot": g["tot"].to_numpy(np.float64),
            "fiora": g["fiora_cos"].to_numpy(np.float64),
            "g2_neg_cos": np.nan_to_num(g["g2_neg_cos"].to_numpy(np.float64), nan=0.0),
            "g2_hybrid": np.nan_to_num(g["g2_hybrid"].to_numpy(np.float64), nan=0.0),
            "lib_noref": g["lib_noref"].to_numpy(np.float64),
            "eff_cut": g["eff_cut"].to_numpy(np.float64),
            "is_answer": g["is_answer"].to_numpy(bool),
            "in_shortlist": g["in_shortlist"].to_numpy(bool),
            "formula_key": g["formula_key"].astype(str).to_numpy(),
        }

    # Standalone forward-model comparison inside answer's formula (among shortlisted candidates)
    standalone = {"fiora_cos": [], "g2_neg_cos": [], "g2_hybrid": []}
    for mid in unseen_mids:
        g = mol_groups.get(mid)
        if g is None or not np.any(g["is_answer"]):
            continue
        ans_form = g["formula_key"][np.flatnonzero(g["is_answer"])[0]]
        m = g["in_shortlist"] & (g["formula_key"] == ans_form)
        if m.sum() < 2 or not np.any(g["is_answer"][m]):
            continue
        for col in ("fiora", "g2_neg_cos", "g2_hybrid"):
            k = "fiora_cos" if col == "fiora" else col
            vals = g[col][m]
            perm = np.argsort(-vals, kind="stable")
            pl = int(np.flatnonzero(g["is_answer"][m][perm])[0]) + 1
            standalone[k].append(pl)

    standalone_summary = {
        k: {
            "n": len(v),
            "median_rank": float(np.median(v)) if v else None,
            "hit1_rate": round(float(np.mean([p == 1 for p in v])), 4) if v else None,
            "mrr25": round(float(np.mean([1.0 / p if p <= 25 else 0.0 for p in v])), 4) if v else None,
        }
        for k, v in standalone.items()
    }

    # Baseline (w = 0)
    zero_w = {m: 0.0 for m in unseen_mids}
    pl_base_nr, rr_base_nr = _rank_mrr(unseen_mids, mol_groups, zero_w, "noref")
    pl_base_nl, rr_base_nl = _rank_mrr(unseen_mids, mol_groups, zero_w, "nolib")

    # 5-fold OOF CLL (w >= 0, 0% shrinkage)
    folds = sorted(set(fold_map.values()))
    cll_w_by_fold: dict[str, float] = {}
    cll_w_by_mol: dict[str, float] = {}
    for f in folds:
        tr = [m for m in unseen_mids if fold_map[m] != f]
        te = [m for m in unseen_mids if fold_map[m] == f]
        wf = _fit_cll_weight(mol_groups, tr, l2=1e-4)
        cll_w_by_fold[f] = round(wf, 4)
        for m in te:
            cll_w_by_mol[m] = wf

    pl_cll_nr, rr_cll_nr = _rank_mrr(unseen_mids, mol_groups, cll_w_by_mol, "noref")
    pl_cll_nl, rr_cll_nl = _rank_mrr(unseen_mids, mol_groups, cll_w_by_mol, "nolib")
    boot_cll_nr = J.paired_boot(rr_base_nr, rr_cll_nr, pl_base_nr, pl_cll_nr, n_boot=J.BOOT)
    boot_cll_nl = J.paired_boot(rr_base_nl, rr_cll_nl, pl_base_nl, pl_cll_nl, n_boot=J.BOOT)

    # 5-fold OOF direct MRR grid search (w >= 0, 0% shrinkage)
    grid = np.linspace(0.0, 25.0, 51)
    mrr_oof_w_by_fold: dict[str, float] = {}
    mrr_oof_w_by_mol: dict[str, float] = {}
    for f in folds:
        tr = [m for m in unseen_mids if fold_map[m] != f]
        te = [m for m in unseen_mids if fold_map[m] == f]
        best_w, best_mrr = 0.0, -1.0
        for w in grid:
            _, rrs = _rank_mrr(tr, mol_groups, {m: float(w) for m in tr}, "noref")
            mv = float(rrs.mean())
            if mv > best_mrr + 1e-12:
                best_mrr, best_w = mv, float(w)
        mrr_oof_w_by_fold[f] = round(best_w, 4)
        for m in te:
            mrr_oof_w_by_mol[m] = best_w

    pl_grid_nr, rr_grid_nr = _rank_mrr(unseen_mids, mol_groups, mrr_oof_w_by_mol, "noref")
    pl_grid_nl, rr_grid_nl = _rank_mrr(unseen_mids, mol_groups, mrr_oof_w_by_mol, "nolib")
    boot_grid_nr = J.paired_boot(rr_base_nr, rr_grid_nr, pl_base_nr, pl_grid_nr, n_boot=J.BOOT)
    boot_grid_nl = J.paired_boot(rr_base_nl, rr_grid_nl, pl_base_nl, pl_grid_nl, n_boot=J.BOOT)

    # In-sample oracle sweep over w >= 0 (upper bound)
    sweep = []
    for w in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0):
        pl_s, rr_s = _rank_mrr(unseen_mids, mol_groups, {m: w for m in unseen_mids}, "noref")
        pl_sl, rr_sl = _rank_mrr(unseen_mids, mol_groups, {m: w for m in unseen_mids}, "nolib")
        sweep.append({
            "w": w,
            "noref_mrr": round(float(rr_s.mean()), 4),
            "noref_delta": round(float(rr_s.mean() - rr_base_nr.mean()), 4),
            "nolib_mrr": round(float(rr_sl.mean()), 4),
            "nolib_delta": round(float(rr_sl.mean() - rr_base_nl.mean()), 4),
        })

    cll_delta_nr = float(boot_cll_nr["diff"])
    cll_delta_nl = float(boot_cll_nl["diff"])
    grid_delta_nr = float(boot_grid_nr["diff"])
    passes_gate = (cll_delta_nr >= KILL_GATE_MRR) or (grid_delta_nr >= KILL_GATE_MRR)
    recommendation = "GO" if passes_gate else "NO_GO_DROP"
    reason = (
        f"Strictly unseen (~pluskal_ms2) neg_only (n={len(unseen_mids)}) 5-fold OOF delta over wave_d_s4_t1a (s3_neg_v2): "
        f"CLL OOF noref={cll_delta_nr:+.4f} {boot_cll_nr['ci95']} (nolib={cll_delta_nl:+.4f}), "
        f"MRR-grid OOF noref={grid_delta_nr:+.4f} {boot_grid_nr['ci95']}. "
        + ("Clears +0.0080 MRR kill gate." if passes_gate else "Fails +0.0080 MRR kill gate -> DROP #47 before spending 2.0 CU GPU retraining.")
    )

    out = {
        "schema_version": "audit3_fiora_killtest/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "kill_gate_mrr": KILL_GATE_MRR,
        "n_unseen_neg_only": len(unseen_mids),
        "by_dataset": unseen["dataset"].value_counts().to_dict(),
        "fiora_coverage_shortlist_rate": round(float(cand_df.loc[cand_df["in_shortlist"].to_numpy(bool), "has_fiora"].mean()), 4),
        "standalone_inside_formula": standalone_summary,
        "baseline_wave_d_s4_t1a": {
            "noref_mrr": round(float(rr_base_nr.mean()), 4),
            "nolib_mrr": round(float(rr_base_nl.mean()), 4),
        },
        "oof_cll_w_ge_0_shrink0": {
            "weights_by_fold": cll_w_by_fold,
            "noref": boot_cll_nr,
            "nolib": boot_cll_nl,
        },
        "oof_mrr_grid_w_ge_0_shrink0": {
            "weights_by_fold": mrr_oof_w_by_fold,
            "noref": boot_grid_nr,
            "nolib": boot_grid_nl,
        },
        "insample_sweep": sweep,
        "recommendation": recommendation,
        "reason": reason,
    }
    (OUT_DIR / "audit3_fiora_killtest.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"[Audit 3] Done in {out['elapsed_s']}s | Recommendation: {recommendation}")
    print(f"  n={len(unseen_mids)} unseen neg_only | FIORA shortlist coverage={out['fiora_coverage_shortlist_rate']*100:.1f}%")
    print(f"  Standalone inside formula: fiora_cos={standalone_summary['fiora_cos']} vs g2_neg_cos={standalone_summary['g2_neg_cos']} vs g2_hybrid={standalone_summary['g2_hybrid']}")
    print(f"  Baseline wave_d_s4_t1a: noref={out['baseline_wave_d_s4_t1a']['noref_mrr']:.4f}, nolib={out['baseline_wave_d_s4_t1a']['nolib_mrr']:.4f}")
    print(f"  OOF CLL (w>=0):  noref {boot_cll_nr['diff']:+.4f} {boot_cll_nr['ci95']} (+{boot_cll_nr['better']}/-{boot_cll_nr['worse']}) | nolib {boot_cll_nl['diff']:+.4f} {boot_cll_nl['ci95']} | w={cll_w_by_fold}")
    print(f"  OOF Grid (w>=0): noref {boot_grid_nr['diff']:+.4f} {boot_grid_nr['ci95']} (+{boot_grid_nr['better']}/-{boot_grid_nr['worse']}) | nolib {boot_grid_nl['diff']:+.4f} {boot_grid_nl['ci95']} | w={mrr_oof_w_by_fold}")


if __name__ == "__main__":
    main()
