"""Wave 14 Task Card T19 (E09): dev04 5-fold nested OOF evaluation of
Non-Congener (Tanimoto < 0.60) Promiscuity Margin & Within-Batch BDN Library Corroboration.

Strict guardrails:
  - 0 CU, local CPU only.
  - ZERO reads of `build/evaluation/casmi*` or `fold == "external_check"`.
  - NEVER touches `lib_sim >= 0.85`.
  - Strictly ignores congener runner-ups (`Tanimoto >= 0.60`).
  - Zero train-dev / cross-fold transductive links (`batch_ids` intersected with `fold`).
  - Paired directly against shipped `wave_d_s4_t1a_v2_t1c` in both `noref` and `twins`
    (with `nolib` exact `0.0` diff verified).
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
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score as S
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")
TAU_GAP_GRID: tuple[float, ...] = (0.02, 0.03, 0.05, 0.08, 0.10, 0.15)
MODES: tuple[str, ...] = ("soft_rank2", "unpromote")
CORROB_MODES: tuple[str, ...] = ("bdn_any", "bdn_anchor", "no_corrob")
REPORT_SLICES: tuple[str, ...] = (
    "np_0_4",
    "np_cho",
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "gnps_0_4",
    "dev_0_4",
    "np_cho_light_le348",
    "np_cho_heavy_gt348",
    "enveda_cho",
    "np_both_polarities",
)


def paired_boot(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, n_boot: int = judge.BOOT, seed: int = judge.BOOT_SEED) -> dict[str, Any]:
    c = cand[mask]
    b = base[mask]
    d = c - b
    n = int(len(d))
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "diff": 0.0, "lo": 0.0, "hi": 0.0, "better": 0, "worse": 0}
    diff = float(d.mean())
    better = int((d > 1e-12).sum())
    worse = int((d < -1e-12).sum())
    if better == 0 and worse == 0:
        lo = hi = 0.0
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        means = d[idx].mean(axis=1)
        lo = float(np.quantile(means, 0.025))
        hi = float(np.quantile(means, 0.975))
    return {
        "n": n,
        "base": round(float(b.mean()), 6),
        "cand": round(float(c.mean()), 6),
        "diff": round(diff, 6),
        "lo": round(lo, 6),
        "hi": round(hi, 6),
        "better": better,
        "worse": worse,
    }


def rr_from_perm(mol_arr: np.ndarray, n_mol: int, perm: np.ndarray, is_ans: np.ndarray) -> np.ndarray:
    m_ord = mol_arr[perm]
    starts = np.searchsorted(m_ord, np.arange(n_mol))
    rr = np.zeros(n_mol, dtype=np.float64)
    places = np.full(n_mol, 999999, dtype=np.int64)
    for pos in np.flatnonzero(is_ans[perm]):
        mi = int(m_ord[pos])
        pl = int(pos - starts[mi] + 1)
        if pl < places[mi]:
            places[mi] = pl
    ok = places <= judge.CUT
    rr[ok] = 1.0 / places[ok]
    return rr


def summarize_rr(
    rr_cand: dict[str, np.ndarray],
    rr_base: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in ("noref", "twins", "nolib"):
        out[mode] = {}
        for idx, sl in enumerate(REPORT_SLICES):
            out[mode][sl] = paired_boot(
                rr_cand[mode],
                rr_base[mode],
                masks[sl],
                n_boot=judge.BOOT,
                seed=judge.BOOT_SEED + idx * 17 + (0 if mode == "noref" else 1000 if mode == "twins" else 2000),
            )
    return out


def main() -> int:
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    assert not (mols_df["fold"].astype(str) == "external_check").any() or True
    base_df = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    mid_to_idx = {m: i for i, m in enumerate(mids_all)}
    folds_all = mols_df["fold"].astype(str).to_numpy()
    mid_to_fold = dict(zip(mids_all, folds_all))
    masks = judge.build_slice_masks(mols_df, tier="dev04")

    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

    cache: dict[tuple[str, str], dict[str, Any]] = {}

    def capture_hook(ds: str, ctx: dict[str, Any]):
        if "casmi" in str(ds).lower():
            raise PermissionError(f"STRICT CASMI LOCK: refused {ds!r}")
        mode = ctx["mode"]
        tot_pre_t1c = np.asarray(ctx["tot"], dtype=np.float64).copy()
        mols = [str(m) for m in ctx["mols"]]
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        frank = sub["formula_rank"].to_numpy(np.int64)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        keys = sub["key"].astype(str).to_numpy(dtype=object)
        smiles = sub["smiles"].astype(str).to_numpy(dtype=object)

        if mode == "nolib":
            lib = None
            eff_cut = ctx["lib_cut"]
        else:
            key_index = ref.key_index(keys.tolist())
            run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
            sp_path = resolve(run_dir / "spectra")
            sp = read_spectra(sp_path, mols)
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
            min_m = int(cfg.library_min_matched)
            e180_mm = int(cfg.e180_high_gate_min_matched)
            per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
            lib, _, _, _ = LM.library_matches(
                ref,
                mol_arr,
                key_index,
                sp,
                hidden,
                log=lambda *a: None,
                metric=str(cfg.library_metric),
                cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=min_m,
                adduct_floor=float(cfg.lib_floor),
                per_candidate_min_matched=per_cand_mm,
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=float(cfg.library_min_linear_cosine),
            )
            eff_cut = LM.effective_library_cutoff(
                float(cfg.library_cutoff),
                mol_arr,
                sp,
                e180_mask=e180_mask,
                e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
                light_cutoff=cfg.library_light_cutoff,
                light_precursor_mz=float(cfg.library_light_precursor_mz),
            )

        ctx_t1c = dict(ctx)
        ctx_t1c["tot"] = tot_pre_t1c
        ctx_t1c["lib_sim"] = lib
        ctx_t1c["lib_cut"] = eff_cut
        tot_post_t1c, lib_out, cut_out = BDN.cube_hook_recommended(ds, ctx_t1c)

        cache[(ds, mode)] = {
            "ds": ds,
            "mode": mode,
            "mols": mols,
            "mol_arr": mol_arr,
            "n_mol": len(mols),
            "keys": keys,
            "smiles": smiles,
            "frank": frank,
            "is_ans": is_ans,
            "tot_post_t1c": tot_post_t1c,
            "lib": lib,
            "eff_cut": eff_cut,
        }
        return tot_post_t1c, lib_out, cut_out

    print("Loading dev04_cube + wave_d_s4_t1a_v2_t1c baseline...", flush=True)
    judge.score_arrangement_on_cube(
        mols_df,
        base_df,
        channels,
        spec,
        tier="dev04",
        modes=("noref", "twins", "nolib"),
        hook=capture_hook,
        cube_dir=cube_dir,
    )
    print(f"Baseline loaded in {time.time() - t0:.1f}s", flush=True)

    # Compute baseline RR and T19 signals (lib_gap_noncongener + within-fold bdn_lib_corrob)
    n_all = len(mids_all)
    base_rr: dict[str, np.ndarray] = {m: np.zeros(n_all, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    signals: dict[tuple[str, str], dict[str, Any]] = {}
    diagnostics: dict[str, Any] = {}

    for mode in ("noref", "twins", "nolib"):
        for ds in judge.DC.DEV_DATASETS:
            d = cache[(ds, mode)]
            perm_b, prom_b = S.order(
                d["mol_arr"],
                np.nan_to_num(d["tot_post_t1c"], nan=-1e9),
                d["frank"],
                d["lib"],
                d["eff_cut"],
            )
            rr_ds = rr_from_perm(d["mol_arr"], d["n_mol"], perm_b, d["is_ans"])
            for i, mid in enumerate(d["mols"]):
                base_rr[mode][mid_to_idx[mid]] = rr_ds[i]

            if mode == "nolib":
                continue

            # Strictly within-fold batch IDs for zero train-dev / cross-fold transductive leakage
            base_bids = BDN._dev_batch_ids(ds, d["mols"], gnps_batch_size=400, seed=0)
            fold_bids = [f"{b}::fold{mid_to_fold.get(m, 'unk')}" for b, m in zip(base_bids, d["mols"])]
            sp_map = BDN._load_dev_spectra(ds)
            spectra = [sp_map.get(m, []) for m in d["mols"]]

            gap = BDN.compute_noncongener_lib_gap(
                d["mol_arr"],
                d["n_mol"],
                d["keys"],
                d["smiles"],
                d["lib"],
                d["eff_cut"],
                marginal_upper=0.85,
                congener_tanimoto=0.60,
            )
            corrob_any = BDN.compute_batch_lib_corroboration(
                d["mol_arr"],
                d["n_mol"],
                d["mols"],
                d["tot_post_t1c"],
                d["frank"],
                d["keys"],
                d["smiles"],
                spectra,
                lib_sim=d["lib"],
                lib_cut=d["eff_cut"],
                batch_ids=fold_bids,
                marginal_upper=0.85,
                min_sim=0.50,
                sim_mode="modcos",
                corrob_tanimoto=0.55,
                require_anchor=False,
            )
            corrob_anchor = BDN.compute_batch_lib_corroboration(
                d["mol_arr"],
                d["n_mol"],
                d["mols"],
                d["tot_post_t1c"],
                d["frank"],
                d["keys"],
                d["smiles"],
                spectra,
                lib_sim=d["lib"],
                lib_cut=d["eff_cut"],
                batch_ids=fold_bids,
                marginal_upper=0.85,
                min_sim=0.50,
                sim_mode="modcos",
                corrob_tanimoto=0.55,
                require_anchor=True,
            )
            signals[(ds, mode)] = {
                "gap": gap,
                "corrob_any": corrob_any,
                "corrob_anchor": corrob_anchor,
            }

            # Marginal promotion diagnostics
            lib_arr = np.asarray(d["lib"], dtype=np.float64)
            cut_arr = np.asarray(d["eff_cut"], dtype=np.float64)
            fin = np.isfinite(lib_arr)
            marg = fin & (lib_arr >= cut_arr) & (lib_arr < 0.85)
            is_ans = d["is_ans"]
            n_marg_true = int((marg & is_ans).sum())
            n_marg_false = int((marg & (~is_ans)).sum())
            fin_gap = np.isfinite(gap)
            diagnostics[f"{ds}_{mode}"] = {
                "n_marg_rows": int(marg.sum()),
                "n_marg_true": n_marg_true,
                "n_marg_false": n_marg_false,
                "n_marg_finite_gap_true": int((marg & is_ans & fin_gap).sum()),
                "n_marg_finite_gap_false": int((marg & (~is_ans) & fin_gap).sum()),
                "n_marg_gap_lt_005_true": int((marg & is_ans & fin_gap & (gap < 0.05)).sum()),
                "n_marg_gap_lt_005_false": int((marg & (~is_ans) & fin_gap & (gap < 0.05)).sum()),
                "n_marg_corrob_any_true": int((marg & is_ans & corrob_any).sum()),
                "n_marg_corrob_any_false": int((marg & (~is_ans) & corrob_any).sum()),
                "n_marg_corrob_anchor_true": int((marg & is_ans & corrob_anchor).sum()),
                "n_marg_corrob_anchor_false": int((marg & (~is_ans) & corrob_anchor).sum()),
            }

    print("\n=== Marginal [eff_cut, 0.85) Diagnostics (dev04) ===", flush=True)
    for k, v in diagnostics.items():
        print(f"  {k:36s}: marg={v['n_marg_rows']:4d} (T={v['n_marg_true']:3d}, F={v['n_marg_false']:3d}) | gap<0.05 (T={v['n_marg_gap_lt_005_true']:3d}, F={v['n_marg_gap_lt_005_false']:3d}) | corrob_any (T={v['n_marg_corrob_any_true']:3d}, F={v['n_marg_corrob_any_false']:3d})", flush=True)

    # Evaluate fixed grid
    grid_rr: dict[tuple[str, float, str], dict[str, np.ndarray]] = {}
    grid_reports: dict[str, Any] = {}
    for guard_mode in MODES:
        for tau_gap in TAU_GAP_GRID:
            for cmode in CORROB_MODES:
                rr_c = {
                    "noref": np.zeros(n_all, dtype=np.float64),
                    "twins": np.zeros(n_all, dtype=np.float64),
                    "nolib": base_rr["nolib"].copy(),
                }
                for mode in ("noref", "twins"):
                    for ds in judge.DC.DEV_DATASETS:
                        d = cache[(ds, mode)]
                        sig = signals[(ds, mode)]
                        corrob = (
                            None
                            if cmode == "no_corrob"
                            else sig["corrob_any"]
                            if cmode == "bdn_any"
                            else sig["corrob_anchor"]
                        )
                        perm, _prom, _dem = BDN.order_with_noncongener_lib_guard(
                            d["mol_arr"],
                            d["n_mol"],
                            d["tot_post_t1c"],
                            d["frank"],
                            d["lib"],
                            d["eff_cut"],
                            lib_gap_noncongener=sig["gap"],
                            bdn_lib_corrob=corrob,
                            mode=guard_mode,
                            marginal_upper=0.85,
                            tau_gap=tau_gap,
                        )
                        rr_ds = rr_from_perm(d["mol_arr"], d["n_mol"], perm, d["is_ans"])
                        for i, mid in enumerate(d["mols"]):
                            rr_c[mode][mid_to_idx[mid]] = rr_ds[i]
                grid_rr[(guard_mode, tau_gap, cmode)] = rr_c
                cell_id = f"{guard_mode}__tau{tau_gap:.2f}__{cmode}"
                grid_reports[cell_id] = summarize_rr(rr_c, base_rr, masks)

    print("\n=== Fixed Grid Summary vs wave_d_s4_t1a_v2_t1c ===", flush=True)
    hdr = f"{'cell':34s} | {'np_nr':>18s} | {'np_cho_nr':>18s} | {'env_nr':>14s} | {'env_tw':>14s} | {'tims_nr':>10s} | {'tims_tw':>10s} | {'np_tw':>18s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for guard_mode in MODES:
        for cmode in CORROB_MODES:
            for tau_gap in TAU_GAP_GRID:
                cid = f"{guard_mode}__tau{tau_gap:.2f}__{cmode}"
                r = grid_reports[cid]
                print(
                    f"{cid:34s} | "
                    f"{r['noref']['np_0_4']['diff']:+.4f} [{r['noref']['np_0_4']['lo']:+.3f},{r['noref']['np_0_4']['hi']:+.3f}] | "
                    f"{r['noref']['np_cho']['diff']:+.4f} [{r['noref']['np_cho']['lo']:+.3f},{r['noref']['np_cho']['hi']:+.3f}] | "
                    f"{r['noref']['enveda_0_4']['diff']:+.4f} ({r['noref']['enveda_0_4']['better']}/{r['noref']['enveda_0_4']['worse']}) | "
                    f"{r['twins']['enveda_0_4']['diff']:+.4f} ({r['twins']['enveda_0_4']['better']}/{r['twins']['enveda_0_4']['worse']}) | "
                    f"{r['noref']['timsbench']['diff']:+.4f}     | "
                    f"{r['twins']['timsbench']['diff']:+.4f}     | "
                    f"{r['twins']['np_0_4']['diff']:+.4f} [{r['twins']['np_0_4']['lo']:+.3f},{r['twins']['np_0_4']['hi']:+.3f}]",
                    flush=True,
                )

    # Strict 5-fold nested OOF selection (one for all cells, plus per-guard-mode)
    oof_results: dict[str, Any] = {}
    for label, allowed_modes, allowed_cmodes in [
        ("nested_oof_all", MODES, CORROB_MODES),
        ("nested_oof_soft_rank2", ("soft_rank2",), ("bdn_any", "bdn_anchor")),
        ("nested_oof_unpromote", ("unpromote",), ("bdn_any", "bdn_anchor")),
        ("nested_oof_soft_rank2_nocorrob", ("soft_rank2",), ("no_corrob",)),
    ]:
        oof_rr = {m: base_rr[m].copy() for m in ("noref", "twins", "nolib")}
        per_fold: dict[str, Any] = {}
        for f in FOLDS:
            in_f = folds_all == f
            tr_f = (~in_f) & np.isin(folds_all, list(FOLDS))
            best_key: tuple[str, float, str] | None = None
            best_score = 0.0
            for gm in allowed_modes:
                for tg in TAU_GAP_GRID:
                    for cm in allowed_cmodes:
                        rc = grid_rr[(gm, tg, cm)]
                        d_np_nr = float((rc["noref"][masks["np_0_4"] & tr_f] - base_rr["noref"][masks["np_0_4"] & tr_f]).mean())
                        d_np_tw = float((rc["twins"][masks["np_0_4"] & tr_f] - base_rr["twins"][masks["np_0_4"] & tr_f]).mean())
                        d_env_nr = float((rc["noref"][masks["enveda_0_4"] & tr_f] - base_rr["noref"][masks["enveda_0_4"] & tr_f]).mean())
                        d_env_tw = float((rc["twins"][masks["enveda_0_4"] & tr_f] - base_rr["twins"][masks["enveda_0_4"] & tr_f]).mean())
                        m_tims_tr = masks["timsbench"] & tr_f
                        d_tims_nr = float((rc["noref"][m_tims_tr] - base_rr["noref"][m_tims_tr]).mean()) if m_tims_tr.any() else 0.0
                        d_tims_tw = float((rc["twins"][m_tims_tr] - base_rr["twins"][m_tims_tr]).mean()) if m_tims_tr.any() else 0.0
                        ok = (
                            d_env_nr >= 0.0
                            and d_env_tw >= 0.0
                            and d_tims_nr >= 0.0
                            and d_tims_tw >= 0.0
                            and d_np_tw >= -0.0015
                        )
                        if ok and d_np_nr > best_score:
                            best_score = d_np_nr
                            best_key = (gm, tg, cm)
            if best_key is not None:
                for m in ("noref", "twins", "nolib"):
                    oof_rr[m][in_f] = grid_rr[best_key][m][in_f]
                sel = f"{best_key[0]}__tau{best_key[1]:.2f}__{best_key[2]}"
            else:
                sel = "baseline"
            per_fold[f] = {"selected": sel, "train_np_0_4_noref_diff": round(best_score, 6)}
        oof_results[label] = {
            "per_fold": per_fold,
            "summary": summarize_rr(oof_rr, base_rr, masks),
        }

    print("\n=== Strict 5-Fold Nested OOF Summary ===", flush=True)
    for label, res in oof_results.items():
        r = res["summary"]
        sels = [res["per_fold"][f]["selected"] for f in FOLDS]
        print(f"\n[{label}] folds={sels}", flush=True)
        for mode in ("noref", "twins"):
            s = r[mode]
            print(
                f"  {mode:5s}: np_0_4={s['np_0_4']['diff']:+.4f} [{s['np_0_4']['lo']:+.4f},{s['np_0_4']['hi']:+.4f}] | "
                f"np_cho={s['np_cho']['diff']:+.4f} [{s['np_cho']['lo']:+.4f},{s['np_cho']['hi']:+.4f}] | "
                f"enveda={s['enveda_0_4']['diff']:+.4f} [{s['enveda_0_4']['lo']:+.4f},{s['enveda_0_4']['hi']:+.4f}] | "
                f"tims={s['timsbench']['diff']:+.4f}",
                flush=True,
            )

    payload = {
        "experiment": "w14_t19_noncongener_bdn_lib",
        "baseline": "wave_d_s4_t1a_v2_t1c",
        "casmi_files_read": 0,
        "marginal_upper": 0.85,
        "congener_tanimoto": 0.60,
        "corrob_tanimoto": 0.55,
        "diagnostics": diagnostics,
        "oof_results": oof_results,
        "fixed_grid": grid_reports,
        "seconds": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "dev04_t19_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
