"""W13-A1 Experiment Runner: Zero-Prior Pure-Neural Library Veto & Soft Rank-2 Demotion.

Evaluates:
  1. Diagnostic breakdown of marginal [eff_cut, 0.85) promotions vs pure-neural rank & z-gap.
  2. Strict 5-fold nested OOF & fixed-grid sweeps for:
     - Soft Rank-2 Demotion (rank R in {8, 10, 15, 20, 25}; z-gap M in {1.5, 2.0, 2.5, 3.0})
     - Hard Veto (rank R in {8, 10, 15, 20, 25}; z-gap M in {1.5, 2.0, 2.5, 3.0})
     - Mandatory Shuffled-Neural Control (within-molecule shortlist permutation at matched veto/demotion rate)
  3. Across all 4 stacks:
     - `wave_d_s4_t1a` (dev04_cube)
     - `wave_d_s4_t1a_v2`
     - `wave_d_s4_t1a_v2_t1c`
     - `wave_d_s4_t1a_v2_t1c_metasci` (+ W9-G `metasci_clean.parquet`)
  4. 10,000-rep paired bootstrap 95% CIs across all required slices in `noref`, `twins`, `nolib`.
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
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1_w9d_analogue_prior.common import format_diff, paired_diff
from pipeline.results.track1a_w13_neural_veto.common import (
    compute_pure_neural_scores,
    order_with_neural_guard,
    rr_from_perm,
)

OUT_DIR = Path(__file__).resolve().parent
METASCI_PARQUET = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")

RANK_GRID: tuple[int, ...] = (8, 10, 15, 20, 25)
ZGAP_GRID: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)

ALL_REPORT_SLICES: tuple[str, ...] = (
    "np_0_4",
    "enveda_0_4",
    "enveda_light_le348",
    "timsbench",
    "np_cho",
    "np_chno",
    "np_both_polarities",
    "dev_pubchem_only",
    "gnps_0_4",
    "gnps_pubchem_only",
    "dev_0_4",
)


def summarize_full(
    rr_new: dict[str, np.ndarray],
    rr_base: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    has_ref_mask: np.ndarray,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> dict[str, Any]:
    all_masks = dict(masks)
    all_masks["gnps_pubchem_only"] = masks["gnps_0_4"] & masks["dev_pubchem_only"]
    all_masks["np_0_4_has_ref"] = masks["np_0_4"] & has_ref_mask
    all_masks["dev_0_4_has_ref"] = masks["dev_0_4"] & has_ref_mask
    out: dict[str, Any] = {}
    for mode in modes:
        if mode not in rr_new or mode not in rr_base:
            continue
        sl_list = list(ALL_REPORT_SLICES)
        if mode == "twins":
            sl_list.extend(["np_0_4_has_ref", "dev_0_4_has_ref"])
        out[mode] = {sl: paired_diff(rr_new[mode], rr_base[mode], all_masks[sl]) for sl in sl_list}
    return out


class W13A1Harness:
    """Loads `dev04_cube` once, precomputes strictly zero-prior pure-neural scores per dataset,
    and builds exact library & total-score caches for all 4 stacks."""

    def __init__(self) -> None:
        t0 = time.time()
        self.cube_dir = INPUTS / "dev04_cube"
        self.mols_df = pq.read_table(self.cube_dir / "molecules.parquet").to_pandas()
        self.base = pq.read_table(self.cube_dir / "base_candidates.parquet").to_pandas()
        self.mids_all = self.mols_df["molecule_id"].astype(str).tolist()
        self.mid_to_idx = {m: i for i, m in enumerate(self.mids_all)}
        self.masks = judge.build_slice_masks(self.mols_df, tier="dev04")
        self.masks["gnps_pubchem_only"] = self.masks["gnps_0_4"] & self.masks["dev_pubchem_only"]
        self.folds = self.mols_df["fold"].astype(str).to_numpy()

        self.spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=self.cube_dir)
        needed = judge.needed_channels_for_spec(self.spec)
        self.channels = {c: pq.read_table(self.cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

        # Precompute strictly zero-prior 4-channel pure-neural scores once per dataset
        self.neural: dict[str, dict[str, Any]] = {}
        for ds in judge.DC.DEV_DATASETS:
            self.neural[ds] = compute_pure_neural_scores(
                self.base, self.mols_df, self.channels, self.spec, ds, cube_dir=self.cube_dir
            )

        # Capture `wave_d_s4_t1a` baseline tot/lib/cut from judge.score_arrangement_on_cube
        self.stacks: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
            "wave_d_s4_t1a": {},
            "wave_d_s4_t1a_v2": {},
            "wave_d_s4_t1a_v2_t1c": {},
            "wave_d_s4_t1a_v2_t1c_metasci": {},
        }
        self.has_ref_mids: dict[str, set[str]] = {k: set() for k in self.stacks}

        cfg_v2 = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
        ref_base = Reference(INPUTS / "isomer_rank" / "reference")
        ref_meta = ref_base.with_extra_parquet(METASCI_PARQUET)

        def capture_t1a_hook(ds: str, ctx: dict[str, Any]):
            mode = ctx["mode"]
            mols = list(ctx["mols"])
            mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
            sub = ctx["candidates"]
            tot_pre = np.asarray(ctx["tot"], dtype=np.float64).copy()
            frank = sub["formula_rank"].to_numpy(np.int64)
            is_ans = sub["is_answer"].to_numpy(dtype=bool)
            e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
            lib_t1a = None if ctx["lib_sim"] is None else np.asarray(ctx["lib_sim"], dtype=np.float64).copy()
            cut_t1a = ctx["lib_cut"].copy() if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"]

            self.stacks["wave_d_s4_t1a"][(ds, mode)] = {
                "mols": mols,
                "mol_arr": mol_arr,
                "n_mol": len(mols),
                "tot": tot_pre,
                "frank": frank,
                "is_ans": is_ans,
                "lib": lib_t1a,
                "cut": cut_t1a,
            }
            if mode == "twins" and lib_t1a is not None:
                for ci in np.flatnonzero(is_ans & np.isfinite(lib_t1a)):
                    self.has_ref_mids["wave_d_s4_t1a"].add(mols[mol_arr[ci]])

            if mode == "nolib":
                for sname in ("wave_d_s4_t1a_v2", "wave_d_s4_t1a_v2_t1c", "wave_d_s4_t1a_v2_t1c_metasci"):
                    tot_s = tot_pre
                    if "t1c" in sname:
                        ctx_c = dict(ctx)
                        ctx_c["tot"] = tot_pre
                        ctx_c["lib_sim"] = None
                        ctx_c["lib_cut"] = cut_t1a
                        tot_s, _, _ = BDN.cube_hook_recommended(ds, ctx_c)
                    self.stacks[sname][(ds, mode)] = {
                        "mols": mols,
                        "mol_arr": mol_arr,
                        "n_mol": len(mols),
                        "tot": tot_s,
                        "frank": frank,
                        "is_ans": is_ans,
                        "lib": None,
                        "cut": cut_t1a,
                    }
                return tot_pre, lib_t1a, cut_t1a

            keys = sub["key"].astype(str).tolist()
            run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
            sp_path = resolve(run_dir / "spectra")
            sp = read_spectra(sp_path, mols)
            min_m = int(cfg_v2.library_min_matched)
            e180_mm = int(cfg_v2.e180_high_gate_min_matched)
            per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
            eff_cut = LM.effective_library_cutoff(
                float(cfg_v2.library_cutoff), mol_arr, sp,
                e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg_v2.e180_high_gate_cutoff),
                light_cutoff=cfg_v2.library_light_cutoff, light_precursor_mz=float(cfg_v2.library_light_precursor_mz),
            )

            for ref_obj, with_meta in ((ref_base, False), (ref_meta, True)):
                key_index = ref_obj.key_index(keys)
                hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref_obj)
                lib_v2, _, _, _ = LM.library_matches(
                    ref_obj, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                    metric=str(cfg_v2.library_metric), cross_adduct=bool(cfg_v2.library_cross_adduct),
                    below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                    adduct_floor=float(cfg_v2.lib_floor), per_candidate_min_matched=per_cand_mm,
                    polarity_blend=float(cfg_v2.library_polarity_blend),
                    min_linear_cosine=float(cfg_v2.library_min_linear_cosine),
                )
                if mode == "twins":
                    lib_mm1, _, _, _ = LM.library_matches(
                        ref_obj, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                        metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                        min_matched_peaks=1, polarity_blend=1.0,
                    )
                    for ci in np.flatnonzero(is_ans & np.isfinite(lib_mm1)):
                        if not with_meta:
                            self.has_ref_mids["wave_d_s4_t1a_v2"].add(mols[mol_arr[ci]])
                            self.has_ref_mids["wave_d_s4_t1a_v2_t1c"].add(mols[mol_arr[ci]])
                        else:
                            self.has_ref_mids["wave_d_s4_t1a_v2_t1c_metasci"].add(mols[mol_arr[ci]])

                ctx_c = dict(ctx)
                ctx_c["tot"] = tot_pre
                ctx_c["lib_sim"] = lib_v2
                ctx_c["lib_cut"] = eff_cut
                tot_post_t1c, _, _ = BDN.cube_hook_recommended(ds, ctx_c)

                if not with_meta:
                    self.stacks["wave_d_s4_t1a_v2"][(ds, mode)] = {
                        "mols": mols, "mol_arr": mol_arr, "n_mol": len(mols),
                        "tot": tot_pre, "frank": frank, "is_ans": is_ans,
                        "lib": lib_v2, "cut": eff_cut,
                    }
                    self.stacks["wave_d_s4_t1a_v2_t1c"][(ds, mode)] = {
                        "mols": mols, "mol_arr": mol_arr, "n_mol": len(mols),
                        "tot": tot_post_t1c, "frank": frank, "is_ans": is_ans,
                        "lib": lib_v2, "cut": eff_cut,
                    }
                else:
                    self.stacks["wave_d_s4_t1a_v2_t1c_metasci"][(ds, mode)] = {
                        "mols": mols, "mol_arr": mol_arr, "n_mol": len(mols),
                        "tot": tot_post_t1c, "frank": frank, "is_ans": is_ans,
                        "lib": lib_v2, "cut": eff_cut,
                    }

            return tot_pre, lib_t1a, cut_t1a

        judge.score_arrangement_on_cube(
            self.mols_df, self.base, self.channels, self.spec, tier="dev04",
            modes=("noref", "twins", "nolib"), hook=capture_t1a_hook, cube_dir=self.cube_dir,
        )
        self.has_ref_masks = {
            s: np.array([m in self.has_ref_mids[s] for m in self.mids_all], dtype=bool)
            for s in self.stacks
        }
        self.base_rrs = {s: self.eval_config(s, mode="off") for s in self.stacks}
        print(f"W13A1Harness initialized all 4 stacks in {time.time() - t0:.1f}s", flush=True)

    def eval_config(
        self,
        stack_name: str,
        *,
        mode: str = "off",
        marginal_upper: float = 0.85,
        rank_threshold: int | None = None,
        zgap_threshold: float | None = None,
        only_if_in_shortlist: bool = True,
        shuffle_seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        n_all = len(self.mids_all)
        rr_out: dict[str, np.ndarray] = {}
        stack = self.stacks[stack_name]
        for lib_mode in ("noref", "twins", "nolib"):
            rr_m = np.zeros(n_all, dtype=np.float64)
            for ds in judge.DC.DEV_DATASETS:
                d = stack[(ds, lib_mode)]
                neu = self.neural[ds]
                pr = neu["pure_rank"]
                pz = neu["pure_zgap"]
                if shuffle_seed is not None and mode != "off" and lib_mode != "nolib":
                    # Permute pure_rank and pure_zgap strictly within each molecule's shortlist
                    rng = np.random.default_rng(shuffle_seed + hash((ds, lib_mode)) % (2**31))
                    pr = pr.copy()
                    pz = pz.copy()
                    in_s = neu["in_short"]
                    s_idx = np.flatnonzero(in_s)
                    s_mol = d["mol_arr"][s_idx]
                    ord_m = np.argsort(s_mol, kind="stable")
                    s_idx_sorted = s_idx[ord_m]
                    s_mol_sorted = s_mol[ord_m]
                    starts = np.searchsorted(s_mol_sorted, np.arange(d["n_mol"]))
                    ends = np.r_[starts[1:], len(s_mol_sorted)]
                    for mi in range(d["n_mol"]):
                        a, b = int(starts[mi]), int(ends[mi])
                        if b - a > 1:
                            rows_m = s_idx_sorted[a:b]
                            p = rng.permutation(b - a)
                            pr[rows_m] = pr[rows_m[p]]
                            pz[rows_m] = pz[rows_m[p]]
                perm, _, _ = order_with_neural_guard(
                    d["mol_arr"], d["n_mol"], d["tot"], d["frank"], d["lib"], d["cut"],
                    pure_rank=pr, pure_zgap=pz,
                    mode=("off" if lib_mode == "nolib" else mode),
                    marginal_upper=marginal_upper,
                    rank_threshold=rank_threshold,
                    zgap_threshold=zgap_threshold,
                    only_if_in_shortlist=only_if_in_shortlist,
                )
                rr_ds, _ = rr_from_perm(d["mol_arr"], d["n_mol"], perm, d["is_ans"])
                for i, mid in enumerate(d["mols"]):
                    rr_m[self.mid_to_idx[mid]] = rr_ds[i]
            rr_out[lib_mode] = rr_m
        return rr_out

    def run_diagnostic(self, stack_name: str = "wave_d_s4_t1a_v2_t1c_metasci") -> dict[str, Any]:
        """Characterize marginal [eff_cut, 0.85) promotions vs pure-neural rank & z-gap."""
        stack = self.stacks[stack_name]
        diag: dict[str, Any] = {"stack": stack_name, "by_dataset": {}}
        for ds in judge.DC.DEV_DATASETS:
            neu = self.neural[ds]
            ds_d: dict[str, Any] = {}
            for lib_mode in ("noref", "twins"):
                d = stack[(ds, lib_mode)]
                lib = d["lib"]
                cut = d["cut"]
                base_prom = np.nan_to_num(lib, nan=-np.inf) >= cut
                marg = base_prom & (lib < 0.85)
                in_s = neu["in_short"]
                pr = neu["pure_rank"]
                pz = neu["pure_zgap"]
                is_ans = d["is_ans"]
                if lib_mode == "noref":
                    # All noref promotions are false (answer is hidden)
                    n_prom = int(base_prom.sum())
                    n_marg = int(marg.sum())
                    n_marg_in_s = int((marg & in_s).sum())
                    n_marg_out_s = int((marg & (~in_s)).sum())
                    ranks_in = pr[marg & in_s]
                    z_in = pz[marg & in_s]
                    ds_d["noref_false_promos"] = {
                        "total_prom": n_prom,
                        "marginal_prom": n_marg,
                        "marginal_in_shortlist": n_marg_in_s,
                        "marginal_out_shortlist": n_marg_out_s,
                        "gt_rank10_in_s": int((ranks_in > 10).sum()),
                        "gt_rank15_in_s": int((ranks_in > 15).sum()),
                        "gt_rank20_in_s": int((ranks_in > 20).sum()),
                        "lt_zgap_2.0_in_s": int((z_in < -2.0).sum()),
                        "median_rank_in_s": float(np.median(ranks_in)) if len(ranks_in) else None,
                    }
                else:
                    # Twins: separate true answer promotions vs wrong promotions
                    true_m = marg & is_ans
                    false_m = marg & (~is_ans)
                    ds_d["twins_true_marginal"] = {
                        "total_true_prom": int((base_prom & is_ans).sum()),
                        "marginal_true_prom": int(true_m.sum()),
                        "marginal_in_shortlist": int((true_m & in_s).sum()),
                        "marginal_out_shortlist": int((true_m & (~in_s)).sum()),
                        "gt_rank10_in_s": int((pr[true_m & in_s] > 10).sum()),
                        "gt_rank15_in_s": int((pr[true_m & in_s] > 15).sum()),
                        "gt_rank20_in_s": int((pr[true_m & in_s] > 20).sum()),
                        "lt_zgap_2.0_in_s": int((pz[true_m & in_s] < -2.0).sum()),
                        "median_rank_in_s": float(np.median(pr[true_m & in_s])) if (true_m & in_s).any() else None,
                    }
                    ds_d["twins_false_marginal"] = {
                        "marginal_false_prom": int(false_m.sum()),
                        "marginal_in_shortlist": int((false_m & in_s).sum()),
                        "marginal_out_shortlist": int((false_m & (~in_s)).sum()),
                        "gt_rank10_in_s": int((pr[false_m & in_s] > 10).sum()),
                        "gt_rank15_in_s": int((pr[false_m & in_s] > 15).sum()),
                        "gt_rank20_in_s": int((pr[false_m & in_s] > 20).sum()),
                    }
            diag["by_dataset"][ds] = ds_d
        return diag

    def run_stack_experiment(
        self,
        stack_name: str,
        *,
        only_if_in_shortlist: bool = True,
    ) -> dict[str, Any]:
        """Run full fixed-grid + strict 5-fold nested OOF + shuffled-neural control on `stack_name`."""
        base_rr = self.base_rrs[stack_name]
        has_ref = self.has_ref_masks[stack_name]
        folds = self.folds
        m_np = self.masks["np_0_4"]
        m_np_hrt = m_np & has_ref
        m_env = self.masks["enveda_0_4"]
        m_gnps_po = self.masks["gnps_pubchem_only"]

        # Define candidate grid for each family
        families: dict[str, list[dict[str, Any]]] = {
            "soft_rank2_rank": [
                {"name": f"sr2_R{r}", "mode": "soft_rank2", "rank_threshold": r, "zgap_threshold": None}
                for r in RANK_GRID
            ],
            "soft_rank2_zgap": [
                {"name": f"sr2_Z{z:.1f}", "mode": "soft_rank2", "rank_threshold": None, "zgap_threshold": z}
                for z in ZGAP_GRID
            ],
            "hard_veto_rank": [
                {"name": f"hv_R{r}", "mode": "hard_veto", "rank_threshold": r, "zgap_threshold": None}
                for r in RANK_GRID
            ],
            "hard_veto_zgap": [
                {"name": f"hv_Z{z:.1f}", "mode": "hard_veto", "rank_threshold": None, "zgap_threshold": z}
                for z in ZGAP_GRID
            ],
        }
        families["soft_rank2_all"] = families["soft_rank2_rank"] + families["soft_rank2_zgap"]
        families["hard_veto_all"] = families["hard_veto_rank"] + families["hard_veto_zgap"]

        # Evaluate all unique configs once
        unique_cfgs: dict[str, dict[str, Any]] = {}
        for fam_list in families.values():
            for c in fam_list:
                unique_cfgs[c["name"]] = c

        rr_by_cfg: dict[str, dict[str, np.ndarray]] = {}
        fixed_reports: dict[str, Any] = {}
        for cname, c in unique_cfgs.items():
            rr_c = self.eval_config(
                stack_name,
                mode=c["mode"],
                rank_threshold=c["rank_threshold"],
                zgap_threshold=c["zgap_threshold"],
                only_if_in_shortlist=only_if_in_shortlist,
            )
            assert np.array_equal(rr_c["nolib"], base_rr["nolib"]), f"nolib changed for {cname}!"
            rr_by_cfg[cname] = rr_c
            fixed_reports[cname] = summarize_full(rr_c, base_rr, self.masks, has_ref, modes=("noref", "twins"))

        # Strict 5-fold nested OOF selection for each family (respecting twins safety floors on 4 train folds)
        oof_results: dict[str, Any] = {}
        for fam_name, fam_list in families.items():
            oof_rr = {m: base_rr[m].copy() for m in ("noref", "twins", "nolib")}
            per_fold_sel: dict[str, Any] = {}
            for f in FOLDS:
                in_f = folds == f
                tr_f = (~in_f) & np.isin(folds, list(FOLDS))
                best_name: str | None = None
                best_tr_np_nr = -1e9
                for c in fam_list:
                    cname = c["name"]
                    rr_c = rr_by_cfg[cname]
                    d_np_nr = float((rr_c["noref"][m_np & tr_f] - base_rr["noref"][m_np & tr_f]).mean())
                    d_np_hrt = float((rr_c["twins"][m_np_hrt & tr_f] - base_rr["twins"][m_np_hrt & tr_f]).mean())
                    d_env_tw = float((rr_c["twins"][m_env & tr_f] - base_rr["twins"][m_env & tr_f]).mean())
                    d_gpo_tw = float((rr_c["twins"][m_gnps_po & tr_f] - base_rr["twins"][m_gnps_po & tr_f]).mean())
                    ok = (d_np_hrt >= -0.0015) and (d_env_tw >= -0.0015) and (d_gpo_tw >= -0.0020)
                    if ok and d_np_nr > best_tr_np_nr:
                        best_tr_np_nr = d_np_nr
                        best_name = cname
                if best_name is not None and best_tr_np_nr > 0.0:
                    for m in ("noref", "twins", "nolib"):
                        oof_rr[m][in_f] = rr_by_cfg[best_name][m][in_f]
                    per_fold_sel[f] = best_name
                else:
                    per_fold_sel[f] = "baseline"
            oof_rep = summarize_full(oof_rr, base_rr, self.masks, has_ref, modes=("noref", "twins", "nolib"))
            oof_results[fam_name] = {
                "per_fold_selection": per_fold_sel,
                "report": oof_rep,
            }

        # Mandatory Shuffled-Neural Control on key representative cells (R=10, R=15, Z=2.0 for both soft_rank2 and hard_veto)
        # Plus matched shuffled-OOF for soft_rank2_all and hard_veto_all
        ctrl_reports: dict[str, Any] = {}
        for cname in ("sr2_R10", "sr2_R15", "sr2_Z2.0", "hv_R10", "hv_R15", "hv_Z2.0"):
            c = unique_cfgs[cname]
            rr_shuf = self.eval_config(
                stack_name,
                mode=c["mode"],
                rank_threshold=c["rank_threshold"],
                zgap_threshold=c["zgap_threshold"],
                only_if_in_shortlist=only_if_in_shortlist,
                shuffle_seed=20261204,
            )
            ctrl_reports[f"{cname}_shuffled"] = summarize_full(rr_shuf, base_rr, self.masks, has_ref, modes=("noref", "twins"))

        return {
            "stack": stack_name,
            "only_if_in_shortlist": only_if_in_shortlist,
            "fixed_reports": fixed_reports,
            "oof_results": oof_results,
            "shuffled_controls": ctrl_reports,
        }


def print_stack_summary(res: dict[str, Any]) -> None:
    st = res["stack"]
    print(f"\n{'='*100}\nSTACK: {st} (only_if_in_shortlist={res['only_if_in_shortlist']})\n{'='*100}", flush=True)
    hdr = f"{'cfg':>12s} | {'np_nr':>18s} | {'env_nr':>18s} | {'env_l348':>10s} | {'np_hrt_tw':>18s} | {'env_tw':>18s} | {'gnps_po_tw':>18s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cname, r in res["fixed_reports"].items():
        nr, tw = r["noref"], r["twins"]
        print(
            f"{cname:>12s} | "
            f"{nr['np_0_4']['diff']:+.4f}[{nr['np_0_4']['lo']:+.3f},{nr['np_0_4']['hi']:+.3f}] | "
            f"{nr['enveda_0_4']['diff']:+.4f}[{nr['enveda_0_4']['lo']:+.3f},{nr['enveda_0_4']['hi']:+.3f}] | "
            f"{nr['enveda_light_le348']['diff']:+.4f}     | "
            f"{tw['np_0_4_has_ref']['diff']:+.4f}[{tw['np_0_4_has_ref']['lo']:+.3f},{tw['np_0_4_has_ref']['hi']:+.3f}] | "
            f"{tw['enveda_0_4']['diff']:+.4f}[{tw['enveda_0_4']['lo']:+.3f},{tw['enveda_0_4']['hi']:+.3f}] | "
            f"{tw['gnps_pubchem_only']['diff']:+.4f}[{tw['gnps_pubchem_only']['lo']:+.3f},{tw['gnps_pubchem_only']['hi']:+.3f}]",
            flush=True,
        )
    print("\n--- Strict 5-Fold OOF ---", flush=True)
    for fam, ores in res["oof_results"].items():
        r = ores["report"]
        nr, tw = r["noref"], r["twins"]
        print(
            f"OOF {fam:16s} sel={ores['per_fold_selection']}\n"
            f"  np_nr={format_diff(nr['np_0_4'])} | env_nr={format_diff(nr['enveda_0_4'])} | env_l348={format_diff(nr['enveda_light_le348'])}\n"
            f"  np_hrt_tw={format_diff(tw['np_0_4_has_ref'])} | env_tw={format_diff(tw['enveda_0_4'])} | gnps_po_tw={format_diff(tw['gnps_pubchem_only'])}",
            flush=True,
        )
    print("\n--- Shuffled-Neural Controls (seed=20261204) ---", flush=True)
    for cname, r in res["shuffled_controls"].items():
        nr, tw = r["noref"], r["twins"]
        print(
            f"  {cname:18s}: np_nr={nr['np_0_4']['diff']:+.4f} env_nr={nr['enveda_0_4']['diff']:+.4f} "
            f"np_hrt_tw={tw['np_0_4_has_ref']['diff']:+.4f} env_tw={tw['enveda_0_4']['diff']:+.4f} gnps_po_tw={tw['gnps_pubchem_only']['diff']:+.4f}",
            flush=True,
        )


def main() -> None:
    h = W13A1Harness()
    diag = h.run_diagnostic("wave_d_s4_t1a_v2_t1c_metasci")
    print("\n=== DIAGNOSTIC (wave_d_s4_t1a_v2_t1c_metasci) ===", flush=True)
    print(json.dumps(diag, indent=2), flush=True)

    all_out: dict[str, Any] = {"diagnostic": diag, "stacks": {}}
    for st in ("wave_d_s4_t1a", "wave_d_s4_t1a_v2", "wave_d_s4_t1a_v2_t1c", "wave_d_s4_t1a_v2_t1c_metasci"):
        res = h.run_stack_experiment(st, only_if_in_shortlist=True)
        print_stack_summary(res)
        all_out["stacks"][st] = res

    # Also run ablation only_if_in_shortlist=False on the main stack to document why non-shortlist rows must NOT be penalized
    ablation_out_sl = h.run_stack_experiment("wave_d_s4_t1a_v2_t1c_metasci", only_if_in_shortlist=False)
    print_stack_summary(ablation_out_sl)
    all_out["ablation_include_non_shortlist"] = ablation_out_sl

    out_path = OUT_DIR / "w13a1_oof_results.json"
    out_path.write_text(json.dumps(all_out, indent=1) + "\n")
    print(f"\nSaved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
