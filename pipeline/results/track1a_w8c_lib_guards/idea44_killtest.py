"""Kill-test for Idea #44:
Shared-query-spectrum pairwise comparison & zero-prior `sp_plus_f` near-tie ordering
strictly inside `promoted == True`, evaluated on top of `wave_d_s4_t1a_v2` (and `wave_d_s4_t1a`)
on `dev04` (`twins`, `has_ref_twins`, `noref`).

Zero CASMI reads. Strict 5-fold OOF selection on `dev04`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent


def compute_per_qspec_sims(
    ref: Reference,
    mol_arr: np.ndarray,
    key_index: np.ndarray,
    spectra: dict,
    hidden: np.ndarray | None,
    cfg: CFG.PipelineConfig,
    e180_mask: np.ndarray,
) -> tuple[np.ndarray, dict[int, dict[int, float]], np.ndarray]:
    """Compute t1a_v2 `lib_cos`, effective cutoff, AND per-candidate per-query-spectrum best sims.

    Returns:
      lib_cos: (N,) float64 exact t1a_v2 library similarity
      cand_qsims: dict[cand_idx -> dict[qspec_idx -> best_sim]] ONLY for promoted candidates
      eff_cut: (N,) float64 effective cutoff
    """
    min_m = int(cfg.library_min_matched)
    e180_mm = int(cfg.e180_high_gate_min_matched)
    per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)

    # First run production library_matches for exact t1a_v2 parity
    lib, _, _, _ = LM.library_matches(
        ref,
        mol_arr,
        key_index,
        spectra,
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
        spectra,
        e180_mask=e180_mask,
        e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
        light_cutoff=cfg.library_light_cutoff,
        light_precursor_mz=float(cfg.library_light_precursor_mz),
    )
    promoted = np.nan_to_num(lib, nan=-np.inf) >= eff_cut

    # Now compute per-(cand, qspec) best sim ONLY for promoted candidates (fast!)
    prom_idx = np.flatnonzero(promoted)
    cand_qsims: dict[int, dict[int, float]] = {}
    if len(prom_idx) == 0:
        return lib, cand_qsims, eff_cut

    # Restrict to molecules with >= 2 promoted candidates
    prom_mols = mol_arr[prom_idx]
    n_mol = int(mol_arr.max()) + 1
    prom_cnt = np.bincount(prom_mols, minlength=n_mol)
    multi_prom = prom_idx[prom_cnt[prom_mols] >= 2]
    if len(multi_prom) == 0:
        return lib, cand_qsims, eff_cut

    smol = spectra["mol"]
    n_qspec = len(smol)
    qprec = np.asarray(spectra["precursor_mz"], np.float64)
    order = np.argsort(smol, kind="stable")
    n_mol_s = int(max(int(mol_arr.max()), int(smol.max()) if n_qspec else -1)) + 1
    per = np.bincount(smol, minlength=n_mol_s)
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    k = per[mol_arr[multi_prom]]
    base_cand = np.repeat(multi_prom, k)
    base_spec = order[np.repeat(first[mol_arr[multi_prom]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

    def expand_groups(ic, ispec, ref_acodes):
        start, stop = ref.groups(key_index[ic], ref_acodes)
        has = stop > start
        ic, ispec, start, stop = ic[has], ispec[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
        pi = np.repeat(np.arange(len(ic)), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
        pc_arr, ps_arr = ic[pi], ispec[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(mol_arr[pc_arr] * ref.n + pr, hidden)
            pc_arr, ps_arr, pr = pc_arr[shown], ps_arr[shown], pr[shown]
        return pc_arr, ps_arr, pr

    ec, es, er = expand_groups(base_cand, base_spec, acode[base_spec])
    if bool(cfg.library_cross_adduct) and len(base_spec):
        compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        cc, cs, cr = expand_groups(base_cand, base_spec, compat[base_spec])
    else:
        cc, cs, cr = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)

    sim_e = LM._pair_metric(
        es, er, spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        str(cfg.library_metric), BELOW_PRECURSOR, False, per_cand_mm[ec],
        min_linear_cosine=float(cfg.library_min_linear_cosine),
    )
    sim_c = LM._pair_metric(
        cs, cr, spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        str(cfg.library_metric), BELOW_PRECURSOR, True, per_cand_mm[cc],
        min_linear_cosine=float(cfg.library_min_linear_cosine),
    )
    all_c = np.concatenate([ec, cc]) if len(cr) else ec
    all_s = np.concatenate([es, cs]) if len(cr) else es
    all_sim = np.concatenate([sim_e, sim_c]) if len(cr) else sim_e
    for ci, si, sv in zip(all_c.tolist(), all_s.tolist(), all_sim.tolist()):
        d = cand_qsims.setdefault(ci, {})
        prev = d.get(si)
        if prev is None or sv > prev:
            d[si] = sv
    return lib, cand_qsims, eff_cut


def pairwise_shared_diff(ci: int, cj: int, lib: np.ndarray, cand_qsims: dict[int, dict[int, float]], agg: str = "mean") -> tuple[float, int]:
    """Compare promoted candidates ci and cj on shared query spectra if any, else fallback to lib[ci] - lib[cj]."""
    qi = cand_qsims.get(ci)
    qj = cand_qsims.get(cj)
    if qi and qj:
        shared = [q for q in qi if q in qj]
        if shared:
            if agg == "mean":
                d = float(np.mean([qi[q] - qj[q] for q in shared]))
            elif agg == "max":
                d = float(max(qi[q] for q in shared) - max(qj[q] for q in shared))
            else:
                raise ValueError(agg)
            return d, len(shared)
    return float(lib[ci] - lib[cj]), 0


def order_promoted_group(
    rows: np.ndarray,
    lib: np.ndarray,
    sp_plus_f: np.ndarray,
    tot: np.ndarray,
    frank: np.ndarray,
    cand_qsims: dict[int, dict[int, float]],
    *,
    use_shared: bool = False,
    shared_agg: str = "mean",
    mode: str = "baseline",
    delta: float = 0.0,
    alpha: float = 0.0,
) -> np.ndarray:
    """Return ordered rows strictly inside a molecule's `promoted == True` block."""
    if len(rows) <= 1 or mode == "baseline":
        idx = np.lexsort((rows, frank[rows], -tot[rows], -lib[rows]))
        return rows[idx]

    if mode == "band_spf":
        # Band of width delta from max_lib, ordered by zero-prior sp_plus_f
        max_l = float(np.max(lib[rows]))
        tier = np.floor(np.maximum(0.0, max_l - lib[rows]) / float(delta) + 1e-12)
        idx = np.lexsort((rows, frank[rows], -tot[rows], -sp_plus_f[rows], tier))
        return rows[idx]

    if mode == "linear_spf":
        # Continuous blend strictly inside promoted: lib + alpha * (sp_plus_f - mean(sp_plus_f))
        # (Centering sp_plus_f does not affect ordering, pure lib + alpha * sp_plus_f)
        key_val = lib[rows] + float(alpha) * sp_plus_f[rows]
        idx = np.lexsort((rows, frank[rows], -tot[rows], -key_val))
        return rows[idx]

    if mode == "linear_z_spf":
        # Per-molecule z-scored sp_plus_f inside promoted
        sp = sp_plus_f[rows]
        sd = float(np.std(sp))
        z = (sp - float(np.mean(sp))) / max(sd, 1e-6) if sd > 1e-6 else np.zeros_like(sp)
        key_val = lib[rows] + float(alpha) * z
        idx = np.lexsort((rows, frank[rows], -tot[rows], -key_val))
        return rows[idx]

    if mode == "pairwise":
        # Pairwise Copeland / win-count + tiebreak by (lib + alpha * sp_plus_f)
        k = len(rows)
        wins = np.zeros(k, dtype=np.float64)
        for a in range(k):
            ca = int(rows[a])
            for b in range(a + 1, k):
                cb = int(rows[b])
                if use_shared:
                    d_lib, _ = pairwise_shared_diff(ca, cb, lib, cand_qsims, agg=shared_agg)
                else:
                    d_lib = float(lib[ca] - lib[cb])
                if abs(d_lib) > delta:
                    cmp = d_lib
                else:
                    if alpha == float("inf"):
                        cmp = float(sp_plus_f[ca] - sp_plus_f[cb])
                    else:
                        cmp = d_lib + float(alpha) * float(sp_plus_f[ca] - sp_plus_f[cb])
                if cmp > 1e-12:
                    wins[a] += 1.0
                elif cmp < -1e-12:
                    wins[b] += 1.0
                else:
                    wins[a] += 0.5
                    wins[b] += 0.5
        tie_val = lib[rows] + (0.0 if alpha == float("inf") else float(alpha)) * sp_plus_f[rows]
        idx = np.lexsort((rows, frank[rows], -tot[rows], -tie_val, -wins))
        return rows[idx]

    raise ValueError(f"unknown mode {mode!r}")


def eval_variant_on_cache(cache: dict, mols_df: pd.DataFrame, masks: dict, has_ref_mask: np.ndarray, **order_kw) -> dict:
    """Evaluate an intra-promoted ordering rule across all dev04 datasets and modes (`twins`, `noref`)."""
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    out_rr = {}
    out_pl = {}
    for mode in ("twins", "noref"):
        rr_map = {}
        pl_map = {}
        for ds in DC.DEV_DATASETS:
            d = cache[(ds, mode)]
            mols = d["mols"]
            n_mol = len(mols)
            lib = d["lib"]
            eff_cut = d["eff_cut"]
            tot = d["tot"]
            sp_plus_f = d["sp_plus_f"]
            frank = d["frank"]
            is_ans = d["is_ans"]
            cand_qsims = d["cand_qsims"]
            base_rr = d["base_rr"]
            base_pl = d["base_pl"]
            multi_prom_mols = d["multi_prom_mols"]

            # Only molecules with >= 2 promoted candidates can change!
            rr_arr = base_rr.copy()
            pl_arr = base_pl.copy()
            for mi, prom_rows in multi_prom_mols.items():
                # Only if an answer is inside prom_rows can MRR change!
                if not is_ans[prom_rows].any():
                    continue
                ordered = order_promoted_group(
                    prom_rows, lib, sp_plus_f, tot, frank, cand_qsims, **order_kw
                )
                pl = np.nan
                for k_idx, r in enumerate(ordered[:25]):
                    if is_ans[r]:
                        pl = float(k_idx + 1)
                        break
                pl_arr[mi] = pl
                rr_arr[mi] = 1.0 / pl if (np.isfinite(pl) and pl <= 25.0) else 0.0
            for mi, mid in enumerate(mols):
                rr_map[mid] = float(rr_arr[mi])
                pl_map[mid] = float(pl_arr[mi])
        out_rr[mode] = np.array([rr_map.get(m, 0.0) for m in mids_all], dtype=np.float64)
        out_pl[mode] = np.array([pl_map.get(m, np.nan) for m in mids_all], dtype=np.float64)
    return {"rr": out_rr, "pl": out_pl}


def main():
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    masks = judge.build_slice_masks(mols_df, tier="dev04")
    folds = mols_df["fold"].astype(str).to_numpy()

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    # Capture per-dataset tot, prior, sp_plus_f, lib, eff_cut, cand_qsims via a quick hook pass
    captured: dict[tuple[str, str], dict] = {}
    has_ref_mids: set[str] = set()

    def capture_hook(ds: str, ctx: dict):
        mode = ctx["mode"]
        tot = ctx["tot"]
        if mode == "nolib":
            return tot, None, ctx["lib_cut"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp = read_spectra(resolve(run_dir / "spectra"), mols)
        hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
        lib, cand_qsims, eff_cut = compute_per_qspec_sims(ref, mol_arr, key_index, sp, hidden, cfg, e180_mask)

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        sp_plus_f = tot - prior
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)

        if mode == "twins":
            lib_mm1, _, _, _ = LM.library_matches(
                ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=1, polarity_blend=1.0,
            )
            for ci in np.flatnonzero(is_ans & np.isfinite(lib_mm1)):
                has_ref_mids.add(mols[mol_arr[ci]])

        # Baseline order via score.order
        perm, promoted = rank_score.order(mol_arr, np.nan_to_num(tot, nan=-1e9), frank, lib, eff_cut)
        n_mol = len(mols)
        pm_arr = mol_arr[perm]
        starts_p = np.searchsorted(pm_arr, np.arange(n_mol))
        ends_p = np.r_[starts_p[1:], len(perm)]
        base_pl = np.full(n_mol, np.nan, dtype=np.float64)
        for mi in range(n_mol):
            a_p, b_p = int(starts_p[mi]), int(ends_p[mi])
            for k_idx, r in enumerate(perm[a_p : min(b_p, a_p + 25)]):
                if is_ans[r]:
                    base_pl[mi] = float(k_idx + 1)
                    break
        base_rr = np.where(np.isfinite(base_pl) & (base_pl <= 25.0), 1.0 / np.where(np.isfinite(base_pl), base_pl, 1.0), 0.0)

        prom_rows_by_mol: dict[int, list[int]] = {}
        for r in np.flatnonzero(promoted).tolist():
            prom_rows_by_mol.setdefault(int(mol_arr[r]), []).append(r)
        multi_prom_mols = {mi: np.array(rs, dtype=np.int64) for mi, rs in prom_rows_by_mol.items() if len(rs) >= 2}

        captured[(ds, mode)] = {
            "mols": mols,
            "mol_arr": mol_arr,
            "lib": lib,
            "eff_cut": eff_cut,
            "tot": tot,
            "sp_plus_f": sp_plus_f,
            "frank": frank,
            "is_ans": is_ans,
            "cand_qsims": cand_qsims,
            "base_rr": base_rr,
            "base_pl": base_pl,
            "multi_prom_mols": multi_prom_mols,
        }
        return tot, lib, eff_cut

    print("Running t1a_v2 capture pass on dev04...")
    judge.score_arrangement_on_cube(
        mols_df, base, channels, spec, tier="dev04", modes=("twins", "noref"),
        hook=capture_hook, cube_dir=cube_dir,
    )
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)
    print(f"Capture done in {time.time() - t0:.1f}s. has_ref_twins molecules: {int((masks['dev_0_4'] & has_ref_mask).sum())}")

    # Diagnostics of multi-promoted molecules
    print("\n=== Diagnostic: multi-promoted molecules under t1a_v2 ===")
    diag = {}
    for mode in ("twins", "noref"):
        n_multi = 0
        n_ans_prom = 0
        n_ans_not_r1 = 0
        n_diff_qspec = 0
        n_shared_flips = 0
        for ds in DC.DEV_DATASETS:
            d = captured[(ds, mode)]
            mols = d["mols"]
            m_dev = {m for m in mols if str(mols_df.loc[mols_df["molecule_id"] == m, "fold"].iloc[0]) != "external_check"}
            for mi, prom_rows in d["multi_prom_mols"].items():
                if mols[mi] not in m_dev:
                    continue
                n_multi += 1
                if d["is_ans"][prom_rows].any():
                    n_ans_prom += 1
                    if d["base_pl"][mi] > 1.0:
                        n_ans_not_r1 += 1
                    # Check if promoted candidates have different qspec sets
                    qsets = [frozenset(d["cand_qsims"].get(int(r), {}).keys()) for r in prom_rows]
                    if len(set(qsets)) > 1:
                        n_diff_qspec += 1
                    # Check if top-1 by shared mean differs from top-1 by lib_cos
                    ord_base = order_promoted_group(prom_rows, d["lib"], d["sp_plus_f"], d["tot"], d["frank"], d["cand_qsims"], mode="baseline")
                    ord_sh = order_promoted_group(prom_rows, d["lib"], d["sp_plus_f"], d["tot"], d["frank"], d["cand_qsims"], mode="pairwise", use_shared=True, shared_agg="mean", delta=0.0, alpha=0.0)
                    if ord_base[0] != ord_sh[0]:
                        n_shared_flips += 1
        diag[mode] = {
            "n_multi_prom_dev04": n_multi,
            "n_ans_in_multi_prom": n_ans_prom,
            "n_ans_not_rank1": n_ans_not_r1,
            "n_ans_prom_diff_qspec_sets": n_diff_qspec,
            "n_ans_prom_shared_top1_flips": n_shared_flips,
        }
        print(f"  {mode:6s}: multi_prom={n_multi}, ans_in_multi={n_ans_prom}, ans_not_r1={n_ans_not_r1}, diff_qspec={n_diff_qspec}, shared_top1_flips={n_shared_flips}")

    # Baseline (t1a_v2)
    base_res = eval_variant_on_cache(captured, mols_df, masks, has_ref_mask, mode="baseline")

    # Grid of variants
    grid = [
        ("shared_mean_only", dict(mode="pairwise", use_shared=True, shared_agg="mean", delta=0.0, alpha=0.0)),
        ("shared_max_only", dict(mode="pairwise", use_shared=True, shared_agg="max", delta=0.0, alpha=0.0)),
    ]
    for delta in (0.03, 0.05, 0.06, 0.08):
        grid.append((f"band_spf_d{delta:.2f}", dict(mode="band_spf", delta=delta)))
        grid.append((f"pair_spf_d{delta:.2f}_inf", dict(mode="pairwise", use_shared=False, delta=delta, alpha=float("inf"))))
        grid.append((f"pair_shared_spf_d{delta:.2f}_inf", dict(mode="pairwise", use_shared=True, shared_agg="mean", delta=delta, alpha=float("inf"))))
        for alpha in (0.005, 0.01, 0.02, 0.05):
            grid.append((f"pair_spf_d{delta:.2f}_a{alpha}", dict(mode="pairwise", use_shared=False, delta=delta, alpha=alpha)))
            grid.append((f"pair_shared_d{delta:.2f}_a{alpha}", dict(mode="pairwise", use_shared=True, shared_agg="mean", delta=delta, alpha=alpha)))
    for alpha in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05):
        grid.append((f"lin_spf_a{alpha}", dict(mode="linear_spf", alpha=alpha)))
    for alpha in (0.01, 0.02, 0.03, 0.05, 0.08):
        grid.append((f"lin_zspf_a{alpha}", dict(mode="linear_z_spf", alpha=alpha)))

    results = {}
    print("\n=== Grid results vs wave_d_s4_t1a_v2 ===")
    header = f"{'variant':32s} | {'np_hrt':>8s} | {'np_tw':>8s} | {'np_nr':>8s} | {'env_tw':>8s} | {'env_nr':>8s} | {'dev_hrt':>8s} | {'dev_nr':>8s}"
    print(header)
    print("-" * len(header))
    m_np = masks["np_0_4"]
    m_np_hrt = m_np & has_ref_mask
    m_env = masks["enveda_0_4"]
    m_dev = masks["dev_0_4"]
    m_dev_hrt = m_dev & has_ref_mask

    for name, kw in grid:
        res = eval_variant_on_cache(captured, mols_df, masks, has_ref_mask, **kw)
        d_np_hrt = float((res["rr"]["twins"][m_np_hrt] - base_res["rr"]["twins"][m_np_hrt]).mean())
        d_np_tw = float((res["rr"]["twins"][m_np] - base_res["rr"]["twins"][m_np]).mean())
        d_np_nr = float((res["rr"]["noref"][m_np] - base_res["rr"]["noref"][m_np]).mean())
        d_env_tw = float((res["rr"]["twins"][m_env] - base_res["rr"]["twins"][m_env]).mean())
        d_env_nr = float((res["rr"]["noref"][m_env] - base_res["rr"]["noref"][m_env]).mean())
        d_dev_hrt = float((res["rr"]["twins"][m_dev_hrt] - base_res["rr"]["twins"][m_dev_hrt]).mean())
        d_dev_nr = float((res["rr"]["noref"][m_dev] - base_res["rr"]["noref"][m_dev]).mean())
        results[name] = {
            "kw": {k: (str(v) if v == float("inf") else v) for k, v in kw.items()},
            "np_0_4_has_ref_twins": d_np_hrt,
            "np_0_4_twins": d_np_tw,
            "np_0_4_noref": d_np_nr,
            "enveda_0_4_twins": d_env_tw,
            "enveda_0_4_noref": d_env_nr,
            "dev_0_4_has_ref_twins": d_dev_hrt,
            "dev_0_4_noref": d_dev_nr,
            "rr": res["rr"],
            "pl": res["pl"],
        }
        print(f"{name:32s} | {d_np_hrt:+8.4f} | {d_np_tw:+8.4f} | {d_np_nr:+8.4f} | {d_env_tw:+8.4f} | {d_env_nr:+8.4f} | {d_dev_hrt:+8.4f} | {d_dev_nr:+8.4f}")

    # Strict 5-fold OOF selection on np_0_4 (maximize np_0_4_has_ref_twins subject to enveda_0_4_noref >= 0)
    oof_tw = base_res["rr"]["twins"].copy()
    oof_nr = base_res["rr"]["noref"].copy()
    oof_pl_tw = base_res["pl"]["twins"].copy()
    oof_pl_nr = base_res["pl"]["noref"].copy()
    chosen_per_fold = {}
    for f in ("0", "1", "2", "3", "4"):
        tr_np_hrt = m_np_hrt & (folds != f)
        tr_env = m_env & (folds != f)
        te_mask = folds == f
        best_name = None
        best_score = -1e9
        for name, r in results.items():
            d_env = float((r["rr"]["noref"][tr_env] - base_res["rr"]["noref"][tr_env]).mean()) if tr_env.any() else 0.0
            if d_env < -1e-9:
                continue
            sc = float((r["rr"]["twins"][tr_np_hrt] - base_res["rr"]["twins"][tr_np_hrt]).mean())
            if sc > best_score:
                best_score = sc
                best_name = name
        chosen_per_fold[f] = {"chosen": best_name, "train_np_hrt_diff": round(best_score, 6)}
        if best_name is not None:
            oof_tw[te_mask] = results[best_name]["rr"]["twins"][te_mask]
            oof_nr[te_mask] = results[best_name]["rr"]["noref"][te_mask]
            oof_pl_tw[te_mask] = results[best_name]["pl"]["twins"][te_mask]
            oof_pl_nr[te_mask] = results[best_name]["pl"]["noref"][te_mask]

    print("\n=== Strict 5-fold OOF vs wave_d_s4_t1a_v2 (10,000-rep paired bootstrap) ===")
    print("Chosen per fold:", chosen_per_fold)
    oof_stats = {}
    for label, mode_k, m in [
        ("np_0_4_has_ref_twins", "twins", m_np_hrt),
        ("np_0_4_twins", "twins", m_np),
        ("np_0_4_noref", "noref", m_np),
        ("enveda_0_4_twins", "twins", m_env),
        ("enveda_0_4_noref", "noref", m_env),
        ("dev_0_4_has_ref_twins", "twins", m_dev_hrt),
        ("dev_0_4_twins", "twins", m_dev),
        ("dev_0_4_noref", "noref", m_dev),
    ]:
        b_rr = base_res["rr"][mode_k][m]
        v_rr = (oof_tw if mode_k == "twins" else oof_nr)[m]
        b_pl = base_res["pl"][mode_k][m]
        v_pl = (oof_pl_tw if mode_k == "twins" else oof_pl_nr)[m]
        st = judge.paired_boot(b_rr, v_rr, b_pl, v_pl, n_boot=10000)
        oof_stats[label] = st
        print(
            f"  {label:24s} (n={st['n']:4d}): base={st['base']:.4f} oof={st['variant']:.4f} "
            f"diff={st['diff']:+.4f} CI=[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] "
            f"+{st['better']}/-{st['worse']} T1={st.get('t1_base')}->{st.get('t1_variant')}"
        )

    # Save JSON summary (strip arrays)
    summary_grid = {k: {kk: vv for kk, vv in v.items() if kk not in ("rr", "pl")} for k, v in results.items()}
    out_p = OUT_DIR / "idea44_killtest.json"
    out_p.write_text(json.dumps({
        "diagnostic": diag,
        "oof_chosen_per_fold": chosen_per_fold,
        "oof_bootstrap_vs_t1a_v2": oof_stats,
        "grid_vs_t1a_v2": summary_grid,
    }, indent=2) + "\n")
    print(f"\nWrote {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
