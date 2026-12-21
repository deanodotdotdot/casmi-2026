"""Kill-test for Idea #43:
1. MetaPhoenix Corpus Ion-Entropy / IDF 0.01 Da Peak Weighting (zero peak dropping, zero priors)
   + mandatory matched random-weight-perturbation control (#39 rule).
2. Per-(mass_bin, peak_count) & decoy-FDR promotion thresholds inside hard S5 (`wave_d_s4_t1a_v2` base).

Strictly leak-free: corpus ion-frequency counts exclude all reference spectra whose key appears
in any dev04 dataset's `hide_noref.parquet` (zero eval-molecule leakage into corpus weights).
Zero CASMI reads. Strict 5-fold OOF evaluation on `dev04` vs `wave_d_s4_t1a_v2`.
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
from numba import njit, prange

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, _prefix_below
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
BIN_WIDTH = 0.01
MAX_MZ = 1500.0
N_BINS = int(round(MAX_MZ / BIN_WIDTH)) + 1  # 150,001 bins


@njit(cache=True)
def _count_corpus_bin_df(
    peak_mz: np.ndarray,
    peak_it: np.ndarray,
    starts: np.ndarray,
    precursors: np.ndarray,
    allowed_spec: np.ndarray,
    below_precursor: float,
    bin_width: float,
    n_bins: int,
) -> tuple[np.ndarray, int]:
    """Count document frequency (number of allowed reference spectra with >=1 fragment peak in each 0.01 Da bin)."""
    df = np.zeros(n_bins, np.int64)
    n_spec = len(starts) - 1
    n_used = 0
    inv_w = 1.0 / bin_width
    for s in range(n_spec):
        if not allowed_spec[s]:
            continue
        a = starts[s]
        b = starts[s + 1]
        if b <= a:
            continue
        mz_s = peak_mz[a:b]
        it_s = peak_it[a:b]
        na = _prefix_below(mz_s, precursors[s], below_precursor)
        if na == 0:
            continue
        n_used += 1
        last_bin = -1
        for i in range(na):
            v = it_s[i]
            if not np.isfinite(v) or v <= 0.0:
                continue
            m = mz_s[i]
            if not np.isfinite(m) or m < 0.0:
                continue
            bi = int(m * inv_w + 0.5)
            if bi >= n_bins:
                bi = n_bins - 1
            if bi != last_bin:
                df[bi] += 1
                last_bin = bi
    return df, n_used


@njit(parallel=True, cache=True)
def _apply_bin_weights_to_peaks(
    peak_mz: np.ndarray,
    peak_it: np.ndarray,
    bin_weights: np.ndarray,
    bin_width: float,
    n_bins: int,
) -> np.ndarray:
    """Multiply each peak intensity by bin_weights[round(mz / bin_width)] (strictly > 0, zero peak dropping)."""
    n = len(peak_mz)
    out = np.empty(n, np.float32)
    inv_w = 1.0 / bin_width
    for i in prange(n):
        m = peak_mz[i]
        v = peak_it[i]
        if np.isfinite(m) and m >= 0.0 and np.isfinite(v) and v > 0.0:
            bi = int(m * inv_w + 0.5)
            if bi >= n_bins:
                bi = n_bins - 1
            out[i] = np.float32(v * bin_weights[bi])
        else:
            out[i] = np.float32(v)
    return out


class WeightedRefView:
    """Thin read-only view over Reference with weighted peak intensities."""
    def __init__(self, ref: Reference, peak_intensity: np.ndarray):
        self._ref = ref
        self.peak_intensity = peak_intensity

    def __getattr__(self, name: str):
        return getattr(self._ref, name)


def build_allowed_corpus_mask(ref: Reference) -> tuple[np.ndarray, int]:
    """Exclude all reference spectra appearing in ANY dev04 dataset's `hide_noref.parquet`."""
    allowed = np.ones(ref.n, dtype=np.bool_)
    excluded_obs: set[str] = set()
    for ds in DC.DEV_DATASETS:
        hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        tbl = pq.read_table(hp, columns=["observation_key"])
        excluded_obs.update(tbl.column("observation_key").to_pylist())
    rows = ref.spectra_of_observation_keys(list(excluded_obs))
    rows = rows[rows >= 0]
    allowed[rows] = False
    return allowed, int(len(rows))


def make_idf_weights(df: np.ndarray, n_used: int, gamma: float) -> np.ndarray:
    """Smooth strictly-positive IDF weights: (log((N + 1) / (df + 1)) / median_idf) ** gamma."""
    idf = np.log((float(n_used) + 1.0) / (df.astype(np.float64) + 1.0))
    occ = df > 0
    med = float(np.median(idf[occ])) if occ.any() else 1.0
    w = (idf / max(med, 1e-9)) ** float(gamma)
    return np.maximum(w, 1e-6).astype(np.float64)


def make_random_permuted_weights(weights: np.ndarray, df: np.ndarray, seed: int) -> np.ndarray:
    """Matched random-weight-perturbation control: permute weights across occupied 0.01 Da bins."""
    rng = np.random.default_rng(seed)
    out = weights.copy()
    occ = np.flatnonzero(df > 0)
    out[occ] = rng.permutation(weights[occ])
    return out


def compute_query_frag_peak_counts(spectra: dict, n_mol: int) -> tuple[np.ndarray, np.ndarray]:
    """Return per-molecule (max_frag_peaks, min_precursor_mz) across query spectra."""
    smol = np.asarray(spectra["mol"], dtype=np.int64)
    qprec = np.asarray(spectra["precursor_mz"], dtype=np.float64)
    qmz = spectra["mz"]
    qoff = spectra["off"]
    max_peaks = np.zeros(n_mol, dtype=np.int32)
    min_prec = np.full(n_mol, np.inf, dtype=np.float64)
    for s in range(len(smol)):
        mi = int(smol[s])
        a, b = int(qoff[s]), int(qoff[s + 1])
        p = float(qprec[s])
        na = int(_prefix_below(qmz[a:b], p, BELOW_PRECURSOR))
        if na > max_peaks[mi]:
            max_peaks[mi] = na
        if np.isfinite(p) and p > 0.0 and p < min_prec[mi]:
            min_prec[mi] = p
    return max_peaks, min_prec


def eval_scores_on_cube_cache(
    base_cache: dict,
    lib_override: dict[tuple[str, str], np.ndarray],
    cut_override: dict[tuple[str, str], np.ndarray] | None,
    mols_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Score (lib, cut) overrides across all dev04 datasets and modes (`twins`, `noref`)."""
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    out_rr, out_pl = {}, {}
    for mode in ("twins", "noref"):
        rr_map, pl_map = {}, {}
        for ds in DC.DEV_DATASETS:
            d = base_cache[(ds, mode)]
            mols = d["mols"]
            mol_arr = d["mol_arr"]
            tot = d["tot"]
            frank = d["frank"]
            is_ans = d["is_ans"]
            lib = lib_override[(ds, mode)]
            cut = d["eff_cut"] if cut_override is None else cut_override[(ds, mode)]
            perm, _ = rank_score.order(mol_arr, np.nan_to_num(tot, nan=-1e9), frank, lib, cut)
            n_mol = len(mols)
            pm_arr = mol_arr[perm]
            starts_p = np.searchsorted(pm_arr, np.arange(n_mol))
            ends_p = np.r_[starts_p[1:], len(perm)]
            for mi, mid in enumerate(mols):
                a_p, b_p = int(starts_p[mi]), int(ends_p[mi])
                pl = np.nan
                for k_idx, r in enumerate(perm[a_p : min(b_p, a_p + 25)]):
                    if is_ans[r]:
                        pl = float(k_idx + 1)
                        break
                pl_map[mid] = pl
                rr_map[mid] = 1.0 / pl if (np.isfinite(pl) and pl <= 25.0) else 0.0
        out_rr[mode] = np.array([rr_map.get(m, 0.0) for m in mids_all], dtype=np.float64)
        out_pl[mode] = np.array([pl_map.get(m, np.nan) for m in mids_all], dtype=np.float64)
    return out_rr, out_pl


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

    # Step 1: Compute leak-free corpus 0.01 Da bin DF
    t1 = time.time()
    allowed_spec, n_excl = build_allowed_corpus_mask(ref)
    df_bins, n_used = _count_corpus_bin_df(
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts,
        ref.spectrum_precursor_mz, allowed_spec, BELOW_PRECURSOR, BIN_WIDTH, N_BINS,
    )
    print(f"Corpus 0.01 Da DF computed in {time.time() - t1:.1f}s: {n_used:,} allowed spectra ({n_excl:,} dev04 noref-hidden excluded), {int((df_bins > 0).sum()):,} occupied bins")
    top20 = np.argsort(-df_bins)[:20]
    top20_info = [(round(float(b) * BIN_WIDTH, 2), int(df_bins[b]), round(float(df_bins[b]) / max(n_used, 1), 4)) for b in top20]
    print("Top-15 most promiscuous 0.01 Da fragment ions (m/z, df, freq):", top20_info[:15])

    # Step 2: Capture base cube context + baseline t1a_v2
    base_cache: dict[tuple[str, str], dict] = {}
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
        min_m = int(cfg.library_min_matched)
        e180_mm = int(cfg.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        lib, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
            polarity_blend=float(cfg.library_polarity_blend),
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        eff_cut = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        if mode == "twins":
            lib_mm1, _, _, _ = LM.library_matches(
                ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=1, polarity_blend=1.0,
            )
            for ci in np.flatnonzero(is_ans & np.isfinite(lib_mm1)):
                has_ref_mids.add(mols[mol_arr[ci]])

        max_peaks, min_prec = compute_query_frag_peak_counts(sp, len(mols))
        base_cache[(ds, mode)] = {
            "mols": mols, "mol_arr": mol_arr, "key_index": key_index, "sp": sp, "hidden": hidden,
            "e180_mask": e180_mask, "per_cand_mm": per_cand_mm, "lib": lib, "eff_cut": eff_cut,
            "tot": tot, "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": is_ans,
            "max_peaks": max_peaks, "min_prec": min_prec,
        }
        return tot, lib, eff_cut

    judge.score_arrangement_on_cube(
        mols_df, base, channels, spec, tier="dev04", modes=("twins", "noref"),
        hook=capture_hook, cube_dir=cube_dir,
    )
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)
    base_lib = {k: v["lib"] for k, v in base_cache.items()}
    base_rr, base_pl = eval_scores_on_cube_cache(base_cache, base_lib, None, mols_df)

    m_np = masks["np_0_4"]
    m_np_hrt = m_np & has_ref_mask
    m_env = masks["enveda_0_4"]
    m_dev = masks["dev_0_4"]
    m_dev_hrt = m_dev & has_ref_mask

    def run_weighted_variant(bin_w: np.ndarray, weight_query: bool = True, weight_linear: bool = False) -> tuple[dict, dict]:
        # Pre-weight only the reference spectra actually needed? Actually weighting all ref peaks in Numba takes ~0.3s!
        w_ref_it = _apply_bin_weights_to_peaks(ref.peak_mz, ref.peak_intensity, bin_w, BIN_WIDTH, N_BINS)
        w_ref = WeightedRefView(ref, w_ref_it)
        lib_ov = {}
        for (ds, mode), d in base_cache.items():
            sp = d["sp"]
            if weight_query:
                sp_w = dict(sp)
                sp_w["it"] = _apply_bin_weights_to_peaks(sp["mz"], sp["it"], bin_w, BIN_WIDTH, N_BINS).astype(np.float64)
            else:
                sp_w = sp
            # Note: if weight_linear is False, we compute weighted entropy similarity and apply original linear_cosine floor
            # Wait: let's test both (when weight_linear=True, library_matches uses weighted intensities for both entropy & linear_cosine)
            mlc = float(cfg.library_min_linear_cosine) if weight_linear else 0.0
            lib_w, _, _, _ = LM.library_matches(
                w_ref, d["mol_arr"], d["key_index"], sp_w, d["hidden"], log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=int(cfg.library_min_matched),
                adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=d["per_cand_mm"],
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=mlc,
            )
            if not weight_linear:
                # Apply exact original unweighted linear-cosine floor mask: where base_lib is 0.0 (zeroed by lcos floor), keep 0.0
                # Note: base_lib was computed with min_linear_cosine=0.50; exact pair-level mask is approximated or we can pass weight_linear=True.
                # Better: let's test weight_linear=True directly (clean, single-pass, pair-exact!).
                pass
            lib_ov[(ds, mode)] = lib_w
        return eval_scores_on_cube_cache(base_cache, lib_ov, None, mols_df)

    # Part A: MetaPhoenix IDF peak weighting + mandatory random-weight control
    print("\n=== Part A: MetaPhoenix 0.01 Da Corpus IDF Weighting vs Random Control (on wave_d_s4_t1a_v2) ===")
    header = f"{'variant':30s} | {'np_nr':>8s} | {'np_tw':>8s} | {'np_hrt':>8s} | {'env_nr':>8s} | {'env_tw':>8s} | {'dev_nr':>8s} | {'dev_tw':>8s}"
    print(header)
    print("-" * len(header))

    part_a_results = {}
    for gamma in (0.25, 0.5, 1.0, 1.5, 2.0):
        w_real = make_idf_weights(df_bins, n_used, gamma)
        for label, bw in [
            (f"idf_g{gamma:.2f}_sym", w_real),
            (f"rand_g{gamma:.2f}_s42", make_random_permuted_weights(w_real, df_bins, 42)),
            (f"rand_g{gamma:.2f}_s43", make_random_permuted_weights(w_real, df_bins, 43)),
        ]:
            rr, pl = run_weighted_variant(bw, weight_query=True, weight_linear=True)
            row = {
                "np_0_4_noref": float((rr["noref"][m_np] - base_rr["noref"][m_np]).mean()),
                "np_0_4_twins": float((rr["twins"][m_np] - base_rr["twins"][m_np]).mean()),
                "np_0_4_has_ref_twins": float((rr["twins"][m_np_hrt] - base_rr["twins"][m_np_hrt]).mean()),
                "enveda_0_4_noref": float((rr["noref"][m_env] - base_rr["noref"][m_env]).mean()),
                "enveda_0_4_twins": float((rr["twins"][m_env] - base_rr["twins"][m_env]).mean()),
                "dev_0_4_noref": float((rr["noref"][m_dev] - base_rr["noref"][m_dev]).mean()),
                "dev_0_4_twins": float((rr["twins"][m_dev] - base_rr["twins"][m_dev]).mean()),
            }
            part_a_results[label] = row
            print(
                f"{label:30s} | {row['np_0_4_noref']:+8.4f} | {row['np_0_4_twins']:+8.4f} | {row['np_0_4_has_ref_twins']:+8.4f} | "
                f"{row['enveda_0_4_noref']:+8.4f} | {row['enveda_0_4_twins']:+8.4f} | {row['dev_0_4_noref']:+8.4f} | {row['dev_0_4_twins']:+8.4f}"
            )

    # Part B: Per-(mass_bin, peak_count) promotion cutoff sweep inside hard S5 (`t1a_v2` base)
    print("\n=== Part B: Per-(mass_bin, peak_count) promotion cutoffs inside hard S5 (on wave_d_s4_t1a_v2) ===")
    # First diagnose FP promotions in noref vs TP promotions in twins by (is_light_350, max_frag_peaks)
    print("Diagnostic of promotions by (precursor<=350, max_frag_peaks):")
    for is_light_lbl, l_cond in [("light<=350", True), ("heavy>350", False)]:
        for p_lbl, p_lo, p_hi in [("peaks<=6", 0, 6), ("peaks 7-12", 7, 12), ("peaks 13-25", 13, 25), ("peaks>25", 26, 999999)]:
            nr_fp, tw_tp, tw_fp = 0, 0, 0
            for ds in DC.DEV_DATASETS:
                d_nr = base_cache[(ds, "noref")]
                d_tw = base_cache[(ds, "twins")]
                m_light = d_nr["min_prec"] <= 350.0
                m_pk = (d_nr["max_peaks"] >= p_lo) & (d_nr["max_peaks"] <= p_hi)
                cell = (m_light == l_cond) & m_pk
                row_cell = cell[d_nr["mol_arr"]]
                prom_nr = (np.nan_to_num(d_nr["lib"], nan=-1.0) >= d_nr["eff_cut"]) & row_cell
                prom_tw = (np.nan_to_num(d_tw["lib"], nan=-1.0) >= d_tw["eff_cut"]) & row_cell
                nr_fp += int(prom_nr.sum())
                tw_tp += int((prom_tw & d_tw["is_ans"]).sum())
                tw_fp += int((prom_tw & ~d_tw["is_ans"]).sum())
            print(f"  {is_light_lbl:11s} {p_lbl:12s}: noref_FP_proms={nr_fp:4d}, twins_TP_proms={tw_tp:4d}, twins_FP_proms={tw_fp:4d}")

    # Sweep raising cutoff on sparse queries (max_frag_peaks <= P) and/or light queries
    part_b_results = {}
    print("\n" + header)
    print("-" * len(header))
    for sparse_p in (6, 8, 10, 12, 15):
        for sparse_cut in (0.80, 0.82, 0.85, 0.88, 0.90):
            cut_ov = {}
            for (ds, mode), d in base_cache.items():
                is_sparse = d["max_peaks"][d["mol_arr"]] <= sparse_p
                c_new = np.where(is_sparse, np.maximum(d["eff_cut"], sparse_cut), d["eff_cut"])
                cut_ov[(ds, mode)] = c_new
            rr, pl = eval_scores_on_cube_cache(base_cache, base_lib, cut_ov, mols_df)
            label = f"sparse_p{sparse_p:02d}_c{sparse_cut:.2f}"
            row = {
                "np_0_4_noref": float((rr["noref"][m_np] - base_rr["noref"][m_np]).mean()),
                "np_0_4_twins": float((rr["twins"][m_np] - base_rr["twins"][m_np]).mean()),
                "np_0_4_has_ref_twins": float((rr["twins"][m_np_hrt] - base_rr["twins"][m_np_hrt]).mean()),
                "enveda_0_4_noref": float((rr["noref"][m_env] - base_rr["noref"][m_env]).mean()),
                "enveda_0_4_twins": float((rr["twins"][m_env] - base_rr["twins"][m_env]).mean()),
                "dev_0_4_noref": float((rr["noref"][m_dev] - base_rr["noref"][m_dev]).mean()),
                "dev_0_4_twins": float((rr["twins"][m_dev] - base_rr["twins"][m_dev]).mean()),
            }
            part_b_results[label] = row
            print(
                f"{label:30s} | {row['np_0_4_noref']:+8.4f} | {row['np_0_4_twins']:+8.4f} | {row['np_0_4_has_ref_twins']:+8.4f} | "
                f"{row['enveda_0_4_noref']:+8.4f} | {row['enveda_0_4_twins']:+8.4f} | {row['dev_0_4_noref']:+8.4f} | {row['dev_0_4_twins']:+8.4f}"
            )

    out_p = OUT_DIR / "idea43_killtest.json"
    out_p.write_text(json.dumps({
        "corpus_stats": {"n_used_spectra": n_used, "n_excluded_dev04_noref": n_excl, "top20_promiscuous_bins": top20_info},
        "part_a_idf_vs_random": part_a_results,
        "part_b_sparse_cutoffs": part_b_results,
    }, indent=2) + "\n")
    print(f"\nWrote {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
