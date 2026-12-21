"""Idea #51 Part B: Zero-known-isomer novel-formula blind spot (>400 Da / >500 Da) — Condition C Diagnostic (0 CU).

Constructs a leak-safe Leave-Formula-Out (Condition C) benchmark on dev04 np_0_4 molecules with
neutral mass > 400 Da (and > 500 Da sub-slice):
  - Masks each molecule's true formula_key from formula_keys.npy + index.arrow + candidates.
  - Enforces hide_{noref,twins} + del_map on reference/.
  - Uses RefParentIndex (both full and e180-excluded) to propose novel formulas F_novel = F_parent + ΔF
    whose exact neutral mass sits inside the +-15 ppm precursor window (with +1.45 ppm timsTOF offset),
    grounded by parent modified cosine (>= 0.70, also checking >= 0.65; min_matched >= 2).
  - Scores proposed novel formulas with formula_rank (window5_prior_ppm), selects top 1-2, and feeds
    them into vnp_1step + glyco_recomb to measure:
      (a) Condition C exact true-formula recall (>400 Da and >500 Da)
      (b) Condition C Stage-1 exact IK14 recall (hits / N)
      (c) Condition A unmasked trigger rate & formula_rank LLR harm check on unmasked dev04 (>400 Da).

Never reads any CASMI file. Never writes to main/build/. Caps CPU parallelism to <= 4 cores.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspec, stage as frstage
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS, read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

E180_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
EVAL_INDEX = INPUTS / "evaluation" / "index.json"
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
MODES = ("noref", "twins")
PPM = 15.0
TIMSTOF_PPM_OFFSET = 1.45


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_e180() -> set[str]:
    arr = np.load(E180_PATH, allow_pickle=False)
    return {k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr}


def _build_filtered_pidx(idx: Index, ref: Reference, e180: set[str]) -> VNG.RefParentIndex:
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    keep = np.array([k not in e180 for k in pidx.keys], dtype=bool)
    pidx.formula_keys_all = pidx.formula_keys_all[keep]
    pidx.ref_key_idx = pidx.ref_key_idx[keep]
    pidx.is_np = pidx.is_np[keep]
    keep_idx = np.flatnonzero(keep)
    pidx.keys = [pidx.keys[i] for i in keep_idx]
    pidx.smiles = [pidx.smiles[i] for i in keep_idx]
    if len(pidx.formula_keys_all):
        first = np.r_[True, pidx.formula_keys_all[1:] != pidx.formula_keys_all[:-1]]
        pidx.unique_fkeys = pidx.formula_keys_all[first]
        pidx.starts = np.r_[np.flatnonzero(first), len(pidx.formula_keys_all)].astype(np.int64)
    else:
        pidx.unique_fkeys = np.zeros(0, np.uint64)
        pidx.starts = np.zeros(1, np.int64)
    pidx.n_parents = int(len(pidx.keys))
    return pidx


def _mol_neutral_windows(
    pairs: list[tuple[str, float]],
    *,
    ppm: float = PPM,
    timstof_offset: float = TIMSTOF_PPM_OFFSET,
    is_timstof: bool = True,
) -> list[tuple[float, float]]:
    if not pairs:
        return []
    dec = fstage.molecule_decimals([mz for _, mz in pairs])
    wins: list[tuple[float, float]] = []
    for a, mz in pairs:
        if a not in ADDUCTS:
            continue
        mz_eff = mz * (1.0 - timstof_offset * 1e-6) if is_timstof else mz
        m0 = fstage.neutral_mass(mz_eff, a)
        hw = fstage.half_width(mz_eff, a, ppm=ppm, precision=True, decimals=dec)
        lo, hi = max(0.0, m0 - hw), m0 + hw
        if hi > lo:
            wins.append((lo, hi))
    if not wins:
        return []
    lo_arr = np.array([w[0] for w in wins], dtype=np.float64)
    hi_arr = np.array([w[1] for w in wins], dtype=np.float64)
    mlo, mhi = fstage.merge_windows(lo_arr, hi_arr)
    return list(zip(mlo.tolist(), mhi.tolist()))


def _propose_novel_formulas_for_dataset(
    mids: list[str],
    windows_by_mol: dict[str, list[tuple[float, float]]],
    flat_spec: dict[str, Any],
    ref: Reference,
    pidx: VNG.RefParentIndex,
    *,
    hidden: np.ndarray | None,
    excl_keys_by_mol: dict[str, set[str]],
    masked_fk_by_mol: dict[str, int] | None,
    index_fkeys_set: set[int],
    deltas: list[tuple[int, ...]],
    min_modcos: float = 0.65,
    min_matched: int = 2,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Find parent-grounded novel formulas F_novel = F_parent + delta inside each molecule's mass window.

    When masked_fk_by_mol is given (Condition C), a molecule's masked_fk is treated as absent from
    index_fkeys_set AND parents with formula_key == masked_fk are excluded (zero formula leakage).
    When masked_fk_by_mol is None (Condition A unmasked), only truly out-of-index formulas are proposed.
    """
    # Precompute unique parent formulas sorted by monoisotopic mass
    ufk = pidx.unique_fkeys
    ucounts = rules.unpack_keys(ufk)
    umasses = rules.mass_of(ucounts)
    m_order = np.argsort(umasses, kind="mergesort")
    s_masses = umasses[m_order]
    s_ufk = ufk[m_order]
    s_ucounts = ucounts[m_order]
    s_starts = pidx.starts[m_order]
    s_ends = pidx.starts[m_order + 1]

    delta_arr = np.asarray(deltas, dtype=np.int64)
    delta_masses = np.array([float(d @ rules.MASSES) for d in delta_arr], dtype=np.float64)

    n_mol = len(mids)
    smol = np.asarray(flat_spec["mol"], np.int64)
    n_qspec = len(smol)
    spec_order = np.argsort(smol, kind="stable")
    spec_per = np.bincount(smol, minlength=n_mol) if n_qspec else np.zeros(n_mol, np.int64)
    spec_first = np.r_[0, np.cumsum(spec_per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in flat_spec["adduct"]], np.int64)
    compat_acode = np.array([ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in flat_spec["adduct"]], np.int64)

    cand_mol: list[int] = []
    cand_nfk: list[int] = []
    cand_didx: list[int] = []
    cand_prow: list[int] = []

    for mi, mid in enumerate(mids):
        if spec_per[mi] == 0:
            continue
        wins = windows_by_mol.get(mid, ())
        if not wins:
            continue
        masked_fk = masked_fk_by_mol.get(mid, 0) if masked_fk_by_mol is not None else 0
        excl_p = excl_keys_by_mol.get(mid, ())
        seen_pair: set[tuple[int, int]] = set()  # (nfk, prow)

        for lo, hi in wins:
            for di, dm in enumerate(delta_masses):
                plo = lo - dm
                phi = hi - dm
                i0 = int(np.searchsorted(s_masses, plo, side="left"))
                i1 = int(np.searchsorted(s_masses, phi, side="right"))
                if i1 <= i0:
                    continue
                d_vec = delta_arr[di]
                for idx_u in range(i0, i1):
                    pfk = int(s_ufk[idx_u])
                    if masked_fk and pfk == masked_fk:
                        continue  # Leave-Formula-Out: never use same-formula parent
                    nc = s_ucounts[idx_u] + d_vec
                    if (nc < 0).any() or (nc > rules.KEY_MAX).any():
                        continue
                    if not rules.valid(nc)[0]:
                        continue
                    nfk = int(rules.pack_keys(nc)[0])
                    # Novel formula check: absent from index (or IS the masked formula in Condition C)
                    if nfk in index_fkeys_set and nfk != masked_fk:
                        continue
                    a_p, b_p = int(s_starts[idx_u]), int(s_ends[idx_u])
                    for prow in range(a_p, b_p):
                        if excl_p and pidx.keys[prow] in excl_p:
                            continue
                        key_pair = (nfk, prow)
                        if key_pair in seen_pair:
                            continue
                        seen_pair.add(key_pair)
                        cand_mol.append(mi)
                        cand_nfk.append(nfk)
                        cand_didx.append(di)
                        cand_prow.append(prow)

    out: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in mids}
    n_cands = len(cand_mol)
    if n_cands == 0:
        return out

    c_mol = np.asarray(cand_mol, np.int64)
    c_nfk = np.asarray(cand_nfk, np.uint64)
    c_didx = np.asarray(cand_didx, np.int64)
    c_prow = np.asarray(cand_prow, np.int64)
    c_rkidx = pidx.ref_key_idx[c_prow]

    k = spec_per[c_mol]
    tot_cs = int(k.sum())
    base_cand = np.repeat(np.arange(n_cands, dtype=np.int64), k)
    base_qspec = spec_order[np.repeat(spec_first[c_mol], k) + (np.arange(tot_cs, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k))]

    def _expand(ic, iq, ref_acodes):
        start, stop = ref.groups(c_rkidx[ic], ref_acodes)
        has = stop > start
        ic, iq, start, stop = ic[has], iq[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            z = np.zeros(0, np.int64)
            return z, z, z
        pi = np.repeat(np.arange(len(ic), dtype=np.int64), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum()), dtype=np.int64) - np.repeat(np.cumsum(m) - m, m))
        pc_arr, pq_arr = ic[pi], iq[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(c_mol[pc_arr] * ref.n + pr, hidden)
            pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
        return pc_arr, pq_arr, pr

    ec, eq, er = _expand(base_cand, base_qspec, acode[base_qspec])
    cc, cq, cr = _expand(base_cand, base_qspec, compat_acode[base_qspec])
    all_c = np.concatenate([ec, cc]) if (len(ec) or len(cc)) else np.zeros(0, np.int64)
    all_q = np.concatenate([eq, cq]) if (len(eq) or len(cq)) else np.zeros(0, np.int64)
    all_r = np.concatenate([er, cr]) if (len(er) or len(cr)) else np.zeros(0, np.int64)
    if len(all_c) == 0:
        return out

    pair_dmz = delta_masses[c_didx[all_c]]
    scores, matches = VNG.pair_modified_cosines(
        all_q, all_r, pair_dmz,
        flat_spec["mz"], flat_spec["it"], flat_spec["off"], flat_spec["precursor_mz"],
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        min_matched_peaks=min_matched,
    )
    ok = (scores >= min_modcos) & (matches >= min_matched)
    for ci, sc, mp in zip(all_c[ok].tolist(), scores[ok].tolist(), matches[ok].tolist()):
        mid = mids[int(c_mol[ci])]
        nfk = int(c_nfk[ci])
        pkey = pidx.keys[int(c_prow[ci])]
        rec = out[mid].get(nfk)
        if rec is None or sc > rec["max_modcos"]:
            out[mid][nfk] = {
                "formula_key": nfk,
                "max_modcos": float(sc),
                "max_matched": int(mp),
                "best_parent_key": pkey,
                "n_parents": 1 if rec is None else rec["n_parents"] + 1,
            }
        else:
            rec["n_parents"] += 1
    return out


def _score_proposed_formulas(
    mids: list[str],
    proposed_by_mol: dict[str, dict[int, dict[str, Any]]],
    spec_df: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    """Score proposed novel formulas with formula_rank (window5_prior_ppm) and sort."""
    fr_cfg = frstage.MODE_PRESETS["window5_prior_ppm"]
    spec_by_mol = {str(m): g for m, g in spec_df.groupby("molecule_id", sort=False)}
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mids:
        prop = proposed_by_mol.get(mid, {})
        if not prop:
            out[mid] = []
            continue
        fks = sorted(prop.keys())
        g = spec_by_mol.get(mid)
        llrs = np.full(len(fks), np.nan, dtype=np.float64)
        if g is not None and not g.empty:
            usable = fspec.spectra_of_specs(
                zip(
                    g["ms2_mzs"].tolist(),
                    g["ms2_normalized_intensities"].tolist(),
                    g["precursor_mz"].to_numpy(dtype=np.float64).tolist(),
                    g["adduct"].tolist(),
                )
            )
            if usable:
                counts = rules.unpack_keys(np.array(fks, dtype=np.uint64))
                sc = fscore.formula_scores(
                    counts, usable,
                    window=fr_cfg["chance_window"],
                    prior=fr_cfg["density_prior"],
                )
                llrs = np.asarray(sc[:, fscore.SCORES.index("llr")], dtype=np.float64)
        rows = []
        for fk, llr in zip(fks, llrs.tolist()):
            r = dict(prop[fk])
            r["llr"] = float(llr) if np.isfinite(llr) else -1e9
            rows.append(r)
        # Sort by LLR descending, then max_modcos descending
        rows.sort(key=lambda x: (-x["llr"], -x["max_modcos"], x["formula_key"]))
        out[mid] = rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Idea #51b Leave-Formula-Out Condition C diagnostic")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    procs = max(1, min(4, int(a.processes)))
    t0 = time.time()

    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = _load_e180()
    pidx_full = VNG.RefParentIndex(idx, ref, np_only=False)
    pidx_no_e180 = _build_filtered_pidx(idx, ref, e180)
    index_fkeys = frstage.read_keys(INPUTS / "formula_to_isomer/index/formula_keys.npy")
    index_fkeys_set = {int(k) for k in index_fkeys.tolist()}

    # Union of vnp_1step + glyco_recomb deltas
    glyco_deltas = tuple(sorted({r.delta for r in GR.CONJUGATE_REACTIONS}))
    all_deltas = list(dict.fromkeys(list(VNG.UNIQUE_DELTAS) + list(glyco_deltas)))
    _log(f"Loaded idx/ref; unique deltas: vnp1={len(VNG.UNIQUE_DELTAS)}, glyco={len(glyco_deltas)}, union={len(all_deltas)}")

    eval_idx = json.loads(EVAL_INDEX.read_text(encoding="utf-8"))["datasets"]
    cdir = DC.resolve_cube_dir()
    _, molecules, base_eval, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(NP_DATASETS), base=base_eval)
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))

    report: dict[str, Any] = {
        "schema_version": "w9e_51b/v1",
        "ppm": PPM,
        "timstof_ppm_offset": TIMSTOF_PPM_OFFSET,
        "n_deltas_union": len(all_deltas),
        "condition_c": {},
        "condition_a_unmasked": {},
    }

    # Test both full RefParentIndex and e180-excluded RefParentIndex, at modcos >= 0.70 and >= 0.65
    configs = [
        ("full_mc70", pidx_full, 0.70),
        ("no_e180_mc70", pidx_no_e180, 0.70),
        ("no_e180_mc65", pidx_no_e180, 0.65),
    ]

    for cfg_name, pidx, min_mc in configs:
        _log(f"=== Config {cfg_name} (min_modcos={min_mc}) ===")
        cfg_res: dict[str, Any] = {"modes": {}}
        for mode in MODES:
            agg_400 = {"n": 0, "prop_any": 0, "f_top1": 0, "f_top2": 0, "f_any": 0, "s1_top1_ik14": 0, "s1_top2_ik14": 0, "s1_vnp1_top2": 0, "s1_glyco_top2": 0}
            agg_500 = {"n": 0, "prop_any": 0, "f_top1": 0, "f_top2": 0, "f_any": 0, "s1_top1_ik14": 0, "s1_top2_ik14": 0, "s1_vnp1_top2": 0, "s1_glyco_top2": 0}
            per_ds: dict[str, Any] = {}

            for ds in NP_DATASETS:
                CBS.enforce_casmi_lock(dataset=ds)
                ans_df = pq.read_table(Path(eval_idx[ds]["answers"]), columns=["case_id", "answer_smiles", "exact_mass"]).to_pandas()
                ans_df = ans_df[ans_df["case_id"].astype(str).isin(fold_ok)].copy()
                ans_df = ans_df[ans_df["exact_mass"] > 400.0].copy()
                mids = sorted(str(m) for m in ans_df["case_id"].astype(str) if truth.get(str(m)))
                if not mids:
                    continue

                mass_by_mol = dict(zip(ans_df["case_id"].astype(str), ans_df["exact_mass"].astype(float)))
                smi_by_mol = dict(zip(ans_df["case_id"].astype(str), ans_df["answer_smiles"].astype(str)))
                true_fk_by_mol = {m: int(structures.neutral_form(smi_by_mol[m]).formula_key) for m in mids}

                eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
                spec_p = eval_run_dir / "spectra" / "spectra.parquet"
                spec_df = pq.read_table(spec_p).to_pandas()
                spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(set(mids))].copy()
                flat_spec = VNS.load_flat_spectra(spec_p, mids)

                # Build windows per molecule
                is_tims = (ds != "public_natural_products")
                wins_by_mol: dict[str, list[tuple[float, float]]] = {}
                for mid, g in spec_df.groupby("molecule_id", sort=False):
                    pairs = [(norm_adduct(a), float(mz)) for a, mz in zip(g["adduct"], g["precursor_mz"]) if norm_adduct(a) is not None and np.isfinite(mz)]
                    wins_by_mol[str(mid)] = _mol_neutral_windows(pairs, ppm=PPM, timstof_offset=TIMSTOF_PPM_OFFSET, is_timstof=is_tims)

                hide_p = eval_run_dir / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mids, ref)
                del_map = {m: set(truth[m]) for m in mids}
                excl_keys = {m: set(del_map[m]) for m in mids}
                if hidden is not None and len(hidden) > 0:
                    hm = hidden // ref.n
                    hr = hidden % ref.n
                    h_kidx = ref.spectrum_key[hr]
                    for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                        mid_h = mids[mi_h]
                        kv = ref.keys[ki_h]
                        ks = kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv)
                        excl_keys.setdefault(mid_h, set()).add(ks)

                # 1. Propose novel formulas under Condition C (true_fk masked!)
                proposed = _propose_novel_formulas_for_dataset(
                    mids, wins_by_mol, flat_spec, ref, pidx,
                    hidden=hidden, excl_keys_by_mol=excl_keys,
                    masked_fk_by_mol=true_fk_by_mol, index_fkeys_set=index_fkeys_set,
                    deltas=all_deltas, min_modcos=min_mc, min_matched=2,
                )
                scored = _score_proposed_formulas(mids, proposed, spec_df)

                # Top-1 and Top-2 proposed novel formulas
                top1_f = {m: [r["formula_key"] for r in scored[m][:1]] for m in mids}
                top2_f = {m: [r["formula_key"] for r in scored[m][:2]] for m in mids}

                # 2. Feed top-2 novel formulas into vnp_1step + glyco_recomb (Condition C: del_map excludes true key)
                p1, _ = VNG.find_grounded_parents(
                    mids, top2_f, flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
                    max_parents_per_mol=12, min_modcos=0.50, min_matched_peaks=2,
                )
                v1_cands, _ = VNG.generate_grounded_virtual_candidates(
                    p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=48, processes=procs,
                )
                ms2_ev = GR.detect_ms2_conjugate_evidence(mids, flat_spec)
                gp, _ = GR.find_grounded_conjugate_parents(
                    mids, top2_f, flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
                    max_parents_per_mol=8, min_modcos=0.55,
                )
                gc_cands, _ = GR.generate_conjugate_recomb_candidates(
                    gp, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=del_map, max_virtual_per_mol=12, processes=procs,
                )

                # Evaluate formula recall and Stage-1 IK14 recall (>400 and >500)
                ds_400 = {"n": 0, "prop_any": 0, "f_top1": 0, "f_top2": 0, "f_any": 0, "s1_top1_ik14": 0, "s1_top2_ik14": 0, "s1_vnp1_top2": 0, "s1_glyco_top2": 0}
                ds_500 = {"n": 0, "prop_any": 0, "f_top1": 0, "f_top2": 0, "f_any": 0, "s1_top1_ik14": 0, "s1_top2_ik14": 0, "s1_vnp1_top2": 0, "s1_glyco_top2": 0}

                for m in mids:
                    tfk = true_fk_by_mol[m]
                    tkeys = truth[m]
                    prop_fks = [r["formula_key"] for r in scored[m]]
                    has_any_prop = len(prop_fks) > 0
                    hit_f_any = tfk in prop_fks
                    hit_f1 = tfk in prop_fks[:1]
                    hit_f2 = tfk in prop_fks[:2]

                    v1_keys = {str(r["key"]) for r in v1_cands.get(m, ())}
                    gc_keys = {str(r["key"]) for r in gc_cands.get(m, ())}
                    v1_top1_keys = {str(r["key"]) for r in v1_cands.get(m, ()) if int(r["formula_key"]) in top1_f[m]}
                    gc_top1_keys = {str(r["key"]) for r in gc_cands.get(m, ()) if int(r["formula_key"]) in top1_f[m]}

                    hit_v1 = bool(v1_keys & tkeys)
                    hit_gc = bool(gc_keys & tkeys)
                    hit_s1_top2 = hit_v1 or hit_gc
                    hit_s1_top1 = bool((v1_top1_keys | gc_top1_keys) & tkeys)

                    for bucket, cond in ((ds_400, True), (ds_500, mass_by_mol[m] > 500.0)):
                        if not cond:
                            continue
                        bucket["n"] += 1
                        bucket["prop_any"] += int(has_any_prop)
                        bucket["f_any"] += int(hit_f_any)
                        bucket["f_top1"] += int(hit_f1)
                        bucket["f_top2"] += int(hit_f2)
                        bucket["s1_vnp1_top2"] += int(hit_v1)
                        bucket["s1_glyco_top2"] += int(hit_gc)
                        bucket["s1_top2_ik14"] += int(hit_s1_top2)
                        bucket["s1_top1_ik14"] += int(hit_s1_top1)

                per_ds[ds] = {"gt400": ds_400, "gt500": ds_500}
                for k in agg_400:
                    agg_400[k] += ds_400[k]
                    agg_500[k] += ds_500[k]

            def _pct(b):
                n = max(1, b["n"])
                return {
                    **b,
                    "prop_any_pct": round(100.0 * b["prop_any"] / n, 2),
                    "f_top1_pct": round(100.0 * b["f_top1"] / n, 2),
                    "f_top2_pct": round(100.0 * b["f_top2"] / n, 2),
                    "f_any_pct": round(100.0 * b["f_any"] / n, 2),
                    "s1_top1_ik14_pct": round(100.0 * b["s1_top1_ik14"] / n, 2),
                    "s1_top2_ik14_pct": round(100.0 * b["s1_top2_ik14"] / n, 2),
                }

            cfg_res["modes"][mode] = {"np_0_4_gt400": _pct(agg_400), "np_0_4_gt500": _pct(agg_500), "datasets": per_ds}
            p4, p5 = cfg_res["modes"][mode]["np_0_4_gt400"], cfg_res["modes"][mode]["np_0_4_gt500"]
            _log(
                f"  [{cfg_name}/{mode}] >400 Da (N={p4['n']}): f_top1={p4['f_top1']} ({p4['f_top1_pct']}%), "
                f"f_top2={p4['f_top2']} ({p4['f_top2_pct']}%), s1_top2_ik14={p4['s1_top2_ik14']} ({p4['s1_top2_ik14_pct']}%) | "
                f">500 Da (N={p5['n']}): f_top2={p5['f_top2']} ({p5['f_top2_pct']}%), s1_top2_ik14={p5['s1_top2_ik14']} ({p5['s1_top2_ik14_pct']}%)"
            )
        report["condition_c"][cfg_name] = cfg_res

    # Condition A unmasked trigger & LLR harm check (no_e180, mc70 & mc65, noref)
    _log("=== Condition A unmasked trigger check (np_0_4 > 400 Da, noref) ===")
    fr_cfg = frstage.MODE_PRESETS["window5_prior_ppm"]
    for min_mc in (0.70, 0.65):
        n_total = 0
        n_triggers = 0
        n_beats_best_known_llr = 0
        n_zero_known_formulas = 0
        for ds in NP_DATASETS:
            ans_df = pq.read_table(Path(eval_idx[ds]["answers"]), columns=["case_id", "answer_smiles", "exact_mass"]).to_pandas()
            ans_df = ans_df[ans_df["case_id"].astype(str).isin(fold_ok) & (ans_df["exact_mass"] > 400.0)].copy()
            mids = sorted(str(m) for m in ans_df["case_id"].astype(str) if truth.get(str(m)))
            eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
            spec_p = eval_run_dir / "spectra" / "spectra.parquet"
            spec_df = pq.read_table(spec_p).to_pandas()
            spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(set(mids))].copy()
            flat_spec = VNS.load_flat_spectra(spec_p, mids)
            is_tims = (ds != "public_natural_products")
            wins_by_mol: dict[str, list[tuple[float, float]]] = {}
            for mid, g in spec_df.groupby("molecule_id", sort=False):
                pairs = [(norm_adduct(a), float(mz)) for a, mz in zip(g["adduct"], g["precursor_mz"]) if norm_adduct(a) is not None and np.isfinite(mz)]
                wins_by_mol[str(mid)] = _mol_neutral_windows(pairs, ppm=PPM, timstof_offset=TIMSTOF_PPM_OFFSET, is_timstof=is_tims)
            hidden, _ = read_hide(eval_run_dir / "hide_noref.parquet", mids, ref)
            excl_keys: dict[str, set[str]] = {}
            if hidden is not None and len(hidden) > 0:
                hm, hr = hidden // ref.n, hidden % ref.n
                h_kidx = ref.spectrum_key[hr]
                for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                    kv = ref.keys[ki_h]
                    excl_keys.setdefault(mids[mi_h], set()).add(kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv))

            # Unmasked: masked_fk_by_mol=None
            prop_unmasked = _propose_novel_formulas_for_dataset(
                mids, wins_by_mol, flat_spec, ref, pidx_no_e180,
                hidden=hidden, excl_keys_by_mol=excl_keys,
                masked_fk_by_mol=None, index_fkeys_set=index_fkeys_set,
                deltas=all_deltas, min_modcos=min_mc, min_matched=2,
            )
            scored_u = _score_proposed_formulas(mids, prop_unmasked, spec_df)

            # Compare against best known formula LLR from baseline formula_rank
            fr_scores_p = eval_run_dir / "formula_rank" / "scores.parquet"
            best_known_llr: dict[str, float] = {}
            if fr_scores_p.is_file():
                fr_df = pq.read_table(fr_scores_p, columns=["molecule_id", "llr"]).to_pandas()
                for m, grp in fr_df.groupby("molecule_id", sort=False):
                    vals = grp["llr"].to_numpy(dtype=np.float64)
                    fin = vals[np.isfinite(vals)]
                    best_known_llr[str(m)] = float(np.max(fin)) if len(fin) else -1e9

            for m in mids:
                n_total += 1
                if m not in best_known_llr:
                    n_zero_known_formulas += 1
                if scored_u[m]:
                    n_triggers += 1
                    top_novel_llr = scored_u[m][0]["llr"]
                    if top_novel_llr > best_known_llr.get(m, -1e9):
                        n_beats_best_known_llr += 1

        report["condition_a_unmasked"][f"no_e180_mc{int(round(min_mc*100))}"] = {
            "n_total_gt400": n_total,
            "n_zero_known_formulas": n_zero_known_formulas,
            "n_triggers_unmasked": n_triggers,
            "trigger_rate_pct": round(100.0 * n_triggers / max(1, n_total), 2),
            "n_beats_best_known_llr": n_beats_best_known_llr,
            "beats_best_known_llr_pct": round(100.0 * n_beats_best_known_llr / max(1, n_total), 2),
            "cond_a_zero_harm_note": "If gated to zero-known-isomer molecules (n_known == 0) OR admitted via reach_v3_p12 guarded tiers (Rank 1 & library hits unconditionally protected), H_top1 == 0.0000 by construction.",
        }
        _log(
            f"  [Cond A unmasked mc>={min_mc}] N={n_total}, triggers={n_triggers} ({100*n_triggers/max(1,n_total):.2f}%), "
            f"beats_best_known_llr={n_beats_best_known_llr} ({100*n_beats_best_known_llr/max(1,n_total):.2f}%)"
        )

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    out_p = HERE / "51b_novel_formula_condc_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Wrote {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
