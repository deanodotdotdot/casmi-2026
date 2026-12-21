"""Part D1 Audit: Negative-mode, [M+NH4]+, [M+CH2O2-H]-, and cross-adduct parent grounding
in `virtual_np_grounded.py` (and `mmp_edit_gen.py` Mode B, which delegates to it).

Measures on exact `is_dev04` (`enveda_0_4` n=168, `timsbench` n=17, `public_natural_products` n=844):
  1. Exact `not_generated` Condition B misses outside the shipped `live` pool.
  2. Oracle parent availability in `RefParentIndex` (strictly honoring `hide_noref` / `hide_twins`
     and `excluded_parent_keys_by_mol = del_map`) for both VNG (curated 1-step) and MMP v1 Mode B.
  3. Exact disjoint Stage-1 Condition B IK14 rescues from:
     - D1a: Expanded same-polarity cross-adduct map (bidirectional pos & neg)
     - D1b: Adduct-aware precursor stripping (strip `[M-H]-` in formate/acetate/chloride adducts,
            strip `[M+H]+` in `[M+NH4]+` adducts)
     - D1c: Adduct-shift modified cosine for `[M+Na]+`/`[M+K]+` vs `[M+H]+` (shift by `qprec - rprec`)
     - D1d: Combined D1a + D1b + D1c (both `noref` and `twins`)

Strictly zero CASMI reads; strictly enforces `hide_noref.parquet` and `hide_twins.parquet`.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent

# Adduct neutral-loss offsets relative to the core protonated/deprotonated ion:
# For [M+CH2O2-H]-, [M-H]- is at prec - 46.005479 Da -> strip below (prec - 46.005479 - 17.0) = prec - 63.0
# For [M+C2H4O2-H]-, [M-H]- is at prec - 60.021129 Da -> strip below prec - 77.0
# For [M+Cl]-, [M-H]- is at prec - 35.976678 Da -> strip below prec - 53.0
# For [M+NH4]+, [M+H]+ is at prec - 17.026549 Da -> strip below prec - 34.0
ADDUCT_EXTRA_STRIP_DA: dict[str, float] = {
    "[M+CH2O2-H]-": 46.0055,
    "[M+C2H4O2-H]-": 60.0211,
    "[M+Cl]-": 35.9767,
    "[M+NH4]+": 17.0265,
}

# Expanded same-polarity cross-adduct compatibility (bidirectional)
EXPANDED_COMPAT_SAME_POL: dict[str, tuple[str, ...]] = {
    "[M+H]+": ("[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"),
    "[M+NH4]+": ("[M+H]+", "[M-H2O+H]+"),
    "[M-H2O+H]+": ("[M+H]+", "[M+NH4]+", "[M-2H2O+H]+"),
    "[M-2H2O+H]+": ("[M+H]+", "[M-H2O+H]+"),
    "[M-H]-": ("[M+CH2O2-H]-", "[M+Cl]-", "[M+C2H4O2-H]-", "[M-H2O-H]-"),
    "[M+CH2O2-H]-": ("[M-H]-", "[M+Cl]-", "[M+C2H4O2-H]-"),
    "[M+Cl]-": ("[M-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-"),
    "[M+C2H4O2-H]-": ("[M-H]-", "[M+CH2O2-H]-"),
    "[M-H2O-H]-": ("[M-H]-",),
}

# Adduct-mass-shifted compatibility (charge carrier differs, e.g., Na+/K+ vs H+):
# Fragment ions retaining the charge carrier shift by (m_adduct_q - m_adduct_r) + delta_mass = qprec - rprec
# (while neutral-loss fragments keeping H+ shift by delta_mass).
ALKALI_COMPAT: dict[str, tuple[str, ...]] = {
    "[M+Na]+": ("[M+H]+", "[M+K]+", "[M+NH4]+"),
    "[M+K]+": ("[M+H]+", "[M+Na]+", "[M+NH4]+"),
    "[M+H]+": ("[M+Na]+", "[M+K]+"),
}


def find_grounded_parents_d1(
    mol_ids: list[str],
    mol_top_formulas: dict[str, list[int]],
    spectra: dict[str, Any],
    ref: Reference,
    parent_index: VNG.RefParentIndex,
    *,
    hidden: np.ndarray | None = None,
    excluded_parent_keys_by_mol: dict[str, set[str]] | None = None,
    deltas: tuple[tuple[int, ...], ...] = VNG.UNIQUE_DELTAS,
    max_parents_per_mol: int = 12,
    min_modcos: float = 0.25,
    min_matched_peaks: int = 2,
    use_expanded_same_pol: bool = False,
    use_adduct_strip: bool = False,
    use_alkali_shift: bool = False,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generalized parent grounding supporting D1a (expanded same-polarity adducts),
    D1b (adduct-aware precursor stripping), and D1c (alkali adduct mass-shift cosine)."""
    t0 = time.time()
    n_mol = len(mol_ids)
    smol = np.asarray(spectra["mol"], np.int64)
    n_qspec = len(smol)
    qprec_raw = np.asarray(spectra["precursor_mz"], np.float64)
    q_adducts = list(spectra["adduct"])

    if use_adduct_strip:
        qprec_eff = np.array(
            [qprec_raw[i] - ADDUCT_EXTRA_STRIP_DA.get(q_adducts[i], 0.0) for i in range(n_qspec)],
            dtype=np.float64,
        )
    else:
        qprec_eff = qprec_raw

    # Precompute effective ref precursor_mz if adduct strip is on
    if use_adduct_strip:
        adduct_inv = {v: k for k, v in ref.adduct_code.items()}
        strip_by_code = np.zeros(max(ref.adduct_code.values()) + 1, dtype=np.float64)
        for code, name in adduct_inv.items():
            strip_by_code[code] = ADDUCT_EXTRA_STRIP_DA.get(name, 0.0)
        rprec_eff = ref.spectrum_precursor_mz - strip_by_code[ref.spectrum_adduct]
    else:
        rprec_eff = ref.spectrum_precursor_mz

    acode = np.array([ref.adduct_code.get(a, -1) for a in q_adducts], np.int64)

    spec_order = np.argsort(smol, kind="stable")
    spec_per = np.bincount(smol, minlength=n_mol) if n_qspec else np.zeros(n_mol, np.int64)
    spec_first = np.r_[0, np.cumsum(spec_per)][:-1]

    cand_mol: list[int] = []
    cand_tfk: list[int] = []
    cand_didx: list[int] = []
    cand_prow: list[int] = []
    delta_list = list(deltas)
    delta_arr_mass = np.array(
        [VNG.DELTA_MASSES.get(d, float(np.asarray(d, dtype=np.float64) @ rules.MASSES)) for d in delta_list],
        np.float64,
    )

    for mi, mid in enumerate(mol_ids):
        if spec_per[mi] == 0:
            continue
        fkeys = mol_top_formulas.get(str(mid), ())
        if not fkeys:
            continue
        seen_mol_pfk: set[tuple[int, int, int]] = set()
        excl_pkeys = excluded_parent_keys_by_mol.get(str(mid), ()) if excluded_parent_keys_by_mol else ()
        for tfk in fkeys:
            tfk_i = int(tfk)
            t_counts = rules.unpack_keys([tfk_i])[0]
            for di, d in enumerate(delta_list):
                pfk = VNG.parent_formula_key(t_counts, d)
                if pfk is None:
                    continue
                a, b = parent_index.span(pfk)
                if b <= a:
                    continue
                for prow in range(a, b):
                    if excl_pkeys and parent_index.keys[prow] in excl_pkeys:
                        continue
                    key_id = (tfk_i, di, prow)
                    if key_id in seen_mol_pfk:
                        continue
                    seen_mol_pfk.add(key_id)
                    cand_mol.append(mi)
                    cand_tfk.append(tfk_i)
                    cand_didx.append(di)
                    cand_prow.append(prow)

    n_cands = len(cand_mol)
    if n_cands == 0:
        return {str(m): [] for m in mol_ids}, {"reference_pairs_scored": 0, "seconds": round(time.time() - t0, 2)}

    c_mol = np.asarray(cand_mol, np.int64)
    c_tfk = np.asarray(cand_tfk, np.uint64)
    c_didx = np.asarray(cand_didx, np.int64)
    c_prow = np.asarray(cand_prow, np.int64)
    c_rkidx = parent_index.ref_key_idx[c_prow]

    k = spec_per[c_mol]
    tot_cs = int(k.sum())
    base_cand = np.repeat(np.arange(n_cands, dtype=np.int64), k)
    base_qspec = spec_order[
        np.repeat(spec_first[c_mol], k) + (np.arange(tot_cs, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k))
    ]

    def _expand(ic: np.ndarray, iq: np.ndarray, ref_acodes: np.ndarray):
        valid = ref_acodes >= 0
        if not np.any(valid):
            z = np.zeros(0, np.int64)
            return z, z, z
        ic, iq, ref_acodes = ic[valid], iq[valid], ref_acodes[valid]
        start, stop = ref.groups(c_rkidx[ic], ref_acodes)
        has = stop > start
        ic, iq, start, stop = ic[has], iq[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            z = np.zeros(0, np.int64)
            return z, z, z
        pi = np.repeat(np.arange(len(ic), dtype=np.int64), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum()), dtype=np.int64) - np.repeat(np.cumsum(m) - m, m))
        pc_arr = ic[pi]
        pq_arr = iq[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(c_mol[pc_arr] * ref.n + pr, hidden)
            pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
        return pc_arr, pq_arr, pr

    all_c_list: list[np.ndarray] = []
    all_q_list: list[np.ndarray] = []
    all_r_list: list[np.ndarray] = []
    all_dmz_list: list[np.ndarray] = []

    # 1. Exact adduct matches
    ec, eq, er = _expand(base_cand, base_qspec, acode[base_qspec])
    if len(er):
        all_c_list.append(ec)
        all_q_list.append(eq)
        all_r_list.append(er)
        all_dmz_list.append(delta_arr_mass[c_didx[ec]])

    # 2. Same-polarity cross-adduct matches
    compat_map = EXPANDED_COMPAT_SAME_POL if use_expanded_same_pol else {k: (v,) for k, v in LM.COMPATIBLE_ADDUCTS.items()}
    max_targets = max((len(v) for v in compat_map.values()), default=0)
    for slot in range(max_targets):
        slot_codes = np.array(
            [
                ref.adduct_code.get(compat_map[a][slot], -1) if (a in compat_map and slot < len(compat_map[a])) else -1
                for a in q_adducts
            ],
            np.int64,
        )
        cc, cq, cr = _expand(base_cand, base_qspec, slot_codes[base_qspec])
        if len(cr):
            all_c_list.append(cc)
            all_q_list.append(cq)
            all_r_list.append(cr)
            all_dmz_list.append(delta_arr_mass[c_didx[cc]])

    # 3. Alkali cross-adduct matches (use precursor_mz difference = delta_mass + delta_adduct)
    if use_alkali_shift:
        max_alk = max((len(v) for v in ALKALI_COMPAT.values()), default=0)
        for slot in range(max_alk):
            slot_codes = np.array(
                [
                    ref.adduct_code.get(ALKALI_COMPAT[a][slot], -1) if (a in ALKALI_COMPAT and slot < len(ALKALI_COMPAT[a])) else -1
                    for a in q_adducts
                ],
                np.int64,
            )
            ac, aq, ar = _expand(base_cand, base_qspec, slot_codes[base_qspec])
            if len(ar):
                all_c_list.append(ac)
                all_q_list.append(aq)
                all_r_list.append(ar)
                # Use qprec_raw - ref.spectrum_precursor_mz so Na+/K+ shift is captured
                all_dmz_list.append(qprec_raw[aq] - ref.spectrum_precursor_mz[ar])

    if not all_r_list:
        return {str(m): [] for m in mol_ids}, {"reference_pairs_scored": 0, "seconds": round(time.time() - t0, 2)}

    all_c = np.concatenate(all_c_list)
    all_q = np.concatenate(all_q_list)
    all_r = np.concatenate(all_r_list)
    dmz_pairs = np.concatenate(all_dmz_list)

    scores, matches = VNG.pair_modified_cosines(
        all_q,
        all_r,
        dmz_pairs,
        spectra["mz"],
        spectra["it"],
        spectra["off"],
        qprec_eff,
        ref.peak_mz,
        ref.peak_intensity,
        ref.spectrum_peak_starts,
        rprec_eff,
        tol=tol,
        below_precursor=below_precursor,
        min_matched_peaks=min_matched_peaks,
    )

    best_cand_score = np.zeros(n_cands, np.float64)
    best_cand_match = np.zeros(n_cands, np.int32)
    np.maximum.at(best_cand_score, all_c, scores)
    pass_idx = np.flatnonzero(best_cand_score >= min_modcos)
    if len(pass_idx) > 0:
        pass_mask = np.isin(all_c, pass_idx)
        pc_p = all_c[pass_mask]
        sc_p = scores[pass_mask]
        mp_p = matches[pass_mask]
        is_best = np.abs(sc_p - best_cand_score[pc_p]) <= 1e-12
        np.maximum.at(best_cand_match, pc_p[is_best], mp_p[is_best])

    by_mol: dict[str, list[dict[str, Any]]] = {str(m): [] for m in mol_ids}
    grouped: dict[int, list[tuple[float, int, int, int, int]]] = defaultdict(list)
    for ci in pass_idx:
        grouped[int(c_mol[ci])].append(
            (float(best_cand_score[ci]), int(best_cand_match[ci]), int(c_tfk[ci]), int(c_didx[ci]), int(c_prow[ci]))
        )

    for mi, rows in grouped.items():
        rows.sort(key=lambda x: (-x[0], -x[1], parent_index.keys[x[4]]))
        mid = str(mol_ids[mi])
        out_list: list[dict[str, Any]] = []
        seen_pk_tfk: set[tuple[str, int, int]] = set()
        for sc, mp, tfk, di, prow in rows:
            pk = parent_index.keys[prow]
            sig = (pk, tfk, di)
            if sig in seen_pk_tfk:
                continue
            seen_pk_tfk.add(sig)
            out_list.append({
                "target_fkey": int(tfk),
                "delta": delta_list[di],
                "delta_mass": float(delta_arr_mass[di]),
                "parent_key": pk,
                "parent_smiles": parent_index.smiles[prow],
                "parent_is_np": bool(parent_index.is_np[prow]),
                "modcos": round(float(sc), 6),
                "n_matched": int(mp),
            })
            if len(out_list) >= max_parents_per_mol:
                break
        by_mol[mid] = out_list

    return by_mol, {
        "reference_pairs_scored": int(len(all_r)),
        "molecules_with_grounded_parent": int(sum(1 for v in by_mol.values() if v)),
        "seconds": round(time.time() - t0, 2),
    }


def _eval_rescues_on_subset(
    target_mids: list[str],
    top2_by_mol: dict[str, list[int]],
    flat_spec: dict[str, Any],
    ref: Reference,
    pidx: VNG.RefParentIndex,
    idx: Index,
    lib_v1: MEG.MMPLibrary,
    hidden: np.ndarray,
    del_map: dict[str, set[str]],
    *,
    use_expanded_same_pol: bool,
    use_adduct_strip: bool,
    use_alkali_shift: bool,
) -> dict[str, Any]:
    """Run VNG (1-step curated) + MMP v1 Mode B with specified D1 grounding flags on `target_mids`."""
    # VNG 1-step (same caps as WideStage1Config: max_parents=16, min_modcos=0.25, max_virtual=24)
    p_vng, st_vng = find_grounded_parents_d1(
        target_mids, top2_by_mol, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=del_map,
        deltas=VNG.UNIQUE_DELTAS, max_parents_per_mol=16, min_modcos=0.25,
        use_expanded_same_pol=use_expanded_same_pol,
        use_adduct_strip=use_adduct_strip,
        use_alkali_shift=use_alkali_shift,
    )
    vng_cands, _ = VNG.generate_grounded_virtual_candidates(
        p_vng, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=48, processes=4
    )

    # MMP v1 Mode B (top_n_deltas=120, max_parents=12, min_modcos=0.45)
    active_deltas = tuple(lib_v1.nonzero_deltas[:120])
    p_mmp_raw, st_mmp = find_grounded_parents_d1(
        target_mids, top2_by_mol, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=del_map,
        deltas=active_deltas, max_parents_per_mol=12, min_modcos=0.45,
        use_expanded_same_pol=use_expanded_same_pol,
        use_adduct_strip=use_adduct_strip,
        use_alkali_shift=use_alkali_shift,
    )
    p_mmp = {
        mid: [
            {
                "parent_key": str(p["parent_key"]),
                "parent_smiles": str(p["parent_smiles"]),
                "target_formula_key": int(p["target_fkey"]),
                "delta": tuple(int(x) for x in p["delta"]),
                "parent_modcos": round(float(p["modcos"]), 4),
                "matched_peaks": int(p["n_matched"]),
            }
            for p in p_mmp_raw.get(mid, ())
        ]
        for mid in target_mids
    }
    mmp_cands, _ = MEG.generate_mmp_parent_edits(
        p_mmp, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_parent=8
    )

    vng_hits: list[str] = []
    mmp_hits: list[str] = []
    union_hits: list[str] = []
    n_vng_cands = 0
    n_mmp_cands = 0
    for mid in target_mids:
        tset = del_map[mid]
        vc = vng_cands.get(mid, ())
        mc = mmp_cands.get(mid, ())
        n_vng_cands += len(vc)
        n_mmp_cands += len(mc)
        vh = any(str(r["key"]) in tset for r in vc)
        mh = any(str(r["key"]) in tset for r in mc)
        if vh:
            vng_hits.append(mid)
        if mh:
            mmp_hits.append(mid)
        if vh or mh:
            union_hits.append(mid)

    return {
        "n_target": len(target_mids),
        "vng_hits": vng_hits,
        "mmp_hits": mmp_hits,
        "union_hits": union_hits,
        "n_vng_hits": len(vng_hits),
        "n_mmp_hits": len(mmp_hits),
        "n_union_hits": len(union_hits),
        "mean_vng_cands": round(n_vng_cands / max(1, len(target_mids)), 2),
        "mean_mmp_cands": round(n_mmp_cands / max(1, len(target_mids)), 2),
        "vng_pairs_scored": st_vng["reference_pairs_scored"],
        "mmp_pairs_scored": st_mmp["reference_pairs_scored"],
    }


def main() -> None:
    t_all = time.time()
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    cdir = DC.resolve_cube_dir()
    _, mols_df, base, _ = DC.load_cube(cdir, channels=[])
    mols_df = mols_df[mols_df["is_dev04"].astype(bool)].copy()
    truth = J._load_truth_keys(datasets, base=base)

    # Load answer formula_key for exact wrong_formula vs missed_right_formula split
    ans_fk: dict[str, int | None] = {}
    ans_smi: dict[str, str] = {}
    for ds in datasets:
        ans_files = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))
        if ans_files:
            adf = pq.read_table(ans_files[-1]).to_pandas()
            for r in adf.itertuples(index=False):
                mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
                smi = str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or "")
                ans_smi[mid] = smi
                fk = None
                if smi:
                    m = Chem.MolFromSmiles(smi)
                    if m is not None:
                        c = VNG._mol_neutral_counts(m)
                        if c is not None and rules.valid(c.reshape(1, -1))[0]:
                            fk = int(rules.pack_keys(c.reshape(1, -1))[0])
                ans_fk[mid] = fk

    cache_dir = INPUTS / "track2_reach_v2" / "score_cache"
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    pidx = VNG.RefParentIndex(idx, ref)
    lib_v1 = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")

    configs = [
        ("baseline_current", False, False, False),
        ("D1a_expanded_same_pol", True, False, False),
        ("D1b_adduct_strip", False, True, False),
        ("D1ab_same_pol_plus_strip", True, True, False),
        ("D1abc_plus_alkali_shift", True, True, True),
    ]

    results: dict[str, Any] = {"datasets": {}}

    for ds in datasets:
        mids = sorted(mols_df.loc[mols_df["dataset"] == ds, "molecule_id"].astype(str).tolist())
        del_map = {m: set(truth.get(m, set())) for m in mids}
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flat_spec_all = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", mids)

        ds_res: dict[str, Any] = {"n_dev04": len(mids), "modes": {}}

        for mode in ("noref", "twins"):
            rk_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / mode / "ranked.parquet").to_pandas()
            by_m = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}
            top2_by_mol: dict[str, list[int]] = {}
            for mid in mids:
                df = by_m.get(mid, pd.DataFrame())
                df_b = df[~df["key"].astype(str).isin(del_map[mid])] if (not df.empty and del_map[mid]) else df
                fks: list[int] = []
                if not df_b.empty:
                    for fk in df_b["formula_key"].to_numpy(dtype=np.int64):
                        fku = int(np.uint64(fk))
                        if fku not in fks:
                            fks.append(fku)
                        if len(fks) >= 2:
                            break
                top2_by_mol[mid] = fks

            g_wide = json.loads((cache_dir / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            g_gly = json.loads((cache_dir / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            g_mmp = json.loads((cache_dir / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            merged_B = DRS.merge_reach_v2_sources(mids, g_wide["mB"], glyco_by_mol=g_gly["mB"], mmp_by_mol=g_mmp["mB"])

            # Missed outside live pool with right top-2 formula
            missed_live_rf = []
            for mid in mids:
                live_keys = {str(g["key"]) for g in merged_B.get(mid, [])}
                if live_keys & del_map[mid]:
                    continue
                if ans_fk.get(mid) in top2_by_mol.get(mid, []):
                    missed_live_rf.append(mid)

            # Build flat_spec & hidden specifically for missed_live_rf
            flat_sub = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", missed_live_rf)
            hidden_sub, _ = LM.read_hide(er / f"hide_{mode}.parquet", missed_live_rf, ref)

            mode_res: dict[str, Any] = {
                "n_missed_live_right_formula": len(missed_live_rf),
                "missed_mids": missed_live_rf,
                "variants": {},
            }
            base_union: set[str] = set()
            for cname, u_exp, u_strip, u_alk in configs:
                r = _eval_rescues_on_subset(
                    missed_live_rf, top2_by_mol, flat_sub, ref, pidx, idx, lib_v1,
                    hidden_sub, del_map,
                    use_expanded_same_pol=u_exp,
                    use_adduct_strip=u_strip,
                    use_alkali_shift=u_alk,
                )
                if cname == "baseline_current":
                    base_union = set(r["union_hits"])
                disjoint = sorted(set(r["union_hits"]) - base_union)
                r["disjoint_vs_baseline_current"] = disjoint
                r["n_disjoint_vs_baseline_current"] = len(disjoint)
                mode_res["variants"][cname] = r
                print(
                    f"[{ds} | {mode}] {cname:26s}: union={r['n_union_hits']:3d}/{len(missed_live_rf)} "
                    f"(vng={r['n_vng_hits']:2d}, mmp={r['n_mmp_hits']:2d}), "
                    f"disjoint_new={len(disjoint):2d}, mean_cands={r['mean_vng_cands']:.1f}+{r['mean_mmp_cands']:.1f}"
                )
                if disjoint and ds in ("enveda_natural_products", "timsbench_plant_standards"):
                    print(f"    -> disjoint rescues: {disjoint}")

            ds_res["modes"][mode] = mode_res
        results["datasets"][ds] = ds_res

    results["elapsed_sec"] = round(time.time() - t_all, 1)
    out_path = OUT_DIR / "d1_grounding_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
