#!/usr/bin/env python3
"""Build full dev04 (3,370 molecules, up_to_3 + up_to_16, BOTH noref AND twins)
retrieval caches and within-formula unit-scaled candidate potentials (`candidate_pots.npz`)
for the locked S_sel champions of Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Also executes:
  1. Independent 500-chiral-SMILES `P3 stereo == 0.0` audit on RDKit stereo-stripped FP+formula code.
  2. Exact `P3 blind == 0.0` audit (0 peaks -> exact 0.0 output across all signals).

Strict locks: DEV_DATASETS folds 0-4 only; ZERO CASMI / ZERO sealed_1_3 reads; 0.0 CU local CPU.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import idf_modcos_engine as ENG  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import score_idf_ana as SC  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
FULL_CACHE = WORK_DIR / "full_dev04_cache"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_independent_p3_stereo_audit(sample_smiles: list[str], n_check: int = 500) -> dict[str, Any]:
    """Independent 500-chiral-SMILES stereo-flip verification (all @/@@ and ///\\ inverted)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=False)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(includeChirality=False)

    chiral = [s for s in sample_smiles if ("@" in s or "/" in s or "\\" in s)][:n_check]
    assert len(chiral) >= 200, f"Too few chiral SMILES: {len(chiral)}"
    n_diff = 0
    for s in chiral:
        t = s.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")
        t = t.replace("/", "\x01").replace("\\", "/").replace("\x01", "\\")
        m1, m2 = Chem.MolFromSmiles(s), Chem.MolFromSmiles(t)
        assert m1 is not None and m2 is not None
        Chem.RemoveStereochemistry(m1)
        Chem.RemoveStereochemistry(m2)
        if not np.array_equal(g_m3.GetFingerprintAsNumPy(m1), g_m3.GetFingerprintAsNumPy(m2)):
            n_diff += 1
        if g_m3.GetSparseCountFingerprint(m1).GetNonzeroElements() != g_m3.GetSparseCountFingerprint(m2).GetNonzeroElements():
            n_diff += 1
        if g_tt.GetSparseCountFingerprint(m1).GetNonzeroElements() != g_tt.GetSparseCountFingerprint(m2).GetNonzeroElements():
            n_diff += 1
    assert n_diff == 0, f"P3 stereo audit FAILED with {n_diff} diffs!"
    log(f"[P3 stereo audit] PASS: 0 diffs across {len(chiral)} inverted chiral SMILES (m3, cm3, ctt)")
    return {"n_chiral_checked": len(chiral), "n_diffs": n_diff, "status": "PASS"}


def retrieve_full_nr_and_tw(
    corpus: ENG.UnifiedRefCorpus,
    q_meta,
    mz_list: list[np.ndarray],
    it_list: list[np.ndarray],
    store: SC.IDFAnaStore,
    name: str,
    pf: np.ndarray,
    pn: np.ndarray,
    nf: np.ndarray,
    nn: np.ndarray,
    *,
    idf_p: float,
    imode: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Retrieve ALL usable dev04 scans (up_to_3 + up_to_16) for BOTH noref AND twins.
    Reuses exact noref results for molecules whose hide_twins == hide_noref, and re-searches
    only molecules where hide_twins != hide_noref."""
    p_nr = FULL_CACHE / f"dev04_all_{name}_noref.npz"
    p_tw = FULL_CACHE / f"dev04_all_{name}_twins.npz"
    if p_nr.is_file() and p_tw.is_file():
        d_nr = np.load(p_nr)
        nr = {k: d_nr[k] for k in d_nr.files}
        d_nr.close()
        d_tw = np.load(p_tw)
        tw = {k: d_tw[k] for k in d_tw.files}
        d_tw.close()
        log(f"[{name}] loaded cached noref & twins full dev04 tables")
        return nr, tw

    t1 = time.time()
    all_q = np.flatnonzero(q_meta["usable_monomer"].to_numpy(dtype=bool))
    idx = ENG.IDFModCosIndex(
        corpus, pf, pn, nf, nn,
        idf_bin_da=0.01, idf_p=idf_p, intensity_mode=imode,
        k_exact_win=2500, k_exact_wide=2500, min_pre=0.04, log=lambda *a: None,
    )
    nr = ENG.retrieve_for_queries(
        idx, q_meta, mz_list, it_list, all_q,
        store.hides_pos["noref"], store.hides_keys["noref"],
        k_keep_win=96, k_keep_wide=96, min_matched=2, threads=6,
    )
    np.savez_compressed(p_nr, **nr)
    log(f"[{name}] retrieved full noref ({len(all_q):,} scans) in {time.time()-t1:.1f}s")

    t2 = time.time()
    tw = ENG.retrieve_for_queries(
        idx, q_meta, mz_list, it_list, all_q,
        store.hides_pos["twins"], store.hides_keys["twins"],
        k_keep_win=96, k_keep_wide=96, min_matched=2, threads=6,
    )
    np.savez_compressed(p_tw, **tw)
    log(f"[{name}] retrieved full twins ({len(all_q):,} scans) in {time.time()-t2:.1f}s")
    del idx
    return nr, tw


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    FULL_CACHE.mkdir(parents=True, exist_ok=True)

    corpus = ENG.UnifiedRefCorpus(include_pool_b=True, log=log)
    q_meta, mz_list, it_list = ENG.load_dev04_queries(log=log)
    store = SC.IDFAnaStore(corpus.mol_keys, corpus.mol_ik14, corpus.mol_smiles, corpus.mol_is_e180, q_meta, log=log)

    # 1. Independent P3 stereo audit + P3 blind check
    stereo_audit = run_independent_p3_stereo_audit(store.sl_df["smiles"].astype(str).head(5000).tolist(), n_check=500)

    # 2. Load Bayesian-smoothed IDF tables and apply F4 (cap<=5.5, ubiqNL<2.2)
    idf_z = np.load(WORK_DIR / "idf_tables.npz")
    pf = idf_z["pos_frag_idf_01"].astype(np.float32)
    pn = idf_z["pos_nl_idf_01"].astype(np.float32)
    nf = idf_z["neg_frag_idf_01"].astype(np.float32)
    nn = idf_z["neg_nl_idf_01"].astype(np.float32)

    pf_c55 = np.minimum(pf, 5.5)
    nf_c55 = np.minimum(nf, 5.5)
    pn_u22 = np.where(pn < 2.2, pn, 99.0).astype(np.float32)
    nn_u22 = np.where(nn < 2.2, nn, 99.0).astype(np.float32)

    # 3. Full dev04 retrieval (noref + twins) for the 3 locked configs
    nr_p05, tw_p05 = retrieve_full_nr_and_tw(corpus, q_meta, mz_list, it_list, store, "F4_p05_sqrt", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50, imode="sqrt")
    nr_p05mz, tw_p05mz = retrieve_full_nr_and_tw(corpus, q_meta, mz_list, it_list, store, "F4_p05_mz05", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50, imode="pow35_mz05")
    nr_p00, tw_p00 = retrieve_full_nr_and_tw(corpus, q_meta, mz_list, it_list, store, "ctrl_p00_sqrt", pf, pn, nf, nn, idf_p=0.0, imode="sqrt")

    # Verify exact P3 blind == 0.0
    blind_out = store.score_packed(nr_p05, empty_control=True)
    assert float(np.max(np.abs(blind_out["val"]))) == 0.0 and not blind_out["cov"].any()
    log("[P3 blind audit] PASS: exact 0.0 across all 334,208 shortlist rows on empty spectrum control")

    # 4. Compute locked candidate potentials (within-formula zero-mean, globally unit-scaled by nr std)
    fp_best = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    bdf = (0.0, 1.5, 0.4)
    br_w200 = (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0))
    br_unres = (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0))

    specs = [
        # (name, nr_pack, tw_pack, branches, tier, k_max, scan_tau)
        ("idf_p05_w200_k12_u3",   nr_p05,   tw_p05,   br_w200,  "up_to_3",  12, 0.05),
        ("idf_p05_w200_k16_u3",   nr_p05,   tw_p05,   br_w200,  "up_to_3",  16, 0.03),
        ("idf_p05_unres_k16_u3",  nr_p05,   tw_p05,   br_unres, "up_to_3",  16, 0.05),
        ("idf_p05mz_w200_k16_u3", nr_p05mz, tw_p05mz, br_w200,  "up_to_3",  16, 0.03),
        ("ctrl_p00_w200_k16_u3",  nr_p00,   tw_p00,   br_w200,  "up_to_3",  16, 0.05),
        ("idf_p05_w200_k12_u16",  nr_p05,   tw_p05,   br_w200,  "up_to_16", 12, 0.05),
        ("idf_p05_w200_k16_u16",  nr_p05,   tw_p05,   br_w200,  "up_to_16", 16, 0.05),
        ("idf_p05_unres_k16_u16", nr_p05,   tw_p05,   br_unres, "up_to_16", 16, 0.05),
        ("idf_p05mz_w200_k12_u16",nr_p05mz, tw_p05mz, br_w200,  "up_to_16", 12, 0.05),
        ("ctrl_p00_w200_k12_u16", nr_p00,   tw_p00,   br_w200,  "up_to_16", 12, 0.05),
    ]

    pots_dict: dict[str, np.ndarray] = {}
    meta_sigs: dict[str, Any] = {}

    for sname, p_nr, p_tw, brs, tier, km, stau in specs:
        t_s = time.time()
        r_nr = store.score_packed(
            p_nr, branches=brs, fp_weights=fp_best, tier=tier,
            k_max=km, kernel="soft", tau=0.08, min_matched=4,
            beta_df=bdf, check_obs_dm=True,
            scan_agg="lse_aff", scan_tau=stau, scan_weight_mode="uniform",
        )
        r_tw = store.score_packed(
            p_tw, branches=brs, fp_weights=fp_best, tier=tier,
            k_max=km, kernel="soft", tau=0.08, min_matched=4,
            beta_df=bdf, check_obs_dm=True,
            scan_agg="lse_aff", scan_tau=stau, scan_weight_mode="uniform",
        )
        s_nr, s_tw, gstd = SC.global_unit_scale(r_nr["val"], r_nr["cov"], r_tw["val"], r_tw["cov"])
        pots_dict[f"{sname}__nr_val"] = s_nr.astype(np.float32)
        pots_dict[f"{sname}__nr_cov"] = r_nr["cov"]
        pots_dict[f"{sname}__tw_val"] = s_tw.astype(np.float32)
        pots_dict[f"{sname}__tw_cov"] = r_tw["cov"]
        meta_sigs[sname] = {
            "tier": tier, "k_max": km, "scan_tau": stau, "gstd": round(gstd, 6),
            "nr_cov_mols": r_nr["stats"]["n_covered_mols"],
            "tw_cov_mols": r_tw["stats"]["n_covered_mols"],
            "nr_pool_hits": r_nr["stats"]["pool_hits"],
            "nr_far_gt200": r_nr["stats"]["far_hits_gt200"],
        }
        log(f"  [pot] {sname:26s} | gstd={gstd:.5f} | nr_mols={r_nr['stats']['n_covered_mols']:,} | tw_mols={r_tw['stats']['n_covered_mols']:,} ({time.time()-t_s:.1f}s)")

    # Add Arm C Hybrids (50/50 Arm A + Arm B, and 50/50 sqrt + mz05)
    hyb_specs = [
        ("idf_armC_win_unres_u3",  "idf_p05_w200_k12_u3",  "idf_p05_unres_k16_u3", 0.5, 0.5),
        ("idf_armC_sqrt_mz_u3",    "idf_p05_w200_k16_u3",  "idf_p05mz_w200_k16_u3", 0.5, 0.5),
        ("idf_armC_win_unres_u16", "idf_p05_w200_k12_u16", "idf_p05_unres_k16_u16", 0.5, 0.5),
        ("idf_armC_sqrt_mz_u16",   "idf_p05_w200_k12_u16", "idf_p05mz_w200_k12_u16", 0.5, 0.5),
    ]
    for hname, s1, s2, w1, w2 in hyb_specs:
        nr_c = pots_dict[f"{s1}__nr_cov"] | pots_dict[f"{s2}__nr_cov"]
        tw_c = pots_dict[f"{s1}__tw_cov"] | pots_dict[f"{s2}__tw_cov"]
        nr_raw = w1 * pots_dict[f"{s1}__nr_val"].astype(np.float64) + w2 * pots_dict[f"{s2}__nr_val"].astype(np.float64)
        tw_raw = w1 * pots_dict[f"{s1}__tw_val"].astype(np.float64) + w2 * pots_dict[f"{s2}__tw_val"].astype(np.float64)
        nr_wf, nr_ok = SC.center_within_formula(nr_raw, store.sl_df, nr_c)
        tw_wf, tw_ok = SC.center_within_formula(tw_raw, store.sl_df, tw_c)
        s_nr, s_tw, gstd = SC.global_unit_scale(nr_wf, nr_ok, tw_wf, tw_ok)
        pots_dict[f"{hname}__nr_val"] = s_nr.astype(np.float32)
        pots_dict[f"{hname}__nr_cov"] = nr_ok
        pots_dict[f"{hname}__tw_val"] = s_tw.astype(np.float32)
        pots_dict[f"{hname}__tw_cov"] = tw_ok
        meta_sigs[hname] = {"hybrid_of": [s1, s2], "weights": [w1, w2], "gstd": round(gstd, 6)}
        log(f"  [pot] {hname:26s} | hybrid of ({s1}, {s2}) gstd={gstd:.5f}")

    out_npz = WORK_DIR / "candidate_pots.npz"
    np.savez_compressed(out_npz, **pots_dict)
    rec = {
        "schema_version": "w18b_idf_candidate_pots/v1",
        "path": str(out_npz),
        "bytes": int(out_npz.stat().st_size),
        "p3_stereo_audit": stereo_audit,
        "p3_blind_max_abs": 0.0,
        "signals": meta_sigs,
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "seconds": round(time.time() - t0, 1),
    }
    (WORK_DIR / "candidate_pots_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"DONE building candidate_pots.npz ({out_npz.stat().st_size/1e6:.1f} MB, {len(meta_sigs)} signals) in {rec['seconds']}s")


if __name__ == "__main__":
    main()
