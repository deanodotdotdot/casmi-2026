"""Unit tests for Track 1 (0-CU Forensic ML/DL Audit Fixes 1-7).

Covers:
  - Fix 2: bounded non-negative evidence fitting (`fit.fit_evidence(..., non_negative=True)`),
           `--loss-weight-floor 0.0`, and `--fragment-rules-v2` (aldehyde SMARTS, inner sugars,
           PAIR_MAX_HEAVY=90, MAX_PEAKS=80 / FLOOR=0.005) + bit-exact legacy defaults.
  - Fix 3: `--ranker-combine zscore_mean` (removes std skew, exact 0% shrinkage, bit-exact `mean`).
  - Fix 4: shortlist `--shortlist-annotated-quota`, independent `--npobt-before-shortlist`,
           and GLACIER `prepare_dedup()` FP32 parity `< 1e-5`.
  - Fix 5: `--e180-library-policy` (`off` | `exclude` | `high_gate`) per-row cutoff & min_matched.
  - Fix 6: `--glacier-neg-null-energy` (`35ev` | `merge204060` | `match`) and
           `--glacier-ion-loss-mode` (`legacy` | `keep_formate_mh` | `precursor_only`).
  - Fix 7: pure-NumPy Level-2 `meta_reranker.py` zero-identity guard, zero-shrinkage lock,
           offline JSON round-trip across Linear / JSON-Tree GBDT / Residual MLP, and XGBoost export parity.
  - Runtime hygiene: zero `pipeline.results` imports in runtime modules, bit-exact bare defaults,
                     and `kaggle_upload.py` / `notebook.py` wiring.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank import (
    combiner,
    fit as ir_fit,
    fragments,
    meta_reranker as MR,
    score,
    scorers,
    shortlist,
    simulated,
    stage,
)
from pipeline.paths import INPUTS

GLACIER_V2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"


# ---------------------------------------------------------------------------------------------------
# Fix 2: Bounded non-negative evidence fit, loss_weight_floor, and fragments.py rules_v2
# ---------------------------------------------------------------------------------------------------

def test_fit_evidence_non_negative_prevents_negative_loss_weight():
    import pandas as pd

    rng = np.random.default_rng(7)
    n_mol, k = 30, 8
    mol = np.repeat(np.arange(n_mol, dtype=np.int64), k)
    ans_idx = np.arange(0, n_mol * k, k, dtype=np.int64)
    ans_mask = np.zeros(n_mol * k, dtype=bool)
    ans_mask[ans_idx] = True
    base = rng.normal(0.0, 0.5, size=n_mol * k)
    good = rng.normal(0.0, 0.5, size=n_mol * k) + np.where(ans_mask, 1.2, 0.0)
    # Deliberately anti-correlated loss feature that unconstrained MLE gives a negative weight
    anti_loss = rng.normal(0.0, 0.5, size=n_mol * k) - np.where(ans_mask, 0.9, 0.0)
    seg = ans_idx.copy()
    lens = np.full(n_mol, k, dtype=np.int64)
    wt = np.full(n_mol, 1.0 / n_mol, dtype=np.float64)

    # 1. Direct Candidates.maximise with bounds
    X = np.column_stack([good, anti_loss])
    r_free = ir_fit.Candidates.maximise(X, base, ans_idx, seg, lens, wt, bounds=None)
    r_nn = ir_fit.Candidates.maximise(X, base, ans_idx, seg, lens, wt, bounds=[(0.0, None), (0.0, None)])
    assert float(r_free.x[1]) < -0.1
    assert float(r_nn.x[1]) >= 0.0
    assert float(r_nn.x[0]) > 0.0

    # 2. fit_evidence(s, ("f", "l"), non_negative=True) end-to-end
    df_ev = pd.DataFrame({
        "dataset": ["enveda"] * len(mol),
        "molecule_id": [f"m{int(i):03d}" for i in mol],
        "is_answer": ans_mask,
        "score": base,
        "frag": good,
        "loss": anti_loss,
    })
    w_free = ir_fit.fit_evidence(df_ev, ("f", "l"), non_negative=False)
    w_nn = ir_fit.fit_evidence(df_ev, ("f", "l"), non_negative=True)
    assert w_free["l"] < -0.1
    assert w_nn["l"] >= 0.0
    assert w_nn["f"] > 0.0


def test_loss_weight_floor_clamps_negative_l_without_touching_defaults():
    set_name = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
    cfg_default = combiner.configure(set_name, ["m0"], score.Q, log=lambda *a: None)
    assert cfg_default.weights["loss"] < 0.0
    assert "loss" in cfg_default.scorers
    assert "frag" in cfg_default.scorers

    cfg_clamped = combiner.configure(set_name, ["m0"], score.Q, log=lambda *a: None, loss_weight_floor=0.0)
    assert cfg_clamped.weights["loss"] == 0.0
    assert "loss" not in cfg_clamped.scorers
    assert "frag" in cfg_clamped.scorers
    assert cfg_clamped.weights["frag"] == cfg_default.weights["frag"]
    assert cfg_clamped.weights["glacier"] == cfg_default.weights["glacier"]
    assert cfg_clamped.info["loss_weight_floor"] == 0.0


def test_fragments_rules_v2_aldehyde_inner_sugar_large_np_and_legacy_invariance():
    from rdkit import Chem

    # 1. Aldehyde carbonyl SMARTS: vanillin & benzaldehyde gain carbonyl in v2; acids/esters/amides stay 0
    idx_carbonyl = fragments.GROUPS.index("carbonyl")
    for smi, want_v1, want_v2 in [
        ("COc1cc(C=O)ccc1O", 0, 1),          # vanillin (aldehyde)
        ("O=Cc1ccccc1", 0, 1),               # benzaldehyde (aldehyde)
        ("CC(=O)C", 1, 1),                   # acetone (ketone)
        ("CC(=O)O", 0, 0),                   # acetic acid (NOT carbonyl)
        ("CC(=O)OC", 0, 0),                  # methyl acetate (NOT carbonyl)
        ("CC(=O)N", 0, 0),                   # acetamide (NOT carbonyl)
    ]:
        s1 = fragments.structure(smi, rules_v2=False)
        s2 = fragments.structure(smi, rules_v2=True)
        assert int(s1.groups[idx_carbonyl]) == want_v1, f"v1 mismatch on {smi}"
        assert int(s2.groups[idx_carbonyl]) == want_v2, f"v2 mismatch on {smi}"

    # 2. Inner sugar in rutin (glucose + rhamnose): v1 detects rhamnose only, v2 detects BOTH;
    #    O-methylated (3-O-methyl-glucoside) and O-acylated (6-O-acetyl-glucoside) sugars must NOT be tagged as unsubstituted hexose!
    rutin = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
    mol_rutin = Chem.MolFromSmiles(rutin)
    assert fragments._sugars(mol_rutin, rules_v2=False) == {"hexose": 0, "deoxyhexose": 1, "pentose": 0, "uronic": 0}
    assert fragments._sugars(mol_rutin, rules_v2=True) == {"hexose": 1, "deoxyhexose": 1, "pentose": 0, "uronic": 0}

    o_me_glc = Chem.MolFromSmiles("COc1ccccc1OC1OC(CO)C(O)C(OC)C1O")  # 3-O-methyl-glucoside (176.068 Da, NOT 162.053)
    o_ac_glc = Chem.MolFromSmiles("CC(=O)OCC1OC(Oc2ccccc2)C(O)C(O)C1O")  # 6-O-acetyl-glucoside (204.063 Da, NOT 162.053)
    assert fragments._sugars(o_me_glc, rules_v2=True) == {"hexose": 0, "deoxyhexose": 0, "pentose": 0, "uronic": 0}
    assert fragments._sugars(o_ac_glc, rules_v2=True) == {"hexose": 0, "deoxyhexose": 0, "pentose": 0, "uronic": 0}

    # 3. >60 heavy atom NP (72 heavy atoms): v1 skips pair cuts, v2 includes kind-3 pair cuts
    big_np = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)OC1CC2CCC1C2"
    b1 = fragments.structure(big_np, rules_v2=False)
    b2 = fragments.structure(big_np, rules_v2=True)
    assert int((b1.frag_kind == 3).sum()) == 0
    assert int((b2.frag_kind == 3).sum()) > 0

    # 4. Spectrum peak floor / cap: v1 caps at 40 & floor 0.01; v2 caps at 80 & floor 0.005
    mzs = np.linspace(60.0, 250.0, 100)
    its = np.linspace(0.006, 1.0, 100)
    sp1 = fragments.spectrum_of(mzs, its, 300.0, "[M+H]+", rules_v2=False)
    sp2 = fragments.spectrum_of(mzs, its, 300.0, "[M+H]+", rules_v2=True)
    assert len(sp1.mz) == 40
    assert len(sp2.mz) == 80


# ---------------------------------------------------------------------------------------------------
# Fix 3: --ranker-combine zscore_mean (removes std skew, exact 0% spectral shrinkage)
# ---------------------------------------------------------------------------------------------------

def test_ranker_combine_zscore_mean_zero_shrinkage_and_removes_std_skew():
    mol = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    # Checkpoint A has 3x the std of Checkpoint B; they disagree on candidate 0 vs 1 of mol 0
    p_a = np.array([0.60, 0.30, 0.10, 0.00, 0.50, 0.40, 0.20, np.nan])
    p_b = np.array([0.00, 0.15, 0.05, 0.02, 0.10, 0.25, 0.05, 0.02])

    # Legacy mean: bit-for-bit identical to np.mean
    m_out = scorers.combine_checkpoint_cosines([p_a, p_b], mol, mode="mean")
    np.testing.assert_array_equal(m_out, np.mean(np.stack([p_a, p_b], axis=0), axis=0))

    # zscore_mean: preserves NaN mask, exact per-mol mean and std (0% shrinkage), and restores B's vote
    z_out = scorers.combine_checkpoint_cosines([p_a, p_b], mol, mode="zscore_mean")
    assert np.isnan(z_out[-1])
    for mi in (0, 1):
        mask = (mol == mi) & np.isfinite(m_out)
        assert abs(float(np.mean(z_out[mask])) - float(np.mean(m_out[mask]))) < 1e-12
        assert abs(float(np.std(z_out[mask], ddof=1)) - float(np.std(m_out[mask], ddof=1))) < 1e-12
    # On mol 0, candidate 1 has the highest B z-score and second-highest A z-score -> rises relative to legacy mean
    assert (z_out[1] - z_out[0]) > (m_out[1] - m_out[0])

    # Combiner wiring check
    set_name = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
    cfg = combiner.configure(set_name, ["m0"], score.Q, log=lambda *a: None, ranker_combine="zscore_mean")
    assert cfg.ranker["ranker_combine"] == "zscore_mean"
    with pytest.raises(ValueError, match="multi-checkpoint"):
        combiner.configure("ranker", ["m0"], score.Q, log=lambda *a: None, ranker_combine="zscore_mean")


# ---------------------------------------------------------------------------------------------------
# Fix 4: Shortlist annotated quota, independent npobt_before_shortlist, & GLACIER dedup parity < 1e-5
# ---------------------------------------------------------------------------------------------------

def test_shortlist_annotated_quota_union_and_independent_npobt():
    # Molecule 0 has 10 candidates: 6 PubChem-only with highest scores, 4 annotated with lower scores
    mol = np.zeros(10, dtype=np.int64)
    sc = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    fr = np.ones(10, dtype=np.int64)
    ann = np.array([False, False, False, False, False, False, True, True, True, True])

    base_sl = shortlist.rows(mol, sc, fr, n=4)
    np.testing.assert_array_equal(base_sl, np.array([0, 1, 2, 3]))

    # With annotated_quota=2: union of top-4 overall {0,1,2,3} and top-2 annotated {6,7}
    q_sl = shortlist.rows(mol, sc, fr, n=4, annotated=ann, annotated_quota=2)
    np.testing.assert_array_equal(q_sl, np.array([0, 1, 2, 3, 6, 7]))

    # Independent npflag_before_shortlist vs npobt_before_shortlist in combiner.configure
    set_name = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
    cfg = combiner.configure(
        set_name, ["m0"], score.Q, log=lambda *a: None,
        npflag_before_shortlist=False, npobt_before_shortlist=True, shortlist_annotated_quota=50,
    )
    assert cfg.info["npflag_before_shortlist"] is False
    assert cfg.info["npobt_before_shortlist"] is True
    assert cfg.shortlist_annotated_quota == 50


@pytest.mark.skipif(not GLACIER_V2_POS.is_file(), reason="GLACIER v2 pos checkpoint not installed")
def test_glacier_prepare_dedup_exact_fp32_parity():
    import torch
    from pipeline.glacier import merge_rows, strongest, timstof

    model = timstof.load_checkpoint(GLACIER_V2_POS, threads=2, device="cpu")
    smis = [timstof.simulable_smiles("COc1cc(C=O)ccc1O", "[M+H]+"), timstof.simulable_smiles("CC(=O)Oc1ccccc1C(=O)O", "[M+H]+")]
    feats = [timstof.features_of(s) for s in smis]
    energies = [20.0, 40.0, 60.0]
    rep_f = [f for f in feats for _ in energies]
    rep_e = [e for _ in feats for e in energies]
    rep_a = ["[M+H]+"] * len(rep_f)
    rep_i = ["timsTOF"] * len(rep_f)
    mol_idx = [i for i in range(len(feats)) for _ in energies]
    ii = model.inten_instruments
    upper, nbins = float(model.upper_limit), int(model.num_bins)

    def _run(b):
        timstof.validate_batch_indices(b, model)
        with torch.inference_mode():
            pred = model.forward(
                b["graphormer"], b["num_atoms"], b["adducts"], b["collision_engs"],
                root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                instruments=b["instruments"], inten_instruments=b.get("inten_instruments"),
                is_timstof=b.get("is_timstof"), unique_graphormer=b.get("unique_graphormer"),
                mol_idx=b.get("mol_idx"), fast_inference=(b.get("unique_graphormer") is not None),
            )
            res = model._assemble_spec_frag(pred, b["adduct_mass_shifts"])
        return [strongest(*merge_rows(res["spec"][j].numpy()[:, 0], res["spec"][j].numpy()[:, 1], upper, nbins))
                for j in range(len(b["collision_engs"]))]

    out_full = _run(timstof.prepare(rep_f, rep_e, rep_a, rep_i, inten_instruments=ii))
    b_ded = timstof.prepare_dedup(feats, mol_idx, rep_e, rep_a, rep_i, inten_instruments=ii)
    # Blocker 1 regression test: to_device() must memoize shared dicts/tensors (zero duplicate copies/H2D transfers!)
    b_dev = timstof.to_device(b_ded, "cpu")
    assert b_dev["graphormer"] is b_dev["unique_graphormer"]
    for k in b_dev["graphormer"]:
        assert b_dev["graphormer"][k] is b_dev["unique_graphormer"][k]

    out_dedup = _run(b_dev)
    max_diff = 0.0
    for p1, p2 in zip(out_full, out_dedup):
        d1 = {round(float(m), 4): float(v) for m, v in zip(p1[0], p1[1])}
        d2 = {round(float(m), 4): float(v) for m, v in zip(p2[0], p2[1])}
        max_diff = max(max_diff, max((abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2)), default=0.0))
    assert max_diff < 1e-5, f"GLACIER dedup FP32 parity violated: max_diff={max_diff}"


# ---------------------------------------------------------------------------------------------------
# Fix 5: e180 library policy (`off` vs `exclude` vs `high_gate`)
# ---------------------------------------------------------------------------------------------------

def test_e180_high_gate_per_row_cutoff_and_min_matched():
    # Candidate 0: real NP, sim=0.75 -> promoted under both scalar 0.70 and high_gate
    # Candidate 1: e180-only, sim=0.82 -> promoted under off, NOT promoted under high_gate (0.90)
    # Candidate 2: e180-only, sim=0.94 -> promoted under high_gate (0.90)
    mol = np.array([0, 0, 0], dtype=np.int64)
    sc = np.array([1.0, 2.0, 0.5])
    fr = np.array([1, 1, 1], dtype=np.int64)
    lib = np.array([0.75, 0.82, 0.94])
    e180 = np.array([False, True, True])

    perm_off, prom_off = score.order(mol, sc, fr, lib, cutoff=0.70)
    assert prom_off.tolist() == [True, True, True]
    assert perm_off.tolist() == [2, 1, 0]

    cut_hg = np.where(e180, 0.90, 0.70)
    perm_hg, prom_hg = score.order(mol, sc, fr, lib, cutoff=cut_hg)
    assert prom_hg.tolist() == [True, False, True]
    assert perm_hg.tolist() == [2, 0, 1]

    # Verify _pair_metric per-pair min_matched_peaks shrinks an e180 pair with 2 matched peaks when mm=4,
    # while leaving a real-NP pair with 2 matched peaks unshrunk when mm=2.
    qmz = np.array([100.0, 150.0], dtype=np.float64)
    qit = np.array([0.5, 0.5], dtype=np.float64)
    qoff = np.array([0, 2], dtype=np.int64)
    qprec = np.array([250.0], dtype=np.float64)
    q_idx = np.array([0, 0], dtype=np.int64)
    r_idx = np.array([0, 0], dtype=np.int64)
    sim_arr = stage._pair_metric(
        q_idx, r_idx, qmz, qit, qoff, qprec, qmz, qit, qoff, qprec,
        metric="entropy", below_precursor=1.5, min_precursor=False,
        min_matched_peaks=np.array([2, 4], dtype=np.int64),
    )
    assert np.isclose(sim_arr[0], 1.0, atol=1e-6)
    assert np.isclose(sim_arr[1], 0.5, atol=1e-6)  # 2 / 4 coverage shrinkage


# ---------------------------------------------------------------------------------------------------
# Fix 6: Negative Null-CE policy & ION_LOSS clipping modes
# ---------------------------------------------------------------------------------------------------

def test_glacier_neg_null_energy_and_ion_loss_modes(tmp_path: Path):
    # Synthetic spectra parquet with a negative null-CE spectrum and a formate adduct spectrum
    spec_path = tmp_path / "spectra.parquet"
    # Precursor m/z 300.0 for [M+CH2O2-H]- -> [M-H]- sits at 300 - 46.005479 = 253.9945
    t = pa.table({
        "molecule_id": ["m0", "m1"],
        "adduct": ["[M-H]-", "[M+CH2O2-H]-"],
        "precursor_mz": [250.0, 300.0],
        "ms2_mzs": [[100.0, 150.0], [100.0, 254.0]],
        "ms2_normalized_intensities": [[0.5, 0.5], [0.4, 0.6]],
        "collision_energy_ev": [None, 35.0],
        "instrument_type": ["timsTOF", "timsTOF"],
    })
    pq.write_table(t, spec_path)

    # 1. Negative null-CE default stays legacy 35ev; opt-in merge204060 & match route to (20, 40, 60)
    q_leg, _ = simulated.query_spectra_routed(
        spec_path, ["m0", "m1"], null_policy="merge204060", energy_match=True, neg_mode="adduct_energy"
    )
    q_m246, _ = simulated.query_spectra_routed(
        spec_path, ["m0", "m1"], null_policy="35ev", energy_match=True, neg_mode="adduct_energy", neg_null_policy="merge204060"
    )
    q_match, _ = simulated.query_spectra_routed(
        spec_path, ["m0", "m1"], null_policy="merge204060", energy_match=True, neg_mode="adduct_energy", neg_null_policy="match"
    )
    assert [e for e, _ in q_leg[0][0][5]] == [35.0]
    assert [e for e, _ in q_m246[0][0][5]] == [20.0, 40.0, 60.0]
    assert [e for e, _ in q_match[0][0][5]] == [20.0, 40.0, 60.0]

    # 2. ION_LOSS clipping on formate [M+CH2O2-H]-: legacy drops peak at 254.0; keep_formate_mh keeps it!
    q_keep, _ = simulated.query_spectra_routed(
        spec_path, ["m0", "m1"], null_policy="35ev", energy_match=True, neg_mode="adduct_energy", ion_loss_mode="keep_formate_mh"
    )
    assert len(q_leg[1][0][1]) == 1  # only 100.0 kept in legacy
    assert len(q_keep[1][0][1]) == 2  # both 100.0 and 254.0 kept in keep_formate_mh


# ---------------------------------------------------------------------------------------------------
# Fix 7: Pure-NumPy Level-2 Meta-Reranker (zero-identity, zero-shrinkage, JSON round-trip, XGB parity)
# ---------------------------------------------------------------------------------------------------

def test_meta_reranker_zero_identity_guard_and_pure_numpy_imports():
    # Forbidden columns must raise ValueError
    for bad_col in ("smiles", "annotated", "np_score", "in_coconut", "pmid_count", "prior", "is_answer", "fold", "candidate_key"):
        with pytest.raises(ValueError, match="Forbidden"):
            MR.validate_feature_names(["rk_A_z", bad_col])

    # Importing meta_reranker in a fresh interpreter must NOT pull torch, sklearn, xgboost, or pipeline.results
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); import pipeline.isomer_rank.meta_reranker; "
        "bad = [m for m in ('torch', 'sklearn', 'xgboost', 'lightgbm', 'pipeline.results') if m in sys.modules]; "
        "assert not bad, f'unexpected runtime imports: {bad}'"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_meta_reranker_zero_shrinkage_json_roundtrip_and_xgb_tree_parity(tmp_path: Path):
    rng = np.random.default_rng(123)
    n_mol, k = 12, 15
    mol_sl = np.repeat(np.arange(n_mol, dtype=np.int64), k)
    n = len(mol_sl)
    rk_parts = {
        "A_ema": rng.normal(0.4, 0.15, size=n),
        "B_ema": rng.normal(0.2, 0.05, size=n),
        "sim67": rng.normal(0.4, 0.14, size=n),
        "final30B": rng.normal(0.35, 0.12, size=n),
    }
    gl = rng.uniform(0.1, 0.9, size=n)
    gl[mol_sl == 2] = np.nan  # NaN-safe molecule (e.g. [M+Na]+)
    fl1 = rng.normal(0.5, 0.2, size=n)
    fl2 = rng.normal(0.5, 0.2, size=n)
    ice = rng.uniform(0.1, 0.8, size=n)
    base_sp = 5.0 * rk_parts["A_ema"] + 3.0 * np.nan_to_num(gl, nan=0.0)
    regimes = ["pos_mh"] * n_mol
    regimes[2] = "pos_na_k"

    X, fnames = MR.build_meta_features(
        mol_short=mol_sl, n_molecules=n_mol, ranker_parts=rk_parts,
        ranker_names=("A_ema", "B_ema", "sim67", "final30B"),
        glacier_hybrid=gl, glacier_rich={"glacier_cos": gl, "glacier_ent": gl, "glacier_fwd_cov": gl, "glacier_rev_miss": 1.0 - gl},
        flare_v1=fl1, flare_v2=fl2, frag=rng.normal(0, 1, n), loss=rng.normal(0, 1, n),
        ana=rng.normal(0, 1, n), iceberg=ice,
        formula_llr=rng.normal(0, 2, n), formula_key=np.ones(n, dtype=np.uint64),
        regimes=regimes, include_rich_glacier=True, include_library=False,
    )
    assert X.shape == (n, len(fnames))
    assert np.isfinite(X).all()

    # Test 1: calibrated_linear_vp exact 0% shrinkage + shortlist mean preservation + JSON round-trip
    w = rng.normal(0.0, 0.2, size=len(fnames))
    raw_lin = X @ w
    t_std, g_ren, _ = MR.compute_variance_lock(raw_lin, base_sp, mol_sl, n_mol, regimes)
    cfg_lin = {
        "format_version": MR.FORMAT_VERSION,
        "family": "calibrated_linear_vp",
        "feature_names": fnames,
        "ranker_names": ["A_ema", "B_ema", "sim67", "final30B"],
        "scaler_mean": np.zeros(len(fnames)).tolist(),
        "scaler_std": np.ones(len(fnames)).tolist(),
        "linear_weights": w.tolist(),
        "target_spectral_std": t_std,
        "global_renorm": g_ren,
        "preserve_shortlist_mean": True,
    }
    p_lin = tmp_path / "lin.json"
    sha = MR.save_config(cfg_lin, p_lin)
    loaded, got_sha = MR.load_config(p_lin, expected_sha256=sha)
    assert got_sha == sha
    new_sp_all, st_all = MR.apply_meta_reranker(loaded, mol_sl, n_mol, X, fnames, base_sp, regimes)
    assert abs(st_all["shrinkage_pct"]) < 0.05
    wc = np.zeros(n_mol, dtype=bool)
    wc[5] = True  # molecule without cosine stays untouched
    new_sp, _ = MR.apply_meta_reranker(loaded, mol_sl, n_mol, X, fnames, base_sp, regimes, without_cosine=wc)
    np.testing.assert_array_equal(new_sp[mol_sl == 5], base_sp[mol_sl == 5])
    # Shortlist mean preserved for every reranked molecule
    for mi in range(n_mol):
        assert abs(float(np.mean(new_sp[mol_sl == mi])) - float(np.mean(base_sp[mol_sl == mi]))) < 1e-10

    # Test 2: XGBoost JSON tree export exact parity (< 1e-5) + residual_gbdt_vp JSON round-trip
    xgb = pytest.importorskip("xgboost")
    y = np.zeros(n, dtype=np.float32)
    y[::k] = 1.0
    rk = xgb.XGBRanker(objective="rank:pairwise", max_depth=2, n_estimators=10, min_child_weight=5, learning_rate=0.1, random_state=0)
    rk.fit(X, y, qid=mol_sl)
    trees = MR.export_xgboost_trees(rk.get_booster())
    xgb_pred = rk.predict(X, output_margin=True)
    np_pred = MR.eval_json_trees(trees, X)
    assert float(np.max(np.abs(xgb_pred - np_pred))) < 1e-5

    raw_g = base_sp + 0.3 * np_pred
    t_std2, g_ren2, _ = MR.compute_variance_lock(raw_g, base_sp, mol_sl, n_mol, regimes)
    cfg_g = {
        **cfg_lin,
        "family": "residual_gbdt_vp",
        "linear_weights": np.zeros(len(fnames)).tolist(),
        "use_base_backbone": True,
        "backbone_weight": 1.0,
        "residual_alpha": 0.3,
        "trees": trees,
        "target_spectral_std": t_std2,
        "global_renorm": g_ren2,
    }
    p_g = tmp_path / "gbdt.json"
    MR.save_config(cfg_g, p_g)
    loaded_g, _ = MR.load_config(p_g)
    new_sp_g, st_g = MR.apply_meta_reranker(loaded_g, mol_sl, n_mol, X, fnames, base_sp, regimes)
    assert abs(st_g["shrinkage_pct"]) < 0.05
    assert np.isfinite(new_sp_g).all()


# ---------------------------------------------------------------------------------------------------
# Deployment & runtime hygiene checks (zero pipeline.results imports in code.zip, notebook wiring)
# ---------------------------------------------------------------------------------------------------

def test_runtime_code_has_zero_pipeline_results_imports_and_notebook_wiring():
    from pipeline.deploy import kaggle_upload as ku

    # 1. Zero runtime imports of pipeline.results in core runtime pipeline modules packaged into code.zip
    core_dirs = (
        ROOT / "pipeline" / "isomer_rank",
        ROOT / "pipeline" / "glacier",
        ROOT / "pipeline" / "formula",
        ROOT / "pipeline" / "formula_rank",
        ROOT / "pipeline" / "formula_to_isomer",
        ROOT / "pipeline" / "spectra",
        ROOT / "clean",
    )
    runtime_files = [f for d in core_dirs for f in d.rglob("*.py")] + [ROOT / "pipeline" / "run.py", ROOT / "pipeline" / "submission.py"]
    offenders = []
    for path in runtime_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("pipeline.results"):
                        offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("pipeline.results"):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}:{mod}")
    assert not offenders, f"Runtime module(s) import pipeline.results: {offenders}"

    # 2. notebook_source patches new opt-in flags cleanly and keeps defaults untouched
    src_bare = ku.notebook_source(None)
    assert "LOSS_WEIGHT_FLOOR = None" in src_bare
    assert "RANKER_COMBINE = None" in src_bare
    assert "META_RERANKER = None" in src_bare

    src_opt = ku.notebook_source(
        None,
        stack_options={
            "library_mode": "fragment_max",
            "loss_weight_floor": 0.0,
            "fragment_rules_v2": True,
            "ranker_combine": "zscore_mean",
            "shortlist_annotated_quota": 100,
            "glacier_neg": "s3_neg_v2.pt",
            "glacier_neg_mode": "adduct_energy",
            "glacier_batch_size": 64,
            "glacier_neg_null_energy": "merge204060",
            "glacier_ion_loss_mode": "keep_formate_mh",
            "e180_exclude_keys": "e180_only_keys.npy",
            "e180_library_policy": "high_gate",
            "meta_reranker": "meta_reranker.json",
        },
    )
    assert "LOSS_WEIGHT_FLOOR = 0.0" in src_opt
    assert "FRAGMENT_RULES_V2 = True" in src_opt
    assert "RANKER_COMBINE = 'zscore_mean'" in src_opt
    assert "SHORTLIST_ANNOTATED_QUOTA = 100" in src_opt
    assert "GLACIER_BATCH_SIZE = 64" in src_opt
    assert "GLACIER_NEG_NULL_ENERGY = 'merge204060'" in src_opt
    assert "GLACIER_ION_LOSS_MODE = 'keep_formate_mh'" in src_opt
    assert "E180_LIBRARY_POLICY = 'high_gate'" in src_opt
    assert "META_RERANKER = 'meta_reranker.json'" in src_opt


def test_meta_reranker_inf_adversarial_inputs_stay_finite():
    """Blocker 2 regression test: +inf and -inf feature inputs must never poison features or predictions with NaN."""
    mol_sl = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    n_mol = 2
    rk_parts = {
        "A_ema": np.array([0.4, np.inf, 0.1, -np.inf, 0.2, 0.3]),
        "B_ema": np.array([0.1, 0.2, -np.inf, 0.5, np.inf, 0.2]),
    }
    gl = np.array([np.inf, 0.5, 0.2, 0.3, -np.inf, np.nan])
    gl_rich = {
        "glacier_cos": gl,
        "glacier_ent": np.array([0.4, -np.inf, 0.2, np.inf, 0.1, 0.3]),
        "glacier_fwd_cov": gl,
        "glacier_rev_miss": gl,
    }
    X, fnames = MR.build_meta_features(
        mol_short=mol_sl,
        n_molecules=n_mol,
        ranker_parts=rk_parts,
        ranker_names=("A_ema", "B_ema"),
        glacier_hybrid=gl,
        glacier_rich=gl_rich,
        flare_v1=np.array([np.inf, 0.2, 0.1, 0.3, -np.inf, 0.4]),
        flare_v2=np.array([0.1, -np.inf, 0.3, 0.2, 0.4, np.inf]),
        frag=np.array([np.inf, 0.1, -np.inf, 0.2, 0.3, 0.0]),
        loss=np.array([-np.inf, 0.2, np.inf, 0.1, 0.0, 0.3]),
        ana=np.array([0.2, np.inf, 0.1, -np.inf, 0.3, 0.0]),
        iceberg=gl,
        formula_llr=np.array([np.inf, -1.0, -2.0, -np.inf, -0.5, -1.5]),
        formula_key=np.array([1, 1, 2, 1, 2, 2], dtype=np.uint64),
        regimes=["pos_mh", "neg_mh"],
        include_rich_glacier=True,
        include_library=False,
    )
    assert np.isfinite(X).all(), "build_meta_features emitted non-finite values on +/-inf inputs"
    cfg = MR.validate_config({
        "format_version": MR.FORMAT_VERSION,
        "family": "calibrated_linear_vp",
        "feature_names": fnames,
        "ranker_names": ["A_ema", "B_ema"],
        "scaler_mean": np.zeros(len(fnames)).tolist(),
        "scaler_std": np.ones(len(fnames)).tolist(),
        "linear_weights": np.full(len(fnames), 0.05).tolist(),
        "use_base_backbone": True,
        "backbone_weight": 1.0,
        "target_spectral_std": 1.0,
        "global_renorm": 1.0,
        "preserve_shortlist_mean": True,
    })
    base_sp = np.array([1.0, np.inf, -1.0, 0.5, -np.inf, 0.2])
    new_sp, _ = MR.apply_meta_reranker(cfg, mol_sl, n_mol, X, fnames, base_sp, regimes=["pos_mh", "neg_mh"])
    assert np.isfinite(new_sp).all(), "apply_meta_reranker emitted non-finite values on +/-inf inputs"


def test_kaggle_upload_validate_stack_options_guards():
    """W3 & W4 regression tests: incompatible stack combinations and None choice values must fail fast."""
    from pipeline.deploy import kaggle_upload as ku

    w_formula = ku.notebook_set("formula-only")
    w_single_rk = ku.notebook_set("ranker")
    w_ens4 = ku.notebook_set("ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable")

    # 1. None for non-None-default choice keys rejected
    with pytest.raises(SystemExit):
        ku.validate_stack_options({"library_mode": None})
    with pytest.raises(SystemExit):
        ku.validate_stack_options({"glacier_ion_loss_mode": None})

    # 2. --glacier-neg-null-energy requires --glacier-neg
    with pytest.raises(SystemExit):
        ku.validate_stack_options({"glacier_neg_null_energy": "merge204060"}, weights_block=w_ens4)

    # 3. --e180-library-policy high_gate requires fragment_max or continuous (not legacy)
    with pytest.raises(SystemExit):
        ku.validate_stack_options(
            {"e180_exclude_keys": "e180_only_keys.npy", "e180_library_policy": "high_gate", "library_mode": "legacy"},
            weights_block=w_ens4,
        )

    # 4. --meta-reranker incompatible with library_mode="continuous"
    with pytest.raises(SystemExit):
        ku.validate_stack_options(
            {"meta_reranker": "meta_reranker.json", "library_mode": "continuous"},
            weights_block=w_ens4,
        )

    # 5. Weight-set compatibility checks on formula-only & single-checkpoint ranker
    for bad_opt in (
        {"meta_reranker": "meta_reranker.json"},
        {"shortlist_annotated_quota": 50},
        {"npobt_before_shortlist": True},
        {"fragment_rules_v2": True},
        {"loss_weight_floor": 0.0},
    ):
        with pytest.raises(SystemExit):
            ku.validate_stack_options(bad_opt, weights_block=w_formula)

    with pytest.raises(SystemExit):
        ku.validate_stack_options({"ranker_combine": "zscore_mean"}, weights_block=w_single_rk)

    # 6. Valid locked S4 stack passes cleanly on ens4
    ok_s4 = ku.validate_stack_options(
        {
            "library_mode": "fragment_max",
            "e180_exclude_keys": "e180_only_keys.npy",
            "e180_library_policy": "high_gate",
            "e180_high_gate_cutoff": 0.90,
            "e180_high_gate_min_matched": 4,
            "loss_weight_floor": 0.0,
            "fragment_rules_v2": True,
            "ranker_combine": "zscore_mean",
            "npflag_before_shortlist": True,
            "npobt_before_shortlist": True,
            "glacier_batch_size": 64,
        },
        weights_block=w_ens4,
    )
    assert ok_s4["e180_library_policy"] == "high_gate"
    assert ok_s4["ranker_combine"] == "zscore_mean"
    assert ok_s4["fragment_rules_v2"] is True
