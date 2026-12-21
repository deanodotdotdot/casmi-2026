"""Unit, isolation, permutation-invariance, and zero-leakage tests for Track 1C (`batch_delta_net.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.formula import rules
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import score as S


def _make_spectrum(prec_mz: float, peaks: list[tuple[float, float]], sign: int = 1) -> tuple:
    peaks_sorted = sorted(peaks, key=lambda p: p[0])
    mz = np.ascontiguousarray([p[0] for p in peaks_sorted], dtype=np.float64)
    it = np.ascontiguousarray([p[1] for p in peaks_sorted], dtype=np.float64)
    shift = 1.007276 if sign > 0 else -1.007276
    return (mz, it, float(prec_mz), float(prec_mz) - shift, int(sign))


def _methylation_fixture():
    """Two-molecule batch:
    - Anchor B (phenol, C6H6O, neutral mass 94.0419 Da): high-confidence Place-1 candidate.
    - Query A (anisole vs o-cresol, C7H8O, neutral mass 108.0575 Da, Δm = +14.01565 Da = +CH2):
      uncertain between o-cresol (Cc1ccccc1O), anisole (COc1ccccc1), and an aliphatic decoy (C=CC=CC=CCO).
    Spectra share 5 peaks (direct + shifted by +14.01565 Da) with high modified cosine.
    """
    dm = float(rules.MASSES[rules.INDEX["C"]] + 2.0 * rules.MASSES[rules.INDEX["H"]])  # +14.01565 Da
    spec_b = _make_spectrum(
        95.0492,
        [(41.039, 0.4), (55.018, 0.6), (65.039, 1.0), (66.047, 0.8), (77.039, 0.5)],
        sign=1,
    )
    spec_a = _make_spectrum(
        95.0492 + dm,
        [(41.039, 0.4), (55.018 + dm, 0.6), (65.039, 1.0), (66.047 + dm, 0.8), (77.039, 0.5)],
        sign=1,
    )
    mols = ["mol_A", "mol_B"]
    # Candidates: mol_A has 3 same-formula isomers; mol_B has 2 candidates with strong margin
    mol_arr = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    tot = np.array([2.05, 2.00, 1.95, 5.00, 1.00], dtype=np.float64)
    frank = np.array([1, 1, 1, 1, 1], dtype=np.int32)
    smiles = np.array(
        [
            "C=CC=CC=CCO",   # mol_A cand 0: acyclic decoy (different scaffold, low Tanimoto)
            "COc1ccccc1",    # mol_A cand 1: anisole (O-methylation product of phenol!)
            "Cc1ccccc1O",    # mol_A cand 2: o-cresol (C-methylation product of phenol)
            "Oc1ccccc1",     # mol_B cand 0: phenol (confident anchor)
            "CC=CC=CO",      # mol_B cand 1: decoy
        ],
        dtype=object,
    )
    keys = np.array(
        [
            "KEY_DECOY_A",
            "RDOXTESZEPMUJZ",  # anisole InChIKey block 1
            "QWVGKYWNXOOFKN",  # o-cresol InChIKey block 1
            "ISWSIDIOOBJBQZ",  # phenol InChIKey block 1
            "KEY_DECOY_B",
        ],
        dtype=object,
    )
    fk = np.array([101, 101, 101, 202, 202], dtype=np.int64)
    spectra = [[spec_a], [spec_b]]
    return mol_arr, mols, tot, frank, keys, smiles, fk, spectra


def test_config_validation_non_negative_weights():
    with pytest.raises(ValueError, match="w_tan"):
        BDN.DeltaNetConfig(w_tan=-0.1)
    with pytest.raises(ValueError, match="w_struct"):
        BDN.DeltaNetConfig(w_struct=-0.5)
    with pytest.raises(ValueError, match="uniq_penalty"):
        BDN.DeltaNetConfig(uniq_penalty=-1.0)
    with pytest.raises(ValueError, match="sim_mode"):
        BDN.DeltaNetConfig(sim_mode="invalid")
    with pytest.raises(ValueError, match="anchor_mode"):
        BDN.DeltaNetConfig(anchor_mode="invalid")


def test_biosynthetic_delta_smirks_and_scaffold():
    dm_ch2 = float(rules.MASSES[rules.INDEX["C"]] + 2.0 * rules.MASSES[rules.INDEX["H"]])
    deltas = BDN.matching_bio_deltas(dm_ch2, tol_da=0.02)
    ch2 = tuple(1 if e == "C" else (2 if e == "H" else 0) for e in rules.ELEMENTS)
    assert ch2 in deltas

    prods = BDN.smirks_product_keys("Oc1ccccc1", ch2)
    # Anisole (O-methylation of phenol) must be in 1-step SMIRKS products
    assert "RDOXTESZEPMUJZ" in prods
    assert BDN.murcko_scaffold("COc1ccccc1") == BDN.murcko_scaffold("Oc1ccccc1") == "c1ccccc1"
    assert BDN.murcko_scaffold("C=CC=CC=CCO") == ""


def test_strict_batch_isolation_zero_cross_batch_leakage():
    mol_arr, mols, tot, frank, keys, smiles, fk, spectra = _methylation_fixture()
    cfg = BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, sim_mode="modcos", min_sim=0.50)

    # Same batch: mol_A MUST be updated by confident anchor mol_B
    tot_same, info_same = BDN.apply_batch_delta_network(
        mol_arr, 2, mols, tot, frank, keys, smiles, fk, spectra, batch_ids=["B1", "B1"], config=cfg
    )
    assert info_same["n_batches"] == 1
    assert info_same["n_queries_updated"] == 1
    assert not np.allclose(tot_same[:3], tot[:3])
    # Anisole (index 1) must gain more than acyclic decoy (index 0)
    assert (tot_same[1] - tot[1]) > (tot_same[0] - tot[0])

    # Separate batches: ZERO cross-batch leakage!
    tot_iso, info_iso = BDN.apply_batch_delta_network(
        mol_arr, 2, mols, tot, frank, keys, smiles, fk, spectra, batch_ids=["B1", "B2"], config=cfg
    )
    assert info_iso["n_batches"] == 2
    assert info_iso["n_queries_updated"] == 0
    np.testing.assert_array_equal(tot_iso, tot)


def test_confidence_gating_and_query_protection():
    mol_arr, mols, tot, frank, keys, smiles, fk, spectra = _methylation_fixture()
    cfg = BDN.DeltaNetConfig(
        w_tan=1.0, w_struct=0.0, sim_mode="modcos", min_sim=0.50,
        anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, query_max_p1=0.90,
    )

    # Make mol_B uncertain (margin = 0.05) -> must NOT act as anchor!
    tot_low_b = tot.copy()
    tot_low_b[3] = 2.05
    tot_low_b[4] = 2.00
    tot_out, info = BDN.apply_batch_delta_network(
        mol_arr, 2, mols, tot_low_b, frank, keys, smiles, fk, spectra, config=cfg
    )
    assert info["n_anchors"] == 0
    np.testing.assert_array_equal(tot_out, tot_low_b)

    # Make mol_A very confident (p1 > 0.90) -> query_max_p1=0.90 must protect mol_A from moving!
    tot_high_a = tot.copy()
    tot_high_a[0] = 8.00
    tot_high_a[1] = 2.00
    tot_high_a[2] = 1.95
    tot_out2, info2 = BDN.apply_batch_delta_network(
        mol_arr, 2, mols, tot_high_a, frank, keys, smiles, fk, spectra, config=cfg
    )
    np.testing.assert_array_equal(tot_out2[:3], tot_high_a[:3])


def test_permutation_invariance_mols_and_rows():
    mol_arr, mols, tot, frank, keys, smiles, fk, spectra = _methylation_fixture()
    cfg = BDN.DeltaNetConfig(w_tan=1.0, w_struct=0.5, sim_mode="modcos", min_sim=0.50, enable_uniq=True)

    tot_ref, _ = BDN.apply_batch_delta_network(
        mol_arr, 2, mols, tot, frank, keys, smiles, fk, spectra, config=cfg
    )
    ref_map = {(mols[mol_arr[i]], str(keys[i])): float(tot_ref[i]) for i in range(len(tot))}

    # Swap molecule order (mol_B first, mol_A second) AND reverse row order
    mols_p = [mols[1], mols[0]]
    spectra_p = [spectra[1], spectra[0]]
    row_perm = np.array([4, 3, 2, 1, 0], dtype=np.int64)
    mol_map = {0: 1, 1: 0}
    mol_arr_p = np.array([mol_map[int(m)] for m in mol_arr[row_perm]], dtype=np.int32)

    tot_p, _ = BDN.apply_batch_delta_network(
        mol_arr_p, 2, mols_p, tot[row_perm], frank[row_perm], keys[row_perm],
        smiles[row_perm], fk[row_perm], spectra_p, config=cfg
    )
    p_map = {(mols_p[mol_arr_p[i]], str(keys[row_perm][i])): float(tot_p[i]) for i in range(len(tot))}

    for k, v in ref_map.items():
        assert p_map[k] == pytest.approx(v, abs=1e-12), f"Mismatch for {k}: {p_map[k]} vs {v}"


def test_uniq_toggle_isolated_and_respects_library_promotion():
    # Two molecules predicting same Place-1 key K_SHARED:
    # mol_0 has margin 4.0 (confident winner), mol_1 has margin 0.2 (uncertain loser)
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int32)
    mols = ["m0", "m1"]
    tot = np.array([6.0, 2.0, 2.2, 2.0], dtype=np.float64)
    frank = np.array([1, 1, 1, 1], dtype=np.int32)
    keys = np.array(["K_SHARED", "K_ALT0", "K_SHARED", "K_ALT1"], dtype=object)

    cfg_on = BDN.DeltaNetConfig(enable_uniq=True, uniq_penalty=0.5, uniq_margin_gap=1.5, uniq_max_loser_margin=1.5)
    tot_u, info = BDN.apply_uniq_pass(mol_arr, 2, mols, tot, frank, keys, None, 0.75, ["B1", "B1"], cfg_on)
    assert info["uniq_collision_groups"] == 1
    assert info["uniq_penalized_mols"] == 1
    assert tot_u[0] == 6.0  # winner unchanged
    assert tot_u[2] == pytest.approx(1.7)  # loser penalized by 0.5 -> flips to K_ALT1!

    # Separate batches -> no collision!
    tot_sep, info_sep = BDN.apply_uniq_pass(mol_arr, 2, mols, tot, frank, keys, None, 0.75, ["B1", "B2"], cfg_on)
    assert info_sep["uniq_collision_groups"] == 0
    np.testing.assert_array_equal(tot_sep, tot)

    # Library-promoted loser -> NEVER overridden!
    lib_sim = np.array([np.nan, np.nan, 0.85, np.nan], dtype=np.float64)
    tot_lib, info_lib = BDN.apply_uniq_pass(mol_arr, 2, mols, tot, frank, keys, lib_sim, 0.75, ["B1", "B1"], cfg_on)
    # Now mol_1 is library-promoted so mol_1 is the winner and mol_0 (margin 4.0 > max_loser_margin 1.5) is protected too
    assert info_lib["uniq_penalized_mols"] == 0
    np.testing.assert_array_equal(tot_lib, tot)


def test_casmi_lock_and_zero_ground_truth_read():
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        BDN._dev_batch_ids("casmi2022_transfer", ["m1", "m2"])
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        BDN._load_dev_spectra("casmi2017")
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        BDN.cube_hook("casmi2022_transfer", {})

    # Verify cube_hook works with NO `is_answer` column in `candidates` (proving zero label read)
    mol_arr, mols, tot, frank, keys, smiles, fk, _ = _methylation_fixture()
    sub = pd.DataFrame({"formula_rank": frank, "key": keys, "smiles": smiles, "formula_key": fk})
    assert "is_answer" not in sub.columns
    ctx = {
        "mols": mols,
        "mol_arr": mol_arr,
        "tot": tot,
        "lib_sim": None,
        "lib_cut": 0.75,
        "candidates": sub,
        "spec": {"hook_w_tan": 0.0, "hook_w_struct": 0.0},
    }
    t_out, l_out, c_out = BDN.cube_hook("enveda_natural_products", ctx)
    np.testing.assert_array_equal(t_out, tot)
    assert l_out is None
    assert c_out == 0.75
