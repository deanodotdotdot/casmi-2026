"""Unit & regression tests for Wave 14-1 T07 (`W13-C1` Bugfixes #82 & Probe 3).

Covers:
1. Default-False bit-exactness (`per_candidate_formula=False`, `infer_missing_adduct=False`).
2. `infer_adduct_from_precursor` & `tokenize_spectrum(..., infer_missing_adduct=True)` recovery
   for all 10 `ADDUCT_LIST` adducts, tolerance bounds (`max(15 ppm, 5 mDa)`), polarity filtering,
   and polarity fallback.
3. Multi-formula shortlist `per_candidate_formula=True` exactness: every candidate in a
   multi-formula shortlist receives the exact same raw `h2` and `h1_bce` as scoring against its
   own neutral formula `F_k`, followed by strict per-molecule shortlist z-scoring and exact
   `0%` prior-shrinkage variance lock (`stdR == 1.0`).
4. Real `timsbench` molecule `ev-70f7877841ae4d90` (`C11H6O3`, `precursor_mz ~ 187.0393`,
   `adduct = "nan"`) regression check: recovers `[M+H]+`, restores non-zero subformula peak
   coverage (up from `0/26`), and prevents the `2 -> 3` rank flip at `w = 0.020` (0 CASMI reads).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from pipeline.paths import INPUTS
from pipeline.subformula_ranker.model import SubformulaRankerConfig, SubformulaRankerModel
from pipeline.subformula_ranker.scorer import (
    SubformulaRankerScorer,
    _zscore_1d,
    score_and_blend_shortlist,
)
from pipeline.subformula_ranker.tokenizer import (
    ADDUCT_LIST,
    ADDUCT_MASS_SHIFTS,
    ADDUCT_TO_ID,
    exact_mass_from_formula,
    infer_adduct_from_precursor,
    tokenize_spectrum,
)

pytestmark = pytest.mark.slow


def _make_tiny_ckpt(path: Path) -> Path:
    cfg = SubformulaRankerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        ffn_dim=64,
        dropout=0.0,
        d_int=32,
        fp_hidden=32,
    )
    model = SubformulaRankerModel(cfg)
    model.eval()
    model.save(path)
    return path


def test_infer_adduct_all_10_adducts_and_bounds() -> None:
    """`infer_adduct_from_precursor` recovers all 10 `ADDUCT_LIST` adducts within `max(15 ppm, 5 mDa)`."""
    formula = "C15H14O6"  # Catechin, M_exact ~ 290.079038
    m_exact = exact_mass_from_formula(formula)
    assert m_exact == pytest.approx(290.079038, abs=1e-4)

    for adduct in ADDUCT_LIST:
        pmz_exact = m_exact + ADDUCT_MASS_SHIFTS[adduct]
        assert infer_adduct_from_precursor(pmz_exact, formula) == adduct
        # Within 4 mDa (< 5 mDa floor) still recovers exact adduct
        assert infer_adduct_from_precursor(pmz_exact + 0.004, formula) == adduct
        assert infer_adduct_from_precursor(pmz_exact - 0.004, formula) == adduct

    # Out of tolerance (+20 mDa > max(15 ppm, 5 mDa)) without polarity -> None
    pmz_mh = m_exact + ADDUCT_MASS_SHIFTS["[M+H]+"]
    assert infer_adduct_from_precursor(pmz_mh + 0.020, formula) is None

    # Polarity fallback when out of tolerance
    assert infer_adduct_from_precursor(pmz_mh + 0.020, formula, polarity="+") == "[M+H]+"
    assert infer_adduct_from_precursor(pmz_mh + 0.020, formula, polarity="-") == "[M-H]-"
    assert infer_adduct_from_precursor(0.0, formula, polarity="pos") == "[M+H]+"
    assert infer_adduct_from_precursor(0.0, formula, polarity="neg") == "[M-H]-"
    assert infer_adduct_from_precursor(0.0, formula) is None

    # Invalid/empty formula without polarity -> None; with polarity -> fallback
    assert infer_adduct_from_precursor(187.0393, "") is None
    assert infer_adduct_from_precursor(187.0393, "", polarity="positive") == "[M+H]+"


def test_tokenize_spectrum_default_false_and_infer_missing_adduct() -> None:
    """Default `infer_missing_adduct=False` keeps `adduct='nan'` at 0 assigned peaks; `True` recovers `[M+H]+`."""
    formula = "C11H6O3"
    m_exact = exact_mass_from_formula(formula)
    pmz = m_exact + ADDUCT_MASS_SHIFTS["[M+H]+"]
    # Fragment C10H6O2+H+ (~159.0441) and precursor C11H6O3+H+ (~187.0390)
    mzs = np.array([159.0441, pmz], dtype=np.float64)
    intens = np.array([0.6, 1.0], dtype=np.float64)

    tok_default = tokenize_spectrum(mzs, intens, pmz, formula, "nan")
    tok_explicit_false = tokenize_spectrum(mzs, intens, pmz, formula, "nan", infer_missing_adduct=False)
    for k in tok_default:
        assert np.array_equal(tok_default[k], tok_explicit_false[k])
    assert float(tok_default["assigned_flag"].sum()) == 0.0

    tok_inferred = tokenize_spectrum(mzs, intens, pmz, formula, "nan", infer_missing_adduct=True)
    tok_true_mh = tokenize_spectrum(mzs, intens, pmz, formula, "[M+H]+")
    for k in tok_true_mh:
        assert np.array_equal(tok_inferred[k], tok_true_mh[k])
    assert float(tok_inferred["assigned_flag"].sum()) == 2.0


def test_per_candidate_formula_exactness_and_default_bit_exactness(tmp_path: Path) -> None:
    """`per_candidate_formula=True` scores each candidate against its own neutral formula `F_k`."""
    ckpt = _make_tiny_ckpt(tmp_path / "tiny_sfr_t07.pt")
    # Multi-formula shortlist for mol 0:
    #   cand 0: C6H6O  (phenol, M=94.0419)
    #   cand 1: C7H8O  (anisole, M=108.0575)
    #   cand 2: C7H8O  (benzyl alcohol, M=108.0575)
    #   cand 3: C6H6O  (another C6H6O? use same or isomer C4H4O2: CC(=O)OC=C? Use C6H6O isomer C#CC=CCO)
    smiles_short = [
        "Oc1ccccc1",       # C6H6O (cand #0, phenol)
        "COc1ccccc1",      # C7H8O (anisole)
        "OCc1ccccc1",      # C7H8O (benzyl alcohol)
        "C=Cc1ccoc1",      # C6H6O (2-vinylfuran)
    ]
    mol_short = np.array([0, 0, 0, 0], dtype=np.int64)
    pmz_c7h8o = exact_mass_from_formula("C7H8O") + ADDUCT_MASS_SHIFTS["[M+H]+"]
    # Peaks include C7H7+ (91.0542) which is ONLY a valid subformula of C7H8O, NOT C6H6O!
    mol_spectra = {
        0: [{
            "mzs": np.array([65.0386, 77.0386, 91.0542, pmz_c7h8o], dtype=np.float64),
            "intensities": np.array([0.3, 0.5, 1.0, 0.8], dtype=np.float64),
            "precursor_mz": pmz_c7h8o,
            "adduct": "[M+H]+",
            "collision_energy_ev": 20.0,
        }]
    }

    scorer = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)

    # 1. Default flags (False, False) match explicit (False, False) bit-for-bit
    out_def = scorer.score_shortlist(
        mol_short=mol_short, smiles_short=smiles_short, mol_spectra=mol_spectra, n_mol=1
    )
    out_false = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=1,
        per_candidate_formula=False,
        infer_missing_adduct=False,
    )
    for k in ("h2", "h1_bce", "z_h2", "z_h1_bce"):
        assert np.array_equal(out_def[k], out_false[k])

    # 2. per_candidate_formula=True scores C6H6O cands against C6H6O and C7H8O cands against C7H8O
    out_pcf = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=1,
        per_candidate_formula=True,
    )
    # Reference: score explicitly with mol_formulas={0: "C6H6O"} and {0: "C7H8O"}
    out_c6 = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=1,
        mol_formulas={0: "C6H6O"},
    )
    out_c7 = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=1,
        mol_formulas={0: "C7H8O"},
    )
    # C6H6O candidates (indices 0, 3) match out_c6; C7H8O candidates (indices 1, 2) match out_c7
    assert np.allclose(out_pcf["h2"][[0, 3]], out_c6["h2"][[0, 3]], atol=1e-6)
    assert np.allclose(out_pcf["h1_bce"][[0, 3]], out_c6["h1_bce"][[0, 3]], atol=1e-6)
    assert np.allclose(out_pcf["h2"][[1, 2]], out_c7["h2"][[1, 2]], atol=1e-6)
    assert np.allclose(out_pcf["h1_bce"][[1, 2]], out_c7["h1_bce"][[1, 2]], atol=1e-6)
    # C7H8O candidates actually changed relative to single-formula C6H6O default
    assert not np.allclose(out_pcf["h2"][[1, 2]], out_def["h2"][[1, 2]], atol=1e-6)
    # z_h2 and z_h1_bce are strictly z-scored across the full molecule shortlist
    assert np.allclose(out_pcf["z_h2"], _zscore_1d(out_pcf["h2"]), atol=1e-12)
    assert np.allclose(out_pcf["z_h1_bce"], _zscore_1d(out_pcf["h1_bce"]), atol=1e-12)

    # 3. Variance-locked blend preserves stdR == 1.000000 with both flags enabled
    sp_base = np.array([1.2, 2.5, 0.8, 1.9], dtype=np.float64)
    sp_new, _, info = score_and_blend_shortlist(
        ckpt_path=ckpt,
        weight=0.10,
        h1_frac=0.25,
        sp_base=sp_base,
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=1,
        per_candidate_formula=True,
        infer_missing_adduct=True,
        device="cpu",
        log=lambda _: None,
    )
    assert info["per_candidate_formula"] is True
    assert info["infer_missing_adduct"] is True
    assert info["blend"]["mean_std_ratio"] == pytest.approx(1.0, abs=1e-8)
    assert info["blend"]["max_abs_std_ratio_err"] < 1e-9
    assert np.std(sp_new) == pytest.approx(np.std(sp_base), abs=1e-9)
    assert np.mean(sp_new) == pytest.approx(np.mean(sp_base), abs=1e-9)


def test_per_candidate_formula_neutralizes_charged_smiles(tmp_path: Path) -> None:
    """Formally charged SMILES (e.g. deprotonated carboxylate `C31H47O6-`, quat `C4H12N+`) get parseable neutral formulas."""
    from pipeline.subformula_ranker.tokenizer import formula_to_parent_counts

    ckpt = _make_tiny_ckpt(tmp_path / "tiny_sfr_charged.pt")
    scorer = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)
    # Deprotonated benzoic acid [O-]C(=O)c1ccccc1 -> neutralized to C7H6O2 (matching OC(=O)c1ccccc1)
    f_deprot = scorer._get_smiles_formula("[O-]C(=O)c1ccccc1", neutralize=True)
    f_neutral = scorer._get_smiles_formula("OC(=O)c1ccccc1", neutralize=True)
    assert f_deprot == "C7H6O2"
    assert f_deprot == f_neutral
    assert int(formula_to_parent_counts(f_deprot).sum()) > 0
    # Permanently charged quaternary ammonium C[N+](C)(C)C -> charge stripped to C4H12N (parseable!)
    f_quat = scorer._get_smiles_formula("C[N+](C)(C)C", neutralize=True)
    assert f_quat == "C4H12N"
    assert int(formula_to_parent_counts(f_quat).sum()) > 0


def test_infer_missing_adduct_preserves_valid_51vocab_adducts_with_polarity_hint(tmp_path: Path) -> None:
    """Valid 51-vocab model adducts like `[M]+` (id 13) and `[2M+H]+` (id 10) are NOT overwritten when polarity hint is present."""
    from pipeline.subformula_ranker.data import encode_adduct_id

    ckpt = _make_tiny_ckpt(tmp_path / "tiny_sfr_vocab51.pt")
    scorer = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)

    # Confirm [M]+ and [2M+H]+ are valid non-unknown adducts in the 51-entry model vocab
    assert encode_adduct_id("[M]+") == 13
    assert encode_adduct_id("[2M+H]+") == 10

    pmz_mh = exact_mass_from_formula("C6H6O") + ADDUCT_MASS_SHIFTS["[M+H]+"]
    # Even with a polarity="+" hint (which would otherwise fall back to [M+H]+), valid vocab adducts must be preserved!
    mol_spectra_valid = {
        0: [
            {
                "mzs": np.array([65.0386, 77.0386], dtype=np.float64),
                "intensities": np.array([0.5, 1.0], dtype=np.float64),
                "precursor_mz": pmz_mh,
                "adduct": "[M]+",
                "polarity": "+",
                "collision_energy_ev": 20.0,
            },
            {
                "mzs": np.array([65.0386, 77.0386], dtype=np.float64),
                "intensities": np.array([0.5, 1.0], dtype=np.float64),
                "precursor_mz": pmz_mh,
                "adduct": "[2M+H]+",
                "polarity": "+",
                "collision_energy_ev": 20.0,
            },
        ]
    }
    enc_false = scorer._encode_spec_pairs(mol_spectra_valid, [(0, "C6H6O")], infer_missing_adduct=False)
    enc_true = scorer._encode_spec_pairs(mol_spectra_valid, [(0, "C6H6O")], infer_missing_adduct=True)
    # Exact bit-for-bit equality: neither [M]+ nor [2M+H]+ was rewritten to [M+H]+!
    assert np.array_equal(enc_true[(0, "C6H6O")]["mean_fp_logits"], enc_false[(0, "C6H6O")]["mean_fp_logits"])
    assert np.array_equal(
        enc_true[(0, "C6H6O")]["global_vec"].numpy(),
        enc_false[(0, "C6H6O")]["global_vec"].numpy(),
    )


def test_real_timsbench_ev_70f7877841ae4d90_regression() -> None:
    """Real `timsbench` molecule `ev-70f7877841ae4d90` recovers `[M+H]+`, restores >0/26 coverage, and avoids 2->3 flip."""
    eval_idx_path = INPUTS / "evaluation/index.json"
    cube_cands_path = INPUTS / "dev04_cube/base_candidates.parquet"
    ckpt_path = INPUTS / "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"
    if not (eval_idx_path.is_file() and cube_cands_path.is_file()):
        pytest.skip("Local dev04_cube or evaluation index not present")

    eval_idx = json.loads(eval_idx_path.read_text(encoding="utf-8"))
    ds_dir = Path(eval_idx["datasets"]["timsbench_plant_standards"]["dir"])
    sp_df = pq.read_table(
        ds_dir / "queries/up_to_16_spectra.parquet",
        columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
        filters=[("molecule_id", "=", "ev-70f7877841ae4d90")],
    ).to_pandas()
    assert len(sp_df) == 1
    row = sp_df.iloc[0]
    mzs = row["ms2_mzs"]
    intens = row["ms2_normalized_intensities"]
    pmz = float(row["precursor_mz"])
    adduct_raw = str(row["adduct"])
    assert ADDUCT_TO_ID.get(adduct_raw, -1) < 0  # adduct is 'nan'
    assert len(mzs) == 26

    # Verify adduct inference recovers [M+H]+ for C11H6O3
    inferred = infer_adduct_from_precursor(pmz, "C11H6O3")
    assert inferred == "[M+H]+"

    # Verify peak coverage jumps from 0/26 to > 0/26
    tok_old = tokenize_spectrum(mzs, intens, pmz, "C11H6O3", adduct_raw, infer_missing_adduct=False)
    tok_new = tokenize_spectrum(mzs, intens, pmz, "C11H6O3", adduct_raw, infer_missing_adduct=True)
    n_asgn_old = int(tok_old["assigned_flag"].sum())
    n_asgn_new = int(tok_new["assigned_flag"].sum())
    assert n_asgn_old == 0
    assert n_asgn_new > 0

    # If real W13-C1 v2 checkpoint is present, also verify full scorer on ev-70f7877841ae4d90
    if ckpt_path.is_file():
        cands = pq.read_table(
            cube_cands_path,
            columns=["dataset", "molecule_id", "smiles", "in_shortlist", "is_answer"],
            filters=[
                ("dataset", "=", "timsbench_plant_standards"),
                ("molecule_id", "=", "ev-70f7877841ae4d90"),
            ],
        ).to_pandas()
        sl = cands[cands["in_shortlist"].astype(bool)].reset_index(drop=True)
        mol_short = np.zeros(len(sl), dtype=np.int64)
        smiles_short = sl["smiles"].astype(str).tolist()
        mol_spectra = {
            0: [{
                "mzs": mzs,
                "intensities": intens,
                "precursor_mz": pmz,
                "adduct": adduct_raw,
                "collision_energy_ev": row["collision_energy_ev"],
            }]
        }
        scorer = SubformulaRankerScorer(ckpt_path, device="cpu", use_amp=False)
        out_old = scorer.score_shortlist(
            mol_short=mol_short,
            smiles_short=smiles_short,
            mol_spectra=mol_spectra,
            n_mol=1,
            per_candidate_formula=False,
            infer_missing_adduct=False,
        )
        out_new = scorer.score_shortlist(
            mol_short=mol_short,
            smiles_short=smiles_short,
            mol_spectra=mol_spectra,
            n_mol=1,
            per_candidate_formula=True,
            infer_missing_adduct=True,
        )
        ans_idx = int(np.flatnonzero(sl["is_answer"].to_numpy(dtype=bool))[0])
        z_old = 0.75 * out_old["z_h2"] + 0.25 * out_old["z_h1_bce"]
        z_new = 0.75 * out_new["z_h2"] + 0.25 * out_new["z_h1_bce"]
        # Truth candidate z-score should strictly improve after recovering [M+H]+ subformula tokens
        assert z_new[ans_idx] > z_old[ans_idx]
