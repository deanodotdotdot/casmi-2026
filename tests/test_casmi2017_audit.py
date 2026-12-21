"""Guard the recovery audit's precursor provenance and identity denominators."""
import pandas as pd
import pytest

from scripts.audit_casmi2017 import clean_solution_smiles, read_mgf, summarize


def test_blank_precursor_stays_missing_even_when_ms1_has_a_base_peak():
    raw = "BEGIN IONS \nPEPMASS=\nCHARGE=-1\n269.0456\t100.0\n270.0507\t16.8\nEND IONS \n"
    parsed = read_mgf(raw)
    assert parsed["precursor_mz"] is None
    assert parsed["max_intensity_peak_mz"] == 269.0456
    assert parsed["n_peaks"] == 2
    assert read_mgf(raw.replace("PEPMASS=", "PEPMASS=269.0456"))["precursor_mz"] == 269.0456


@pytest.mark.parametrize("raw", [
    "BEGIN IONS\n100 1\n",  # truncated ZIP member
    "BEGIN IONS\n100 nan\nEND IONS\n",  # nonfinite data
    "BEGIN IONS\n100 1\nEND IONS\nBEGIN IONS\n200 2\nEND IONS\n",  # two challenges in one member
])
def test_invalid_or_ambiguous_spectra_fail(raw):
    with pytest.raises(ValueError):
        read_mgf(raw)


def test_solution_literal_tab_and_molecule_weighting():
    assert clean_solution_smiles("CCO\\t") == "CCO"
    assert clean_solution_smiles("CCO\t\n") == "CCO"
    molecules = pd.DataFrame({"molecule_key": ["A", "B"], "in_competition_train": [True, False],
                              "absent_from_audited_corpora_and_prior_evaluation": [False, True]})
    challenges = pd.DataFrame({"challenge": [1, 2, 3], "molecule_key": ["A", "A", "B"]})
    counts = summarize(molecules, challenges)
    assert counts["challenges"] == 3
    assert counts["unique_molecules"] == 2
    assert counts["in_competition_train"] == 1
    assert counts["absent_from_audited_corpora_and_prior_evaluation_keys"] == ["B"]
