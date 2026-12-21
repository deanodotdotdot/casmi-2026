"""Unit tests for Wave 14 Task T27: Clean External Library Gap-Fill Overlay (`clean/extlib_gapfill.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean import chem as C
from clean import extlib_gapfill as EG
from clean import peaks as P
from clean import schema as S
from pipeline.isomer_rank import reference as REF
from pipeline.subformula_ranker import scorer as SR_SCORER

pytestmark = pytest.mark.slow


def _make_clean_row(
    smiles: str,
    *,
    adduct: str = "[M+H]+",
    source_id: str = "SRC001",
    ingest_lib: str = EG.GNPS_MULTIPLEX_INGEST_LIB,
    prefix: str = "mx27",
    licence: str = "CC0",
    label_flags: str = "is_multiplex_overlay;known_isomers=0;unambiguous_isomer",
) -> dict:
    from clean import adducts as A

    norm = C.normalize(smiles)
    assert norm is not None
    pmz = A.precursor_mz(norm["exact_mass"], adduct)
    assert pmz is not None
    mz = np.array([65.0391, 91.0548, 121.0289], dtype=np.float64)
    it = np.array([0.4, 1.0, 0.7], dtype=np.float64)
    cleaned = P.clean_peaks(mz, it, precursor_mz=pmz)
    assert cleaned is not None
    mz_c, it_c, n_raw, disc = cleaned
    obs = EG.make_observation_key(prefix, source_id, norm["molecule_key"], adduct, P.fingerprint(mz_c, it_c))
    return {
        "ingest_lib": ingest_lib,
        "normalized_smiles": norm["normalized_smiles"],
        "inchikey": norm["inchikey"],
        "inchikey14": norm["inchikey14"],
        "molecular_formula": norm["molecular_formula"],
        "ionization_mode": A.polarity(adduct),
        "instrument_type": "LC-ESI-Orbitrap",
        "adduct": adduct,
        "adduct_orig": adduct,
        "precursor_mz": float(pmz),
        "precursor_error_ppm": 0.0,
        "ms2_mzs": mz_c,
        "ms2_normalized_intensities": it_c,
        "num_peaks": int(len(mz_c)),
        "base_peak_intensity": 1000.0,
        "collision_energy_ev": [],
        "collision_energy_orig": None,
        "collision_energy_orig_units": None,
        "source_id": source_id,
        "licence": licence,
        "instrument_class": "Orbitrap",
        "activation": "HCD",
        "peak_discarded_share": float(disc),
        "peak_count_raw": int(n_raw),
        "label_flags": label_flags,
        "molecule_key": norm["molecule_key"],
        "observation_key": obs,
    }


def test_multiplex_mgf_parser_and_metadata_extraction(tmp_path: Path) -> None:
    mgf = tmp_path / "sample.mgf"
    mgf.write_text(
        "\n".join([
            "BEGIN IONS",
            "PEPMASS=195.0877",
            "IONMODE=Positive",
            "SOURCE_INSTRUMENT=LC-ESI-Orbitrap",
            "NAME=Caffeine_test (known isomers: 0; isobaric peaks: 1) M+H",
            "SMILES=Cn1c(=O)c2c(ncn2C)n(C)c1=O",
            "SPECTRUMID=CCMSLIB00000000001",
            "110.0713 500.0",
            "138.0662 1000.0",
            "END IONS",
            "",
            "BEGIN IONS",
            "PEPMASS=177.0771",
            "IONMODE=Positive",
            "NAME=Conjugate_B (known isomers: 2; isobaric peaks: 3) M+H-H2O",
            "SMILES=CC(=O)Oc1ccccc1C(=O)O",
            "SPECTRUMID=CCMSLIB00000000002",
            "93.0340 200.0",
            "121.0289 800.0",
            "END IONS",
        ]) + "\n",
        encoding="utf-8",
    )
    recs = EG.parse_multiplex_mgf(mgf)
    assert len(recs) == 2
    assert recs[0]["header"]["SPECTRUMID"] == "CCMSLIB00000000001"
    assert len(recs[0]["mzs"]) == 2
    assert EG.extract_known_isomers(recs[0]["header"]["NAME"]) == 0
    assert EG.extract_known_isomers(recs[1]["header"]["NAME"]) == 2
    assert EG.extract_known_isomers("No isomer tag M+H") is None

    ad0, _ = EG.extract_multiplex_adduct(recs[0]["header"]["NAME"])
    ad1, _ = EG.extract_multiplex_adduct(recs[1]["header"]["NAME"])
    assert ad0 == "[M+H]+"
    assert ad1 == "[M-H2O+H]+"

    ok0 = EG.make_observation_key("mx27", "CCMSLIB00000000001", "RYYVLZVUVIJVGH", "[M+H]+", "abcdef0123456789")
    assert len(ok0) == 20 and ok0.startswith("mx27")


def test_massbank_licence_audit_excludes_metabolon_empty_and_nd(tmp_path: Path) -> None:
    mb_json = tmp_path / "MassBank.json"
    entries = [
        {"@type": "Dataset", "identifier": "MSBNK-AAFC-AC000001", "license": "https://creativecommons.org/licenses/by-sa/4.0"},
        {"@type": "Dataset", "identifier": "MSBNK-UFZ-UF000001", "license": "https://www.govdata.de/dl-de/by-2-0"},
        {"@type": "Dataset", "identifier": "MSBNK-Metabolon-MT000057", "license": None},
        {"@type": "Dataset", "identifier": "MSBNK-Metabolon-MT000058", "license": "https://creativecommons.org/licenses/by/4.0"},
        {"@type": "Dataset", "identifier": "MSBNK-Other-0001", "license": ""},
        {"@type": "Dataset", "identifier": "MSBNK-Other-0002", "license": "https://creativecommons.org/licenses/by-nc-nd/4.0"},
        {"@type": "Dataset", "identifier": "MSBNK-Other-0003", "license": "CC BY-ND 4.0"},
    ]
    mb_json.write_text(json.dumps(entries), encoding="utf-8")
    allowed, stats = EG.parse_massbank_allowed_licences(mb_json)
    assert set(allowed.keys()) == {"MSBNK-AAFC-AC000001", "MSBNK-UFZ-UF000001"}
    assert allowed["MSBNK-AAFC-AC000001"] == "CC BY-SA 4.0"
    assert allowed["MSBNK-UFZ-UF000001"] == "DL-DE-BY-2.0"
    assert stats["excluded_metabolon"] == 2
    assert stats["excluded_empty_licence"] == 1
    assert stats["excluded_nd_licence"] == 2

    # Verify MSP parser drops Metabolon/ND and non-MS2 records
    mb_msp = tmp_path / "MassBank.msp"
    mb_msp.write_text(
        "\n".join([
            "Name: CompoundA",
            "DB#: MSBNK-AAFC-AC000001",
            "Spectrum_type: MS2",
            "Num Peaks: 2",
            "100.0 50",
            "120.0 100",
            "",
            "Name: CompoundMetab",
            "DB#: MSBNK-Metabolon-MT000057",
            "Spectrum_type: MS2",
            "Num Peaks: 2",
            "100.0 50",
            "120.0 100",
            "",
            "Name: CompoundMS1",
            "DB#: MSBNK-UFZ-UF000001",
            "Spectrum_type: MS1",
            "Num Peaks: 2",
            "100.0 50",
            "120.0 100",
            "",
        ]),
        encoding="utf-8",
    )
    recs = EG.parse_massbank_msp(mb_msp, allowed)
    assert len(recs) == 1
    assert recs[0]["header"]["DB#"] == "MSBNK-AAFC-AC000001"


def test_build_overlay_enforces_zero_final_slice_overlap(tmp_path: Path) -> None:
    # Caffeine (allowed) vs Aspirin (placed in final_slice_t1.txt -> MUST be excluded)
    caf_norm = C.normalize("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
    asp_norm = C.normalize("CC(=O)Oc1ccccc1C(=O)O")
    assert caf_norm is not None and asp_norm is not None

    from clean import adducts as A
    caf_mz = A.precursor_mz(caf_norm["exact_mass"], "[M+H]+")
    asp_mz = A.precursor_mz(asp_norm["exact_mass"], "[M+H]+")

    mgf_dir = tmp_path / "data" / "gnps_multiplex"
    mgf_dir.mkdir(parents=True)
    (mgf_dir / "MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1.mgf").write_text(
        "\n".join([
            "BEGIN IONS",
            f"PEPMASS={caf_mz:.6f}",
            "IONMODE=Positive",
            "NAME=Caffeine (known isomers: 0) M+H",
            f"SMILES={caf_norm['normalized_smiles']}",
            "SPECTRUMID=CCMSLIB_CAF",
            "110.0713 500.0",
            "138.0662 1000.0",
            "END IONS",
            "BEGIN IONS",
            f"PEPMASS={asp_mz:.6f}",
            "IONMODE=Positive",
            "NAME=Aspirin (known isomers: 0) M+H",
            f"SMILES={asp_norm['normalized_smiles']}",
            "SPECTRUMID=CCMSLIB_ASP",
            "121.0289 500.0",
            "138.0317 1000.0",
            "END IONS",
        ]) + "\n",
        encoding="utf-8",
    )

    # Empty existing combined.parquet, pool contains both keys; final_slice_t1.txt holds a molecule ID resolved via tier1.json
    comb_pq = tmp_path / "combined.parquet"
    pq.write_table(S.to_table([]), comb_pq)
    pool_pq = tmp_path / "pool.parquet"
    pq.write_table(pa.table({"molecule_key": [caf_norm["molecule_key"], asp_norm["molecule_key"]]}), pool_pq)
    fs_txt = tmp_path / "final_slice_t1.txt"
    fs_txt.write_text("# comment\nb1_test_aspirin\n", encoding="utf-8")
    t1_json = tmp_path / "tier1.json"
    t1_json.write_text(
        json.dumps({"molecules": {"b1_test_aspirin": {"molecule_key": asp_norm["molecule_key"]}}}),
        encoding="utf-8",
    )

    resolved = EG.load_final_slice_keys(fs_txt, tier1_json=t1_json)
    assert resolved == {asp_norm["molecule_key"]}

    out_pq = tmp_path / "out.parquet"
    out_0iso = tmp_path / "out_0iso.parquet"
    rep = EG.build_extlib_gapfill_overlay(
        data_dir=tmp_path / "data",
        combined_parquet=comb_pq,
        metasci_parquet=None,
        pool_parquet=pool_pq,
        final_slice_path=fs_txt,
        tier1_json=t1_json,
        out_parquet=out_pq,
        out_0iso_parquet=out_0iso,
        processes=1,
        log=lambda *a: None,
    )
    assert rep["guards"]["final_slice_t1_overlap"] == 0
    assert rep["output"]["total_spectra"] == 1
    assert rep["output_0iso_winner"]["total_spectra"] == 1
    for p in (out_pq, out_0iso):
        tbl = pq.read_table(p)
        assert tbl.column("molecule_key").to_pylist() == [caf_norm["molecule_key"]]
        assert S.validate(tbl)["passes"] is True


def test_reference_with_extra_parquet_parity_and_timing(tmp_path: Path) -> None:
    row_base = _make_clean_row("Cn1c(=O)c2c(ncn2C)n(C)c1=O", source_id="BASE1", prefix="base", ingest_lib="base_lib")
    row_ext1 = _make_clean_row("CC(=O)Oc1ccccc1C(=O)O", source_id="EXT1", prefix="mx27")
    row_ext2 = _make_clean_row("CC(C)Cc1ccc(C(C)C(=O)O)cc1", source_id="EXT2", prefix="mx27")

    base_pq = tmp_path / "base.parquet"
    ext_pq = tmp_path / "ext.parquet"
    both_pq = tmp_path / "both.parquet"
    pq.write_table(S.to_table([row_base]), base_pq)
    pq.write_table(S.to_table([row_ext1, row_ext2]), ext_pq)
    pq.write_table(S.to_table([row_base, row_ext1, row_ext2]), both_pq)

    ref_base_dir = tmp_path / "ref_base"
    ref_both_dir = tmp_path / "ref_both"
    REF.build(table=base_pq, out=ref_base_dir, key_check=0, processes=1, log=lambda *a: None)
    REF.build(table=both_pq, out=ref_both_dir, key_check=0, processes=1, log=lambda *a: None)

    t0 = time.time()
    ref_overlay = REF.Reference(ref_base_dir).with_extra_parquet(ext_pq)
    dt = time.time() - t0
    ref_direct = REF.Reference(ref_both_dir)

    assert dt < 3.0
    assert ref_overlay.n == ref_direct.n == 3
    for arr_name in REF.ARRAYS:
        np.testing.assert_array_equal(getattr(ref_overlay, arr_name), getattr(ref_direct, arr_name))


def test_neural_corroboration_shortlist_zscore_and_gating() -> None:
    # Verify exact parity with SR_SCORER._zscore_1d
    raw = np.array([1.0, 2.0, 4.0, np.nan, 5.0], dtype=np.float64)
    np.testing.assert_allclose(EG.zscore_shortlist_1d(raw), SR_SCORER._zscore_1d(raw), rtol=0, atol=1e-12)

    # Two molecules (mol 0 has 4 cands: 3 in shortlist, 1 outside shortlist with huge neural score)
    mol_arr = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    in_sl = np.array([True, True, True, False, True, True], dtype=bool)
    h2 = np.array([0.0, 1.0, 5.0, 999.0, 0.0, 2.0], dtype=np.float64)
    fl2 = np.array([0.0, 1.0, 5.0, 999.0, 2.0, 0.0], dtype=np.float64)

    z_h2 = EG.compute_shortlist_zscores(mol_arr, 2, in_sl, h2)
    z_fl2 = EG.compute_shortlist_zscores(mol_arr, 2, in_sl, fl2)

    # Candidate 3 is outside shortlist -> MUST be NaN (never affects shortlist z-score or passes gate)
    assert np.isnan(z_h2[3]) and np.isnan(z_fl2[3])
    assert z_h2[2] > 1.0 and z_fl2[2] > 1.0
    # Mol 1: candidate 5 has high h2 (+1.0) but low fl2 (-1.0) -> must fail joint AND gate
    assert z_h2[5] >= 0.99 and z_fl2[5] <= -0.99

    lib_base = np.array([np.nan, np.nan, np.nan, np.nan, np.nan, np.nan], dtype=np.float64)
    cut_base = np.full(6, 0.75, dtype=np.float64)
    lib_ext = np.array([0.80, 0.80, 0.78, 0.95, 0.80, 0.80], dtype=np.float64)

    lib_new, cut_new, new_prom = EG.apply_extlib_promotion_policy(
        lib_base, cut_base, lib_ext,
        policy_kind="neural_corr", cutoff=0.75, z_w13=z_h2, z_fl2=z_fl2, tau=1.0,
    )
    # Only candidate 2 passes (in_shortlist, lib_ext >= 0.75, z_h2 >= 1.0, z_fl2 >= 1.0)
    assert new_prom.tolist() == [False, False, True, False, False, False]
    assert np.isnan(lib_new[3])  # non-shortlist candidate NOT promoted despite lib_ext=0.95
    assert np.isclose(lib_new[2], 0.78)
    assert cut_new[2] <= 0.75

    # High-gate policy promotes lib_ext >= 0.85 regardless of neural scores
    lib_hg, _, new_hg = EG.apply_extlib_promotion_policy(
        lib_base, cut_base, lib_ext,
        policy_kind="high_gate", cutoff=0.85,
    )
    assert new_hg.tolist() == [False, False, False, True, False, False]
    assert np.isclose(lib_hg[3], 0.95)
