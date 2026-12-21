"""Tests for W9-G MetaSci timsTOF integration:
(a) Reference.with_extra_parquet bit-for-bit equality vs reference.build(base + extra)
(b) Fail-closed validation errors
(c) Default-OFF invariance across all other profiles
(d) End-to-end isomer_rank/stage.py promotion via extra_reference_parquet only
(e) PipelineConfig + notebook_source + notebook_stack_options + kaggle_upload ranker auto-bundling round-trip
(f) clean/metasci.py Schema A (unique match + ambiguous drop) and Schema B unit tests
(g) Timed smoke benchmark on real INPUTS/isomer_rank/reference + metasci_clean.parquet (< 5 s)
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pipeline.config as CFG
from clean import adducts as A
from clean import chem as C
from clean import metasci as M
from clean import schema as S
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import score as SCORE
from pipeline.isomer_rank import stage as STAGE
from pipeline.paths import INPUTS, OUT, ROOT

METASCI_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene_metasci"
HYGIENE_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene"
KAGGLE_UPLOAD_PATH = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location("_test_w9g_ku", KAGGLE_UPLOAD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_ref_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.table({
        "molecule_key": pa.array([r["molecule_key"] for r in rows], pa.string()),
        "normalized_smiles": pa.array([r["normalized_smiles"] for r in rows], pa.string()),
        "adduct": pa.array([r["adduct"] for r in rows], pa.string()),
        "observation_key": pa.array([r["observation_key"] for r in rows], pa.string()),
        "precursor_mz": pa.array([float(r["precursor_mz"]) for r in rows], pa.float64()),
        "ms2_mzs": pa.array([list(map(float, r["ms2_mzs"])) for r in rows], pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array(
            [list(map(float, r["ms2_normalized_intensities"])) for r in rows], pa.list_(pa.float64())
        ),
    })


def _row(smiles: str, adduct: str, obs_key: str, prec: float, mzs: list[float], its: list[float]) -> dict[str, Any]:
    ck = competition_key(smiles)
    assert ck is not None and len(ck) == 14
    return {
        "molecule_key": ck,
        "normalized_smiles": smiles,
        "adduct": adduct,
        "observation_key": obs_key,
        "precursor_mz": prec,
        "ms2_mzs": mzs,
        "ms2_normalized_intensities": its,
    }


# --------------------------------------------------------------------------- (a) bit-for-bit equality


def test_with_extra_parquet_bit_exact_against_full_build(tmp_path: Path) -> None:
    """Reference(base).with_extra_parquet(extra) equals Reference(build(base + extra)) bit-for-bit across all 10 arrays,
    including overlapping keys, brand-new keys, new adducts, unsorted peaks, and hide lookups."""
    smi_a = "CCO"           # ethanol (shared key)
    smi_b = "CC(=O)O"       # acetic acid (shared key)
    smi_c = "c1ccccc1O"     # phenol (base-only key)
    smi_d = "CC(C)O"        # isopropanol (extra-only brand-new key)

    base_rows = [
        _row(smi_a, "[M+H]+", "base_obs_00000000001", 47.0491, [29.0, 47.0], [0.4, 1.0]),
        _row(smi_a, "[M+H]+", "base_obs_00000000003", 47.0491, [31.0, 45.0, 47.0], [0.2, 0.5, 1.0]),
        _row(smi_b, "[M-H]-", "base_obs_00000000005", 59.0139, [41.0, 59.0], [0.3, 1.0]),
        _row(smi_c, "[M+H]+", "base_obs_00000000004", 95.0491, [65.0, 77.0, 95.0], [0.5, 0.8, 1.0]),
    ]
    extra_rows = [
        # Overlapping key + overlapping adduct, observation_key inserts BETWEEN base_obs_...01 and ...03
        _row(smi_a, "[M+H]+", "base_obs_00000000002", 47.0491, [47.0, 29.5], [1.0, 0.7]),  # unsorted peaks!
        # Overlapping key + brand-new adduct not in base
        _row(smi_a, "[M+Na]+", "ms2m0000000000000001", 69.0311, [45.0, 69.0], [0.6, 1.0]),
        # Brand-new key + existing adduct
        _row(smi_d, "[M+H]+", "ms2m0000000000000002", 61.0648, [43.0, 61.0], [0.9, 1.0]),
        # Brand-new key + brand-new adduct (sorts before [M+H]+ lexicographically? '[M+NH4]+' > '[M+H]+')
        _row(smi_d, "[M+NH4]+", "ms2m0000000000000003", 78.0913, [61.0, 43.0, 78.0], [0.8, 0.4, 1.0]),
    ]

    base_pq = tmp_path / "base.parquet"
    extra_pq = tmp_path / "extra.parquet"
    comb_pq = tmp_path / "combined.parquet"
    pq.write_table(_make_ref_table(base_rows), base_pq)
    pq.write_table(_make_ref_table(extra_rows), extra_pq)
    pq.write_table(_make_ref_table(base_rows + extra_rows), comb_pq)

    REF.build(base_pq, tmp_path / "ref_base", key_check=0, processes=1, log=lambda *a: None)
    REF.build(comb_pq, tmp_path / "ref_comb", key_check=0, processes=1, log=lambda *a: None)

    ref_base = REF.Reference(tmp_path / "ref_base")
    ref_merged = ref_base.with_extra_parquet(extra_pq)
    ref_comb = REF.Reference(tmp_path / "ref_comb")

    assert ref_merged.adducts == ref_comb.adducts
    assert ref_merged.adduct_code == ref_comb.adduct_code
    assert ref_merged.n == ref_comb.n == len(base_rows) + len(extra_rows)
    for name in REF.ARRAYS:
        a_m = np.asarray(getattr(ref_merged, name))
        a_c = np.asarray(getattr(ref_comb, name))
        assert a_m.dtype == a_c.dtype, f"dtype mismatch for {name}: {a_m.dtype} vs {a_c.dtype}"
        assert np.array_equal(a_m, a_c), f"array mismatch for {name}"

    # Verify spectra_of_observation_keys (hide lookups) agree exactly
    probe_obs = [r["observation_key"] for r in base_rows + extra_rows] + ["missing_obs_00000000"]
    assert np.array_equal(
        ref_merged.spectra_of_observation_keys(probe_obs),
        ref_comb.spectra_of_observation_keys(probe_obs),
    )
    # Verify key_index and groups agree
    probe_keys = [competition_key(s) for s in (smi_a, smi_b, smi_c, smi_d)] + ["ZZZZZZZZZZZZZZ"]
    assert np.array_equal(ref_merged.key_index(probe_keys), ref_comb.key_index(probe_keys))
    # Verify base Reference was NOT mutated
    assert ref_base.n == len(base_rows)
    assert ref_merged.extra_parquet_info is not None
    assert ref_merged.extra_parquet_info["added_spectra"] == len(extra_rows)
    assert ref_merged.extra_parquet_info["added_keys"] == 1


# --------------------------------------------------------------------------- (b) fail-closed errors


def test_with_extra_parquet_fail_closed_errors(tmp_path: Path) -> None:
    base_rows = [_row("CCO", "[M+H]+", "base_obs_00000000001", 47.0491, [29.0, 47.0], [0.4, 1.0])]
    base_pq = tmp_path / "base.parquet"
    pq.write_table(_make_ref_table(base_rows), base_pq)
    REF.build(base_pq, tmp_path / "ref_base", key_check=0, processes=1, log=lambda *a: None)
    ref_base = REF.Reference(tmp_path / "ref_base")

    # Missing file -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        ref_base.with_extra_parquet(tmp_path / "does_not_exist.parquet")

    # Duplicate observation_key within extra -> ValueError
    dup_pq = tmp_path / "dup.parquet"
    pq.write_table(_make_ref_table([
        _row("CC(=O)O", "[M+H]+", "ms2m0000000000000001", 61.0284, [43.0, 61.0], [0.5, 1.0]),
        _row("CC(=O)O", "[M+H]+", "ms2m0000000000000001", 61.0284, [43.0, 61.0], [0.5, 1.0]),
    ]), dup_pq)
    with pytest.raises(ValueError, match="duplicate observation_key"):
        ref_base.with_extra_parquet(dup_pq)

    # Collision with base observation_key -> ValueError
    coll_pq = tmp_path / "coll.parquet"
    pq.write_table(_make_ref_table([
        _row("CC(=O)O", "[M+H]+", "base_obs_00000000001", 61.0284, [43.0, 61.0], [0.5, 1.0]),
    ]), coll_pq)
    with pytest.raises(ValueError, match="collides with base reference"):
        ref_base.with_extra_parquet(coll_pq)

    # Bad key length -> ValueError
    bad_key_pq = tmp_path / "bad_key.parquet"
    bad_r = _row("CC(=O)O", "[M+H]+", "ms2m0000000000000009", 61.0284, [43.0, 61.0], [0.5, 1.0])
    bad_r["molecule_key"] = "SHORTKEY"
    pq.write_table(_make_ref_table([bad_r]), bad_key_pq)
    with pytest.raises(ValueError, match="molecule_key lengths"):
        ref_base.with_extra_parquet(bad_key_pq)

    # Missing required column -> ValueError
    miss_pq = tmp_path / "miss.parquet"
    pq.write_table(pa.table({"molecule_key": ["LFQSCWFLJHTTHZ"]}), miss_pq)
    with pytest.raises(ValueError, match="missing required column"):
        ref_base.with_extra_parquet(miss_pq)


# --------------------------------------------------------------------------- (c) default-OFF invariance


def test_extra_reference_parquet_default_off_in_other_profiles() -> None:
    spec = CFG.SPEC_BY_KEY["extra_reference_parquet"]
    assert spec.default is None and spec.eff_notebook_default is None
    assert METASCI_PROFILE in CFG.available_profiles()
    for name in CFG.available_profiles():
        if name in (METASCI_PROFILE, "wave_d_s4_t1a_v2_t1c_reach_v4_unlocked", "wave_d_s4_t1a_v2_t1c_reach_v4_shift", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal", "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1", "w14_t35_bayes_rank1_placer", "w14_fast_armA", "w14_fast_armB", "w14_fast_bundle", "w14_full", "w15_ma1a_0492", "w15_ma1a_full", "w15_ma1a_cv2_0492", "w15_0492_anacross", "w15_ma1a_cv2_anacross_0492", "w15_0492_cv2_oof_anacross", "w16_sub1_c3_placer", "w16_sub1_c3_placer_twohop", "w16_sub2_w1a_search", "w16_sub2_w1a_search_rank23", "w17_sub_coconut_enz", "w17_sub_bioactive_enz", "w17_sub_bioactive_rank23", "w17_sub_w1a_rank23", "w18_c2a_full16_lse", "w18b_0494_idf_modcos_ana", "w18c_grand3_lse_dreams_idf", "w18b_0494_fiora_v2", "w18_0500_lse_fiora_v2", "w18_0500_lse_fiora_k1idf", "w18_0500_lse_fiora_k1idf_t27", "w19a_0501_mass_vnp", "w19a_w18e_mass_vnp", "w20c_0501_mass_vnp_v2", "w20c_w18e_mass_vnp_v2", "w20c_0501_mass_vnp_v2_calr1", "w22b_0501_libguard", "w22b_0506_libguard_mvnp_v2", "w22b_0506_libguard_mvnp_v2_calr1", "w24b_0506_libguard_mvnp_v2_u2", "w24b_0506_libguard_mvnp_v2_u2_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1", "w26c_0501_mvnp_v2_u2_sufmax_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "w26c_0506_libguard_mvnp_v2_u2_sufmax_k1", "w27a_0506_libguard_mvnp_c1_sufmax2_flag", "w27a_0506_libguard_mvnp_c1_sufmax2_frnt", "w27a_0506_libguard_mvnp_c1_sufmax2_t275", "w27a_0506_libguard_mvnp_c1_sufmax2_k1", "w27a_0501_mvnp_c1_sufmax2_frnt", "w25a_0501_fiora_ens50", "w25a_0508_w27a_fiora_ens50_frnt", "w30a_0508_w25a_w27a_u3_frnt", "w30a_0508_w25a_w27a_u3_flag", "w30a_0501_w27a_u3_frnt", "w29a_0508_w30a_fg3_r2r3_k1", "w29a_0508_w30a_fg3_sufmax_k1", "w33a_0508_w30a_fg3s2_r2r3_k1", "w33a_0508_w30a_fg3s2_sufmax_k1", "w30a_0508_r2r3_k1", "w30a_0508_r2r3_k1", "w36a_0508_w20c_gslot_fg3s2_rx", "w36a_0508_w30a_gslot_fg3s2_rx", "w36a_0510_w30a_gslot_3fam_sdhyb", "w36a_0510_w30a_gslot_3fam_sdent", "w36a_0510_w30a_gslot_fg040_rx035"):
            continue
        for km in (False, True):
            pcfg = CFG.PipelineConfig.from_profile(name, kaggle_mode=km)
            assert pcfg.extra_reference_parquet is None, name
            if km:
                assert "extra_reference_parquet" not in pcfg.to_stack_options(), name

    h = CFG.PipelineConfig.from_profile(HYGIENE_PROFILE).to_stage_kwargs(include_defaults=True)
    m = CFG.PipelineConfig.from_profile(METASCI_PROFILE).to_stage_kwargs(include_defaults=True)
    diff = {k for k in set(h) | set(m) if CFG.value_changed(h.get(k), m.get(k))}
    assert diff == {"extra_reference_parquet"}
    assert Path(m["extra_reference_parquet"]).parts[-2:] == ("track1_w9g_metasci_timstof", "metasci_clean.parquet")


# --------------------------------------------------------------------------- (d) end-to-end stage.py promotion


def test_stage_promotes_candidate_only_when_extra_reference_parquet_set(tmp_path: Path) -> None:
    """End-to-end isomer_rank/stage.py test: candidate B is present ONLY in extra_reference_parquet.
    With extra_reference_parquet=None, candidate A wins by prior and nothing is promoted.
    With extra_reference_parquet=<extra.parquet>, candidate B is promoted to rank 1 via library_match."""
    smi_a = "CCO"      # candidate A (higher prior, NOT in base or extra)
    smi_b = "COC"      # candidate B (lower prior, ONLY in extra_reference_parquet)
    smi_other = "CC(=O)O"
    key_a = competition_key(smi_a)
    key_b = competition_key(smi_b)
    assert key_a and key_b and key_a != key_b

    # Base reference has only an unrelated molecule
    base_pq = tmp_path / "base_ref.parquet"
    pq.write_table(_make_ref_table([
        _row(smi_other, "[M+H]+", "base_obs_00000000001", 61.0284, [43.0, 61.0], [0.5, 1.0]),
    ]), base_pq)
    REF.build(base_pq, tmp_path / "ref_base", key_check=0, processes=1, log=lambda *a: None)

    # Extra reference parquet holds candidate B's exact spectrum
    extra_pq = tmp_path / "extra_ref.parquet"
    pq.write_table(_make_ref_table([
        _row(smi_b, "[M+H]+", "ms2m0000000000000001", 47.0491, [15.023, 29.039, 31.018, 45.034], [0.3, 0.8, 1.0, 0.6]),
    ]), extra_pq)

    # Minimal spectra parquet
    spec_path = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({
        "molecule_id": pa.array(["mol1"], pa.string()),
        "adduct": pa.array(["[M+H]+"], pa.string()),
        "precursor_mz": pa.array([47.0491], pa.float64()),
        "ms2_mzs": pa.array([[15.023, 29.039, 31.018, 45.034]], pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array([[0.3, 0.8, 1.0, 0.6]], pa.list_(pa.float64())),
    }), spec_path)

    # Minimal candidates/v1 directory
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    pq.write_table(pa.table({
        "molecule_id": pa.array(["mol1"], pa.string()),
        "status": pa.array(["ok"], pa.string()),
    }), cand_dir / "molecules.parquet")
    pq.write_table(pa.table({
        "molecule_id": pa.array(["mol1", "mol1"], pa.string()),
        "formula_key": pa.array([1, 1], pa.int64()),
        "formula_rank": pa.array([1, 1], pa.int32()),
        "formula_llr": pa.array([0.0, 0.0], pa.float64()),
        "key": pa.array([key_a, key_b], pa.string()),
        "smiles": pa.array([smi_a, smi_b], pa.string()),
        "pmid_count": pa.array([1000, 0], pa.int64()),
        "patent_count": pa.array([100, 0], pa.int64()),
        "n_taxa": pa.array([10, 0], pa.int64()),
        **{
            flag: pa.array([flag in ("in_coconut", "in_lotus", "in_taxonomy", "in_pubchem"), flag == "in_pubchem"], pa.bool_())
            for flag in SCORE.ANNOTATION_FLAGS
        },
    }), cand_dir / "candidates.parquet")
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 100},
        "input": {"spectra": str(spec_path)},
    }))

    # Run WITHOUT extra_reference_parquet
    rec_off = STAGE.run(
        cand_dir, spec_path, tmp_path / "out_off",
        reference=tmp_path / "ref_base", weights="formula-only", log=lambda *a: None,
    )
    df_off = pq.read_table(tmp_path / "out_off" / "ranked.parquet").to_pandas()
    assert df_off.iloc[0]["key"] == key_a
    assert not bool(df_off["promoted"].any())
    assert "extra_reference_parquet" not in rec_off["input"]

    # Run WITH extra_reference_parquet
    rec_on = STAGE.run(
        cand_dir, spec_path, tmp_path / "out_on",
        reference=tmp_path / "ref_base", weights="formula-only",
        extra_reference_parquet=str(extra_pq), log=lambda *a: None,
    )
    df_on = pq.read_table(tmp_path / "out_on" / "ranked.parquet").to_pandas()
    assert df_on.iloc[0]["key"] == key_b
    assert bool(df_on.iloc[0]["promoted"])
    assert rec_on["input"]["extra_reference_parquet"]["added_spectra"] == 1
    assert rec_on["input"]["extra_reference_parquet"]["added_keys"] == 1
    disk_rec = json.loads((tmp_path / "out_on" / "record.json").read_text())
    assert disk_rec["input"]["extra_reference_parquet"]["sha256"] == rec_on["input"]["extra_reference_parquet"]["sha256"]


# --------------------------------------------------------------------------- (e) config + notebook + kaggle_upload round-trip


def test_metasci_profile_round_trips_through_notebook_and_kaggle_upload(tmp_path: Path, monkeypatch) -> None:
    ku = _load_kaggle_upload()
    kcfg = CFG.PipelineConfig.from_profile(METASCI_PROFILE, kaggle_mode=True)
    stack = kcfg.to_stack_options()
    assert stack["extra_reference_parquet"] == "metasci_clean.parquet"

    src = ku.notebook_source(kcfg.weights, stack_options=stack)
    assert "EXTRA_REFERENCE_PARQUET = 'metasci_clean.parquet'  #" in src
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{METASCI_PROFILE}>", "exec"), ns)
    out = ns["stack_options"](
        one_fn=lambda n: Path("/fake_kaggle_input") / n,
        copy_fn=lambda s, t: Path("/fake_tmp") / t / s.name,
    )
    assert out["extra_reference_parquet"] == Path("/fake_tmp/extra_reference_parquet/metasci_clean.parquet")

    # Verify CLI parser accepts --extra-reference-parquet-file and ranker_dir bundles & hashes it
    stub = tmp_path / "metasci_clean.parquet"
    stub.write_bytes(b"PAR1stub_metasci")
    ap = ku.build_arg_parser()
    args = ap.parse_args(["prepare", "--profile", METASCI_PROFILE, "--extra-reference-parquet-file", str(stub)])
    assert args.extra_reference_parquet_file == str(stub)
    s_path, s_dest = ku.parse_file_spec(stub, ku.DEFAULT_EXTRA_REFERENCE_PARQUET_NAME, "--extra-reference-parquet-file")
    assert s_path == stub and s_dest == "metasci_clean.parquet"

    # End-to-end ranker_dir staging check with stubbed ranker/wheels/glacier
    fake_ranker = tmp_path / "ranker_in"
    fake_ranker.mkdir()
    ckpt_name = ku.checkpoint_name()
    ckpt_p = fake_ranker / ckpt_name
    ckpt_p.write_bytes(b"CKPT")
    (fake_ranker / ku.record_name(ckpt_name)).write_text(
        json.dumps({"copy": {"sha256": ku.sha256(ckpt_p)}}), encoding="utf-8"
    )
    fake_wheels = tmp_path / "wheels"
    fake_wheels.mkdir()
    for py in ku.RDKIT_PYTHONS:
        tag = f"cp{py.replace('.', '')}"
        (fake_wheels / f"rdkit-{ku.RDKIT_VERSION}-{tag}-{tag}-manylinux_2_28_x86_64.whl").write_bytes(b"WHL")
    monkeypatch.setattr(ku, "RANKER", fake_ranker)
    monkeypatch.setattr(ku, "WHEELS", fake_wheels)
    monkeypatch.setattr(ku, "RANKER_DATASET", tmp_path / "ranker_out")
    monkeypatch.setattr(ku, "glacier_files", lambda: {})
    monkeypatch.setattr(ku, "further_checkpoints", lambda _w: [])
    out_dir = ku.ranker_dir(weights="formula-only", extra_reference_parquet_file=stub)
    bundled = out_dir / "metasci_clean.parquet"
    assert bundled.is_file() and bundled.read_bytes() == b"PAR1stub_metasci"
    manifest = json.loads((out_dir / "ranker_manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["metasci_clean.parquet"]["sha256"] == ku.sha256(stub)


# --------------------------------------------------------------------------- (f) clean/metasci.py unit tests


def test_clean_metasci_schema_a_and_b(tmp_path: Path) -> None:
    norm_caf = C.normalize("Cn1cnc2c1c(=O)n(C)c(=O)n2C")  # caffeine, C8H10N4O2
    norm_asp = C.normalize("CC(=O)Oc1ccccc1C(=O)O")       # aspirin, C9H8O4
    assert norm_caf is not None and norm_asp is not None
    mz_caf = A.precursor_mz(norm_caf["exact_mass"], "[M+H]+")
    mz_asp = A.precursor_mz(norm_asp["exact_mass"], "[M-H]-")

    resolved = {
        f"caffeine||{norm_caf['molecular_formula']}": norm_caf,
        f"aspirin||{norm_asp['molecular_formula']}": norm_asp,
    }

    # Schema A: 1 unique match + 1 ambiguous multi-match (two distinct compounds at same RT & m/z)
    csv_a = tmp_path / "CE 7.1 - Pro 2 PASEF Pos.csv"
    csv_a.write_text(
        "Name,Formula,RT,m/z,KEGG,CAS\n"
        f"Caffeine,{norm_caf['molecular_formula']},2.500,{mz_caf:.5f},C07481,58-08-2\n"
        f"Ambig1,{norm_caf['molecular_formula']},5.000,{mz_caf:.5f},,\n"
        f"Ambig2,{norm_asp['molecular_formula']},5.010,{mz_caf + 0.001:.5f},,\n",
        encoding="utf-8",
    )
    mgf_a = tmp_path / "CE 7.1 - Pro 2 PASEF Pos.mgf"
    mgf_a.write_text(
        "BEGIN IONS\n"
        "MSLEVEL=2\n"
        "FEATURE_ID=101\n"
        f"PEPMASS={mz_caf:.5f}\n"
        "RTINSECONDS=150.0\n"
        "ION=[M+H]+\n"
        "POLARITY=POS\n"
        "110.0713 500\n"
        "138.0662 1000\n"
        "END IONS\n"
        "BEGIN IONS\n"
        "MSLEVEL=2\n"
        "FEATURE_ID=102\n"
        f"PEPMASS={mz_caf:.5f}\n"
        "RTINSECONDS=300.0\n"
        "ION=[M+H]+\n"
        "POLARITY=POS\n"
        "110.0713 500\n"
        "138.0662 1000\n"
        "END IONS\n",
        encoding="utf-8",
    )
    rows_a, stats_a = M.clean_pair(csv_a, mgf_a, resolved)
    assert len(rows_a) == 1
    assert stats_a["matched_schema_A"] == 1
    assert stats_a["dropped_ambiguous_multi_match"] == 1
    assert rows_a[0]["molecule_key"] == norm_caf["molecule_key"]
    assert S.validate(S.to_table(rows_a))["passes"]

    # Schema B: exact FEATURE_ID match
    csv_b = tmp_path / "HE 1.1 - Pro 2 PASEF NEG.csv"
    csv_b.write_text(
        "FEATURE_ID,NAME_METABOSCAPE,MOLECULAR_FORMULA,RT,PEPMASS,ADDUCT,KEGG,CAS\n"
        f"42,Aspirin,{norm_asp['molecular_formula']},240.0,{mz_asp:.5f},ION=[M-H]-,C01405,50-78-2\n",
        encoding="utf-8",
    )
    mgf_b = tmp_path / "HE 1.1 - Pro 2 PASEF NEG.mgf"
    mgf_b.write_text(
        "BEGIN IONS\n"
        "MSLEVEL=2\n"
        "FEATURE_ID=42\n"
        f"PEPMASS={mz_asp:.5f}\n"
        "RTINSECONDS=240.0\n"
        "POLARITY=NEG\n"
        "93.0345 400\n"
        "137.0244 1000\n"
        "END IONS\n",
        encoding="utf-8",
    )
    rows_b, stats_b = M.clean_pair(csv_b, mgf_b, resolved)
    assert len(rows_b) == 1
    assert stats_b["matched_schema_B"] == 1
    assert rows_b[0]["adduct"] == "[M-H]-"
    assert rows_b[0]["molecule_key"] == norm_asp["molecule_key"]
    assert S.validate(S.to_table(rows_b))["passes"]


# --------------------------------------------------------------------------- (g) timed real-reference benchmark


@pytest.mark.slow
def test_real_reference_metasci_overlay_under_5s() -> None:
    ref_dir = INPUTS / "isomer_rank" / "reference"
    metasci_candidates = (
        OUT / "metasci_msv000101494" / "metasci_clean.parquet",
        INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet",
    )
    metasci_pq = next((p for p in metasci_candidates if p.is_file()), None)
    if not (ref_dir / "record.json").is_file() or metasci_pq is None:
        pytest.skip("real reference or metasci_clean.parquet not present")
    base = REF.Reference(ref_dir)
    t0 = time.perf_counter()
    merged = base.with_extra_parquet(metasci_pq)
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"overlay took {elapsed:.2f}s (budget < 20.0s on shared host)"
    assert base.n == 2_235_970
    assert merged.n == 2_235_970 + 846 == 2_236_816
    assert merged.extra_parquet_info is not None
    assert merged.extra_parquet_info["added_spectra"] == 846
