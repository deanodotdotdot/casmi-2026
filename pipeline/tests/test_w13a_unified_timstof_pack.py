"""Unit, integrity, and zero-leakage tests for W13-A3 unified timsTOF training pack.

Covers:
  - Pure builder helpers (`clean_peaks`, `extract_ce`, `is_cho_counts`, `compute_fp_and_verify_mol`,
    `strip_stereo=False` preservation, main-checkout `build/` write guard, trainer contract).
  - Built-pack verification when `w13_unified_timstof_pack/` exists in worktree `OUT` or `INPUTS`:
    exact schema parity between real and sim spectra, `0` full-key & `0` `IK14` overlap with
    `collect_banned_keys()` (`casmi_files_read == 0`), RDKit recomputation check on `ik14`,
    `morgan4096_packed.npy` and `maccs166_packed.npy` bit-exact verification, `0` empty/NaN spectra,
    `enveda-180` + MetaSci + IIMN + GLACIER v2 counts, stereo token preservation, and `>= 50%` CHO
    hard-negative CSR index consistency.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from pipeline.formula.rules import pack_keys, parse_formula
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.paths import INPUTS, OUT, ROOT

pytestmark = pytest.mark.slow

BUILDER_PATH = ROOT / "pipeline" / "results" / "shared_w13_timstof_pack" / "build_unified_timstof_pack.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("_w13a3_builder", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_pack_dir() -> Path | None:
    for base in (OUT, INPUTS):
        cand = base / "w13_unified_timstof_pack"
        if (cand / "manifest.json").is_file():
            return cand
    return None


# ============================================================================== Unit tests (always run)


def test_trainer_contract_and_adducts() -> None:
    B = _load_builder()
    assert B.TRAINER_CONTRACT["use_instrument_token"] is False
    assert B.TRAINER_CONTRACT["strip_stereo"] is False
    assert B.TRAINER_CONTRACT["casmi_files_read"] == 0
    assert B.TRAINER_CONTRACT["recommended_batch_size"] == 512
    assert len(B.COMPETITION_ADDUCTS) == 10
    assert "[M+H]+" in B.COMPETITION_ADDUCT_SET
    assert "[M-H]-" in B.COMPETITION_ADDUCT_SET
    assert "[M+CH2O2-H]-" in B.COMPETITION_ADDUCT_SET
    assert "[M-H2O+H]+" in B.COMPETITION_ADDUCT_SET


def test_clean_peaks_filters_nan_inf_nonpos_sorts_and_normalizes() -> None:
    B = _load_builder()
    assert B.clean_peaks([], []) is None
    assert B.clean_peaks([float("nan"), -5.0, 100.0], [1.0, 1.0, 0.0]) is None

    res = B.clean_peaks(
        [300.1, 100.2, float("inf"), 200.5, 50.0],
        [50.0, 200.0, 999.0, 100.0, -1.0],
        max_peaks=2,
    )
    assert res is not None
    mzs, intens = res
    assert len(mzs) == 2
    assert mzs == sorted(mzs)
    assert np.isclose(mzs[0], 100.2, atol=1e-4)
    assert np.isclose(mzs[1], 200.5, atol=1e-4)
    assert np.isclose(max(intens), 1.0, atol=1e-6)
    assert np.isclose(intens[0], 1.0, atol=1e-6)
    assert np.isclose(intens[1], 0.5, atol=1e-6)


def test_extract_ce_handles_scalar_list_stepped_and_missing() -> None:
    B = _load_builder()
    assert B.extract_ce(None) == (-1.0, False)
    assert B.extract_ce(float("nan")) == (-1.0, False)
    assert B.extract_ce([]) == (-1.0, False)
    assert B.extract_ce(40.0) == (40.0, False)
    assert B.extract_ce([20.0]) == (20.0, False)
    ce, stepped = B.extract_ce([20.0, 40.0, 60.0])
    assert stepped is True
    assert np.isclose(ce, 40.0)


def test_is_cho_counts_and_formula_key() -> None:
    B = _load_builder()
    c_glc = parse_formula("C6H12O6")
    c_hex = parse_formula("C6H14")
    c_chno = parse_formula("C6H13NO2")
    c_cl = parse_formula("C6H11ClO5")
    assert c_glc is not None and c_hex is not None and c_chno is not None and c_cl is not None
    assert B.is_cho_formula_key(int(pack_keys(c_glc[None, :])[0])) is True
    assert B.is_cho_formula_key(int(pack_keys(c_hex[None, :])[0])) is False
    assert B.is_cho_formula_key(int(pack_keys(c_chno[None, :])[0])) is False
    assert B.is_cho_formula_key(int(pack_keys(c_cl[None, :])[0])) is False


def test_compute_fp_and_verify_mol_preserves_stereo_and_matches_rdkit() -> None:
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    B = _load_builder()
    smi_stereo = "C[C@H](O)C(=O)O"  # L-lactic acid with stereo token '@'
    assert B.has_stereo_tokens(smi_stereo) is True

    res = B.compute_fp_and_verify_mol(smi_stereo)
    assert res is not None
    assert len(res["rdkit_ik14"]) == 14
    assert res["is_cho"] is True
    assert res["formula_str"] == "C3H6O3"
    assert res["morgan_packed"].shape == (512,)
    assert res["morgan_packed"].dtype == np.uint8
    assert res["maccs_packed"].shape == (21,)
    assert res["maccs_packed"].dtype == np.uint8

    # Verify bit-exact Morgan-4096 and MACCS-166 unpacking
    mol = Chem.MolFromSmiles(smi_stereo)
    assert mol is not None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    exp_morgan = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
    got_morgan = np.unpackbits(res["morgan_packed"], bitorder="big")
    assert np.array_equal(got_morgan, exp_morgan)

    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    exp_maccs = np.zeros(166, dtype=np.uint8)
    for b in maccs_bv.GetOnBits():
        if 1 <= b <= 166:
            exp_maccs[b - 1] = 1
    got_maccs = np.unpackbits(res["maccs_packed"], bitorder="big")[:166]
    assert np.array_equal(got_maccs, exp_maccs)


def test_fp_worker_init_and_chunk_filters_banned_and_preserves_stereo() -> None:
    B = _load_builder()
    smi_ok = "C[C@H](O)C(=O)O"  # L-lactic acid, IK14 = JVTAAEKCZFNVCJ
    smi_ban = "CCO"  # Ethanol, IK14 = LFQSCWFLJHTTHZ
    B._fp_worker_init(["LFQSCWFLJHTTHZ"], ["LFQSCWFLJHTTHZ"], nice_increment=0)
    res = B._fp_worker_chunk(
        [
            ("JVTAAEKCZFNVCJ", smi_ok, "JVTAAEKCZFNVCJ", 0, "C3H6O3", False),
            ("FAKEKEY0000001", smi_ban, "FAKEKEY0000001", 0, "C2H6O", False),  # caught by RDKit IK14 recheck!
            ("BADSMI00000001", "not_a_smiles!!!", "", 0, "", False),
        ]
    )
    assert res["n_banned_rdkit"] == 1
    assert res["n_invalid"] == 1
    assert res["ik14s"] == ["JVTAAEKCZFNVCJ"]
    assert res["smiles"] == [smi_ok]  # stereo token '@' preserved
    assert res["morgan"].shape == (1, 512)
    assert res["maccs"].shape == (1, 21)


def test_refuses_writing_to_main_build() -> None:
    B = _load_builder()
    with pytest.raises(RuntimeError, match="Refusing to write inside main checkout build"):
        B.build_unified_timstof_pack(
            out_dir=INPUTS / "should_never_write_here",
            combined_path=Path("/nonexistent"),
            metasci_path=Path("/nonexistent"),
            iimn_path=Path("/nonexistent"),
            coconut_g2_path=Path("/nonexistent"),
            cho50k_g2_shards=[],
            index_dir=Path("/nonexistent"),
        )


# ============================================================================== Built-pack integrity & leakage tests


def test_built_pack_manifest_hashes_and_contract() -> None:
    pack_dir = _resolve_pack_dir()
    if pack_dir is None:
        pytest.skip("w13_unified_timstof_pack not built in OUT or INPUTS")

    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "w13_unified_timstof_pack/v1"
    assert manifest["casmi_files_read"] == 0
    assert manifest["trainer_contract"]["use_instrument_token"] is False
    assert manifest["trainer_contract"]["strip_stereo"] is False
    assert manifest["anti_leakage"]["final_full_key_overlap"] == 0
    assert manifest["anti_leakage"]["final_ik14_overlap"] == 0
    assert manifest["anti_leakage"]["ban_list_stats"]["casmi_files_read"] == 0
    assert manifest["hard_negatives"]["cho_fraction"] >= 0.50

    required_files = (
        "real_spectra.parquet",
        "sim_spectra.parquet",
        "molecules.parquet",
        "morgan4096_packed.npy",
        "maccs166_packed.npy",
        "formula_hard_negatives.parquet",
        "formula_hard_negatives_csr.npz",
    )
    for fname in required_files:
        fpath = pack_dir / fname
        assert fpath.is_file(), f"Missing pack artifact: {fpath}"
        assert fpath.stat().st_size == manifest["files"][fname]["bytes"]
        assert len(manifest["files"][fname]["sha256"]) == 64


@pytest.mark.slow
def test_built_pack_zero_leakage_and_rdkit_fp_recheck() -> None:
    pack_dir = _resolve_pack_dir()
    if pack_dir is None:
        pytest.skip("w13_unified_timstof_pack not built in OUT or INPUTS")

    B = _load_builder()
    banned, bstats = collect_banned_keys()
    assert bstats["casmi_files_read"] == 0
    banned_full = set(banned)
    banned14 = {k[:14] for k in banned if k}

    # 1. Check 100% of stored IK14s across ALL four tables
    for fname in ("molecules.parquet", "real_spectra.parquet", "sim_spectra.parquet", "formula_hard_negatives.parquet"):
        col = pq.read_table(pack_dir / fname, columns=["ik14"])["ik14"].to_pylist()
        hits = [k for k in col if B.is_key_banned(k, banned_full, banned14)]
        assert len(hits) == 0, f"Leakage in {fname}: {len(hits)} hits (first: {hits[:5]})"

    # 2. RDKit recomputation check on a deterministic sample of 1,000 molecules (train + hard_neg_only + stereo)
    mols = pq.read_table(
        pack_dir / "molecules.parquet",
        columns=["mol_idx", "ik14", "smiles", "is_train_mol", "is_hard_neg_only", "has_stereo_tokens"],
    )
    n_mols = mols.num_rows
    morgan = np.load(pack_dir / "morgan4096_packed.npy", mmap_mode="r")
    maccs = np.load(pack_dir / "maccs166_packed.npy", mmap_mode="r")
    assert morgan.shape == (n_mols, 512)
    assert maccs.shape == (n_mols, 21)

    rng = np.random.default_rng(1337)
    sample_idx = np.sort(rng.choice(n_mols, size=min(1000, n_mols), replace=False))
    from rdkit.Chem import rdFingerprintGenerator

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    smis = mols["smiles"].to_pylist()
    ik14s = mols["ik14"].to_pylist()
    for idx in sample_idx.tolist():
        res = B.compute_fp_and_verify_mol(smis[idx], morgan_gen=mgen)
        assert res is not None, f"RDKit failed to parse mol_idx={idx}: {smis[idx]!r}"
        assert res["rdkit_ik14"] == ik14s[idx], f"IK14 mismatch at mol_idx={idx}"
        assert not B.is_key_banned(res["rdkit_ik14"], banned_full, banned14)
        assert np.array_equal(morgan[idx], res["morgan_packed"]), f"Morgan FP mismatch at mol_idx={idx}"
        assert np.array_equal(maccs[idx], res["maccs_packed"]), f"MACCS FP mismatch at mol_idx={idx}"


def test_built_pack_schema_parity_stereo_and_csr_consistency() -> None:
    pack_dir = _resolve_pack_dir()
    if pack_dir is None:
        pytest.skip("w13_unified_timstof_pack not built in OUT or INPUTS")

    B = _load_builder()
    pf_real = pq.ParquetFile(pack_dir / "real_spectra.parquet")
    pf_sim = pq.ParquetFile(pack_dir / "sim_spectra.parquet")
    assert pf_real.schema_arrow == B.SPECTRA_SCHEMA
    assert pf_sim.schema_arrow == B.SPECTRA_SCHEMA

    mols = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "has_stereo_tokens", "is_train_mol"])
    n_mols = mols.num_rows
    mol_idx_arr = mols["mol_idx"].to_numpy()
    assert np.array_equal(mol_idx_arr, np.arange(n_mols, dtype=np.int32))
    assert int(mols["has_stereo_tokens"].to_numpy().sum()) > 50_000  # strip_stereo=False verified

    # Check real_spectra metadata & zero empty/NaN
    real_meta = pq.read_table(
        pack_dir / "real_spectra.parquet",
        columns=["mol_idx", "adduct", "precursor_mz", "ce_ev", "is_e180", "is_real_timstof_non_e180", "source_kind", "num_peaks"],
    )
    assert real_meta.num_rows > 1_400_000
    assert int(real_meta["is_e180"].to_numpy().sum()) > 700_000
    assert int(real_meta["is_real_timstof_non_e180"].to_numpy().sum()) >= 800
    assert set(real_meta["adduct"].to_pylist()).issubset(B.COMPETITION_ADDUCT_SET)
    assert int(real_meta["num_peaks"].to_numpy().min()) >= 1
    assert np.isfinite(real_meta["precursor_mz"].to_numpy()).all()
    assert np.isfinite(real_meta["ce_ev"].to_numpy()).all()
    r_midx = real_meta["mol_idx"].to_numpy()
    assert int(r_midx.min()) >= 0 and int(r_midx.max()) < n_mols

    # Check sim_spectra metadata & zero empty/NaN
    sim_meta = pq.read_table(
        pack_dir / "sim_spectra.parquet",
        columns=["mol_idx", "adduct", "precursor_mz", "ce_ev", "is_e180", "source_kind", "num_peaks"],
    )
    assert sim_meta.num_rows > 1_000_000
    assert int(sim_meta["is_e180"].to_numpy().sum()) == 0
    assert set(sim_meta["adduct"].to_pylist()).issubset(B.COMPETITION_ADDUCT_SET)
    assert int(sim_meta["num_peaks"].to_numpy().min()) >= 1
    assert np.isfinite(sim_meta["precursor_mz"].to_numpy()).all()
    assert np.isfinite(sim_meta["ce_ev"].to_numpy()).all()
    s_midx = sim_meta["mol_idx"].to_numpy()
    assert int(s_midx.min()) >= 0 and int(s_midx.max()) < n_mols

    # Check CSR hard-negative index consistency & >= 50% CHO
    hn_tbl = pq.read_table(pack_dir / "formula_hard_negatives.parquet", columns=["mol_idx", "is_cho"])
    csr = np.load(pack_dir / "formula_hard_negatives_csr.npz")
    assert len(csr["indptr"]) == len(csr["formula_keys"]) + 1
    assert int(csr["indptr"][-1]) == len(csr["mol_indices"]) == hn_tbl.num_rows
    assert int(csr["mol_indices"].min()) >= 0 and int(csr["mol_indices"].max()) < n_mols
    cho_frac = float(hn_tbl["is_cho"].to_numpy().mean())
    assert cho_frac >= 0.50, f"Expected >= 50% CHO hard negatives, got {cho_frac:.4f}"
