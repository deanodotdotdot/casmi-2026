"""Unit tests for Wave 14-3 T25 ICEBERG 2.1 timsTOF Alkali & Dehydration Pack."""
from __future__ import annotations

import ast
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.subformula_ranker import alkali_sim_pack as ASP
from pipeline.subformula_ranker.sim_augment import RealTemplateBank, SimAugmentConfig
from pipeline.subformula_ranker.tokenizer import TokenizerConfig, apply_sim_subformula_dropout, tokenize_spectrum

pytestmark = pytest.mark.slow


def test_spectra_schema_exact_15_columns() -> None:
    expected = [
        ("mol_idx", pa.int32()),
        ("ik14", pa.string()),
        ("formula_key", pa.uint64()),
        ("formula_str", pa.string()),
        ("polarity", pa.string()),
        ("adduct", pa.string()),
        ("precursor_mz", pa.float32()),
        ("ce_ev", pa.float32()),
        ("is_stepped_ce", pa.bool_()),
        ("is_e180", pa.bool_()),
        ("is_real_timstof_non_e180", pa.bool_()),
        ("source_kind", pa.string()),
        ("mz", pa.list_(pa.float32())),
        ("inten", pa.list_(pa.float32())),
        ("num_peaks", pa.int16()),
    ]
    assert [(f.name, f.type) for f in ASP.SPECTRA_SCHEMA] == expected


def test_pg02_adduct_dropout_rates_locked() -> None:
    assert ASP.PG02_ADDUCT_SUBFORMULA_DROPOUT == {
        "[M+Na]+": 0.46,
        "[M+K]+": 0.54,
        "[M-H2O+H]+": 0.20,
    }


def test_cu_watchdog_caps_and_projection() -> None:
    t0 = 1000.0
    wd = ASP.CUWatchdog(cu_cap=5.0, cu_per_hr=2.73, min_done_for_projection=100, start_monotonic=t0)
    # 1 hour elapsed -> 2.73 CU, 50% done -> projected 5.46 CU (< 5.0 * 1.15 = 5.75) -> OK
    st = wd.check(500, 1000, now=t0 + 3600.0)
    assert abs(st["elapsed_cu"] - 2.73) < 1e-3
    assert abs(st["projected_cu"] - 5.46) < 1e-3

    # Projection exceeds 1.15x cap (6.825 > 5.75) -> raises CUWatchdogExceeded
    with pytest.raises(ASP.CUWatchdogExceeded):
        wd.check(400, 1000, now=t0 + 3600.0)

    # Elapsed exceeds hard cap -> raises CUWatchdogExceeded
    with pytest.raises(ASP.CUWatchdogExceeded):
        wd.check(10, 1000, now=t0 + 7000.0)


def test_strict_ban_loader_fails_loudly_on_missing_files(tmp_path: Path) -> None:
    # Missing explicit banned-keys file
    with pytest.raises(FileNotFoundError):
        ASP.load_strict_banned_keys(banned_keys_file=tmp_path / "does_not_exist.txt")

    # Empty explicit banned-keys file
    empty_f = tmp_path / "empty.txt"
    empty_f.write_text("# comment only\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ASP.load_strict_banned_keys(banned_keys_file=empty_f)

    # Missing repo frozen ban files
    with pytest.raises(FileNotFoundError):
        ASP.load_strict_banned_keys(repo_root=tmp_path)


def test_dual_key_leakage_assertion_catches_ik14_and_competition_key() -> None:
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey
    from pipeline.formula_to_isomer import structures

    smi = "C[C@H](O)c1ccccc1"  # chiral SMILES (strip_stereo=False)
    ik14 = MolToInchiKey(Chem.MolFromSmiles(smi))[:14]
    ck = structures.competition_key(smi)
    assert ck is not None

    # Clean pass
    res = ASP.assert_zero_dual_key_leakage([smi], [ik14], {"ZZZZZZZZZZZZZZ"}, {"ZZZZZZZZZZZZZZ"})
    assert res == {"checked": 1, "ik14_hits": 0, "rdkit_ik14_hits": 0, "competition_key_hits": 0}

    # Catch IK14 leak
    with pytest.raises(RuntimeError, match="ANTI-LEAKAGE VIOLATION"):
        ASP.assert_zero_dual_key_leakage([smi], [ik14], set(), {ik14})

    # Catch competition_key leak even if stored ik14 string was spoofed
    with pytest.raises(RuntimeError, match="ANTI-LEAKAGE VIOLATION"):
        ASP.assert_zero_dual_key_leakage([smi], ["AAAAAAAAAAAAAA"], {ck}, set())


def test_pg02_dropout_preserves_continuous_mz_channels() -> None:
    mz = np.array([105.0335, 121.0284, 145.0624, 163.0730], dtype=np.float32)
    it = np.array([0.5, 0.8, 1.0, 0.4], dtype=np.float32)
    tok = tokenize_spectrum(mz, it, 163.0730, "C8H10O2", "[M+Na]+", cfg=TokenizerConfig())
    tok_d = apply_sim_subformula_dropout(
        tok,
        drop_prob=ASP.PG02_ADDUCT_SUBFORMULA_DROPOUT["[M+Na]+"],
        rng=np.random.default_rng(123),
        inplace=False,
    )
    assert np.array_equal(tok["peak_mz"], tok_d["peak_mz"])
    assert np.array_equal(tok["peak_nl_mz"], tok_d["peak_nl_mz"])
    assert np.array_equal(tok["peak_rel_inten"], tok_d["peak_rel_inten"])
    assert np.array_equal(tok["peak_mask"], tok_d["peak_mask"])


def test_project_l4_cost_math() -> None:
    proj = ASP.project_l4_cost(0.6, target_mols=80000, n_adducts=3, cu_per_hr=2.73)
    assert proj["target_spectra"] == 240000
    assert proj["l4_ref_55_spec_per_sec"]["est_cu"] < 4.0
    assert proj["l4_expected_from_cpu"]["est_cu"] < 6.0


def test_module_import_hygiene() -> None:
    src = Path(ASP.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pipeline.results")
                assert alias.name not in ("joblib", "pickle")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pipeline.results")
            assert mod not in ("joblib", "pickle")


def test_end_to_end_mini_generate_and_resume(tmp_path: Path) -> None:
    if not ASP.DEFAULT_ICEBERG_CKPT.is_file():
        pytest.skip("ICEBERG checkpoint not present")
    df = pd.DataFrame([
        {
            "mol_idx": 1,
            "ik14": "WAPNOHKVXSQRX",
            "smiles": "C[C@H](O)c1ccccc1",
            "formula_key": 12345,
            "formula_str": "C8H10O",
            "exact_mass": 122.073165,
        },
        {
            "mol_idx": 2,
            "ik14": "BSYNRYMUTXBXSQ",
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "formula_key": 67890,
            "formula_str": "C9H8O4",
            "exact_mass": 180.042259,
        },
    ])
    fallback = RealTemplateBank.default_fallback(seed=7, n=16)
    banks = {"global_real_mix": fallback, "[M+Na]+": fallback, "[M+K]+": fallback, "[M-H2O+H]+": fallback}
    out_dir = tmp_path / "mini_pack"
    res1 = ASP.generate_sharded_pack(
        df,
        out_dir,
        banks,
        device="cpu",
        processes=1,
        shard_size=1,
        seed=7,
        cu_cap=5.0,
        sim_aug_cfg=SimAugmentConfig(),
    )
    assert res1["total_rows"] == 6
    assert res1["nan_count"] == 0
    assert res1["empty_count"] == 0
    assert res1["resumed_shards"] == 0

    pf = pq.ParquetFile(out_dir / "alkali_dehyd_sim_spectra.parquet")
    assert pf.schema_arrow.remove_metadata() == ASP.SPECTRA_SCHEMA
    assert pf.schema_arrow.metadata[b"already_styled"] == b"true"
    assert pf.schema_arrow.metadata[b"styling_template_bank"] == b"legacy_pg01_real_mix"
    tbl = pf.read()
    assert tbl.num_rows == 6
    assert set(tbl["adduct"].to_pylist()) == set(ASP.TARGET_ADDUCTS)
    assert all(not x for x in tbl["is_e180"].to_pylist())
    assert all(x == ASP.SOURCE_KIND_ALKALI_SIM for x in tbl["source_kind"].to_pylist())

    # Second call should resume both shards cleanly
    res2 = ASP.generate_sharded_pack(
        df,
        out_dir,
        banks,
        device="cpu",
        processes=1,
        shard_size=1,
        seed=7,
        cu_cap=5.0,
        sim_aug_cfg=SimAugmentConfig(),
    )
    assert res2["resumed_shards"] == 2
    assert res2["n_molecules_simulated_here"] == 0
    assert res2["total_rows"] == 6


def test_banned_keys_expected_count_and_sha256_fail_loud(tmp_path: Path) -> None:
    bf = tmp_path / "bans.txt"
    bf.write_text("AAAAAAAAAAAAAA\nBBBBBBBBBBBBBB\n", encoding="utf-8")
    sha = ASP.file_sha256(bf)

    # Exact match passes
    full, ik, st = ASP.load_strict_banned_keys(banned_keys_file=bf, expected_count=2, expected_sha256=sha)
    assert len(full) == 2 and len(ik) == 2 and st["sha256"] == sha

    # Count mismatch fails loudly
    with pytest.raises(ValueError, match="count mismatch"):
        ASP.load_strict_banned_keys(banned_keys_file=bf, expected_count=3)

    # SHA-256 mismatch fails loudly
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ASP.load_strict_banned_keys(banned_keys_file=bf, expected_sha256="0" * 64)


def test_template_bank_npz_roundtrip(tmp_path: Path) -> None:
    bank = RealTemplateBank.default_fallback(seed=42, n=12)
    npz_p = tmp_path / "tpls.npz"
    meta = ASP.save_template_bank_npz(bank, npz_p, source_sha256="abc123")
    assert meta["n_templates"] == 12
    loaded = ASP.load_template_bank_npz(npz_p)
    assert len(loaded) == 12
    for a, b in zip(bank.templates, loaded.templates):
        assert np.allclose(a.sorted_inten, b.sorted_inten)
        assert abs(a.prec_ratio - b.prec_ratio) < 1e-6
        assert abs(a.ce_ev - b.ce_ev) < 1e-6
        assert a.is_stepped_ce == b.is_stepped_ce


def test_preselect_skips_competition_key_collision_without_crashing(tmp_path: Path) -> None:
    from pipeline.formula_to_isomer import structures

    smi_banned = "CC(=O)Oc1ccccc1C(=O)O"
    smi_clean = "C[C@H](O)c1ccccc1"
    ck_banned = structures.competition_key(smi_banned)
    assert ck_banned is not None

    mol_p = tmp_path / "molecules.parquet"
    df = pd.DataFrame([
        {
            "mol_idx": 1,
            "ik14": "SPOOFEDIK14AAA",  # bypasses fast ik14 pre-filter, caught by competition_key!
            "smiles": smi_banned,
            "formula_key": 1,
            "formula_str": "C9H8O4",
            "exact_mass": 180.042259,
            "in_coconut": True,
            "has_stereo_tokens": False,
        },
        {
            "mol_idx": 2,
            "ik14": "WAPNOHKVXSQRX",
            "smiles": smi_clean,
            "formula_key": 2,
            "formula_str": "C8H10O",
            "exact_mass": 122.073165,
            "in_coconut": True,
            "has_stereo_tokens": True,
        },
    ])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), mol_p)
    out_p = tmp_path / "selected.parquet"
    sel, info = ASP.preselect_coconut_molecules(
        mol_p,
        {ck_banned},
        set(),
        n_molecules=2,
        seed=1,
        processes=1,
        out_parquet=out_p,
    )
    assert len(sel) == 1
    assert sel.at[0, "smiles"] == smi_clean
    assert info["skipped_counts"]["skip_competition_key"] == 1
    assert info["final_competition_key_overlap"] == 0
    assert info["strip_stereo"] is False
    assert out_p.is_file()


def test_t25_code_tarball_contains_subformula_ranker(tmp_path: Path) -> None:
    import tarfile

    tar_p = ASP.build_t25_code_tarball(tmp_path / "code.tar.gz")
    with tarfile.open(tar_p, "r:gz") as tf:
        names = set(tf.getnames())
    assert "pipeline/subformula_ranker/alkali_sim_pack.py" in names
    assert "pipeline/subformula_ranker/sim_augment.py" in names
    assert "pipeline/subformula_ranker/tokenizer.py" in names
    assert "pipeline/iceberg/scorer.py" in names


def test_launch_colab_phase2_mocked_multi_session_resume_and_cu_cap(tmp_path: Path) -> None:
    import json
    import tarfile

    # Create dummy required inputs
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"ckpt")
    presel = tmp_path / "presel.parquet"
    presel.write_bytes(b"parquet")
    tpls = tmp_path / "tpls.npz"
    tpls.write_bytes(b"npz")

    out_dir = tmp_path / "out_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Seed a stale generate_report.json claiming "complete" — launcher MUST delete it before Segment 1!
    (out_dir / "generate_report.json").write_text(
        json.dumps({"generation": {"status": "complete", "stale": True}}),
        encoding="utf-8",
    )
    ledger_path = out_dir / "cu_ledger.jsonl"

    events: list[str] = []
    seg_counter = {"n": 0}

    class FakeColabSession:
        def __init__(self, session, out_d, *, gpus=(), ledger_path=None, ledger_extra=None, **_kw):
            self.session = session
            self.config_path = Path(out_d) / f"{session}.cfg"
            self._ledger = ledger_path

        def __enter__(self):
            seg_counter["n"] += 1
            # Stale generate_report.json must be cleared before each segment starts
            assert not (self.config_path.parent / "generate_report.json").exists()
            events.append(f"enter:{self.session}")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append(f"exit:{self.session}")
            if self._ledger is not None:
                with Path(self._ledger).open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"session": self.session, "spent_cu": 1.8}) + "\n")
            return False

    class FakeCC:
        ColabSession = FakeColabSession

        @staticmethod
        def upload_file_chunked(session, local_path, remote_path, cfg):
            events.append(f"upload:{session}:{Path(remote_path).name}")
            return "sha"

        @staticmethod
        def exec_python(session, code, cfg, **_kw):
            if "rdkit" in code:
                events.append(f"setup_rdkit:{session}")
            elif "PACKED_SHARDS" in code:
                events.append(f"pack_shards:{session}")

        @staticmethod
        def launch_detached_job(session, remote_cmd, cfg, job_prefix=""):
            events.append(f"launch:{session}")
            assert "--preselected-molecules" in remote_cmd
            assert "--templates-npz" in remote_cmd
            assert "--expected-banned-count" in remote_cmd
            assert "--expected-banned-sha256" in remote_cmd

        @staticmethod
        def poll_remote_job(session, cfg, job_prefix="", timeout_seconds=3000):
            events.append(f"poll:{session}")
            if seg_counter["n"] == 1:
                # Simulate poll timeout on segment 1 — launcher MUST still download shards!
                raise TimeoutError("simulated segment 1 poll timeout")
            return {"status": "DONE:0"}

        @staticmethod
        def download_file_chunked(session, remote_path, local_path, cfg):
            lp = Path(local_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            name = Path(remote_path).name
            events.append(f"download:{session}:{name}")
            if name == "shards_out.tar.gz":
                with tarfile.open(lp, "w:gz") as tf:
                    sh_idx = seg_counter["n"] - 1
                    dummy = tmp_path / f"tmp_shard_{sh_idx:04d}.parquet"
                    dummy.write_bytes(b"SHARD")
                    tf.add(dummy, arcname=f"shard_{sh_idx:04d}.parquet")
            elif name == "generate_report.json":
                st = "partial_resume_ready" if seg_counter["n"] == 1 else "complete"
                lp.write_text(json.dumps({"generation": {"status": st}}), encoding="utf-8")
            elif name == "alkali_dehyd_sim_spectra.parquet":
                if seg_counter["n"] >= 2:
                    lp.write_bytes(b"FINAL_PARQUET")
                else:
                    raise FileNotFoundError("not complete yet")
            return "sha"

    res = ASP.launch_colab_phase2(
        session="t25-test",
        out_dir=out_dir,
        preselected_molecules=presel,
        templates_npz=tpls,
        n_molecules=4000,
        shard_size=2000,
        cu_cap=5.5,
        max_segment_wall_seconds=2400,
        max_segments=3,
        checkpoint=ckpt,
        colab_module=FakeCC,
    )
    assert res["status"] == "complete"
    assert len(res["segments"]) == 2
    assert (out_dir / "shards" / "shard_0000.parquet").is_file()
    assert (out_dir / "shards" / "shard_0001.parquet").is_file()
    assert "setup_rdkit:t25-test-s1" in events
    assert "upload:t25-test-s2:resume_shards.tar.gz" in events
    assert res["cumulative_cu_ledger"] == 3.6

    # Test undercounting ledger row: spent_cu=0.10 lags behind elapsed_s=3600s (2.73 CU) -> must count 2.73 CU!
    under_ledger = tmp_path / "under_ledger.jsonl"
    under_ledger.write_text(
        json.dumps({"session": "s1", "allocated_gpu": "L4", "spent_cu": 0.10, "elapsed_s": 3600.0}) + "\n",
        encoding="utf-8",
    )
    assert abs(ASP.read_cumulative_ledger_cu(under_ledger) - 2.73) < 1e-3

    # Test shared-account multi-VM concurrency row: spent_cu=10.05 >> 1.5 * 2.01 -> attributes 2.01 * 1.10 = 2.21 CU
    multi_ledger = tmp_path / "multi_ledger.jsonl"
    multi_ledger.write_text(
        json.dumps({"session": "s1", "allocated_gpu": "L4", "spent_cu": 10.05, "elapsed_s": 2652.4}) + "\n"
        + json.dumps({"session": "s0", "allocated_gpu": None, "spent_cu": 0.0, "elapsed_s": 197.4}) + "\n",
        encoding="utf-8",
    )
    assert abs(ASP.read_cumulative_ledger_cu(multi_ledger) - round((2652.4 / 3600.0) * 2.73 * 1.10, 4)) < 1e-3

    # Test nearly-exhausted budget: 4.80 CU spent out of 5.50 CU cap -> rem=0.70 CU -> 923s - 900s = 23s < 300s -> refuses!
    near_out = tmp_path / "near_exhausted"
    near_out.mkdir(parents=True, exist_ok=True)
    (near_out / "cu_ledger.jsonl").write_text(
        json.dumps({"session": "s1", "allocated_gpu": "L4", "spent_cu": 4.80, "elapsed_s": 6330.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ASP.CUWatchdogExceeded, match="budget nearly exhausted"):
        ASP.launch_colab_phase2(
            session="t25-nearcap",
            out_dir=near_out,
            preselected_molecules=presel,
            templates_npz=tpls,
            n_molecules=4000,
            shard_size=2000,
            cu_cap=5.5,
            max_segment_wall_seconds=2400,
            max_segments=3,
            checkpoint=ckpt,
            colab_module=FakeCC,
        )
