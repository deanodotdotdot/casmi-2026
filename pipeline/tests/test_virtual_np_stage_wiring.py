"""Tests for Track 2A grounded virtual natural products wiring into config, notebook, stage, and submission."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import config as CFG
from pipeline import submission
from pipeline.deploy import notebook
from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer.index import INDEX_FILE, KEY_LAYOUT, KEYS_FILE, RECORD_FILE, SCHEMA as INDEX_SCHEMA, STARTS_FILE
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import stage as IR


def _make_synthetic_fixture(tmp_path: Path):
    """Create a minimal self-contained synthetic index, reference library, spectra, and candidates fixture.

    Target formula: C7H8O (anisole = COc1ccccc1, cresols = Cc1ccccc1O, Cc1cccc(O)c1, Cc1ccc(O)cc1, benzyl alcohol = OCc1ccccc1).
    Parent in reference library: phenol (Oc1ccccc1, C6H6O) -> o_methylation (+CH2) produces anisole (COc1ccccc1, C7H8O).
    We intentionally omit anisole from the index so it is strictly novel (Class 3), while putting 5 known C7H8O
    isomers in the index and in candidates.parquet (with 1 library-promoted hit on mol_lib).
    """
    from rdkit import Chem

    def _canon(s: str) -> tuple[str, str]:
        m = Chem.MolFromSmiles(s)
        assert m is not None, s
        smi = Chem.MolToSmiles(m, canonical=True)
        key = structures.competition_key(smi)
        assert key and len(key) == 14
        return smi, key

    parent_smi, parent_key = _canon("Oc1ccccc1")  # phenol C6H6O
    known_raw = [
        "Cc1ccccc1O",      # o-cresol
        "Cc1cccc(O)c1",    # m-cresol
        "Cc1ccc(O)cc1",    # p-cresol
        "OCc1ccccc1",      # benzyl alcohol
        "CC1=CC(=O)C=CC1", # cyclohexadienone isomer (C7H8O)
    ]
    known_pairs = [_canon(s) for s in known_raw]
    novel_smi, novel_key = _canon("COc1ccccc1")  # anisole (omitted from index!)
    assert novel_key not in {k for _, k in known_pairs}

    fk_parent = int(rules.pack_keys(np.array([[6, 6, 0, 1, 0, 0, 0, 0, 0, 0]], np.int64))[0])
    fk_target = int(rules.pack_keys(np.array([[7, 8, 0, 1, 0, 0, 0, 0, 0, 0]], np.int64))[0])

    # 1. Build synthetic isomer index (sorted by formula_key)
    idx_dir = tmp_path / "index"
    idx_dir.mkdir(parents=True)
    idx_rows = [
        (fk_parent, parent_key, parent_smi, True, True, True, 10, 5, 3),
    ] + [
        (fk_target, k, s, i == 0, False, False, 5 - i, 1, 1)
        for i, (s, k) in enumerate(known_pairs)
    ]
    idx_rows.sort(key=lambda r: (r[0], r[1]))
    fks_arr = np.array([r[0] for r in idx_rows], dtype=np.uint64)
    idx_cols = {
        "formula_key": pa.array(fks_arr, pa.uint64()),
        "key": pa.array([r[1] for r in idx_rows], pa.string()),
        "smiles": pa.array([r[2] for r in idx_rows], pa.string()),
        "in_library": pa.array([r[3] for r in idx_rows], pa.bool_()),
        "in_coconut": pa.array([r[4] for r in idx_rows], pa.bool_()),
        "in_taxonomy": pa.array([r[5] for r in idx_rows], pa.bool_()),
        "pmid_count": pa.array([r[6] for r in idx_rows], pa.int32()),
        "patent_count": pa.array([r[7] for r in idx_rows], pa.int32()),
        "n_taxa": pa.array([r[8] for r in idx_rows], pa.int32()),
    }
    for field in INDEX_SCHEMA:
        if field.name not in idx_cols:
            if pa.types.is_boolean(field.type):
                idx_cols[field.name] = pa.array([False] * len(idx_rows), pa.bool_())
            elif pa.types.is_integer(field.type):
                idx_cols[field.name] = pa.array([0] * len(idx_rows), field.type)
            else:
                idx_cols[field.name] = pa.nulls(len(idx_rows), field.type)
    tbl_idx = pa.table(idx_cols, schema=INDEX_SCHEMA)
    with pa.OSFile(str(idx_dir / INDEX_FILE), "wb") as sink:
        with pa.ipc.new_file(sink, INDEX_SCHEMA) as writer:
            writer.write_table(tbl_idx)
    uniq_fks = np.unique(fks_arr)
    starts = np.r_[np.searchsorted(fks_arr, uniq_fks), len(fks_arr)].astype(np.int64)
    np.save(idx_dir / KEYS_FILE, uniq_fks)
    np.save(idx_dir / STARTS_FILE, starts)
    (idx_dir / RECORD_FILE).write_text(json.dumps({"counts": {"rows": len(idx_rows), "formulas": len(uniq_fks)}, "versions": {"index": "1", "key_layout": KEY_LAYOUT}, "git_commit": "test"}))

    # 2. Build synthetic reference library containing phenol (parent) + o-cresol (for library promotion on mol_lib)
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir(parents=True)
    lib_mzs_parent = np.array([55.02, 65.04, 77.04, 95.05], dtype=np.float64)
    lib_its_parent = np.array([0.4, 0.8, 1.0, 0.5], dtype=np.float64)
    # Shifted query peaks (+CH2 = +14.01565 Da) + direct peaks -> modified cosine ~ 1.0!
    delta_ch2 = float(np.array([1, 2, 0, 0, 0, 0, 0, 0, 0, 0], np.float64) @ rules.MASSES)
    q_mzs_virt = np.array([55.02, 65.04, 77.04 + delta_ch2, 95.05 + delta_ch2], dtype=np.float64)
    q_its_virt = np.array([0.4, 0.8, 1.0, 0.5], dtype=np.float64)

    ref_entries = sorted([
        (parent_key, "[M+H]+", "obs_parent_000000001", 95.04914, lib_mzs_parent, lib_its_parent),
        (known_pairs[0][1], "[M+H]+", "obs_ocresol_00000001", 109.06479, q_mzs_virt, q_its_virt),
    ], key=lambda x: (x[0], x[1], x[2]))

    ref_keys = sorted({e[0] for e in ref_entries})
    key_to_i = {k: i for i, k in enumerate(ref_keys)}
    adducts = ["[M+H]+"]
    add_to_i = {"[M+H]+": 0}
    spec_key = np.array([key_to_i[e[0]] for e in ref_entries], dtype=np.int32)
    spec_add = np.array([add_to_i[e[1]] for e in ref_entries], dtype=np.int16)
    spec_obs = np.array([e[2].encode("ascii") for e in ref_entries], dtype="S20")
    spec_prec = np.array([e[3] for e in ref_entries], dtype=np.float64)
    peak_starts = [0]
    all_mz, all_it = [], []
    for e in ref_entries:
        all_mz.append(e[4])
        all_it.append(e[5])
        peak_starts.append(peak_starts[-1] + len(e[4]))
    codes = spec_key.astype(np.int64) * len(adducts) + spec_add.astype(np.int64)
    uniq_codes, first_idx = np.unique(codes, return_index=True)
    group_starts = np.r_[first_idx, len(ref_entries)].astype(np.int64)

    np.save(ref_dir / "keys.npy", np.array([k.encode("ascii") for k in ref_keys], dtype="S14"))
    np.save(ref_dir / "group_codes.npy", uniq_codes.astype(np.int64))
    np.save(ref_dir / "group_starts.npy", group_starts)
    np.save(ref_dir / "spectrum_key.npy", spec_key)
    np.save(ref_dir / "spectrum_adduct.npy", spec_add)
    np.save(ref_dir / "spectrum_observation_key.npy", spec_obs)
    np.save(ref_dir / "spectrum_precursor_mz.npy", spec_prec)
    np.save(ref_dir / "spectrum_peak_starts.npy", np.array(peak_starts, dtype=np.int64))
    np.save(ref_dir / "peak_mz.npy", np.concatenate(all_mz))
    np.save(ref_dir / "peak_intensity.npy", np.concatenate(all_it))
    (ref_dir / "record.json").write_text(json.dumps({
        "version": "1",
        "adducts": adducts,
        "source": {"table": "synthetic"},
        "key": {"checked": len(ref_keys), "mismatches": 0},
        "files": {},
        "counts": {"spectra": len(ref_entries), "keys": len(ref_keys)},
    }))

    # 3. Build synthetic spectra.parquet (2 molecules: mol_a with no library hit, mol_b with library hit on o-cresol)
    spec_dir = tmp_path / "spectra"
    spec_dir.mkdir(parents=True)
    spec_path = spec_dir / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["mol_a", "mol_b"], pa.string()),
            "adduct": pa.array(["[M+H]+", "[M+H]+"], pa.string()),
            "precursor_mz": pa.array([109.06479, 109.06479], pa.float64()),
            "ms2_mzs": pa.array([q_mzs_virt.tolist(), q_mzs_virt.tolist()], pa.list_(pa.float64())),
            "ms2_normalized_intensities": pa.array([q_its_virt.tolist(), q_its_virt.tolist()], pa.list_(pa.float64())),
        }),
        spec_path,
    )
    (spec_dir / "record.json").write_text(json.dumps({"stage": "spectra", "contract": "spectra/v1", "output": {"spectra": str(spec_path)}}))

    # 4. Build synthetic candidates directory (mol_a has 5 known candidates; mol_b has 5 known candidates)
    cand_dir = tmp_path / "formula_to_isomer"
    cand_dir.mkdir(parents=True)
    c_mids, c_fks, c_franks, c_fllrs, c_keys, c_smis = [], [], [], [], [], []
    c_pmid, c_pat, c_taxa = [], [], []
    # For mol_a, omit o-cresol (index 0) from library hit by hiding obs_ocresol_00000001 on mol_a only, OR keep all 5
    for mid in ("mol_a", "mol_b"):
        for i, (smi, k) in enumerate(known_pairs):
            c_mids.append(mid)
            c_fks.append(fk_target)
            c_franks.append(1)
            c_fllrs.append(2.0 - 0.1 * i)
            c_keys.append(k)
            c_smis.append(smi)
            c_pmid.append(10 - i)
            c_pat.append(2)
            c_taxa.append(1)
    n_c = len(c_mids)
    from pipeline.isomer_rank import score as _score
    cand_cols = {
        "molecule_id": pa.array(c_mids, pa.string()),
        "formula_key": pa.array(c_fks, pa.uint64()),
        "formula_rank": pa.array(c_franks, pa.int32()),
        "formula_llr": pa.array(c_fllrs, pa.float64()),
        "key": pa.array(c_keys, pa.string()),
        "smiles": pa.array(c_smis, pa.string()),
        "pmid_count": pa.array(c_pmid, pa.int32()),
        "patent_count": pa.array(c_pat, pa.int32()),
        "n_taxa": pa.array(c_taxa, pa.int32()),
    }
    for flag_col in _score.ANNOTATION_FLAGS:
        cand_cols[flag_col] = pa.array([flag_col == "in_coconut"] * n_c, pa.bool_())
    pq.write_table(pa.table(cand_cols), cand_dir / "candidates.parquet")
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["mol_a", "mol_b"], pa.string()),
            "status": pa.array(["short", "short"], pa.string()),
        }),
        cand_dir / "molecules.parquet",
    )
    (cand_dir / "record.json").write_text(json.dumps({
        "stage": "formula_to_isomer",
        "contract": "candidates/v1",
        "config": {"top": 20},
        "input": {"spectra": str(spec_path)},
        "index": {"path": str(idx_dir)},
    }))

    # Hide file that hides o-cresol on mol_a (so mol_a has NO library hit, while mol_b HAS a library hit)
    hide_ocresol = tmp_path / "hide_mol_a_ocresol.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["mol_a"], pa.string()),
            "observation_key": pa.array(["obs_ocresol_00000001"], pa.string()),
        }),
        hide_ocresol,
    )
    # Hide file that ALSO hides phenol parent on mol_a (tests zero leakage!)
    hide_parent = tmp_path / "hide_mol_a_parent.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["mol_a", "mol_a"], pa.string()),
            "observation_key": pa.array(["obs_ocresol_00000001", "obs_parent_000000001"], pa.string()),
        }),
        hide_parent,
    )
    return {
        "idx_dir": idx_dir,
        "ref_dir": ref_dir,
        "spec_path": spec_path,
        "cand_dir": cand_dir,
        "hide_ocresol": hide_ocresol,
        "hide_parent": hide_parent,
        "novel_key": novel_key,
        "novel_smi": novel_smi,
        "known_pairs": known_pairs,
    }


def test_config_profile_and_notebook_stack_options():
    """Verify wave_d_s4_t1a_t2a profile, validation bounds, and notebook.stack_options() wiring."""
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_t2a")
    assert cfg.virtual_np_kmax == 1
    assert cfg.virtual_np_min_place == 4
    assert cfg.virtual_np_min_admit_modcos == pytest.approx(0.65)
    assert cfg.virtual_np_sp_slot_margin == pytest.approx(1.0)
    assert cfg.virtual_np_min_sp_vs_known_top == pytest.approx(-2.0)
    assert cfg.virtual_np_modcos_tier_weight == pytest.approx(6.0)

    # Existing champion profiles stay OFF by default
    for pname in ("wave_d_s4", "wave_d_s4_t1a"):
        p = CFG.PipelineConfig.from_profile(pname)
        assert p.virtual_np_kmax == 0

    # Validation bounds
    with pytest.raises(ValueError):
        CFG.PipelineConfig(virtual_np_kmax=3).validate()
    with pytest.raises(ValueError):
        CFG.PipelineConfig(virtual_np_kmax=-1).validate()
    with pytest.raises(ValueError):
        CFG.PipelineConfig(virtual_np_kmax=1, virtual_np_min_place=2).validate()
    with pytest.raises(ValueError):
        CFG.PipelineConfig(virtual_np_kmax=0, virtual_np_min_place=5).validate()

    # Kaggle notebook stack_options wiring
    cfg_k = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_t2a", kaggle_mode=True)
    stack_opts = cfg_k.to_stack_options()
    assert stack_opts["virtual_np_kmax"] == 1

    ns = {k: getattr(notebook, k) for k in dir(notebook) if k.isupper()}
    assert CFG.notebook_stack_options(ns, one_fn=lambda x: Path(x), copy_fn=lambda p, t: p) == {}
    ns["VIRTUAL_NP_KMAX"] = 1
    ns["VIRTUAL_NP_MIN_PLACE"] = 5
    resolved = CFG.notebook_stack_options(ns, one_fn=lambda x: Path(x), copy_fn=lambda p, t: p)
    assert resolved["virtual_np_kmax"] == 1
    assert resolved["virtual_np_min_place"] == 5


def test_stage_virtual_np_kmax0_noop_and_kmax1_admission_and_submission(tmp_path: Path):
    """End-to-end synthetic stage.run() verifying kmax=0 no-op, kmax=1 admission, zero leakage, and submission.check(parse=True)."""
    fx = _make_synthetic_fixture(tmp_path)

    # 1. Baseline run with virtual_np_kmax=0 (no-op)
    out_off = tmp_path / "out_off"
    rec_off = IR.run(
        fx["cand_dir"],
        fx["spec_path"],
        out_off,
        reference=fx["ref_dir"],
        hide=fx["hide_ocresol"],
        weights="formula-only",
        keep=25,
        virtual_np_kmax=0,
        log=lambda *_: None,
    )
    assert "virtual_np" not in rec_off
    t_off = IR.read_ranked(out_off)
    df_off = t_off.to_pandas()
    assert not (df_off["source"] == "virtual_np_2a").any()

    # 2. Active run with virtual_np_kmax=1 and deterministic mock virtual scorer
    def _mock_scorer(vrows, rk_stats=None, comb_offsets=None):
        sp = np.full(len(vrows), 5.0, dtype=np.float64)
        gl = np.full(len(vrows), 0.75, dtype=np.float64)
        return sp, gl

    out_on = tmp_path / "out_on"
    rec_on = IR.run(
        fx["cand_dir"],
        fx["spec_path"],
        out_on,
        reference=fx["ref_dir"],
        hide=fx["hide_ocresol"],
        weights="formula-only",
        keep=25,
        virtual_np_kmax=1,
        virtual_np_min_place=4,
        virtual_np_min_admit_modcos=0.65,
        virtual_np_sp_slot_margin=1.0,
        virtual_np_min_sp_vs_known_top=-2.0,
        virtual_np_modcos_tier_weight=6.0,
        virtual_scorer_fn=_mock_scorer,
        log=lambda *_: None,
    )
    # Telemetry check
    vnp = rec_on["virtual_np"]
    assert vnp["enabled"] is True
    assert vnp["kmax"] == 1
    assert vnp["min_place"] == 4
    assert vnp["n_mols_with_parents"] == 2
    assert vnp["n_virtual_generated"] >= 2
    assert vnp["n_virtual_scored"] >= 2
    assert vnp["n_virtual_admitted"] == 2
    assert vnp["mean_admitted_per_mol"] == pytest.approx(1.0)
    assert vnp["device"] in ("cpu", "cuda")

    # Schema & ranked/v4 contract check
    t_on = IR.read_ranked(out_on)
    df_on = t_on.to_pandas()
    for mid in ("mol_a", "mol_b"):
        sub_off = df_off[df_off["molecule_id"] == mid].reset_index(drop=True)
        sub_on = df_on[df_on["molecule_id"] == mid].reset_index(drop=True)
        # Places 1..3 unconditionally identical!
        assert sub_on.loc[:2, "key"].tolist() == sub_off.loc[:2, "key"].tolist()
        # Library-promoted hit on mol_b untouched at rank 1
        if mid == "mol_b":
            assert bool(sub_on.loc[0, "promoted"]) is True
            assert sub_on.loc[0, "key"] == sub_off.loc[0, "key"]
        # Virtual candidate admitted at rank >= 4 with valid SMILES & zero prior
        vrows = sub_on[sub_on["source"] == "virtual_np_2a"]
        assert len(vrows) == 1
        assert int(vrows.iloc[0]["rank"]) >= 4
        assert vrows.iloc[0]["key"] == fx["novel_key"]
        assert vrows.iloc[0]["smiles"] == fx["novel_smi"]
        assert float(vrows.iloc[0]["prior"]) == 0.0

    # Submission.py schema + RDKit SMILES parsing check!
    sub_df = submission.guesses(out_on)
    submission.check(sub_df, fx["spec_path"], parse=True)
    for row in sub_df.itertuples(index=False):
        guesses = row.smiles.split(";")
        assert fx["novel_smi"] in guesses
        assert guesses.index(fx["novel_smi"]) >= 3  # 0-based >= 3 => place >= 4

    # 3. Zero-leakage check: hiding parent spectrum on mol_a blocks mol_a's virtual candidate!
    out_hid = tmp_path / "out_hid"
    rec_hid = IR.run(
        fx["cand_dir"],
        fx["spec_path"],
        out_hid,
        reference=fx["ref_dir"],
        hide=fx["hide_parent"],
        weights="formula-only",
        keep=25,
        virtual_np_kmax=1,
        virtual_scorer_fn=_mock_scorer,
        log=lambda *_: None,
    )
    df_hid = IR.read_ranked(out_hid).to_pandas()
    assert not (df_hid[(df_hid["molecule_id"] == "mol_a") & (df_hid["source"] == "virtual_np_2a")]).any().any()
    assert rec_hid["virtual_np"]["n_virtual_admitted"] == 1  # only mol_b


def test_kaggle_code_zip_import_safety(tmp_path: Path):
    """Verify virtual_np_stage, stage, config, and virtual_np_grounded import cleanly without pipeline/results/."""
    root = Path(__file__).resolve().parents[2]
    staging = tmp_path / "code_env"
    for pkg in ("clean", "pipeline"):
        shutil.copytree(
            root / pkg,
            staging / pkg,
            ignore=shutil.ignore_patterns("results", "tests", "deploy", "__pycache__", "*.pyc"),
        )
    assert not (staging / "pipeline" / "results").exists()

    cmd = [
        sys.executable,
        "-I",
        "-c",
        (
            f"import sys; sys.path.insert(0, {str(staging)!r}); "
            "import pipeline.config; "
            "import pipeline.formula_to_isomer.virtual_np_grounded; "
            "import pipeline.isomer_rank.virtual_np_stage; "
            "import pipeline.isomer_rank.stage; "
            "print('KAGGLE_IMPORT_OK')"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "KAGGLE_IMPORT_OK" in res.stdout
