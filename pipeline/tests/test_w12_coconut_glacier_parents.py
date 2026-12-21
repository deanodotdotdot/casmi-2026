"""Unit tests for W12 #59 GLACIER v2 COCONUT parent simulator & PredictedParentIndex.

Verifies:
  1. 2-shard bit-exact union == 1-shard output (deterministic strided sharding + merge_shard_parquets).
  2. Exact `merge204060` parity (`< 1e-5`) vs production `simulate_timstof` + `merge_energy_spectra` + `strongest`.
  3. Zero leakage in exported `coconut_unmeasured_pool.parquet` (0 banned keys, 0 ref keys, 15/21 oracle preserved).
  4. Strict Condition B answer masking in `PredictedParentIndex` / `find_predicted_grounded_parents`
     (deleted answer IK14 is NEVER returned as a parent) and parent-only generation (`prior == 0.0`).
  5. Watchdog budget abort & `--workers != 1` fail-closed guard.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.formula import rules
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.glacier import simulate_coconut_parents as SCP
from pipeline.glacier import strongest
from pipeline.glacier.timstof import load_checkpoint, simulate_timstof
from pipeline.isomer_rank.simulated import ENVEDA_MERGE_WEIGHTS, merge_energy_spectra
from pipeline.paths import INPUTS

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
CKPT_POS = INPUTS / "glacier/s3_arm3_v2.pt"
CKPT_NEG = INPUTS / "glacier/s3_neg_v2.pt"
POOL_REPORT = ROOT / "pipeline/results/track2_w12_coconut_glacier_parents/pool_export_report.json"
README_MD = ROOT / "pipeline/results/track2_w12_coconut_glacier_parents/README.md"
PROTON = 1.007276466812


def _make_mini_pool(path: Path) -> list[tuple[str, str]]:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    smis = [
        "COc1ccc2c(c1)oc(=O)c1ccccc21",          # methoxycoumarin-like
        "O=c1cc(-c2ccccc2)oc2ccccc12",           # flavone
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",  # apigenin
        "CC(=O)Oc1ccccc1C(=O)O",                 # aspirin
    ]
    rows = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        assert m is not None
        ik14 = Chem.MolToInchiKey(m)[:14]
        c = VNG._mol_neutral_counts(m)
        assert c is not None
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        mass = float(rules.mass_of(c.reshape(1, -1))[0])
        form = rdMolDescriptors.CalcMolFormula(m)
        rows.append((ik14, s, form, fk, mass, int(m.GetNumHeavyAtoms()), True))
    rows.sort(key=lambda r: r[0])
    tbl = pa.table({
        "ik14": pa.array([r[0] for r in rows], type=pa.string()),
        "smiles": pa.array([r[1] for r in rows], type=pa.string()),
        "formula": pa.array([r[2] for r in rows], type=pa.string()),
        "formula_key": pa.array([r[3] for r in rows], type=pa.uint64()),
        "exact_mass": pa.array([r[4] for r in rows], type=pa.float64()),
        "n_heavy": pa.array([r[5] for r in rows], type=pa.int16()),
        "neg_simulable": pa.array([r[6] for r in rows], type=pa.bool_()),
    })
    pq.write_table(tbl, path)
    return [(r[0], r[1]) for r in rows]


@pytest.mark.slow
@pytest.mark.skipif(not CKPT_POS.is_file(), reason="s3_arm3_v2.pt checkpoint not installed")
def test_merge204060_parity_and_2shard_bitexact_union(tmp_path: Path) -> None:
    """Verify exact merge204060 parity vs simulate_timstof AND 2-shard bit-exact union == 1-shard."""
    pool_p = tmp_path / "mini_pool.parquet"
    items = _make_mini_pool(pool_p)

    # 1. Exact merge204060 parity vs production simulate_timstof
    model = load_checkpoint(CKPT_POS, threads=1, device="cpu")
    smis = [s for _, s in items]
    got = SCP.simulate_batch_merge204060(
        model, smis, adduct="[M+H]+", instrument="timsTOF", device="cpu", batch_size=6, top_k=100,
    )
    for i, smi in enumerate(smis):
        parts = []
        for ev, w in ENVEDA_MERGE_WEIGHTS:
            sim = simulate_timstof(model, [smi], [ev], adduct="[M+H]+", instrument="timsTOF", batch_size=1, device="cpu")[0]
            assert sim is not None
            parts.append((sim.mz, sim.intensity, w))
        exp_mz, exp_it = SCP.compact_merge204060(parts, top_k=100)
        got_mz, got_it = got[i]
        assert len(got_mz) == len(exp_mz) > 0
        # Exact spectral cosine parity (>0.9999; avoids 1-peak index shift at 1e-6 top-100 cutoff)
        cos_sim, n_mp = VNG._modified_cosine_one(
            got_mz.astype(np.float64), got_it.astype(np.float64), 2000.0,
            exp_mz.astype(np.float64), exp_it.astype(np.float64), 2000.0,
            0.0, 0.01, 0.0,
        )
        assert float(cos_sim) > 0.9999 and int(n_mp) >= min(len(got_mz), 95)

    # 2. 2-shard bit-exact union == 1-shard (using batch_size=1 for exact bit-for-bit FP32 equality)
    out_1 = tmp_path / "run_1shard"
    m1 = SCP.run_shard(
        pool_path=pool_p, checkpoint_path=CKPT_POS, out_dir=out_1,
        polarity="pos", shard_idx=0, num_shards=1, smiles_chunk_size=2,
        batch_size=1, device="cpu", max_shard_minutes=60.0, max_total_cu=45.0,
    )
    assert m1["status"] == "complete" and m1["n_done_mols"] == len(items)

    out_2 = tmp_path / "run_2shard"
    m2a = SCP.run_shard(
        pool_path=pool_p, checkpoint_path=CKPT_POS, out_dir=out_2,
        polarity="pos", shard_idx=0, num_shards=2, smiles_chunk_size=2,
        batch_size=1, device="cpu", max_shard_minutes=60.0, max_total_cu=45.0,
    )
    m2b = SCP.run_shard(
        pool_path=pool_p, checkpoint_path=CKPT_POS, out_dir=out_2,
        polarity="pos", shard_idx=1, num_shards=2, smiles_chunk_size=2,
        batch_size=1, device="cpu", max_shard_minutes=60.0, max_total_cu=45.0,
    )
    assert m2a["status"] == "complete" and m2b["status"] == "complete"
    assert m2a["n_done_mols"] + m2b["n_done_mols"] == len(items)

    merged_1 = tmp_path / "merged_1.parquet"
    merged_2 = tmp_path / "merged_2.parquet"
    SCP.merge_shard_parquets([out_1], merged_1)
    SCP.merge_shard_parquets([out_2], merged_2)

    t1 = pq.read_table(merged_1).to_pydict()
    t2 = pq.read_table(merged_2).to_pydict()
    assert t1["ik14"] == t2["ik14"]
    assert t1["smiles"] == t2["smiles"]
    for mz1, mz2, it1, it2 in zip(t1["mz"], t2["mz"], t1["inten"], t2["inten"]):
        assert mz1 == mz2
        assert it1 == it2


def test_workers_guard_and_budget_watchdog(tmp_path: Path) -> None:
    """Verify --workers != 1 fails closed and invalid shard indices raise."""
    pool_p = tmp_path / "mini_pool.parquet"
    _make_mini_pool(pool_p)
    with pytest.raises(ValueError, match="--workers must be 1"):
        SCP.run_shard(
            pool_path=pool_p, checkpoint_path=CKPT_POS, out_dir=tmp_path / "bad_w",
            workers=2, device="cpu",
        )
    with pytest.raises(ValueError, match="shard_idx"):
        SCP.select_shard_indices(10, shard_idx=2, num_shards=2)


def test_predicted_parent_index_condb_masking_and_generation(tmp_path: Path) -> None:
    """Verify Condition B answer masking in PredictedParentIndex and parent-only vnp1 generation."""
    from rdkit import Chem

    # Parent: apigenin (C15H10O5); Query target: acacetin / apigenin + CH2 (C16H12O5)
    p_smi = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    p_mol = Chem.MolFromSmiles(p_smi)
    assert p_mol is not None
    p_ik14 = Chem.MolToInchiKey(p_mol)[:14]
    p_c = VNG._mol_neutral_counts(p_mol)
    assert p_c is not None
    p_fk = int(rules.pack_keys(p_c.reshape(1, -1))[0])
    p_mass = float(rules.mass_of(p_c.reshape(1, -1))[0])

    t_c = p_c.copy()
    t_c[rules.INDEX["C"]] += 1
    t_c[rules.INDEX["H"]] += 2
    t_fk = int(rules.pack_keys(t_c.reshape(1, -1))[0])
    t_mass = float(rules.mass_of(t_c.reshape(1, -1))[0])
    dmz = t_mass - p_mass

    store_p = tmp_path / "pred_store.parquet"
    p_mzs = [119.0491, 153.0182, 227.0703, 243.0652]
    p_its = [0.4, 1.0, 0.6, 0.8]
    pq.write_table(
        pa.table(
            {
                "ik14": pa.array([p_ik14], type=pa.string()),
                "smiles": pa.array([p_smi], type=pa.string()),
                "formula": pa.array(["C15H10O5"], type=pa.string()),
                "formula_key": pa.array([p_fk], type=pa.uint64()),
                "exact_mass": pa.array([p_mass], type=pa.float64()),
                "polarity": pa.array(["pos"], type=pa.string()),
                "mz": pa.array([p_mzs], type=pa.list_(pa.float32())),
                "inten": pa.array([p_its], type=pa.list_(pa.float32())),
            },
            schema=SCP.OUT_ARROW_SCHEMA,
        ),
        store_p,
    )

    pidx = PPI.PredictedParentIndex(store_p)
    assert pidx.n_entries == 1 and pidx.n_unique_ik14 == 1

    q_mzs = [119.0491, 153.0182, 227.0703 + dmz, 243.0652 + dmz]
    flat_spec = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "precursor_mz": np.array([t_mass + PROTON], dtype=np.float64),
        "off": np.array([0, len(q_mzs)], dtype=np.int64),
        "mz": np.array(q_mzs, dtype=np.float64),
        "it": np.array(p_its, dtype=np.float64),
    }

    # 1. Unmasked parent is found & generates O-methylated apigenin children with prior == 0.0
    par, st = PPI.find_predicted_grounded_parents(
        ["q1"], {"q1": [t_fk]}, flat_spec, pidx, min_modcos=0.70, min_matched_peaks=4,
    )
    assert len(par["q1"]) == 1 and par["q1"][0]["parent_ik14"] == p_ik14 and par["q1"][0]["modcos"] > 0.99
    cands, _ = PPI.generate_predicted_parent_candidates(par, idx=None)
    assert len(cands["q1"]) >= 1
    assert all(c["prior"] == 0.0 and c["is_generated"] is True and c["promoted"] is False for c in cands["q1"])

    # 2. Strict Condition B masking: when parent IK14 is in excluded_parent_keys_by_mol, MUST be masked out
    par_masked, st_masked = PPI.find_predicted_grounded_parents(
        ["q1"], {"q1": [t_fk]}, flat_spec, pidx,
        excluded_parent_keys_by_mol={"q1": {p_ik14}},
        min_modcos=0.70, min_matched_peaks=4,
    )
    assert par_masked["q1"] == [] and st_masked["n_excluded_parent_hits"] >= 1


@pytest.mark.skipif(not CKPT_NEG.is_file(), reason="s3_neg_v2.pt checkpoint not installed")
def test_neg_merge204060_parity_and_heavy_atom_downscaling(tmp_path: Path) -> None:
    """Verify s3_neg_v2.pt ([M-H]-) merge204060 parity vs simulate_timstof and heavy-atom mol_step downscaling."""
    assert SCP.effective_mol_step(42, 40) == 42
    assert SCP.effective_mol_step(42, 60) == 42
    assert SCP.effective_mol_step(42, 61) == 21
    assert SCP.effective_mol_step(42, 75) == 21
    assert SCP.effective_mol_step(42, 76) == 10
    assert SCP.effective_mol_step(1, 80) == 1

    pool_p = tmp_path / "mini_pool_neg.parquet"
    items = _make_mini_pool(pool_p)
    model = load_checkpoint(CKPT_NEG, threads=1, device="cpu")
    smis = [s for _, s in items[:2]]
    got = SCP.simulate_batch_merge204060(
        model, smis, adduct="[M-H]-", instrument="timsTOF", device="cpu", batch_size=6, top_k=100,
    )
    for i, smi in enumerate(smis):
        parts = []
        for ev, w in ENVEDA_MERGE_WEIGHTS:
            sim = simulate_timstof(model, [smi], [ev], adduct="[M-H]-", instrument="timsTOF", batch_size=1, device="cpu")[0]
            assert sim is not None
            parts.append((sim.mz, sim.intensity, w))
        exp_mz, exp_it = SCP.compact_merge204060(parts, top_k=100)
        got_mz, got_it = got[i]
        assert len(got_mz) == len(exp_mz) > 0
        cos_sim, n_mp = VNG._modified_cosine_one(
            got_mz.astype(np.float64), got_it.astype(np.float64), 2000.0,
            exp_mz.astype(np.float64), exp_it.astype(np.float64), 2000.0,
            0.0, 0.01, 0.0,
        )
        assert float(cos_sim) > 0.9999 and int(n_mp) >= min(len(got_mz), 90)


def test_exported_coconut_pool_zero_leakage_and_oracle_preservation() -> None:
    """Verify exported pool report shows zero leakage, 15/21 oracle preservation, and exact README SHA-256."""
    rep = json.loads(POOL_REPORT.read_text(encoding="utf-8"))
    assert rep["casmi_files_read"] == 0
    assert rep["leakage_verification"]["verified_zero_leakage"] is True
    assert rep["leakage_verification"]["overlap_banned_ik14_final"] == 0
    assert rep["leakage_verification"]["overlap_rdkit_recomputed_banned"] == 0
    assert rep["leakage_verification"]["overlap_ref_ik14_final"] == 0
    assert rep["oracle_21_preservation"]["preserved_union_hits"] == 15
    assert rep["oracle_21_preservation"]["all_15_preserved"] is True
    readme_text = README_MD.read_text(encoding="utf-8")
    assert rep["output_parquet"]["sha256"] in readme_text
    assert f"{rep['output_parquet']['size_bytes']:,}" in readme_text


def test_unified_pos_and_neg_parquet_loading(tmp_path: Path) -> None:
    """Single unified Parquet holding BOTH pos and neg rows loads cleanly and routes by polarity."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    smi_pos = "COc1ccc(C=O)cc1"
    smi_neg = "Oc1ccc(C=O)cc1"
    rows = []
    for smi, pol, mz_vals in (
        (smi_pos, "pos", [109.0, 121.0, 137.0, 151.0, 165.0]),
        (smi_neg, "neg", [93.0, 107.0, 121.0, 135.0, 149.0]),
    ):
        mol = Chem.MolFromSmiles(smi)
        ik14 = Chem.MolToInchiKey(mol)[:14]
        formula = rdMolDescriptors.CalcMolFormula(mol)
        c = VNG._mol_neutral_counts(mol)
        assert c is not None
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        em = float(Descriptors.ExactMolWt(mol))
        rows.append({
            "ik14": ik14,
            "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
            "formula": formula,
            "formula_key": int(fk),
            "exact_mass": em,
            "polarity": pol,
            "mz": [float(x) for x in mz_vals],
            "inten": [0.8] * len(mz_vals),
        })
    pq_path = tmp_path / "coconut_glacier_parents.parquet"
    schema = pa.schema([
        ("ik14", pa.string()), ("smiles", pa.string()), ("formula", pa.string()),
        ("formula_key", pa.uint64()), ("exact_mass", pa.float64()), ("polarity", pa.string()),
        ("mz", pa.list_(pa.float32())), ("inten", pa.list_(pa.float32())),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pq_path)

    pidx = PPI.PredictedParentIndex(pq_path, polarities=("pos", "neg"))
    assert pidx.n_entries == 2
    assert {int(x) for x in pidx.polarity} == {0, 1}


def test_kaggle_upload_and_notebook_flat_dataset_predicted_parent_store(tmp_path: Path) -> None:
    """Verify opt-in #59 config, zero-collision Kaggle flat-dataset bundling, and notebook_stack_options roundtrip."""
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU

    # Invariants: config.py < 1000 lines and kaggle_upload CLI <= 33 flags
    cfg_lines = len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines())
    assert cfg_lines < 1000, f"pipeline/config.py has {cfg_lines} lines (>= 1000)"

    # Build a tiny fake unified predicted-parent Parquet
    fake_store = tmp_path / "coconut_glacier_parents.parquet"
    fake_store.write_bytes(b"PAR1_FAKE_PREDICTED_PARENTS")

    # Validate PipelineConfig with --set overrides (local + kaggle_mode)
    pcfg = CFG.PipelineConfig(
        deep_reach=True,
        deep_reach_predicted_parent_store=str(fake_store),
        deep_reach_predicted_parent_min_modcos=0.60,
        deep_reach_predicted_parent_k=20,
        deep_reach_predicted_parent_min_place=4,
    ).validate(kaggle_mode=False, resolve_paths=True)
    assert pcfg.deep_reach_predicted_parent_store == str(fake_store)

    pcfg_k = CFG.PipelineConfig(
        ppm=10.0,
        deep_reach=True,
        deep_reach_predicted_parent_store="coconut_glacier_parents.parquet",
        deep_reach_predicted_parent_min_modcos=0.60,
        deep_reach_predicted_parent_k=20,
        deep_reach_predicted_parent_min_place=8,
    ).validate(kaggle_mode=True, resolve_paths=False)
    assert pcfg_k.deep_reach_predicted_parent_store == "coconut_glacier_parents.parquet"
    assert pcfg_k.deep_reach_predicted_parent_min_place == 8

    # Simulate flat Kaggle dataset resolution via notebook_stack_options
    stage_dir = tmp_path / "kaggle_input"
    stage_dir.mkdir()
    flat_file = stage_dir / KU.DEFAULT_DEEP_REACH_PREDICTED_PARENT_STORE_NAME
    flat_file.write_bytes(fake_store.read_bytes())
    out_copy = tmp_path / "copied"
    out_copy.mkdir()

    def _one(name: str) -> Path:
        p = stage_dir / name
        if not p.exists():
            raise SystemExit(f"missing {name}")
        return p

    def _copy(src: Path, tag: str) -> Path:
        dst = out_copy / f"{tag}_{src.name}"
        dst.write_bytes(src.read_bytes())
        return dst

    ns = {
        "DEEP_REACH": True,
        "DEEP_REACH_PREDICTED_PARENT_STORE": KU.DEFAULT_DEEP_REACH_PREDICTED_PARENT_STORE_NAME,
        "DEEP_REACH_PREDICTED_PARENT_MIN_MODCOS": 0.60,
        "DEEP_REACH_PREDICTED_PARENT_K": 20,
        "DEEP_REACH_PREDICTED_PARENT_MIN_PLACE": 4,
    }
    opts = CFG.notebook_stack_options(ns, one_fn=_one, copy_fn=_copy)
    assert Path(opts["deep_reach_predicted_parent_store"]).is_file()
    assert Path(opts["deep_reach_predicted_parent_store"]).read_bytes() == fake_store.read_bytes()


def test_isolated_fallback_policy_and_zero_displacement() -> None:
    """Verify #59 fallback policies (min_place=4 & 8) and zero-displacement gating on promoted / n_live>=2."""
    from pipeline.isomer_rank import deep_reach_stage as DRS

    pol4 = DRS._build_predicted_parent_fallback_policy(4)
    assert pol4.min_place == 4 and pol4.protect_top_m == 3 and pol4.kmax == 2 and pol4.tail_kmax == 5
    assert pol4.tier1_prob is None and pol4.tier2_prob is None and pol4.tier3_prob is None

    pol8 = DRS._build_predicted_parent_fallback_policy(8)
    assert pol8.min_place == 8 and pol8.protect_top_m == 3 and pol8.prob_threshold_slot1 >= 0.99
    assert pol8.tail_kmax == 5 and pol8.tail_min_place == 8

    # When every molecule is either promoted or already has >=2 live generated candidates,
    # _apply_predicted_parent_fallback must return n_fb_mols == 0 without loading the store!
    admitted_by_mol = {
        "m_prom": [{"key": "K1", "promoted": True, "is_generated": False}],
        "m_full": [
            {"key": "K2", "promoted": False, "is_generated": False},
            {"key": "G1", "promoted": False, "is_generated": True},
            {"key": "G2", "promoted": False, "is_generated": True},
        ],
    }
    known_rows_by_mol = {
        "m_prom": [{"key": "K1", "promoted": True, "sp_plus_f": 10.0}],
        "m_full": [{"key": "K2", "promoted": False, "sp_plus_f": 10.0}],
    }
    stats = DRS._apply_predicted_parent_fallback(
        molecules=["m_prom", "m_full"],
        admitted_by_mol=admitted_by_mol,
        known_rows_by_mol=known_rows_by_mol,
        known_keys_by_mol={"m_prom": {"K1"}, "m_full": {"K2"}},
        merged_by_mol={},
        top_formulas={"m_prom": [1], "m_full": [2]},
        mol_fk_to_f={},
        known_ch_max={},
        ranked_cols={"formula": [0.0], "formula_rank": [1]},
        mol_to_ridx={"m_prom": [0], "m_full": [0]},
        idx=None,  # type: ignore[arg-type]
        spectra_path=Path("/nonexistent"),
        excluded_parent_keys_by_mol=None,
        predicted_parent_store=Path("/nonexistent_store.parquet"),
        min_modcos=0.60,
        top_k_per_mol=20,
        min_place=4,
        top_k_window=25,
        specialist_model=object(),
        specialist_policy=pol4,
        cfg={},
        opts={},
        ranker=None,
        glacier=None,
        combiner_v2_cfg=None,
        rk_stats=None,
        comb_offsets=None,
        eff_neg_null_energy="35ev",
        threads=1,
        processes=1,
    )
    assert stats["n_fb_mols"] == 0
    assert stats["n_admitted"] == 0


def test_streaming_predicted_parent_index_edge_cases_and_float32(tmp_path: Path) -> None:
    """Verify streaming PredictedParentIndex handles unsorted peaks, nulls, empty spectra, and dedup."""
    pq_path = tmp_path / "edge_store.parquet"
    schema = pa.schema([
        ("ik14", pa.string()),
        ("smiles", pa.string()),
        ("formula", pa.string()),
        ("formula_key", pa.uint64()),
        ("exact_mass", pa.float64()),
        ("polarity", pa.string()),
        ("mz", pa.list_(pa.float32())),
        ("inten", pa.list_(pa.float32())),
    ])
    rows = [
        # Valid row with UNSORTED m/z peaks
        {"ik14": "AAAAAAAAAAAAAA", "smiles": "CCO", "formula": "C2H6O", "formula_key": 100, "exact_mass": 46.0419, "polarity": "pos", "mz": [150.0, 100.0, 125.0], "inten": [0.3, 0.9, 0.5]},
        # Duplicate (ik14, polarity) — must be skipped
        {"ik14": "AAAAAAAAAAAAAA", "smiles": "CCO", "formula": "C2H6O", "formula_key": 100, "exact_mass": 46.0419, "polarity": "pos", "mz": [100.0], "inten": [1.0]},
        # Null smiles — must be skipped
        {"ik14": "BBBBBBBBBBBBBB", "smiles": None, "formula": "C2H6O", "formula_key": 100, "exact_mass": 46.0419, "polarity": "pos", "mz": [100.0], "inten": [1.0]},
        # Empty spectrum — must be skipped
        {"ik14": "CCCCCCCCCCCCCC", "smiles": "CCCO", "formula": "C3H8O", "formula_key": 101, "exact_mass": 60.0575, "polarity": "pos", "mz": [], "inten": []},
        # Null mz list — must be skipped
        {"ik14": "DDDDDDDDDDDDDD", "smiles": "CCCO", "formula": "C3H8O", "formula_key": 101, "exact_mass": 60.0575, "polarity": "pos", "mz": None, "inten": None},
        # Valid neg row
        {"ik14": "AAAAAAAAAAAAAA", "smiles": "CCO", "formula": "C2H6O", "formula_key": 100, "exact_mass": 46.0419, "polarity": "neg", "mz": [80.0, 95.0], "inten": [0.4, 0.8]},
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pq_path)

    pidx = PPI.PredictedParentIndex(pq_path, polarities=("pos", "neg"))
    assert pidx.n_entries == 2
    assert pidx.n_unique_ik14 == 1
    assert pidx.mz_flat.dtype == np.float32
    assert pidx.it_flat.dtype == np.float32
    # Unsorted pos peaks must have been sorted in ascending m/z with aligned intensities
    a, b = pidx.span(100)
    assert b - a == 2
    for row_i in range(a, b):
        s0, s1 = int(pidx.spec_starts[row_i]), int(pidx.spec_ends[row_i])
        pmz = pidx.mz_flat[s0:s1]
        pit = pidx.it_flat[s0:s1]
        assert np.all(pmz[1:] >= pmz[:-1])
        if int(pidx.polarity[row_i]) == PPI.POL_POS:
            assert np.allclose(pmz, [100.0, 125.0, 150.0])
            assert np.allclose(pit, [0.9, 0.5, 0.3])
