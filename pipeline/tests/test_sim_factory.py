"""Unit and CPU smoke tests for the Multi-Polarity Champion Simulation Factory (`exp-sim-factory`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "pipeline" / "results" / "sim_factory" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import simulate_factory as SF  # noqa: E402
from clean.adducts import precursor_mz  # noqa: E402
from pipeline.glacier import CHECKPOINT as RELEASE_CKPT  # noqa: E402
from pipeline.glacier.timstof import TrainableGLACIER, load_checkpoint, simulate_timstof  # noqa: E402

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O7, exact mass 302.042653
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"  # C9H8O4, exact mass 180.042259
SALICYLIC = "O=C(O)c1ccccc1O"  # C7H6O3, exact mass 138.031694
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"  # C8H10N4O2, exact mass 194.080376
ZERO_H_HEXACHLORO = "Clc1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl"  # C6Cl6, 0 H atoms
FERROCENE_DEG8 = "O=C1C=CC(=O)N1CC[C]12[CH]3[CH]4[CH]5[CH]1[Fe]45321678[CH]2[CH]1[CH]6[CH]7[CH]28"


def test_precursor_mz_arithmetic_quercetin():
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    qm = Descriptors.ExactMolWt(Chem.MolFromSmiles(QUERCETIN))
    assert precursor_mz(qm, "[M+H]+") == pytest.approx(303.04993, abs=2e-4)
    assert precursor_mz(qm, "[M-H]-") == pytest.approx(301.03538, abs=2e-4)
    assert precursor_mz(qm, "[M+CH2O2-H]-") == pytest.approx(347.04086, abs=2e-4)


def test_organometallic_and_zero_h_chemistry_guards():
    # Use neutral un-leaked synthetic SMILES (avoid library molecules) plus ferrocene, zero-H, isotope, diatomic, bad SMILES
    res = SF.inspect_smiles_many(
        [QUERCETIN, FERROCENE_DEG8, ZERO_H_HEXACHLORO, "[2H]CCO", "BrBr", "NOT_A_SMILES"],
        workers=1,
    )
    assert res[0][3] == "ok" and res[0][1] == 22 and res[0][2] == 10
    assert res[1][3] == "deg_ge8" and res[1][0] is None
    assert res[2][3] == "ok" and res[2][2] == 0
    assert res[3][3] == "isotope" and res[3][0] is None
    assert res[4][3] == "lt3" and res[4][0] is None
    assert res[5][3] == "norm_none" and res[5][0] is None


@pytest.mark.slow
def test_prepare_zero_leakage_filtering(tmp_path: Path):
    """Verify `prepare_factory_structures` removes final_slice_t1.txt protected keys, CASMI 2022 tautomers,
    combined.parquet inchikey14 overlaps, isotope-labeled structures, diatomics, and unsafe chemistry."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    # Clean synthetic molecules guaranteed absent from library/eval/frozen lists
    safe_org = "CCCCCCCCCCC(=O)OCC(C)(C)CCC(F)(F)F"  # unique neutral organic, H>=1
    safe_zh = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(Cl)Br"  # unique neutral 0-H
    casmi22_tautomer = "C1=CC(C(C=C1)C(=O)O)C(=O)O"  # OYUWHGGWLCJJNP -> canonicalizes to QUEKASJPSCGWPY (CASMI 2022)
    deut_final_slice = "[2H]C1(CCCC)C(=O)N(c2ccccc2)N(c2ccccc2)C1=O"  # VYMDGNCVAMGZFE -> PKYKNPLSFOKASK (final_slice_t1)

    exact_banned, ik14_banned, src_counts = SF.collect_exclusion_keys(include_library=True)
    # Verify final_slice_t1.txt was resolved to real molecule keys (NOT raw b1_* IDs or '#' comments!)
    assert "PKYKNPLSFOKASK" in ik14_banned
    assert "VYMDGNCVAMGZFE" in ik14_banned
    assert "QUEKASJPSCGWPY" in ik14_banned
    assert not any(k.startswith("#") or k.startswith("b1_") for k in exact_banned)
    assert src_counts["final_slice_t1.txt"] > 500

    rows = [
        ("SAFEKEY0000001", safe_org, Descriptors.ExactMolWt(Chem.MolFromSmiles(safe_org))),
        ("SAFEKEY0000002", safe_zh, Descriptors.ExactMolWt(Chem.MolFromSmiles(safe_zh))),
        ("SAFEKEY0000003", FERROCENE_DEG8, 309.045),
        ("SAFEKEY0000004", "BrBr", 157.8367),  # <3 heavy atoms
        ("SAFEKEY0000005", "[2H]CCCCCCCCCC(=O)O", 187.16),  # isotope-labeled
        ("PKYKNPLSFOKASK", safe_org, Descriptors.ExactMolWt(Chem.MolFromSmiles(safe_org))),  # final_slice_t1 primary key
        ("VYMDGNCVAMGZFE", deut_final_slice, 309.16),  # final_slice_t1 identity_registry + isotope
        ("FAKEKEY0000009", casmi22_tautomer, Descriptors.ExactMolWt(Chem.MolFromSmiles(casmi22_tautomer))),  # CASMI 2022 tautomer (canonical SMILES catch!)
        ("FAKEKEY0000010", ASPIRIN, Descriptors.ExactMolWt(Chem.MolFromSmiles(ASPIRIN))),  # library SMILES catch!
        ("SAFEKEY0000001", safe_org, Descriptors.ExactMolWt(Chem.MolFromSmiles(safe_org))),  # duplicate key
    ]
    src = tmp_path / "raw.parquet"
    pq.write_table(
        pa.table(
            {
                "molecule_key": pa.array([r[0] for r in rows], pa.string()),
                "smiles": pa.array([r[1] for r in rows], pa.string()),
                "exact_mass": pa.array([r[2] for r in rows], pa.float64()),
            }
        ),
        src,
    )
    out = tmp_path / "clean.parquet"
    rec = SF.prepare_factory_structures(src, out, processes=1)
    assert rec["zero_leakage_verified"] is True
    assert rec["counts"]["dropped_leak_raw_key"] == 2
    assert rec["counts"]["dropped_leak_canonical_smiles"] == 2  # casmi22_tautomer + aspirin
    assert rec["counts"]["dropped_duplicate_key"] == 1
    assert rec["counts"]["chemistry_status"]["deg_ge8"] == 1
    assert rec["counts"]["chemistry_status"]["lt3"] == 1
    assert rec["counts"]["chemistry_status"]["isotope"] == 1
    assert rec["counts"]["kept_total"] == 2
    assert rec["counts"]["kept_zero_h_pos_only"] == 1
    t = pq.read_table(out)
    assert set(t.column("molecule_key").to_pylist()) == {"SAFEKEY0000001", "SAFEKEY0000002"}


def test_clean_chunk_worker_strips_negative_m_radical_peak():
    """Verify M1 fix: negative adducts clip unsupervised `[M]-.` peaks (`> [M-H]- + 0.05 Da`) before cleaning."""
    mass = 302.042653
    mh_neg = float(precursor_mz(mass, "[M-H]-"))
    m_radical = mh_neg + 1.007825  # unsupervised mode-1 [M]-. peak
    raw_spec = (
        np.array([151.003, 178.998, mh_neg, m_radical], dtype=np.float32),
        np.array([0.4, 0.8, 0.5, 1.0], dtype=np.float32),  # even if [M]-. was base peak!
    )
    for neg_ad in ("[M-H]-", "[M+CH2O2-H]-"):
        rows, mols, counts = SF._clean_chunk_worker(
            (neg_ad, [("SAFEKEY0000001", "CCCCCCCCCCC(=O)O", mass, "ok", [raw_spec, raw_spec, raw_spec])])
        )
        assert counts["kept"] == 1 and len(rows) == 4 and len(mols) == 1
        for r in rows:
            cmz, cit = r[5], r[6]
            assert float(cmz.max()) <= mh_neg + 0.05
            assert float(cit.max()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(not RELEASE_CKPT.exists(), reason="release glacier_msg.ckpt not installed")
def test_sharded_adduct_routing_parity_merge_and_finalize(tmp_path: Path):
    """End-to-end CPU test: 2 shards x 3 adducts -> exact parity -> disjoint merge + sanity + finalize."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    # Build lightweight trainable positive & negative checkpoints from release
    pos_ckpt = tmp_path / "pos.pt"
    neg_ckpt = tmp_path / "neg.pt"
    TrainableGLACIER.from_release(RELEASE_CKPT, losses=("H2O", "2H2O"), own_encoder=False).save(pos_ckpt)
    TrainableGLACIER.from_release(RELEASE_CKPT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=False).save(neg_ckpt)

    # Use 5 unique neutral synthetic molecules absent from library/eval/frozen lists so strict
    # canonical-SMILES zero-leakage checks in prepare_factory_structures & finalize_factory run end-to-end.
    synth_1 = "CCCCCC(=O)OCC(C)C(F)(F)F"
    synth_2 = "CCCCCCCCC(=O)Oc1cc(F)ccc1C(F)(F)F"
    synth_3 = "CC(=O)Nc1cc(F)c(F)c(F)c1"
    synth_4 = "CCCCCCC(=O)OC(C)(C)c1cc(Cl)cc(F)c1"
    synth_zh = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(Cl)Br"
    mols = [
        ("TESTKEY0000001", synth_1),
        ("TESTKEY0000002", synth_2),
        ("TESTKEY0000003", synth_3),
        ("TESTKEY0000004", synth_4),
        ("TESTKEY0000005", synth_zh),
    ]
    src = tmp_path / "src.parquet"
    pq.write_table(
        pa.table(
            {
                "molecule_key": pa.array([k for k, _ in mols], pa.string()),
                "smiles": pa.array([s for _, s in mols], pa.string()),
                "exact_mass": pa.array([Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for _, s in mols], pa.float64()),
            }
        ),
        src,
    )
    clean_p = tmp_path / "structures_factory.parquet"
    SF.prepare_factory_structures(src, clean_p, processes=1)

    factory_out = tmp_path / "out"
    specs = [
        ("pos_mh", "simulated_s3_arm3_pos_mh", "[M+H]+", pos_ckpt, False, 5),
        ("neg_mh", "simulated_s2_neg_mh", "[M-H]-", neg_ckpt, True, 4),
        ("neg_formate", "simulated_s2_neg_formate", "[M+CH2O2-H]-", neg_ckpt, True, 4),
    ]

    for ds_key, name, adduct, ckpt, req_h, expected_mols in specs:
        sdirs = []
        for si in range(2):
            sd = factory_out / "shards" / ds_key / f"shard_{si}"
            SF.cmd_shard(
                argparse.Namespace(
                    structures=str(clean_p),
                    ckpt=str(ckpt),
                    adduct=adduct,
                    out=str(sd),
                    shard_idx=si,
                    num_shards=2,
                    limit=0,
                    device="cpu",
                    batch=6,
                    workers=0,
                    gpu_procs=1,
                    clean_workers=1,
                    require_h=req_h,
                )
            )
            sdirs.append(sd)
        summary = SF.merge_dataset(sdirs, factory_out, name, expected_ckpt_sha=SF.sha256_file(ckpt), delete_shards=True)
        assert summary["counts"]["molecules"] == expected_mols
        assert summary["counts"]["spectra_rows"] == 4 * expected_mols
        assert summary["sanity"]["zero_duplicates"] is True
        assert summary["sanity"]["zero_nan_or_inf"] is True
        assert summary["sanity"]["all_base_peaks_eq_1"] is True
        assert all(not d.exists() for d in sdirs)

    # Verify exact [M+H]+ parity between factory shard output and direct simulate_timstof on BOTH:
    # (a) synth_zh (singleton molecule batch in shard 0 with 3-energy grouping, exact atol=1e-5) and
    # (b) synth_1 in the multi-molecule padded batch (>0.995 cosine against unbatched batch_size=1).
    t_pos = pq.read_table(factory_out / "simulated_s3_arm3_pos_mh.parquet").to_pydict()
    net_pos = load_checkpoint(pos_ckpt, threads=2)
    q5_idx = [i for i, (k, v) in enumerate(zip(t_pos["molecule_key"], t_pos["variant"])) if k == "TESTKEY0000005" and v == "40"][0]
    ref5 = simulate_timstof(net_pos, [synth_zh] * 3, [20.0, 40.0, 60.0], adduct="[M+H]+", instrument="timsTOF", batch_size=3)[1]
    m5 = Descriptors.ExactMolWt(Chem.MolFromSmiles(synth_zh))
    ref5_mz, ref5_it = SF._clean_ranker_peaks(ref5.mz, ref5.intensity, precursor_mz(m5, "[M+H]+"))
    assert np.allclose(t_pos["ms2_mzs"][q5_idx], ref5_mz, atol=1e-5)
    assert np.allclose(t_pos["ms2_normalized_intensities"][q5_idx], ref5_it, atol=1e-5)

    q1_idx = [i for i, (k, v) in enumerate(zip(t_pos["molecule_key"], t_pos["variant"])) if k == "TESTKEY0000001" and v == "40"][0]
    m1 = Descriptors.ExactMolWt(Chem.MolFromSmiles(synth_1))
    ref1 = simulate_timstof(net_pos, [synth_1], [40.0], adduct="[M+H]+", instrument="timsTOF", batch_size=1)[0]
    ref1_mz, ref1_it = SF._clean_ranker_peaks(ref1.mz, ref1.intensity, precursor_mz(m1, "[M+H]+"))
    cos1 = SF._matched_cosine_01da(
        np.asarray(t_pos["ms2_mzs"][q1_idx], np.float64),
        np.asarray(t_pos["ms2_normalized_intensities"][q1_idx], np.float64),
        ref1_mz.astype(np.float64),
        ref1_it.astype(np.float64),
    )
    assert cos1 > 0.995, f"batched parity cosine dropped: {cos1}"

    # Verify negative datasets have ZERO peaks above [M-H]- + 0.05 Da (M1 [M]-. radical-anion clip!)
    mass_by_k = {k: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for k, s in mols}
    for neg_fn in ("simulated_s2_neg_mh.parquet", "simulated_s2_neg_formate.parquet"):
        tn = pq.read_table(factory_out / neg_fn).to_pydict()
        for k, mzs in zip(tn["molecule_key"], tn["ms2_mzs"]):
            assert max(mzs) <= float(precursor_mz(mass_by_k[k], "[M-H]-")) + 0.05 + 1e-4

    # Verify duplicate-shard rejection AND SHA-256 tamper rejection (L3)
    dup_dir = tmp_path / "dup_test"
    for si in range(2):
        SF.cmd_shard(
            argparse.Namespace(
                structures=str(clean_p), ckpt=str(pos_ckpt), adduct="[M+H]+",
                out=str(dup_dir / f"s{si}"), shard_idx=0, num_shards=2, limit=0,
                device="cpu", batch=6, workers=0, gpu_procs=1, clean_workers=1, require_h=False,
            )
        )
    # Tamper shard_idx=1 on second copy -> duplicate molecule_key must raise (update recorded filenames to test dup check)!
    r1_p = dup_dir / "s1" / "shard_record.json"
    r1 = json.loads(r1_p.read_text())
    r1["shard_idx"] = 1
    r1["files"] = {}
    r1_p.write_text(json.dumps(r1))
    (dup_dir / "s1" / "molecules_shard_0.parquet").rename(dup_dir / "s1" / "molecules_shard_1.parquet")
    (dup_dir / "s1" / "simulated_shard_0.parquet").rename(dup_dir / "s1" / "simulated_shard_1.parquet")
    with pytest.raises(ValueError, match="Duplicate molecule_key"):
        SF.merge_dataset([dup_dir / "s0", dup_dir / "s1"], tmp_path / "bad_merge", "bad")

    # Tampered SHA-256 must be rejected
    r0_p = dup_dir / "s0" / "shard_record.json"
    r0 = json.loads(r0_p.read_text())
    r0["files"]["simulated_shard_0.parquet"]["sha256"] = "0" * 64
    r0_p.write_text(json.dumps(r0))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        SF.merge_dataset([dup_dir / "s0", dup_dir / "s1"], tmp_path / "bad_sha", "bad")

    # Verify finalize_factory builds deduplicated simulated_molecules.parquet with per-adduct flags
    manifest = SF.finalize_factory(
        factory_out,
        {
            "pos_mh": "simulated_s3_arm3_pos_mh",
            "neg_mh": "simulated_s2_neg_mh",
            "neg_formate": "simulated_s2_neg_formate",
        },
        cleanup_per_dataset_molecules=True,
    )
    assert manifest["zero_leakage_verified"] is True
    assert manifest["molecules_table"]["rows"] == 5
    assert manifest["molecules_table"]["has_pos_mh"] == 5
    assert manifest["molecules_table"]["has_neg_mh"] == 4
    assert manifest["molecules_table"]["has_neg_formate"] == 4
    assert manifest["molecules_table"]["has_all_three"] == 4
    assert manifest["totals"]["total_spectra_rows"] == 4 * (5 + 4 + 4)
    assert not (factory_out / "simulated_s3_arm3_pos_mh_molecules.parquet").exists()
    mol_tbl = pq.read_table(factory_out / "simulated_molecules.parquet").to_pydict()
    zh_i = mol_tbl["molecule_key"].index("TESTKEY0000005")
    assert mol_tbl["has_pos_mh"][zh_i] is True
    assert mol_tbl["has_neg_mh"][zh_i] is False
    assert mol_tbl["has_neg_formate"][zh_i] is False
