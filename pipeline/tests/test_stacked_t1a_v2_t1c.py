"""Unit and wiring tests for Wave 2 stacked `wave_d_s4_t1a_v2_t1c` and `wave_d_s4_t1a_v2_t1c_t2a`:
  1. `config.py <-> notebook.py` parity and profile round-trip through `kaggle_upload.notebook_source`.
  2. `batch_delta_net=False` bit-exact invariance and strict boolean validation.
  3. `batch_delta_net=True` live `stage.run` vs `batch_delta_net.apply_batch_delta_network(..., RECOMMENDED_CONFIG)`
     exact parity (`max_abs_diff == 0.0`), library-promotion non-override, and `extra_hides` cache reuse.
  4. End-to-end compatibility of `batch_delta_net=True` + `virtual_np_kmax=1` (`min_place=4`, `H_top1=0`).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import config as CFG
from pipeline.formula_to_isomer import structures
from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import fusion, stage
from pipeline.paths import ROOT
from pipeline.spectra.stage import sha256


def _load_kaggle_upload():
    ku_path = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_test_stacked_ku", ku_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_batch(tmp_path: Path) -> tuple[Path, Path]:
    """Create a 2-molecule synthetic batch (1 confident anchor + 1 uncertain query sharing a
    high-modcos spectrum and biosynthetic +O delta) with valid `candidates/v1` + `spectra`."""
    # Anchor B: apigenin (C15H10O5, neutral mass ~270.0528), confident Place 1
    # Query A: luteolin (C15H10O6, neutral mass ~286.0477, exact +O biosynthetic delta from apigenin!)
    # Decoy for A: unrelated isomer with same formula C15H10O6
    smi_anchor = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"  # apigenin
    smi_anchor_decoy = "O=C(O)c1ccc(C(=O)c2ccccc2O)cc1O"  # different scaffold
    smi_query_true = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # luteolin (high Tanimoto + exact +O delta)
    smi_query_decoy = "Cc1cc(O)cc(O)c1C(=O)c1ccc(O)cc1C(=O)O"  # low Tanimoto

    # Shared MS2 peaks (5 peaks >= MIN_MATCHED=4, exact +15.9949 Da precursor shift)
    base_mzs = np.array([119.049, 121.028, 149.023, 153.018, 225.055], dtype=np.float64)
    base_its = np.array([0.40, 0.25, 0.35, 1.00, 0.30], dtype=np.float64)
    sp_df = pd.DataFrame({
        "molecule_id": ["mol_A", "mol_B"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "precursor_mz": [287.0550, 271.0601],
        "ms2_mzs": [base_mzs.tolist(), base_mzs.tolist()],
        "ms2_normalized_intensities": [base_its.tolist(), base_its.tolist()],
        "instrument": ["timsTOF", "timsTOF"],
        "collision_energy_ev": [35.0, 35.0],
    })
    sp_dir = tmp_path / "spectra"
    sp_dir.mkdir(parents=True, exist_ok=True)
    sp_path = sp_dir / "spectra.parquet"
    pq.write_table(pa.Table.from_pandas(sp_df, preserve_index=False), sp_path)

    def _row(mid: str, smi: str, fkey: int, pmid: int, pat: int, coconut: bool) -> dict[str, Any]:
        return {
            "molecule_id": mid,
            "key": structures.competition_key(smi),
            "smiles": smi,
            "formula_key": np.uint64(fkey),
            "formula_rank": np.int32(1),
            "formula_llr": 0.0,
            "pmid_count": np.int32(pmid),
            "patent_count": np.int32(pat),
            "n_taxa": np.int32(1 if coconut else 0),
            "in_coconut": coconut,
            "in_taxonomy": coconut,
            "in_pathway": False,
            "in_pubchemlite": coconut,
            "in_chebi": False,
            "in_norman": False,
            "chebi_id": False,
            "drugbank": False,
            "hmdb": False,
            "kegg": False,
            "lipidmaps": False,
            "metabolights": False,
            "metabolomics_workbench": False,
        }

    rows = [
        # mol_A: nearly tied candidates so query_max_p1=0.90 allows update; decoy slightly ahead before T1C
        _row("mol_A", smi_query_decoy, 101, 50, 10, True),
        _row("mol_A", smi_query_true, 101, 45, 10, True),
        # mol_B: strongly confident anchor (huge prior gap -> p1 >= 0.70, margin >= 1.0)
        _row("mol_B", smi_anchor, 202, 5000, 1000, True),
        _row("mol_B", smi_anchor_decoy, 202, 0, 0, False),
    ]
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_df = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), cand_dir / "candidates.parquet")
    mol_df = pd.DataFrame({"molecule_id": ["mol_A", "mol_B"], "status": ["full", "full"]})
    pq.write_table(pa.Table.from_pandas(mol_df, preserve_index=False), cand_dir / "molecules.parquet")
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 100},
        "input": {"spectra": str(sp_path), "spectra_sha256": sha256(sp_path)},
    }))
    return cand_dir, sp_path


def test_stacked_profiles_config_notebook_parity() -> None:
    """`wave_d_s4_t1a_v2_t1c` and `wave_d_s4_t1a_v2_t1c_t2a` load cleanly and round-trip through
    `kaggle_upload.notebook_source` + `notebook.stack_options()` with zero dropped options."""
    ku = _load_kaggle_upload()

    def _fake_one(name: str) -> Path:
        return Path("/fake_input") / name

    def _fake_copy(src: Path, tag: str) -> Path:
        return Path("/fake_tmp") / tag / src.name

    # Legacy/default profile must keep batch_delta_net=False and omit it from stack_options
    v2_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2", kaggle_mode=True)
    assert v2_cfg.batch_delta_net is False
    assert "batch_delta_net" not in v2_cfg.to_stack_options()

    for pname, expect_vnp in (("wave_d_s4_t1a_v2_t1c", 0), ("wave_d_s4_t1a_v2_t1c_t2a", 1)):
        pcfg_local = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False)
        pcfg_kaggle = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
        assert pcfg_local.batch_delta_net is True
        assert pcfg_kaggle.batch_delta_net is True
        assert pcfg_local.virtual_np_kmax == expect_vnp
        assert pcfg_kaggle.virtual_np_kmax == expect_vnp

        stack_in = pcfg_kaggle.to_stack_options()
        assert stack_in["batch_delta_net"] is True
        patched = ku.notebook_source(pcfg_kaggle.weights, stack_options=stack_in)
        ns: dict[str, Any] = {}
        exec(compile(patched, f"<{pname}>", "exec"), ns)
        assert ns["BATCH_DELTA_NET"] is True
        stack_out = ns["stack_options"](one_fn=_fake_one, copy_fn=_fake_copy)
        assert stack_out["batch_delta_net"] is True
        if expect_vnp > 0:
            assert ns["VIRTUAL_NP_KMAX"] == expect_vnp
            assert stack_out["virtual_np_kmax"] == expect_vnp
        expected_keys = {CFG.SPEC_BY_STACK_KEY[k].key for k in stack_in}
        assert set(stack_out.keys()) == expected_keys


def test_batch_delta_net_false_invariance_and_validation(tmp_path: Path) -> None:
    """`batch_delta_net=False` keeps stage outputs bit-exact and rejects non-bool values."""
    cand_dir, sp_path = _make_synthetic_batch(tmp_path)

    with pytest.raises(ValueError, match="boolean"):
        stage.run(cand_dir, sp_path, tmp_path / "out_bad", reference=None, weights="formula-only", batch_delta_net="yes", log=lambda *a: None)

    out_def = tmp_path / "out_default"
    out_off = tmp_path / "out_off"
    rec_def = stage.run(cand_dir, sp_path, out_def, reference=None, weights="formula-only", log=lambda *a: None)
    rec_off = stage.run(cand_dir, sp_path, out_off, reference=None, weights="formula-only", batch_delta_net=False, log=lambda *a: None)

    assert "batch_delta_net" not in rec_def["config"]
    assert "batch_delta_net" not in rec_off["config"]
    df_def = pq.read_table(out_def / "ranked.parquet").to_pandas()
    df_off = pq.read_table(out_off / "ranked.parquet").to_pandas()
    pd.testing.assert_frame_equal(df_def, df_off)


def test_batch_delta_net_live_vs_hook_exact_parity(tmp_path: Path) -> None:
    """Live `stage.run(..., batch_delta_net=True)` matches direct
    `batch_delta_net.apply_batch_delta_network(..., RECOMMENDED_CONFIG)` with `max_abs_diff == 0.0`,
    flips the uncertain query to the true biosynthetic-delta neighbor, and reuses cache across `extra_hides`."""
    cand_dir, sp_path = _make_synthetic_batch(tmp_path)

    out_base = tmp_path / "out_base"
    out_bdn = tmp_path / "out_bdn"
    out_bdn_extra = tmp_path / "out_bdn_extra"

    stage.run(cand_dir, sp_path, out_base, reference=None, weights="formula-only", log=lambda *a: None)
    rec_bdn = stage.run(
        cand_dir, sp_path, out_bdn, reference=None, weights="formula-only",
        batch_delta_net=True,
        extra_hides={"nolib_copy": (False, out_bdn_extra)},
        log=lambda *a: None,
    )

    assert "batch_delta_net" in rec_bdn["config"]
    assert rec_bdn["config"]["batch_delta_net"]["n_anchors"] == 1
    assert rec_bdn["config"]["batch_delta_net"]["n_queries_updated"] == 1
    assert rec_bdn["config"]["batch_delta_net"]["n_bio_delta_edges"] >= 1

    # Compare live scores vs direct apply_batch_delta_network on the exact same base scores
    cand_df = pq.read_table(cand_dir / "candidates.parquet").to_pandas()
    base_ranked = pq.read_table(out_base / "ranked.parquet").to_pandas()
    bdn_ranked = pq.read_table(out_bdn / "ranked.parquet").to_pandas()
    extra_ranked = pq.read_table(out_bdn_extra / "ranked.parquet").to_pandas()
    pd.testing.assert_frame_equal(bdn_ranked, extra_ranked)

    # Reconstruct base score aligned to cand_df order
    base_score_map = dict(zip(zip(base_ranked["molecule_id"], base_ranked["key"]), base_ranked["score"]))
    tot_base = np.array([base_score_map[(m, k)] for m, k in zip(cand_df["molecule_id"], cand_df["key"])], dtype=np.float64)
    mols = ["mol_A", "mol_B"]
    mol_arr = cand_df["molecule_id"].map({"mol_A": 0, "mol_B": 1}).to_numpy(np.int64)
    sp_map = A.molecule_spectra(pd.read_parquet(sp_path))
    spectra_list = [sp_map.get(m, []) for m in mols]

    tot_expected, _ = BDN.apply_batch_delta_network(
        mol_arr=mol_arr,
        n_mol=2,
        mol_ids=mols,
        tot=tot_base,
        frank=cand_df["formula_rank"].to_numpy(np.int32),
        keys=cand_df["key"].astype(str).to_numpy(),
        smiles=cand_df["smiles"].astype(str).to_numpy(),
        formula_key=cand_df["formula_key"].to_numpy(),
        spectra=spectra_list,
        lib_sim=None,
        lib_cut=0.75,
        batch_ids=None,
        config=BDN.RECOMMENDED_CONFIG,
    )

    bdn_score_map = dict(zip(zip(bdn_ranked["molecule_id"], bdn_ranked["key"]), bdn_ranked["score"]))
    tot_live = np.array([bdn_score_map[(m, k)] for m, k in zip(cand_df["molecule_id"], cand_df["key"])], dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(tot_live - tot_expected)))
    assert max_abs_diff == 0.0, f"expected exact 0.0 parity, got {max_abs_diff}"

    # Verify mol_A flipped to luteolin (the true +O biosynthetic neighbor of apigenin)
    true_key = structures.competition_key("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
    top1_base = base_ranked[(base_ranked["molecule_id"] == "mol_A") & (base_ranked["rank"] == 1)]["key"].iloc[0]
    top1_bdn = bdn_ranked[(bdn_ranked["molecule_id"] == "mol_A") & (bdn_ranked["rank"] == 1)]["key"].iloc[0]
    assert top1_base != true_key
    assert top1_bdn == true_key


def test_batch_delta_net_never_overrides_library_promotion(tmp_path: Path) -> None:
    """`apply_batch_delta_net_post_stage` + `order_and_cut` never overrides a library-promoted candidate."""
    cand_dir, sp_path = _make_synthetic_batch(tmp_path)
    cand_df = pq.read_table(cand_dir / "candidates.parquet").to_pandas()
    mols = ["mol_A", "mol_B"]
    mol_arr = cand_df["molecule_id"].map({"mol_A": 0, "mol_B": 1}).to_numpy(np.int64)
    rows = np.arange(len(cand_df), dtype=np.int64)
    keys = pa.array(cand_df["key"].tolist(), pa.string())
    col = {
        "formula_rank": cand_df["formula_rank"].to_numpy(np.int32),
        "formula_key": cand_df["formula_key"].to_numpy(np.uint64),
    }
    # mol_A decoy is library-promoted (0.95 >= 0.75); mol_B anchor is strongly confident
    s_score = np.array([1.0, 0.95, 10.0, 0.0], dtype=np.float64)
    lib_sim = np.array([0.95, np.nan, np.nan, np.nan], dtype=np.float64)

    tot_new, info, _secs = fusion.apply_batch_delta_net_post_stage(
        mol=mol_arr,
        n_mol=2,
        molecules=mols,
        rows=rows,
        keys=keys,
        col=col,
        s_score=s_score,
        order_lib=lib_sim,
        order_cutoff=0.75,
        candidates=cand_dir,
        spectra=sp_path,
        smiles_loader=stage.smiles_of,
        bdn_cache={},
        log=lambda *a: None,
    )
    assert info["n_queries_updated"] == 1
    # Even though Track 1C boosted row 1 above row 0 in neural score, library promotion keeps row 0 at Place 1!
    assert tot_new[1] > tot_new[0]
    from pipeline.isomer_rank import score as S
    perm, promoted = S.order(mol_arr, tot_new, col["formula_rank"], lib_sim, 0.75)
    mol_a_perm = [int(r) for r in perm if mol_arr[r] == 0]
    assert mol_a_perm[0] == 0 and bool(promoted[0]) is True


def test_t1c_plus_t2a_compatibility_preserves_top1_and_min_place(tmp_path: Path, monkeypatch) -> None:
    """When both `batch_delta_net=True` and `virtual_np_kmax=1` are enabled, Track 1C runs on known
    candidates BEFORE `virtual_np_stage` inserts virtual candidates (protecting `H_top1=0` and `min_place=4`)."""
    cand_dir, sp_path = _make_synthetic_batch(tmp_path)
    from pipeline.isomer_rank import virtual_np_stage

    seen_calls: list[dict[str, Any]] = []

    def _fake_vnp_post(**kw):
        ranked = kw["ranked"]
        mt = kw["mt"]
        # Verify Track 1C already ran before virtual_np_stage saw `ranked`!
        df = ranked.to_pandas()
        top1_a = df[(df["molecule_id"] == "mol_A") & (df["rank"] == 1)]["key"].iloc[0]
        seen_calls.append({"top1_a": top1_a, "min_place": kw["opts"]["virtual_np_min_place"]})
        return ranked, mt, {"seconds": 0.0, "counts": {"admitted": 0}, "mock": True}

    monkeypatch.setattr(virtual_np_stage, "apply_virtual_np_post_stage", _fake_vnp_post)

    out_dir = tmp_path / "out_t1c_t2a"
    rec = stage.run(
        cand_dir,
        sp_path,
        out_dir,
        reference=None,
        weights="formula-only",
        batch_delta_net=True,
        virtual_np_kmax=1,
        virtual_np_min_place=4,
        log=lambda *a: None,
    )
    assert len(seen_calls) == 1
    true_key = structures.competition_key("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
    assert seen_calls[0]["top1_a"] == true_key, "Track 1C must update known candidates BEFORE virtual_np_stage runs"
    assert seen_calls[0]["min_place"] == 4
    assert "batch_delta_net" in rec["config"]
    assert "virtual_np" in rec

