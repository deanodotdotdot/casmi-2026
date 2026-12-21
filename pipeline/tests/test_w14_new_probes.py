"""Unit tests for Wave 14 two new zero-noise leaderboard probes:
  - Probe 1: `zero-prior-rerank` (submission-stage only)
  - Probe 2: `preshortlist-rescues-only` (Stage-1/Stage-2 opt-in `shortlist_zero_prior_probe` + submission filter)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from pipeline import config as CFG
from pipeline import submission
from pipeline.formula_rank.stage import sha256
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import stage as ir_stage

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
N = submission.MAX_GUESSES
NEW_PROBES = ("zero-prior-rerank", "preshortlist-rescues-only")


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _smi(idx: int) -> str:
    # Heavy valid SMILES (> 160 Da) that never collide with <90 Da PROBE_FILLERS
    return f"c1ccc(CC(=O)O{'C' * (idx % 6 + 3)})cc1{'C' * (idx // 6 + 1)}"


def _assert_valid_probe_output(df_out: pd.DataFrame, spectra: Path) -> None:
    submission.check(df_out, spectra, parse=True)
    fill_map = dict(submission.PROBE_FILLERS)
    for mid, smi_cell, keys in zip(df_out["molecule_id"], df_out["smiles"], df_out["keys"]):
        smis = smi_cell.split(";")
        assert len(smis) == N, f"{mid}: expected {N} SMILES, got {len(smis)}"
        assert len(keys) == N, f"{mid}: expected {N} keys, got {len(keys)}"
        assert len(set(smis)) == N, f"{mid}: duplicate SMILES"
        assert len(set(keys)) == N, f"{mid}: duplicate competition_key"
        for s, k in zip(smis, keys):
            mol = Chem.MolFromSmiles(s)
            assert mol is not None, f"{mid}: invalid SMILES {s!r}"
            if s in fill_map and fill_map[s] == k:
                assert ExactMolWt(mol) < 90.0, f"{mid}: filler {s!r} mass >= 90 Da"


def _make_probe1_ranked(tmp_path: Path, *, production_schema: bool = False) -> tuple[Path, Path]:
    """Synthetic 5-molecule ranked directory testing Probe 1 (`zero-prior-rerank`) edge cases:
      - m_prom:   Rank 1 promoted (low z_sp) MUST stay pinned at Rank 1; Ranks 2..30 DB reorder by -z_sp; Rank 3 generated excluded.
      - m_rerank: !promoted; Rank 1 has high prior (+8.0) & low z_sp (10.0), Rank 28 has low prior (-4.0) & highest z_sp (25.0) -> jumps to Rank 1!
                  Rank 2 is generated with huge z_sp (99.0) -> MUST be excluded!
      - m_ties:   !promoted; tied z_sp, non-finite z_sp -> tie-break by (rank, key), non-finite last.
      - m_clash:  short list (4 rows) containing PROBE_FILLERS[0] -> pads to 25 with 0 duplicates.
      - m_empty:  0 rows -> 25 fillers.
    """
    mols = ["m_prom", "m_rerank", "m_ties", "m_clash", "m_empty"]
    rows: list[dict] = []

    def _add(mid: str, rank: int, key: str, smi: str, *, score: float, prior: float, promoted: bool = False, is_gen: bool = False):
        rows.append({
            "molecule_id": mid,
            "rank": rank,
            "key": key,
            "smiles": smi,
            "score": float(score),
            "prior": float(prior),
            "promoted": bool(promoted),
            "is_generated": bool(is_gen),
            "source": "deep_reach_vnp1" if is_gen else "index",
        })

    # m_prom: Rank 1 promoted (z_sp = 1.0), Rank 2 DB (z_sp = 20.0), Rank 3 generated (z_sp = 50.0), Ranks 4..30 DB
    _add("m_prom", 1, "PROM_R1_KEY001", _smi(1), score=10.0, prior=9.0, promoted=True)
    _add("m_prom", 2, "PROM_DB_HIGH02", _smi(2), score=22.0, prior=2.0, promoted=False)
    _add("m_prom", 3, "PROM_GEN_EXCL3", _smi(3), score=50.0, prior=0.0, promoted=False, is_gen=True)
    for r in range(4, 31):
        _add("m_prom", r, f"PROM_DB_{r:06d}", _smi(r), score=15.0 + 0.1 * r, prior=5.0 - 0.1 * r, promoted=False)

    # m_rerank: Rank 1 high prior (z_sp=10), Rank 2 generated (z_sp=99 -> excluded!), Rank 28 highest DB z_sp=25 -> Rank 1!
    _add("m_rerank", 1, "RR_HIGH_PRIOR1", _smi(41), score=18.0, prior=8.0)
    _add("m_rerank", 2, "RR_GEN_EXCL002", _smi(42), score=99.0, prior=0.0, is_gen=True)
    for r in range(3, 31):
        if r == 28:
            _add("m_rerank", r, "RR_WINNER_R028", _smi(40 + r), score=21.0, prior=-4.0)  # z_sp = 25.0
        else:
            _add("m_rerank", r, f"RR_DB_{r:08d}", _smi(40 + r), score=12.0, prior=float(r) * 0.1)  # z_sp = 12 - 0.1*r

    # m_ties: tied z_sp=10.0 at ranks 2 and 3, plus NaN prior at rank 1
    _add("m_ties", 1, "TIE_NAN_R00001", _smi(81), score=20.0, prior=float("nan"))  # non-finite -> -inf (last)
    _add("m_ties", 2, "TIE_Z10_R00002", _smi(82), score=15.0, prior=5.0)  # z_sp = 10.0, rank 2
    _add("m_ties", 3, "TIE_Z10_R00003", _smi(83), score=12.0, prior=2.0)  # z_sp = 10.0, rank 3
    _add("m_ties", 4, "TIE_Z15_R00004", _smi(84), score=10.0, prior=-5.0)  # z_sp = 15.0 (first)

    # m_clash: short list with PROBE_FILLERS[0]
    f0_s, f0_k = submission.PROBE_FILLERS[0]
    _add("m_clash", 1, f0_k, f0_s, score=10.0, prior=2.0)
    _add("m_clash", 2, "CLASH_DB_00002", _smi(92), score=15.0, prior=1.0)  # z_sp = 14.0 -> Rank 1
    _add("m_clash", 3, "CLASH_GEN_0003", _smi(93), score=50.0, prior=0.0, is_gen=True)

    df = pd.DataFrame(rows)
    ir = tmp_path / "isomer_rank"
    ir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"molecule_id": mols}), ir / "molecules.parquet")
    if production_schema:
        prod_df = df[["molecule_id", "rank", "key", "smiles", "score", "prior", "promoted", "source"]].copy()
        pq.write_table(pa.Table.from_pandas(prod_df, preserve_index=False), ir / "ranked.parquet")
    else:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), ir / "ranked.parquet")
    spectra = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({"molecule_id": mols}), spectra)
    return ir, spectra


def test_registration_and_kaggle_upload_parity():
    for p in NEW_PROBES:
        assert p in submission.PROBES
        assert p in submission.NO_SEED_PROBES
        assert p in submission.PROBE_RERANK
        submission.check_probe(p, None)
        with pytest.raises(ValueError, match="no shuffle seed"):
            submission.check_probe(p, 0)
        parsed = submission.build_arg_parser().parse_args(["--spectra", "s.parquet", "--out", "o", "--probe", p])
        assert parsed.probe == p and parsed.shuffle_seed is None

    ku = _load_module("_ku_w14_new_probes", "pipeline/deploy/kaggle_upload.py")
    assert ku.PROBES == submission.PROBES
    assert ku.NO_SEED_PROBES == submission.NO_SEED_PROBES


@pytest.mark.parametrize("production_schema", [False, True])
def test_probe1_zero_prior_rerank_exact_behavior(tmp_path: Path, production_schema: bool):
    ir, spectra = _make_probe1_ranked(tmp_path, production_schema=production_schema)
    plain = submission.guesses(ir)
    g = submission.guesses(ir, probe="zero-prior-rerank")
    _assert_valid_probe_output(g, spectra)
    assert "changed Rank 1" in g.attrs["probe_class_info"]
    assert "stayed promoted" in g.attrs["probe_class_info"]

    # probe=None is unchanged
    assert plain.equals(submission.guesses(ir, probe=None))

    # Rejects n != 25
    with pytest.raises(ValueError, match="writes 25 guesses"):
        submission.guesses(ir, n=10, probe="zero-prior-rerank")

    gi = g.set_index("molecule_id")

    # m_prom: promoted Rank 1 stays pinned at Rank 1; Rank 2 is PROM_DB_HIGH02 (z_sp=20.0); generated row excluded
    k_prom = gi["keys"]["m_prom"]
    assert k_prom[0] == "PROM_R1_KEY001"
    assert k_prom[1] == "PROM_DB_HIGH02"
    assert "PROM_GEN_EXCL3" not in k_prom

    # m_rerank: RR_WINNER_R028 (from rank 28, z_sp=25.0) jumps to Rank 1; generated row RR_GEN_EXCL002 excluded
    k_rr = gi["keys"]["m_rerank"]
    assert k_rr[0] == "RR_WINNER_R028"
    assert "RR_GEN_EXCL002" not in k_rr

    # m_ties: Z15 first, then Z10 rank 2, then Z10 rank 3, then NaN last, then 21 fillers
    k_ties = gi["keys"]["m_ties"]
    assert k_ties[:4] == ["TIE_Z15_R00004", "TIE_Z10_R00002", "TIE_Z10_R00003", "TIE_NAN_R00001"]

    # m_clash: CLASH_DB_00002 (z_sp=14) first, filler0 (z_sp=8) second, generated excluded, 25 unique keys
    k_clash = gi["keys"]["m_clash"]
    assert k_clash[:2] == ["CLASH_DB_00002", submission.PROBE_FILLERS[0][1]]
    assert "CLASH_GEN_0003" not in k_clash
    assert len(set(k_clash)) == N

    # m_empty: 25 fillers
    assert gi["keys"]["m_empty"] == [k for _, k in submission.PROBE_FILLERS]


def test_probe2_submission_filter_disjoint_and_missing_sidecar(tmp_path: Path):
    ir = tmp_path / "isomer_rank"
    ir.mkdir(parents=True)
    mols = ["m1", "m2", "m3"]
    pq.write_table(pa.table({"molecule_id": mols}), ir / "molecules.parquet")

    # m1: 6 rows in S_zero_prior; 3 overlap S_base, 1 is generated, 2 are net-new DB rescues (R_new)
    # m2: all rows in S_base -> 0 net-new rescues -> 25 fillers
    # m3: 0 rows -> 25 fillers
    rows = [
        {"molecule_id": "m1", "rank": 1, "key": "BASE_K00000001", "smiles": _smi(1), "score": 30.0, "prior": 0.0, "source": "index"},
        {"molecule_id": "m1", "rank": 2, "key": "RESCUE_LOW0002", "smiles": _smi(2), "score": 20.0, "prior": 0.0, "source": "index"},
        {"molecule_id": "m1", "rank": 3, "key": "BASE_K00000003", "smiles": _smi(3), "score": 25.0, "prior": 0.0, "source": "index"},
        {"molecule_id": "m1", "rank": 4, "key": "RESCUE_GEN0004", "smiles": _smi(4), "score": 99.0, "prior": 0.0, "source": "deep_reach_vnp1"},
        {"molecule_id": "m1", "rank": 5, "key": "RESCUE_TOP0005", "smiles": _smi(5), "score": 28.0, "prior": 0.0, "source": "index"},
        {"molecule_id": "m1", "rank": 6, "key": "OUTSIDE_SL0006", "smiles": _smi(6), "score": float("-inf"), "prior": 0.0, "source": "index"},
        {"molecule_id": "m2", "rank": 1, "key": "M2_BASE_K00001", "smiles": _smi(11), "score": 15.0, "prior": 0.0, "source": "index"},
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), ir / "ranked.parquet")
    spectra = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({"molecule_id": mols}), spectra)

    # Without base_shortlist_keys.parquet -> MUST raise FileNotFoundError loudly
    with pytest.raises(FileNotFoundError, match="base_shortlist_keys.parquet"):
        submission.guesses(ir, probe="preshortlist-rescues-only")

    # Write S_base sidecar
    base_df = pd.DataFrame([
        {"molecule_id": "m1", "key": "BASE_K00000001"},
        {"molecule_id": "m1", "key": "BASE_K00000003"},
        {"molecule_id": "m2", "key": "M2_BASE_K00001"},
    ])
    pq.write_table(pa.Table.from_pandas(base_df, preserve_index=False), ir / "base_shortlist_keys.parquet")

    g = submission.guesses(ir, probe="preshortlist-rescues-only")
    _assert_valid_probe_output(g, spectra)
    assert "mean |R_new|=" in g.attrs["probe_class_info"]
    assert "1/3 molecules with |R_new| > 0" in g.attrs["probe_class_info"]

    gi = g.set_index("molecule_id")
    fill_keys = {k for _, k in submission.PROBE_FILLERS}
    k_m1 = gi["keys"]["m1"]
    assert k_m1[:2] == ["RESCUE_TOP0005", "RESCUE_LOW0002"]
    assert all(k in fill_keys for k in k_m1[2:])
    assert "BASE_K00000001" not in k_m1 and "BASE_K00000003" not in k_m1
    assert "RESCUE_GEN0004" not in k_m1 and "OUTSIDE_SL0006" not in k_m1
    assert gi["keys"]["m2"] == [k for _, k in submission.PROBE_FILLERS]
    assert gi["keys"]["m3"] == [k for _, k in submission.PROBE_FILLERS]


def test_probe2_stage_end_to_end_and_default_off_bit_exact_parity(tmp_path: Path):
    """End-to-end `isomer_rank.stage.run` test verifying:
      1. `shortlist_zero_prior_probe=False` is 100% bit-exact (`max_abs_diff == 0.0`) vs normal `stage.run`
         (and writes no sidecar).
      2. `shortlist_zero_prior_probe=True` writes `base_shortlist_keys.parquet` (`S_base`), selects `S_zero_prior`
         strictly by `a * formula_llr + b * cosine`, disables library promotion & `batch_delta_net`, and feeds
         `submission.guesses` with 0 overlap against `S_base`.
    """
    # Build minimal cleaned spectra.parquet (1 molecule)
    spectra = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m1"],
        "adduct": ["[M+H]+"],
        "precursor_mz": [251.1234],
        "ms2_mzs": [[100.05, 150.08, 200.10]],
        "ms2_normalized_intensities": [[0.4, 0.8, 1.0]],
    }), spectra)

    # Build minimal candidates/v1 directory: 60 candidates for m1
    # First 30 are annotated with huge pmid_count (high prior) and LOW cosine (0.10) -> dominate S_base (K=25)
    # Last 30 are PubChem-only with 0 pmid_count (low prior) and HIGH cosine (0.90) -> dominate S_zero_prior (K=25)
    cdir = tmp_path / "formula_to_isomer"
    cdir.mkdir()
    pq.write_table(pa.table({"molecule_id": ["m1"], "status": ["ok"]}), cdir / "molecules.parquet")

    n_cand = 60
    cand_rows = []
    cos_vals = []
    for i in range(n_cand):
        is_ann = i < 30
        rec = {
            "molecule_id": "m1",
            "formula_key": np.uint64(1001),
            "formula_rank": 1,
            "formula_llr": 0.0,
            "key": f"{'ANN' if is_ann else 'PUB'}KEY{i:08d}",
            "smiles": _smi(i + 1),
            "pmid_count": 500 if is_ann else 0,
            "patent_count": 100 if is_ann else 0,
            "n_taxa": 10 if is_ann else 0,
        }
        for f in rank_score.ANNOTATION_FLAGS:
            rec[f] = False
        if is_ann:
            rec["in_coconut"] = True
        cand_rows.append(rec)
        cos_vals.append(0.50 + 0.0001 * i if is_ann else 0.51 + 0.0001 * (i - 30))

    pq.write_table(pa.Table.from_pandas(pd.DataFrame(cand_rows), preserve_index=False), cdir / "candidates.parquet")
    (cdir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 100},
        "input": {"spectra": str(spectra), "spectra_sha256": sha256(spectra)},
    }))

    # Cosine cache matching `ranker-fragments` (shortlist=25 via shortlist_size=25)
    cos_dir = tmp_path / "cosines"
    cos_dir.mkdir()
    cos_arr = np.array(cos_vals, dtype=np.float32)
    np.save(cos_dir / "pair_cosine.npy", cos_arr)
    np.save(cos_dir / "cosine.npy", cos_arr.astype(np.float64))
    np.save(cos_dir / "blind.npy", np.zeros(n_cand, dtype=np.float32))
    np.save(cos_dir / "row_mol.npy", np.zeros(n_cand, dtype=np.int64))
    np.save(cos_dir / "query_vectors.npy", np.ones((1, 8), dtype=np.float32))
    pq.write_table(pa.table({
        "molecule_id": ["m1"],
        "mol": [0],
        "adduct": ["[M+H]+"],
        "n_peaks": [3],
        "precursor_mz": [251.1234],
    }), cos_dir / "spectra.parquet")
    (cos_dir / "record.json").write_text(json.dumps({
        "contract": "cosines/v1",
        "ranker": {"sha256": "0" * 64, "run": "synthetic"},
        "candidates": {
            "path": str(cdir),
            "sha256": sha256(cdir / "candidates.parquet"),
            "rows": n_cand,
            "molecules": 1,
        },
        "spectra": {
            "path": str(spectra),
            "sha256": sha256(spectra),
            "counts": {"rows": 1},
        },
        "counts": {"pairs": n_cand},
    }))

    # 1. Normal run vs explicit shortlist_zero_prior_probe=False -> bit-exact identical
    out_norm = tmp_path / "out_norm"
    out_off = tmp_path / "out_off"
    ir_stage.run(
        cdir, spectra, out_norm, reference=None, weights="ranker-fragments",
        cosines=cos_dir, allow_custom_ranker=True, shortlist_size=25, processes=1, log=lambda *_: None,
    )
    ir_stage.run(
        cdir, spectra, out_off, reference=None, weights="ranker-fragments",
        cosines=cos_dir, allow_custom_ranker=True, shortlist_size=25, shortlist_zero_prior_probe=False,
        processes=1, log=lambda *_: None,
    )
    df_norm = pq.read_table(out_norm / "ranked.parquet").to_pandas()
    df_off = pq.read_table(out_off / "ranked.parquet").to_pandas()
    pd.testing.assert_frame_equal(df_norm, df_off)
    assert np.array_equal(df_norm["key"].to_numpy(), df_off["key"].to_numpy())
    for col_name in ("score", "prior"):
        max_abs_diff = float(np.max(np.abs(df_norm[col_name].to_numpy(dtype=np.float64) - df_off[col_name].to_numpy(dtype=np.float64))))
        assert max_abs_diff == 0.0, f"{col_name} max_abs_diff={max_abs_diff}"
        assert np.allclose(df_norm[col_name].to_numpy(dtype=np.float64), df_off[col_name].to_numpy(dtype=np.float64), atol=0.0, rtol=0.0)
    assert not (out_norm / "base_shortlist_keys.parquet").exists()
    assert not (out_off / "base_shortlist_keys.parquet").exists()

    # 2. shortlist_zero_prior_probe=True run (also forces batch_delta_net off)
    out_probe = tmp_path / "out_probe"
    rec = ir_stage.run(
        cdir, spectra, out_probe, reference=None, weights="ranker-fragments",
        cosines=cos_dir, allow_custom_ranker=True, shortlist_size=25,
        batch_delta_net=True, shortlist_zero_prior_probe=True,
        processes=1, log=lambda *_: None,
    )
    assert (out_probe / "base_shortlist_keys.parquet").is_file()
    assert "shortlist_zero_prior_probe" in rec["input"]
    assert "batch_delta_net" not in rec["timing_s"]
    base_keys = set(pq.read_table(out_probe / "base_shortlist_keys.parquet").column("key").to_pylist())
    assert len(base_keys) == 25
    # S_base should be dominated by the high-prior annotated keys
    assert all(k.startswith("ANNKEY") for k in base_keys)

    # Probe 2 submission guesses: 25 rescued PubChem-only keys, exact 0 overlap with S_base!
    g_probe = submission.guesses(out_probe, probe="preshortlist-rescues-only")
    _assert_valid_probe_output(g_probe, spectra)
    emitted_keys = g_probe.set_index("molecule_id")["keys"]["m1"]
    assert len(set(emitted_keys) & base_keys) == 0
    assert all(k.startswith("PUBKEY") for k in emitted_keys)
    # Highest cosine PubChem-only candidate (idx 59) should be near the top (0 promoted rows)
    ranked_probe = pq.read_table(out_probe / "ranked.parquet").to_pandas()
    assert not ranked_probe["promoted"].any()


def test_kaggle_upload_and_notebook_wiring():
    ku = _load_module("_ku_w14_wiring", "pipeline/deploy/kaggle_upload.py")
    nb = _load_module("_nb_w14_wiring", "pipeline/deploy/notebook.py")

    # Config option exists in shortlist category and defaults to False
    spec = CFG.SPEC_BY_KEY["shortlist_zero_prior_probe"]
    assert spec.category == "shortlist"
    assert spec.default is False
    assert spec.notebook_const == "SHORTLIST_ZERO_PRIOR_PROBE"
    assert nb.SHORTLIST_ZERO_PRIOR_PROBE is False
    assert nb.stack_options() == {}

    # notebook_source with zero-prior-rerank sets PROBE only
    src1 = ku.notebook_source(None, probe="zero-prior-rerank")
    assert "PROBE = 'zero-prior-rerank'" in src1
    assert "SHORTLIST_ZERO_PRIOR_PROBE = False" in src1

    # notebook_source with preshortlist-rescues-only sets PROBE AND SHORTLIST_ZERO_PRIOR_PROBE = True
    src2 = ku.notebook_source(None, probe="preshortlist-rescues-only")
    assert "PROBE = 'preshortlist-rescues-only'" in src2
    assert "SHORTLIST_ZERO_PRIOR_PROBE = True" in src2

    # kaggle_upload.py CLI refuses --probe without --variant for both new probes
    for p in NEW_PROBES:
        r = subprocess.run(
            [sys.executable, "-I", str(ROOT / "pipeline" / "deploy" / "kaggle_upload.py"), "notebook", "--probe", p],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode != 0
        assert "--variant" in (r.stdout + r.stderr)


def test_shortlist_zero_prior_probe_safety_guards(tmp_path: Path):
    """Refuse `shortlist_zero_prior_probe=True` unless `probe == 'preshortlist-rescues-only'` (and `--variant` on Kaggle)."""
    ku = _load_module("_ku_w14_guards", "pipeline/deploy/kaggle_upload.py")

    # submission.run refuses shortlist_zero_prior_probe=True without probe='preshortlist-rescues-only'
    for bad_probe in (None, "zero-prior-rerank"):
        with pytest.raises(ValueError, match="preshortlist-rescues-only"):
            submission.run(
                tmp_path / "dummy.parquet",
                tmp_path / "out",
                probe=bad_probe,
                shortlist_zero_prior_probe=True,
            )

    # kaggle_upload.notebook_source refuses shortlist_zero_prior_probe=True without probe='preshortlist-rescues-only'
    for bad_probe in (None, "zero-prior-rerank"):
        with pytest.raises(SystemExit, match="preshortlist-rescues-only"):
            ku.notebook_source(None, stack_options={"shortlist_zero_prior_probe": True}, probe=bad_probe)

    # kaggle_upload.py CLI refuses --set shortlist_zero_prior_probe=true without --probe preshortlist-rescues-only
    r = subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "deploy" / "kaggle_upload.py"),
            "notebook", "--variant", "test-guard", "--set", "shortlist_zero_prior_probe=true",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "preshortlist-rescues-only" in (r.stdout + r.stderr)
