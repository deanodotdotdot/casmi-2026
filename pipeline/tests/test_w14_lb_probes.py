"""Tests for Wave 14 T02 zero-noise leaderboard class-additive probes (`pipeline/submission.py`).

Verifies all 4 deterministic `NO_SEED_PROBES`:
  - `generated-at-place`
  - `generated-only`
  - `unannotated-db-at-place`
  - `non-promoted-at-place`

Checks: 25 valid RDKit-parseable SMILES per molecule, 0 duplicate `competition_key`s, filler mass < 90 Da,
exact rank preservation, `(-specialist_prob, -score, key)` ordering in `generated-only`, production
`RANKED_SCHEMA` (`source` + sibling `formula_to_isomer/candidates.parquet`) compatibility, exact additive
partitioning (`max_partition_err < 1e-12`), and parity with `kaggle_upload.PROBES`.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from pipeline import submission
from pipeline.isomer_rank import score as rank_score

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
N = submission.MAX_GUESSES
NEW_PROBES = (
    "generated-at-place",
    "generated-only",
    "unannotated-db-at-place",
    "non-promoted-at-place",
)


def _mrr25(keys: list[str], truth_key: str) -> float:
    for r, k in enumerate(keys[:N], start=1):
        if k == truth_key:
            return 1.0 / float(r)
    return 0.0


def _make_rich_ranked(
    tmp_path: Path,
    *,
    production_schema: bool = False,
) -> tuple[Path, Path, dict[str, str], pd.DataFrame]:
    """Build a synthetic 7-molecule ranking directory exercising every probe path and edge case.

    Molecules:
      - `m_prom`:     Rank 1 promoted library hit (annotated); Rank 2 annotated DB; Rank 3 unannotated DB; 25 total.
      - `m_ann`:      !promoted; Rank 1 annotated DB (truth); Rank 4 generated; Rank 6 unannotated DB; 25 total.
      - `m_unann`:    !promoted; Rank 1 annotated DB; Rank 2 unannotated DB (truth); Rank 5 generated; 25 total.
      - `m_gen`:      !promoted; Rank 1 annotated DB; Ranks 4, 7, 10 generated (with distinct specialist_prob/score;
                      Rank 7 has highest specialist_prob and is truth); 25 total.
      - `m_gen_tie`:  !promoted; 3 generated rows with tied specialist_prob -> tie-break on -score, then key asc.
      - `m_clash`:    !promoted; includes PROBE_FILLERS[0] and PROBE_FILLERS[1] among real candidates + short list (6).
      - `m_empty`:    0 candidates (fallback molecule).
    """
    mols = ["m_prom", "m_ann", "m_unann", "m_gen", "m_gen_tie", "m_clash", "m_empty"]
    rows: list[dict] = []
    cand_rows: list[dict] = []
    truth: dict[str, str] = {}

    def _smi(idx: int) -> str:
        # Heavy valid SMILES (> 160 Da) that never collide with <90 Da PROBE_FILLERS
        return f"c1ccc(CC(=O)O{'C' * (idx % 6 + 3)})cc1{'C' * (idx // 6 + 1)}"

    def _add_row(
        mid: str,
        rank: int,
        key: str,
        smi: str,
        *,
        score: float,
        promoted: bool = False,
        is_generated: bool = False,
        specialist_prob: float = float("nan"),
        in_coconut: bool = False,
        in_chebi: bool = False,
        source: str | None = None,
    ) -> None:
        src = source if source is not None else ("deep_reach_vnp1" if is_generated else "index")
        rows.append(
            {
                "molecule_id": mid,
                "rank": rank,
                "key": key,
                "smiles": smi,
                "score": float(score),
                "promoted": bool(promoted),
                "is_generated": bool(is_generated),
                "specialist_prob": float(specialist_prob),
                "source": src,
                "in_coconut": bool(in_coconut),
                "in_chebi": bool(in_chebi),
            }
        )
        if not is_generated:
            c_rec = {"molecule_id": mid, "key": key}
            for f in rank_score.ANNOTATION_FLAGS:
                c_rec[f] = False
            c_rec["in_coconut"] = bool(in_coconut)
            c_rec["in_chebi"] = bool(in_chebi)
            cand_rows.append(c_rec)

    # 1. m_prom: Rank 1 promoted (truth), Rank 2 annotated, Rank 3 unannotated, rest annotated
    for r in range(1, 26):
        k = f"PROMKEY{r:07d}"
        _add_row(
            "m_prom", r, k, _smi(r),
            score=30.0 - 0.5 * r,
            promoted=(r == 1),
            in_coconut=(r != 3),
        )
    truth["m_prom"] = "PROMKEY0000001"

    # 2. m_ann: Rank 1 annotated (truth), Rank 4 generated, Rank 6 unannotated
    for r in range(1, 26):
        k = f"ANNKEY{r:08d}"
        _add_row(
            "m_ann", r, k, _smi(r + 30),
            score=28.0 - 0.4 * r,
            is_generated=(r == 4),
            specialist_prob=(0.35 if r == 4 else float("nan")),
            in_coconut=(r not in (4, 6)),
        )
    truth["m_ann"] = "ANNKEY00000001"

    # 3. m_unann: Rank 1 annotated, Rank 2 unannotated (truth), Rank 5 generated
    for r in range(1, 26):
        k = f"UNANKEY{r:07d}"
        _add_row(
            "m_unann", r, k, _smi(r + 60),
            score=27.0 - 0.4 * r,
            is_generated=(r == 5),
            specialist_prob=(0.25 if r == 5 else float("nan")),
            in_chebi=(r not in (2, 5)),
        )
    truth["m_unann"] = "UNANKEY0000002"

    # 4. m_gen: Ranks 4, 7, 10 generated; Rank 7 has highest specialist_prob (0.91) and is truth
    gen_specs = {
        4: (0.40, 22.0, "deep_reach_vnp1"),
        7: (0.91, 20.5, "deep_reach_v1_regio"),
        10: (0.65, 24.0, "predicted_vnp1"),
    }
    for r in range(1, 26):
        k = f"GENKEY{r:08d}"
        is_g = r in gen_specs
        sp, sc, src = gen_specs[r] if is_g else (float("nan"), 26.0 - 0.3 * r, "index")
        _add_row(
            "m_gen", r, k, _smi(r + 90),
            score=sc,
            is_generated=is_g,
            specialist_prob=sp,
            source=src,
            in_coconut=(not is_g and r % 2 == 1),
        )
    truth["m_gen"] = "GENKEY00000007"

    # 5. m_gen_tie: 3 generated rows at ranks 3, 5, 8 testing (-specialist_prob, -score, key) tie-breaking
    tie_specs = {
        3: ("GTIE_B", 0.70, 15.0),
        5: ("GTIE_A", 0.70, 15.0),  # same prob & score as rank 3 -> key 'GTIE_A' < 'GTIE_B'
        8: ("GTIE_C", 0.70, 18.0),  # same prob, higher score -> ranks 1st in generated-only
    }
    for r in range(1, 12):
        if r in tie_specs:
            k, sp, sc = tie_specs[r]
            _add_row("m_gen_tie", r, k, _smi(r + 120), score=sc, is_generated=True, specialist_prob=sp)
        else:
            _add_row("m_gen_tie", r, f"TIEK{r:010d}", _smi(r + 120), score=20.0 - r, in_coconut=True)
    truth["m_gen_tie"] = "GTIE_C"

    # 6. m_clash: short list (6 rows) where rank 2 and rank 4 clash with PROBE_FILLERS[0] and PROBE_FILLERS[1]
    f0_s, f0_k = submission.PROBE_FILLERS[0]
    f1_s, f1_k = submission.PROBE_FILLERS[1]
    _add_row("m_clash", 1, "CLASH000000001", _smi(151), score=25.0, in_coconut=True)
    _add_row("m_clash", 2, f0_k, f0_s, score=24.0, is_generated=False, in_coconut=False)
    _add_row("m_clash", 3, "CLASH000000003", _smi(153), score=23.0, is_generated=True, specialist_prob=0.55)
    _add_row("m_clash", 4, f1_k, f1_s, score=22.0, is_generated=True, specialist_prob=0.80)
    _add_row("m_clash", 5, "CLASH000000005", _smi(155), score=21.0, in_coconut=False)
    _add_row("m_clash", 6, "CLASH000000006", _smi(156), score=20.0, in_coconut=True)
    truth["m_clash"] = "CLASH000000005"

    # 7. m_empty: 0 rows
    truth["m_empty"] = "ABSENT00000001"

    df = pd.DataFrame(rows)
    ir = tmp_path / "isomer_rank"
    ir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"molecule_id": mols}), ir / "molecules.parquet")

    if production_schema:
        # Standard RANKED_SCHEMA columns only (no is_generated, no specialist_prob, no ANNOTATION_FLAGS)
        prod_df = df[["molecule_id", "rank", "key", "smiles", "score", "promoted", "source"]].copy()
        pq.write_table(pa.Table.from_pandas(prod_df, preserve_index=False), ir / "ranked.parquet")
        f2i = tmp_path / "formula_to_isomer"
        f2i.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(cand_rows), preserve_index=False), f2i / "candidates.parquet")
    else:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), ir / "ranked.parquet")

    spectra = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({"molecule_id": mols}), spectra)
    return ir, spectra, truth, df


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


def test_registration_and_kaggle_upload_parity():
    for p in NEW_PROBES:
        assert p in submission.PROBES
        assert p in submission.NO_SEED_PROBES
        assert p in submission.PROBE_CLASS_ADDITIVE
        submission.check_probe(p, None)
        with pytest.raises(ValueError, match="no shuffle seed"):
            submission.check_probe(p, 0)
        parsed = submission.build_arg_parser().parse_args(["--spectra", "s.parquet", "--out", "o", "--probe", p])
        assert parsed.probe == p and parsed.shuffle_seed is None

    spec = importlib.util.spec_from_file_location("_ku_w14_t02", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    ku = importlib.util.module_from_spec(spec)
    sys.modules["_ku_w14_t02"] = ku
    spec.loader.exec_module(ku)
    assert ku.PROBES == submission.PROBES
    assert ku.NO_SEED_PROBES == submission.NO_SEED_PROBES


@pytest.mark.parametrize("production_schema", [False, True])
@pytest.mark.parametrize("probe", NEW_PROBES)
def test_all_four_probes_valid_and_deterministic(tmp_path: Path, production_schema: bool, probe: str):
    ir, spectra, _, _ = _make_rich_ranked(tmp_path, production_schema=production_schema)
    g1 = submission.guesses(ir, probe=probe)
    g2 = submission.guesses(ir, probe=probe)
    assert g1.equals(g2)
    _assert_valid_probe_output(g1, spectra)
    with pytest.raises(ValueError, match="writes 25 guesses"):
        submission.guesses(ir, n=10, probe=probe)


@pytest.mark.parametrize("production_schema", [False, True])
def test_generated_at_place_exact_ranks(tmp_path: Path, production_schema: bool):
    ir, spectra, _, _ = _make_rich_ranked(tmp_path, production_schema=production_schema)
    g = submission.guesses(ir, probe="generated-at-place").set_index("molecule_id")
    fill_keys = {k for _, k in submission.PROBE_FILLERS}

    # m_gen has generated rows at exact ranks 4, 7, 10 (0-based indices 3, 6, 9)
    k_gen = g["keys"]["m_gen"]
    assert k_gen[3] == "GENKEY00000004"
    assert k_gen[6] == "GENKEY00000007"
    assert k_gen[9] == "GENKEY00000010"
    for idx in range(N):
        if idx not in (3, 6, 9):
            assert k_gen[idx] in fill_keys

    # m_prom and m_empty have 0 generated rows -> all 25 fillers
    assert set(g["keys"]["m_prom"]) == fill_keys
    assert set(g["keys"]["m_empty"]) == fill_keys

    # m_clash has generated rows at ranks 3 and 4 (rank 4 is PROBE_FILLERS[1]!)
    k_clash = g["keys"]["m_clash"]
    assert k_clash[2] == "CLASH000000003"
    assert k_clash[3] == submission.PROBE_FILLERS[1][1]
    assert len(set(k_clash)) == N


def test_generated_only_specialist_ordering_and_fallback(tmp_path: Path):
    # With explicit specialist_prob column: (-specialist_prob, -score, key)
    ir_full, _, _, _ = _make_rich_ranked(tmp_path / "full", production_schema=False)
    g_full = submission.guesses(ir_full, probe="generated-only").set_index("molecule_id")
    fill_keys = {k for _, k in submission.PROBE_FILLERS}

    # m_gen: 0.91 (GENKEY7) > 0.65 (GENKEY10) > 0.40 (GENKEY4)
    k_gen = g_full["keys"]["m_gen"]
    assert k_gen[:3] == ["GENKEY00000007", "GENKEY00000010", "GENKEY00000004"]
    assert all(k in fill_keys for k in k_gen[3:])

    # m_gen_tie: same specialist_prob 0.70 -> GTIE_C (score 18) > GTIE_A (score 15, key A) > GTIE_B (score 15, key B)
    k_tie = g_full["keys"]["m_gen_tie"]
    assert k_tie[:3] == ["GTIE_C", "GTIE_A", "GTIE_B"]
    assert all(k in fill_keys for k in k_tie[3:])

    # m_clash: rank 4 (0.80, PROBE_FILLERS[1]) > rank 3 (0.55, CLASH3), zero duplicate keys
    k_clash = g_full["keys"]["m_clash"]
    assert k_clash[:2] == [submission.PROBE_FILLERS[1][1], "CLASH000000003"]
    assert len(set(k_clash)) == N

    # Under production RANKED_SCHEMA (no specialist_prob): falls back to (-score, key)
    ir_prod, _, _, _ = _make_rich_ranked(tmp_path / "prod", production_schema=True)
    g_prod = submission.guesses(ir_prod, probe="generated-only").set_index("molecule_id")
    # m_gen scores: GENKEY10 (24.0) > GENKEY4 (22.0) > GENKEY7 (20.5)
    assert g_prod["keys"]["m_gen"][:3] == ["GENKEY00000010", "GENKEY00000004", "GENKEY00000007"]


@pytest.mark.parametrize("production_schema", [False, True])
def test_unannotated_db_at_place_exact_ranks(tmp_path: Path, production_schema: bool):
    ir, _, _, _ = _make_rich_ranked(tmp_path, production_schema=production_schema)
    g = submission.guesses(ir, probe="unannotated-db-at-place").set_index("molecule_id")
    fill_keys = {k for _, k in submission.PROBE_FILLERS}

    # m_prom: rank 1 is promoted (excluded), rank 3 is unannotated & !promoted -> ONLY rank 3 kept!
    k_prom = g["keys"]["m_prom"]
    assert k_prom[2] == "PROMKEY0000003"
    assert all(k_prom[i] in fill_keys for i in range(N) if i != 2)

    # m_unann: rank 2 is unannotated DB (kept), rank 5 is generated (excluded), rest annotated (excluded)
    k_unann = g["keys"]["m_unann"]
    assert k_unann[1] == "UNANKEY0000002"
    assert all(k_unann[i] in fill_keys for i in range(N) if i != 1)

    # m_ann: rank 6 is unannotated DB, rank 4 is generated (excluded)
    k_ann = g["keys"]["m_ann"]
    assert k_ann[5] == "ANNKEY00000006"
    assert all(k_ann[i] in fill_keys for i in range(N) if i != 5)


def test_unannotated_db_missing_annotations_raises(tmp_path: Path):
    ir = tmp_path / "isomer_rank"
    ir.mkdir()
    pq.write_table(pa.table({"molecule_id": ["m1"]}), ir / "molecules.parquet")
    pq.write_table(
        pa.table({"molecule_id": ["m1"], "rank": [1], "key": ["K1"], "smiles": ["CCCCCC"]}),
        ir / "ranked.parquet",
    )
    with pytest.raises(FileNotFoundError, match="unannotated-db-at-place"):
        submission.guesses(ir, probe="unannotated-db-at-place")


@pytest.mark.parametrize("production_schema", [False, True])
def test_non_promoted_at_place_exact_behavior(tmp_path: Path, production_schema: bool):
    ir, _, _, _ = _make_rich_ranked(tmp_path, production_schema=production_schema)
    plain = submission.guesses(ir).set_index("molecule_id")
    g = submission.guesses(ir, probe="non-promoted-at-place").set_index("molecule_id")
    fill_keys = [k for _, k in submission.PROBE_FILLERS]

    # m_prom has promoted == True at Rank 1 -> completely blanked with 25 fillers
    assert g["keys"]["m_prom"] == fill_keys

    # All !promoted molecules with 25 candidates match plain submission bit-for-bit
    for mid in ("m_ann", "m_unann", "m_gen"):
        assert g.smiles[mid] == plain.smiles[mid]
        assert g["keys"][mid] == plain["keys"][mid]

    # m_clash (!promoted, 6 candidates) keeps exact 6 candidates at ranks 1..6 and fills 7..25 without clashing
    assert g["keys"]["m_clash"][:6] == plain["keys"]["m_clash"]
    assert len(set(g["keys"]["m_clash"])) == N

    # m_empty -> 25 fillers
    assert g["keys"]["m_empty"] == fill_keys


def test_exact_additive_partition_error_lt_1e12(tmp_path: Path):
    ir, _, truth, df = _make_rich_ranked(tmp_path, production_schema=False)
    plain = submission.guesses(ir).set_index("molecule_id")
    g_gen = submission.guesses(ir, probe="generated-at-place").set_index("molecule_id")
    g_unann = submission.guesses(ir, probe="unannotated-db-at-place").set_index("molecule_id")
    g_nonprom = submission.guesses(ir, probe="non-promoted-at-place").set_index("molecule_id")

    mols = list(plain.index)
    mrr_base = np.array([_mrr25(plain["keys"][m], truth[m]) for m in mols])
    mrr_gen = np.array([_mrr25(g_gen["keys"][m], truth[m]) for m in mols])
    mrr_unann = np.array([_mrr25(g_unann["keys"][m], truth[m]) for m in mols])
    mrr_nonprom = np.array([_mrr25(g_nonprom["keys"][m], truth[m]) for m in mols])

    # Complement masks directly from df
    is_prom = df["promoted"].to_numpy(dtype=bool)
    is_gen = df["is_generated"].to_numpy(dtype=bool)
    is_ann = df["in_coconut"].to_numpy(dtype=bool) | df["in_chebi"].to_numpy(dtype=bool)
    prom_mols = set(df.loc[(df["rank"] == 1) & is_prom, "molecule_id"])

    def _slot_mrr(mask: np.ndarray) -> np.ndarray:
        sub = df.loc[mask]
        by_m: dict[str, dict[int, str]] = {}
        for mid, rnk, key in zip(sub["molecule_id"], sub["rank"], sub["key"]):
            by_m.setdefault(str(mid), {})[int(rnk)] = str(key)
        out = np.zeros(len(mols), dtype=np.float64)
        for i, m in enumerate(mols):
            for rnk, key in by_m.get(m, {}).items():
                if key == truth[m]:
                    out[i] = 1.0 / float(rnk)
                    break
        return out

    mrr_prom_mols = _slot_mrr(df["molecule_id"].isin(prom_mols).to_numpy(dtype=bool))
    mrr_prom_slots = _slot_mrr(is_prom)
    mrr_ann_unprom = _slot_mrr((~is_gen) & (~is_prom) & is_ann)

    err_mol_split = float(np.max(np.abs(mrr_base - (mrr_prom_mols + mrr_nonprom))))
    err_4way_slot = float(np.max(np.abs(mrr_base - (mrr_prom_slots + mrr_gen + mrr_unann + mrr_ann_unprom))))
    assert err_mol_split < 1e-12
    assert err_4way_slot < 1e-12

    # Spot-check exact contributions
    assert abs((mrr_base.mean() - mrr_nonprom.mean()) - (1.0 / len(mols))) < 1e-12  # m_prom rank 1
    assert abs(mrr_unann.mean() - ((0.5 + 0.2) / len(mols))) < 1e-12  # m_unann rank 2 + m_clash rank 5
    assert abs(mrr_gen.mean() - ((1.0 / 7.0 + 1.0 / 8.0) / len(mols))) < 1e-12  # m_gen rank 7 + m_gen_tie rank 8


def test_m6_simplex_solver_recovers_exact_shares():
    spec = importlib.util.spec_from_file_location(
        "_cal_shares_test",
        ROOT / "pipeline" / "results" / "w14_t02_lb_probes" / "calibrate_shares.py",
    )
    cal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cal)

    # Full-rank 5x5 synthetic class-response matrix
    A = np.array(
        [
            [0.90, 0.65, 0.30, 0.00, 0.00],
            [0.05, 0.20, 0.25, 0.00, 0.00],
            [0.05, 0.15, 0.45, 1.00, 1.00],
            [0.92, 0.72, 0.38, 0.025, 0.012],
            [0.92, 0.72, 0.38, 0.050, 0.005],
        ],
        dtype=np.float64,
    )
    w_true = np.array([0.24, 0.26, 0.14, 0.22, 0.14], dtype=np.float64)
    b = A @ w_true
    sol = cal.solve_simplex_lsq(A, b)
    w_hat = np.asarray(sol["weights_vec"], dtype=np.float64)
    assert sol["success"]
    assert abs(float(np.sum(w_hat)) - 1.0) < 1e-9
    assert np.all(w_hat >= -1e-12)
    assert float(np.max(np.abs(w_hat - w_true))) < 1e-4
    assert sol["max_abs_err"] < 1e-6
