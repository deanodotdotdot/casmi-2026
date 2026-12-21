"""Focused checks of the condition-symmetric two-hop pools. Mechanical tests need no data; the output checks run
only when this checkout holds the build outputs (they skip otherwise)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.results.w16_big1b_sym_pools import report as R  # noqa: E402
from pipeline.results.w16_big1b_sym_pools import sym_pools as SP  # noqa: E402

HERE = Path(__file__).resolve().parent
# The placer's generator-row vocabulary (pipeline/c3_placer/schema.py on the Big 1C branch).
PLACER_FIELDS = {"key", "smiles", "formula_key", "source", "formula_llr", "parent_modcos", "parent_n_matched",
                 "n_routes", "min_parent_rank", "edit_hops", "gen_h1_z", "gen_h2"}
FORBIDDEN = {"condition", "stratum", "is_truth", "truth_in_set", "truth_in_known", "truth_in_novel",
             "tanimoto_to_truth", "tanimoto_to_truth_eval_only", "cluster_id", "fold", "molecule_id", "dataset",
             "is_answer", "board_split"}


def _pt(keys):
    return pd.DataFrame({"rank": range(1, len(keys) + 1), "parent_ik14": keys, "parent_smiles": ["C"] * len(keys),
                         "parent_formula_key": [1] * len(keys), "score_modcos": np.linspace(.9, .1, len(keys)),
                         "n_matched": [5] * len(keys), "score_hybrid": np.linspace(.9, .1, len(keys))})


def test_condition_parents_drop_shortlist_and_renumber_without_gaps():
    keys = [f"K{i:02d}" for i in range(50)]
    out = SP.condition_parents(_pt(keys), {"K00", "K03"})
    assert len(out) == SP.N_PARENTS
    assert [p["parent_rank"] for p in out] == list(range(1, 26))
    assert out[0]["parent_key"] == "K01" and out[0]["retrieval_rank"] == 2
    assert not {"K00", "K03"} & {p["parent_key"] for p in out}
    same = SP.condition_parents(_pt(keys), set())
    assert [p["parent_key"] for p in same] == keys[:25]


def test_blind_top3_uses_formula_llr_only():
    df = pd.DataFrame({"formula_key": [5, 5, 7, 9, 11], "formula_llr": [-1.0, -0.5, 0.2, -3.0, -0.5],
                       "key": list("abcde")})
    assert SP.blind_top3(df) == [(7, 0.2), (5, -0.5), (11, -0.5)]
    assert SP.blind_top3(df.iloc[:0]) == []


def test_worker_known_filter_equals_big1b_deleted_rule():
    """Big 1B drops `ck in known and ck not in deleted`; this run passes `known - deleted` instead, so the worker
    never sees the answer as a separate input. Both rules keep the same products."""
    known, deleted = {"a", "b", "ans", "cong"}, {"ans", "cong"}
    eff = known - deleted
    for ck in ["a", "b", "ans", "cong", "new"]:
        assert (ck in known and ck not in deleted) == (ck in eff)


def test_generate_task_has_no_answer_slot():
    import inspect
    src = inspect.getsource(SP.generate)
    assert "tid, parents, forms, logits_by_f, known_by_f = task" in src
    assert "truth" not in src.split('"""')[2]


def test_zscore_auc_and_cluster_ci():
    z = SP.zscore([1.0, 2.0, 3.0])
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12
    assert R.auc([2, 3], [0, 1]) == 1.0 and R.auc([0, 1], [0, 1]) == 0.5
    lo, hi = R.cluster_ci([1, 0, 1, 0], ["a", "a", "b", "b"], n_boot=200)
    assert 0 <= lo <= 50 <= hi <= 100


needs_build = pytest.mark.skipif(not R.POOLS.exists() or not R.EVAL.exists(), reason="build outputs not present")


@needs_build
def test_pool_parquet_carries_no_label_and_fits_placer_rows():
    pools = pd.read_parquet(R.POOLS)
    assert not {"is_truth", "answer_rank", "truth_keys", "tanimoto_to_truth_eval_only", "cluster_id", "fold"} & set(pools.columns)
    assert set(R.PLUGIN_COLS) <= set(pools.columns)
    assert set(pools.condition) == set(SP.CONDITIONS)
    assert pools.groupby(["molecule_id", "condition"]).gen_rank.max().max() <= SP.TOP_KEEP
    assert pools.duplicated(["molecule_id", "condition", "key"]).sum() == 0
    row = {k: pools.iloc[0][k] for k in R.PLUGIN_COLS}
    assert set(row) <= PLACER_FIELDS and not set(row) & FORBIDDEN
    try:
        from pipeline.c3_placer import schema as S
    except ImportError:
        return
    c = S.PluginCandidate.from_mapping({**row, "source": "twohop"})
    assert c.source == "twohop" and "gen_h2" in c.scores


@needs_build
def test_placer_loader_rows_are_condition_scoped_and_label_free():
    pools = SP.placer_pools()
    conds = {c for _, _, c in pools}
    assert conds <= set(SP.CONDITIONS) and {"A_twins", "B_tier3a", "B_tier3b"} <= conds
    for rows in list(pools.values())[:200]:
        assert 1 <= len(rows) <= 25
        assert all(set(r) == set(SP.PLACER_FIELDS) for r in rows)
        assert all(r["edit_hops"] in (1.0, 2.0) and r["n_routes"] >= 1 for r in rows)


@needs_build
def test_answer_never_in_cond_a_pools_and_parity_recorded():
    ev = pd.read_parquet(R.EVAL)
    a = ev[ev.condition.isin(["A_twins", "A_noref", "A_unannot"])]
    assert a.answer_rank.isna().all()
    assert len(ev) == 1175 * len(SP.CONDITIONS)
    hits = json.loads((HERE / "hit_tables.json").read_text())
    par = hits["parity_archived_B_tier3b"]
    assert par["n"] == 1175 and par["archived_hit100"] == 187 and par["archived_net_new100"] == 76
    assert par["identical_ranked_top100"] >= 1171


def test_summary_validates():
    from pipeline.results import summary_registry as SR
    p = HERE / "summary.json"
    if not p.exists():
        pytest.skip("summary not written yet")
    assert SR.validate_summary(json.loads(p.read_text()), root=Path(__file__).resolve().parents[3]) == []


def test_default_report_does_not_open_the_mixed_archive():
    """The Big 1B archive holds sealed-cluster anchors: only the opt-in --archive-parity path may open it."""
    import inspect
    src = inspect.getsource(R._main)
    assert "ARCHIVE" not in src and "formulas.json" not in src
    assert "if archive_parity:\n        dump(PARITY, compute_archive_parity(" in src
    assert "sealed_1_3_reads" not in inspect.getsource(R)
    assert "ARCHIVE" in inspect.getsource(R.compute_archive_parity)
