"""Reach v3 (#15) Phase 2: the nested tier selection never uses a model that saw the held-out fold, and ingest
fails closed on any shard whose provenance does not match the plan.

The script under test lives in the experiment's record folder; it is loaded by path.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "run_phase2_eval.py"
DS = "enveda_natural_products"


@pytest.fixture(scope="module")
def R():
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Nested selection: inner OOF
# ---------------------------------------------------------------------------

class _FoldRecorder:
    """Stub specialist: column 0 of X holds the molecule's fold; it predicts the bitmask of the folds it saw."""

    def __init__(self, random_state: int = 0, feature_schema: str = "v1") -> None:
        self.random_state = random_state
        self.folds: list[int] = []

    def fit(self, X, y, sample_weight=None):
        self.folds = sorted({int(v) for v in np.asarray(X)[:, 0]})
        return self

    def predict_proba(self, X):
        return np.full(len(X), float(sum(1 << f for f in self.folds)))


def _decode(p: np.ndarray) -> list[int]:
    code = int(p[0])
    return [f for f in range(5) if (code >> f) & 1]


def _items() -> list[dict]:
    items = []
    for fold in (0, 1, 2, 3, 4, -1):
        for j in range(3):
            X = np.full((2, 3), float(fold))
            items.append({
                "molecule_id": f"m{fold}_{j}", "fold": fold, "is_np": j != 2,
                "XA": X.copy(), "XB": X.copy(), "yB": np.array([1.0, 0.0]), "novA": [{}, {}], "novB": [{}, {}],
            })
    return items


def test_inner_oof_never_sees_the_held_out_fold(R, monkeypatch):
    monkeypatch.setattr(R.LIR, "LocalIsomerSpecialist", _FoldRecorder)
    items = _items()
    inner = R.run_inner_oof(items, "v1")
    R.assert_no_selection_leak(inner)
    none = [None] * len(items)
    for f in R.FOLDS:
        its, pA, pB = R.selection_inputs(str(f), items, none, none, inner)
        assert {it["fold"] for it in its} == set(R.FOLDS) - {f}
        for it, a, b in zip(its, pA, pB):
            seen = _decode(b)
            assert f not in seen and it["fold"] not in seen
            assert seen == sorted(set(R.FOLDS) - {f, it["fold"]})
            assert _decode(a) == seen
        for i, it in enumerate(items):
            if it["fold"] in (f, -1):
                assert inner[f]["pA"][i] is None and inner[f]["pB"][i] is None


def test_old_selection_on_ordinary_oof_is_flagged(R, monkeypatch):
    """Before the fix, fold f's thresholds were chosen on the ordinary OOF probabilities of the other folds; the model
    that scored fold g was trained on every fold but g, so it saw fold f. The leak check must refuse that."""
    monkeypatch.setattr(R.LIR, "LocalIsomerSpecialist", _FoldRecorder)
    items = _items()
    spec, _ = R._fit_on_folds(items, [x for x in R.FOLDS if x != 0], "v1", 42)
    assert 1 in spec.folds  # the ordinary OOF model of fold 0 saw fold 1
    old = {f: {"pA": None, "pB": None, "train_folds_by_fold": {g: [x for x in R.FOLDS if x != g] for g in R.FOLDS if g != f}}
           for f in R.FOLDS}
    with pytest.raises(RuntimeError, match="was trained on"):
        R.assert_no_selection_leak(old)
    with pytest.raises(RuntimeError, match="was trained on"):
        R.nested_selection(None, items, [None] * len(items), [None] * len(items), old, None, allow_tier2=True)


def test_leak_check_requires_the_four_other_folds(R):
    inner = {f: {"train_folds_by_fold": {g: [x for x in R.FOLDS if x not in (f, g)] for g in R.FOLDS if g != f}} for f in R.FOLDS}
    R.assert_no_selection_leak(inner)
    del inner[2]["train_folds_by_fold"][0]
    with pytest.raises(RuntimeError, match="not the four other folds"):
        R.assert_no_selection_leak(inner)


def test_all_fold_pick_uses_ordinary_oof_on_folds_0_to_4(R, monkeypatch):
    monkeypatch.setattr(R.LIR, "LocalIsomerSpecialist", _FoldRecorder)
    items = _items()
    outer_a = [np.array([float(i)]) for i in range(len(items))]
    its, pA, _ = R.selection_inputs("all", items, outer_a, outer_a, R.run_inner_oof(items, "v1"))
    assert all(it["fold"] in R.FOLDS for it in its) and len(its) == 15
    assert all(a is outer_a[items.index(it)] for it, a in zip(its, pA))


def test_selection_refuses_a_missing_inner_probability(R, monkeypatch):
    monkeypatch.setattr(R.LIR, "LocalIsomerSpecialist", _FoldRecorder)
    items = _items()
    inner = R.run_inner_oof(items, "v1")
    i = next(k for k, it in enumerate(items) if it["fold"] == 1)
    inner[0]["pB"][i] = None
    with pytest.raises(RuntimeError, match="no inner-OOF probability"):
        R.selection_inputs("0", items, [None] * len(items), [None] * len(items), inner)


# ---------------------------------------------------------------------------
# Ingest provenance
# ---------------------------------------------------------------------------

def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_shard(sdir: Path, pairs, *, profile="wave_d_s4_t1a", ckpt="aa", bad_cand_sha=False, drop=None,
                 scorers=("ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg")) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    cand = pd.DataFrame([{"molecule_id": m, "key": k, "smiles": "C" * (n + 1)} for n, (m, k) in enumerate(pairs)])
    cand_p = sdir / "candidates.parquet"
    cand.to_parquet(cand_p, index=False)
    scored = [p for p in pairs if p != drop]
    n = len(scored)
    sc = pd.DataFrame({
        "molecule_id": [m for m, _ in scored], "key": [k for _, k in scored], "smiles": ["C"] * n,
        "cos_A_ema": np.full(n, 0.1), "cos_B_ema": np.full(n, 0.2), "cos_sim67": np.full(n, 0.3), "cos_final30B": np.full(n, 0.4),
        "flare_v1_score": np.full(n, 0.5), "flare_v2_score": np.full(n, 0.6), "glacier_v2_hybrid": np.full(n, 0.7),
        "iceberg_hybrid": np.full(n, np.nan),
    })
    out = sdir / "out"
    out.mkdir(exist_ok=True)
    sp = out / "scores.parquet"
    sc.to_parquet(sp, index=False)
    rec = {
        "profile": profile, "scorers": list(scorers), "mode": "local", "device": "cpu",
        "parity_config": {"tf32_disabled": True},
        "inputs": {"candidates_sha256": ("0" * 64) if bad_cand_sha else _sha(cand_p)},
        "checkpoints": {"ens4_0": {"sha256": ckpt, "bytes": 1}},
        "output": {"scores_sha256": _sha(sp)},
    }
    (out / "scores.record.json").write_text(json.dumps(rec), encoding="utf-8")
    return out


def _setup(R, tmp_path, monkeypatch, pooled):
    monkeypatch.setattr(R.DC, "DEV_DATASETS", (DS,))
    monkeypatch.setattr(R, "RECORD_DIR", tmp_path / "records")
    (tmp_path / "records").mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    for mode in R.MODES:
        for pool in R.POOL_FILES:
            mA: dict = {}
            if mode == "noref" and pool == "wide":
                for m, k in pooled:
                    mA.setdefault(m, []).append({"key": k})
            (cache / f"{DS}_{mode}_{R.POOL_FILES[pool]}.json").write_text(json.dumps({"mA": mA, "mB": {}}), encoding="utf-8")
    plan = tmp_path / "plan"
    plan.mkdir()
    return cache, plan


def _plan_summary(plan: Path, names) -> None:
    (plan / "plan_summary.json").write_text(json.dumps(
        {"plans": {n: {"candidates": str(plan / n / "candidates.parquet")} for n in names}}), encoding="utf-8")


PAIRS = [("m1", "AAAAAAAAAAAAAA"), ("m1", "BBBBBBBBBBBBBB"), ("m2", "CCCCCCCCCCCCCC")]


def test_ingest_accepts_planned_shards_and_records_checkpoints(R, tmp_path, monkeypatch):
    cache, plan = _setup(R, tmp_path, monkeypatch, PAIRS)
    o0 = _write_shard(plan / "shard_0", PAIRS[:2])
    o1 = _write_shard(plan / "topup", PAIRS[2:])
    _plan_summary(plan, ["shard_0"])
    (plan / "topup" / "topup_plan.json").write_text(json.dumps({"candidates": str(plan / "topup" / "candidates.parquet")}), encoding="utf-8")
    man = R.run_ingest([o0, o1], cache, plan)
    assert man["profile"] == "wave_d_s4_t1a"
    assert man["checkpoints"] == {"ens4_0": {"sha256": "aa", "bytes": 1}}
    assert [s["shard"] for s in man["shards"]] == ["shard_0", "topup"]
    assert man["datasets"][DS]["rows"] == 3


@pytest.mark.parametrize("kw, msg", [
    ({"profile": "wave_d_s4"}, "profile"),
    ({"bad_cand_sha": True}, "SHA-256"),
    ({"drop": PAIRS[1]}, "scored pairs differ"),
    ({"scorers": ("ens4", "flare_v1")}, "did not run"),
])
def test_ingest_refuses_bad_provenance(R, tmp_path, monkeypatch, kw, msg):
    cache, plan = _setup(R, tmp_path, monkeypatch, PAIRS)
    o0 = _write_shard(plan / "shard_0", PAIRS, **kw)
    _plan_summary(plan, ["shard_0"])
    with pytest.raises(RuntimeError, match=msg):
        R.run_ingest([o0], cache, plan)


def test_ingest_refuses_an_unplanned_candidates_file(R, tmp_path, monkeypatch):
    cache, plan = _setup(R, tmp_path, monkeypatch, PAIRS)
    o0 = _write_shard(plan / "shard_0", PAIRS)
    _plan_summary(plan, [])
    with pytest.raises(RuntimeError, match="not a candidates file of the plan"):
        R.run_ingest([o0], cache, plan)


def test_ingest_refuses_mixed_checkpoints(R, tmp_path, monkeypatch):
    cache, plan = _setup(R, tmp_path, monkeypatch, PAIRS)
    o0 = _write_shard(plan / "shard_0", PAIRS[:2], ckpt="aa")
    o1 = _write_shard(plan / "shard_1", PAIRS[2:], ckpt="bb")
    _plan_summary(plan, ["shard_0", "shard_1"])
    with pytest.raises(RuntimeError, match="checkpoint"):
        R.run_ingest([o0, o1], cache, plan)


def test_ingest_fails_closed_on_a_pooled_pair_without_score(R, tmp_path, monkeypatch):
    cache, plan = _setup(R, tmp_path, monkeypatch, PAIRS + [("m3", "DDDDDDDDDDDDDD")])
    o0 = _write_shard(plan / "shard_0", PAIRS)
    _plan_summary(plan, ["shard_0"])
    with pytest.raises(RuntimeError, match="no Stage-2 score"):
        R.run_ingest([o0], cache, plan)


def test_run_refuses_the_smoke_cache(R, monkeypatch):
    monkeypatch.setattr(R, "EVAL_DIR", R.OUT / "track2_reach_v3_placement")
    with pytest.raises(RuntimeError, match="synthetic smoke-test scores"):
        R.run_all(R.SMOKE_CACHE, skip_judge=True)
