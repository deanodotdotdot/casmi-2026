"""rollup (results/rollup/README.md): the rolled-up model's file and record, and its registration."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct_t1_rollup.json"
CHAMPION = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct_t1.json"
NEW = {"glacier2": 17, "isdb": 7, "adductfit": 23}

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="the rollup model is not built")


def test_model_is_the_champions_columns_plus_the_new_scorers():
    from predict.rerank import TreeModel
    from predict.scorers import load
    model, champion = json.loads(MODEL.read_text()), json.loads(CHAMPION.read_text())
    new = [c for s in NEW for c in load(s).columns]
    assert [len(load(s).columns) for s in NEW] == list(NEW.values())
    assert model["features"] == champion["features"] + new and len(model["features"]) == 92 + sum(NEW.values())
    assert model["objective"] == champion["objective"] == "rank:ndcg"
    assert model["n_trees"] == len(model["trees"]) == 720 * 5
    assert model["meta"]["scorers"] == champion["meta"]["scorers"] + list(NEW)
    for key in ("setting", "top", "variant", "keep_ids", "retier_train", "retier_weight_share"):
        assert model["meta"][key] == champion["meta"][key], key
    assert model["meta"]["rounds_fixed"] is True and model["meta"]["bag"]["seeds"] == [0, 1, 2, 3, 4]
    constraints = model["meta"]["monotone_constraints"].strip("()").split(",")
    assert len(constraints) == len(model["features"]) and set(constraints) <= {"-1", "0", "1"}
    assert list(TreeModel(model).features) == model["features"]


def test_record_names_the_model_file():
    record = json.loads((ROOT / "results/rollup/fit.json").read_text())
    assert record["model_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert record["seeds"] == [0, 1, 2, 3, 4] and len(record["member_fits"]) == 5
    for fit in record["member_fits"]:
        assert fit["molecules"] == {"plain": 1308, "regrouped": 902}
        assert abs(fit["weight"]["regrouped_share_of_class2_weight"] - 0.2) < 1e-9
    constraints = json.loads((ROOT / "results/rollup/constraints.json").read_text())
    assert constraints["monotone_constraints"] == json.loads(MODEL.read_text())["meta"]["monotone_constraints"]


def test_registration_adds_one_variant_and_changes_no_other():
    from rankers.rollup import register as R
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    before = {k: v for k, v in params["variants"].items() if k != R.VARIANT}
    out = R.registered(json.loads(json.dumps({**params, "variants": before})))
    names = list(out["variants"])
    assert names.index(R.VARIANT) == names.index(R.BASE) + 1
    assert {k: v for k, v in out["variants"].items() if k != R.VARIANT} == before
    assert [n for n in names if n != R.VARIANT] == list(before)
    new, base = out["variants"][R.VARIANT], before[R.BASE]
    assert new["rerank"] == {**base["rerank"], "model": MODEL.name, "extra": base["rerank"]["extra"] + list(NEW)}
    assert new["kaggle"]["datasets"] == base["kaggle"]["datasets"] + [R.ISDB_DATASET]
    assert {k: v for k, v in new.items() if k not in ("submission", "rerank", "kaggle")} == \
        {k: v for k, v in base.items() if k not in ("submission", "rerank", "kaggle")}
    assert R.registered(out) == out  # re-running replaces the variant in place
