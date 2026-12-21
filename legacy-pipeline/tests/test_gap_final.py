"""gap-final (results/gap/final/README.md): the built model's file and record, and the private registration."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct_t1.json"
CHAMPION = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.json"


def test_model_is_the_champions_columns_and_scope():
    from predict.rerank import TreeModel
    model, champion = json.loads(MODEL.read_text()), json.loads(CHAMPION.read_text())
    assert model["features"] == champion["features"] and len(model["features"]) == 92
    assert model["objective"] == champion["objective"] == "rank:ndcg"
    assert model["n_trees"] == len(model["trees"]) == 720
    for key in ("scorers", "setting", "top", "variant", "keep_ids", "retier_train", "retier_weight_share"):
        assert model["meta"][key] == champion["meta"][key], key
    assert "dev_reading" in model["meta"] and model["meta"]["rounds_fixed"] is True
    assert list(TreeModel(model).features) == model["features"]


def test_record_names_the_model_file():
    record = json.loads((ROOT / "results/gap/final/fit.json").read_text())
    assert record["model_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert record["molecules"] == {"plain": 1308, "regrouped": 902, "tier1_plain": 609, "tier1_regrouped": 220}
    assert abs(record["weight"]["regrouped_share_of_class2_weight"] - 0.2) < 1e-9
    assert json.loads((ROOT / "results/gap/final/check_fold0.json").read_text())["equal"]["trees"] is True


def test_registration_adds_one_variant_and_changes_no_other():
    from rankers.gap_final import register as R
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    before = {k: v for k, v in params["variants"].items() if k != R.VARIANT}
    out = R.registered(json.loads(json.dumps({**params, "variants": before})))
    names = list(out["variants"])
    assert names.index(R.VARIANT) == names.index(R.BASE) + 1
    assert {k: v for k, v in out["variants"].items() if k != R.VARIANT} == before
    assert [n for n in names if n != R.VARIANT] == list(before)
    new, base = out["variants"][R.VARIANT], before[R.BASE]
    assert new["rerank"] == {**base["rerank"], "model": MODEL.name}
    assert {k: v for k, v in new.items() if k not in ("submission", "rerank")} == {k: v for k, v in base.items() if k not in ("submission", "rerank")}
    assert "58064031" in new["submission"] and "0.420" in new["submission"]
    assert R.registered(out) == out  # re-running replaces the variant in place
