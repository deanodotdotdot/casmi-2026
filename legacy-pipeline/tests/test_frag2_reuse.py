"""Fold-table integration: verified 19-column reuse and exact full-computation fallbacks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predict import scorers
from predict.scorers import Context, MoleculeInput, frag2 as F
from rankers import folds as FO, frag2_reuse as FR, score as driver
from tests.test_hygiene import toy_tier2


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ids, table, rows, smiles = toy_tier2(3)
    table = pd.concat([table.assign(condition="class1"), table], ignore_index=True)
    monkeypatch.setattr(driver, "candidate_table", lambda *args, **kwargs: table.copy())
    monkeypatch.setattr(driver, "raw_rows", lambda tier: rows)
    monkeypatch.setattr(driver, "key_smiles", lambda: smiles)
    from rankers import scope, regroup
    monkeypatch.setattr(scope, "key_smiles", lambda *args: smiles)
    monkeypatch.setattr(regroup, "key_smiles", lambda *args: smiles)
    monkeypatch.setattr(driver, "git_commit", lambda: "test")
    monkeypatch.setattr(driver, "log", lambda s: None)
    monkeypatch.setattr(FO, "folds", lambda: {0: ids[:2], 1: ids[2:]})
    path = tmp_path / "fold0.json"
    zero = {"llr": {nm: {o: {"can": 0.0, "cannot": 0.0} for o in ("observed", "not_observed")} for nm in F.LOSSES}}
    path.write_text(json.dumps(zero))
    monkeypatch.setattr(FO, "loss_table", lambda *args: path)

    def score_path(name, tier, retier=False, limit=None, variant=None, fold=None, top=None, tag=None):  # rankers.common.score_path's signature
        return tmp_path / f"scores_{driver.table_name(tier, retier, variant, top, tag)}{'' if fold is None else '_fold' + str(fold)}.parquet"

    monkeypatch.setattr(driver, "score_path", score_path)
    sc = F.Frag2Scorer()
    monkeypatch.setattr(scorers, "load", lambda name: sc)
    return ids, table, rows, smiles, sc, path, score_path


def expected(table, ids, rows, smiles, loss_path):
    sc = F.Frag2Scorer()
    ctx = Context("benchmark", processes=1, log=lambda s: None, extra={F.LOSS_OVERRIDE: str(loss_path)})
    table = table[table["molecule_id"].isin(ids)].sort_values(["condition", "molecule_id", "position"], kind="stable")
    parts = []
    for (_, mid), g in table.groupby(["condition", "molecule_id"], sort=False):
        m = MoleculeInput(mid, rows[mid], g["candidate_key"].tolist(), [smiles[k] for k in g["candidate_key"]])
        parts.append(sc.score([m], ctx)[mid])
    result = table[FR.KEYS].reset_index(drop=True)
    result[list(F.COLUMNS)] = np.vstack(parts).astype(np.float32)
    return result


@pytest.mark.parametrize("top,variant", [(None, None), (300, None), (300, "resample")])
def test_fold_recomputes_only_three_columns(setup, monkeypatch, top, variant):
    ids, table, rows, smiles, sc, loss_path, score_path = setup
    kwargs = dict(top=top, retier=variant is not None, variant=variant, processes=1)
    driver.score_table("frag2", 2, **kwargs)
    reference = expected(table, ids[:2], rows, smiles, loss_path)

    def no_full_score(*args):
        pytest.fail("verified fold groups must not recompute the 19 unchanged columns")

    monkeypatch.setattr(sc, "score", no_full_score)
    # Candidate ordering can change: reuse still aligns each saved value by candidate key.
    table["position"] = 3 - table["position"]
    actual = driver.score_table("frag2", 2, fold=0, **kwargs)
    for d in (actual, reference):
        d.sort_values(FR.KEYS, inplace=True, ignore_index=True)
    pd.testing.assert_frame_equal(actual, reference, check_exact=True)
    doc = json.loads(score_path("frag2", 2, kwargs["retier"], variant=variant, fold=0, top=top).with_suffix(".json").read_text())
    assert doc["frag2_fold_reuse"]["reused_groups"] == 4
    assert doc["frag2_fold_reuse"]["computed_groups"] == 0


@pytest.mark.parametrize("change", ["spectra", "smiles", "swap_smiles", "candidates", "missing_group", "legacy", "version", "file", "missing_file",
                                    "missing_row", "duplicate_row", "missing_column", "bad_manifest", "bad_groups"])
def test_stale_or_incomplete_scores_fall_back_exactly(setup, monkeypatch, change):
    ids, table, rows, smiles, sc, loss_path, score_path = setup
    driver.score_table("frag2", 2, processes=1)
    source = score_path("frag2", 2)
    meta_path = source.with_suffix(".json")
    doc = json.loads(meta_path.read_text())
    if change == "spectra":
        rows[ids[0]].at[0, "ms2_normalized_intensities"] = [0.2, 1.0, 0.1]
    elif change == "smiles":
        smiles["KHEX"] = "CCCCCOC"
    elif change == "swap_smiles":
        smiles["KHEX"], smiles["KETH"] = smiles["KETH"], smiles["KHEX"]
    elif change == "candidates":
        table.drop(table[(table.molecule_id == ids[0]) & (table.candidate_key == "KETH")].index, inplace=True)
    elif change == "missing_group":
        del doc["frag2_reuse"]["groups"]["class1"][ids[0]]
    elif change == "legacy":
        del doc["frag2_reuse"]
    elif change == "version":
        doc["version"] = "0"
    elif change == "file":
        data = pd.read_parquet(source)
        data.loc[0, "frag2_explained"] = -123
        data.to_parquet(source, index=False)
    elif change == "missing_file":
        source.unlink()
    elif change in ("missing_row", "duplicate_row", "missing_column"):
        data = pd.read_parquet(source)
        if change == "missing_row":
            data = data.iloc[1:]
        elif change == "duplicate_row":
            data = pd.concat([data, data.iloc[:1]], ignore_index=True)
        else:
            data = data.drop(columns=["frag2_explained"])
        data.to_parquet(source, index=False)
        doc["frag2_reuse"]["scores_sha256"] = FR.sha256(source)
    elif change == "bad_manifest":
        doc = []
    elif change == "bad_groups":
        doc["frag2_reuse"]["groups"] = []
    meta_path.write_text(json.dumps(doc))
    actual = driver.score_table("frag2", 2, fold=0, processes=1)
    pd.testing.assert_frame_equal(actual, expected(table, ids[:2], rows, smiles, loss_path), check_exact=True)
    rec = json.loads(score_path("frag2", 2, fold=0).with_suffix(".json").read_text())["frag2_fold_reuse"]
    assert rec["computed_groups"] > 0


def test_digest_tracks_inputs_but_not_candidate_order():
    _, table, rows, smiles = toy_tier2(1)
    m = MoleculeInput("m0", rows["m0"], table.candidate_key.tolist(), list(smiles.values()))
    original = FR.input_digest(m)
    m.keys.reverse()
    m.smiles.reverse()
    assert FR.input_digest(m) == original
    m.smiles.reverse()  # same SMILES multiset, but now paired to the wrong keys
    assert FR.input_digest(m) != original
