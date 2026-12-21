"""The benchmark-hygiene fixes (results/benchmark/hygiene/README.md): the per-fold frag2 loss tables (F5) and the alias
hiding of class 3 (F1). The twin mask (F2) is tested in test_benchmark.py, the anchor's masked counts (F6) in
test_predict.py."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from predict.scorers import Context, MoleculeInput
from predict.scorers import frag2 as F
from rankers import folds as FO

H2O = 18.010565
PROTON = 1.007276
HEXANOL, ETHER = "CCCCCCO", "CCCCOCC"  # same formula; the alcohol can lose water, the ether cannot


def spectrum(mass: float, water: bool) -> dict:
    p = mass + PROTON
    mz = [43.05, 57.07] + ([p - H2O] if water else [61.03])
    return {"ms2_mzs": mz, "ms2_normalized_intensities": [0.4, 1.0, 0.8], "precursor_mz": p, "adduct": "[M+H]+"}


@pytest.mark.parametrize("unrelated", [0, 8])
def test_alias_cache_shards_keep_precedence_and_order(tmp_path, monkeypatch, unrelated):
    import pyarrow as pa
    from benchmark import aliases, scorer
    shared, own = tmp_path / "shared.parquet", tmp_path / "parts"
    own.mkdir()
    monkeypatch.setattr(scorer, "KEY_CACHE", shared)
    monkeypatch.setattr(aliases, "OWN_CACHE", own)

    def write(path, smiles, keys):
        pd.DataFrame({"smiles": smiles, "key": keys, "composition": ["C2O1"] * len(keys)}).to_parquet(path, index=False)

    write(shared, ["CCO"] + [f"irrelevant{i}" for i in range(unrelated)], ["SHARED"] + ["UNUSED"] * unrelated)
    write(own / "part-00000.parquet", ["CCCO", "CCO"], ["FIRST", "SHADOWED"])
    write(own / "part-00001.parquet", ["CCCCO", "CCCO"], ["SECOND", "SHADOWED"])
    before = {p: p.read_bytes() for p in [shared, *own.iterdir()]}
    needed = pa.chunked_array([["CCCCO", "CCCO"], ["CCO", "CCN"]], type=pa.large_string())
    got, counts = aliases.key_table(needed, processes=1, write=False, log=lambda m: None)
    assert got.column("smiles").to_pylist() == ["CCO", "CCCO", "CCCCO", "CCN"]
    assert got.column("key").to_pylist() == ["SHARED", "FIRST", "SECOND", scorer.key_and_composition("CCN")[0]]
    assert {k: counts[k] for k in ("smiles", "from_shared_cache", "from_own_cache", "computed")} == {
        "smiles": 4, "from_shared_cache": 1, "from_own_cache": 2, "computed": 1}
    assert all(p.read_bytes() == contents for p, contents in before.items())
    empty, counts = aliases.key_table([], write=False)
    assert len(empty) == 0 and counts["computed"] == 0


def toy_tier2(n: int = 10):
    """n molecules, each an alcohol answer and an ether rival; the first two (fold 0's, below) show the water loss."""
    ids = [f"m{i}" for i in range(n)]
    df = pd.DataFrame([{"condition": "class2", "molecule_id": m, "candidate_key": k, "position": j + 1, "composition": "C6O", "is_answer": j == 0}
                       for m in ids for j, k in enumerate(("KHEX", "KETH"))])
    rows = {m: pd.DataFrame([spectrum(102.104465, i < 2)]) for i, m in enumerate(ids)}
    return ids, df, rows, {"KHEX": HEXANOL, "KETH": ETHER}


def run_losses(monkeypatch, argv, df, rows, smiles):
    from rankers.frag2 import losses as L
    monkeypatch.setattr(L, "candidate_table", lambda tier, columns=None: df)
    monkeypatch.setattr(L, "key_smiles", lambda: smiles)
    monkeypatch.setattr(L, "raw_rows", lambda tier: rows)
    monkeypatch.setattr(L, "git_commit", lambda: "test")
    monkeypatch.setattr(sys, "argv", ["losses.py", *argv])
    L.main()


def test_fold_loss_table_is_fitted_without_the_fold(monkeypatch, tmp_path):
    ids, df, rows, smiles = toy_tier2()
    t2 = SimpleNamespace(n=len(df), y=df["is_answer"].to_numpy(), mol=np.repeat(np.arange(len(ids)), 2), ids=np.array(ids))
    folds = FO.draw_folds(t2)
    assert len(folds) == 5 and sorted(m for f in folds for m in f) == ids
    k = next(i for i, f in enumerate(folds) if "m0" in f)
    test = set(folds[k])
    train = tmp_path / "train.txt"
    train.write_text("\n".join(m for m in ids if m not in test) + "\n")
    run_losses(monkeypatch, ["--tier", "2", "--fit", "--molecules", str(train), "--out", str(tmp_path / "fold.json")], df, rows, smiles)
    run_losses(monkeypatch, ["--tier", "2", "--fit", "--out", str(tmp_path / "full.json")], df, rows, smiles)
    rec = json.loads((tmp_path / "fold_record.json").read_text())
    assert set(rec["molecules_used"]) == set(ids) - test and not set(rec["molecules_used"]) & test
    fold, full = (json.loads((tmp_path / f).read_text())["llr"]["H2O"] for f in ("fold.json", "full.json"))
    assert full["observed"] != fold["observed"]  # the water loss is seen only in the held-out molecules
    assert json.loads((tmp_path / "full_record.json").read_text())["molecules"] == len(ids)
    with pytest.raises(SystemExit):  # a subset never writes the shipped table
        run_losses(monkeypatch, ["--tier", "2", "--fit", "--molecules", str(train)], df, rows, smiles)


def test_frag2_loss_override_changes_only_the_loss_columns(tmp_path):
    table = json.loads((Path(F.__file__).parent / F.LOSS_TABLE).read_text())
    zero = {"llr": {nm: {o: {"can": 0.0, "cannot": 0.0} for o in ("observed", "not_observed")} for nm in table["llr"]}}
    path = tmp_path / "zero.json"
    path.write_text(json.dumps(zero))
    m = MoleculeInput("m0", pd.DataFrame([spectrum(102.104465, True)]), ["KHEX", "KETH"], [HEXANOL, ETHER])
    sc = F.Frag2Scorer()
    base = sc.score([m], Context("benchmark"))["m0"]
    over = sc.score([m], Context("benchmark", extra={F.LOSS_OVERRIDE: str(path)}))["m0"]
    col = {c: i for i, c in enumerate(F.COLUMNS)}
    differ = [c for c in F.COLUMNS if not np.array_equal(base[:, col[c]], over[:, col[c]], equal_nan=True)]
    assert set(differ) <= set(FO.LOSS_COLUMNS) and "frag2_loss_nb" in differ
    assert np.all(over[:, col["frag2_loss_nb"]] == 0.0)
    assert np.array_equal(sc.score([m], Context("benchmark"))["m0"], base, equal_nan=True)  # the default table is untouched


def test_oof_scores_take_each_molecule_from_its_fold(monkeypatch, tmp_path):
    monkeypatch.setattr(FO, "folds", lambda: {0: ["a"], 1: ["b"]})
    paths = {k: tmp_path / f"f{k}.parquet" for k in (0, 1)}
    monkeypatch.setattr(FO, "fold_score_path", lambda tier, k, retier=False, variant=None: paths[k])
    row = lambda m, v: {"condition": "class2", "molecule_id": m, "candidate_key": "K", "frag2_loss_nb": v}  # noqa: E731
    pd.DataFrame([row("a", 1.0)]).to_parquet(paths[0])
    pd.DataFrame([row("b", 2.0)]).to_parquet(paths[1])
    assert FO.oof_scores().set_index("molecule_id")["frag2_loss_nb"].to_dict() == {"a": 1.0, "b": 2.0}
    pd.DataFrame([row("a", 1.0), row("b", 3.0)]).to_parquet(paths[0])  # fold 0's table holds a molecule of fold 1
    with pytest.raises(ValueError):
        FO.oof_scores()


ACAC_KETO, ACAC_ENOL = "CC(=O)CC(=O)C", "CC(O)=CC(=O)C"  # two tautomers: one metric key, two InChIKey blocks in PubChem


def test_aliases_are_found_and_hidden_under_class3(monkeypatch, tmp_path):
    """A pool row keyed by its own block whose SMILES is a tautomer of the answer is an alias; a same-formula isomer is
    not. hidden_candidate_keys hides the aliases with the molecule under class 3 only, and the anchors never propose
    them there (F1)."""
    from benchmark import aliases as AL
    from benchmark import conditions
    from benchmark.scorer import key_and_composition
    key, comp = key_and_composition(ACAC_KETO)
    cands = pd.DataFrame({"molecule_id": ["b1_x"] * 3, "molecule_key": [key, "POOLBLOCKENOL0", "ISOMERKEY0000"],
                          "smiles": [ACAC_KETO, ACAC_ENOL, "C=C(C)C(=O)OC"]})  # methyl methacrylate: same formula, another skeleton
    kc = {s: key_and_composition(s) for s in cands["smiles"]}
    assert kc[ACAC_ENOL] == (key, comp) and kc["C=C(C)C(=O)OC"][1] == comp and kc["C=C(C)C(=O)OC"][0] != key
    al = AL.find_aliases(cands, {"b1_x": key}, {"b1_x": {(key, comp)}}, kc)
    assert al["molecule_key"].tolist() == ["POOLBLOCKENOL0"]
    frozen_dir = tmp_path / "frozen"
    frozen_dir.mkdir()
    (frozen_dir / "alias_keys_t1.json").write_text(json.dumps({"b1_x": ["POOLBLOCKENOL0"]}))
    monkeypatch.setattr(conditions, "FROZEN", frozen_dir)
    monkeypatch.setattr(conditions, "frozen", lambda tier: {"molecules": {"b1_x": {"molecule_key": key, "query_observation_keys": [], "references_kept": {}}}})
    conditions.alias_keys.cache_clear()
    try:
        assert conditions.hidden_candidate_keys(1, "class3") == {key, "POOLBLOCKENOL0"}
        assert conditions.hidden_candidate_keys(1, "class2") == set()
        from predict.methods import Pool, rank
        pool = Pool(pd.DataFrame({"molecule_key": [key, "POOLBLOCKENOL0", "ISOMERKEY0000"], "smiles": cands["smiles"], "exact_mass": [100.0524] * 3}))
        specs = [("[M+H]+", 101.0597, None, None, (np.zeros(0), np.zeros(0)))]
        lists = rank(specs, None, {}, pool, {}, conditions.hidden_candidate_keys(1, "class3"), np.random.default_rng(0), want_cosine=False)
        assert lists["formula_random"] == ["ISOMERKEY0000"]
    finally:
        conditions.alias_keys.cache_clear()


def test_negatives_exclude_the_alias_keys(tmp_path):
    """ranker/negatives.py excludes the benchmark keys and, from the file beside them, their aliases (F1 b)."""
    from ranker.negatives import ALIAS_FILE, negative_exclusions
    ex = tmp_path / "exclude_keys.txt"
    ex.write_text("KEYA\nKEYB\n")
    assert negative_exclusions(ex) == {"KEYA", "KEYB"}
    (tmp_path / ALIAS_FILE).write_text("ALIASA\n")
    assert negative_exclusions(ex) == {"KEYA", "KEYB", "ALIASA"}


def test_metric_key_is_the_scorers_key():
    from benchmark.scorer import key_and_composition
    from predict.merge import metric_key
    si_cation = "CC1=CC(=C(C(=C1)C)[Si+]2C3=C(C4CCC3CC4)C5=C(C6CCC5CC6)C7=C2C8CCC7CC8)C"  # RDKit parses it, InChI cannot take it: no key in either
    for smi in (ACAC_KETO, ACAC_ENOL, "C[C@H](N)C(=O)O", "CC(N)C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "not a smiles", si_cation):
        assert metric_key(smi) == key_and_composition(smi)[0]
    assert metric_key(ACAC_KETO) == metric_key(ACAC_ENOL)


def test_dedup_by_metric_key_and_its_table_mirror():
    """Serving keeps one guess per metric key and none without one (predict.merge.dedup_by_metric_key in
    predict.rerank.Reranker.lists); the table reading (benchmark.merge_rerank.order_key) gives the same first accepted
    rank (F1 c; the unparseable guess left out since 3 November 2026, results/rankers/scope/README.md)."""
    import benchmark.merge_rerank as MR
    from predict.merge import dedup_by_metric_key, metric_key
    from predict.rerank import rerank_order
    smiles = {"K1": ACAC_KETO, "K1ALIAS": ACAC_ENOL, "K2": "C=C(C)C(=O)OC", "BAD": "not a smiles", "ANS": "CCCCCCO"}
    keys = ["K1", "K1ALIAS", "BAD", "K2", "ANS"]  # S4's order
    raw = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    served = dedup_by_metric_key(rerank_order(keys, raw, None, 0.7, "A"), smiles.get, limit=25)
    assert served == ["K1", "K2", "ANS"]
    assert dedup_by_metric_key(keys, smiles.get, limit=2) == ["K1", "K2"]
    t = SimpleNamespace(n=5, group=np.zeros(5, np.int64), position=np.arange(1, 6), y=np.array([False] * 4 + [True]), ids=np.array(["m"]),
                        cond_code=np.full(5, MR.CONDITIONS.index("class2")), metric_key=np.array([metric_key(smiles[k]) for k in keys], object))
    t.group = t.cond_code * 1
    rr = MR.rr_by_condition(t, MR.order_key(t, raw, "A"))["class2"]
    assert rr[0] == 1.0 / (served.index("ANS") + 1) == 1 / 3
    t.metric_key = None  # without the keys the tables read the list as it was
    assert MR.rr_by_condition(t, MR.order_key(t, raw, "A"))["class2"][0] == 0.2
