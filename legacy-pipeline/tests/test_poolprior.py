"""predict/scorers/poolprior.py and its plumbing (results/rankers/poolprior/README.md): the structure priors by hand, the
within-list rank, z and gap, the evidence table's lookup with a retiered (tier-B) row getting zeros, the refusal of a
list without tiers, the two selection scorers equal to the full scorer's column groups, order invariance, and the tier
reaching a scorer from the score-table driver and from the re-ranker's serving path."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from predict import rerank as R
from predict import scorers as S
from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import poolprior as PP

Q3G = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"  # quercetin 3-O-glucoside
FLUOROBENZENE = "Fc1ccccc1"
ETHANOL = "CCO"
COL = {c: i for i, c in enumerate(PP.STRUCTURE_ONE)}


def test_contract_and_column_groups():
    full, evid, struct = load("poolprior"), load("poolevid"), load("poolstruct")
    assert len(full.columns) == 52 and len(evid.columns) == 30 and len(struct.columns) == 22
    assert full.columns == tuple(f"poolprior_{c}" for c in PP.EVIDENCE + PP.STRUCTURE)
    assert "poolprior_in_library" not in full.columns  # library membership never enters (docs/merges/merge_reranker.md)
    assert [c[len("poolevid_"):] for c in evid.columns] == list(PP.EVIDENCE)
    assert [c[len("poolstruct_"):] for c in struct.columns] == list(PP.STRUCTURE)


def test_structure_features_by_hand():
    q = PP.structure_features(Q3G)
    assert q[COL["sugar"]] == 1 and q[COL["rings"]] == 4 and q[COL["arom_rings"]] == 3 and q[COL["halogen"]] == 0 and q[COL["has_f"]] == 0
    assert q[COL["heavy"]] == 33 and q[COL["stereo"]] == 5 and q[COL["n_atoms"]] == 0 and q[COL["hbd"]] == 8
    assert q[COL["np"]] > 0.5 and 1 < q[COL["sa"]] < 10  # a glycoside is natural-product-like; the SA score is on its 1 to 10 scale
    assert abs(q[COL["rdbe"]] - 12) < 1e-9 and abs(q[COL["o_c"]] - 12 / 21) < 1e-9  # C21H20O12
    f = PP.structure_features(FLUOROBENZENE)
    assert f[COL["has_f"]] == 1 and f[COL["halogen"]] == 1 and f[COL["heavy"]] == 7 and abs(f[COL["rdbe"]] - 4) < 1e-9 and f[COL["sugar"]] == 0
    e = PP.structure_features(ETHANOL)
    assert e[COL["fsp3"]] == 1 and e[COL["rings"]] == 0 and abs(e[COL["rdbe"]]) < 1e-9 and e[COL["has_s"]] == 0 and e[COL["has_p"]] == 0
    assert np.isnan(PP.structure_features("not a smiles")).all() and np.isnan(PP.structure_features("")).all()
    s = PP.structure_features("CS(=O)(=O)c1ccc(P(=O)(O)O)cc1")
    assert s[COL["has_s"]] == 1 and s[COL["has_p"]] == 1


def test_within_list():
    rank, z, gap = PP.within_list(np.array([0.5, np.nan, 0.9, 0.9, 0.1]))
    assert rank.tolist()[:1] == [3.0] and np.isnan(rank[1]) and rank[2] == rank[3] == 1.0 and rank[4] == 4.0
    assert np.allclose(gap[[0, 2, 3, 4]], [-0.4, 0.0, 0.0, -0.8]) and np.isnan(gap[1]) and np.isnan(z[1])
    vals = np.array([0.5, 0.9, 0.9, 0.1])
    assert np.allclose(z[[0, 2, 3, 4]], (vals - vals.mean()) / vals.std())
    rank1, z1, gap1 = PP.within_list(np.array([0.3, np.nan]))  # no rival: nothing to rank against
    assert np.isnan(rank1).all() and np.isnan(z1).all() and np.isnan(gap1).all()
    rank2, z2, gap2 = PP.within_list(np.array([0.3, 0.3]))  # a flat list: z 0, both first, gap 0
    assert rank2.tolist() == [1.0, 1.0] and z2.tolist() == [0.0, 0.0] and gap2.tolist() == [0.0, 0.0]
    assert all(np.isnan(a).all() for a in PP.within_list(np.array([np.nan, np.nan])))


def write_table(path, rows: dict) -> None:
    """rows: key -> {column: value} over EVIDENCE (missing columns 0)."""
    keys = sorted(rows)
    cols = {"molecule_key": pa.array(keys, pa.string())}
    for c in PP.EVIDENCE:
        vals = [rows[k].get(c, 0) for k in keys]
        cols[c] = pa.array([bool(v) for v in vals], pa.bool_()) if c in PP.FLAGS else pa.array([int(v) for v in vals], pa.int32())
    pq.write_table(pa.table(cols), path)


@pytest.fixture
def table(tmp_path, monkeypatch):
    rows = {"KA": {"in_coconut": 1, "in_taxonomy": 1, "lite_biopathway": 2, "taxa_plant": 7, "taxa_src": 3}, "KC": {"in_chebi": 1, "lite_food": 1}}
    write_table(tmp_path / PP.TABLE, rows)
    monkeypatch.setattr(PP, "LOCAL_TABLE", tmp_path / PP.TABLE)
    return rows


def test_retiered_row_gets_zero_evidence(table):
    s = PP.PoolPriorScorer()
    ctx = Context("benchmark", processes=1, log=lambda m: None)
    s.prepare(ctx)
    keys, smiles = ["KA", "KA", "KB", "KC"], [Q3G, Q3G, ETHANOL, FLUOROBENZENE]
    m = MoleculeInput("m", pd.DataFrame(), keys, smiles, tier_b=[0.0, 1.0, 1.0, 0.0])
    out = check_output(s, [m], s.score([m], ctx))["m"]
    ev = out[:, :len(PP.EVIDENCE)]
    e = {c: i for i, c in enumerate(PP.EVIDENCE)}
    assert ev[0, e["in_coconut"]] == 1 and ev[0, e["lite_biopathway"]] == 2 and ev[0, e["taxa_plant"]] == 7 and ev[0, e["taxa_src"]] == 3
    assert (ev[1] == 0).all()  # the same key held as tier B (a retiered answer): no flag, category or lineage
    assert (ev[2] == 0).all()  # a real tier-B row, not in the table: zeros, not NaN
    assert ev[3, e["in_chebi"]] == 1 and ev[3, e["in_coconut"]] == 0
    # a tier-A key the table lacks is NaN; an unknown tier is NaN
    m2 = MoleculeInput("m", pd.DataFrame(), ["KZ", "KA"], [ETHANOL, Q3G], tier_b=[0.0, np.nan])
    ev2 = s.score([m2], ctx)["m"][:, :len(PP.EVIDENCE)]
    assert np.isnan(ev2).all()
    with pytest.raises(ValueError):  # no tiers: the scorer refuses rather than read the pool's own tier
        s.score([MoleculeInput("m", pd.DataFrame(), keys, smiles)], ctx)
    with pytest.raises(ValueError):
        s.score([MoleculeInput("m", pd.DataFrame(), keys, smiles, tier_b=[0.0, 1.0])], ctx)
    assert s.score([MoleculeInput("e", pd.DataFrame(), [], [], tier_b=[])], ctx)["e"].shape == (0, 52)


def test_selections_equal_the_full_scorer_and_order_invariance(table):
    full, evid, struct = PP.PoolPriorScorer(), load("poolevid"), load("poolstruct")
    ctx = Context("benchmark", processes=1, log=lambda m: None)
    keys, smiles, tb = ["KA", "KC", "KB", "KQ"], [Q3G, FLUOROBENZENE, ETHANOL, "not a smiles"], [0.0, 0.0, 1.0, 0.0]
    m = MoleculeInput("m", pd.DataFrame(), keys, smiles, tier_b=tb)
    for sc in (full, evid, struct):
        sc.prepare(ctx)
    f = full.score([m], ctx)["m"]
    e = check_output(evid, [m], evid.score([m], ctx))["m"]
    s = check_output(struct, [m], struct.score([m], ctx))["m"]
    np.testing.assert_array_equal(f[:, :len(PP.EVIDENCE)], e)
    np.testing.assert_array_equal(f[:, len(PP.EVIDENCE):], s)
    st = {c: i for i, c in enumerate(PP.STRUCTURE)}
    assert np.isnan(s[3]).all() and s[0, st["np_rank"]] == 1.0 and s[0, st["np_gap"]] > 0  # the glycoside is the most natural-product-like
    perm = [2, 0, 3, 1]
    m2 = MoleculeInput("m", pd.DataFrame(), [keys[i] for i in perm], [smiles[i] for i in perm], tier_b=[tb[i] for i in perm])
    np.testing.assert_array_equal(full.score([m2], ctx)["m"], f[perm])
    # the structure scorer needs no table and no tier
    struct2 = load("poolstruct")
    m3 = MoleculeInput("m", pd.DataFrame(), keys, smiles)
    np.testing.assert_array_equal(struct2.score([m3], Context("serve", processes=1))["m"], s)


def test_derived_tables_are_the_renamed_columns(table, tmp_path, monkeypatch):
    from rankers.poolprior import derive as D
    full = PP.PoolPriorScorer()
    ctx = Context("benchmark", processes=1, log=lambda m: None)
    full.prepare(ctx)
    keys, smiles = ["KA", "KC", "KB"], [Q3G, FLUOROBENZENE, ETHANOL]
    m = MoleculeInput("m", pd.DataFrame(), keys, smiles, tier_b=[0.0, 0.0, 1.0])
    out = full.score([m], ctx)["m"]
    df = pd.DataFrame({"condition": "class2", "molecule_id": "m", "candidate_key": keys})
    df[list(full.columns)] = out.astype(np.float32)
    build = tmp_path / "build"
    (build / "poolprior").mkdir(parents=True)
    df.to_parquet(build / "poolprior" / "scores_t1_top300.parquet", index=False)
    monkeypatch.setattr(D, "BUILD", build)
    monkeypatch.setattr(D, "git_commit", lambda: "test")
    monkeypatch.setattr(D, "log", lambda s: None)
    rec = D.derive("t1", 300)
    for sel in ("poolevid", "poolstruct"):
        got = pd.read_parquet(build / sel / "scores_t1_top300.parquet")
        sc = load(sel)
        exp = check_output(sc, [m], sc.score([m], ctx))["m"].astype(np.float32)
        np.testing.assert_array_equal(got[list(sc.columns)].to_numpy(np.float32), exp)
        man = json.loads((build / sel / "scores_t1_top300.json").read_text())
        assert man["derived_from"]["md5"] == rec["source_md5"] and man["columns"] == list(sc.columns)


class TierProbe(S.Scorer):
    """Records the tiers each molecule's list came with."""
    name, columns = "probe", ("probe_tier",)

    def __init__(self):
        self.seen = {}

    def score(self, molecules, ctx):
        out = {}
        for m in molecules:
            self.seen[m.molecule_id] = None if m.tier_b is None else np.asarray(m.tier_b, np.float64)
            out[m.molecule_id] = np.asarray(m.tier_b, np.float64).reshape(-1, 1) if m.tier_b is not None else np.zeros((len(m.keys), 1))
        return out


def test_score_table_passes_the_tables_tier(tmp_path, monkeypatch):
    from rankers import score as driver
    from tests.test_hygiene import toy_tier2
    ids, table, rows, smiles = toy_tier2(3)
    table["tier_b"] = [float(j % 2) for j in range(len(table))]  # the answer (position 1) tier A, the rival tier B
    monkeypatch.setattr(driver, "candidate_table", lambda *args, **kwargs: table.copy())
    monkeypatch.setattr(driver, "raw_rows", lambda tier: rows)
    monkeypatch.setattr(driver, "key_smiles", lambda: smiles)
    monkeypatch.setattr(driver, "git_commit", lambda: "test")
    monkeypatch.setattr(driver, "log", lambda s: None)
    monkeypatch.setattr(driver, "score_path", lambda name, tier, retier=False, limit=None, variant=None, fold=None, top=None, tag=None: tmp_path / "scores.parquet")
    probe = TierProbe()
    monkeypatch.setattr(S, "load", lambda name: probe)
    driver.score_table("probe", 2, processes=1)
    for mid in ids:
        exp = table[table["molecule_id"] == mid].sort_values("position")["tier_b"].to_numpy()
        np.testing.assert_array_equal(probe.seen[mid], exp)
    got = pd.read_parquet(tmp_path / "scores.parquet")
    assert got["probe_tier"].tolist() == table.sort_values(["condition", "molecule_id", "position"])["tier_b"].tolist()
    # a fixture table without the column (the old layout): the scorer gets None rather than an error
    table2 = table.drop(columns=["tier_b"])
    monkeypatch.setattr(driver, "candidate_table", lambda *args, **kwargs: table2.copy())
    driver.score_table("probe", 2, processes=1)
    assert all(v is None for v in probe.seen.values())


def test_reranker_passes_the_rows_tier(monkeypatch):
    from predict import merge as M
    from tests.test_merge_method import MASSES, POOL_ROWS, spec
    from tests.test_rerank import PARAMS, counts_with_taxa, rerank_side, DetailScorer, mol
    from tests.test_merge_method import write_pool
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    write_pool(d / "pool.parquet")
    scorer = DetailScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    side = rerank_side(scorer, d / "pool.parquet")
    side.prepare([q])
    probe = TierProbe()
    monkeypatch.setattr(R, "extra_scorers", lambda rcfg: [probe])
    params = json.loads(json.dumps(PARAMS))
    params["variants"]["merge_rerank"]["rerank"]["extra"] = ["probe"]
    feats = R.FEATURES + ("probe_tier",)
    j = len(R.FEATURES)
    model = R.TreeModel({"format": R.MODEL_FORMAT, "features": list(feats), "objective": "binary:logistic", "base_margin": 0.0,
                         "trees": [{"feature": [j, 0, 0], "threshold": [0.5, 0, 0], "default_left": [True, False, False],
                                    "left": [1, -1, -1], "right": [2, -1, -1], "value": [0.0, 0.0, 1.0]}]})
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    rr = R.Reranker(params, counts_with_taxa(), model=model)
    out = rr.lists(side, ctx, {"m": None}, rows_of={"m": pd.DataFrame()}, scorer_context=S.Context("serve", smiles_of=side.smiles_of))["m"]
    keys = R.top_keys(side, "m", None)
    tier = {r[0]: r[3] for r in POOL_ROWS}
    exp = np.array([1.0 if tier[k] == "B" else 0.0 for k in keys])
    np.testing.assert_array_equal(probe.seen["m"], exp)  # the scorer saw each row's tier as the feature matrix holds it
    b = [k for k in keys if tier[k] == "B"]
    assert len(b) >= 1 and out[:len(b)] == M.dedup_by_metric_key(b, side.smiles_of, len(b))  # the stump on the probe's column put the tier-B rows first


def test_registered_variant_is_s1_plus_poolstruct_and_names_the_submission_decision():
    """results/rankers/poolprior/README.md: the winner of the pre-registered rule is registered as a copy of S1's variant
    with poolstruct appended, no dataset of its own; its submission string carried the registration's procedural label
    ("NOT A SUBMISSION CANDIDATE") until the user's decision of 3 November 2026 to submit it once (the README's
    "The submission"), which the string now names."""
    import hashlib
    from pathlib import Path
    from predict import merge as M
    params = M.load_params()
    v = params["variants"]["merge_rerank_combined3_regroup_top300_poolstruct"]
    s1 = params["variants"]["merge_rerank_combined3_regroup_top300"]
    assert v["submission"].startswith("Submitted on the user's decision of 3 November 2026")
    assert "e6096eb05176ecee6cea62aab70e0080" in v["submission"] and "sanity check" in v["submission"]
    assert v["rerank"]["extra"] == ["frag2", "glacier", "analogue", "poolstruct"] and v["rerank"]["top"] == 300 and v["rerank"]["keep"] == 350
    assert v["rerank"]["scorer_extra"] == s1["rerank"]["scorer_extra"] and v["kaggle"] == s1["kaggle"]  # poolstruct reads no table
    assert {k: v[k] for k in ("tiers", "library", "order", "prior_weight", "window_ppm_A")} == {k: s1[k] for k in ("tiers", "library", "order", "prior_weight", "window_ppm_A")}
    model = Path(R.__file__).resolve().parent / v["rerank"]["model"]
    assert model.exists() and hashlib.md5(model.read_bytes()).hexdigest() == "e6096eb05176ecee6cea62aab70e0080"
    doc = json.loads(model.read_text())
    assert doc["meta"]["scorers"] == v["rerank"]["extra"] and doc["meta"]["top"] == 300
    assert tuple(doc["features"]) == R.FEATURES + tuple(c for s in v["rerank"]["extra"] for c in load(s).columns)


def test_records_of_the_skew_and_unchanged_checks():
    """results/rankers/poolprior/README.md: the registered variant's end-to-end lists equal its tables on every condition,
    and S1's lists in the same run equal the pre-push run's on every molecule."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "results" / "rankers"
    skew = json.loads((root / "combined3_regroup_top300_poolstruct" / "skew_t1.json").read_text())
    assert skew["method"] == "merge_rerank_combined3_regroup_top300_poolstruct" and skew["pass"]
    assert set(skew["conditions"]) == {"class1", "class1_k1", "class1_k3", "class1_k10", "class2"}
    assert all(v["molecules_differing"] == 0 and v["end_to_end"] == v["tables"] for v in skew["conditions"].values())
    same = json.loads((root / "poolprior" / "unchanged_s1.json").read_text())
    assert same["all_identical"] and len(same["conditions"]) == 6
    assert all(v["differing"] == 0 and v["molecules"] == 2634 for v in same["conditions"].values())
