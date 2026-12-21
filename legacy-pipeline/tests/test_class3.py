"""The class-3 generator and channel (predict/class3/, results/rankers/class3/README.md)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("rdkit")

from predict.class3.generate import EDITS, TOL_PPM, Candidate, EditTable, Generator, Relative, _reaction, drop_pool_rows, inchikey14  # noqa: E402
from predict.merge import channel_insert, channel_list, metric_key  # noqa: E402

PROBES = [
    "OCC(=O)O", "CC(CCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C", "COc1ccc(C=CC(=O)O)cc1O", "Oc1ccc(cc1)C1CC(=O)c2c(O)cc(O)cc2O1",
    "CN1CCCC1c1cccnc1", "NCCc1ccc(O)c(O)c1", "c1ccc2[nH]ccc2c1", "Cn1ccc2ccccc21", "CC(C)=CCc1c(O)cc(O)cc1", "CC(C)=CCOc1ccccc1",
    "OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "CC1OC(Oc2ccccc2)C(O)C(O)C1O", "OC1COC(Oc2ccccc2)C(O)C1O", "OCC1OC(Oc2ccccc2)C(O)C1O",
    "OC(=O)C1OC(Oc2ccccc2)C(O)C(O)C1O", "OCC1OC(c2ccc(O)cc2)C(O)C(O)C1O", "CSCCC(N)C(=O)O", "CS(=O)CCC(N)C(=O)O", "CC=CCCCO",
    "CC1OC1CCO", "CCOC(=O)C", "CC(=O)Nc1ccccc1", "CC(=O)OCCc1ccccc1", "OS(=O)(=O)Oc1ccccc1", "CCCCCC(=O)OCC(O)CO", "O=C(O)CNC(=O)c1ccccc1",
    "CCOC(=O)c1ccccc1", "OCC(O)COC(=O)c1ccccc1", "CC(=O)CCc1ccccc1", "CCCCCCCC", "OC(=O)c1ccccc1O",
]


@pytest.fixture(scope="module")
def table():
    return EditTable()


@pytest.fixture(scope="module")
def gen(table):
    return Generator(table)


def test_table_is_the_builders_output():
    """predict/class3/edits.json is what rankers/class3/build_edits.py writes (the committed table is reproducible)."""
    from rankers.class3.build_edits import build
    assert json.loads(EDITS.read_text()) == json.loads(json.dumps(build()))


def test_every_site_changes_the_formula_by_its_edit(table):
    """Every sanitisable product of every site changes the probe's exact mass by exactly the edit's mass (no silent
    drops by the generator's mass check), and every "add" site applies to some probe."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    unused = []
    for e in table.edits:
        for site, smarts in e.sites:
            n = 0
            for smi in PROBES:
                mol = Chem.MolFromSmiles(smi)
                for prods in _reaction(smarts).RunReactants((mol,), 1000):
                    q = prods[0]
                    try:
                        Chem.SanitizeMol(q)
                    except Exception:  # noqa: BLE001
                        continue
                    n += 1
                    assert abs(Descriptors.ExactMolWt(q) - Descriptors.ExactMolWt(mol) - e.mass) < 1e-4, (e.name, site, smi, Chem.MolToSmiles(q))
            if n == 0 and e.direction == "add":
                unused.append((e.name, site))
    assert not unused, unused


def test_add_and_remove_round_trip(table, gen):
    """Every "add" edit that applies to a probe is undone by its family's "remove" edit on one of its products."""
    from rdkit import Chem
    reverse = {e.family: i for i, e in enumerate(table.edits) if e.direction == "remove"}
    failed = []
    for i, e in enumerate(table.edits):
        if e.direction != "add":
            continue
        tried = False
        for smi in PROBES:
            canon = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
            prods = gen.apply(canon, i)
            if not prods:
                continue
            tried = True
            if any(canon in gen.apply(q, reverse[e.family]) for q in prods):
                break
        else:
            failed.append(e.name) if tried else None
    assert not failed, failed


def test_pairs_never_cancel(table):
    for i, j in table.pairs:
        a, b = table.edits[i], table.edits[j]
        assert not (a.family == b.family and a.direction != b.direction)
    assert np.all(np.abs(table.combo_mass) >= 0.5)


def _bile_relatives():
    return [Relative("cholic", "CC(CCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C", 1, 0.9, 0.8),
            Relative("lithocholic", "CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CCC12C", 2, 0.7, 0.6),
            Relative("glycine", "NCC(=O)O", 3, 0.1, 0.1)]


def test_generator_reaches_known_edits(gen):
    """Glycocholic acid from cholic acid (a glycine amide), deoxycholic acid from cholic acid (a dehydroxylation)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    for answer, edit in (("CC(CCC(=O)NCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C", "glycine amide"),
                         ("CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C", "dehydroxylation")):
        m = Descriptors.ExactMolWt(Chem.MolFromSmiles(answer))
        cands = gen.generate(m, _bile_relatives())
        hit = [c for c in cands if c.key == metric_key(answer)]
        assert hit and any(edit in p[2] for p in hit[0].provenance)


def test_generator_is_deterministic_and_composition_consistent(gen):
    """The same candidates, provenances and order whatever the relatives' order or the cache's state; every candidate's
    exact mass within TOL_PPM of the query's mass (the heavy-atom composition the precursor allows)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles("CC(CCC(=O)O)C1CCC2C3C(=O)CC4CC(O)CCC4(C)C3CC(O)C12C")) + 0.0006
    a = gen.generate(mass, _bile_relatives())
    rels = _bile_relatives()
    random.Random(0).shuffle(rels)
    b = Generator(gen.table).generate(mass, rels)
    assert [c.smiles for c in a] == [c.smiles for c in b] and len(a) > 5
    assert [sorted(c.provenance) for c in a] == [sorted(c.provenance) for c in b]
    for c in a:
        m = Descriptors.ExactMolWt(Chem.MolFromSmiles(c.smiles))
        assert abs(m - mass) / mass * 1e6 <= TOL_PPM
        assert abs(m - c.mass) < 1e-4
    assert len({c.key for c in a}) == len(a)


def test_dedupe_by_metric_key(gen):
    """Two tautomers are one candidate (the first in SMILES order keeps its SMILES; the provenances merge)."""
    enol, keto = "CC(=O)C=C(C)O", "CC(=O)CC(C)=O"
    assert metric_key(enol) == metric_key(keto)
    cands = gen.keyed([Candidate(s, 100.0, provenance=[(i + 1, f"r{i}", ("x",), 1)]) for i, s in enumerate(sorted([enol, keto]))])
    assert len(cands) == 1 and cands[0].smiles == sorted([enol, keto])[0] and len(cands[0].provenance) == 2


def test_pool_rows_dropped_unless_forbidden(gen):
    c1 = Candidate("CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C", 0.0)
    c2 = Candidate("CC(CCC(=O)NCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C", 0.0)
    cands = gen.keyed([c1, c2])
    k1 = cands[0].key
    kept, n = drop_pool_rows(cands, {k1})
    assert n == 1 and [c.key for c in kept] == [cands[1].key]
    kept, n = drop_pool_rows(cands, {k1}, forbidden={k1})  # the benchmark's class 3 hides the answer from the pool
    assert n == 0
    kept, n = drop_pool_rows(cands, {inchikey14(cands[1].smiles)})
    assert n == 1


def test_select_rule():
    from predict.class3.channel import select
    a = Candidate("CC(=O)CC(C)=O", 0.0)
    b = Candidate("CC(=O)C=C(C)O", 0.0)  # a's tautomer: one metric key
    c = Candidate("OCC(=O)O", 0.0)
    d = Candidate("CCO", 0.0)
    scored = [(a, 0.9), (b, 0.8), (c, 0.5), (d, 0.05)]
    assert [x.smiles for x in select(scored, 0.1, 3)] == [a.smiles, c.smiles]
    assert [x.smiles for x in select(scored, 0.1, 1)] == [a.smiles]
    assert [x.smiles for x in select(scored, 0.01, 3, pool_keys={metric_key(c.smiles)})] == [a.smiles, d.smiles]
    assert [x.smiles for x in select(scored, 0.01, 3, pool_keys={metric_key(c.smiles)}, forbidden={metric_key(c.smiles)})] == [a.smiles, c.smiles, d.smiles]


def test_channel_insert_and_list():
    base = [f"k{i}" for i in range(1, 27)]
    assert channel_insert(base, ["x", "y"], (2, 5))[:6] == ["k1", "x", "k2", "k3", "y", "k4"]
    assert len(channel_insert(base, ["x", "y"], (2, 5))) == 25 and channel_insert(base, ["x"], (2,))[-1] == "k24"
    assert channel_insert(["k1"], ["x", "y"], (2, 5), limit=None) == ["k1", "x", "y"]
    assert channel_insert(base, [], (2, 5)) == base[:25]
    smiles = ["CCO", "CCN", "CC(=O)CC(C)=O", "CCC"]
    out = channel_list(smiles, ["CC(=O)C=C(C)O", "c1ccccc1"], (2, 3), lambda s: s, limit=25)
    assert out == ["CCO", "CC(=O)C=C(C)O", "c1ccccc1", "CCN", "CCC"]  # the base's later tautomer of a channel candidate leaves
    assert channel_list(smiles, [], (2, 3), lambda s: s, limit=3) == smiles[:3]


# ------------------------------------------------------------------------------------------- the channel on both paths

def _toy_model(path):
    """A channel model JSON whose one tree splits on `ap` (P differs between candidates), with an edit prior."""
    from predict.class3.channel import FEATURES
    tree = {"feature": [FEATURES.index("ap"), 0, 0], "threshold": [0.3, 0.0, 0.0], "default_left": [True, False, False], "left": [1, -1, -1],
            "right": [2, -1, -1], "value": [0.0, -1.5, 1.0]}
    doc = {"format": "class3-channel-1", "trees": {"format": "xgb-json-1", "features": list(FEATURES), "objective": "binary:logistic",
                                                    "base_margin": 0.0, "trees": [tree]},
           "edit_prior": {"dehydroxylation": 0.2}, "edit_prior_default": 0.01}
    path.write_text(json.dumps(doc))
    return path


class _Embedder:
    """A deterministic stand-in for the ranker's structure encoder (both paths use it)."""

    def __init__(self, *a, **k):
        pass

    def embed(self, smiles):
        out = np.array([[(hash(s) % 97) / 97.0, (len(s) % 13) / 13.0, 0.5] for s in smiles], np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out, np.ones(len(smiles), bool)


def test_channel_on_both_paths(tmp_path, monkeypatch):
    """The served lists (predict.rerank.Reranker's Channel.lists, keys) equal the table readings' lists
    (rankers/class3/common.py: the table's rows, scored_lists, chosen, predict.merge.channel_list on SMILES)."""
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    import predict.class3.channel as CH
    from predict.class3.channel import Channel, base_features, make_candidates, ranker_columns
    from predict.merge import Hit, MoleculeQuery, channel_list
    from predict.rerank import MoleculeContext
    from predict.scorers import Context
    from predict.scorers import analogue as AN
    from rankers.class3 import common as C
    monkeypatch.setattr(CH, "StructureEmbedder", _Embedder)
    lib = {"cholic": "CC(CCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C", "litho": "CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CCC12C",
           "glyco": "CC(CCC(=O)NCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C"}
    st = type("S", (), {})()
    st.row = {k: i for i, k in enumerate(lib)}
    st.fp = np.stack([AN.fingerprint(s) for s in lib.values()])
    monkeypatch.setattr(AN.SCORER, "structures", st)
    answer = "CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C"  # deoxycholic acid
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(answer))
    rows = pd.DataFrame({"ms2_mzs": [np.array([97.07, 145.10, 255.21, 355.26])], "ms2_normalized_intensities": [np.array([0.2, 0.5, 1.0, 0.4])],
                         "precursor_mz": [mass + 1.007276], "adduct": ["[M+H]+"]})
    analogues = {"cholic": (0.8, 0.7, 0.8, 16.0), "glyco": (0.6, 0.5, 0.6, -41.0), "litho": (0.5, 0.4, 0.5, -16.0)}
    ctx = Context("serve", key="toy")
    mids = ["m1", "m2", "m3"]
    monkeypatch.setattr(AN.SCORER, "found", {("toy", m): analogues for m in mids})
    q = MoleculeQuery("m", mass, np.array([[1.0, 0.0, 0.0]], np.float32), np.ones(1, np.float32))
    contexts = {m: MoleculeContext(q, [], 1, 1.0) for m in mids}
    hits_of = {"m1": None, "m2": {"glyco": Hit(0.9, 0.9, 1, 1)}, "m3": None}  # m2: a promoted library hit, so left alone
    base_smiles = ["CCO", "CCCO", "CCCCO", "OCC(=O)O", "c1ccccc1O"]
    side = type("Side", (), {})()
    side.scorer = type("Sc", (), {"model": None, "device": "cpu"})()
    side.smiles_gen, side.pool_path = {}, None
    pool_map = {f"p{i}": s for i, s in enumerate(base_smiles)}
    side.smiles_of = lambda k: pool_map.get(k) or lib.get(k) or side.smiles_gen.get(k)  # the tier-A pool holds the library's molecules
    model = _toy_model(tmp_path / "model.json")
    cfg = {"model": str(model), "slots": [2, 4], "threshold": 0.0, "gate_library": True}
    forbidden = {"m3": set()}  # unused by these keys
    served = Channel(cfg, log=lambda *_: None).lists({m: list(pool_map) for m in mids}, side, contexts, hits_of, frozenset(), {m: rows for m in mids}, ctx,
                                                      0.7, 25)
    served = {m: [side.smiles_of(k) for k in v] for m, v in served.items()}
    # the table path
    ch = Channel(cfg, log=lambda *_: None)
    cands = make_candidates(ch.generator, analogues, lib.get, mass)
    X = base_features(cands, analogues, st, rows, 1)
    e, ok = _Embedder().embed([c.smiles for c in cands])
    X = ranker_columns(X, e, ok, q)
    df = pd.DataFrame(X, columns=list(CH.FEATURES)).assign(molecule_id="m1", smiles=[c.smiles for c in cands], mass=[c.mass for c in cands],
                                                           combos=[json.dumps(sorted({CH.combo_label(p[2]) for p in c.provenance})) for c in cands],
                                                           provenance=[json.dumps(c.provenance) for c in cands])
    tables = pd.concat([df.assign(molecule_id=m) for m in mids], ignore_index=True)
    p = ch.model.trees.proba(np.column_stack([tables[list(CH.FEATURES)].to_numpy()[:, :CH.COL["edit_prior"]],
                                              C.prior_column(tables, ch.model.prior, ch.model.prior_default),
                                              tables[list(CH.FEATURES)].to_numpy()[:, CH.COL["edit_prior"] + 1:]]))
    picked = C.chosen(C.scored_lists(tables, p), cfg, set(), frozenset(), {"m1": 0.0, "m2": 0.9, "m3": 0.0}, 0.7)
    table_lists = {m: channel_list(base_smiles, [c.smiles for c in picked[m]], cfg["slots"], lambda s: s, 25) for m in mids}
    assert served == table_lists
    assert served["m2"] == base_smiles  # gated
    assert served["m1"][0] == "CCO" and served["m1"][2] == "CCCO" and len(served["m1"]) == 7
    assert served["m1"][1] not in base_smiles and served["m1"][3] not in base_smiles  # the channel's two at slots 2 and 4
    assert any(c.key == metric_key(answer) for c in C.candidates_of(tables[tables.molecule_id == "m1"]) if c.key) or \
        any(metric_key(c.smiles) == metric_key(answer) for c in cands)  # the generator reached the answer


def test_registered_variant_is_marked_not_a_candidate():
    """The adopted channel's variant (results/rankers/class3/README.md, "Registration"): poolstruct's variant plus the
    class3 block, its model in predict/class3/, marked NOT A SUBMISSION CANDIDATE; the channel loads from it."""
    from predict.class3.channel import Channel
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    name = "merge_rerank_combined3_regroup_top300_poolstruct_class3_c3"
    v = params["variants"][name]
    assert v["submission"].startswith("NOT A SUBMISSION CANDIDATE: do not submit")
    base = params["variants"]["merge_rerank_combined3_regroup_top300_poolstruct"]
    assert {k: x for k, x in v["rerank"].items() if k != "class3"} == base["rerank"] and v["kaggle"] == base["kaggle"]
    cfg = v["rerank"]["class3"]
    assert cfg["model"] == "class3/channel_c3.json" and cfg["slots"] == [2, 5, 10] and cfg["threshold"] == 0.02 and cfg["gate_library"] is False
    ch = Channel(cfg, log=lambda *_: None)
    assert ch.slots == (2, 5, 10)


def test_pool_row_counts_only_at_the_candidates_mass():
    """A pool key counts against a candidate only at the candidate's own mass (another protonation state of the same
    InChIKey first block lies at another mass, outside the window the pool proposes from)."""
    from predict.class3.channel import select
    from predict.class3.generate import is_pool_row
    c = Candidate("OCC(=O)O", 76.016044)
    k = metric_key(c.smiles)
    assert is_pool_row(k, c.mass, {k: [76.016044]}) and not is_pool_row(k, c.mass, {k: [77.0233]})
    assert is_pool_row(k, c.mass, {k})  # a plain key set (no masses) counts at any mass
    assert [x.smiles for x in select([(c, 0.5)], 0.1, 1, {k: [77.0233]})] == [c.smiles]
    assert select([(Candidate("OCC(=O)O", 76.016044), 0.5)], 0.1, 1, {k: [76.016044]}) == []
