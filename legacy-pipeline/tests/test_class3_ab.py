"""The class-3 channel's GLACIER columns (A) and ISDB relatives (B) in the serving path (predict/class3/glacier.py,
isdb.py, channel.py; results/rankers/class3_ab/README.md): inert without the keys, one implementation for the tables and
serving, the model's declared features, the ISDB asset's lookup, and the registered variant."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("rdkit")

import predict.class3.channel as CH  # noqa: E402
from predict.class3 import glacier as GL  # noqa: E402
from predict.class3 import isdb as ISDB  # noqa: E402

P = "merge_rerank_combined3_regroup_top300_poolstruct"
C3 = P + "_class3_c3"
AB = P + "_class3_ab"
LIB = {"cholic": "CC(CCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C", "litho": "CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CCC12C",
       "glyco": "CC(CCC(=O)NCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C"}
ANSWER = "CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C"  # deoxycholic acid
ISDB_SMILES = {"HYOCHOLICKEYAA": "CC(CCC(=O)O)C1CCC2C3C(O)C(O)C4CC(O)CCC4(C)C3CCC12C",  # an isomer of cholic acid: one O above the answer
               "OTHERISDBKEYBB": "CC(CCC(=O)O)C1CCC2C3CCC4CC(=O)CCC4(C)C3CC(O)C12C"}
PEAKS = [97.07, 145.10, 255.21, 355.26]
ANALOGUES = {"cholic": (0.8, 0.7, 0.8, 16.0), "glyco": (0.6, 0.5, 0.6, -41.0), "litho": (0.5, 0.4, 0.5, -16.0)}


def mass_of(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles))


def query_rows() -> pd.DataFrame:
    return pd.DataFrame({"ms2_mzs": [np.array(PEAKS)], "ms2_normalized_intensities": [np.array([0.2, 0.5, 1.0, 0.4])],
                         "precursor_mz": [mass_of(ANSWER) + 1.007276], "adduct": ["[M+H]+"]})


def write_asset(d: Path, extra_rows: list | None = None) -> tuple[Path, Path]:
    """A tiny ISDB asset in rankers/class3_ab/asset.py's schema: the two ISDB structures, positive rows matching the
    query's four peaks (shifted rows for the second)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from predict.scorers.analogue import fingerprint
    rows = [("HYOCHOLICKEYAA", 1, "HYOCHOLICIKBLK", mass_of(ISDB_SMILES["HYOCHOLICKEYAA"]) + 1.007276, PEAKS + [390.0], [0.3, 0.6, 1.0, 0.5, 0.2]),
            ("OTHERISDBKEYBB", 1, "OTHERISDBIKBLK", mass_of(ISDB_SMILES["OTHERISDBKEYBB"]) + 1.007276, PEAKS[:3] + [353.25], [0.3, 0.6, 1.0, 0.5])]
    rows += extra_rows or []
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"metric_key": [r[0] for r in rows], "polarity": pa.array([r[1] for r in rows], pa.int8()), "ik14": [r[2] for r in rows],
                             "precursor_mz": [float(r[3]) for r in rows], "mz": pa.array([[float(x) for x in r[4]] for r in rows], pa.list_(pa.float64())),
                             "intensity": pa.array([[float(x) for x in r[5]] for r in rows], pa.list_(pa.float64()))}), d / ISDB.ROWS_FILE)
    keys = sorted(ISDB_SMILES)
    pq.write_table(pa.table({"metric_key": keys, "smiles": [ISDB_SMILES[k] for k in keys],
                             "fp": pa.array([fingerprint(ISDB_SMILES[k]).tobytes() for k in keys], pa.binary(256))}), d / ISDB.KEYS_FILE)
    return d / ISDB.ROWS_FILE, d / ISDB.KEYS_FILE


def toy_model(path: Path, features=CH.ALL_COLUMNS) -> Path:
    """A channel model over `features` whose trees split on ap, gl_cos and isdb_only (those present), with an edit prior."""
    f = list(features)
    trees = [{"feature": [f.index("ap"), 0, 0], "threshold": [0.3, 0.0, 0.0], "default_left": [True, False, False], "left": [1, -1, -1],
              "right": [2, -1, -1], "value": [0.0, -1.5, 1.0]}]
    for c, t, v in (("gl_cos", 0.05, 0.7), ("gl_rank", 1.5, -0.3), ("isdb_only", 0.5, -0.4)):
        if c in f:
            trees.append({"feature": [f.index(c), 0, 0], "threshold": [t, 0.0, 0.0], "default_left": [True, False, False],
                          "left": [1, -1, -1], "right": [2, -1, -1], "value": [0.0, -0.2, v]})
    doc = {"format": "class3-channel-1", "features": f, "trees": {"format": "xgb-json-1", "features": f, "objective": "binary:logistic", "base_margin": 0.0,
                                                                   "trees": trees},
           "edit_prior": {"dehydroxylation": 0.2}, "edit_prior_default": 0.01}
    path.write_text(json.dumps(doc))
    return path


class FakeGlacier:
    """The glacier scorer's interface the channel uses (sims, simulate, timing): deterministic simulations that share
    some of the query's peaks."""

    def __init__(self):
        self.sims, self.timing, self.calls = {}, {"simulations": 0}, 0

    def simulate(self, pairs, log=print):
        self.calls += 1
        for p in dict.fromkeys(pairs):
            if p not in self.sims:
                h = sum(map(ord, p[0]))
                mz = np.array(sorted(PEAKS[: 1 + h % 4] + [60.0 + h % 50, 120.5 + h % 30]))
                self.sims[p] = (mz, np.linspace(1.0, 0.2, len(mz)))
                self.timing["simulations"] += 1


class Embedder:
    def __init__(self, *a, **k):
        pass

    def embed(self, smiles):
        out = np.array([[(sum(map(ord, s)) % 97) / 97.0, (len(s) % 13) / 13.0, 0.5] for s in smiles], np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out, np.ones(len(smiles), bool)


def structures():
    from predict.scorers import analogue as AN
    st = type("S", (), {})()
    st.row = {k: i for i, k in enumerate(LIB)}
    st.fp = np.stack([AN.fingerprint(s) for s in LIB.values()])
    return st


@pytest.fixture
def searcher(tmp_path, monkeypatch):
    """predict.class3.isdb.SEARCHER on the tiny asset."""
    rows, keys = write_asset(tmp_path / "asset")
    s = ISDB.Searcher()
    from predict.scorers.analogue import AnalogueIndex
    s.refs = ISDB.Refs(rows, keys)
    s.index = AnalogueIndex(s.refs, log=lambda *a: None)
    monkeypatch.setattr(ISDB, "SEARCHER", s)
    return s


# ------------------------------------------------------------------------------------------- the model's features

def test_registered_c3_model_reads_the_channel_features_unchanged():
    m = CH.ChannelModel.read("class3/channel_c3.json")
    assert m.features == CH.FEATURES and not m.isdb and not m.glacier
    assert len(CH.FEATURES) == 35 and len(CH.ALL_COLUMNS) == 41
    X = np.arange(6 * 35, dtype=np.float64).reshape(6, 35)
    assert CH.model_matrix(m.features, X) is X


def test_extra_columns_are_the_moved_modules():
    assert CH.ISDB_COLUMNS == (ISDB.FLAG,) and CH.GLACIER_COLUMNS == GL.COLUMNS
    assert CH.ALL_COLUMNS == CH.FEATURES + ("isdb_only",) + GL.COLUMNS
    from rankers.class3_simfeat import features as SF
    assert (GL.ADDUCT, GL.ENERGY, GL.COLUMNS) == (SF.ADDUCT, SF.ENERGY, SF.COLUMNS)
    from rankers import class3_isdbref as IR
    assert (ISDB.K, ISDB.RANK0, ISDB.DEPTH) == (IR.K_ISDB, IR.ISDB_RANK0, IR.ISDB_DEPTH)


def test_feature_lists_are_validated(tmp_path):
    for feats in (CH.FEATURES, CH.FEATURES + ("isdb_only",), CH.FEATURES + GL.COLUMNS, CH.ALL_COLUMNS):
        m = CH.ChannelModel.read(toy_model(tmp_path / "m.json", feats))
        assert m.features == feats and m.isdb == ("isdb_only" in feats) and m.glacier == ("gl_cos" in feats)
    for feats in (CH.FEATURES + ("gl_cos", "isdb_only"), CH.FEATURES[1:], CH.FEATURES + ("gl_cos", "gl_cos")):
        with pytest.raises(ValueError):
            CH.ChannelModel.read(toy_model(tmp_path / "bad.json", feats))
    doc = json.loads(toy_model(tmp_path / "m.json").read_text())
    doc["features"] = list(CH.FEATURES)
    with pytest.raises(ValueError):
        CH.ChannelModel(doc)
    # the block turns on exactly what its model reads
    cfg = {"model": str(toy_model(tmp_path / "m.json")), "slots": [2, 5], "threshold": 0.0}
    with pytest.raises(ValueError):
        CH.Channel(cfg)
    with pytest.raises(ValueError):
        CH.Channel({**cfg, "isdb": True})
    assert CH.Channel({**cfg, "isdb": True, "glacier": True}, log=lambda *_: None).isdb
    with pytest.raises(ValueError):
        CH.Channel({**cfg, "model": str(toy_model(tmp_path / "c.json", CH.FEATURES)), "glacier": True})


# ---------------------------------------------------------------------------------------------------- inertness

def test_without_the_keys_nothing_new_runs(tmp_path, monkeypatch):
    """A FEATURES-only channel never calls the ISDB search or GLACIER, and its features are base_features itself."""
    from predict.merge import MoleculeQuery
    from predict.rerank import MoleculeContext
    from predict.scorers import Context
    from predict.scorers import analogue as AN

    def boom(*a, **k):
        raise AssertionError("called")
    monkeypatch.setattr(ISDB.Searcher, "lists", boom)
    monkeypatch.setattr(GL, "scorer", boom)
    monkeypatch.setattr(CH, "StructureEmbedder", Embedder)
    st = structures()
    monkeypatch.setattr(AN.SCORER, "structures", st)
    monkeypatch.setattr(AN.SCORER, "found", {("toy", "m1"): ANALOGUES})
    ch = CH.Channel({"model": str(toy_model(tmp_path / "m.json", CH.FEATURES)), "slots": [2, 4], "threshold": 0.0, "gate_library": False},
                    log=lambda *_: None)
    assert not ch.isdb and not ch.glacier and "isdb_s" not in ch.timing and "glacier_s" not in ch.timing
    side = type("Side", (), {})()
    side.scorer = type("Sc", (), {"model": None, "device": "cpu"})()
    side.smiles_gen, side.pool_path = {}, None
    side.smiles_of = lambda k: {"p0": "CCO", "p1": "CCCO", "p2": "CCCCO"}.get(k) or LIB.get(k) or side.smiles_gen.get(k)
    q = MoleculeQuery("m1", mass_of(ANSWER), np.array([[1.0, 0.0, 0.0]], np.float32), np.ones(1, np.float32))
    out = ch.lists({"m1": ["p0", "p1", "p2"]}, side, {"m1": MoleculeContext(q, [], 1, 1.0)}, {"m1": None}, frozenset(), {"m1": query_rows()},
                   Context("serve", key="toy"), 0.7, 25)
    assert len(out["m1"]) == 5 and out["m1"][0] == "p0"
    # candidate_features without ISDB relatives is base_features
    cands = CH.make_candidates(ch.generator, ANALOGUES, LIB.get, mass_of(ANSWER))
    X, flag = CH.candidate_features(cands, ANALOGUES, st, query_rows(), 1)
    np.testing.assert_array_equal(X, CH.base_features(cands, ANALOGUES, st, query_rows(), 1))
    assert not flag.any()
    assert CH.make_candidates(ch.generator, ANALOGUES, LIB.get, mass_of(ANSWER), isdb_rels=()) == cands


def test_no_other_variant_sets_the_new_keys():
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())["variants"]
    for name, v in params.items():
        c3 = v.get("rerank", {}).get("class3") or {}
        if name == AB:
            assert c3.get("glacier") is True and c3.get("isdb") is True
        else:
            assert "glacier" not in c3 and "isdb" not in c3


# --------------------------------------------------------------------------- one implementation, tables and serving

def test_tables_and_serving_give_the_same_lists(tmp_path, monkeypatch, searcher):
    """The served lists (Channel.lists with isdb and glacier on) equal the table path's (rankers/class3_ab/tables.py's
    worker, ranker_columns, glacier.columns_of, the model on the table's columns, rankers/class3/common.py's choice and
    predict.merge.channel_list)."""
    import rankers.class3_ab.tables as T
    from predict.class3.generate import Generator
    from predict.merge import MoleculeQuery, channel_list
    from predict.rerank import MoleculeContext
    from predict.scorers import Context
    from predict.scorers import analogue as AN
    from rankers.class3 import common as C
    monkeypatch.setattr(CH, "StructureEmbedder", Embedder)
    st = structures()
    monkeypatch.setattr(AN.SCORER, "structures", st)
    mids = ["m1", "m2"]
    monkeypatch.setattr(AN.SCORER, "found", {("toy", m): ANALOGUES for m in mids})
    fake = FakeGlacier()
    monkeypatch.setattr(GL, "scorer", lambda ctx: fake)
    rows = query_rows()
    q = MoleculeQuery("m", mass_of(ANSWER), np.array([[1.0, 0.0, 0.0]], np.float32), np.ones(1, np.float32))
    contexts = {m: MoleculeContext(q, [], 1, 1.0) for m in mids}
    base = ["CCO", "CCCO", "CCCCO", "OCC(=O)O", "c1ccccc1O"]
    pool_map = {f"p{i}": s for i, s in enumerate(base)}
    side = type("Side", (), {})()
    side.scorer = type("Sc", (), {"model": None, "device": "cpu"})()
    side.smiles_gen, side.pool_path = {}, None
    side.smiles_of = lambda k: pool_map.get(k) or LIB.get(k) or side.smiles_gen.get(k)
    cfg = {"model": str(toy_model(tmp_path / "m.json")), "slots": [2, 4, 6], "threshold": 0.0, "gate_library": False, "isdb": True, "glacier": True}
    ch = CH.Channel(cfg, log=lambda *_: None)
    served = ch.lists({m: list(pool_map) for m in mids}, side, contexts, {m: None for m in mids}, frozenset(), {m: rows for m in mids},
                      Context("serve", key="toy"), 0.7, 25)
    served = {m: [side.smiles_of(k) for k in v] for m, v in served.items()}
    assert ch.timing["glacier_simulations"] > 0 and searcher.timing["molecules"] == 2
    # the table path
    isdb = searcher.lists({"m1": rows}, frozenset(), 1)
    rels = searcher.relatives(isdb["m1"], ANALOGUES.keys())
    assert sorted(r[0] for r in rels) == ["HYOCHOLICKEYAA", "OTHERISDBKEYBB"]
    monkeypatch.setattr(T, "_W", {"gen": Generator(), "structures": st, "smiles": LIB})
    mid, smi, masses, provs, X, flag, lab = T._work(("m1", ANALOGUES, rels, mass_of(ANSWER), rows, 1, ANSWER))
    assert flag.any() and not flag.all()  # some candidates come from the ISDB relatives only
    assert any(lab)  # the answer is generated
    e, ok = Embedder().embed(smi)
    X = CH.ranker_columns(X, e, ok, q)
    gl = GL.columns_of({"m1": (smi, rows)}, fake)["m1"]
    assert np.isfinite(gl[:, 0]).all()
    df = pd.DataFrame(np.hstack([X, flag[:, None], gl]), columns=list(CH.ALL_COLUMNS)).assign(
        molecule_id="m1", smiles=smi, mass=masses, combos=[json.dumps(sorted({CH.combo_label(p[2]) for p in pv})) for pv in provs],
        provenance=[json.dumps(pv) for pv in provs])
    tables = pd.concat([df.assign(molecule_id=m) for m in mids], ignore_index=True)
    cands = C.candidates_of(tables)
    p = ch.model.proba(CH.model_matrix(ch.model.features, tables[list(CH.FEATURES)].to_numpy(), tables["isdb_only"].to_numpy(),
                                       tables[list(GL.COLUMNS)].to_numpy()), cands)
    assert len(set(np.round(p, 6))) >= 3  # the GLACIER and ISDB columns move P
    picked = C.chosen(C.scored_lists(tables, p), cfg, set(), frozenset(), {m: 0.0 for m in mids}, 0.7)
    table_lists = {m: channel_list(base, [c.smiles for c in picked[m]], cfg["slots"], lambda s: s, 25) for m in mids}
    assert served == table_lists
    assert len(served["m1"]) == 8 and served["m1"][0] == "CCO"


def test_forbidden_keys_hide_isdb_rows(searcher):
    rows = query_rows()
    assert "HYOCHOLICKEYAA" in searcher.lists({"m": rows}, frozenset(), 1)["m"]
    for hidden in ({"HYOCHOLICKEYAA"}, {"HYOCHOLICIKBLK"}):  # by metric key or by the record's own InChIKey block
        got = searcher.lists({"m": rows}, frozenset(hidden), 1)["m"]
        assert "HYOCHOLICKEYAA" not in got and "OTHERISDBKEYBB" in got


def test_moved_functions_equal_the_experiments(searcher):
    """predict/class3's copies give the experiments' values (rankers/class3_simfeat/features.py,
    rankers/class3_isdbref/tables.py, hiding.py and search.py)."""
    from predict.scorers.analogue import query_spectra
    from rankers.class3_isdbref import hiding as H
    from rankers.class3_isdbref import search as S
    from rankers.class3_isdbref import tables as IT
    from rankers.class3_simfeat import features as SF
    rows = query_rows()
    spectra = GL.h_spectra(rows)
    sims = [(np.array(PEAKS[:3] + [200.0]), np.array([1.0, 0.5, 0.4, 0.2])), None, (np.array([PEAKS[2], 300.0]), np.array([0.3, 1.0]))]
    np.testing.assert_array_equal(GL.molecule_columns(spectra, sims), SF.molecule_columns(SF.h_spectra(rows), sims))
    assert GL.sim_key("CCO") == SF.sim_key("CCO")
    refs = searcher.refs
    for keys in (frozenset(), frozenset({"HYOCHOLICIKBLK"}), frozenset({"OTHERISDBKEYBB"})):
        np.testing.assert_array_equal(ISDB.hidden_rows(refs, keys), H.class3_hidden_rows(refs.molecule_key, refs.ik14, keys))
    ours = searcher.lists({"m": rows}, frozenset(), 1)["m"]
    theirs = S.isdb_lists(refs, searcher.index, {"m": query_spectra(rows)}, lambda m: np.ones(refs.n, bool), ISDB.DEPTH, threads=1)["m"]
    assert ours == theirs and len(ours) == 2
    measured = {"HYOCHOLICKEYAA": (0.1, 0.1, 0.1, 0.0)}
    for meas in ({}, measured):
        a = ISDB.relatives_of(ours, meas.keys(), 10, refs.key_smiles.get, refs.key_fp)
        b = IT.isdb_relatives(ours, meas.keys(), 10, refs.key_smiles.get)
        assert [r[:6] for r in a] == b
        assert ISDB.analogue_dict(ANALOGUES, a) == IT.analogue_dict(ANALOGUES, b)
        from predict.class3.generate import Relative
        assert [(r.key, r.rank, r.smiles) for r in CH.all_relatives(ANALOGUES, LIB.get, 20, a)] == \
            [(r.key, r.rank, r.smiles) for r in IT.relatives(ANALOGUES, b, LIB.get)]
        assert all(isinstance(r, Relative) for r in ISDB.as_relatives(a))
    from predict.class3.generate import Candidate
    c = [Candidate("C", 1.0, provenance=[(101, "X", ("methylation",), 1)]), Candidate("CC", 1.0, provenance=[(2, "A", ("methylation",), 1)])]
    rels = [("X", "C", 0.5, 0.5, 0.5, 1.0, b"\0" * 256)]
    np.testing.assert_array_equal(ISDB.flag_column(c, rels), IT.flag_column(c, {"X"}))


def test_structures_extension_keeps_the_librarys_fingerprints():
    st = structures()
    fp = np.full(256, 7, np.uint8).tobytes()
    ext = ISDB.structures_for(st, [("cholic", "C", 0, 0, 0, 0, fp), ("NEWKEY", "C", 0, 0, 0, 0, fp)])
    assert ext.row["cholic"] == 0 and ext.row["NEWKEY"] == 3 and "litho" in ext.row
    got = ext.fp[[ext.row["NEWKEY"], ext.row["cholic"]]]
    assert (got[0] == 7).all() and np.array_equal(got[1], st.fp[0])
    assert ISDB.structures_for(st, []) is st


# ---------------------------------------------------------------------------------------------- the ISDB asset

def test_isdb_asset_lookup(tmp_path, monkeypatch):
    """The asset is the local build's when present (the input root's, then this checkout's), else a Kaggle input
    dataset's ($KAGGLE_ROOT/input/**), as predict.scorers.find_input finds every scorer's."""
    import predict.paths as PP
    monkeypatch.delenv("MASS_SPEC_RUN", raising=False)
    monkeypatch.setenv("MASS_SPEC_INPUT_ROOT", str(tmp_path / "inputs"))
    monkeypatch.setattr(ISDB, "ROOT", tmp_path / "checkout")
    monkeypatch.setenv("KAGGLE_ROOT", str(tmp_path / "kaggle"))
    with pytest.raises(FileNotFoundError):
        ISDB.asset(ISDB.ROWS_FILE)
    kag = tmp_path / "kaggle" / "input" / ISDB.SLUG
    write_asset(kag)
    assert ISDB.asset(ISDB.ROWS_FILE) == kag / ISDB.ROWS_FILE
    local = tmp_path / "checkout" / ISDB.ASSET_DIR
    write_asset(local)
    assert ISDB.asset(ISDB.KEYS_FILE) == local / ISDB.KEYS_FILE
    inputs = PP.input_path(ISDB.ASSET_DIR)
    write_asset(inputs)
    assert ISDB.asset(ISDB.ROWS_FILE) == inputs / ISDB.ROWS_FILE
    refs = ISDB.Refs()
    assert refs.n == 2 and refs.key_smiles["HYOCHOLICKEYAA"] == ISDB_SMILES["HYOCHOLICKEYAA"] and refs.fp.shape == (2, 256)
    assert refs.off.tolist() == [0, 5, 9] and refs.adducts == ["[M+H]+", "[M-H]-"]


def test_the_dataset_metadata_when_built():
    d = ROOT / ISDB.ASSET_DIR
    if not (d / "isdbref_manifest.json").exists():
        pytest.skip("the ISDB dataset is not built here (rankers/class3_ab/asset.py)")
    # deploy/notebook.py finds the pipeline dataset as the only manifest.json under /kaggle/input (kernel v18's first run
    # failed on a second one), so a method dataset must never ship a file of that name
    assert not (d / "manifest.json").exists()
    meta = json.loads((d / "dataset-metadata.json").read_text())
    assert meta["id"].endswith("/" + ISDB.SLUG) and meta["title"] == ISDB.SLUG
    man = json.loads((d / "isdbref_manifest.json").read_text())
    assert set(man["files"]) == {ISDB.ROWS_FILE, ISDB.KEYS_FILE}
    for name, f in man["files"].items():
        assert (d / name).stat().st_size == f["bytes"] and len(f["sha256"]) == 64


# ------------------------------------------------------------------------------------------------ the variant

def test_variant_registration():
    """rankers/class3_ab/register.py's variant: exactly the one submitted as kernel v19 (results/kaggle/v19/timing.json)
    but for the submission string, which states its score; it is not registered on main (predict/merge_params.json is
    pinned by champion.json and A+B is not kept). Registering it reproduces the branch's parameters."""
    from rankers.class3_ab import VARIANT
    from rankers.class3_ab.register import AFTER, SUBMITTED, registered, variant
    main = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    assert AB == VARIANT and AFTER == C3 and AB not in main["variants"]
    from predict.methods import METHODS
    assert AB not in METHODS
    params = registered(main)
    names = list(params["variants"])
    assert names.index(AB) == names.index(C3) + 1 and [n for n in names if n != AB] == list(main["variants"])
    assert registered(params) == params  # re-running replaces it
    v, base = params["variants"][AB], params["variants"][P]
    submitted = json.loads(SUBMITTED.read_text())["variant"]
    assert {k: x for k, x in v.items() if k != "submission"} == {k: x for k, x in submitted.items() if k != "submission"}
    assert v == variant()
    s = v["submission"]
    assert s.startswith("NOT A SUBMISSION CANDIDATE") and "58047325" in s and "0.399" in s and submitted["submission"] in s
    assert {k: x for k, x in v["rerank"].items() if k != "class3"} == base["rerank"]
    assert {k: x for k, x in v.items() if k not in ("rerank", "kaggle", "submission")} == {k: x for k, x in base.items() if k not in ("rerank", "kaggle", "submission")}
    cfg = v["rerank"]["class3"]
    assert cfg == {"model": "class3/channel_ab.json", "slots": [2, 5, 10], "threshold": 0.02, "gate_library": False, "relatives": 20,
                   "max_candidates": 300, "pairs": True, "glacier": True, "isdb": True}
    slugs = [d["slug"] for d in v["kaggle"]["datasets"]]
    assert slugs == ["mass-spec-glacier", "mass-spec-analogue", ISDB.SLUG]
    assert v["kaggle"]["datasets"][2]["local"] == ISDB.ASSET_DIR and v["kaggle"]["gpu"] is False
    ch = CH.Channel(cfg, log=lambda *_: None)
    assert ch.isdb and ch.glacier and ch.model.features == CH.ALL_COLUMNS and ch.slots == (2, 5, 10)
    assert ch.model.doc["meta"]["molecules"] <= 699
