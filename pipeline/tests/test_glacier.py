"""The GLACIER simulator (pipeline/glacier/): the model files and the entry points held to the archive's package they
were copied from, the merge and the 256-peak cut, the release checkpoint end to end (when it is installed), the rule
that chooses the structures to simulate, and the shards a run appends and skips."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pipeline.glacier as G
from pipeline.glacier import bulk as B
from pipeline.isomer_rank.score import ANNOTATION_FLAGS

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "legacy-pipeline" / "predict" / "scorers" / "glacier"
HERE = ROOT / "pipeline" / "glacier"
MODEL_FILES = ("_model.py", "_features.py", "_decoder.py", "_graphormer.py", "_dag.py", "_chem.py", "_nn.py",
               "LICENSE-MIST.txt", "LICENSE-ms-pred.txt", "LICENSE-Graphormer.txt")


def test_the_model_files_are_the_archives():
    for name in MODEL_FILES:
        assert (HERE / name).read_bytes() == (ARCHIVE / name).read_bytes(), name


def definitions(path: Path) -> dict[str, str]:
    """Top-level functions, classes and plain assignments of a module, as their syntax trees."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.dump(node.value)
    return out


def test_the_entry_points_are_the_archives():
    mine, init, scorer = definitions(HERE / "__init__.py"), definitions(ARCHIVE / "__init__.py"), definitions(ARCHIVE / "_scorer.py")
    for name in ("Simulation", "load", "merge_rows", "simulate", "ADDUCTS", "INSTRUMENTS"):
        assert mine[name] == init[name], name
    for name in ("strongest", "STORE_TOP"):
        assert mine[name] == scorer[name], name
    assert B.INSTRUMENT == ast.literal_eval(ast.parse(definitions_source(ARCHIVE / "_scorer.py", "INSTRUMENT")).body[0].value)


def definitions_source(path: Path, name: str) -> str:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) == name:
            return ast.unparse(node)
    raise KeyError(name)


def test_merge_rows():
    # bins of 1500 / 149999 Da: 100.001 and 100.005 fall in bin 10001, 100.02 in 10002; 50.0 has no intensity
    mz = np.array([100.001, 100.005, 100.02, 50.0, 60.0])
    it = np.array([0.2, 0.5, 0.1, 0.0, 0.3])
    m, i = G.merge_rows(mz, it, upper_limit=1500, num_bins=150000)
    assert m.tolist() == [60.0, 100.005, 100.02] and i.tolist() == [0.3, 0.5, 0.1]


def test_strongest_keeps_the_strongest_in_mz_order():
    mz = np.arange(300, dtype=np.float64) + 50.0
    it = np.linspace(0.001, 1.0, 300)[::-1].copy()  # the strongest at the lowest m/z
    m, i = G.strongest(mz, it)
    assert len(m) == G.STORE_TOP == 256 and np.all(np.diff(m) > 0)
    assert m[0] == 50.0 and m[-1] == 305.0 and i.min() == np.sort(it)[-256]
    few = G.strongest(mz[:5], it[:5])
    assert few[0].tolist() == mz[:5].tolist() and few[1].tolist() == it[:5].tolist()


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="the GLACIER release checkpoint is not installed (bulk.py install)")
def test_checkpoint_end_to_end():
    assert B.sha256(G.CHECKPOINT) == G.CHECKPOINT_SHA256
    model = G.load(G.CHECKPOINT, threads=2)
    a, b = G.simulate(model, ["OC(=O)c1ccccc1OC(C)=O", "not a smiles"], 20.0)
    assert b is None and a.smiles == "CC(=O)Oc1ccccc1C(=O)O"
    top = a.mz[np.argsort(-a.intensity)[:3]]
    assert np.isclose(top, 121.0284, atol=1e-3).any() and np.isclose(top, 163.0390, atol=1e-3).any()  # C7H5O3+, [M+H-H2O]+
    again = G.simulate(model, ["CC(=O)Oc1ccccc1C(=O)O"], 20.0)[0]
    assert np.array_equal(again.mz, a.mz) and np.array_equal(again.intensity, a.intensity)
    with pytest.raises(ValueError):
        G.simulate(model, ["CCO"], 20.0, adduct="[M-H]-")


def pool_rows(rows: list[dict]) -> pa.Table:
    base = {f: False for f in ANNOTATION_FLAGS} | {"in_library": False, "exact_mass": 300.0}
    full = [base | r for r in rows]
    return pa.table({k: pa.array([r[k] for r in full]) for k in full[0]})


def test_the_structures_are_annotated_without_a_library_spectrum_and_in_the_mass_range():
    lo, hi = B.MASS_RANGE
    t = pool_rows([{"in_coconut": True},  # kept
                   {"hmdb": True, "in_library": True},  # a measured spectrum exists
                   {"in_library": True},  # in the list for its library spectrum alone
                   {},  # no annotation
                   {"in_norman": True, "exact_mass": lo},  # the range's ends are inside
                   {"kegg": True, "exact_mass": hi},
                   {"kegg": True, "exact_mass": lo - 0.01},
                   {"drugbank": True, "exact_mass": hi + 0.01}])
    keep, counts = B.select(t)
    assert keep.to_pylist() == [True, False, False, False, True, True, False, False]
    assert counts == {"rows": 8, "annotated": 6, "in_library": 2, "annotated_and_in_library": 1, "annotated_without_library_spectrum": 5, "selected": 3}
    for flag in ANNOTATION_FLAGS:  # each of the ranking stage's flags annotates on its own
        assert B.select(pool_rows([{flag: True}]))[0].to_pylist() == [True], flag


def test_the_strongest_evidence_counts_each_structure_once():
    t = pool_rows([{"in_coconut": True, "in_taxonomy": True, "hmdb": True}, {"in_taxonomy": True, "kegg": True}, {"in_chebi": True, "in_pubchemlite": True},
                   {"in_pubchemlite": True}, {"in_norman": True, "drugbank": True}])
    e = B.evidence(t)
    assert e == {"in_coconut": 1, "else_organism_link": 1, "else_pathway_or_metabolite_database": 1, "else_pubchemlite_norman_or_drugbank_only": 2}
    assert sum(e.values()) == t.num_rows


def test_shards_are_appended_whole_and_a_rerun_knows_what_they_hold(tmp_path):
    assert B.tag_of("[M+H]+", 35.0) == "MH_35eV" and B.tag_of("[M+Na]+", 20.0) == "MNa_20eV"
    d = tmp_path / "MH_35eV"
    row = lambda k, n, gs="C", err="": (k, "C", gs, "[M+H]+", 35.0, "QTOF", np.arange(n, dtype=np.float64), np.ones(n), 3 * n, err)  # noqa: E731
    first = B.write_shard([row("A", 4), row("B", 2)], d)
    second = B.write_shard([row("C", 0, gs=None), row("D", 0, gs=None, err="ValueError: x")], d)
    assert [first.name, second.name] == ["part-00000.parquet", "part-00001.parquet"] and not list(d.glob("*.tmp"))
    assert B.done_keys(d) == {"A", "B", "C", "D"}
    assert B.shard_summary(d) == {"rows": 4, "simulated": 2, "not_simulated": 2, "raised": 1, "peaks_kept_mean": 3.0, "shards": 2}
    t = pq.read_table(first)
    assert t.column_names == ["molecule_key", "smiles", "glacier_smiles", "adduct", "energy", "instrument", "mz", "intensity", "peaks_merged", "error"]
    assert t["mz"].type == pa.list_(pa.float64()) and t["mz"].to_pylist()[0] == [0.0, 1.0, 2.0, 3.0] and t["peaks_merged"].to_pylist() == [12, 6]


def test_group_rank_orders_within_each_group():
    """isomers.group_rank: the order sorting by group then value, and each element's place in its group from 0."""
    from pipeline.glacier.isomers import group_rank
    groups = np.array([7, 3, 7, 3, 7, 5], np.uint64)
    u = np.array([0.5, 0.9, 0.1, 0.2, 0.3, 0.4])
    o, place = group_rank(groups, u)
    assert groups[o].tolist() == [3, 3, 5, 7, 7, 7] and u[o].tolist() == [0.2, 0.9, 0.4, 0.1, 0.3, 0.5]
    assert place.tolist() == [0, 1, 0, 0, 1, 2]
    top2 = o[place < 2]  # at most two per group, the smallest values
    assert sorted(top2.tolist()) == [1, 2, 3, 4, 5]
