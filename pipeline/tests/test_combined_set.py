"""The combined candidate set (pipeline/results/isomer_rank/combined.md): every number is one of the sets it combines
(the mean of three checkpoints' cosine, the class-share NP prior before the shortlist, the substructure form of the
analogue term, and npflag when the rule kept it), except f, l and an, refitted around its base. And the Kaggle path of
a set that names several checkpoints: the notebook finds each of them and hands the stage their directory, and the
ranker's dataset ships them when asked. Neither is the default; the default's inputs do not change."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from pipeline.isomer_rank import combiner as CB
from pipeline.isomer_rank import scorers as SR
from pipeline.isomer_rank import weights as W

REFIT = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: the set these sets were fitted beside
SHIPPED_DEFAULT = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026 (public board 0.425)

ROOT = Path(__file__).resolve().parents[2]
SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before"
ENSEMBLE, NPSHARE, SUBSTRUCTURE, NPFLAG = ("ranker-mean-of-three-glacier-fragments-analogues", "ranker-glacier-fragments-analogues-npshare-before",
                                           "ranker-glacier-fragments-analogues-substructure", "ranker-glacier-fragments-analogues-npflag")
QUIET = {"log": lambda *a: None}


def load_notebook():
    import importlib.util
    spec = importlib.util.spec_from_file_location("kaggle_notebook", ROOT / "pipeline" / "deploy" / "notebook.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    return nb


@pytest.mark.skipif(SET not in W.COMBINER, reason="the combined set is not written yet")
def test_the_combined_set_holds_the_sets_it_combines():
    s, ens, nps, sub = W.COMBINER[SET], W.COMBINER[ENSEMBLE], W.COMBINER[NPSHARE], W.COMBINER[SUBSTRUCTURE]
    assert W.DEFAULT == SHIPPED_DEFAULT and SET != REFIT
    assert s["extends"] == ens["extends"] == "ranker-mean-of-three" and s["fitted_on"] == ens["fitted_on"]
    for k in ("c", "shortlist", "adduct", "energy_ev", "instrument", "glacier_sha256", "eps", "analogue_eps", "power", "centring"):
        assert s[k] == ens[k] == nps[k] == sub[k]
    assert {k: s[k] for k in ("np_annotated", "np_pubchem_only", "np_before_shortlist")} == {k: nps[k] for k in ("np_annotated", "np_pubchem_only", "np_before_shortlist")}
    assert s["analogue_form"] == sub["analogue_form"]
    if "npflag" in s:
        assert (s["npflag"], s["npflag_before_shortlist"]) == (W.COMBINER[NPFLAG]["npflag"], W.COMBINER[NPFLAG]["npflag_before_shortlist"])
    assert "refitted" in s["provenance"] and all(isinstance(s[k], float) for k in ("f", "l", "an"))
    cfg = CB.configure(SET, ["m0", "m1"], 1 / 3, **QUIET)
    assert {"formula", "cosine", "glacier", "frag", "loss", "ana", "np_annotated", "np_pubchem_only"} <= set(cfg.scorers)
    assert cfg.weights["cosine"] == W.COMBINER["ranker-mean-of-three"]["b"] and cfg.info["np_before_shortlist"] is True
    assert cfg.eps["ana_form"] == sub["analogue_form"] and cfg.ranker["ranker_files"] == ["sim67.pt", "sim50.pt", "final30.pt"]


def test_a_set_of_several_checkpoints_reads_them_from_the_directory_it_is_given(tmp_path):
    from pipeline.isomer_rank import RANKER_DIR
    assert SR.checkpoint_folder(None) == RANKER_DIR
    assert SR.checkpoint_folder(RANKER_DIR / "sim67.pt") == RANKER_DIR  # a checkpoint's file: the shared directory
    assert SR.checkpoint_folder(tmp_path) == tmp_path and SR.checkpoint_folder(str(tmp_path)) == tmp_path
    cfg = CB.configure(ENSEMBLE, ["m0"], 1 / 3, **QUIET)
    missing = CB.needs(cfg, tmp_path, None, None)
    assert any(str(tmp_path / "sim50.pt") in m for m in missing) and any(str(tmp_path / "final30.pt") in m for m in missing)


def test_the_notebook_finds_every_checkpoint_of_a_set_of_several():
    nb = load_notebook()
    w = CB.resolve(ENSEMBLE)
    assert nb.inputs(w) == {"checkpoint": None, "checkpoints": ["sim67.pt", "sim50.pt", "final30.pt"], "glacier": True, "structures": True, "embedding": False,
                            "obtainable": False}
    d = CB.resolve(REFIT)  # the default until 18 November 2026: one checkpoint, as before
    assert nb.inputs(d) == {"checkpoint": W.COMBINER["ranker"]["ranker_file"], "checkpoints": [], "glacier": True, "structures": True, "embedding": False,
                            "obtainable": False}


def test_the_ranker_dataset_ships_the_further_checkpoints_only_when_asked():
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K
    assert K.further_checkpoints(REFIT) == [] and K.further_checkpoints(None) == K.further_checkpoints(SHIPPED_DEFAULT) == ["sim50.pt", "final30B.pt"]
    assert K.further_checkpoints(ENSEMBLE) == ["sim50.pt", "final30.pt"]
    if SET in W.COMBINER:
        assert K.further_checkpoints(SET) == ["sim50.pt", "final30.pt"]
        assert K.notebook_set(SET).get("ranker_files") == ["sim67.pt", "sim50.pt", "final30.pt"]


def test_a_set_with_the_embedding_term_attaches_and_finds_the_embeddings_file(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K
    nb = load_notebook()
    emb = "ranker-glacier-fragments-analogues-embedding"
    assert "embedding" in K.attached(K.notebook_set(emb)) and "embedding" not in K.attached(K.notebook_set(REFIT))
    assert nb.inputs(CB.resolve(emb))["embedding"] is True and nb.inputs(CB.resolve(REFIT))["embedding"] is False
    src = tmp_path / "embedding_library"
    src.mkdir()
    for f in K.EMBEDDING_FILES:
        (src / f).write_bytes(f.encode())
    monkeypatch.setattr(K, "EMBEDDING_DATASET", tmp_path / "out")
    out = K.embedding_dir(src)
    assert sorted(p.name for p in out.iterdir()) == sorted(K.EMBEDDING_FILES) and (out / "keys.npy").read_bytes() == b"keys.npy"
    with pytest.raises(SystemExit):
        K.embedding_dir(tmp_path / "nothing")


def test_the_pair_put_forward_ships_the_same_files():
    """The round-1 set and its sibling without the NP share (combined.md, the pair put forward) attach the same datasets,
    need the same further checkpoints and no embeddings file, and differ in the NP share and the refitted f, l, an only."""
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K
    nb = load_notebook()
    one, two = SET, "ranker-mean-of-three-glacier-fragments-substructure-npflag"
    assert K.attached(K.notebook_set(one)) == K.attached(K.notebook_set(two)) and "embedding" not in K.attached(K.notebook_set(two))
    assert K.further_checkpoints(one) == K.further_checkpoints(two) == ["sim50.pt", "final30.pt"]
    assert nb.inputs(CB.resolve(one)) == nb.inputs(CB.resolve(two))
    a, b = W.COMBINER[one], W.COMBINER[two]
    differ = {k for k in set(a) | set(b) if k != "provenance" and a.get(k) != b.get(k)}
    assert differ == {"np_annotated", "np_pubchem_only", "np_before_shortlist", "f", "l", "an"}


OBTAINABLE = f"{SET}-obtainable"  # the round-1 set and npobt (combined.md, round 5)


@pytest.mark.skipif(OBTAINABLE not in W.COMBINER, reason="the set with npobt is not written")
def test_a_set_with_npobt_attaches_and_finds_its_table_and_nothing_else_changes(tmp_path, monkeypatch):
    """The set with npobt attaches what the round-1 set attaches and npobt's table; the notebook looks for the table for
    that set only; kaggle_upload.obtainable_dir copies the table (never a link) and stops when it is missing."""
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K
    nb = load_notebook()
    assert K.attached(K.notebook_set(OBTAINABLE)) == K.attached(K.notebook_set(SET)) + ["obtainable"]
    for name in (SET, REFIT, "formula-only"):
        assert "obtainable" not in K.attached(K.notebook_set(name)) and nb.inputs(CB.resolve(name))["obtainable"] is False
    assert nb.inputs(CB.resolve(OBTAINABLE)) == {**nb.inputs(CB.resolve(SET)), "obtainable": True}
    assert K.further_checkpoints(OBTAINABLE) == K.further_checkpoints(SET)
    src = tmp_path / "table.parquet"
    src.write_bytes(b"keys")
    monkeypatch.setattr(K, "OBTAINABLE_DATASET", tmp_path / "out")
    out = K.obtainable_dir(src)
    assert sorted(p.name for p in out.iterdir()) == ["coconut_obtainable.parquet", "obtainable_manifest.json"]
    assert (out / "coconut_obtainable.parquet").read_bytes() == b"keys" and not (out / "coconut_obtainable.parquet").is_symlink()
    with pytest.raises(SystemExit):
        K.obtainable_dir(tmp_path / "nothing.parquet")


def fake_kaggle_input(tmp_path, monkeypatch, nb, names):
    """nb.main's world in tmp_path: every file of `names` found under a stand-in /kaggle/input, the code found as a
    directory holding pipeline/run.py, nothing copied to /tmp, and submission.run replaced by a stub that records its
    arguments and writes what the notebook copies out."""
    from pipeline import submission
    found = {}
    for n in names:
        f = tmp_path / "input" / ("ranker" if n.endswith((".pt", ".ckpt")) else n.replace("/", "_")) / n  # one directory per dataset
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        found[n] = f
    monkeypatch.setattr(nb, "find", lambda name: [found[name]] if name in found else [])
    monkeypatch.setattr(nb, "to_tmp", lambda src, name: src)
    monkeypatch.setattr(nb, "install_rdkit", lambda wheels: [])
    monkeypatch.setattr(nb, "WORK", tmp_path / "working")
    monkeypatch.setattr(nb, "OUT", tmp_path / "pipeline_out")
    monkeypatch.setattr(nb, "CODE", tmp_path / "working" / "code")
    (tmp_path / "working").mkdir()
    calls = []

    def run(test, out, **kw):
        calls.append(kw)
        for stage in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
            (Path(out) / stage).mkdir(parents=True, exist_ok=True)
            (Path(out) / stage / "record.json").write_text("{}")
        (Path(out) / "submission.csv").write_text("molecule_id,smiles\n")
        return Path(out) / "submission.csv"
    monkeypatch.setattr(submission, "run", run)
    return calls


@pytest.mark.skipif(OBTAINABLE not in W.COMBINER, reason="the set with npobt is not written")
def test_the_notebook_hands_npobt_s_table_to_the_stage_and_stops_without_it(tmp_path, monkeypatch):
    """For the set with npobt the notebook passes the table it finds as `obtainable`; without the table it stops before
    the pipeline runs; for the round-1 set it passes no `obtainable`, as before."""
    pytest.importorskip("numba")
    pytest.importorskip("scipy")
    base = ["test.parquet", "index.arrow", "peak_mz.npy", "pipeline/run.py", "sim67.pt", "sim50.pt", "final30.pt", "glacier_msg.ckpt", "structures.parquet"]
    nb = load_notebook()
    calls = fake_kaggle_input(tmp_path / "with", monkeypatch, nb, base + ["coconut_obtainable.parquet"])
    monkeypatch.setattr(nb, "WEIGHTS", OBTAINABLE)
    nb.main()
    assert calls[-1]["weights"] == OBTAINABLE and calls[-1]["obtainable"] == tmp_path / "with" / "input" / "coconut_obtainable.parquet" / "coconut_obtainable.parquet"
    nb = load_notebook()
    calls = fake_kaggle_input(tmp_path / "without", monkeypatch, nb, base)
    monkeypatch.setattr(nb, "WEIGHTS", OBTAINABLE)
    with pytest.raises(SystemExit, match="coconut_obtainable.parquet"):
        nb.main()
    assert calls == []
    nb = load_notebook()
    calls = fake_kaggle_input(tmp_path / "round1", monkeypatch, nb, base)
    monkeypatch.setattr(nb, "WEIGHTS", SET)
    nb.main()
    assert calls[-1]["weights"] == SET and "obtainable" not in calls[-1]


@pytest.mark.skipif(OBTAINABLE not in W.COMBINER, reason="the set with npobt is not written")
def test_npobt_s_table_is_passed_from_the_command_line_to_the_stage_and_checked_first(tmp_path, monkeypatch):
    """submission.py and run.py take --obtainable and hand it on (None when not given); run.run passes it to the ranking
    stage only when given; the stage's check of what a set needs names a missing table before any scorer runs."""
    from pipeline import run as RUN
    from pipeline import submission as SUB
    from pipeline.formula import stage as F
    from pipeline.formula_rank import stage as FR
    from pipeline.formula_to_isomer import stage as FI
    from pipeline.isomer_rank import stage as IR
    from pipeline.spectra import stage as SP
    seen = {}
    monkeypatch.setattr(SUB, "run", lambda *a, **kw: seen.setdefault("submission", kw))
    for argv, want in ((["--obtainable", str(tmp_path / "t.parquet")], str(tmp_path / "t.parquet")), ([], None)):
        seen.clear()
        monkeypatch.setattr(sys, "argv", ["submission.py", "--spectra", "s.parquet", "--out", str(tmp_path / "o"), *argv])
        SUB.main()
        assert seen["submission"]["obtainable"] == want
    monkeypatch.setattr(RUN, "run", lambda *a, **kw: seen.setdefault("run", kw))
    monkeypatch.setattr(sys, "argv", ["run.py", "--spectra", "s.parquet", "--out", str(tmp_path / "o"), "--spectra-state", "raw", "--obtainable", "t.parquet"])
    RUN.main()
    assert seen["run"]["obtainable"] == "t.parquet"
    monkeypatch.undo()
    done = {"timing_s": {"total": 0.0}}
    for mod in (SP, F, FR, FI):
        monkeypatch.setattr(mod, "run", lambda *a, **kw: done)
    stage_kw = []
    monkeypatch.setattr(IR, "run", lambda *a, **kw: stage_kw.append(kw) or done)
    RUN.run("s.parquet", tmp_path / "with", spectra_state="raw", obtainable="t.parquet", log=lambda *a: None)
    RUN.run("s.parquet", tmp_path / "without", spectra_state="raw", log=lambda *a: None)
    assert stage_kw[0]["obtainable"] == "t.parquet" and "obtainable" not in stage_kw[1]
    cfg = CB.configure(OBTAINABLE, ["m0"], 1 / 3, **QUIET)
    assert any("npobt's table of keys" in m and "nothing.parquet" in m for m in CB.needs(cfg, None, None, None, obtainable=tmp_path / "nothing.parquet"))
    (tmp_path / "t.parquet").write_bytes(b"x")
    assert not any("npobt" in m for m in CB.needs(cfg, None, None, None, obtainable=tmp_path / "t.parquet"))
    assert not any("npobt" in m for m in CB.needs(CB.configure(SET, ["m0"], 1 / 3, **QUIET), None, None, None, obtainable=tmp_path / "nothing.parquet"))
