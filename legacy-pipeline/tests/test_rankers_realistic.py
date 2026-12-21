"""The realistic readings and the held-out final slice (rankers/realistic.py, rankers/final_slice.py,
docs/evaluation/rankers_review.md): the slice reproduces the committed file, the dev mask, the readings on a synthetic rr dict,
the expected-board arithmetic and the log line."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import rankers.final_slice as FS
import rankers.realistic as RL
from rankers.common import BENCH_BUILD, MERGE_BUILD

FINAL_MD5 = "17a8b76f9649527754297aaee448260f"
HAVE_TIER1 = (BENCH_BUILD / "tier1_answers.parquet").exists() and (MERGE_BUILD / "features_t1_AB.parquet").exists()


def test_final_slice_file_is_frozen():
    assert hashlib.md5(FS.OUT.read_bytes()).hexdigest() == FINAL_MD5
    ids = RL.final_slice_ids()
    lines = FS.OUT.read_text().splitlines()
    assert len(ids) == 488 and lines[2] == "# 488 molecules" and lines[3:] == sorted(ids)


@pytest.mark.skipif(not HAVE_TIER1, reason="needs build/benchmark/tier1_answers.parquet and build/merge/features_t1_AB.parquet")
def test_final_slice_reproduces_the_committed_file():
    chosen, counts = FS.select(FS.tier1_frame())
    assert FS.text(chosen) == FS.OUT.read_text()
    assert counts == {("A", "gnps"): (303, 1009), ("A", "np"): (74, 245), ("A", "tb"): (7, 24), ("B", "gnps"): (104, 346)}


def test_final_slice_selection_rule():
    f = pd.DataFrame({"would_be": ["A"] * 10 + ["B"] * 5 + ["3"] * 6, "slice": ["gnps"] * 7 + ["np"] * 3 + ["gnps"] * 5 + ["gnps"] * 6},
                     index=[f"m{i:02d}" for i in range(21)])
    chosen, counts = FS.select(f.iloc[::-1])  # the input's order does not matter
    assert counts == {("A", "gnps"): (2, 7), ("A", "np"): (1, 3), ("B", "gnps"): (2, 5)}  # round(0.3 n); would-be 3 never drawn
    assert chosen == sorted(chosen) and set(chosen) <= set(f.index[:15]) and FS.select(f) == (chosen, counts)
    assert FS.select(f, seed=1)[0] != chosen


def test_dev_mask():
    fs = sorted(RL.final_slice_ids())
    ids = np.array([fs[0], "not_in_tier1", fs[1], "b1_zzzzzzzz"])
    assert RL.dev_mask(ids).tolist() == [False, True, False, True]
    assert RL.final_mask(ids).tolist() == [True, False, True, False]
    assert RL.dev_mask(np.array([], str)).shape == (0,)


def synthetic():
    """Eight molecules: refs >= 1 for m0..m5, would-be A m0..m3, B m4..m7 (m6, m7 without references); m7 in the
    final slice role (masked out by `keep`)."""
    ids = np.array([f"m{i}" for i in range(8)])
    masks = {"would-be A": np.array([1, 1, 1, 1, 0, 0, 0, 0], bool), "would-be B": np.array([0, 0, 0, 0, 1, 1, 1, 1], bool),
             "would-be 3": np.zeros(8, bool), "refs >= 1": np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)}
    rr = {"new": {"class1": np.array([1, 1, 0.5, 0, 1, 1, 0, 1.0]), "class2": np.array([1, 0.5, 0.5, 0, 1, 0.5, 0, 1.0])},
          "old": {"class1": np.array([1, 0.5, 0.5, 0, 0.5, 1, 0, 0.0]), "class2": np.array([0.5, 0.5, 0.5, 0, 0.5, 0, 0, 0.0])}}
    ids_r = np.array(["m4", "m5", "m6", "m7"])
    rrr = {"new": np.array([0.5, 0.5, 0, 1.0]), "old": np.array([0, 0.5, 0, 0.0])}
    keep, keep_r = np.array([1] * 7 + [0], bool), np.array([1, 1, 1, 0], bool)
    return ids, masks, rr, ids_r, rrr, keep, keep_r


def test_realistic_readings_on_a_synthetic_rr():
    ids, masks, rr, ids_r, rrr, keep, keep_r = synthetic()
    r = RL.realistic(rr, ids, masks, keep, rrr, ids_r, keep_r, pairs=[("new", "old")])
    assert r["n"] == {RL.CLASS1: 6, RL.CLASS2A: 4, RL.CLASS2B: 3, RL.REGROUPED: 3}
    assert r["mrr"][RL.CLASS1]["new"]["mrr"] == pytest.approx(4.5 / 6, abs=1e-4)  # m0..m5 class 1
    assert r["mrr"][RL.CLASS2A]["old"]["mrr"] == pytest.approx(1.5 / 4, abs=1e-4)
    assert r["mrr"][RL.CLASS2B]["new"]["mrr"] == pytest.approx(1.5 / 3, abs=1e-4)  # m4..m6; m7 is not kept
    assert r["mrr"][RL.REGROUPED]["new"]["mrr"] == pytest.approx(1 / 3, abs=1e-4)
    lo, hi = r["mrr"][RL.CLASS2A]["new"]["ci95"]
    assert lo <= 0.5 <= hi
    p = r["paired"]["new - old"]
    assert p[RL.CLASS1]["difference"] == pytest.approx(1.0 / 6, abs=1e-4) and p[RL.CLASS1]["n"] == 6
    assert p[RL.CLASS2A]["difference"] == pytest.approx(0.5 / 4, abs=1e-4)
    assert p[RL.CLASS2B]["difference"] == pytest.approx(1.0 / 3, abs=1e-4)
    assert p[RL.REGROUPED]["difference"] == pytest.approx(0.5 / 3, abs=1e-4)
    assert p[RL.CLASS2A]["width"] == pytest.approx(p[RL.CLASS2A]["ci95"][1] - p[RL.CLASS2A]["ci95"][0], abs=1e-4)
    b = r["expected_board"]["new - old"]
    assert set(b) == {"0", "0.1", "0.2", "0.3"}
    for k, v in b.items():
        want = RL.P1 * (1 / 6) + RL.P2A * (0.5 / 4) + float(k) * (0.5 / 3)
        assert v["delta"] == pytest.approx(want, abs=1e-4) and v["ci95"][0] <= v["delta"] <= v["ci95"][1]
    md = "\n".join(RL.markdown(r))
    assert "| new - old |" in md and "p2B 0.3" in md and RL.REGROUPED in md
    alone = RL.realistic(rr, ids, masks, keep)  # no regrouped table, no pairs
    assert RL.REGROUPED not in alone["n"] and alone["paired"] == {} and alone["expected_board"] == {}


def test_expected_board_arithmetic():
    b = RL.expected_board(0.059, 0.0279, 0.1267)  # the plain emulation against S5 (docs/evaluation/rankers_review.md)
    assert b == {"0": 0.019, "0.1": 0.0317, "0.2": 0.0444, "0.3": 0.057}
    assert RL.expected_board(0.1, 0.2, None) == {"0": pytest.approx(0.19 * 0.1 + 0.28 * 0.2), "0.1": None, "0.2": None, "0.3": None}
    assert RL.expected_board(1.0, 0.0, 1.0, p1=0.5, p2a=0.0, p2b=(0.25,)) == {"0.25": 0.75}


def test_joint_bootstrap_is_the_mean_when_constant():
    ids = np.array(["a", "b", "c"])
    boots = RL.joint_bootstrap([(ids, np.array([0.2, 0.2, 0.2])), (ids[:2], np.array([1.0, 1.0]))], n=50)
    assert boots.shape == (50, 2) and np.allclose(boots[:, 0], 0.2) and np.all((boots[:, 1] == 1.0) | np.isnan(boots[:, 1]))


def test_joint_bootstrap_draws_each_molecule_once_across_components():
    """One draw of molecules per resample, shared by every component: two components holding opposite values on the
    same molecules (in any order) cancel in every resample, and so does a board delta built to cancel."""
    ids = np.array([f"m{i:02d}" for i in range(30)])
    v = np.random.default_rng(0).normal(size=30)
    boots = RL.joint_bootstrap([(ids, v), (ids[::-1], -v[::-1]), (ids[:10], v[:10])], n=200)
    assert np.allclose(boots[:, 0] + boots[:, 1], 0.0) and boots[:, 0].std() > 0 and not np.allclose(boots[:, 0], boots[:, 2])
    b = RL.board_reading({RL.CLASS1: (ids, v), RL.CLASS2A: (ids[::-1], -v[::-1] * RL.P1 / RL.P2A)})
    assert b["0"]["delta"] == pytest.approx(0.0, abs=1e-4) and b["0"]["ci95"] == [pytest.approx(0.0, abs=1e-4)] * 2 and b["0.1"] is None


def test_log_final_read(tmp_path):
    """One line per read, naming the committed slice file and its md5, the command and the files written; written only
    when every named file exists."""
    path = tmp_path / "final_reads.log"
    out = [tmp_path / "x.json", tmp_path / "x.md"]
    with pytest.raises(FileNotFoundError):
        RL.log_final_read("rankers/compare.py --final", out, path)  # the outputs do not exist yet
    with pytest.raises(FileNotFoundError):
        RL.log_final_read("rankers/compare.py --final", [], path)
    assert not path.exists()
    for f in out:
        f.write_text("{}")
    line = RL.log_final_read("rankers/compare.py --final   --methods a b", out, path)
    fields = line.split("\t")
    assert len(fields) == 4 and fields[0].endswith("Z") and fields[0][4] == "-" and fields[1]
    assert fields[2] == f"benchmark/frozen/final_slice_t1.txt (md5 {FINAL_MD5}) by rankers/compare.py --final --methods a b"
    assert fields[3] == " ".join(str(f) for f in out)
    RL.log_final_read("second", out[:1], path)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("# ") and lines[1] == line and lines[2].split("\t")[2].endswith(" by second") and len(lines) == 3
    assert RL.rel_path(RL.ROOT / "results" / "rankers" / "x" / "compare.json") == "results/rankers/x/compare.json"
    assert RL.invocation("rankers/compare.py", ["--methods", "a b", "--final"]) == "rankers/compare.py --methods 'a b' --final"
    assert RL.final_path(Path("results/rankers/c/compare")) == Path("results/rankers/c/compare_final")


@pytest.mark.skipif(not HAVE_TIER1, reason="needs build/benchmark/tier1_answers.parquet and build/merge/features_t1_AB.parquet")
def test_compare_reads_the_dev_set_and_logs_the_final_read(tmp_path, monkeypatch):
    """rankers/compare.py end to end on synthetic reciprocal ranks over real tier-1 ids (no model read): every reading
    is over the dev set; --final leaves the dev record byte for byte as a run without it, writes the slice's readings to
    <name>_final.json and .md, and logs one line naming the slice file and the four files, once they exist."""
    import json
    import sys
    from types import SimpleNamespace

    import benchmark.merge_rerank as MR
    import rankers.compare as C
    from rankers.common import answers
    a = answers(1)
    fs = RL.final_slice_ids()
    pick = []
    for in_final in (True, False):
        for wb in ("A", "B", "3"):
            if in_final and wb == "3":
                continue
            ids = [m for m in sorted(a.index) if (m in fs) == in_final and a.loc[m, "would_be"] == wb and (wb == "3" or a.loc[m, "refs"] != "0")]
            pick += ids[:4]
    ids = np.array(sorted(pick))
    ids_r = np.array([m for m in ids if a.loc[m, "would_be"] == "B"])
    rng = np.random.default_rng(1)
    rr = {m: ({c: rng.choice([0, 0.5, 1.0], len(ids)) for c in MR.CONDITIONS}, {"class2": rng.choice([0, 0.5, 1.0], len(ids_r))}) for m in ("x", "y")}
    t1 = SimpleNamespace(ids=ids, slice={m: a.loc[m, "slice"] for m in ids})
    t1r = SimpleNamespace(ids=ids_r)
    monkeypatch.setattr(C, "rr_of", lambda method, keep: (rr[method][0], rr[method][1], t1, t1r))
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(RL, "FINAL_LOG", tmp_path / "final_reads.log")
    monkeypatch.setattr(C, "git_commit", lambda: "c0ffee")
    argv = ["compare.py", "--methods", "x", "y", "--label", "t", "--name", "n"]
    monkeypatch.setattr(sys, "argv", argv)
    C.main()
    out = tmp_path / "t"
    dev_json, dev_md = (out / "n.json").read_text(), (out / "n.md").read_text()
    assert sorted(f.name for f in out.iterdir()) == ["n.json", "n.md"] and not (tmp_path / "final_reads.log").exists()
    monkeypatch.setattr(sys, "argv", argv + ["--final"])
    C.main()
    assert (out / "n.json").read_text() == dev_json and (out / "n.md").read_text() == dev_md  # --final never touches the dev record
    doc, fdoc = json.loads(dev_json), json.loads((out / "n_final.json").read_text())
    assert "final" not in doc and "on the final slice" not in dev_md and "## The final slice" not in dev_md
    dev = ~np.isin(ids, list(fs))
    assert doc["molecules"]["tier1"] == int(dev.sum()) == 12 and doc["molecules"]["regrouped"] == 4
    assert doc["tier1"]["x"]["n"] == 12 and fdoc["final"]["tier1"]["x"]["n"] == 8 and fdoc["final"]["molecules"] == {"tier1": 8, "regrouped": 4}
    a_dev = dev & np.array([a.loc[m, "would_be"] == "A" for m in ids])
    assert doc["realistic"]["n"][RL.CLASS2A] == 4
    assert doc["realistic"]["mrr"][RL.CLASS2A]["y"]["mrr"] == pytest.approx(rr["y"][0]["class2"][a_dev].mean(), abs=1e-4)
    refs = np.array([a.loc[m, "refs"] != "0" for m in ids])
    assert doc["realistic"]["n"][RL.CLASS1] == int((dev & refs).sum()) and fdoc["final"]["realistic"]["n"][RL.CLASS1] == 8
    assert fdoc["set"] == RL.FINAL_NOTE and fdoc["dev_record"] == str(out / "n.json") and fdoc["final_slice"]["md5"] == FINAL_MD5
    assert set(doc["realistic"]["paired"]) == {"y - x"} and set(doc["realistic"]["expected_board"]["y - x"]) == {"0", "0.1", "0.2", "0.3"}
    assert dev_md.index("Headline") < dev_md.index("Secondary")
    fmd = (out / "n_final.md").read_text()
    assert fmd.index("The realistic readings on the final slice") < fmd.index("Secondary")
    log = (tmp_path / "final_reads.log").read_text().splitlines()
    assert len(log) == 2
    _, commit, what, files = log[1].split("\t")
    assert commit  # the log's commit is the repository's (rankers.realistic.git_commit)
    assert what == f"benchmark/frozen/final_slice_t1.txt (md5 {FINAL_MD5}) by rankers/compare.py --methods x y --label t --name n --final"
    assert "None" not in log[1] and files.split(" ") == [str(out / f) for f in ("n.json", "n.md", "n_final.json", "n_final.md")]
    monkeypatch.setattr(sys, "argv", argv[:-1] + ["n_final"])
    with pytest.raises(SystemExit):
        C.main()  # a dev record may not take a final record's name


def test_stack_readings_over_the_dev_set(monkeypatch):
    """rankers/stack.py's readings() on a synthetic table: two of six molecules are in the final slice; every reading
    is over the other four, final=True reads the two, and the page leads with the realistic readings."""
    from types import SimpleNamespace

    import benchmark.merge_rerank as MR
    import rankers.stack as ST
    fs = sorted(RL.final_slice_ids())[:2]
    ids = np.array(sorted(fs + ["d1", "d2", "d3", "d4"]))
    rows = [(c, i, pos) for c in range(len(MR.CONDITIONS)) for i in range(len(ids)) for pos in (1, 2, 3)]
    cond_code = np.array([r[0] for r in rows]); mol = np.array([r[1] for r in rows]); position = np.array([r[2] for r in rows])
    y = position == 2  # the answer is S4's second candidate everywhere
    t1 = SimpleNamespace(ids=ids, mol=mol, cond_code=cond_code, group=cond_code * len(ids) + mol, position=position, y=y, n=len(rows),
                         X=np.zeros((len(rows), len(ST.FEATURES))))
    rrows = np.flatnonzero((cond_code == MR.CONDITIONS.index("class2")) & np.isin(ids[mol], ["d3", "d4", fs[1]]))
    rid = np.array(sorted(["d3", "d4", fs[1]]))
    rmol = np.array([list(rid).index(m) for m in ids[mol[rrows]]])
    t1r = SimpleNamespace(ids=rid, mol=rmol, cond_code=cond_code[rrows], group=cond_code[rrows] * len(rid) + rmol, position=position[rrows],
                          y=y[rrows], n=len(rrows), X=np.zeros((len(rrows), len(ST.FEATURES))))
    up = np.where(y, 1.0, 0.0)  # puts the answer first
    scores = {"stacked": (up, up[rrows]), "base": (-position.astype(float), -position[rrows].astype(float)), "S5 shipped": (np.zeros(len(rows)), np.zeros(len(rrows)))}
    wb = {m: g for m, g in zip(ids, ["A", "B", "A", "B", "3", "A"])}
    masks = {"would-be A": np.array([wb[m] == "A" for m in ids]), "would-be B": np.array([wb[m] == "B" for m in ids]),
             "would-be 3": np.array([wb[m] == "3" for m in ids]), "refs >= 1": np.ones(len(ids), bool)}
    monkeypatch.setattr(RL, "group_masks", lambda _ids: masks)
    groups = {"would-be A": masks["would-be A"], "would-be B": masks["would-be B"], "np slice": np.zeros(len(ids), bool)}
    out = ST.readings(t1, t1r, scores, groups, final=True)
    dev = ~np.isin(ids, fs)
    assert out["tier1"]["stacked"]["n"] == 4 and out["final"]["tier1"]["stacked"]["n"] == 2 and out["molecules_read"]["final_slice_excluded"] == 2
    assert out["tier1"]["stacked"]["conditions"]["class2"]["mrr"] == 1.0 and out["tier1"]["base"]["conditions"]["class2"]["mrr"] == 0.5
    assert out["groups"]["would-be A"]["n"] == int((dev & masks["would-be A"]).sum()) and "np slice" not in out["groups"]
    assert out["regrouped_would_be_B_class2"]["n"] == 2 and out["final"]["regrouped_would_be_B_class2"]["n"] == 1
    r = out["realistic"]
    assert r["n"][RL.CLASS1] == 4 and r["paired"]["stacked - base"][RL.CLASS2A]["difference"] == 0.5
    assert r["expected_board"]["stacked - base"]["0.3"]["delta"] == pytest.approx(0.19 * 0.5 + 0.28 * 0.5 + 0.3 * 0.5, abs=1e-4)
    doc = {"scorers": ["x"], "label": "x", "keep_ids": None, "limit": None, "git_commit": "c", "molecules": {}, "seconds": 1,
           "tier2_out_of_fold": {"base": {"mixes": {"20/40/40": {"mrr": 0.1}}}, "stacked - base": {"20/40/40": {}}}, **out}
    rec = ST.final_record(doc)  # main moves the slice's readings out of the dev record
    assert "final" not in doc and rec["final"]["tier1"]["stacked"]["n"] == 2 and rec["set"] == RL.FINAL_NOTE and rec["label"] == "x"
    md = ST.markdown(doc)
    assert md.index("Headline") < md.index("Tier 2 out of fold") < md.index("Secondary") and "on the final slice" not in md
    assert RL.SECONDARY in md
    fmd = ST.final_markdown(rec)
    assert fmd.index("The realistic readings on the final slice") < fmd.index("Secondary") and rec["dev_record"] in fmd


def test_stack_run_writes_the_final_record_after_the_dev_record(tmp_path, monkeypatch):
    """rankers/stack.py's entry point with a stand-in for main (no training): the final slice's record goes to
    stack_final.json and .md, the dev record keeps no `final`, and the log line comes after every file exists and names
    them; when main fails after the read, the slice's record is still written and logged, naming only itself."""
    import json
    import sys

    import rankers.stack as ST
    monkeypatch.setattr(ST, "RESULTS", tmp_path)
    monkeypatch.setattr(RL, "FINAL_LOG", tmp_path / "final_reads.log")
    monkeypatch.setattr(sys, "argv", ["stack.py", "--scorers", "x", "--final"])
    ids, masks, rr, ids_r, rrr, keep, keep_r = synthetic()
    block = RL.realistic(rr, ids, masks, ~keep, rrr, ids_r, ~keep_r, pairs=[("new", "old")], note=RL.FINAL_NOTE)
    fin = {"molecules": {"tier1": 1, "regrouped": 1}, "realistic": block, "tier1": {}, "tier1_paired": {}, "groups": {}}

    def fake_main(fail=False):
        doc = {"scorers": ["x"], "label": "x", "keep_ids": None, "limit": None, "git_commit": "c", "final": fin}
        ST.FINAL_PENDING.append(ST.final_record(doc))
        assert not (tmp_path / "final_reads.log").exists()  # nothing logged before the run's files exist
        if fail:
            raise SystemExit("export check failed")
        (tmp_path / "x").mkdir(exist_ok=True)
        (tmp_path / "x" / "stack.json").write_text(json.dumps(doc))
        (tmp_path / "x" / "stack.md").write_text("dev")

    monkeypatch.setattr(ST, "main", fake_main)
    ST.run()
    out = tmp_path / "x"
    assert "final" not in json.loads((out / "stack.json").read_text()) and json.loads((out / "stack_final.json").read_text())["final"]["molecules"]["tier1"] == 1
    line = (tmp_path / "final_reads.log").read_text().splitlines()[1].split("\t")
    assert line[2].endswith("by rankers/stack.py --scorers x --final") and line[3].split(" ") == [str(out / f) for f in ("stack.json", "stack.md", "stack_final.json", "stack_final.md")]
    (tmp_path / "final_reads.log").unlink()
    monkeypatch.setattr(ST, "main", lambda: fake_main(fail=True))
    with pytest.raises(SystemExit):
        ST.run()
    line = (tmp_path / "final_reads.log").read_text().splitlines()[1].split("\t")
    assert line[3].split(" ") == [str(out / f) for f in ("stack_final.json", "stack_final.md")] and ST.FINAL_PENDING == []


def test_report_final_record_and_skip_retier(tmp_path, monkeypatch):
    """rankers/report.py with stand-ins for the readings: --final writes report_final.json and .md beside a dev record
    without `final` and logs the read; --skip-retier --final is an error before anything is read."""
    import json
    import sys

    import rankers.report as R
    ids, masks, rr, ids_r, rrr, keep, keep_r = synthetic()
    dev = RL.realistic(rr, ids, masks, keep, rrr, ids_r, keep_r, pairs=[("new", "old")])
    fin = RL.realistic(rr, ids, masks, ~keep, rrr, ids_r, ~keep_r, pairs=[("new", "old")], note=RL.FINAL_NOTE)
    calls = []
    monkeypatch.setattr(R, "SETS", ())
    monkeypatch.setattr(R, "realistic_block", lambda *a: calls.append(a) or (dev, fin if a[-1] else None))
    monkeypatch.setattr(R, "RESULTS", tmp_path)
    monkeypatch.setattr(RL, "FINAL_LOG", tmp_path / "final_reads.log")
    for argv in (["--skip-retier", "--final"], ["--label", "x_final"]):
        monkeypatch.setattr(sys, "argv", ["report.py", "--scorer", "s", "--primary", "p"] + argv)
        with pytest.raises(SystemExit):
            R.main()
    assert calls == [] and not tmp_path.joinpath("s").exists()
    monkeypatch.setattr(sys, "argv", ["report.py", "--scorer", "s", "--primary", "p"])
    R.main()
    assert sorted(f.name for f in (tmp_path / "s").iterdir()) == ["report.json", "report.md"] and not (tmp_path / "final_reads.log").exists()
    monkeypatch.setattr(sys, "argv", ["report.py", "--scorer", "s", "--primary", "p", "--final"])
    R.main()
    out = tmp_path / "s"
    assert "final" not in json.loads((out / "report.json").read_text()) and json.loads((out / "report_final.json").read_text())["final"]["realistic"]["set"] == RL.FINAL_NOTE
    assert "on the final slice" not in (out / "report.md").read_text() and "on the final slice" in (out / "report_final.md").read_text()
    log = (tmp_path / "final_reads.log").read_text().splitlines()
    assert len(log) == 2 and log[1].split("\t")[3].split(" ") == [str(out / f) for f in ("report.json", "report.md", "report_final.json", "report_final.md")]
