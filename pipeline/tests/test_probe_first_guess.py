"""The probes of the board (pipeline/submission.py PROBES; `--probe`). Two keep each molecule's first guess:

  first-only    the first guess, then fillers no test molecule can be: the board's score is the share of first
                guesses that are right;
  tail-shuffle  the first guess, then the other guesses in a seeded random order: (score - first-only's score) /
                TAIL_SHUFFLE_MEAN is the share of molecules with the answer among places 2 to 25.

The window probes write none of a scored submission's guesses:

  window-A-B    the ranked candidates at places A to B in a seeded random order: score / SHUFFLE_MEAN is the share
                of molecules with the answer at those places.

A probe changes only the guesses written, so these tests work on a ranking stage's output written by hand.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import submission
from pipeline.formula_to_isomer import structures as T

ROOT = Path(__file__).resolve().parents[2]
N = submission.MAX_GUESSES


def _ranked(tmp_path: Path) -> tuple[Path, Path, dict]:
    """A ranking stage's output and its spectra file: `full` has 30 ranked candidates, `deep` 110, `short` 3, `one` 1,
    `none` 0, and `clash` has a filler's own structure among its guesses."""
    lists = {
        "deep": [(f"OC{'C' * i}N", f"DEEP{i:010d}") for i in range(110)],
        "full": [(f"C{'C' * i}(=O)O{'C' * (i % 3)}N", f"KEY{i:011d}") for i in range(30)],
        "short": [("CC(=O)O", "QTBSBXVTEAMEQO"), ("COC=O", "TZIHFWKZFHZASV"), ("OCC=O", "WGCNASOHLSPBMP")],
        "one": [("c1ccccc1", "UHOVQNZJYSORNB")],
        "none": [],
        "clash": [("c1ccccc1O", "ISWSIDIOOBJBQZ"), submission.PROBE_FILLERS[0], submission.PROBE_FILLERS[5], ("CC(=O)O", "QTBSBXVTEAMEQO")],
    }
    d = tmp_path / "isomer_rank"
    d.mkdir()
    pq.write_table(pa.table({"molecule_id": list(lists)}), d / "molecules.parquet")
    rows = [(m, r + 1, k, s) for m, v in lists.items() for r, (s, k) in enumerate(v)]
    pq.write_table(pa.table({"molecule_id": [r[0] for r in rows], "rank": [r[1] for r in rows], "key": [r[2] for r in rows],
                             "smiles": [r[3] for r in rows]}), d / "ranked.parquet")
    spectra = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({"molecule_id": list(lists)}), spectra)
    return d, spectra, lists


def test_the_fillers():
    """25 distinct structures with their competition keys, none of them the fallback guess, all far lighter than a
    test molecule (the test's lightest is 157 Da)."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    s, k = [x for x, _ in submission.PROBE_FILLERS], [y for _, y in submission.PROBE_FILLERS]
    assert len(s) == N == len(set(s)) == len(set(k))
    assert submission.FALLBACK not in s and submission.FALLBACK_KEY not in k
    for smi, key in submission.PROBE_FILLERS:
        mol = Chem.MolFromSmiles(smi)
        assert Chem.MolToSmiles(mol) == smi and T.competition_key(smi) == key and ExactMolWt(mol) < 100
    assert abs(submission.TAIL_SHUFFLE_MEAN - np.mean(1 / np.arange(2, N + 1))) < 1e-12


def test_first_only(tmp_path):
    """Every molecule's first guess stays first and the other 24 places hold fillers, so only a right first guess scores."""
    d, spectra, lists = _ranked(tmp_path)
    plain = submission.guesses(d).set_index("molecule_id")
    g = submission.guesses(d, probe="first-only").set_index("molecule_id")
    fill = set(submission.PROBE_FILLERS)
    for m, v in lists.items():
        got = list(zip(g.smiles[m].split(";"), g["keys"][m]))
        first = v[0] if v else (submission.FALLBACK, submission.FALLBACK_KEY)
        assert got[0] == first == (plain.smiles[m].split(";")[0], plain["keys"][m][0])
        assert set(got[1:]) <= fill and len(got) == len(set(got)) == N
    assert g.smiles["full"].split(";")[1:] == [s for s, _ in submission.PROBE_FILLERS[: N - 1]]  # the first 24 fillers in their own order
    submission.check(g.reset_index(), spectra)


def test_tail_shuffle(tmp_path):
    """The first guess stays first; the other guesses keep their keys and move to seeded random places among 2 to 25,
    with fillers making every list 25 long, so an answer there lands on each place equally often."""
    d, spectra, lists = _ranked(tmp_path)
    plain = submission.guesses(d).set_index("molecule_id")
    a, b, c = (submission.guesses(d, probe="tail-shuffle", shuffle_seed=s).set_index("molecule_id") for s in (0, 0, 1))
    assert a.equals(b) and not a.smiles.equals(c.smiles)
    fill = set(submission.PROBE_FILLERS)
    for g in (a, c):
        for m, v in lists.items():
            got = list(zip(g.smiles[m].split(";"), g["keys"][m]))
            own = list(zip(plain.smiles[m].split(";"), plain["keys"][m]))  # the molecule's first 25 guesses, or the fallback
            assert got[0] == own[0] and len(got) == len(set(got)) == N
            assert set(own[1:]) <= set(got[1:]) and set(got[1:]) - set(own[1:]) <= fill
            assert len({k for _, k in got}) == N and len({s for s, _ in got}) == N  # no key and no SMILES twice (`clash`)
        submission.check(g.reset_index(), spectra)
    assert a.smiles["full"].split(";")[1:] != plain.smiles["full"].split(";")[1:]
    assert sorted(a.smiles["full"].split(";")) == sorted(plain.smiles["full"].split(";"))  # a full list takes no filler
    # the estimator: over molecules, one guess of the 24 lands on every place 2..25 equally often
    place = np.array([submission.shuffled(f"m{i}", list(range(N - 1)), 0).index(0) for i in range(20000)]) + 2
    assert np.bincount(place, minlength=N + 1)[2:].min() > 700 and abs((1 / place).mean() - submission.TAIL_SHUFFLE_MEAN) < 0.002


def test_the_windows():
    """Three windows of 25 places that follow the 25 guesses of a scored submission, one after the other, to the last
    place the ranking stage writes."""
    from pipeline.isomer_rank.stage import KEEP

    w = list(submission.PROBE_WINDOWS.values())
    assert w[0][0] == N + 1 and w[-1][1] == KEEP and all(b - a + 1 == N for a, b in w)
    assert all(nxt[0] == prev[1] + 1 for prev, nxt in zip(w, w[1:]))
    assert list(submission.PROBE_WINDOWS) == [f"window-{a}-{b}" for a, b in w] and set(submission.PROBE_WINDOWS) < set(submission.PROBES)
    assert abs(submission.SHUFFLE_MEAN - np.mean(1 / np.arange(1, N + 1))) < 1e-12


@pytest.mark.parametrize("probe", list(submission.PROBE_WINDOWS))
def test_window(tmp_path, probe):
    """A window probe writes exactly the candidates ranked at its places, and fillers where the list is shorter, all 25
    in a seeded random order: none of a scored submission's 25 guesses, and never the fallback guess."""
    d, spectra, lists = _ranked(tmp_path)
    lo, hi = submission.PROBE_WINDOWS[probe]
    a, b, c = (submission.guesses(d, probe=probe, shuffle_seed=s).set_index("molecule_id") for s in (0, 0, 1))
    assert a.equals(b) and not a.smiles.equals(c.smiles)
    fill = list(submission.PROBE_FILLERS)
    for g in (a, c):
        for m, v in lists.items():
            got = list(zip(g.smiles[m].split(";"), g["keys"][m]))
            own = v[lo - 1:hi]  # the candidates at places lo to hi
            assert len(got) == len(set(got)) == N and len({k for _, k in got}) == N and len({s for s, _ in got}) == N
            assert set(got) == set(own) | set(fill[: N - len(own)])
            # none of the scored submission's guesses (`clash` has fillers' structures among them, which no molecule of the test can)
            assert not set(got) & (set(v[:N]) - set(fill)) and submission.FALLBACK not in g.smiles[m].split(";")
        submission.check(g.reset_index(), spectra)
    deep = list(zip(a.smiles["deep"].split(";"), a["keys"]["deep"]))
    want = lists["deep"][lo - 1:hi]
    assert len(want) == N and sorted(deep) == sorted(want) and deep != want  # 25 candidates of its own, reordered
    assert deep == submission.shuffled("deep", want, 0)
    n_full = len(lists["full"][lo - 1:hi])  # 5 of `full`'s 30 candidates are at places 26 to 30
    assert sum(k.startswith("KEY") for k in a["keys"]["full"]) == n_full == (5 if lo == 26 else 0)
    # a window that is not full: its candidates and the fillers are shuffled together, so a candidate lands on any of the 25 places
    for m in ("full", "none"):
        want = submission.shuffled(m, lists[m][lo - 1:hi] + fill[: N - len(lists[m][lo - 1:hi])], 0)
        assert list(zip(a.smiles[m].split(";"), a["keys"][m])) == want
    # the estimator: over molecules, one guess of the 25 lands on every place 1..25 equally often
    place = np.array([submission.shuffled(f"m{i}", list(range(N)), 0).index(0) for i in range(20000)]) + 1
    assert np.bincount(place, minlength=N + 1)[1:].min() > 650 and abs((1 / place).mean() - submission.SHUFFLE_MEAN) < 0.003


def test_the_windows_and_the_scored_guesses_share_nothing(tmp_path):
    """Places 1 to 100 of a molecule, once each: the scored submission's 25 guesses and the three windows' candidates."""
    d, _, lists = _ranked(tmp_path)
    plain = submission.guesses(d).set_index("molecule_id")
    seen = list(plain["keys"]["deep"])
    for probe in submission.PROBE_WINDOWS:
        seen += submission.guesses(d, probe=probe, shuffle_seed=0).set_index("molecule_id")["keys"]["deep"]
    assert len(seen) == len(set(seen)) == 100 and set(seen) == {k for _, k in lists["deep"][:100]}


def test_without_a_probe_nothing_changes(tmp_path):
    """No probe: the guesses as before, and `shuffle_seed` alone is still the old probe over every place."""
    d, _, lists = _ranked(tmp_path)
    g = submission.guesses(d).set_index("molecule_id")
    assert g.smiles["full"].split(";") == [s for s, _ in lists["full"][:N]] and g["keys"]["full"] == [k for _, k in lists["full"][:N]]
    assert g.smiles["short"] == "CC(=O)O;COC=O;OCC=O" and g.smiles["none"] == submission.FALLBACK and g["keys"]["none"] == [submission.FALLBACK_KEY]
    old = submission.guesses(d, shuffle_seed=0).set_index("molecule_id")
    assert sorted(old.smiles["full"].split(";")) == sorted(g.smiles["full"].split(";")) and len(old.smiles["short"].split(";")) == 3
    assert old.smiles["full"].split(";") == submission.shuffled("full", g.smiles["full"].split(";"), 0)


def test_probe_refusals(tmp_path):
    d, _, _ = _ranked(tmp_path)
    for kw in ({"probe": "tail-shuffle"}, {"probe": "first-only", "shuffle_seed": 0}, {"probe": "reverse"},
               {"probe": "window-26-50"}, {"probe": "window-1-25", "shuffle_seed": 0}):
        with pytest.raises(ValueError, match="probe"):
            submission.guesses(d, **kw)
        with pytest.raises(ValueError, match="probe"):  # refused before the pipeline runs
            submission.run("no-such-file.parquet", tmp_path / "out", **kw)
    with pytest.raises(ValueError, match="probe"):  # a window is 25 places wide
        submission.guesses(d, n=10, probe="window-26-50", shuffle_seed=0)
    for probe in ("tail-shuffle", "window-76-100"):
        a = submission.build_arg_parser().parse_args(["--spectra", "x", "--out", "y", "--probe", probe, "--shuffle-seed", "3"])
        assert a.probe == probe and a.shuffle_seed == 3


def _kaggle_upload(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("probe, seed", [
    ("first-only", None), ("tail-shuffle", 0), ("window-26-50", 0), ("window-76-100", 7),
    ("bottom-40-spectral", None), ("heavy-half", None),
])
def test_kaggle_upload_probe_and_ranker_variant(tmp_path, monkeypatch, probe, seed):
    """`notebook --probe` sets the notebook's PROBE line; `--ranker-variant` attaches another variant's ranker dataset
    while the code dataset and the notebook keep the names of `--variant`."""
    K = _kaggle_upload(f"ku_probe_{probe.replace('-', '_')}")
    assert K.PROBES == submission.PROBES
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(K, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    argv = ["kaggle_upload.py", "notebook", "--variant", "probe-x", "--ranker-variant", "wave-d-s4", "--weights", "ranker-glacier", "--probe", probe]
    monkeypatch.setattr(sys, "argv", argv + ([] if seed is None else ["--shuffle-seed", str(seed)]))
    K.main()
    meta = json.loads((tmp_path / "nb" / "kernel-metadata.json").read_text())
    assert meta["id"] == "alice/mass-spec-pipeline-submit-probe-x"
    assert "alice/mass-spec-ranker-wave-d-s4" in meta["dataset_sources"] and "alice/mass-spec-pipeline-code-probe-x" in meta["dataset_sources"]
    assert not any(s.endswith("mass-spec-ranker-probe-x") for s in meta["dataset_sources"])
    ns: dict = {}
    exec(compile(json.loads((tmp_path / "nb" / "notebook.ipynb").read_text())["cells"][0]["source"], "probe_nb.py", "exec"), ns)
    assert ns["PROBE"] == probe and ns["SHUFFLE_SEED"] == seed and ns["WEIGHTS"] == "ranker-glacier"


def test_kaggle_upload_probe_refusals(tmp_path, monkeypatch):
    """Each refusal comes with its own message and before anything reaches Kaggle. The stubs fail the test if a
    refusal ever stops working: without them the run would go on to push a notebook."""
    K = _kaggle_upload("ku_probe_refusals")
    plain = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text()
    assert K.notebook_source(None) == plain and "\nPROBE = None  #" in plain  # no probe: the notebook as written

    def reached_kaggle(*a, **k):
        raise AssertionError(f"a refused run went on to Kaggle: {a}")

    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb")
    monkeypatch.setattr(K, "kaggle_user", reached_kaggle)
    monkeypatch.setattr(K, "sh", reached_kaggle)
    own = ["notebook", "--variant", "probe-x"]
    cases = [
        ([*own, "--probe", "tail-shuffle"], "needs --shuffle-seed"),
        ([*own, "--probe", "window-51-75"], "needs --shuffle-seed"),
        ([*own, "--probe", "first-only", "--shuffle-seed", "1"], "takes no --shuffle-seed"),
        ([*own, "--probe", "bottom-40-spectral", "--shuffle-seed", "0"], "takes no --shuffle-seed"),
        ([*own, "--probe", "heavy-half", "--shuffle-seed", "0"], "takes no --shuffle-seed"),
        ([*own, "--probe", "window-1-25", "--shuffle-seed", "0"], None),  # not a probe: argparse refuses the choice
        (["notebook", "--probe", "first-only"], "needs --variant"),
        (["notebook", "--probe", "window-26-50", "--shuffle-seed", "0"], "needs --variant"),
        (["code", "--probe", "first-only"], "go with `notebook` only"),
        (["ranker", "--ranker-variant", "wave-d-s4"], "go with `notebook` only"),
    ]
    for argv, message in cases:
        monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", *argv])
        with pytest.raises(SystemExit) as e:
            K.main()
        if message is None:
            assert e.value.code == 2, argv
        else:
            assert message in str(e.value.code), (argv, e.value.code)


def _ranked_with_scores_and_mass(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    """10-molecule synthetic output with score, prior, and formula/molecules.parquet consensus_mass."""
    # 10 molecules: m0 (fallback, 0 rows), m1..m9 with known (score - prior) and consensus_mass
    mols = [f"m{i:02d}" for i in range(10)]
    masses = {
        "m00": 650.0, "m01": 180.0, "m02": 220.0, "m03": 290.0, "m04": 340.0,
        "m05": 410.0, "m06": 480.0, "m07": 550.0, "m08": 720.0, "m09": 910.0,
    }
    # Zero-prior spectral quality max(score - prior): m00=-inf, m01=5, m02=12, m03=18, m04=22, m05=25, m06=28, m07=30, m08=33, m09=36
    sp_vals = {
        "m01": 5.0, "m02": 12.0, "m03": 18.0, "m04": 22.0, "m05": 25.0,
        "m06": 28.0, "m07": 30.0, "m08": 33.0, "m09": 36.0,
    }
    # Give m01 huge prior so total score is higher than m09, verifying bottom-40-spectral uses (score - prior), NOT score!
    priors = {m: (100.0 if m == "m01" else -4.0) for m in mols}
    lists = {}
    rows = []
    for i, m in enumerate(mols):
        if m == "m00":
            lists[m] = []
            continue
        n_cands = 30 if i >= 2 else 3  # m01 is short (3 cands), m02..m09 have 30 cands
        cands = [(f"C{'C' * (r + i)}(=O)O", f"M{i:02d}KEY{r:08d}") for r in range(n_cands)]
        lists[m] = cands
        for r, (smi, key) in enumerate(cands):
            sp = sp_vals[m] - 0.5 * r
            pr = priors[m]
            rows.append((m, r + 1, key, smi, sp + pr, pr))

    ir = tmp_path / "isomer_rank"
    ir.mkdir()
    pq.write_table(pa.table({"molecule_id": mols}), ir / "molecules.parquet")
    pq.write_table(pa.table({
        "molecule_id": [r[0] for r in rows],
        "rank": [r[1] for r in rows],
        "key": [r[2] for r in rows],
        "smiles": [r[3] for r in rows],
        "score": [r[4] for r in rows],
        "prior": [r[5] for r in rows],
    }), ir / "ranked.parquet")

    fdir = tmp_path / "formula"
    fdir.mkdir()
    pq.write_table(pa.table({
        "molecule_id": mols,
        "consensus_mass": [masses[m] for m in mols],
    }), fdir / "molecules.parquet")

    spectra = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({"molecule_id": mols}), spectra)
    return ir, fdir, spectra, lists


def test_bottom_40_spectral(tmp_path):
    """bottom-40-spectral keeps exact Top-25 guesses for bottom round(0.4*N) by max(score-prior), fillers for top 60%."""
    ir, _, spectra, lists = _ranked_with_scores_and_mass(tmp_path)
    plain = submission.guesses(ir).set_index("molecule_id")
    g = submission.guesses(ir, probe="bottom-40-spectral").set_index("molecule_id")
    fill_smiles = [s for s, _ in submission.PROBE_FILLERS]
    fill_set = set(submission.PROBE_FILLERS)

    # Bottom 4 of 10 by max(score - prior): m00 (-inf), m01 (5.0 despite prior=+100!), m02 (12.0), m03 (18.0)
    expected_bot = {"m00", "m01", "m02", "m03"}
    for m in lists:
        got = list(zip(g.smiles[m].split(";"), g["keys"][m]))
        assert len(got) == N and len({s for s, _ in got}) == N and len({k for _, k in got}) == N
        assert submission.FALLBACK not in g.smiles[m].split(";")
        if m in expected_bot:
            if not lists[m]:
                assert g.smiles[m].split(";") == fill_smiles  # 0-candidate fallback gets 25 fillers, never CCO
            elif len(lists[m]) >= N:
                assert g.smiles[m] == plain.smiles[m] and g["keys"][m] == plain["keys"][m]
            else:
                own = lists[m]
                assert got[: len(own)] == own and set(got[len(own) :]) <= fill_set
        else:
            assert g.smiles[m].split(";") == fill_smiles
    submission.check(g.reset_index(), spectra, parse=True)
    with pytest.raises(ValueError, match="probe"):
        submission.guesses(ir, probe="bottom-40-spectral", shuffle_seed=0)


def test_heavy_half(tmp_path):
    """heavy-half keeps exact Top-25 guesses for the heaviest N // 2 molecules by consensus_mass, fillers for light 50%."""
    ir, _, spectra, lists = _ranked_with_scores_and_mass(tmp_path)
    plain = submission.guesses(ir).set_index("molecule_id")
    g = submission.guesses(ir, probe="heavy-half").set_index("molecule_id")
    fill_smiles = [s for s, _ in submission.PROBE_FILLERS]

    # Heaviest 5 of 10: m09 (910), m08 (720), m00 (650, fallback), m07 (550), m06 (480)
    expected_heavy = {"m09", "m08", "m00", "m07", "m06"}
    for m in lists:
        got = list(zip(g.smiles[m].split(";"), g["keys"][m]))
        assert len(got) == N and len({s for s, _ in got}) == N and len({k for _, k in got}) == N
        assert submission.FALLBACK not in g.smiles[m].split(";")
        if m in expected_heavy:
            if not lists[m]:
                assert g.smiles[m].split(";") == fill_smiles
            else:
                assert g.smiles[m] == plain.smiles[m] and g["keys"][m] == plain["keys"][m]
        else:
            assert g.smiles[m].split(";") == fill_smiles
    submission.check(g.reset_index(), spectra, parse=True)
    with pytest.raises(ValueError, match="probe"):
        submission.guesses(ir, probe="heavy-half", shuffle_seed=0)
