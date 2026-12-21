"""pipeline/paths.py: the shared inputs found from a worktree, the branch, one writer per output directory; and the
evaluation summary's page written for a branch (its links rewritten)."""
import fcntl
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import paths

ROOT = Path(__file__).resolve().parents[2]


def git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args], cwd=cwd, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A main checkout with one commit, and a worktree of it on the branch `topic/one`."""
    main = tmp_path / "main"
    main.mkdir()
    git("init", cwd=main)
    (main / "f.txt").write_text("x")
    git("add", "f.txt", cwd=main)
    git("commit", "-m", "one", cwd=main)
    git("worktree", "add", "-b", "topic/one", str(tmp_path / "wt"), cwd=main)
    return main, tmp_path / "wt"


def test_a_worktree_reads_the_main_checkouts_inputs(repo, tmp_path):
    main, wt = repo
    assert paths.main_checkout(main) == main and paths.main_checkout(wt) == main.resolve()
    assert paths.inputs_root(main, environ={}) == main / "build"
    assert paths.inputs_root(wt, environ={}) == main.resolve() / "build"  # not the worktree's own build/
    assert paths.inputs_root(wt, environ={paths.ENV: str(tmp_path / "elsewhere")}) == (tmp_path / "elsewhere").resolve()
    plain = tmp_path / "plain"  # no git: the code as Kaggle runs it
    plain.mkdir()
    assert paths.main_checkout(plain) is None and paths.inputs_root(plain, environ={}) == plain / "build"


def test_the_branch_is_read_from_git(repo):
    """The branch names the readings' tree: main writes build/evaluation_runs/ as before, any other branch or a
    detached head its own tree under branches/."""
    main, wt = repo
    assert paths.branch(main) == "main" and paths.branch(wt) == "topic/one" and paths.slug("topic/one") == "topic-one"
    assert paths.on_main(main) and not paths.on_main(wt)
    assert paths.runs_dir(main) == main / "build" / "evaluation_runs"
    assert paths.runs_dir(wt) == wt / "build" / "evaluation_runs" / "branches" / "topic-one"
    git("checkout", "--detach", cwd=wt)
    assert paths.branch(wt) is None and not paths.on_main(wt)
    assert paths.runs_dir(wt) == wt / "build" / "evaluation_runs" / "branches" / "detached"


def test_this_checkout_writes_its_own_build(monkeypatch):
    """OUT is this checkout's build/; the package constants that builders write to are under it, the ones the stages read
    under INPUTS (the same directory on the main checkout)."""
    from pipeline import formula_to_isomer, isomer_rank
    from pipeline.isomer_rank import analogue, contrastive, reference
    assert paths.OUT == ROOT / "build"
    assert formula_to_isomer.INDEX_DIR.is_relative_to(paths.INPUTS) and formula_to_isomer.INDEX_OUT.is_relative_to(paths.OUT)
    assert isomer_rank.REFERENCE_DIR.is_relative_to(paths.INPUTS) and reference.REFERENCE_OUT.is_relative_to(paths.OUT)
    assert isomer_rank.RANKER_DIR.is_relative_to(paths.INPUTS) and contrastive.RANKER_OUT.is_relative_to(paths.OUT)
    assert analogue.STRUCTURES_FILE.is_relative_to(paths.INPUTS) and analogue.STRUCTURES_OUT.is_relative_to(paths.OUT)
    assert isomer_rank.DEV.is_relative_to(paths.OUT) and formula_to_isomer.BUILD.is_relative_to(paths.OUT)
    assert isomer_rank.DEV_SHARED.is_relative_to(paths.INPUTS)
    from pipeline.isomer_rank import simulated
    assert all(st.is_relative_to(paths.INPUTS) for st in simulated.STORES)
    assert simulated.CACHE.is_relative_to(paths.OUT)  # each checkout's own: a branch's GLACIER code never feeds another's runs


def test_a_second_writer_of_a_directory_stops(tmp_path):
    out = tmp_path / "run" / "formula"
    lock = paths.lock_file(out)
    assert lock == tmp_path / "run" / ".formula.lock"  # beside the directory: its contents are untouched
    with paths.lock(out):
        with paths.lock(out):  # the same process again (run.py, then the stage): no wait, no error
            pass
        assert not out.exists()
    other = open(lock, "a+")  # another holder (flock: per open file, as another process)
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(SystemExit, match="is being written by"):
            with paths.lock(out):
                pass

        @paths.writes("out")
        def stage(spectra, out, log=print):
            return "ran"
        with pytest.raises(SystemExit, match="is being written by"):
            stage("s", out)
        assert stage("s", tmp_path / "another") == "ran"
    finally:
        other.close()
    with paths.lock(out):  # released when the holder closes
        pass


def test_the_stages_lock_their_output(tmp_path):
    """Every stage's run() and run.py's stop at once when another process holds their output directory; a lock on a
    parameter the function does not have is refused when it is declared."""
    from pipeline import run
    from pipeline.formula import stage as formula
    from pipeline.formula_rank import stage as formula_rank
    from pipeline.formula_to_isomer import stage as formula_to_isomer
    from pipeline.isomer_rank import stage as isomer_rank
    from pipeline.spectra import stage as spectra
    out = tmp_path / "out"
    other = open(paths.lock_file(out), "a+")
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        for m in (run, spectra, formula, formula_rank, formula_to_isomer, isomer_rank):
            with pytest.raises(SystemExit, match="is being written by"):
                m.run(out=out)
    finally:
        other.close()
    with pytest.raises(TypeError, match="no parameter 'out'"):
        paths.writes("out")(lambda spectra, output: None)


def test_the_upload_never_writes_into_a_shared_input(tmp_path, monkeypatch):
    """kaggle_upload writes a dataset's metadata into the directory it uploads only when the file would change, and
    then never into a shared input (a worktree's view of the main checkout's build/) or a read-only directory."""
    from pipeline.deploy import kaggle_upload as K
    shared, own = tmp_path / "inputs" / "index", tmp_path / "out" / "kaggle" / "code"
    shared.mkdir(parents=True)
    own.mkdir(parents=True)
    monkeypatch.setattr(K, "INPUTS", tmp_path / "inputs")
    monkeypatch.setattr(K, "OUT", tmp_path / "out")
    (shared / "dataset-metadata.json").write_text("same\n")
    shared.chmod(0o555)
    try:
        K.write_metadata(shared, "same\n")  # unchanged: nothing written, no error
        with pytest.raises(SystemExit, match="is a shared input"):
            K.write_metadata(shared, "another\n")
    finally:
        shared.chmod(0o755)
    with pytest.raises(SystemExit, match="is a shared input"):
        K.write_metadata(shared, "another\n")  # writable, but a shared input seen from a worktree
    K.write_metadata(own, "x\n")
    assert (own / "dataset-metadata.json").read_text() == "x\n"


def summary_module():
    spec = importlib.util.spec_from_file_location("pipeline_summary", ROOT / "pipeline" / "results" / "evaluation" / "scripts" / "pipeline_summary.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, m)
    spec.loader.exec_module(m)
    return m


def test_a_branch_page_links_to_the_same_files():
    S = summary_module()
    text = ("[the names](../../isomer_rank/README.md#the-sets-of-weights) [README](README.md) [records](pipeline_readings/summary.json) "
            "[csv](pipeline_readings/per_molecule.csv) [kept](pipeline_readings/submitted_2026-11-11/pipeline_readings.md) [web](https://x.org/a) [here](#a)")
    assert S.relink(text, S.PAGE, S.OUT) == text  # the standard page: unchanged
    page = S.BRANCHES / "topic-one" / "pipeline_readings.md"
    out = S.BRANCHES / "topic-one"
    got = S.relink(text, page, out)
    assert "(../../../../isomer_rank/README.md#the-sets-of-weights)" in got and "(../../README.md)" in got
    assert "(summary.json)" in got and "(per_molecule.csv)" in got  # this run's records, beside the page
    assert "(../../pipeline_readings/submitted_2026-11-11/pipeline_readings.md)" in got and "(https://x.org/a)" in got and "(#a)" in got
    assert S.DEFAULT_PAGE == (S.PAGE if S.STANDARD else S.DEFAULT_OUT / "pipeline_readings.md")
