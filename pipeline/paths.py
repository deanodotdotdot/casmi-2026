"""Where the pipeline's files are: the built inputs that every checkout shares, and this checkout's own outputs.

Two roots:

  INPUTS  the built inputs: the cleaned table, the isomer index, the reference spectra, the checkpoints, the evaluation
          datasets, the legacy dev tiers, GLACIER's stores, and the fit's dev tables of the main checkout's runs. They
          are built once, on the main checkout, and every worktree reads them there. They are read-only
          (`paths.py freeze` makes the ones that never change read-only on disk).
  OUT     this checkout's build/: what its runs write (the stages' outputs, the evaluation runs, the dev readings,
          GLACIER's cache of what it simulated beyond the stores, the Kaggle uploads).

INPUTS is $MASS_SPEC_INPUTS when it is set. Otherwise it is the build/ of the repository's main checkout, found from
this checkout's .git file (a worktree's .git is a file that names the main checkout's .git directory). Without git (the
code as Kaggle runs it) it is this checkout's build/. On the main checkout INPUTS and OUT are the same directory, so
nothing changes there.

A builder (formula_to_isomer/index.py, isomer_rank/reference.py, contrastive.py install, glacier/bulk.py install,
evaluation/build.py, analogue.py structures) writes to OUT by default, and the stages read from INPUTS, so a rebuild in
a worktree never overwrites the shared copy. To run on a worktree's own build of an input, pass its path (--index,
--reference, ...) or set MASS_SPEC_INPUTS.

`lock(directory)` holds an exclusive lock on an output directory while a run writes it, so that two runs writing the
same directory stop instead of mixing their files. `branch()` names the checked-out branch, and `runs_dir()` is where
the evaluation readings write by default: build/evaluation_runs/ on main, as before, and
build/evaluation_runs/branches/<branch>/ on any other branch or a detached head
(pipeline/results/evaluation/scripts/pipeline_readings.py and pipeline_summary.py).

  .venv/bin/python -I pipeline/paths.py            # both roots, the branch, and which inputs exist
  .venv/bin/python -I pipeline/paths.py freeze     # make the built inputs that never change read-only

Standard library only: the Kaggle notebook and kaggle_upload.py import it.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # this checkout
ENV = "MASS_SPEC_INPUTS"


def _gitdir(root: Path) -> Path | None:
    """This checkout's git directory: root/.git itself, or the directory a worktree's .git file names."""
    dot = root / ".git"
    if dot.is_dir():
        return dot
    if dot.is_file():
        m = re.match(r"gitdir:\s*(.+)", dot.read_text().strip())
        if m:
            g = Path(m.group(1))
            return g if g.is_absolute() else (root / g).resolve()
    return None


def main_checkout(root: Path = ROOT) -> Path | None:
    """The repository's main checkout (the one whose .git is a directory); None without git."""
    g = _gitdir(root)
    if g is None:
        return None
    if (root / ".git").is_dir():
        return root
    common = g / "commondir"  # a worktree's git directory names the shared one, relative to itself
    shared = (g / common.read_text().strip()).resolve() if common.is_file() else g.parent.parent
    return shared.parent if shared.name == ".git" else None


def inputs_root(root: Path = ROOT, environ=os.environ) -> Path:
    """INPUTS: $MASS_SPEC_INPUTS, else the main checkout's build/, else this checkout's build/."""
    named = environ.get(ENV, "").strip()
    if named:
        return Path(named).expanduser().resolve()
    main = main_checkout(root)
    return (main if main is not None else root) / "build"


OUT = ROOT / "build"
INPUTS = inputs_root()


def branch(root: Path = ROOT) -> str | None:
    """The checked-out branch's name; None on a detached head or without git."""
    g = _gitdir(root)
    head = g / "HEAD" if g is not None else None
    if head is None or not head.is_file():
        return None
    m = re.match(r"ref:\s*refs/heads/(.+)", head.read_text().strip())
    return m.group(1) if m else None


def slug(name: str) -> str:
    """A branch name as one directory name: design/enumerate-and-score -> design-enumerate-and-score."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "detached"


def on_main(root: Path = ROOT) -> bool:
    """Whether the branch `main` is checked out: only then are the standard page and its runs written."""
    return branch(root) == "main"


def runs_dir(root: Path = ROOT) -> Path:
    """The evaluation readings' default output tree: build/evaluation_runs/ on main (the runs the standard page is
    written from, as before), build/evaluation_runs/branches/<branch>/ on any other branch or a detached head, so that
    two branches never write, or read, each other's runs."""
    runs = root / "build" / "evaluation_runs"
    return runs if on_main(root) else runs / "branches" / slug(branch(root) or "detached")


# ------------------------------------------------------------------------------------- one writer per output directory

_HELD: dict[str, object] = {}  # the locks this process holds, by lock file: a nested lock of the same directory is a no-op


def lock_file(directory) -> Path:
    """The lock of an output directory: a hidden file beside it, so that the directory's own contents are untouched."""
    d = Path(directory).resolve()
    return d.parent / f".{d.name}.lock"


@contextlib.contextmanager
def lock(directory):
    """Hold an exclusive lock on `directory` while a run writes it; stop at once, naming the holder, when another
    process holds it. The lock is released when the block ends or the process dies (flock)."""
    path = lock_file(directory)
    key = str(path)
    if key in _HELD:
        yield path
        return
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        holder = f.read().strip() or "another process"
        f.close()
        raise SystemExit(f"{directory} is being written by {holder} (lock {path}). Wait for it, or write to another --out.") from None
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()} ({' '.join(sys.argv[:3])})\n")
    f.flush()
    _HELD[key] = f
    try:
        yield path
    finally:
        del _HELD[key]
        f.close()


def writes(param: str = "out"):
    """A decorator: the function holds lock(<its argument `param`>) while it runs (a stage's run(), which writes `out`)."""
    import functools
    import inspect

    def decorate(fn):
        sig = inspect.signature(fn)
        if param not in sig.parameters:
            raise TypeError(f"{fn.__qualname__} has no parameter {param!r} to lock")

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            out = sig.bind_partial(*args, **kwargs).arguments.get(param)
            if out is None:
                return fn(*args, **kwargs)
            with lock(out):
                return fn(*args, **kwargs)
        return wrapper
    return decorate


# --------------------------------------------------------------------------------------------- the inputs, by name

INPUT_FILES = {  # name: (path under INPUTS, never changes once built: `freeze` makes it read-only)
    "cleaned table": ("clean/combined.parquet", True),
    "isomer index": ("formula_to_isomer/index", True),
    "known structures": ("pool/pool.parquet", True),
    "reference spectra": ("isomer_rank/reference", True),
    "ranker checkpoints": ("isomer_rank/ranker", True),
    "analogue structures": ("isomer_rank/analogue", True),
    "GLACIER checkpoint": ("glacier/glacier_msg.ckpt", True),
    "GLACIER stores": ("glacier/simulations", True),
    "GLACIER isomer store": ("glacier/isomers/simulations", True),
    "GLACIER candidate store": ("simulated_feature/simulations", True),
    "GLACIER v2 pos store": ("glacier_v2/simulations_pos", False),  # optional shared read-only simulation store
    "GLACIER v2 neg store": ("glacier_v2/simulations_neg", False),  # optional shared read-only simulation store
    "ICEBERG timsTOF store": ("iceberg_timstof/simulations", False),  # optional shared read-only simulation store
    "FLARE score cache": ("flare/cache", False),  # optional shared read-only FLARE score cache
    "dev04 feature cube": ("dev04_cube", False),  # canonical read-only dev04 feature cube for judge.py
    "frozen baselines": ("frozen_baselines", False),  # frozen read-only baseline ranked_dirs snapshots for judge.py dirs
    "simulation cache": ("sim_cache", False),  # shared read-only content-addressed simulation/score cache
    "evaluation datasets": ("evaluation", True),
    "legacy dev tiers": ("benchmark", True),
    "RDKit wheels": ("kaggle/wheels", True),
    "fit's dev tables": ("isomer_rank/dev/evaluation", False),  # isomer_rank/fit.py's defaults: of main's runs
    "evaluation runs (main)": ("evaluation_runs", False),  # main's readings (runs_dir on main); rerun after merges
    "answers at places 2-25": ("answers_at_places_2_to_25/dataset", False),  # derived from the default set's order; rebuilt when it changes
}

# Optional shared read-only simulation stores & caches under INPUTS (auto-discovered locally when present)
GLACIER_V2_POS_STORE = INPUTS / "glacier_v2" / "simulations_pos"
GLACIER_V2_NEG_STORE = INPUTS / "glacier_v2" / "simulations_neg"
ICEBERG_TIMSTOF_STORE = INPUTS / "iceberg_timstof" / "simulations"
FLARE_SCORE_CACHE_SHARED = INPUTS / "flare" / "cache"
DEV04_CUBE = INPUTS / "dev04_cube"
FROZEN_BASELINES = INPUTS / "frozen_baselines"
SIM_CACHE = INPUTS / "sim_cache"


def status() -> list[str]:
    lines = [f"this checkout  {ROOT}", f"branch         {branch() or '(detached)'}", f"OUT            {OUT}",
             f"INPUTS         {INPUTS}" + (f"  (${ENV})" if os.environ.get(ENV, "").strip() else "")]
    for name, (rel, fixed) in INPUT_FILES.items():
        p = INPUTS / rel
        state = "ok     " if p.exists() else "missing" if fixed else "not yet"  # a cache or the runs: made by the first run
        lines.append(f"  {state}  {name:24s} {p}")
    return lines


def freeze(log=print) -> None:
    """Remove write permission from the built inputs that never change (INPUT_FILES), so that a run that tries to write
    into one fails instead of overwriting it. `chmod -R u+w PATH` undoes it before a deliberate rebuild."""
    for name, (rel, fixed) in INPUT_FILES.items():
        p = INPUTS / rel
        if not fixed or not p.exists():
            continue
        for q in ([p] if p.is_file() else [p, *p.rglob("*")]):
            if q.is_symlink():
                continue
            mode = q.stat().st_mode
            q.chmod(mode & ~0o222)
        log(f"read-only: {name} ({p})")


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:]:
        raise SystemExit("usage: paths.py [freeze]")
    else:
        print("\n".join(status()))
