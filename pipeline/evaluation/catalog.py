"""Off-the-shelf access to the built evaluation datasets, through build/evaluation/index.json (written by build.py).

  /home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py list
  /home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py path casmi2022_transfer [up_to_3_spectra] [--conditional] [--group label_uncertain]
  /home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py solution enveda_natural_products [--group label_uncertain]
  /home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py combined   # the deduplicated combined population
  /home/dean/mass-spec/.venv/bin/python -I pipeline/run.py --spectra "$(... catalog.py path enveda_natural_products)" \
      --spectra-state raw --out OUT   # query files are raw, in the competition's form

In Python: query_path(dataset, view, conditional, group), solution_path(dataset, group), population(dataset), answers(dataset),
combined() (one row per identity group across datasets, with its primary case and fold).
Query files are model-facing (test.parquet's schema, opaque ids); everything else is judge-side. `--root` (or root=)
selects another build root; the default is this checkout's build/evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

from pipeline.evaluation import BUILD  # noqa: E402

DEFAULT_VIEW = "up_to_3_spectra"


def index(root=BUILD) -> dict:
    path = Path(root) / "index.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no evaluation build here (pipeline/evaluation/README.md, 'Running it')")
    return json.loads(path.read_text())


def entry(dataset: str, root=BUILD) -> dict:
    ix = index(root)
    if dataset not in ix["datasets"]:
        raise KeyError(f"unknown dataset {dataset!r}; built: {sorted(ix['datasets'])}")
    return ix["datasets"][dataset]


def query_path(dataset: str, view: str = DEFAULT_VIEW, conditional: bool = False, group: str = "primary", root=BUILD) -> Path:
    """The query file of a view. group: primary | label_uncertain | comparison_outside_mass_scope. conditional: the
    answer-mass inferred adduct variant (TIMS-Bench and CASMI 2017 only)."""
    name = view + ("" if group == "primary" else f"__{group}") + ("__conditional_adducts" if conditional else "")
    q = entry(dataset, root)["queries"]  # keyed by file stem
    if name not in q:
        raise KeyError(f"{dataset} has no query file {name!r}; available: {sorted(q)}")
    return Path(q[name])


def solution_path(dataset: str, group: str = "primary", root=BUILD) -> Path:
    name = "solution" if group == "primary" else f"solution__{group}"
    return Path(entry(dataset, root)["solutions"][name])


def population(dataset: str, root=BUILD):
    import pandas as pd
    return pd.read_parquet(entry(dataset, root)["population"])


def answers(dataset: str, root=BUILD):
    import pandas as pd
    return pd.read_parquet(entry(dataset, root)["answers"])


def combined_path(root=BUILD) -> Path:
    return Path(index(root)["global_dir"]) / "combined_population.parquet"


def combined(root=BUILD):
    import pandas as pd
    return pd.read_parquet(combined_path(root))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["list", "path", "solution", "dir", "combined"])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("view", nargs="?", default=DEFAULT_VIEW)
    ap.add_argument("--conditional", action="store_true")
    ap.add_argument("--group", default="primary")
    ap.add_argument("--root", default=str(BUILD))
    a = ap.parse_args()
    if a.command == "list":
        ix = index(a.root)
        print(f"build {ix['current']} ({ix['updated_utc']})")
        for d, e in sorted(ix["datasets"].items()):
            s = json.loads(Path(e["summary"]).read_text())
            print(f"{d:28s} enrolled {s['enrolled_primary']:>6,}  label-uncertain {s['enrolled_label_uncertain']:>4,}  {e['dir']}")
            for k in sorted(e["queries"]):
                print(f"    {k}")
        return
    if a.command == "combined":
        print(combined_path(a.root))
        return
    if not a.dataset:
        ap.error("dataset required")
    if a.command == "path":
        print(query_path(a.dataset, a.view, a.conditional, a.group, a.root))
    elif a.command == "solution":
        print(solution_path(a.dataset, a.group, a.root))
    else:
        print(entry(a.dataset, a.root)["dir"])


if __name__ == "__main__":
    main()
