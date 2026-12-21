"""The CASMI 2022 held-out set as a cheap selection reading (results/benchmark/casmi2022/README.md, "The feature tables"):
the re-ranker's candidate table of the 392 new molecules at the submitted scope, the whole-list positions table of
the recall diagnostic, the scorers' score tables on it (rankers/score.py --external casmi) and the reader of any
exported model on them (rankers/casmidiag/read_casmi.py). Paths only; nothing heavy is imported here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "rankers" / "casmidiag"  # this branch's build directory (the shared build/: write nowhere else)
RESULTS = ROOT / "results" / "benchmark" / "casmi2022"
RESULTS_R = ROOT / "results" / "rankers" / "casmidiag"
C_BUILD = ROOT / "build" / "rankers" / "casmi2022"  # the CASMI set's build (benchmark/casmi2022.py), read only
QUERIES = C_BUILD / "queries.parquet"  # the 1,092 query spectra in test.parquet's schema, raw (the serving path cleans them)
ANSWERS = C_BUILD / "answers.parquet"  # one row per molecule: smiles, metric_key, exact_mass, would_be, in_cleaned_table, collection, ...
SERVED_FRAGMENTS = C_BUILD / "fragments"  # the served runs' fragment cache (linked into ours, never written)
POOL_COUNTS = ROOT / "build" / "kaggle" / "code_dataset" / "pool_counts.parquet"  # the counts file the served runs read (benchmark/casmi2022.py)
METHOD = "merge_rerank_combined3_regroup_top300"  # S1: the submitted scope (S4's first 300, keep 350)
TOP = 300
NAME = "casmi_top300"  # the table's name in score tables: build/rankers/<scorer>/scores_casmi_top300.parquet
TABLE = BUILD / "rerank_casmi_top300.parquet"  # the features table (predict.rerank.FEATURES, composition, is_answer)
POSITIONS = BUILD / "rerank_casmi_topall.parquet"  # the whole list but the fill, positions and provenance only
DIAG_MOLECULES = BUILD / "diag_molecules.parquet"  # per molecule: the consensus mass, the window, the answer's place
KEY_SMILES = BUILD / "key_smiles_casmi.parquet"  # candidate key -> SMILES of every key of the features table
METRIC_KEYS = BUILD / "candidate_metric_keys_casmi.parquet"  # the shared metric-key files plus the table's keys they lack
KEY_PARTS = BUILD / "key_cache"  # our key-and-composition parts (the shared caches read only)
FRAGMENTS = BUILD / "fragments"
MODELS = BUILD / "models"  # unadopted exports, never predict/
CONDITION = "class2"  # the 392 new molecules have nothing to hide: their served condition is class 2 by construction
READS_LOG = RESULTS / "reads.log"  # append-only

EXTERNAL = {"casmi": {"name": NAME, "table": TABLE, "queries": QUERIES, "cleaned": False, "key_smiles": KEY_SMILES, "conditions": (CONDITION,),
                      "answers": ANSWERS, "metric_keys": METRIC_KEYS}}


def external_spec(name: str) -> dict:
    """EXTERNAL[name], or for `casmi_<tag>` the same table built with another ranker checkpoint (rankers/casmidiag/tables.py
    features --tag): rerank_casmi_top300_<tag>.parquet and its key files, scored to scores_casmi_top300_<tag>.parquet."""
    if name in EXTERNAL:
        return EXTERNAL[name]
    if name.startswith("casmi_"):
        from rankers.common import check_tag
        tag = check_tag(name[len("casmi_"):])
        base = EXTERNAL["casmi"]
        return {**base, "name": f"{NAME}_{tag}", "table": BUILD / f"rerank_casmi_top300_{tag}.parquet", "key_smiles": BUILD / f"key_smiles_casmi_{tag}.parquet",
                "metric_keys": BUILD / f"candidate_metric_keys_casmi_{tag}.parquet", "tag": tag}
    raise KeyError(f"no external table {name!r}: casmi or casmi_<tag>")


def new_ids() -> list[str]:
    """The molecules outside the cleaned table (392), sorted: the honest set of every reading here."""
    import pandas as pd
    a = pd.read_parquet(ANSWERS, columns=["molecule_id", "in_cleaned_table"])
    return sorted(a.loc[~a["in_cleaned_table"], "molecule_id"].astype(str))


def external_table(name: str) -> dict:
    """What rankers/score.py --external needs: the table's rows (condition, molecule_id, candidate_key, position,
    tier_b), the molecules' cleaned query rows, key -> SMILES, the conditions and the score path per scorer."""
    import pandas as pd
    from predict.run import scorer_rows
    spec = external_spec(name)
    if not spec["table"].exists():
        raise SystemExit(f"{spec['table']} is missing: run rankers/casmidiag/tables.py features{' --tag ' + spec['tag'] if 'tag' in spec else ''}")
    table = pd.read_parquet(spec["table"], columns=["condition", "molecule_id", "candidate_key", "position", "tier_b"])
    table["molecule_id"] = table["molecule_id"].astype(str)
    ks = pd.read_parquet(spec["key_smiles"])
    smiles = dict(zip(ks["candidate_key"].astype(str), ks["smiles"]))
    rows = scorer_rows(spec["queries"], spec["cleaned"])
    keep = set(table["molecule_id"])
    rows = {m: r for m, r in rows.items() if m in keep}
    return {"name": spec["name"], "table": table, "table_path": spec["table"], "rows": rows, "smiles": smiles, "conditions": tuple(spec["conditions"]),
            "score_path": lambda scorer, limit=None: ROOT / "build" / "rankers" / scorer / f"scores_{spec['name']}{f'_limit{limit}' if limit else ''}.parquet"}
