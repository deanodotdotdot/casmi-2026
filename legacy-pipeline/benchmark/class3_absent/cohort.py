"""Experiment 1, steps 4 and 5: the pre-registered cohort rule, the scaffold-blocked split, the query spectra and the
freeze (results/evaluation/class3-absent/exp1/README.md, "The cohort rule").

  --stage candidates   the census's universe through the rule's criteria C1 to C8 (RULE below), in order, with the
                       funnel; writes build/class3_absent/candidates.parquet (the input of the live PubChem spot-check)
  --stage freeze       C9 (the spot-check's present molecules removed), the stratum, the dev/confirmation split (70/30,
                       seeded, blocked by generic Murcko scaffold), at most 16 query spectra per molecule; writes
                       results/evaluation/class3-absent/exp1/cohort.json (the frozen selection with each molecule's
                       structural-absence evidence, source history and exposure), cohort.sha256 and cohort_manifest.json

  .venv/bin/python -I benchmark/class3_absent/cohort.py --stage candidates
  .venv/bin/python -I benchmark/class3_absent/cohort.py --stage freeze --spotcheck build/class3_absent/pubchem_sample.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark.class3_absent.common import (BUILD, DEV_SHARE, EXP1, LIBRARY, MAX_QUERIES, SPLIT_SEED, STRUCTURE_FLAGS, TEST_ADDUCTS, block_of,  # noqa: E402
                                            choose_queries, git_commit, log, scaffold_split, write_json)

MULTIPLEX_LIKE = 0.7  # C6b: the FILTERED partitions miss most of the program (census: 80 % of gnps timsTOF NP-like non-key-matched molecules reach it)
RULE = [
    ("C1 absent by InChIKey block", "no PubChem or COCONUT pool row keyed by any InChIKey first block of the molecule's library rows",
     lambda u: u["absent_by_block"]),
    ("C2 structure", "the representative SMILES parses, net formal charge 0, no structure-level label flag (charged_structure, salt_desalted) on any row",
     lambda u: u["parsed"].fillna(False).astype(bool) & (u["formal_charge"] == 0) & ~u["structure_flagged"]),
    ("C3 mass in range", "exact mass in [157, 1159] Da", lambda u: u["in_range"]),
    ("C4 test adduct", "at least one spectrum with a test adduct and no label flag", lambda u: u["n_test_adduct_unflagged"] > 0),
    ("C5 NP-like", "RDKit NP-likeness > 0", lambda u: u["np_score"] > 0),
    ("C6 not multiplex", "metric key and InChIKey blocks not among the multiplex structures' metric keys or blocks", lambda u: ~u["multiplex"]),
    ("C6b not multiplex-like", f"the nearest multiplex structure (stereo-free Morgan r2 2048, own key excluded) has Tanimoto < {MULTIPLEX_LIKE}",
     lambda u: ~(u["nn_multiplex"] >= MULTIPLEX_LIKE)),
    ("C7 not enveda-180", "no spectrum from enveda-180 (the Enamine screening compounds)", lambda u: ~u["enveda180"]),
    ("C8 not tier 2", "not a tier-2 molecule (tier 2 is COCONUT: none expected)", lambda u: ~u["in_tier2"]),
]
STRATUM_MIN_DEV = 100
JSON_COLUMNS = ("ingest_libs", "query_observation_keys", "blocks", "inchikeys", "block_db_hits", "other_db_flags", "tier1_ids")  # the timsTOF stratum heads the readings when it holds at least this many dev molecules


def candidates() -> None:
    u = pd.read_parquet(BUILD / "census.parquet").merge(pd.read_parquet(BUILD / "nn_multiplex.parquet"), on="molecule_key", how="left")
    funnel = [{"step": "C0 universe (absent by metric key; final slice dropped)", "n": int(len(u))}]
    keep = np.ones(len(u), bool)
    for name, text, f in RULE:
        m = f(u).to_numpy(bool)
        funnel.append({"step": name, "rule": text, "fails_alone": int((~m).sum()), "removed_here": int((keep & ~m).sum()), "n": int((keep & m).sum())})
        keep &= m
    c = u[keep].reset_index(drop=True)
    c.to_parquet(BUILD / "candidates.parquet", index=False)
    write_json(BUILD / "candidates_funnel.json", {"git_commit": git_commit(), "funnel": funnel}, overwrite=True)
    for f in funnel:
        log(json.dumps(f))


def read_cohort(path) -> "pd.DataFrame":
    """The frozen cohort (cohort.json's columns and rows) as a DataFrame, its list columns as JSON strings again."""
    doc = json.loads(Path(path).read_text())
    d = pd.DataFrame(doc["rows"], columns=doc["columns"])
    for col in JSON_COLUMNS:
        if col in d:
            d[col] = [json.dumps(v) for v in d[col]]
    return d


def queries_of(keys: set) -> dict:
    """{molecule key: its chosen query observation keys} (common.choose_queries over the unflagged test-adduct rows)."""
    lib = pq.read_table(LIBRARY, columns=["molecule_key", "observation_key", "adduct", "instrument_class", "label_flags"],
                        filters=[("molecule_key", "in", sorted(keys))]).to_pandas()
    lib = lib[lib["adduct"].isin(TEST_ADDUCTS) & lib["label_flags"].isna()]
    out = {}
    for k, g in lib.groupby("molecule_key"):
        idx = choose_queries(g, MAX_QUERIES)
        out[k] = {"observation_keys": list(g.loc[idx, "observation_key"]), "adducts": list(g.loc[idx, "adduct"]),
                  "instruments": list(g.loc[idx, "instrument_class"])}
    return out


def freeze(spotchecks: list[str], unchecked: str = "not checked") -> None:
    t0 = time.time()
    c = pd.read_parquet(BUILD / "candidates.parquet")
    present, checked = set(), {}
    for p in spotchecks:
        d = pd.read_parquet(p)
        present |= set(d.loc[d["status"] == "present", "molecule_key"])
        checked.update(dict(zip(d["molecule_key"], d["status"])))
    n0 = len(c)
    n_present = int(c["molecule_key"].isin(present).sum())
    c = c[~c["molecule_key"].isin(present)].reset_index(drop=True)
    c["pubchem_live"] = c["molecule_key"].map(checked).fillna(unchecked)
    log(f"C9: {n0 - len(c)} spot-check hits removed; {len(c):,} molecules")
    q = queries_of(set(c["molecule_key"]))
    c = c[c["molecule_key"].isin(q)].reset_index(drop=True)
    c["query_observation_keys"] = [json.dumps(q[k]["observation_keys"]) for k in c["molecule_key"]]
    c["query_adducts"] = [json.dumps(q[k]["adducts"]) for k in c["molecule_key"]]
    c["n_queries"] = [len(q[k]["observation_keys"]) for k in c["molecule_key"]]
    c["n_queries_tims"] = [sum(i == "timsTOF" for i in q[k]["instruments"]) for k in c["molecule_key"]]
    c["stratum"] = np.where(c["n_queries_tims"] > 0, "timsTOF", "other")
    c["source"] = np.where(c["ingest_libs"].map(lambda v: set(json.loads(v)) == {"gnps"}), "gnps ingest only", "other sources")
    c["block"] = [block_of(k, s or "") for k, s in zip(c["molecule_key"], c["scaffold"])]
    split = scaffold_split(c["molecule_key"], c["scaffold"].fillna(""), DEV_SHARE, SPLIT_SEED)
    c["split"] = c["molecule_key"].map(split)
    c["molecule_id"] = "c3a_" + c["molecule_key"]
    n_dev_tims = int(((c["split"] == "dev") & (c["stratum"] == "timsTOF")).sum())
    headline = "timsTOF" if n_dev_tims >= STRATUM_MIN_DEV else "all instruments"
    cols = ["molecule_id", "molecule_key", "smiles", "exact_mass", "split", "block", "stratum", "source", "chem_class", "np_score", "nn_multiplex",
            "primary_lib", "ingest_libs", "n_spectra", "query_observation_keys", "n_queries", "n_queries_tims",
            "blocks", "inchikeys", "pool_rows_by_key", "block_db_hits", "other_db_flags", "pubchem_live",
            "in_tier1", "tier1_ids", "in_exclude_keys", "ranker_split", "in_competition_train"]
    full = c.sort_values("molecule_key").reset_index(drop=True)
    c = full[cols]
    recs = json.loads(c.to_json(orient="values"))
    for j, col in enumerate(cols):
        if col in JSON_COLUMNS:
            for r in recs:
                r[j] = json.loads(r[j])
    doc = {"name": "c3-absent cohort v1", "rule": "results/evaluation/class3-absent/exp1/README.md, The cohort rule (committed before any method reading)",
           "split": {"seed": SPLIT_SEED, "dev_share": DEV_SHARE, "blocks": "generic Murcko scaffold; an acyclic molecule is its own block"},
           "queries": {"max": MAX_QUERIES, "adducts": list(TEST_ADDUCTS), "order": "unflagged test-adduct rows; timsTOF first, then the others; round robin over adducts"},
           "headline_stratum": headline, "columns": cols, "rows": recs}
    EXP1.mkdir(parents=True, exist_ok=True)
    path = EXP1 / "cohort.json"
    if path.exists():
        raise FileExistsError(f"completed evidence already exists: {path}")
    text = json.dumps(doc, separators=(",", ":")).replace('["c3a_', '\n["c3a_') + "\n"
    path.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (EXP1 / "cohort.sha256").write_text(f"{digest}  cohort.json\n")
    full.to_parquet(BUILD / "cohort.parquet", index=False)
    funnel = json.loads((BUILD / "candidates_funnel.json").read_text())["funnel"]
    funnel.append({"step": "C9 live PubChem", "rule": "molecules the spot-check finds in PubChem today removed", "removed_here": int(n_present),
                   "checked": int(len(checked)), "n": int(n0 - n_present)})
    funnel.append({"step": "queries", "rule": "at least one chosen query spectrum", "n": int(len(c))})

    def comp(col):
        return {str(k): int(v) for k, v in c[col].value_counts().items()}

    dev = c[c["split"] == "dev"]
    man = {"git_commit": git_commit(), "cohort_sha256": digest, "file": "results/evaluation/class3-absent/exp1/cohort.json", "funnel": funnel,
           "molecules": int(len(c)), "split": comp("split"), "blocks": int(c["block"].nunique()),
           "dev": {"molecules": int(len(dev)), "blocks": int(dev["block"].nunique()), "stratum": {str(k): int(v) for k, v in dev["stratum"].value_counts().items()},
                   "source": {str(k): int(v) for k, v in dev["source"].value_counts().items()},
                   "queries": int(dev["n_queries"].sum()), "queries_tims": int(dev["n_queries_tims"].sum())},
           "headline_stratum": headline, "headline_rule": f"timsTOF if at least {STRATUM_MIN_DEV} dev molecules have a timsTOF query, else all instruments",
           "composition_all": {"primary_lib": comp("primary_lib"), "chem_class": comp("chem_class"), "stratum": comp("stratum"), "source": comp("source"),
                               "ranker_split": comp("ranker_split"), "in_tier1": int(c["in_tier1"].sum()), "in_competition_train": int(c["in_competition_train"].sum())},
           "seconds": round(time.time() - t0, 1)}
    write_json(EXP1 / "cohort_manifest.json", man)
    log(f"froze {len(c):,} molecules ({json.dumps(man['split'])}), headline {headline}, sha256 {digest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["candidates", "freeze"], required=True)
    ap.add_argument("--spotcheck", nargs="*", default=[])
    ap.add_argument("--unchecked-label", default="not checked", help="pubchem_live of a molecule no spot-check table covers")
    args = ap.parse_args()
    if args.stage == "candidates":
        candidates()
    else:
        freeze(args.spotcheck, args.unchecked_label)


if __name__ == "__main__":
    main()
