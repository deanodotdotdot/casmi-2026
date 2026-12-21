"""The adducts of the benchmark's query spectra (en-adduct step 1, no answers read): which of the ten test adducts
occur in tier 2 and in tier 1's dev set (the final slice's molecules are dropped before anything is counted), how many
molecules have more than one adduct, and how adducts co-occur within a molecule.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/describe.py

Writes results/rankers/adductfit/describe.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clean.adducts import TEST_ADDUCTS  # noqa: E402
from rankers.common import BENCH_BUILD, RESULTS, answers, dump, git_commit, log  # noqa: E402


def queries(tier: int) -> pd.DataFrame:
    """The tier's query spectra (molecule_id, adduct, ionization_mode); tier 1 without the final slice."""
    q = pd.read_parquet(BENCH_BUILD / f"tier{tier}_queries.parquet", columns=["molecule_id", "adduct", "ionization_mode"])
    q["molecule_id"] = q["molecule_id"].astype(str)
    if tier == 1:
        from rankers.realistic import dev_mask
        q = q[dev_mask(q["molecule_id"].to_numpy())]
    return q.reset_index(drop=True)


def describe(q: pd.DataFrame, groups: pd.Series | None = None) -> dict:
    """Spectra and molecules per adduct, the distinct adducts per molecule, co-occurrence, and (with `groups`, molecule
    -> label) the molecules per adduct by group."""
    adducts = sorted(q["adduct"].dropna().unique(), key=lambda a: (TEST_ADDUCTS.index(a) if a in TEST_ADDUCTS else 99, a))
    per_mol = q.groupby("molecule_id")["adduct"].agg(lambda s: frozenset(s.dropna()))
    n_mol = len(per_mol)
    out = {"molecules": n_mol, "spectra": len(q),
           "non_test_adducts": sorted(set(adducts) - set(TEST_ADDUCTS)),
           "per_adduct": {}}
    for a in adducts:
        has = per_mol.map(lambda s, a=a: a in s)
        out["per_adduct"][a] = {"spectra": int((q["adduct"] == a).sum()), "molecules": int(has.sum()),
                                "molecule_share": round(float(has.mean()), 4),
                                "only_adduct": int(per_mol.map(lambda s, a=a: s == frozenset([a])).sum())}
    k = per_mol.map(len)
    out["distinct_adducts_per_molecule"] = {str(i): int((k == i).sum()) for i in sorted(k.unique())}
    out["molecules_with_more_than_one_adduct"] = int((k > 1).sum())
    out["share_with_more_than_one_adduct"] = round(float((k > 1).mean()), 4)
    pol = q.groupby("molecule_id")["adduct"].agg(lambda s: frozenset("+" if a.endswith("+") else "-" for a in s.dropna()))
    out["polarities"] = {"positive_only": int((pol == frozenset("+")).sum()), "negative_only": int((pol == frozenset("-")).sum()),
                         "both": int((pol == frozenset("+-")).sum())}
    co = np.zeros((len(adducts), len(adducts)), int)
    idx = {a: i for i, a in enumerate(adducts)}
    for s in per_mol:
        ii = [idx[a] for a in s]
        for i in ii:
            for j in ii:
                co[i, j] += 1
    out["cooccurrence"] = {"adducts": adducts, "molecules": co.tolist(),
                           "note": "molecules[i][j]: molecules with a spectrum under adduct i and one under adduct j (diagonal: under i)"}
    combos = per_mol.map(lambda s: " ".join(sorted(s, key=lambda a: TEST_ADDUCTS.index(a) if a in TEST_ADDUCTS else 99)))
    out["top_combinations"] = {c: int(n) for c, n in combos.value_counts().head(20).items()}
    if groups is not None:
        g = per_mol.index.map(groups)
        out["by_group"] = {}
        for lab in sorted(pd.Series(g).dropna().unique()):
            sel = per_mol[np.asarray(g == lab)]
            out["by_group"][str(lab)] = {"molecules": len(sel),
                                         "per_adduct_molecules": {a: int(sel.map(lambda s, a=a: a in s).sum()) for a in adducts},
                                         "share_with_more_than_one_adduct": round(float((sel.map(len) > 1).mean()), 4)}
    return out


def main() -> None:
    doc = {"git_commit": git_commit(), "test_adducts": TEST_ADDUCTS,
           "note": "tier 2: every molecule (the training tier); tier 1: the dev set only (the final slice's molecules dropped before counting)"}
    a2 = answers(2)
    doc["tier2"] = describe(queries(2), a2["query_lib"])
    doc["tier2"]["group_by"] = "query_lib (the library the query spectra came from)"
    a1 = answers(1)
    q1 = queries(1)
    doc["tier1_dev"] = describe(q1, a1["slice"])
    doc["tier1_dev"]["group_by"] = "slice"
    doc["tier1_dev"]["by_would_be"] = describe(q1, a1["would_be"])["by_group"]
    dump(doc, RESULTS / "adductfit" / "describe.json")
    for t in ("tier2", "tier1_dev"):
        d = doc[t]
        log(f"{t}: {d['molecules']} molecules, {d['spectra']} spectra, >1 adduct {d['molecules_with_more_than_one_adduct']} "
            f"({d['share_with_more_than_one_adduct']}); " + ", ".join(f"{a} {v['molecules']}" for a, v in d["per_adduct"].items()))


if __name__ == "__main__":
    main()
