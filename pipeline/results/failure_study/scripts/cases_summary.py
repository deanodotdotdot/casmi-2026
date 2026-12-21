"""The case reading's tables: the failure kinds per case and per dataset, the term that pushed each winner up, the
answer's place among its formula's shortlisted isomers by each term (failures against successes), and a count of
answers whose candidate row holds a charged or non-aromatic tautomer form (the cause cases F39 and F40 showed).

  .venv/bin/python -I pipeline/results/failure_study/scripts/cases_summary.py

Reads build/failure_study/cases/{sample.csv,features.csv,<dataset>/all.parquet} (cases_capture.py, cases_sample.py,
cases_dossier.py) and pipeline/results/failure_study/cases_reading.txt (the reading of each case, written by hand).
Writes pipeline/results/failure_study/cases.csv (key dataset, molecule_id) and prints the tables of cases.md.
The kinds are assigned below, by hand, after every case was read (cases.md, "The failure kinds").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402

CASES = ROOT / "build" / "failure_study" / "cases"
PAGE_DIR = ROOT / "pipeline" / "results" / "failure_study"
KINDS = {
    "twin": "1. a twin isomer that the spectrum cannot separate",
    "shared": "2. another skeleton or class, but the spectrum shows only what both share",
    "outweighed": "3. the spectrum holds evidence for the answer, and a term outweighs it",
    "points_to_winner": "4. the spectrum points to the winner (a misleading ion or a doubtful label)",
    "bad_structure": "5. the answer's candidate row holds a non-standard structure",
}
KIND = {  # assigned after reading every case (cases_reading.txt) and the library check (cases_library.py)
    "F01": "twin", "F04": "twin", "F05": "twin", "F13": "twin", "F17": "twin", "F29": "twin", "F30": "twin", "F32": "twin", "F33": "twin",
    "F34": "twin", "F36": "twin",
    "F02": "shared", "F03": "shared", "F06": "shared", "F07": "shared", "F09": "shared", "F11": "shared", "F18": "shared", "F22": "shared",
    "F23": "shared", "F24": "shared", "F31": "shared", "F35": "shared",
    "F08": "outweighed", "F12": "outweighed", "F14": "outweighed", "F15": "outweighed", "F16": "outweighed", "F20": "outweighed",
    "F25": "outweighed", "F28": "outweighed", "F38": "outweighed",
    "F10": "points_to_winner", "F19": "points_to_winner", "F21": "points_to_winner", "F26": "points_to_winner", "F27": "points_to_winner",
    "F37": "points_to_winner",
    "F39": "bad_structure", "F40": "bad_structure",
}
SUBKIND = {  # the decider within kind 3, the reason within kind 4
    "F08": "outweighed by the spectral models", "F12": "outweighed by the spectral models (weak evidence)",
    "F15": "outweighed by the spectral models (weak evidence)", "F20": "outweighed by the spectral models (weak evidence)",
    "F14": "outweighed by the prior's class share", "F16": "outweighed by the prior's class share", "F25": "outweighed by the prior's class share",
    "F28": "outweighed by the spectral models (seen through the reference spectra)",
    "F38": "outweighed by the spectral models (seen through the reference spectra)",
    "F10": "a misleading ion", "F21": "a misleading ion", "F27": "a misleading ion",
    "F19": "the spectrum contradicts the label", "F26": "the spectrum contradicts the label", "F37": "the spectrum contradicts the label",
}
AVOIDABLE = {"twin": "no", "shared": "not with these spectra", "outweighed": "yes", "points_to_winner": "no", "bad_structure": "yes (a data fix)"}
CLEAR = {"F08", "F16", "F25", "F28", "F38", "F40"}  # the evidence for the answer is clear, not weak
GROUPS = {"CASMI 2022 transfer, annotated answer": "CASMI 2022 annotated", "CASMI 2022 transfer, PubChem-only answer": "CASMI 2022 PubChem-only",
          "CASMI 2017, never seen": "CASMI 2017", "Enveda natural products": "Enveda"}
COLS = ("prior", "spectral", "simulated", "fragment", "analogue")
NAMES = {"prior": "the prior", "spectral": "the ranker's cosine", "simulated": "GLACIER", "fragment": "the fragment term", "analogue": "the analogue term"}


def group(g: str) -> str:
    if "success" in g:
        return next(v for k, v in (("CASMI 2022", "CASMI 2022 transfer"), ("CASMI 2017", "CASMI 2017"), ("Enveda", "Enveda")) if g.startswith(k))
    return next(v for k, v in GROUPS.items() if g.startswith(k))


def within(t: pd.DataFrame, row) -> dict:
    g = t[(t.formula_key == row.formula_key) & t.shortlisted]
    out = {"n_isomers_shortlisted": len(g)}
    for k in ("raw_cosine", "raw_glacier", "fragment", "analogue", "prior"):
        name = "within_" + k.replace("raw_", "")
        if not row.shortlisted or not np.isfinite(row[k]):
            out[name] = np.nan
            continue
        out[name] = int((g[k].fillna(-np.inf) > row[k]).sum()) + 1
    return out


def representation() -> pd.DataFrame:
    """Per dataset: the answers' candidate rows with a formal charge, or whose RDKit canonical tautomer has more aromatic
    atoms than the stored SMILES (a keto or other non-aromatic form), and their places."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    places = pd.read_csv(CASES / "places.csv")
    rows = []
    for ds in ("casmi2022_transfer", "casmi2017", "enveda_natural_products"):
        rec = json.loads((Path({"enveda_natural_products": "/home/dean/mass-spec/build/evaluation_runs/enveda_natural_products/up_to_3_spectra/"
                                                          "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_nolib"}
                               .get(ds, f"/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/{ds}/up_to_3_spectra/"
                                        "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"))
                          / "record.json").read_text())
        cand = Path(rec["input"]["candidates"])
        cand = (cand if cand.is_absolute() else Path("/home/dean/mass-spec") / cand) / "candidates.parquet"
        p = places[places.dataset == ds].dropna(subset=["answer_key"])
        c = pq.read_table(cand, columns=["molecule_id", "key", "smiles"]).to_pandas()
        c = c.merge(p[["molecule_id", "answer_key", "place"]].rename(columns={"answer_key": "key"}), on=["molecule_id", "key"])
        for r in c.itertuples():
            m = Chem.MolFromSmiles(r.smiles)
            if m is None:
                rows.append({"dataset": ds, "molecule_id": r.molecule_id, "charged": None, "non_aromatic_tautomer": None, "place": r.place})
                continue
            charged = any(a.GetFormalCharge() != 0 for a in m.GetAtoms()) and Chem.GetFormalCharge(m) != 0
            try:
                t = te.Canonicalize(m)
                more = sum(a.GetIsAromatic() for a in t.GetAtoms()) > sum(a.GetIsAromatic() for a in m.GetAtoms())
            except Exception:  # noqa: BLE001
                more = None
            rows.append({"dataset": ds, "molecule_id": r.molecule_id, "charged": charged, "non_aromatic_tautomer": more, "place": r.place})
    return pd.DataFrame(rows)


def main():
    s = pd.read_csv(CASES / "sample.csv")
    f = pd.read_csv(CASES / "features.csv")
    reading = pd.read_csv(PAGE_DIR / "cases_reading.txt", sep="|")
    d = s.merge(f[["case"] + [c for c in f.columns if c not in s.columns]], on="case").merge(reading, on="case", how="left")
    extra = []
    for ds in d.dataset.unique():
        ids = sorted(set(d[d.dataset == ds].molecule_id))
        t = pq.read_table(CASES / ds / "all.parquet", filters=[("molecule_id", "in", ids)]).to_pandas()
        for r in d[d.dataset == ds].itertuples():
            tm = t[t.molecule_id == r.molecule_id]
            ans = tm[tm.key == r.answer_key].iloc[0]
            e = {"case": r.case, **within(tm, ans)}
            other = tm[tm.place == (1 if r.role == "failure" else 2)]
            if len(other):
                o = other.iloc[0]
                e["other_key"] = o.key
                e["other_same_formula"] = bool(o.formula_key == ans.formula_key)
                e["other_annotated"] = bool(o.annotated)
            extra.append(e)
    d = d.merge(pd.DataFrame(extra), on="case")
    d["kind"] = d.case.map(KIND)
    d["subkind"] = d.case.map(SUBKIND)
    d["avoidable"] = d.kind.map(AVOIDABLE)
    d["evidence_clear"] = d.case.isin(CLEAR)
    fail = d.role == "failure"
    dcols = [f"d_{k}" for k in COLS]
    d.loc[fail, "pushed_most_by"] = d.loc[fail, dcols].idxmax(axis=1).str.slice(2).map(NAMES)
    d.loc[fail, "near_tie"] = d.loc[fail, "d_score"].abs() < 0.5
    d["stratum"] = d.group.map(group)
    best = d[["within_cosine", "within_glacier"]].min(axis=1)
    d["spectral_models_first"] = best == 1

    lib = CASES / "library.csv"  # cases_library.py, run after a first pass of this script (it reads cases.csv's keys)
    if lib.exists():
        lb = pd.read_csv(lib)
        lb["who"] = lb.who.replace({"place 2": "other", "winner": "other"})
        lb = lb.pivot_table(index="case", columns="who", values="library_cosine", aggfunc="first").add_prefix("library_cosine_")
        d = d.merge(lb, left_on="case", right_index=True, how="left")
    for col in ("library_cosine_answer", "library_cosine_other"):
        if col not in d:
            d[col] = np.nan
    keep = ["dataset", "molecule_id", "case", "role", "stratum", "group", "place", "n_candidates", "n_isomers", "answer_shortlisted", "trained_on",
            "pubchem_only", "answer_key", "other_key", "other_same_formula", "other_annotated", "tanimoto", "mcs_atoms", "heavy_atoms", "adducts",
            "n_peaks", "d_score", *dcols, "margin_over_second", "within_cosine", "within_glacier", "within_fragment", "within_analogue",
            "within_prior", "n_isomers_shortlisted", "spectral_models_first", "library_cosine_answer", "library_cosine_other", "explained_answer", "explained_winner", "kind", "subkind", "avoidable",
            "evidence_clear", "pushed_most_by", "near_tie", "relation", "evidence", "pushed_by"]
    d[keep].to_csv(PAGE_DIR / "cases.csv", index=False)

    F = d[fail]
    print("## kinds per stratum")
    order = ["CASMI 2022 annotated", "CASMI 2022 PubChem-only", "CASMI 2017", "Enveda"]
    tab = pd.crosstab(F.kind.map(KINDS), F.stratum).reindex(columns=order, fill_value=0)
    tab["all"] = tab.sum(axis=1)
    print(tab.to_string())
    # weighted to the failures' own mix of places: each case stands for (failures of its pool) / (cases drawn from it)
    places = pd.read_csv(CASES / "places.csv")
    pool = {}
    for g, h in F.groupby("group"):
        ds = h.dataset.iloc[0]
        p = places[places.dataset == ds]
        if g.startswith("CASMI 2022"):
            p = p[~p.trained_on & p.reachable & p.no_reference_left & (p.pubchem_only == ("PubChem-only" in g))]
        elif g.startswith("CASMI 2017"):
            p = p[~p.trained_on]
        p = p[p.place.notna() & (p.place > 1)]
        p = p[p.place <= 25] if g.endswith("places 2 to 25") else p[p.place > 25]
        pool[g] = len(p) / len(h)
    F = F.assign(weight=F.group.map(pool))
    w = F.pivot_table(index="kind", columns="stratum", values="weight", aggfunc="sum", fill_value=0)
    w = (w / w.sum()).reindex(columns=order).round(2)
    print("\n## kinds per stratum, weighted to the failures' mix of places (share of the stratum's failures)")
    print(w.to_string())
    print("  pools (failures per case drawn):", {k: round(v, 2) for k, v in pool.items()})
    print("\n## sub-kinds"); print(F.subkind.value_counts().to_string())
    print("\n## the term that pushed the winner up most, per kind")
    print(pd.crosstab(F.kind, F.pushed_most_by).to_string())
    print("\n## near ties (|winner - answer| < 0.5) per kind"); print(F.groupby("kind").near_tie.agg(["sum", "count"]).to_string())
    print("\n## the winner (failures) or place 2 (successes): same formula, annotated")
    print(d.groupby("role")[["other_same_formula", "other_annotated"]].mean().round(2).to_string())
    print("\n## failures vs successes: medians")
    for c in ("tanimoto", "d_score", "margin_over_second", "within_cosine", "within_glacier", "within_analogue", "within_prior", "n_peaks",
              "explained_answer"):
        print(f"  {c:20s} failures {F[c].median():8.3f}   successes {d[~fail][c].median():8.3f}")
    print("\n  spectral models first (the ranker's cosine or GLACIER puts the answer first among its formula's shortlisted isomers): "
          f"failures {int(F.spectral_models_first.sum())} of {len(F)}, successes {int(d[~fail].spectral_models_first.sum())} of {int((~fail).sum())}")
    print(F.groupby("kind").spectral_models_first.agg(["sum", "count"]).to_string())
    print("\n## the answer's place among its formula's shortlisted isomers, per term (median; failures by kind, then successes)")
    print(d.groupby(d.kind.fillna("success"))[["within_cosine", "within_glacier", "within_fragment", "within_analogue", "within_prior"]].median().to_string())
    print("\n## avoidable"); print(F.avoidable.value_counts().to_string()); print(f"  clear evidence: {sorted(F[F.evidence_clear].case)}")
    both = d[d.library_cosine_answer.notna() | d.library_cosine_other.notna()]
    print("\n## library cosines (the query's twins hidden): answer, winner or place 2")
    print(both[["case", "kind", "library_cosine_answer", "library_cosine_other"]].round(3).to_string(index=False))

    print("\n## representation of the answers' candidate rows (all molecules of the three datasets)")
    rep = representation()
    rep.to_csv(CASES / "representation.csv", index=False)
    for ds, g in rep.groupby("dataset"):
        bad = g.charged.fillna(False) | g.non_aromatic_tautomer.fillna(False)
        mrr = lambda x: float((1.0 / x.where(x <= 25)).fillna(0).mean()) if len(x) else float("nan")  # noqa: E731
        print(f"  {ds}: {len(g)} answers among the candidates; charged {int(g.charged.fillna(False).sum())}, "
              f"non-aromatic tautomer {int(g.non_aromatic_tautomer.fillna(False).sum())}; "
              f"MRR@25 of those {mrr(g[bad].place):.3f} (n {int(bad.sum())}) against the others {mrr(g[~bad].place):.3f} (n {int((~bad).sum())})")


if __name__ == "__main__":
    main()
