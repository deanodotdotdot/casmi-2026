"""The case entries of cases.md: per case one table row (the answer and the winner, or for a success place 2, as
SMILES with the Tanimoto similarity, the adducts, the places and the kind) and the reading of cases_reading.txt.
Writes build/failure_study/cases/entries.md, which cases.md holds as its section "The cases".

  .venv/bin/python -I pipeline/results/failure_study/scripts/cases_entries.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

CASES = ROOT / "build" / "failure_study" / "cases"
PAGE_DIR = ROOT / "pipeline" / "results" / "failure_study"
MAIN = Path("/home/dean/mass-spec")
SAVED = {"casmi2022_transfer": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2022_transfer/up_to_3_spectra/"
                                    "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
         "casmi2017": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2017/up_to_3_spectra/"
                           "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
         "enveda_natural_products": MAIN / ("build/evaluation_runs/enveda_natural_products/up_to_3_spectra/"
                                            "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_nolib")}
KIND_SHORT = {"twin": "1 twin", "shared": "2 shared ions only", "outweighed": "3 evidence outweighed", "points_to_winner": "4 points to the winner",
              "bad_structure": "5 non-standard structure"}
SECTIONS = [("CASMI 2022 transfer, annotated answers (never seen by the ranker, no reference spectrum left)", "CASMI 2022 annotated", "failure"),
            ("CASMI 2022 transfer, PubChem-only answers (never seen by the ranker, no reference spectrum left)", "CASMI 2022 PubChem-only", "failure"),
            ("CASMI 2017 (never seen by the ranker)", "CASMI 2017", "failure"),
            ("Enveda natural products", "Enveda", "failure"),
            ("Successes (answer first, at least 20 isomers of its formula among the candidates)", None, "success")]


def main():
    c = pd.read_csv(PAGE_DIR / "cases.csv")
    reading = pd.read_csv(PAGE_DIR / "cases_reading.txt", sep="|").set_index("case")
    names = pd.read_parquet(CASES / "coconut_classes.parquet").set_index("key")
    smiles = {}
    for ds, g in c.groupby("dataset"):
        rec = json.loads((SAVED[ds] / "record.json").read_text())
        p = Path(rec["input"]["candidates"])
        p = (p if p.is_absolute() else MAIN / p) / "candidates.parquet"
        t = pq.read_table(p, columns=["molecule_id", "key", "smiles"], filters=[("molecule_id", "in", sorted(g.molecule_id))]).to_pandas()
        smiles.update({(m, k): s for m, k, s in zip(t.molecule_id, t.key, t.smiles)})

    def name(k):
        if isinstance(k, str) and k in names.index and names.loc[k, "name"]:
            n = str(names.loc[k, "name"])
            return n if len(n) <= 40 and not n.startswith(("DTXSID", "NCGC", "Compound NP", "BRD-", "CNP")) else ""
        return ""

    L = []
    for title, stratum, role in SECTIONS:
        g = c[(c.role == role) & ((c.stratum == stratum) if stratum else True)].sort_values("case")
        L += [f"### {title}", ""]
        if role == "failure":
            L += ["| case | molecule | place | answer | winner (place 1) | Tanimoto | adducts | kind |", "|---|---|---:|---|---|---:|---|---|"]
        else:
            L += ["| case | dataset | molecule | answer (place 1) | place 2 | Tanimoto | margin | adducts |", "|---|---|---|---|---|---:|---:|---|"]
        for r in g.itertuples():
            a = smiles[(r.molecule_id, r.answer_key)]
            o = smiles.get((r.molecule_id, r.other_key), "")
            an, on = name(r.answer_key), name(r.other_key)
            a_cell = (f"{an}: " if an else "") + f"`{a}`"
            o_cell = (f"{on}: " if on else "") + f"`{o}`"
            if role == "failure":
                L.append(f"| {r.case} | `{r.molecule_id}` | {int(r.place)} | {a_cell} | {o_cell} | {r.tanimoto:.2f} | {r.adducts} | {KIND_SHORT[r.kind]} |")
            else:
                L.append(f"| {r.case} | {r.stratum} | `{r.molecule_id}` | {a_cell} | {o_cell} | {r.tanimoto:.2f} | {r.margin_over_second:.2f} | {r.adducts} |")
        L.append("")
        if role == "failure":
            for r in g.itertuples():
                x = reading.loc[r.case]
                L.append(f"- **{r.case}** ({x.relation}; evidence in the spectrum: {x.evidence}; pushed by {x.pushed_by}). {x.reading}")
            L.append("")
    (CASES / "entries.md").write_text("\n".join(L) + "\n")
    print(f"wrote {CASES / 'entries.md'}: {len(c)} cases")


if __name__ == "__main__":
    main()
