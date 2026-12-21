"""Global splits: one assignment per identity group across every dataset, source groups, scaffold groups.

Molecule folds: identity groups holding a case of an external-check dataset (the CASMI collections) are assigned
`external_check` and stay outside routine fitting everywhere they occur. The others are dealt to five folds in
sha256(seed|group) order, each to the fold with the fewest groups of its stratum (primary dataset, primary source
study, mass band, structure availability), then the fewest groups overall, then the lowest index. Every case, alias,
copy and spectrum of a group inherits that fold.

Scaffolds: RDKit's Murcko scaffold of each accepted answer (stereo-free normalized SMILES; no ring -> 'acyclic', one
conservative group). Identity groups sharing a scaffold are connected; connected scaffold groups are never split. Five
scaffold folds are dealt largest group first to the smallest fold; per dataset the result is reported with its
concentration, and a dataset whose largest scaffold group exceeds a fifth of its cases is marked infeasible for
balanced scaffold folds (leave-group-out reads instead).

Source groups: the originating studies of a group's acquisitions in any dataset; the exclusion lists of a
leave-one-source-study-out read hold every identity group with an acquisition in that study, wherever else it occurs.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import pandas as pd

from pipeline.evaluation.identity import UnionFind

EVALUATED = ("enrolled", "enrolled_label_uncertain", "comparison_outside_mass_scope")


def _h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def molecule_folds(groups: pd.DataFrame, common: dict) -> pd.DataFrame:
    """groups: component_id, datasets (';'), primary_dataset, primary_source_study, mass_band, availability.
    Returns component_id -> fold ('0'..'4' or 'external_check') and the stratum used."""
    n = common["n_folds"]
    seed = common["seeds"]["folds"]
    external = set(common["external_check_datasets"])
    out = []
    stratum_counts = defaultdict(lambda: [0] * n)
    totals = [0] * n
    order = sorted(groups.itertuples(index=False), key=lambda r: _h(seed, r.component_id))
    for r in order:
        stratum = f"{r.primary_dataset}|{r.primary_source_study}|{r.mass_band}|{r.availability}"
        if set(r.datasets.split(";")) & external:
            out.append({"component_id": r.component_id, "fold": "external_check", "stratum": stratum})
            continue
        counts = stratum_counts[stratum]
        f = min(range(n), key=lambda i: (counts[i], totals[i], i))
        counts[f] += 1
        totals[f] += 1
        out.append({"component_id": r.component_id, "fold": str(f), "stratum": stratum})
    return pd.DataFrame(out).sort_values("component_id").reset_index(drop=True)


def murcko(smiles: str) -> str | None:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    s = Chem.MolToSmiles(core) if core is not None and core.GetNumAtoms() else ""
    return s or "acyclic"


def scaffold_groups(answers: pd.DataFrame, components: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(component_id -> scaffold_group_id, answer scaffolds). answers: component_id, answer_smiles."""
    uf = UnionFind()
    rows = []
    for comp, smiles in sorted(set(zip(answers["component_id"], answers["answer_smiles"]))):
        if comp not in components:
            continue
        s = murcko(smiles)
        rows.append({"component_id": comp, "answer_smiles": smiles, "scaffold": s})
        uf.union("C:" + comp, "S:" + (s or "unparseable"))
    for comp in components:
        uf.find("C:" + comp)
    roots = {}
    for comp in sorted(components):
        root = uf.find("C:" + comp)
        roots.setdefault(root, []).append(comp)
    # scaffold group id: hash of the smallest scaffold node of the group (stable, not a structure string)
    sg = {}
    members = defaultdict(set)
    for node in uf.parent:
        members[uf.find(node)].add(node)
    for root, nodes in members.items():
        scafs = sorted(x[2:] for x in nodes if x.startswith("S:"))
        gid = "sg-" + _h("scaffold", scafs[0] if scafs else root)[:12]
        acyclic = "acyclic" in scafs
        for x in nodes:
            if x.startswith("C:"):
                sg[x[2:]] = (gid, acyclic, len(scafs))
    table = pd.DataFrame([{"component_id": c, "scaffold_group_id": v[0], "scaffold_group_has_acyclic": v[1], "scaffold_group_n_scaffolds": v[2]}
                          for c, v in sorted(sg.items())])
    return table, pd.DataFrame(rows)


def scaffold_folds(sg: pd.DataFrame, n: int) -> pd.DataFrame:
    """Largest-first assignment of whole scaffold groups to n folds by their development identity groups; identity
    groups held for external checks (fold == 'external_check') get scaffold_fold 'external_check' and do not count."""
    dev = sg[sg["fold"] != "external_check"] if "fold" in sg else sg
    sizes = dev.groupby("scaffold_group_id").size().sort_values(ascending=False)
    order = sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))
    totals = [0] * n
    fold = {}
    for gid, size in order:
        f = min(range(n), key=lambda i: (totals[i], i))
        fold[gid] = str(f)
        totals[f] += size
    out = sg.assign(scaffold_fold=sg["scaffold_group_id"].map(fold))
    if "fold" in sg:
        out.loc[out["fold"] == "external_check", "scaffold_fold"] = "external_check"
    return out


def scaffold_report(cases: pd.DataFrame, n: int) -> dict:
    """Per dataset: number of scaffold groups, concentration, acyclic share, fold sizes and feasibility."""
    out = {}
    for ds, g in cases.groupby("dataset_id"):
        sizes = g.groupby("scaffold_group_id").size().sort_values(ascending=False)
        total = int(len(g))
        top = [int(x) for x in sizes.head(5)]
        acyclic = int(g["scaffold_group_has_acyclic"].sum())
        folds = Counter(g["scaffold_fold"])
        largest = int(sizes.iloc[0]) if len(sizes) else 0
        out[ds] = {"cases": total, "scaffold_groups": int(len(sizes)), "largest_groups": top,
                   "largest_group_share": round(largest / total, 4) if total else None,
                   "cases_in_group_with_acyclic_scaffold": acyclic, "fold_sizes": {str(i): int(folds.get(str(i), 0)) for i in range(n)},
                   "development_cases": int(sum(folds.get(str(i), 0) for i in range(n))),
                   "balanced_five_fold_feasible": (bool(largest <= total / n) if sum(folds.get(str(i), 0) for i in range(n)) else
                                                   "not_applicable_external_check") if total else None,
                   "hhi": round(float(((sizes / total) ** 2).sum()), 4) if total else None}
    return out


def source_groups(acq: pd.DataFrame) -> pd.DataFrame:
    """(component_id, source_study, n_acquisitions) over every acquisition of every dataset."""
    a = acq[acq["component_id"].notna()]
    return (a.groupby(["component_id", "source_study"]).size().rename("n_acquisitions").reset_index()
            .sort_values(["component_id", "source_study"]).reset_index(drop=True))
