"""Stage 1's structures (results/rankers/stab/PREREGISTRATION.md): the pilot's 400 tier-2 molecules and the geometry
check's 50 structures. This script reads the answers (to draw the molecules and find the answer's formula group); the
energies are computed from the structures' SMILES alone (rankers/stab/pilot.py energies), never from the labels.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec .venv/bin/python -I rankers/stab/sample.py

The pilot: tier 2, class 2 (build/merge/rerank_t2.parquet, S4's first 100). Eligible: the answer is among the 100 and at
least one non-answer candidate there has the answer's formula label (predict.scorers.stab.formula_label: molecular
formula with hydrogens and net charge). Seed 0 draws PILOT molecules from the sorted eligible ids. Per molecule the
structures are every answer row with the answer's label (the label of the first answer row in S4's order) and the
first CAP rivals in S4's order.

The geometry check: GEOMETRY_MOLECULES other tier-2 molecules (outside the pilot; seed 1 shuffles the rest), each the
first one whose largest formula group among the 100 has at least GEOMETRY_GROUP members of 300 to 600 Da: that group's
first GEOMETRY_GROUP members in S4's order, answer or not (the labels are not read).

Writes build/rankers/stab/pilot_structures.parquet, build/rankers/stab/geometry_structures.parquet,
results/rankers/stab/pilot_molecules.txt and results/rankers/stab/sample.json.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from labtools.paths import input_path, output_path  # noqa: E402
from predict.scorers.stab import formula_label  # noqa: E402
from rankers.common import POOL, candidate_table, dump, git_commit, log  # noqa: E402

PILOT, SEED, CAP = 400, 0, 10
GEOMETRY_MOLECULES, GEOMETRY_GROUP, GEOMETRY_SEED, GEOMETRY_MASS = 5, 10, 1, (300.0, 600.0)
BUILD = output_path("build/rankers/stab")
RESULTS = output_path("results/rankers/stab")


def smiles_of(keys) -> dict[str, str]:
    """candidate key -> SMILES: the shared key cache (build/rankers/_common/key_smiles.parquet, read only), the pool for
    any key it lacks."""
    keys = set(keys)
    df = pd.read_parquet(input_path("build/rankers/_common/key_smiles.parquet"))
    out = {k: s for k, s in zip(df["molecule_key"], df["smiles"]) if k in keys}
    missing = sorted(keys - set(out))
    if missing:
        t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", missing)]).to_pandas()
        out.update(dict(zip(t.drop_duplicates("molecule_key")["molecule_key"], t.drop_duplicates("molecule_key")["smiles"])))
    if keys - set(out):
        raise ValueError(f"{len(keys - set(out))} keys without SMILES")
    return out


def exact_mass(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    m = Chem.MolFromSmiles(smiles)
    return float("nan") if m is None else float(Descriptors.ExactMolWt(m))


def counts(v) -> dict:
    return {str(k): int(n) for k, n in sorted(pd.Series(v).value_counts().items())}


def main() -> None:
    df = candidate_table(2, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[df["condition"] == "class2"].sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    smiles = smiles_of(df["candidate_key"].unique())
    df["smiles"] = df["candidate_key"].map(smiles)
    with_answer = sorted(df.loc[df["is_answer"], "molecule_id"].unique())
    log(f"tier 2 class 2: {df['molecule_id'].nunique()} molecules, {len(with_answer)} with the answer among the 100")

    # the answer's formula label and its rivals (only rows of the answer's heavy-atom composition can share it)
    first = df[df["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")
    sub = df[df["molecule_id"].isin(set(with_answer)) & (df["composition"].to_numpy() == df["molecule_id"].map(first["composition"]).to_numpy())].copy()
    lab = {s: formula_label(s) for s in sub["smiles"].unique()}
    sub["label"] = sub["smiles"].map(lab)
    ans_label = sub[sub["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")["label"]
    sub["answer_label"] = sub["molecule_id"].map(ans_label)
    same = sub[sub["label"].notna() & (sub["label"] == sub["answer_label"])]
    n_riv = same[~same["is_answer"]].groupby("molecule_id").size()
    n_comp_riv = sub[~sub["is_answer"]].groupby("molecule_id").size()
    eligible = sorted(n_riv[n_riv >= 1].index)
    log(f"eligible (>= 1 rival of the answer's formula and charge): {len(eligible)}")

    rng = np.random.default_rng(SEED)
    pilot = sorted(rng.choice(np.array(eligible, dtype=object), PILOT, replace=False).tolist())
    rows = []
    for mid in pilot:
        g = same[same["molecule_id"] == mid]
        a = g[g["is_answer"]]
        r = g[~g["is_answer"]].head(CAP)
        rows.append(pd.concat([a, r]))
    st = pd.concat(rows).sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    st = st[["molecule_id", "candidate_key", "position", "smiles", "label", "is_answer"]]
    ans = st[st["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")
    meta = pq.read_table(POOL, columns=["molecule_key", "in_coconut"], filters=[("molecule_key", "in", sorted(set(ans["candidate_key"])))]).to_pandas()
    coconut = meta.groupby("molecule_key")["in_coconut"].any()
    st["answer_mass"] = st["molecule_id"].map({m: exact_mass(s) for m, s in ans["smiles"].items()})
    st["answer_coconut"] = st["molecule_id"].map(ans["candidate_key"].map(coconut).fillna(False).astype(bool))
    BUILD.mkdir(parents=True, exist_ok=True)
    st.to_parquet(BUILD / "pilot_structures.parquet", index=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{m}\n" for m in pilot)
    (RESULTS / "pilot_molecules.txt").write_text(text)

    full = same[same["molecule_id"].isin(set(pilot))]
    n_full = full[~full["is_answer"]].groupby("molecule_id").size().reindex(pilot)
    n_cap = st[~st["is_answer"]].groupby("molecule_id").size().reindex(pilot)
    n_ans = st[st["is_answer"]].groupby("molecule_id").size().reindex(pilot)
    other_label_answers = int((sub["is_answer"] & (sub["label"] != sub["answer_label"])).sum())

    # the geometry check's structures: other molecules, labels never read
    rest = [m for m in sorted(df["molecule_id"].unique()) if m not in set(pilot)]
    order = np.random.default_rng(GEOMETRY_SEED).permutation(len(rest))
    geo, geo_mols = [], []
    for i in order:
        mid = rest[i]
        g = df[df["molecule_id"] == mid][["molecule_id", "candidate_key", "position", "smiles"]].copy()
        g["label"] = [formula_label(s) for s in g["smiles"]]
        sizes = g["label"].value_counts()
        if sizes.empty or sizes.iloc[0] < GEOMETRY_GROUP:
            continue
        top = g[g["label"] == sizes.index[0]].head(GEOMETRY_GROUP)
        mass = exact_mass(top["smiles"].iloc[0])
        if not (GEOMETRY_MASS[0] <= mass <= GEOMETRY_MASS[1]):
            continue
        geo.append(top.assign(mass=mass))
        geo_mols.append(mid)
        if len(geo_mols) == GEOMETRY_MOLECULES:
            break
    geo = pd.concat(geo).reset_index(drop=True)
    geo.to_parquet(BUILD / "geometry_structures.parquet", index=False)

    doc = {
        "git_commit": git_commit(), "seed": SEED, "cap": CAP, "pilot": PILOT,
        "table": "build/merge/rerank_t2.parquet (class2, S4's first 100)",
        "molecules_class2": int(df["molecule_id"].nunique()), "molecules_with_answer": len(with_answer),
        "eligible": len(eligible),
        "eligible_by_composition_only": int((n_comp_riv >= 1).sum()),
        "answers_with_another_label": other_label_answers,
        "pilot_molecules_md5": hashlib.md5(text.encode()).hexdigest(),
        "pilot_structures": int(len(st)), "pilot_distinct_smiles": int(st["smiles"].nunique()),
        "answer_rows_per_molecule": counts(n_ans),
        "rivals_uncapped": {"counts": counts(n_full), "mean": round(float(n_full.mean()), 3), "max": int(n_full.max())},
        "rivals_capped": {"counts": counts(n_cap), "mean": round(float(n_cap.mean()), 3)},
        "groups_truncated_by_cap": int((n_full > CAP).sum()),
        "rival_rows_dropped_by_cap": int((n_full - n_cap).sum()),
        "answer_mass_below_348": int((st.drop_duplicates("molecule_id")["answer_mass"] < 348).sum()),
        "answer_coconut": int(st.drop_duplicates("molecule_id")["answer_coconut"].sum()),
        "geometry": {"molecules": geo_mols, "structures": int(len(geo)), "seed": GEOMETRY_SEED,
                     "group": GEOMETRY_GROUP, "mass_range": list(GEOMETRY_MASS),
                     "masses": [round(float(x), 3) for x in geo.drop_duplicates("molecule_id")["mass"]]},
    }
    dump(doc, RESULTS / "sample.json")
    log(f"pilot: {len(pilot)} molecules, {len(st)} structures; geometry: {len(geo)} structures")


if __name__ == "__main__":
    main()
