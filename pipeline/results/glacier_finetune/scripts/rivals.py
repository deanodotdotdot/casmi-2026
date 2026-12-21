"""Same-formula rivals for the fine-tune's contrastive loss: for each molecule of the training table, other
structures of its formula.

  .venv/bin/python -I pipeline/results/glacier_finetune/scripts/rivals.py [--processes 4]

The rivals come from two lists: the training table's own molecules, and the annotated structures without a library
spectrum (build/glacier/structures.parquet, 831,511; the list the ranker's simulated training spectra were made from).
A rival is used as a structure only: it has no spectrum here. Left out as rivals: every answer of the six evaluation
datasets that the ranker never saw (so that no external-check answer is trained on, even as a negative), and the keys
of legacy-pipeline/benchmark/frozen/exclude_keys.txt and exclude_alias_keys.txt.

Writes build/glacier_finetune/table/rivals.parquet: formula, smiles (GLACIER's canonical form), molecule_key, source.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.paths import INPUTS, OUT  # noqa: E402
from table import TABLE, excluded  # noqa: E402

STRUCTURES = INPUTS / "glacier" / "structures.parquet"
MAX_HEAVY = 70


def _formula(smiles: list) -> list:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from pipeline.glacier._chem import normalize_smiles
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        c = normalize_smiles(s)
        if c is None:
            out.append((None, None))
            continue
        m = Chem.MolFromSmiles(c)
        out.append((c, CalcMolFormula(m)) if m.GetNumAtoms() <= MAX_HEAVY and Chem.GetFormalCharge(m) == 0 else (None, None))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()
    import pandas as pd
    import evaluate as E
    t0 = time.time()
    ex = excluded()
    mol = pd.read_parquet(E.MOLECULES)
    for ds in sorted(set(mol.source_dataset)):
        c = pd.read_parquet(E.CAPTURE / ds / "candidates.parquet", columns=["molecule_id", "key", "is_answer"])
        ex |= set(c.key[c.is_answer & c.molecule_id.isin(set(mol.molecule_id[(mol.source_dataset == ds) & ~mol.trained_on.astype(bool)]))])
    train = pd.read_parquet(TABLE / "spectra.parquet", columns=["molecule_key", "smiles"]).drop_duplicates("molecule_key").assign(source="training table")
    st = pd.read_parquet(STRUCTURES, columns=["molecule_key", "smiles"]).assign(source="annotated structures")
    both = pd.concat([train, st[~st.molecule_key.isin(set(train.molecule_key))]], ignore_index=True)
    both = both[~both.molecule_key.isin(ex)].reset_index(drop=True)
    parts = [both.smiles.iloc[i:i + 2000].tolist() for i in range(0, len(both), 2000)]
    with mp.Pool(args.processes) as pool:
        res = [r for part in pool.imap(_formula, parts) for r in part]
    both["smiles"], both["formula"] = [r[0] for r in res], [r[1] for r in res]
    both = both[both.formula.notna()]
    trained = set(both.formula[both.source == "training table"])
    both = both[both.formula.isin(trained)]
    size = both.groupby("formula").size()
    both = both[both.formula.map(size) >= 2].sort_values(["formula", "molecule_key"]).reset_index(drop=True)
    both.to_parquet(TABLE / "rivals.parquet", index=False)
    n_train = int((both.source == "training table").sum())
    record = {"structures": int(len(both)), "formulas": int(both.formula.nunique()), "training_molecules_with_a_rival": n_train,
              "training_molecules": int(len(train)), "left_out_keys": len(ex), "seconds": round(time.time() - t0, 1)}
    (TABLE / "rivals.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
