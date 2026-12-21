"""Classify the in-scope missing keys of given sources (element, tautomer alias, charge, isotope, radical, formula rules,
real omission). Usage: .venv/bin/python -I pipeline/results/w16_big2_db_coverage/classify_missing.py chembl_37 chebi_2026_12 ..."""
import sys, collections, pandas as pd
sys.path.insert(0, "pipeline/results/w16_big2_db_coverage")
import common as C
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from pipeline.formula import rules
ks = C.KeySet()
TEN = set("C H N O P S F Cl Br I".split())
for s in sys.argv[1:]:
    m = pd.read_parquet(f"build/w16_big2_db_coverage/missing_{s}.parquet")
    m = m[m.band == "missing_in_scope"]
    cnt = collections.Counter(); ex = collections.defaultdict(list)
    for smi, key in zip(m.smiles, m.key):
        mol = Chem.MolFromSmiles(smi)
        if mol is None: cnt["unparsable"] += 1; continue
        els = {a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms()}
        ik = Chem.MolToInchiKey(mol)[:14]
        chg = Chem.GetFormalCharge(mol)
        iso = any(a.GetIsotope() for a in mol.GetAtoms())
        rad = any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        if els - TEN: c = "element_outside_ten"
        elif ik and ks.contains([ik])[0]: c = "plain_ik14_in_index(tautomer/canon)"
        elif rad: c = "radical"
        elif chg != 0: c = "charged_after_neutralise"
        elif iso: c = "isotope_labelled"
        else:
            from rdkit.Chem.rdMolDescriptors import CalcMolFormula
            f = CalcMolFormula(mol)
            cn = rules.parse_formula(f)
            ok = cn is not None and bool(rules.valid(__import__("numpy").asarray(cn))[0])
            c = "fails_formula_rules" if not ok else "true_omission"
        cnt[c] += 1
        if len(ex[c]) < 3: ex[c].append(smi[:90])
    print(s, len(m), dict(cnt.most_common()))
    for k, v in ex.items(): print("  ", k, v)
