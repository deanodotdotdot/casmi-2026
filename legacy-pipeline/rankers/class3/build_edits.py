"""Write the class-3 generator's edit table, predict/class3/edits.json (results/rankers/class3/README.md, "The edit table").

An edit is one biotransformation in one direction: its name, its family (the formula change it makes, e.g. "CH2"), its
direction ("add": the query is the relative plus the group; "remove": the query is the relative minus it), the formula
change and its exact mass, and the sites where it applies, each a reaction SMARTS with one reactant template (RDKit
AllChem.ReactionFromSmarts: unmapped reactant atoms are deleted, unmapped product atoms created, hydrogens recomputed by
sanitisation). The generator (predict/class3/generate.py) applies an edit at every match of every site.

Sources of the list (no site SMARTS is copied from them; every pattern is written here and checked by
tests/test_class3.py: each product changes the relative's formula by exactly the edit's formula, and every "add" site
is undone by its "remove" partner):
  - the brief's biotransformations: methylation CH2, hydroxylation O, methoxylation CH2O, hydrogenation and
    dehydrogenation 2H, hydration and dehydration H2O, acetylation C2H2O, hexose C6H10O5, deoxyhexose C6H10O4, pentose
    C5H8O4, glucuronide C6H8O6, prenyl C5H8, sulfation SO3, carboxylation CO2 (the common mass differences of GNPS
    molecular networking and of phase I/II metabolism, BioTransformer's and MINE's reaction classes, other_data.md 5.8);
  - the conjugations the gnps proxy suggests (benchmark/README.md: bile-acid amides and esters, glycoside esters):
    N-acyl amides of a carboxylic acid with glycine, taurine, the other 19 proteinogenic amino acids and ethanolamine;
    esters of a carboxylic acid with ethanol, ethylene glycol, glycerol and a hexitol; O-acyl esters of an alcohol or
    phenol with the saturated fatty acids C3 to C18 and palmitoleic, oleic and linoleic acid;
  - the plant acylations of glycosides and phenolics: malonyl, benzoyl, galloyl, cinnamoyl, p-coumaroyl, caffeoyl,
    feruloyl, sinapoyl, tigloyl.
Pairs of two edits are made by the generator from the families in PAIR_FAMILIES (the brief's list), never an edit with
its own reverse.

  .venv/bin/python -I rankers/class3/build_edits.py          # writes predict/class3/edits.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "predict" / "class3" / "edits.json"

# family -> (add name, remove name, formula, add sites, remove sites); a site is (name, reaction SMARTS)
HEXOSE = "C1-O-C(-C-O)-C(-O)-C(-O)-C-1-O"
DEOXYHEXOSE = "C1-O-C(-[CH3])-C(-O)-C(-O)-C-1-O"
PENTOPYRANOSE = "C1-O-C-C(-O)-C(-O)-C-1-O"
PENTOFURANOSE = "C1-O-C(-C-O)-C(-O)-C-1-O"
URONIC = "C1-O-C(-C(=O)-O)-C(-O)-C(-O)-C-1-O"
HEXOSE_Q = "[CH1]1-[OX2]-[CH1](-[CH2]-[OX2H1])-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]"
DEOXYHEXOSE_Q = "[CH1]1-[OX2]-[CH1](-[CH3])-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]"
PENTOPYRANOSE_Q = "[CH1]1-[OX2]-[CH2]-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]"
PENTOFURANOSE_Q = "[CH1]1-[OX2]-[CH1](-[CH2]-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]"
URONIC_Q = "[CH1]1-[OX2]-[CH1](-[CX3](=[OX1])-[OX2H1])-[CH1](-[OX2H1])-[CH1](-[OX2H1])-[CH1]-1-[OX2H1]"
OH_ON_C = "[OX2H1:1]-[#6:2]"  # a hydroxyl on carbon: alcohols, phenols, carboxylic acids
OH_NOT_ACID = "[OX2H1:1]-[#6;!$(C=O):2]"  # alcohols and phenols
PRENYL = "C-C=C(-C)-C"
PRENYL_Q = "[CH2]-[CH1]=[CX3](-[CH3])-[CH3]"

CORE = {
    "CH2": ("methylation", "demethylation", {"C": 1, "H": 2},
            [("O-methylation", f"{OH_ON_C}>>[CH3]-[O:1]-[*:2]"),
             ("N-methylation", "[NX3;!H0;!$(N-[S,P]=O):1]>>[CH3]-[N:1]"),
             ("aromatic N-methylation", "[nH:1]>>[n;H0:1]-[CH3]"),
             ("aromatic C-methylation", "[cH:1]>>[c:1]-[CH3]"),
             ("chain elongation", "[CH3:1]-[CH2,OX2:2]>>[CH3]-[CH2:1]-[*:2]")],
            [("O-demethylation", "[CH3]-[OX2:1]-[#6:2]>>[O:1]-[*:2]"),
             ("N-demethylation", "[CH3]-[NX3:1]>>[N:1]"),
             ("aromatic N-demethylation", "[CH3]-[n:1]>>[n;H1:1]"),
             ("aromatic C-demethylation", "[CH3]-[c:1]>>[c:1]"),
             ("chain shortening", "[CH3]-[CH2:1]-[CX4,OX2:2]>>[CH3:1]-[*:2]")]),
    "O": ("hydroxylation", "dehydroxylation", {"O": 1},
          [("aliphatic hydroxylation", "[CX4;!H0;!$(C~[!#6;!#1]):1]>>[C:1]-[OH]"),
           ("aromatic hydroxylation", "[cH:1]>>[c:1]-[OH]"),
           ("epoxidation", "[CX3;!$(C=[!#6]):1]=[CX3;!$(C=[!#6]):2]>>[C:1]1-[C:2]-O-1"),
           ("S-oxidation", "[SX2;$(S(-[#6])-[#6]):1]>>[S:1]=O")],
          [("aliphatic dehydroxylation", "[CX4:1]-[OX2H1]>>[C:1]"),
           ("aromatic dehydroxylation", "[c:1]-[OX2H1]>>[c:1]"),
           ("epoxide reduction", "[CX4:1]1-[CX4:2]-[OX2]-1>>[C:1]=[C:2]"),
           ("sulfoxide reduction", "[SX3;$(S(-[#6])-[#6]):1]=[OX1]>>[S:1]")]),
    "CH2O": ("methoxylation", "demethoxylation", {"C": 1, "H": 2, "O": 1},
             [("aromatic methoxylation", "[cH:1]>>[c:1]-O-[CH3]")],
             [("aromatic demethoxylation", "[c:1]-[OX2]-[CH3]>>[c:1]")]),
    "H2": ("hydrogenation", "dehydrogenation", {"H": 2},
           [("C=C reduction", "[CX3;!$(C=[!#6]):1]=[CX3;!$(C=[!#6]):2]>>[C:1]-[C:2]"),
            ("carbonyl reduction", "[CX3;$(C(=O)-[#6]);!$(C(=O)-[!#6;!#1]):1]=[OX1:2]>>[C:1]-[O:2]")],
           [("C-C desaturation", "[CX4;!H0;!$(C-[!#6;!#1]):1]-[CX4;!H0;!$(C-[!#6;!#1]):2]>>[C:1]=[C:2]"),
            ("alcohol oxidation", "[CX4;!H0;!$(C-[!#6;!#1;!$([OX2H1])]):1]-[OX2H1:2]>>[C:1]=[O:2]")]),
    "H2O": ("hydration", "dehydration", {"H": 2, "O": 1},
            [("C=C hydration", "[CX3;!$(C=[!#6]):1]=[CX3;!$(C=[!#6]):2]>>[C:1](-[OH])-[C:2]")],
            [("alcohol dehydration", "[CX4;!H0:1]-[CX4:2]-[OX2H1]>>[C:1]=[C:2]")]),
    "C2H2O": ("acetylation", "deacetylation", {"C": 2, "H": 2, "O": 1},
              [("O-acetylation", f"{OH_NOT_ACID}>>[CH3]-C(=O)-[O:1]-[*:2]"),
               ("N-acetylation", "[NX3;H2,H1;!$(N-C=[O,S,N]);!$(N-[S,P]=O):1]>>[CH3]-C(=O)-[N:1]")],
              [("O-deacetylation", "[CH3]-[CX3](=[OX1])-[OX2:1]-[#6:2]>>[O:1]-[*:2]"),
               ("N-deacetylation", "[CH3]-[CX3](=[OX1])-[NX3:1]>>[N:1]")]),
    "C6H10O5": ("hexosylation", "dehexosylation", {"C": 6, "H": 10, "O": 5},
                [("O-hexosylation", f"{OH_ON_C}>>[*:2]-[O:1]-{HEXOSE}"),
                 ("C-hexosylation", f"[cH:1]>>[c:1]-{HEXOSE}")],
                [("O-dehexosylation", f"[#6:2]-[OX2:1]-{HEXOSE_Q}>>[*:2]-[O:1]"),
                 ("C-dehexosylation", f"[c:1]-{HEXOSE_Q}>>[c:1]")]),
    "C6H10O4": ("deoxyhexosylation", "dedeoxyhexosylation", {"C": 6, "H": 10, "O": 4},
                [("O-deoxyhexosylation", f"{OH_ON_C}>>[*:2]-[O:1]-{DEOXYHEXOSE}")],
                [("O-dedeoxyhexosylation", f"[#6:2]-[OX2:1]-{DEOXYHEXOSE_Q}>>[*:2]-[O:1]")]),
    "C5H8O4": ("pentosylation", "depentosylation", {"C": 5, "H": 8, "O": 4},
               [("O-pentopyranosylation", f"{OH_ON_C}>>[*:2]-[O:1]-{PENTOPYRANOSE}"),
                ("O-pentofuranosylation", f"{OH_ON_C}>>[*:2]-[O:1]-{PENTOFURANOSE}")],
               [("O-depentopyranosylation", f"[#6:2]-[OX2:1]-{PENTOPYRANOSE_Q}>>[*:2]-[O:1]"),
                ("O-depentofuranosylation", f"[#6:2]-[OX2:1]-{PENTOFURANOSE_Q}>>[*:2]-[O:1]")]),
    "C6H8O6": ("glucuronidation", "deglucuronidation", {"C": 6, "H": 8, "O": 6},
               [("O-glucuronidation", f"{OH_ON_C}>>[*:2]-[O:1]-{URONIC}")],
               [("O-deglucuronidation", f"[#6:2]-[OX2:1]-{URONIC_Q}>>[*:2]-[O:1]")]),
    "C5H8": ("prenylation", "deprenylation", {"C": 5, "H": 8},
             [("aromatic C-prenylation", f"[cH:1]>>[c:1]-{PRENYL}"),
              ("O-prenylation", f"[OX2H1:1]-[c:2]>>[*:2]-[O:1]-{PRENYL}")],
             [("aromatic C-deprenylation", f"[c:1]-{PRENYL_Q}>>[c:1]"),
              ("O-deprenylation", f"[c:2]-[OX2:1]-{PRENYL_Q}>>[*:2]-[O:1]")]),
    "SO3": ("sulfation", "desulfation", {"S": 1, "O": 3},
            [("O-sulfation", f"{OH_NOT_ACID}>>[*:2]-[O:1]-S(=O)(=O)-O")],
            [("O-desulfation", "[#6:2]-[OX2:1]-[SX4](=[OX1])(=[OX1])-[OX2H1]>>[*:2]-[O:1]")]),
    "CO2": ("carboxylation", "decarboxylation", {"C": 1, "O": 2},
            [("aromatic carboxylation", "[cH:1]>>[c:1]-C(=O)-O")],
            [("decarboxylation", "[#6:1]-[CX3](=[OX1])-[OX2H1]>>[*:1]")]),
}
PAIR_FAMILIES = tuple(CORE)  # the brief's list: pairs of two edits are drawn from these families only

# conjugates of a carboxylic acid (the partner's SMILES starts at the atom that bonds to the acyl carbon)
AMIDE_PARTNERS = {
    "glycine": "NCC(=O)O", "taurine": "NCCS(=O)(=O)O", "alanine": "NC(C)C(=O)O", "serine": "NC(CO)C(=O)O",
    "proline": "N1CCCC1C(=O)O", "valine": "NC(C(C)C)C(=O)O", "threonine": "NC(C(C)O)C(=O)O", "cysteine": "NC(CS)C(=O)O",
    "leucine": "NC(CC(C)C)C(=O)O", "isoleucine": "NC(C(C)CC)C(=O)O", "asparagine": "NC(CC(N)=O)C(=O)O",
    "aspartate": "NC(CC(=O)O)C(=O)O", "glutamine": "NC(CCC(N)=O)C(=O)O", "lysine": "NC(CCCCN)C(=O)O",
    "glutamate": "NC(CCC(=O)O)C(=O)O", "methionine": "NC(CCSC)C(=O)O", "histidine": "NC(Cc1cnc[nH]1)C(=O)O",
    "phenylalanine": "NC(Cc1ccccc1)C(=O)O", "arginine": "NC(CCCNC(N)=N)C(=O)O", "tyrosine": "NC(Cc1ccc(O)cc1)C(=O)O",
    "tryptophan": "NC(Cc1c[nH]c2ccccc12)C(=O)O", "ethanolamine": "NCCO",
}
ESTER_PARTNERS = {"ethanol": "OCC", "ethylene glycol": "OCCO", "glycerol": "OCC(O)CO", "hexitol": "OCC(O)C(O)C(O)C(O)CO"}
# acyl groups esterified onto an alcohol or phenol (the acyl's SMILES starts at the carbonyl carbon)
FATTY = {f"C{n}:0": "C(=O)" + "C" * (n - 1) for n in range(3, 19)}
FATTY.update({"C16:1": "C(=O)CCCCCCCC=CCCCCCC", "C18:1": "C(=O)CCCCCCCC=CCCCCCCCC", "C18:2": "C(=O)CCCCCCCC=CCC=CCCCCC"})
PLANT_ACYL = {"malonyl": "C(=O)CC(=O)O", "benzoyl": "C(=O)c1ccccc1", "galloyl": "C(=O)c1cc(O)c(O)c(O)c1", "cinnamoyl": "C(=O)C=Cc1ccccc1",
              "p-coumaroyl": "C(=O)C=Cc1ccc(O)cc1", "caffeoyl": "C(=O)C=Cc1ccc(O)c(O)c1", "feruloyl": "C(=O)C=Cc1ccc(O)c(OC)c1",
              "sinapoyl": "C(=O)C=Cc1cc(OC)c(O)c(OC)c1", "tigloyl": "C(=O)C(C)=CC"}


def _formula(smiles: str, minus: dict | None = None) -> dict:
    from rdkit import Chem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    out: dict = {}
    for a in m.GetAtoms():
        out[a.GetSymbol()] = out.get(a.GetSymbol(), 0) + 1
    for k, v in (minus or {}).items():
        out[k] = out.get(k, 0) - v
    return {k: v for k, v in out.items() if v}


def exact_mass(formula: dict) -> float:
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    return float(sum(n * pt.GetMostCommonIsotopeMass(el) for el, n in formula.items()))


def formula_string(formula: dict) -> str:
    order = ["C", "H"] + sorted(k for k in formula if k not in ("C", "H"))
    return "".join(f"{k}{formula[k] if formula[k] != 1 else ''}" for k in order if formula.get(k))


def query_smarts(smiles: str, attach_h_minus: int = 1) -> str:
    """A SMARTS matching exactly the group drawn by `smiles` as a substituent: every atom with its element, aromaticity
    and total hydrogen count, the first atom (the attachment) with `attach_h_minus` hydrogens fewer than drawn alone."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    hs = [a.GetTotalNumHs() for a in m.GetAtoms()]
    hs[0] -= attach_h_minus
    for a, h in zip(m.GetAtoms(), hs):
        a.SetNumExplicitHs(max(h, 0))
        a.SetNoImplicit(True)
    s = Chem.MolToSmiles(m, allHsExplicit=True, rootedAtAtom=0, canonical=False, kekuleSmiles=False)
    s = re.sub(r"\[([A-Za-z][a-z]?)\]", r"[\1;H0]", s)  # a bracket atom without hydrogens must have none
    return s


def conjugate_edits() -> list[dict]:
    out = []
    for name, p in AMIDE_PARTNERS.items():
        f = _formula(p, {"H": 2, "O": 1})  # acid + partner - H2O
        out.append(edit(f"{name} amide", f"amide:{name}", "add", f, [(f"{name} amidation", f"[CX3:1](=[O:2])-[OX2H1]>>[C:1](=[O:2])-{p}")]))
        out.append(edit(f"{name} amide hydrolysis", f"amide:{name}", "remove", f,
                        [(f"{name} amide hydrolysis", f"[CX3:1](=[O:2])-{query_smarts(p)}>>[C:1](=[O:2])-[OH]")]))
    for name, p in ESTER_PARTNERS.items():
        f = _formula(p, {"H": 2, "O": 1})
        out.append(edit(f"{name} ester", f"ester:{name}", "add", f, [(f"{name} esterification", f"[CX3:1](=[O:2])-[OX2H1]>>[C:1](=[O:2])-{p}")]))
        out.append(edit(f"{name} ester hydrolysis", f"ester:{name}", "remove", f,
                        [(f"{name} ester hydrolysis", f"[CX3:1](=[O:2])-{query_smarts(p)}>>[C:1](=[O:2])-[OH]")]))
    for fam, table in (("fatty acyl", FATTY), ("plant acyl", PLANT_ACYL)):
        for name, acyl in table.items():
            f = _formula(acyl.replace("C(=O)", "C(=O)O", 1), {"H": 2, "O": 1})  # the acid minus H2O
            out.append(edit(f"{name} O-acylation", f"{fam}:{name}", "add", f, [(f"{name} O-acylation", f"{OH_NOT_ACID}>>[*:2]-[O:1]-{acyl}")]))
            q = query_smarts(acyl)  # the carbonyl carbon drawn alone is an aldehyde CH; bonded to the oxygen it has none
            out.append(edit(f"{name} ester hydrolysis", f"{fam}:{name}", "remove", f, [(f"{name} ester hydrolysis", f"[#6:2]-[OX2:1]-{q}>>[*:2]-[O:1]")]))
    return out


def edit(name: str, family: str, direction: str, formula: dict, sites: list) -> dict:
    sign = 1 if direction == "add" else -1
    return {"name": name, "family": family, "direction": direction, "formula": formula_string(formula),
            "mass": round(sign * exact_mass(formula), 6), "sites": [{"site": s, "smarts": sm} for s, sm in sites]}


def build() -> dict:
    edits = []
    for fam, (add, rem, f, add_sites, rem_sites) in CORE.items():
        edits.append(edit(add, fam, "add", f, add_sites))
        edits.append(edit(rem, fam, "remove", f, rem_sites))
    edits += conjugate_edits()
    names = [e["name"] for e in edits]
    if len(set(names)) != len(names):
        raise ValueError("duplicate edit names")
    return {"about": "The class-3 generator's edit table: rankers/class3/build_edits.py writes it; results/rankers/class3/README.md, 'The edit table'.",
            "pair_families": list(PAIR_FAMILIES), "edits": edits}


def main() -> None:
    doc = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(doc['edits'])} edits, {sum(len(e['sites']) for e in doc['edits'])} sites")


if __name__ == "__main__":
    main()
