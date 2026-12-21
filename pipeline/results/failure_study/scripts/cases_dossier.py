"""One readable record per sampled case of the case reading (cases_sample.py's sample.csv), from the capture re-runs
(cases_capture.py): the answer, the first-placed candidate and the candidates between them (when the answer is in
places 2 to 6) as SMILES with formula, Tanimoto similarity, maximum common substructure and compound class; the query's
spectra with their strongest peaks, the neutral loss of each from the precursor (with its formula) and which of the
two structures explains the peak by a bond cut (fragments.py, the fragment term's own machinery); and each term's value
for the answer and the winner, with the answer's place among its formula's shortlisted isomers by each term.

  .venv/bin/python -I pipeline/results/failure_study/scripts/cases_dossier.py

Writes build/failure_study/cases/dossiers/<case>.txt and build/failure_study/cases/features.csv (one row per case).
COCONUT's classes (ClassyFire and NPClassifier columns of data/coconut/coconut_csv-10-2026.csv, read with pandas as
data) are read once into build/failure_study/cases/coconut_classes.parquet for the keys the records need.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdFMCS, rdMolDescriptors  # noqa: E402

from pipeline.isomer_rank import fragments as FR  # noqa: E402

RDLogger.DisableLog("rdApp.*")
CASES = ROOT / "build" / "failure_study" / "cases"
COCONUT = Path("/home/dean/mass-spec/data/coconut/coconut_csv-10-2026.csv")
MAIN = Path("/home/dean/mass-spec")
SAVED = {  # the saved runs (cases_capture.py's)
    "casmi2022_transfer": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2022_transfer/up_to_3_spectra/"
                               "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "casmi2017": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2017/up_to_3_spectra/"
                      "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "enveda_natural_products": Path("/home/dean/mass-spec/build/evaluation_runs/enveda_natural_products/up_to_3_spectra/"
                                    "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_nolib"),
}
MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.97207100, "P": 30.97376163, "Cl": 34.96885268,
        "Br": 78.9183371, "F": 18.99840322, "I": 126.904473, "Si": 27.9769265}
NAMED_LOSSES = {"H2O": "water", "CO": "CO", "CO2": "CO2", "CH3": "methyl radical", "CH4O": "methanol", "C2H2O": "ketene (acetyl)", "C6H10O5": "hexose",
                "C6H10O4": "deoxyhexose", "C5H8O4": "pentose", "C6H8O6": "glucuronic acid", "C6H12O6": "hexose + water", "NH3": "ammonia",
                "CH2O2": "formic acid", "C9H6O2": "coumaroyl", "C9H6O3": "caffeoyl", "C10H8O3": "feruloyl", "C7H4O4": "galloyl",
                "C3H2O3": "malonyl", "C12H20O10": "two hexoses", "C12H20O9": "hexose + deoxyhexose", "C2H4O2": "acetic acid", "H2": "H2",
                "C2H4": "ethylene", "C3H6": "propene", "C4H8": "butene", "C5H8": "isoprene unit", "CH2O": "formaldehyde", "C2H6O": "ethanol",
                "HCN": "HCN", "CH5N": "methylamine", "C2H7N": "dimethylamine", "C3H9N": "trimethylamine", "H3PO4": "phosphoric acid",
                "SO3": "SO3", "C11H18O9": "hexose + pentose", "C6H6O": "phenol", "C7H6O2": "benzoic acid"}
CLASS_SMARTS = {
    "flavone/flavonol": "O=c1cc(-c2ccccc2)oc2ccccc12",
    "flavonol": "O=c1c(O)c(-c2ccccc2)oc2ccccc12",
    "isoflavone": "O=c1c(-c2ccccc2)coc2ccccc12",
    "flavanone": "O=C1CC(c2ccccc2)Oc2ccccc12",
    "flavan": "C1CC(c2ccccc2)Oc2ccccc12",
    "aurone/chalcone": "O=C(C=Cc1ccccc1)c1ccccc1",
    "coumarin": "O=c1ccc2ccccc2o1",
    "chromone": "O=c1ccoc2ccccc12",
    "xanthone": "O=c1c2ccccc2oc2ccccc12",
    "anthraquinone": "O=C1c2ccccc2C(=O)c2ccccc12",
    "indole": "c1ccc2[nH]ccc2c1",
    "quinoline/isoquinoline": "c1ccc2ncccc2c1",
    "cinnamoyl ester/amide": "O=C([O,N])C=Cc1ccccc1",
    "benzoyl ester": "O=C(O[#6])c1ccccc1",
    "gamma-lactone": "O=C1CCCO1",
    "alpha-methylene lactone": "C=C1CCOC1=O",
    "peptide bond": "[NX3][CX4][CX3](=O)[NX3][CX4]",
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "long chain": "[CH2][CH2][CH2][CH2][CH2][CH2][CH2]",
    "quaternary/tertiary amine": "[NX3,NX4+;!$(N-C=O);!$(N-S=O);!a]",
    "basic N (alkaloid-like)": "[NX3;!$(N-C=[O,S,N]);!$(N-a);!$(N-S)]",
    "methoxy aromatic": "COc",
    "methylenedioxy": "c1cc2OCOc2cc1",
    "epoxide": "C1OC1",
}
_PAT = {k: Chem.MolFromSmarts(v) for k, v in CLASS_SMARTS.items()}


def formula_of(m) -> str:
    return rdMolDescriptors.CalcMolFormula(m)


def composition(f: str) -> dict:
    import re
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el:
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def loss_formula(mass: float, comp: dict, tol: float) -> str | None:
    """The sub-formula of the molecule (comp, H excepted) whose monoisotopic mass is within tol of `mass`, the best
    one; None when none."""
    if mass < 1.5:
        return None
    best = None
    els = [e for e in ("C", "N", "O", "S", "P", "Cl") if comp.get(e)]
    ranges = [range(comp.get(e, 0) + 1) for e in els]
    import itertools
    for counts in itertools.product(*ranges):
        m = sum(MASS[e] * n for e, n in zip(els, counts))
        if m > mass + tol:
            continue
        h = round((mass - m) / MASS["H"])
        if h < 0 or h > comp.get("H", 0) + 2:
            continue
        err = abs(m + h * MASS["H"] - mass)
        if err <= tol and (best is None or err < best[0]):
            best = (err, dict(zip(els, counts)), h)
    if best is None:
        return None
    _, c, h = best
    s = ""
    for e in ("C",):
        if c.get(e):
            s += e + (str(c[e]) if c[e] > 1 else "")
    if h:
        s += "H" + (str(h) if h > 1 else "")
    for e in ("Cl", "N", "O", "P", "S"):
        if c.get(e):
            s += e + (str(c[e]) if c[e] > 1 else "")
    return s


def class_hints(m) -> list[str]:
    hints = [k for k, p in _PAT.items() if p is not None and m.HasSubstructMatch(p)]
    ri = m.GetRingInfo()
    n_alicyclic_carbo = rdMolDescriptors.CalcNumAliphaticCarbocycles(m)
    n_sugar = 0
    st = FR.structure(Chem.MolToSmiles(m))
    if st is not None:
        g = dict(zip(FR.GROUPS, st.groups))
        sug = {k: int(g[k]) for k in FR.SUGAR_RESIDUES if g.get(k)}
        n_sugar = sum(sug.values())
        if sug:
            hints.append("glycoside (" + ", ".join(f"{v} {k}" for k, v in sug.items()) + ")")
    if n_alicyclic_carbo >= 4:
        hints.append(f"{n_alicyclic_carbo} alicyclic carbocycles (steroid/triterpenoid-like)")
    elif n_alicyclic_carbo >= 2 and rdMolDescriptors.CalcNumAromaticRings(m) == 0:
        hints.append(f"{n_alicyclic_carbo} alicyclic carbocycles, no aromatic ring (terpenoid-like)")
    hints.append(f"rings {ri.NumRings()} (aromatic {rdMolDescriptors.CalcNumAromaticRings(m)}), N {sum(a.GetSymbol() == 'N' for a in m.GetAtoms())}, "
                 f"stereocentres {len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))}, "
                 f"logP {Descriptors.MolLogP(m):.1f}")
    return hints


def fp(m):
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)


def mcs(a, b) -> tuple[int, str]:
    r = rdFMCS.FindMCS([a, b], timeout=10, ringMatchesRingOnly=True, completeRingsOnly=True, matchValences=False,
                       atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareOrder)
    return r.numAtoms, r.smartsString


def coconut_classes(keys: set) -> pd.DataFrame:
    path = CASES / "coconut_classes.parquet"
    asked = CASES / "coconut_classes_asked.txt"
    if path.exists() and asked.exists() and keys <= set(asked.read_text().split()):
        return pd.read_parquet(path)
    cols = ["standard_inchi_key", "name", "chemical_super_class", "chemical_class", "chemical_sub_class", "np_classifier_pathway",
            "np_classifier_superclass", "np_classifier_class", "organisms"]
    out = []
    for chunk in pd.read_csv(COCONUT, usecols=cols, dtype=str, keep_default_na=False, chunksize=200_000):
        chunk["key"] = chunk.standard_inchi_key.str.slice(0, 14)
        out.append(chunk[chunk.key.isin(keys)])
    t = pd.concat(out).drop(columns=["standard_inchi_key"])
    t["organisms"] = t.organisms.str.slice(0, 120)
    t = t.groupby("key").first().reset_index()
    t.to_parquet(path, index=False)
    asked.write_text("\n".join(sorted(keys)))
    return t


def spectra_of(ds: str, ids: set) -> pd.DataFrame:
    rec = json.loads((SAVED[ds] / "record.json").read_text())
    p = Path(rec["input"]["spectra"])
    p = p if p.is_absolute() else MAIN / p
    t = pq.read_table(p)
    t = t.filter(pc.is_in(t.column("molecule_id"), value_set=pa.array(sorted(ids), pa.large_string())))
    return t.to_pandas()


def candidates_smiles(ds: str, ids: set) -> pd.DataFrame:
    rec = json.loads((SAVED[ds] / "record.json").read_text())
    p = Path(rec["input"]["candidates"])
    p = (p if p.is_absolute() else MAIN / p) / "candidates.parquet"
    t = pq.read_table(p, columns=["molecule_id", "key", "smiles"], filters=[("molecule_id", "in", sorted(ids))])
    return t.to_pandas()


TERMS = ("prior", "formula", "spectral", "simulated", "fragment", "analogue")
RAW = ("raw_cosine", "raw_glacier", "raw_frag", "raw_loss", "raw_ana")


def describe(m, row, cls: dict) -> list[str]:
    f = formula_of(m)
    L = [f"    SMILES   {Chem.MolToSmiles(m)}",
         f"    formula  {f}   mass {Descriptors.ExactMolWt(m):.4f}   key {row.key}   formula rank {row.formula_rank}"]
    c = cls.get(row.key)
    if c is not None:
        L.append(f"    COCONUT  {c['name'][:90]} | ClassyFire {c['chemical_super_class']} > {c['chemical_class']} > {c['chemical_sub_class']} | "
                 f"NPClassifier {c['np_classifier_pathway']} > {c['np_classifier_superclass']} > {c['np_classifier_class']}")
        if c["organisms"]:
            L.append(f"    organisms {c['organisms']}")
    L.append(f"    flags    annotated {bool(row.annotated)}, COCONUT or taxonomy {bool(row.coconut_or_taxonomy)}, obtainable {bool(row.obtainable)}, "
             f"PubMed {int(row.pmid_count)}, patents {int(row.patent_count)}, taxa {int(row.n_taxa)}, NP-likeness {row.np_likeness:.2f}, "
             f"sources {','.join(k for k in ('in_coconut', 'in_taxonomy', 'in_pathway', 'in_pubchemlite', 'in_chebi', 'in_norman', 'hmdb', 'kegg', 'drugbank', 'lipidmaps') if getattr(row, k, False))}")
    L.append("    hints    " + "; ".join(class_hints(m)))
    return L


def within_formula(t: pd.DataFrame, row) -> str:
    """The row's place among the shortlisted candidates of its formula by each raw term (1 best), and their number."""
    g = t[(t.formula_key == row.formula_key) & t.shortlisted]
    if not row.shortlisted:
        return f"not shortlisted ({len(g)} shortlisted isomers of its formula)"
    out = []
    for k in ("raw_cosine", "raw_glacier", "fragment", "analogue", "prior", "score"):
        if not np.isfinite(row[k]):
            out.append(f"{k.replace('raw_', '')} n/a")
            continue
        v = g[k].fillna(-np.inf)
        out.append(f"{k.replace('raw_', '')} {int((v > row[k]).sum()) + 1}")
    return f"among {len(g)} shortlisted isomers of its formula: " + ", ".join(out)


def spectrum_lines(sp_row, comp: dict, sa, sw) -> tuple[list[str], dict]:
    mz = np.asarray(sp_row.ms2_mzs, float)
    it = np.asarray(sp_row.ms2_normalized_intensities, float)
    prec = float(sp_row.precursor_mz)
    add = sp_row.adduct
    ce = sp_row.collision_energy_ev
    ce = "/".join(f"{x:g}" for x in ce) if ce is not None and len(ce) else str(sp_row.collision_energy_orig)
    L = [f"  spectrum {sp_row.spectrum_id}: {add}, precursor {prec:.4f}, {sp_row.instrument_type}, energy {ce}, {len(mz)} peaks"]
    feat = {}
    usable = FR.spectrum_of(mz, it, prec, add)
    E = None
    if usable is not None and sa is not None and sw is not None:
        E = FR.explain([sa, sw], usable)
        w = usable.w
        feat = {"explained_answer": float((w * (E[0] > 0)).sum()), "explained_winner": float((w * (E[1] > 0)).sum()),
                "only_answer": float((w * ((E[0] > 0) & (E[1] == 0))).sum()), "only_winner": float((w * ((E[1] > 0) & (E[0] == 0))).sum())}
        L.append(f"    bond-cut explained intensity share (sqrt-weighted, peaks >= 1 % below the precursor): answer {feat['explained_answer']:.2f}, "
                 f"winner {feat['explained_winner']:.2f}; explained by the answer only {feat['only_answer']:.2f}, by the winner only {feat['only_winner']:.2f}")
    # the strongest peaks
    o = np.argsort(-it)[:14]
    tol = max(0.005, 10e-6 * prec)
    ref = float(usable.refs[-1]) if usable is not None else prec  # [M+NH4]+, the formate and the chloride adducts: losses from [M+H]+ or [M-H]-
    if ref != prec:
        L.append(f"    losses below are from the ion at {ref:.4f} (the precursor less the adduct's NH3, HCOOH or HCl)")
    from clean.adducts import ADDUCTS
    a = ADDUCTS.get(add)
    for k in sorted(o, key=lambda i: -mz[i]):
        loss = ref - mz[k]
        lf = loss_formula(loss, comp, tol) if loss > 1.5 else None
        name = NAMED_LOSSES.get(lf, "") if lf else ""
        ex = ""
        if E is not None:
            j = np.where(np.abs(usable.mz - mz[k]) < 1e-6)[0]
            if len(j):
                ex = ("A" if E[0, j[0]] > 0 else "-") + ("W" if E[1, j[0]] > 0 else "-")
            else:
                ex = "  "
        L.append(f"    {mz[k]:10.4f}  {100 * it[k] / it.max():5.1f} %  {ex:2s}  loss {loss:9.4f} {lf or ('(precursor)' if abs(loss) < 0.02 else '?')} {name}")
    return L, feat


def main():
    s = pd.read_csv(CASES / "sample.csv")
    (CASES / "dossiers").mkdir(exist_ok=True)
    feats = []
    tables, smiles, spectra = {}, {}, {}
    for ds in s.dataset.unique():
        ids = set(s[s.dataset == ds].molecule_id)
        t = pq.read_table(CASES / ds / "all.parquet", filters=[("molecule_id", "in", sorted(ids))]).to_pandas()
        tables[ds] = t
        smiles[ds] = candidates_smiles(ds, ids)
        spectra[ds] = spectra_of(ds, ids)
    # the rows each record shows
    shown = {}
    for r in s.itertuples():
        t = tables[r.dataset]
        t = t[t.molecule_id == r.molecule_id]
        ans = t[t.key == r.answer_key].iloc[0]
        first = t[t.place == 1].iloc[0]
        between = t[(t.place > 1) & (t.place < ans.place)].sort_values("place") if ans.place <= 6 else t.iloc[0:0]
        top = t[t.place <= 5].sort_values("place")
        shown[r.case] = (t, ans, first, between, top)
    keys = set()
    for t, ans, first, between, top in shown.values():
        keys |= {ans.key, first.key, *between.key, *top.key}
    cls = coconut_classes(keys).set_index("key").to_dict("index")
    for r in s.itertuples():
        t, ans, first, between, top = shown[r.case]
        sm = smiles[r.dataset]
        sm = sm[sm.molecule_id == r.molecule_id].set_index("key").smiles
        ma = Chem.MolFromSmiles(sm[ans.key])
        L = [f"CASE {r.case}  {r.dataset}  {r.molecule_id}  [{r.group}]",
             f"  the answer's place {int(ans.place)} of {len(t)} candidates; its formula has {r.n_isomers} candidates; shortlisted {bool(ans.shortlisted)}; "
             f"trained_on {r.trained_on}, PubChem-only answer {r.pubchem_only}, no reference left {r.no_reference_left}", ""]
        f_row = {"case": r.case, "dataset": r.dataset, "molecule_id": r.molecule_id, "role": r.role, "group": r.group, "place": int(ans.place),
                 "n_candidates": len(t), "n_isomers": r.n_isomers, "answer_shortlisted": bool(ans.shortlisted)}
        L.append(f"  ANSWER (place {int(ans.place)})")
        L += describe(ma, ans, cls)
        L.append("    " + within_formula(t, ans))
        if r.role == "failure":
            mw = Chem.MolFromSmiles(sm[first.key])
            L.append("  WINNER (place 1)")
            L += describe(mw, first, cls)
            L.append("    " + within_formula(t, first))
            tan = DataStructs.TanimotoSimilarity(fp(ma), fp(mw))
            n_mcs, smarts = mcs(ma, mw)
            same_f = formula_of(ma) == formula_of(mw)
            L.append(f"  SIMILARITY  Tanimoto (Morgan r2, 2048) {tan:.2f}; maximum common substructure {n_mcs} of {ma.GetNumHeavyAtoms()} heavy atoms "
                     f"(complete rings only); same formula {same_f}")
            L.append(f"    MCS {smarts[:300]}")
            f_row.update({"tanimoto": round(tan, 3), "mcs_atoms": n_mcs, "heavy_atoms": ma.GetNumHeavyAtoms(), "same_formula": same_f,
                          "winner_annotated": bool(first.annotated), "answer_annotated": bool(ans.annotated)})
            L.append("  TERMS        answer      winner   winner - answer")
            for k in TERMS + ("score",):
                va, vw = ans[k], first[k]
                va0, vw0 = (0.0 if not np.isfinite(va) else va), (0.0 if not np.isfinite(vw) else vw)
                L.append(f"    {k:10s} {va:9.3f}  {vw:9.3f}  {vw0 - va0:+9.3f}")
                f_row[f"d_{k}"] = round(vw0 - va0, 4)
            L.append("    raw:       " + ", ".join(f"{k.replace('raw_', '')} {ans[k]:.3f}/{first[k]:.3f}" for k in RAW))
            L.append(f"    prior parts (answer/winner): class equal {ans.prior_class_equal:.2f}/{first.prior_class_equal:.2f}, with NP share "
                     f"{ans.prior_class_np:.2f}/{first.prior_class_np:.2f}, with npflag and npobt {ans.prior_class_all:.2f}/{first.prior_class_all:.2f}, "
                     f"lambda*pop {ans.prior_pop:.2f}/{first.prior_pop:.2f}")
            if len(between):
                L.append("  BETWEEN")
                for b in between.itertuples():
                    mb = Chem.MolFromSmiles(sm[b.key])
                    c = cls.get(b.key, {})
                    L.append(f"    place {b.place}: {sm[b.key]}  {formula_of(mb)}  Tanimoto to the answer {DataStructs.TanimotoSimilarity(fp(ma), fp(mb)):.2f}; "
                             f"score {b.score:.2f}; annotated {b.annotated}; {c.get('name', '')[:50]} {c.get('np_classifier_class', '')}")
            sa, sw = FR.structure(sm[ans.key]), FR.structure(sm[first.key])
        else:
            L.append("  THE NEXT FOUR")
            for b in top[top.place > 1].itertuples():
                mb = Chem.MolFromSmiles(sm[b.key])
                c = cls.get(b.key, {})
                L.append(f"    place {b.place}: {sm[b.key]}  {formula_of(mb)}  Tanimoto to the answer {DataStructs.TanimotoSimilarity(fp(ma), fp(mb)):.2f}; "
                         f"score {b.score:.2f} (answer {ans.score:.2f}); annotated {b.annotated}; {c.get('name', '')[:50]} {c.get('np_classifier_class', '')}")
            second = top[top.place == 2]
            if len(second):
                f_row["tanimoto"] = round(DataStructs.TanimotoSimilarity(fp(ma), fp(Chem.MolFromSmiles(sm[second.iloc[0].key]))), 3)
            sa = FR.structure(sm[ans.key])
            sw = FR.structure(sm[second.iloc[0].key]) if len(second) else None
            L.append("    raw (answer): " + ", ".join(f"{k.replace('raw_', '')} {ans[k]:.3f}" for k in RAW))
            if len(second):
                f_row["margin_over_second"] = round(float(ans.score - second.iloc[0].score), 3)
        L.append("  QUERY SPECTRA (A: the answer explains the peak by a bond cut, W: the winner does; for a success W is place 2)")
        sp = spectra[r.dataset]
        comp = composition(formula_of(ma))
        for q in sp[sp.molecule_id == r.molecule_id].itertuples():
            lines, feat = spectrum_lines(q, comp, sa, sw)
            L += lines
            for k, v in feat.items():
                f_row.setdefault(k, []).append(v)
        for k in ("explained_answer", "explained_winner", "only_answer", "only_winner"):
            if k in f_row:
                f_row[k] = round(float(np.mean(f_row[k])), 3)
        f_row["adducts"] = ",".join(sorted(set(sp[sp.molecule_id == r.molecule_id].adduct)))
        f_row["n_peaks"] = int(np.median([len(x) for x in sp[sp.molecule_id == r.molecule_id].ms2_mzs])) if (sp.molecule_id == r.molecule_id).any() else 0
        (CASES / "dossiers" / f"{r.case}.txt").write_text("\n".join(L) + "\n")
        feats.append(f_row)
        print(r.case, "written", flush=True)
    pd.DataFrame(feats).to_csv(CASES / "features.csv", index=False)


if __name__ == "__main__":
    main()
