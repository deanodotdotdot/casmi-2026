import sys, json, re, collections
import pandas as pd, numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def main():
    path = sys.argv[1]; out = sys.argv[2]; nsample = int(sys.argv[3])
    cols = ['identifier','canonical_smiles','standard_inchi_key','annotation_level','heavy_atom_count','exact_molecular_weight','molecular_formula',
            'formal_charge','contains_sugar','contains_ring_sugars','contains_linear_sugars','np_likeness','np_classifier_pathway','np_classifier_superclass','np_classifier_class','np_classifier_is_glycoside','chemical_super_class']
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    R = {}
    R['n_rows_total'] = int(len(df))
    df['exact_molecular_weight'] = pd.to_numeric(df['exact_molecular_weight'], errors='coerce')
    d = df[(df.exact_molecular_weight>=157)&(df.exact_molecular_weight<=1159)].copy()
    R['n_rows_157_1159'] = int(len(d))
    R['heavy_atom_quantiles_157_1159'] = {str(q): float(d.heavy_atom_count.quantile(q)) for q in (0.05,0.25,0.5,0.75,0.95)}
    R['mass_quantiles'] = {str(q): float(d.exact_molecular_weight.quantile(q)) for q in (0.05,0.25,0.5,0.75,0.95)}
    R['frac_heavy_le_17'] = float((d.heavy_atom_count<=17).mean()); R['frac_heavy_le_13']=float((d.heavy_atom_count<=13).mean()); R['frac_heavy_le_20']=float((d.heavy_atom_count<=20).mean()); R['frac_heavy_le_30']=float((d.heavy_atom_count<=30).mean())
    for c in ['contains_sugar','contains_ring_sugars','contains_linear_sugars','np_classifier_is_glycoside']:
        R['frac_'+c] = float(d[c].astype(str).str.lower().eq('true').mean())
    R['n_glycoside_npclassifier'] = int(d['np_classifier_is_glycoside'].astype(str).str.lower().eq('true').sum())
    R['n_ring_sugar'] = int(d['contains_ring_sugars'].astype(str).str.lower().eq('true').sum())
    # pathway/class tallies (top-level multi labels split by |)
    for c in ['np_classifier_pathway','np_classifier_superclass','np_classifier_class','chemical_super_class']:
        vc = d[c].fillna('NA').astype(str).value_counts().head(25)
        R['top_'+c] = {k:int(v) for k,v in vc.items()}
    # formula statistics
    g = d.groupby('molecular_formula').size()
    R['n_unique_formulas'] = int(g.shape[0])
    R['structures_per_formula_quantiles'] = {str(q): float(g.quantile(q)) for q in (0.25,0.5,0.75,0.9,0.99)}
    R['max_structures_per_formula'] = {k:int(v) for k,v in g.sort_values(ascending=False).head(15).items()}
    R['frac_formulas_single_structure'] = float((g==1).mean())
    # CHNOPS-halogen only?
    only = d.molecular_formula.astype(str).str.fullmatch(r'(?:C\d*|H\d*|N\d*|O\d*|P\d*|S\d*|F\d*|Cl\d*|Br\d*|I\d*)+')
    R['frac_CHNOPSHal_only'] = float(only.mean())
    chnops = d.molecular_formula.astype(str).str.fullmatch(r'(?:C\d*|H\d*|N\d*|O\d*|P\d*|S\d*)+')
    R['frac_CHNOPS_only']=float(chnops.mean())
    cho = d.molecular_formula.astype(str).str.fullmatch(r'(?:C\d*|H\d*|O\d*)+')
    R['frac_CHO_only']=float(cho.mean())
    R['np_likeness_quantiles'] = {str(q): float(pd.to_numeric(d.np_likeness,errors='coerce').quantile(q)) for q in (0.05,0.25,0.5,0.75,0.95)}
    # substructure sample
    s = d.sample(n=min(nsample,len(d)), random_state=20261108)
    patt = {
      'peroxide_OO': '[OX2,OX1-;!$(O=*)]-[OX2,OX1-;!$(O=*)]',
      'NN_single_nonaromatic': '[#7;!a]-[#7;!a]',
      'NO_single_nonaromatic_excl_nitro_oxide': '[#7X3;!a;+0]-[#8X2;+0]',
      'SS': '[#16]-[#16]',
      'hetero_hetero_single_any': '[!#6;!#1;!#15;!#16;!F;!Cl;!Br;!I;!a]-[!#6;!#1;!#15;!#16;!F;!Cl;!Br;!I;!a]',
      'alkyne': '[#6]#[#6]',
      'allene': '[#6]=[#6]=[#6]',
      'any_triple_or_cumulene': '[*]#[*,$([#6]=[#6]=[#6])]',
      'epoxide': '[OX2r3]',
      'aziridine': '[NX3r3]',
      'cyclopropane_ring': '[#6r3]',
      'three_ring_any': '[r3]',
      'four_ring_any': '[r4]',
      'ring_ge8': '[r{8-}]',
      'macro_ge12': '[r{12-}]',
      'quaternary_C': '[CX4H0]',
      'aromatic_any': '[a]',
      'ester_amide_glyco': '[CX3](=O)[OX2,NX3]',
      'nitro': '[N+](=O)[O-]',
      'quaternary_N': '[NX4+]',
      'carboxylate_or_any_charged_atom': '[+,-]',
      'phosphate_or_P': '[#15]',
      'sulfate_sulfon': '[#16;X4](=O)(=O)',
      'halogen': '[F,Cl,Br,I]',
    }
    pats = {k: Chem.MolFromSmarts(v) for k,v in patt.items()}
    ring_atoms_multi_small = 0
    counts = collections.Counter(); n_ok = 0; n_le_17_ok = 0
    per_heavy = collections.Counter()
    ring_size_max = collections.Counter()
    rs = s.canonical_smiles.tolist()
    for smi in rs:
        m = Chem.MolFromSmiles(str(smi))
        if m is None: continue
        n_ok += 1
        ri = m.GetRingInfo()
        sizes = [len(r) for r in ri.AtomRings()]
        counts['n_rings_eq0'] += (len(sizes)==0)
        counts['max_ring_le6'] += (len(sizes)>0 and max(sizes)<=6)
        counts['max_ring_le7'] += (len(sizes)>0 and max(sizes)<=7)
        counts['has_ring'] += (len(sizes)>0)
        # atom in >1 ring of size 3 or 4 (surge -B9 analogue)
        small_memb = collections.Counter()
        for r in ri.AtomRings():
            if len(r) in (3,4):
                for a in r: small_memb[a]+=1
        counts['B9_atom_in_multi_3or4ring'] += any(v>1 for v in small_memb.values())
        for k,p in pats.items():
            if m.HasSubstructMatch(p): counts[k]+=1
    R['sample_parsed'] = n_ok
    R['sample_fracs'] = {k: round(v/n_ok,5) for k,v in sorted(counts.items())}
    json.dump(R, open(out,'w'), indent=1)
    print(json.dumps(R, indent=1)[:6000])

if __name__=='__main__':
    main()
