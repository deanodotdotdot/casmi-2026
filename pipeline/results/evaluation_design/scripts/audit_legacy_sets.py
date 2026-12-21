"""Read-only split audit; no model fitting or final-holdout outcome evaluation."""
import argparse
import sys,json,hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
REPOSITORY=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(REPOSITORY))
from clean.adducts import precursor_mz

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True, help='Checkout containing the existing build/benchmark tables')
    parser.add_argument('--out', type=Path, required=True, help='New JSON output path; never overwrites an existing record')
    args = parser.parse_args()
    root = args.input_root
    if args.out.exists():
        parser.error(f'output exists: {args.out}')
    final_path=root/'legacy-pipeline/benchmark/frozen/final_slice_t1.txt'
    final={x for x in final_path.read_text().splitlines() if x and not x.startswith('#')}
    frozen={t:json.loads((root/f'legacy-pipeline/benchmark/frozen/tier{t}.json').read_text())['molecules'] for t in [1,2]}
    out={'scope':'Development composition only. Final slice: frozen membership counts only; no outcomes, fits, or parameter selection.',
         'final_n':len(final),'final_slices':dict(Counter(frozen[1][m]['slice'] for m in final)),
         'tier_key_overlap':len({x['molecule_key'] for x in frozen[1].values()} & {x['molecule_key'] for x in frozen[2].values()}),
         'groups':{}, 'inputs':{}}
    all_scaffolds={}
    for t in [1,2]:
        ap=root/f'build/benchmark/tier{t}_answers.parquet'
        qp=root/f'build/benchmark/tier{t}_queries.parquet'
        # Drop the final before reading labels/chemistry or query data.
        a=pd.read_parquet(ap,filters=[('molecule_id','not in',list(final))])
        q=pd.read_parquet(qp,filters=[('molecule_id','not in',list(final))],columns=['molecule_id','adduct','precursor_mz','collision_energy_ev','ionization_mode'])
        q=q.merge(a[['molecule_id','exact_mass','slice']],on='molecule_id',validate='many_to_one')
        q['energy_known']=q.collision_energy_ev.map(lambda x:x is not None and len(x)>0)
        q['ppm']= [1e6*(mz-precursor_mz(mass,adduct))/precursor_mz(mass,adduct) for mz,mass,adduct in zip(q.precursor_mz,q.exact_mass,q.adduct)]
        a['scaffold']=[MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s),includeChirality=False) for s in a.smiles]
        all_scaffolds[t]=set(a.scaffold)-{''}
        groups=[('all',a)]+list(a.groupby('slice')) if t==1 else [('all',a)]
        for name,g in groups:
            s=q[q.molecule_id.isin(g.molecule_id)]
            c=g.scaffold.value_counts()
            out['groups'][f't{t}_{name}']={
                'molecules':len(g),'spectra':len(s),'median_mass':float(g.exact_mass.median()),
                'median_spectra_per_molecule':float(g.n_query_spectra.median()),
                'median_references':float(g.n_reference_spectra.median()),'zero_references':int((g.n_reference_spectra==0).sum()),
                'energy_known_fraction':float(s.energy_known.mean()),'positive_only_molecules':int((g.ion_modes=='positive').sum()),
                'in_coconut':int(g.in_coconut.sum()),'adduct_spectra':s.adduct.value_counts().to_dict(),
                'abs_ppm_median':float(s.ppm.abs().median()),'abs_ppm_gt10_fraction':float((s.ppm.abs()>10).mean()),
                'murcko_scaffolds_including_acyclic':int(len(c)), 'largest_scaffold_molecules':int(c.iloc[0]),
                'largest_scaffold_is_acyclic':bool(c.index[0]==''), 'top5_scaffold_molecules':int(c.head(5).sum())}
        if t==2:
            out['t2_by_library']={name:{'n':len(g),'mass_error_abs_median_ppm':float(g.ppm.abs().median()),'mass_error_abs_below_0p01ppm_fraction':float((g.ppm.abs()<.01).mean())} for name,g in q.merge(a[['molecule_id','query_lib']],on='molecule_id').groupby('query_lib')}
        for p in [ap,qp]:out['inputs'][str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    out['dev_scaffold_overlap_t1_t2']=len(all_scaffolds[1]&all_scaffolds[2])
    dest=args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ['t2_by_library','inputs']},indent=2))
    print('multims2',out['t2_by_library']['multims2'])
    print('Wrote',dest)
if __name__=='__main__':main()
