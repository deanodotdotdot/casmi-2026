import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
import common, time, numpy as np
if __name__ == '__main__':
    sm = ['CC(=O)Oc1ccc(C(C)=O)c(OC(C)=O)c1', 'OC[C@H]1O[C@@H](OC2=CC=CC=C2)[C@H](O)[C@@H](O)[C@@H]1O',
          '[N+](=O)([O-])c1ccccc1', 'C[N+](C)(C)CC(=O)[O-]', 'CC(C)(C)[N+]([O-])=O', 'O=C(Cl)CCl', 'C(C(F)(F)F)N=[N+]=[N-]',
          'CC(=O)OC1OC(CO)C(O)C(O)C1O', 'OC1OC(CO)C(O)C1O', 'CCCC[Sn](CC)CC', 'CC.[Na+].[Cl-]', 'OOC1CC1', 'CSSC', 'FC(F)F', '[CH3]']
    X, f = common.featurize_batch(sm)
    idx = common.FEATURE_INDEX
    for s, x, fo in zip(sm, X, f):
        print(s, fo, 'mass %.4f' % x[idx['mass']], 'C H N O', x[idx['C']], x[idx['H']], x[idx['N']], x[idx['O']], 'q', x[idx['netq']], '+', x[idx['n_pos']], '-', x[idx['n_neg']],
              'rad', x[idx['n_rad']], 'frags', x[idx['n_frags']], 'OO', x[idx['pat_OO']], 'pyran', x[idx['pat_pyranose']], 'pyr_gly', x[idx['pat_pyranose_glycosidic']],
              'fur', x[idx['pat_furanose']], 'fur_gly', x[idx['pat_furanose_glycosidic']], 'nitro', x[idx['pat_nitro']], 'azide', x[idx['pat_azide']],
              'np %.2f sa %.2f' % (x[idx['np']], x[idx['sa']]))
    # the metric key must equal the repository's
    sys.path.insert(0, '/home/dean/mass-spec')
    t0 = time.time(); from benchmark.scorer import key_and_composition; print('import benchmark.scorer', round(time.time()-t0,2))
    import pyarrow.parquet as pq, random
    rg0 = pq.read_table(common.ROOT/'build/benchmark/tier1_answers.parquet', columns=['smiles']).to_pandas().smiles.tolist()
    random.seed(0); sample = random.sample(rg0, 300)
    mismatch = [(s, common.metric_key(s), key_and_composition(s)[0]) for s in sample if common.metric_key(s) != key_and_composition(s)[0]]
    print('metric key parity on', len(sample), 'tier-1 smiles, mismatches:', mismatch[:3], len(mismatch))
    t0 = time.time(); a = [common.metric_key(s) for s in sample]; print('metric_key us/mol', (time.time()-t0)/len(sample)*1e6)
