import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
import numpy as np, pandas as pd, rules
# hand-checked cases: glucose C6H12O6 (rdbe 1), tetramethylammonium C4H12N+ as written (rdbe -0.5, adj 0), methylhydrazine CH6N2 (H/C 6),
# Kind & Fiehn's C26H28N17O1P3S8 (passes ratios? fails rule 6 NOPS)
d = dict(C=np.array([6, 4, 1, 26]), H=np.array([12, 12, 6, 28]), N=np.array([0, 1, 2, 17]), O=np.array([6, 0, 0, 1]),
         P=np.array([0, 0, 0, 3]), S=np.array([0, 0, 0, 8]), netq=np.array([0, 1, 0, 0]), mass=np.array([180.06, 74.10, 46.05, 900.0]),
         n_metal=np.zeros(4), n_other=np.zeros(4))
x = rules.derive(d)
print(x[['rdbe_raw', 'rdbe_adj', 'lewis', 'senior_ground', 'senior_max', 'nrule', 'H_C']])
print(rules.kf_rules(d, x))
