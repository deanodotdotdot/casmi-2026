import sys, json
import numpy as np
SP = sys.argv[1]
d = np.load(SP+'/sets.npz')
ORDER = ['C','H','N','O','P','S','F','Cl','Br','I']; BITS=[8,9,7,7,5,5,6,5,4,4]
SH = np.cumsum([0]+BITS[:-1])
def unpack(a):
    return {e: (a >> SH[i]) & ((1<<BITS[i])-1) for i,e in enumerate(ORDER)}
out = {}
cr = d['corows']; u = unpack(cr); n=len(cr)
hal = (u['F']+u['Cl']+u['Br']+u['I'])>0
out['COCONUT_rows'] = n
out['COCONUT_rows_with_any_halogen'] = float(hal.mean())
out['COCONUT_rows_with_F'] = float((u['F']>0).mean()); out['COCONUT_rows_with_Cl'] = float((u['Cl']>0).mean()); out['COCONUT_rows_with_Br'] = float((u['Br']>0).mean()); out['COCONUT_rows_with_I'] = float((u['I']>0).mean())
out['COCONUT_rows_max_halogen_count_p99.9'] = float(np.percentile(u['F']+u['Cl']+u['Br']+u['I'], 99.9))
out['COCONUT_rows_with_S'] = float((u['S']>0).mean()); out['COCONUT_rows_with_P'] = float((u['P']>0).mean())
out['COCONUT_rows_CHNO_only'] = float(((u['P']==0)&(u['S']==0)&(~hal)).mean())
for name in ['A','P','C']:
    arr = d[name]; v = unpack(arr); h2 = (v['F']+v['Cl']+v['Br']+v['I'])>0
    out[f'{name}_distinct_formulas'] = int(len(arr)); out[f'{name}_distinct_with_halogen'] = float(h2.mean())
print(json.dumps(out, indent=1))
json.dump(out, open(SP+'/halogen.json','w'), indent=1)
