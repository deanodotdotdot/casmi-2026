import sys, json
sys.argv = [sys.argv[0], 'x', 'none']
sys.path.insert(0, '/home/dean/mass-spec'); sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute')
import numpy as np
import fg_analyze as F
OUT='/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute'
fx = np.load(OUT+'/fixed/sets.npz'); old = np.load(OUT+'/derived.npz')
P = np.unique(fx['P']); C = old['C']; PC = np.unique(np.concatenate([P, C]))
np.savez(OUT+'/derived_old.npz', **{k: old[k] for k in old.files})
np.savez(OUT+'/derived.npz', AB=old['AB'], PC=PC, P=P, C=C, A=old['A'])
Q = [tuple(map(float, l.split())) for l in open(OUT+'/queries.txt')]
res = {}
for name, s in [('P', P), ('PC', PC), ('C', C)]:
    fm = np.sort(F.fmass(s)); rows=[]
    for m,k in Q:
        row=[m,int(k)]
        for ppm in (5,3,2,1):
            t = m*ppm*1e-6
            row.append(int(np.searchsorted(fm, m+t, 'right') - np.searchsorted(fm, m-t, 'left')))
        rows.append(row)
    res[name]=rows
json.dump(res, open(OUT+'/db_windows_fixed.json','w'))
bands=['157-250','250-350','350-450','450-550','550-700','700-850','850-1000','1000-1159']
out={}
for name in res:
    arr=np.array(res[name]); out[name]={}
    for k in range(8):
        sel=arr[:,1]==k
        out[name][bands[k]]=[float(np.median(arr[sel,2+j])) for j in range(4)]
print(json.dumps(out))
v = F.unpack(P); h2 = (v['F']+v['Cl']+v['Br']+v['I'])>0
print('P distinct', len(P), 'with halogen', float(h2.mean()), 'PC distinct', len(PC))
