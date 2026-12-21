import sys, json
sys.argv = [sys.argv[0], 'x', 'none']
sys.path.insert(0, '/home/dean/mass-spec'); sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute')
import numpy as np
import fg_analyze as F
OUT='/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute'
bands=['157-250','250-350','350-450','450-550','550-700','700-850','850-1000','1000-1159']
E=json.load(open(OUT+'/enum_summary.json'))
def f(x):
    x=float(x)
    return f"{x:,.0f}" if x>=100 or x==int(x) else f"{x:,.1f}"
# ENUM table
L=["| band (Da) | median mass | median ms per query (p90; max) | raw ±5 ppm | S1 rule-1 caps | S2 +SENIOR | S3 +H/C | S4 +hetero ratios | S5 +HNOPS | S6 +RDBE≥0 | CHNOPS-only raw | CHNOPS-only S6 |","|---|---|---|---|---|---|---|---|---|---|---|---|"]
for b in bands:
    r=E[b]
    L.append(f"| {b} | {r['median_mass']:.0f} | {r['ms_median']:,.1f} ({r['ms_p90']:,.0f}; {r['ms_max']:,.0f}) | {f(r['all_s0_5'])} | {f(r['all_s1_5'])} | {f(r['all_s2_5'])} | {f(r['all_s3_5'])} | {f(r['all_s4_5'])} | {f(r['all_s5_5'])} | {f(r['all_s6_5'])} | {f(r['chnops_s0_5'])} | {f(r['chnops_s6_5'])} |")
ENUM='\n'.join(L)
# window table
DBW=json.load(open(OUT+'/db_windows_fixed.json'))
def dbmed(name,k,j):
    arr=np.array(DBW[name]); sel=arr[:,1]==k; return float(np.median(arr[sel,2+j]))
L=["| band (Da) | plausible, all 10 elements: ±5 / ±3 / ±2 / ±1 ppm | plausible, CHNOPS only: ±5 / ±3 / ±2 / ±1 | PubChem distinct formulas (pool, CID > 0): ±5 / ±3 / ±2 / ±1 | COCONUT distinct formulas ±5 / ±1 |","|---|---|---|---|---|"]
for k,b in enumerate(bands):
    r=E[b]
    L.append(f"| {b} | {f(r['all_s6_5'])} / {f(r['all_s6_3'])} / {f(r['all_s6_2'])} / {f(r['all_s6_1'])} | {f(r['chnops_s6_5'])} / {f(r['chnops_s6_3'])} / {f(r['chnops_s6_2'])} / {f(r['chnops_s6_1'])} | {f(dbmed('P',k,0))} / {f(dbmed('P',k,1))} / {f(dbmed('P',k,2))} / {f(dbmed('P',k,3))} | {f(dbmed('C',k,0))} / {f(dbmed('C',k,3))} |")
WIN='\n'.join(L)
# retention table (+ even-parity recomputation with fixed P)
R=json.load(open(OUT+'/retention_v2.json'))
d=np.load(OUT+'/derived.npz'); sets=np.load(OUT+'/sets.npz')
def evenpass(arr):
    m=F.fmass(arr); keep=(m>=157)&(m<=1159.0001); a=arr[keep]; mm=m[keep]; u=F.unpack(a)
    V=4*u['C']+u['H']+3*u['N']+2*u['O']+5*u['P']+6*u['S']+u['F']+u['Cl']+u['Br']+u['I']
    even=(V&1)==0; st=F.stages(a,mm); b=F.bandof(mm)
    return [float(st['s6'][even&(b==k)].mean()) for k in range(8)], float(((V&1)==1).mean()), float(st['s6'][even].mean())
evC, oddC, allC = evenpass(d['C']); evR, oddR, allR = evenpass(sets['corows']); evP, oddP, allP = evenpass(d['P'])
L=["| band (Da) | COCONUT molecules: n; S2; S6; S6 if even-parity | COCONUT distinct formulas: n; S2; S6; S6 if even-parity | PubChem distinct formulas: n; S2; S6; S6 if even-parity |","|---|---|---|---|"]
pct=lambda x: f"{100*x:.1f} %"
for k,b in enumerate(bands):
    a=R['COCONUT_rows'][b]; c=R['COCONUT_formulas'][b]; p=R['PubChem_formulas'][b]
    L.append(f"| {b} | {a['n']:,}; {pct(a['s2'])}; {pct(a['s6'])}; {pct(evR[k])} | {c['n']:,}; {pct(c['s2'])}; {pct(c['s6'])}; {pct(evC[k])} | {p['n']:,}; {pct(p['s2'])}; {pct(p['s6'])}; {pct(evP[k])} |")
a=R['COCONUT_rows']['all']; c=R['COCONUT_formulas']['all']; p=R['PubChem_formulas']['all']
L.append(f"| all | {a['n']:,}; {pct(a['s2'])}; {pct(a['s6'])}; {pct(allR)} | {c['n']:,}; {pct(c['s2'])}; {pct(c['s6'])}; {pct(allC)} | {p['n']:,}; {pct(p['s2'])}; {pct(p['s6'])}; {pct(allP)} |")
RET='\n'.join(L)+f"\n\nOdd-parity formulas (sum of valences odd, i.e. permanently charged species, whose H count derived from the charged mass breaks parity) are {pct(oddR)} of COCONUT molecules, {pct(oddC)} of COCONUT distinct formulas and {pct(oddP)} of PubChem distinct formulas. They account for most S2 failures. S1 (rule-1 caps) keeps 99.97 % of COCONUT molecules, 99.94 % of COCONUT distinct formulas and 99.88 % of PubChem distinct formulas."
# coconut limits
CL=json.load(open(OUT+'/coconut_limits_v2.json'))
els=['C','H','N','O','P','S','F','Cl','Br','I']
L=["| band (Da) | molecules | "+" | ".join(f"{e} p99.9 / max" for e in els)+" |","|---|---|"+"---|"*len(els)]
for b in bands:
    r=CL[b]; L.append(f"| {b} | {r['n']:,} | "+" | ".join(f"{r[e]['p99.9']:.0f} / {r[e]['max']}" for e in els)+" |")
L.append("")
L.append("| band (Da) | H/C p0.1–p99.9 (max) | N/C p99.9 | O/C p99.9 | S/C p99.9 | P/C p99.9 | Cl/C p99.9 | Br/C p99.9 | RDBE p0.1 / median / p99.9 | RDBE/m^(2/3) p0.1 / median / p99.9 | non-integer RDBE |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for b in bands:
    r=CL[b]; hc=r['H/C']; rd=r['RDBE']; rm=r['RDBE/m^(2/3)']
    L.append(f"| {b} | {hc['p0.1']:.2f}–{hc['p99.9']:.2f} ({hc['max']:.2f}) | {r['N/C']['p99.9']:.2f} | {r['O/C']['p99.9']:.2f} | {r['S/C']['p99.9']:.2f} | {r['P/C']['p99.9']:.2f} | {r['Cl/C']['p99.9']:.2f} | {r['Br/C']['p99.9']:.2f} | {rd['p0.1']:.1f} / {rd['p50']:.1f} / {rd['p99.9']:.1f} | {rm['p0.1']:.3f} / {rm['p50']:.3f} / {rm['p99.9']:.3f} | {100*rd['nonint_frac']:.2f} % |")
CLT='\n'.join(L)
H=json.load(open(OUT+'/halogen.json'))
HAL=(f"any halogen {pct(H['COCONUT_rows_with_any_halogen'])} (Cl {pct(H['COCONUT_rows_with_Cl'])}, Br {pct(H['COCONUT_rows_with_Br'])}, F {pct(H['COCONUT_rows_with_F'])}, I {pct(H['COCONUT_rows_with_I'])}); S {pct(H['COCONUT_rows_with_S'])}; P {pct(H['COCONUT_rows_with_P'])}; CHNO only {pct(H['COCONUT_rows_CHNO_only'])}; 99.9th percentile of halogen atoms per molecule = {H['COCONUT_rows_max_halogen_count_p99.9']:.0f}. Share of distinct formulas containing a halogen: COCONUT {pct(H['C_distinct_with_halogen'])}, PubChem (pool, CID > 0) 66.8 %.")
# cohort
C=json.load(open(OUT+'/cohort_novelty_v2.json'))
L=["| band (Da) | molecules | formula in PubChem (pool, CID > 0) | pass S1–S6 |","|---|---|---|---|"]
for b in bands:
    r=C['by_band'][b]; L.append(f"| {b} | {r['n']:,} | {pct(r['in_P'])} | {pct(r['s6_pass'])} |")
L.append(f"| all | {C['n']:,} | {pct(C['in_PubChem'])} | {pct(C['retention_all_stages']['s6'])} |")
COH='\n'.join(L)+(f"\n\n- Formula also in COCONUT's formula set: {pct(C['in_COCONUT'])}.\n- The {C['n']:,} molecules have {C['distinct_formulas']:,} distinct formulas, {pct(C['distinct_formulas_in_P'])} of them in PubChem.\n- The 49 cohort molecules that are also tier-1 dev molecules: {pct(C['in_tier1']['in_P'])}.\n- {C['unparsed_or_other_elements']} molecules were skipped because they have an element outside the ten or an unreadable SMILES; no final-slice key was in the dev split.\n- Correction made during this work: the pool marks library-only rows with `cid == -1`, not null. A first pass that counted all non-null CIDs as PubChem included the cohort molecules themselves and gave a spurious 100 %. The numbers above use CID > 0.\n- Caveat: the cohort comes from GNPS-deposited library molecules (natural-product derivatives such as acyl and amide conjugates and bile-acid and steroid esters, with multiplex-like products removed by rule C6b), not from newly isolated natural products.")
n_ok=round(C['in_PubChem']*C['n'])
COHH=(f"**{n_ok:,} of {C['n']:,} ({pct(C['in_PubChem'])})** dev molecules of the repository's class-3 absent cohort (structures absent from PubChem and COCONUT) have a formula already present among PubChem compounds in our pool, and {pct(C['in_COCONUT'])} have one in COCONUT. The share is 93–99.8 % in every mass band with more than 100 molecules.")
O=json.load(open(OUT+'/occupancy_v2.json'))
L=["| band (Da) | plausible formulas (S1–S6), all elements | of which in PubChem | median share in PubChem | plausible, CHNOPS only | of which in PubChem | median share |","|---|---|---|---|---|---|---|"]
for b in bands:
    r=O[b]; L.append(f"| {b} | {f(r['n'])} | {f(r['n_P'])} | {pct(r['median_share_P'])} | {f(r['nchnops'])} | {f(r['nchnops_P'])} | {pct(r['median_share_P_chnops'])} |")
OCC='\n'.join(L)+"\n\nMedians are per query over the 50 COCONUT masses per band. Queries with no plausible formula have no dump file and are left out (4 of 50 in 157–250 Da, 2 in 250–350). COCONUT's own formula set holds a median of 1–2 formulas per ±5 ppm window at COCONUT masses."
OCCH=("Known formulas fill a shrinking share of the plausible window as mass rises. All-element medians: 14 % at 450–550 Da (37 of 238), 0.5 % at 700–850, 0.01 % at 1,000–1,159 (24 of 210,192). CHNOPS-only medians: 29 % (12 of 37), 10 % and 2.8 % (16.5 of 579). A median of 4.5–47.5 PubChem formulas lie within ±5 ppm.")
t=open(OUT+'/notes_template.md').read()
for k,v in {'{{ENUM_TABLE}}':ENUM,'{{WINDOW_TABLE}}':WIN,'{{RETENTION_TABLE}}':RET,'{{COCONUT_LIMITS}}':CLT,'{{HALOGEN_LINE}}':HAL,'{{COHORT_TABLE}}':COH,'{{COHORT_HEADLINE}}':COHH,'{{OCCUPANCY_TABLE}}':OCC,'{{OCCUPANCY_HEADLINE}}':OCCH}.items():
    assert k in t, k
    t=t.replace(k,v)
assert '{{' not in t
open('/home/dean/mass-spec/research_notes/Candidate molecule pool generation/formula_generation.md','w').write(t)
print('written', len(t)); print(ENUM); print(WIN); print(RET); print(COH[:600])
