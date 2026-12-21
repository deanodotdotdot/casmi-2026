"""Verify and summarize the fixed novelty observations shared by all DN15 arms."""
import json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
def main():
    path=ROOT/'results/c3_followups/novelty.csv'
    t=pd.read_csv(path)
    baseline=pd.read_csv(ROOT/'results/c3_followups/class3_per_molecule.csv')
    baseline=baseline[baseline.arm.eq('mass_feasible')]
    clean=set((ROOT/'results/dn15/manager/encoder_alias_clean_dev_ids.txt').read_text().split())
    assert len(t)==4292 and not t.duplicated(['molecule_id','condition']).any()
    assert set(zip(t.molecule_id,t.condition))==set(zip(baseline.molecule_id,baseline.condition))
    assert t.nn_lib.between(0,1).all()
    assert t.loc[t.condition.eq('r0.7'),'nn_lib'].max() < .7
    distributions={}
    for scope in ('full_dev','conservative_alias_subset'):
        selected=t if scope=='full_dev' else t[t.molecule_id.isin(clean)]
        expected={'all':2146 if scope=='full_dev' else 2125,'would-be A':894 if scope=='full_dev' else 873,'would-be B':242,'would-be 3':1010}
        per={}
        for cond in ('exact','r0.7'):
            per[cond]={}
            for group,n in expected.items():
                rows=selected[selected.condition.eq(cond)]
                if group!='all':rows=rows[rows.group.eq(group)]
                assert len(rows)==n
                v=rows.nn_lib.to_numpy()
                counts=np.histogram(v,bins=[0,.3,.5,.7,.85,1.0000001])[0]
                per[cond][group]={'n':n,'minimum':float(v.min()),'median':float(np.median(v)),'mean':float(v.mean()),'maximum':float(v.max()),'bin_counts':counts.tolist()}
        distributions[scope]=per
    doc={'utc':datetime.now(timezone.utc).isoformat(),'source':'results/c3_followups/novelty.csv','sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':4292,'all_panel_ids_verified':True,'bin_edges':[0,.3,.5,.7,.85,1.0],'final_bin_includes_upper_edge':True,'distributions':distributions,'scope':'existing DEV novelty observations only; shared masks across fixed arms; radius retrieval retains depth1000 post-filter approximation; hard GNPS proxy is not representative of all hidden natural products'}
    out=ROOT/'results/dn15/manager/novelty_review.json'
    with out.open('x') as f:json.dump(doc,f,indent=2);f.write('\n')
    print(json.dumps({scope:{cond:{g:val['median'] for g,val in groups.items()} for cond,groups in per.items()} for scope,per in distributions.items()}))
if __name__=='__main__':main()
