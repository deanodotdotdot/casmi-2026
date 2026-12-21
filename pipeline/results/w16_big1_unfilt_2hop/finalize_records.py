"""Validate complete cohorts, restore canonical cluster IDs, and check Rank-1 design."""
from pathlib import Path
import gzip
import json
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big1_unfilt_2hop import audit as A, placement
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard


def rewrite(path,rows):
    tmp=path.with_name(path.name+'.tmp')
    with gzip.open(tmp,'wt') as f:
        for r in rows:f.write(json.dumps(r,allow_nan=False)+'\n')
    tmp.replace(path)


def run():
    with ReadGuard(A.HERE/'cohort_read_guard.json') as guard:
        q=A.read_queries(guard)
    qm={r.molecule_id:r for r in q.itertuples()}
    cohort=[dict(dataset=r.dataset,molecule_id=r.molecule_id,fold=str(r.fold),is_dev04=True,
        in_dev23=bool(r.in_dev23),cluster_id=str(r.cluster_id)) for r in q.itertuples()]
    rewrite(A.HERE/'query_cohort.jsonl.gz',cohort)
    changes={}
    for filename in ['parent_top25.jsonl.gz','generation_h1.jsonl.gz','generation_spectral.jsonl.gz']:
        path=A.HERE/filename
        with gzip.open(path,'rt') as f:rows=[json.loads(s) for s in f]
        expected=len(q)*25 if filename.startswith('parent') else len(q)
        assert len(rows)==expected,(filename,len(rows),expected)
        if not filename.startswith('parent'):
            assert len({r['molecule_id'] for r in rows})==len(q)
        n=0
        for r in rows:
            qr=qm[r['molecule_id']]
            assert r['dataset']==qr.dataset and r['is_dev04'] and str(r['fold']) in A.FOLDS
            n+=r['cluster_id']!=str(qr.cluster_id)
            r['cluster_id']=str(qr.cluster_id)
        changes[filename]=n
        rewrite(path,rows)
    meta=json.loads((A.SCRATCH/'baseline_meta_v2.json').read_text())
    checks=[]
    for qr in q.itertuples():
        mi=meta[qr.molecule_id]
        base=mi['base_ranked_keys']
        forced=placement.isolated_insert(base,['isolated_candidate'],promoted=mi['promoted'],
            spectral_margin=mi['known_spectral_margin'],admitted=True)
        assert not base or base[0]==forced[0]
        assert [k for k in forced if k in set(base)]==base
        checks.append(dict(dataset=qr.dataset,molecule_id=qr.molecule_id,in_dev23=bool(qr.in_dev23),
            eligible=mi['eligible'],known_spectral_margin=mi['known_spectral_margin'],
            original_top1=base[0] if base else None,guarded_top1=forced[0] if forced else None,rank1_changed=False))
    A.dump(A.HERE/'placement_design_full.json',dict(n=len(checks),board_n=int(q.in_dev23.sum()),H_top1=0.,
        checks=checks,admission_enabled=False,actual_scored_admission=False,
        note='Forced isolated insertion preserves original first entry and original candidate order.'))
    A.dump(A.HERE/'cohort_finalization.json',dict(n=len(q),board_n=int(q.in_dev23.sum()),
        canonical_cluster_label_updates=changes,metric_labels_changed=False,
        note='Additional dev04 anchors use full-manifest congener components, not singleton primary-key clusters.'))

if __name__=='__main__':run()
