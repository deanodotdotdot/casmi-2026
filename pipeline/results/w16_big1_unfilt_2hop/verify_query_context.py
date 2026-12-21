"""Rebuild baseline/routing using exactly the requested query IDs; compare saved fields."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big1_unfilt_2hop import audit as A,search
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard

with ReadGuard(A.HERE/'context_query_only_read_guard.json') as guard:
    q=A.read_queries(guard)
    old=json.loads((A.SCRATCH/'baseline_meta_v2.json').read_text())
    ctx=A.context(q,guard)
    strict_cache=A.SCRATCH/'query_only_check'
    strict_cache.mkdir(exist_ok=True)
    search.A.SCRATCH=strict_cache
    new=search.baseline_meta(q,ctx)
    fields=['baseline_3a','baseline_3b','n_live','max_1hop_modcos','promoted','deleted_keys','base_ranked_keys']
    errors=[dict(molecule_id=m,field=k) for m in new for k in fields if new[m][k]!=old[m][k]]
    margin_maxdiff=0.
    for r in q.itertuples():
        mid=r.molecule_id
        df=ctx.mol_cands[(r.dataset,mid)]
        vals=np.sort(df.loc[~df.key.isin(new[mid]['deleted_keys']),'sp_all'].dropna().to_numpy(float))[::-1]
        margin=float(vals[0]-vals[1]) if len(vals)>1 else 0.
        diff=abs(margin-old[mid]['known_spectral_margin'])
        margin_maxdiff=max(margin_maxdiff,diff)
        if diff>1e-12:errors.append(dict(molecule_id=mid,field='known_spectral_margin'))
    A.dump(A.HERE/'context_query_only_parity.json',dict(n=len(new),original_context_dev04_rows=3370,
        query_context_rows=1242,initial_unrequested_rows=2128,compared_fields=fields+['known_spectral_margin'],
        max_abs_margin_diff=margin_maxdiff,differences=errors,passed=not errors,
        note='Original context read outside requested IDs. This replay is query-ID-restricted; all original read receipts remain.'))
    assert not errors,errors[:10]
