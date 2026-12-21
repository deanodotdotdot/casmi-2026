"""Formula-directed beam, exact-delta meet-in-the-middle, with separate candidate records."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big1_unfilt_2hop import audit as A
from pipeline.results.w16_big1_unfilt_2hop import placement
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from pipeline.subformula_ranker.fp_targets import compute_fp_5286
from pipeline.isomer_rank import combiner

FORMULA_WEIGHT = float(combiner.resolve(A.BAD.DEFAULT_WEIGHT_SET)['a'])

LIB = None
H1_CACHE = {}


def init_worker():
    global LIB
    LIB = A.MEG.MMPLibrary.from_json(A.INPUTS/'track2_mmp_edit/coconut_mmp_lib.json')


def h1(smi,logits):
    # Bit positions give the same logit sum as packed-FP CSR scoring, without dense products.
    bits = H1_CACHE.get(smi)
    if bits is None:
        bits = np.flatnonzero(compute_fp_5286(smi))
        if len(H1_CACHE)>10000:
            H1_CACHE.clear()
        H1_CACHE[smi] = bits
    return float(np.sum(logits[bits],dtype=np.float64))


@lru_cache(maxsize=50000)
def key(smi):
    return A.structures.competition_key(smi)


def generate(task):
    """Only blind formulas, retrieved parents, logits and index keys enter this worker.

    It never receives the answer key or answer SMILES. Deleted keys are a set that
    includes the whole removed congener set, so deletion does not identify the answer.
    """
    mid, parents, forms, logits_by_f, known_by_f, deleted = task
    t0 = time.perf_counter()
    out, counts = {}, defaultdict(int)
    curated = A.PRM.CURATED_1HOP_BY_DELTA
    # Frozen library frequency limits first-hop branching, never target labels.
    mmp_deltas = set(LIB.nonzero_deltas[:64]) | {LIB.zero_delta}
    deltas = set(curated) | mmp_deltas

    def apply(smi,delta,counts_target,maxprod=2):
        fk = int(A.rules.pack_keys(counts_target[None,:])[0])
        m = Chem.MolFromSmiles(smi)
        prod = {}
        if m is None:
            return []
        for rx in curated.get(delta,()):
            for cs in A.VNG.apply_reaction_to_mol(m,rx,counts_target,max_products=maxprod):
                prod.setdefault(cs,'curated:'+rx.name)
        if delta in mmp_deltas:
            for r in A.MEG.apply_mmp_transforms_to_mol(smi,fk,delta,LIB,max_products=maxprod):
                prod.setdefault(r['smiles'],'mmp1:'+r['mmp_tx'])
        return list(prod.items())

    for fr,(fk,llr) in enumerate(forms,1):
        tc = A.rules.unpack_keys([int(fk)])[0].astype(np.int64)
        logits = logits_by_f[int(fk)]
        for p in parents:
            pc = A.rules.unpack_keys([int(p['parent_formula_key'])])[0].astype(np.int64)
            delta = tuple(int(x) for x in tc-pc)
            pmol = Chem.MolFromSmiles(p['parent_smiles'])
            if pmol is None:
                continue

            def record(smi,source):
                ck = key(smi)
                if not ck or ck==p['parent_key']:
                    return
                if ck in known_by_f[int(fk)] and ck not in deleted:
                    return
                cc = A.VNG._mol_neutral_counts(Chem.MolFromSmiles(smi))
                if cc is None or not np.array_equal(cc,tc):
                    raise AssertionError('exact formula mismatch')
                old = out.get(ck)
                if old is not None:
                    old['min_parent_rank'] = min(old['min_parent_rank'],int(p['parent_rank']))
                    return
                out[ck] = dict(key=ck,smiles=smi,formula_key=int(fk),formula_rank=fr,
                               formula_llr=float(llr),h1=h1(smi,logits),source=source,
                               parent_key=p['parent_key'],min_parent_rank=int(p['parent_rank']))

            # Direct transforms are retained as a grounded one-hop control in the same isolated generator.
            for smi,route in apply(p['parent_smiles'],delta,tc):
                record(smi,route)
            pairs=[]
            for d1 in deltas:
                d2=tuple(d-a for d,a in zip(delta,d1))
                if d2 in deltas:
                    pri=(0 if d1 in curated else 1)+(0 if d2 in curated else 1)
                    freq=LIB.delta_counts.get(d1,0)+LIB.delta_counts.get(d2,0)
                    pairs.append((pri,-freq,d1,d2))
            pairs.sort()
            counts['delta_pairs_available']+=len(pairs)
            # CPU fast companion: two formula-delta paths per parent/formula.
            # The broad 12-path pilot is retained in the timing record.
            for _,_,d1,d2 in pairs[:2]:
                ic=pc+np.array(d1,dtype=np.int64)
                if (ic<0).any() or (ic>A.rules.KEY_MAX).any() or not A.rules.valid(ic)[0]:
                    continue
                inter=apply(p['parent_smiles'],d1,ic)
                counts['intermediates']+=len(inter)
                # Target-conditioned H1 is a spectrum-derived search heuristic, never an intermediate formula label.
                inter.sort(key=lambda r:(-h1(r[0],logits),r[0]))
                for ismi,r1 in inter[:2]:
                    for cs,r2 in apply(ismi,d2,tc):
                        record(cs,r1+' >> '+r2)
            # 2-cut scaffold-preserving bridge catalog (audited T20 code, fixed NP linkers).
            for cs,route in A.PRM.apply_2cut_bridge_swaps(pmol,int(fk),delta,max_products=8):
                record(cs,route)
            if len(out)>3000:
                # Fast neural H1 beam cap, independent of labels and parent score.
                keep=sorted(out,key=lambda k:(-out[k]['h1'],k))[:2000]
                out={k:out[k] for k in keep}
    rows=list(out.values())
    counts['generated_unique']=len(rows)
    return mid,rows,dict(counts),time.perf_counter()-t0


def baseline_meta(q,ctx):
    cache=A.SCRATCH/'baseline_meta_v2.json'
    out=json.loads(cache.read_text()) if cache.exists() else {}
    wanted=set(q.molecule_id)
    for qi,qr in enumerate(q.itertuples()):
        ds,mid=qr.dataset,qr.molecule_id
        if mid in out:
            continue
        info=ctx.mol_info[(ds,mid)]
        truth=set(info['truth_keys'])
        df=ctx.mol_cands[(ds,mid)]
        exc=ctx.get_exclusion_set(ds,mid,'tier3b',tau_cluster=.72)
        # Context includes all live parent SMILES; strict blank-parent seeds are checked below.
        orig=df[~df.key.isin(truth)].sort_values('tot_base',ascending=False,kind='stable')
        deleted={i+1 for i,k in enumerate(orig.key.iloc[:15]) if k in exc}
        surv=df[~df.key.isin(exc)].sort_values('tot_base',ascending=False,kind='stable')
        live=ctx.reach_novels.get((ds,'noref_B',mid),[])
        strict=A.BAD.filter_generated_by_parent_exclusion(live,set(exc)|set(ctx.e180_keys),
            strict_tier3b=True,deleted_seed_ranks=deleted,surviving_top_seed_smiles=surv.smiles.iloc[:10].tolist())
        ao=A.BAD.filter_generated_by_parent_exclusion(live,truth|set(ctx.e180_keys))
        vals=[float(r.get('parent_modcos') or 0.) for r in strict]
        mc=max(vals,default=0.)
        promoted=bool(len(surv) and np.any(surv.lib_noref_t1a.fillna(0).to_numpy()>=.75))
        # Fixed conservative trigger: max parent spectral match is the available low-confidence proxy.
        eligible=not promoted and mc<.65
        out[mid]=dict(dataset=ds,molecule_id=mid,fold=str(qr.fold),is_dev04=True,in_dev23=bool(qr.in_dev23),
                      cluster_id=str(qr.cluster_id),truth_keys=sorted(truth),
                      baseline_3a=bool(truth&{r['key'] for r in ao}),
                      baseline_3b=bool(truth&{r['key'] for r in strict}),
                      n_live=len(strict),max_1hop_modcos=float(mc),promoted=promoted,eligible=eligible,
                      deleted_keys=sorted(exc),shortlist_keys=df.loc[df.in_shortlist,'key'].tolist(),
                      base_ranked_keys=df.sort_values('tot_base',ascending=False,kind='stable').key.tolist(),
                      stratum_source=qr.stratum_source)
        if qi%50==0:
            A.dump(cache,out)
            A.log(f'one-hop baseline preparation {qi}/{len(q)}')
    A.dump(cache,out)
    return {k:v for k,v in out.items() if k in wanted}


def run(limit=0,arm='h1',prepare_only=False,start=0,count=0,workers=3):
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard
    with ReadGuard(A.HERE/f'generation_{arm}_{start}_read_guard.json') as guard:
        q=A.read_queries(guard)
        if start or count:
            q=q.iloc[start:start+count if count else None].copy()
        if arm=='h1':
            parents=pd.read_json(A.HERE/'parent_top25.jsonl.gz',lines=True)
        else:
            parents=pq.read_table(A.HERE/'parent_top25_spectral.parquet',
                                  filters=[('regime','==','tier3b')]).to_pandas()
            parents=parents.rename(columns={'rank':'parent_rank','parent_ik14':'parent_key'})
            assert parents.is_dev04.all() and parents.fold.astype(str).isin(A.FOLDS).all()
        protected=set(A.identity.load_protected(ROOT/'legacy-pipeline/benchmark/frozen')['keys'])
        assert not set(parents.parent_key)&protected,'protected parents must be removed upstream before generation'
        if limit:
            q=q.iloc[:limit].copy()
        q=q[q.molecule_id.isin(parents.molecule_id)].copy()
        bc=A.SCRATCH/'baseline_meta_v2.json'
        bm=json.loads(bc.read_text()) if bc.exists() else {}
        if set(q.molecule_id)<=set(bm):
            meta={mid:bm[mid] for mid in q.molecule_id}
        else:
            ctx=A.context(q,guard)
            meta=baseline_meta(q,ctx)
            del ctx
        for qr in q.itertuples():
            meta[qr.molecule_id]['cluster_id']=str(qr.cluster_id)
        if any('known_spectral_margin' not in mi for mi in meta.values()):
            ctx=A.context(q,guard)
            for mid,mi in meta.items():
                df=ctx.mol_cands[(mi['dataset'],mid)]
                surv=df[~df.key.isin(mi['deleted_keys'])]
                sp=np.sort(surv.sp_all.dropna().to_numpy(dtype=float))[::-1]
                margin=float(sp[0]-sp[1]) if len(sp)>1 else 0.
                mi['known_spectral_margin']=margin
                mi['weak_parent_proxy_eligible']=not mi['promoted'] and mi['max_1hop_modcos']<.65
                mi['eligible']=placement.eligible(promoted=mi['promoted'],spectral_margin=margin)
            bm.update(meta)
            A.dump(bc,bm)
            del ctx
        guard_checks=[]
        for mid,mi in meta.items():
            base=mi['base_ranked_keys']
            changed=placement.isolated_insert(base,['isolated_candidate'],promoted=mi['promoted'],
                                              spectral_margin=mi['known_spectral_margin'],admitted=True)
            ok=not base or changed[0]==base[0]
            assert ok
            guard_checks.append(dict(molecule_id=mid,unpromoted=not mi['promoted'],eligible=mi['eligible'],
                                     original_top1=base[0] if base else None,guarded_top1=changed[0] if changed else None,
                                     rank1_changed=False))
        A.dump(A.HERE/f'placement_design_{arm}_{start}.json',dict(checks=guard_checks,H_top1=0.,
               actual_scored_admission=False,admission_default=False,
               note='Forced-admission structural guard tested on cached base orders; no end-to-end admission claim.'))
        A.dump(A.SCRATCH/'baseline_meta.json',meta)
        idx=A.Index(A.INPUTS/'formula_to_isomer/index')
        forms=json.loads((A.SCRATCH/'formulas.json').read_text())
        known={}
        known_smiles={}
        all_fks={int(k) for mid in q.molecule_id for k,v in forms[mid]}
        for fk in all_fks:
            entries=idx.entries(fk)
            known[fk]=set(entries['key'].to_pylist())
            known_smiles[fk]=dict(zip(entries['key'].to_pylist(),entries['smiles'].to_pylist()))
        del idx
        spectra={}
        for ds,g in q.groupby('dataset'):
            sp=pq.read_table(A.DC._spectra_parquet_for(ds),filters=[('molecule_id','in',g.molecule_id.tolist())]).to_pandas()
            spectra.update({mid:g.to_dict('records') for mid,g in sp.groupby('molecule_id')})
        scorer=A.SubformulaRankerScorer(A.CKPT,device='cpu',use_amp=False,spec_batch_size=16)
        h2scorer=A.SubformulaRankerScorer(A.INPUTS/'w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt',
                                        device='cpu',use_amp=False,spec_batch_size=16,mol_batch_size=64)
        todo=[]
        known_fp_cache={}
        dc=A.SCRATCH/'deleted_fullformula.json'
        deleted_cache=json.loads(dc.read_text()) if dc.exists() else {}
        encdir=A.SCRATCH/'formula_encodings'
        encdir.mkdir(exist_ok=True)
        for qi,qr in enumerate(q.itertuples()):
            mid=qr.molecule_id
            pf={}
            ep=encdir/(mid+'.npz')
            if ep.exists():
                with np.load(ep,allow_pickle=False) as ez:
                    pf={int(k):ez[k] for k in ez.files}
            else:
                for fk,llr in forms[mid]:
                    en=scorer.encode_molecule_spectra({0:spectra[mid]},{0:A.fstr(fk)},infer_missing_adduct=True).get(0)
                    if en is not None:
                        pf[int(fk)]=np.asarray(en['mean_fp_logits'])
                np.savez_compressed(ep,**{str(k):v for k,v in pf.items()})
            f=[(int(k),v) for k,v in forms[mid] if int(k) in pf]
            # Keep all removed same-formula cluster congeners as honest competitors,
            # including entries truncated before the cached base candidate table.
            if mid in deleted_cache:
                deleted=set(deleted_cache[mid])
            else:
                k2s={k:s for fk,v in f for k,s in known_smiles[fk].items()}
                deleted=A.BAD.compute_congener_exclusions(set(meta[mid]['truth_keys']),qr.primary_smiles,k2s,
                                                        regime='tier3b',tau_cluster=.72,fp_cache=known_fp_cache)
                deleted.update(meta[mid]['deleted_keys'])
                deleted_cache[mid]=sorted(deleted)
            ps=parents[parents.molecule_id==mid].to_dict('records')
            pex=A.BAD.compute_congener_exclusions(set(meta[mid]['truth_keys']),qr.primary_smiles,
                    {p['parent_key']:p['parent_smiles'] for p in ps},regime='tier3b',tau_cluster=.72)
            pex.update(meta[mid]['shortlist_keys'])
            # Every upstream retrieval arm is verified again here, before generation.
            assert not ({p['parent_key'] for p in ps}&pex),'retrieved parent exclusion failure'
            todo.append((mid,ps,f,pf,
                         {k:known[k] for k,v in f},deleted))
            if qi%100==0:
                A.dump(dc,deleted_cache)
                A.log(f'query/formula preparation {qi}/{len(q)}')
        A.dump(dc,deleted_cache)
        A.log(f'{len(todo)} generation tasks; blind query/formula encodings complete')
        if prepare_only:
            return
        def z(v):
            a=np.asarray(v,dtype=np.float64)
            return (a-a.mean())/max(float(a.std()),1e-8)
        n_done=0
        filename=f'generation_{arm}_smoke.jsonl.gz' if limit else f'generation_{arm}.jsonl.gz'
        path=A.HERE/filename
        if start and not prepare_only:
            assert path.exists(),'a continuation needs its preceding record'
        with gzip.open(path,'at' if start else 'wt') as out:
            # At most 4 processes: main neural scorer and 3 CPU generators.
            with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as ex:
                for mid,raw,counts,gen_seconds in ex.map(generate,todo,chunksize=1):
                    t0=time.perf_counter()
                    info=meta[mid]
                    arms={}
                    # H1 score normalization is per formula, then apply identical formula LLR to both arms.
                    for fk in set(r['formula_key'] for r in raw):
                        rs=[r for r in raw if r['formula_key']==fk]
                        for r,v in zip(rs,z([r['h1'] for r in rs])):
                            r['h1_z']=float(v)
                            r['rank_score_h1']=float(v+FORMULA_WEIGHT*r['formula_llr'])
                    for nf in (1,3):
                        rs=[r for r in raw if r['formula_rank']<=nf]
                        rs.sort(key=lambda r:(-r['rank_score_h1'],r['key']))
                        selected=[dict(r) for r in rs[:100]]
                        if selected:
                            scored=h2scorer.score_shortlist(mol_short=np.zeros(len(selected),dtype=np.int64),
                                smiles_short=[r['smiles'] for r in selected],mol_spectra={0:spectra[mid]},n_mol=1,
                                per_candidate_formula=True,infer_missing_adduct=True)
                            hz=z(scored['h2'])
                            for r,v,rawh in zip(selected,hz,scored['h2']):
                                r['h2']=float(rawh)
                                r['rank_score_combined']=float(.45*r['h1_z']+.55*v+FORMULA_WEIGHT*r['formula_llr'])
                            ranked=sorted(selected,key=lambda r:(-r['rank_score_combined'],r['key']))
                        else:
                            ranked=[]
                        truth=set(info['truth_keys'])
                        arms[str(nf)]={
                            'generated':bool(truth&{r['key'] for r in rs}),
                            'n_generated':len(rs),
                            'h1_hits':{str(k):bool(truth&{r['key'] for r in rs[:k]}) for k in (25,50,100)},
                            'hits':{str(k):bool(truth&{r['key'] for r in ranked[:k]}) for k in (25,50,100)},
                            'parent_p_hits':{str(p):bool(truth&{r['key'] for r in ranked if r['min_parent_rank']<=p})
                                             for p in (5,10,20,25)},
                            'top100':ranked,
                        }
                    info={k:v for k,v in info.items() if k not in ('deleted_keys','shortlist_keys','base_ranked_keys')}
                    record=dict(**info,retrieval_arm=arm,delta_pair_beam=2,intermediate_beam=2,
                                products_per_reaction=2,arms=arms,counts=counts,gen_seconds=gen_seconds,
                                score_seconds=time.perf_counter()-t0)
                    out.write(json.dumps(record,allow_nan=False)+'\n')
                    out.flush()
                    h2scorer._smi_cache.clear()
                    h2scorer._smi_formula_cache.clear()
                    h2scorer._smi_neutral_formula_cache.clear()
                    n_done+=1
                    if n_done%10==0 or n_done==1:
                        A.log(f'generation {n_done}/{len(todo)} gen={gen_seconds:.2f}s score={record["score_seconds"]:.2f}s raw={len(raw)}')


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--arm',choices=['h1','spectral'],default='h1')
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--count',type=int,default=0)
    ap.add_argument('--workers',type=int,choices=[1,2,3],default=3)
    a=ap.parse_args()
    run(a.limit,a.arm,a.prepare_only,a.start,a.count,a.workers)
