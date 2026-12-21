"""Answer-blind learned completion. Inputs are mass, visible relatives and fitted counts."""
from __future__ import annotations
from collections import Counter
from math import log
from dataclasses import dataclass
from rankers.dn15_learned.chemistry import parse, single_cuts, pair_cuts, join, mass as exact_mass
from predict.class3.generate import Candidate

ARMS=('matched_pairs','context_completion','motif_grammar')
RAW_LIMIT=4800
EXTRA_LIMIT=1200
ATTEMPT_LIMIT=20000
PARENT_LIMIT={'matched_pairs':100,'context_completion':100,'motif_grammar':32}


@dataclass
class Proposal:
    candidate: Candidate
    key: str
    composition: str
    score: float


def propose(arm,query_mass,relatives,model):
    """No IDs, conditions, labels, groups, query formulas or hidden structure stores."""
    from benchmark.scorer import key_and_composition
    if arm not in ARMS: raise ValueError(arm)
    tolerance=query_mass*5e-6
    found={}
    stats=Counter(attempts=0,sanitized=0,mass_valid=0,parents=0,masked_sites=0)
    stop=False
    for relative in relatives[:PARENT_LIMIT[arm]]:
        m=parse(relative.smiles)
        if m is None: continue
        stats['parents']+=1
        cuts=single_cuts(m)
        masks=pair_cuts(m,cuts) if arm=='motif_grammar' else cuts
        parent_products={}
        for cut in masks:
            stats['masked_sites']+=1
            if arm=='motif_grammar':
                options=model.completions(cut,query_mass-cut.core_mass,tolerance)
            else:
                options=[((f,),sc) for f,sc in model.replacements(arm,cut,query_mass-cut.core_mass,tolerance)]
            for motifs,score in options:
                stats['attempts']+=1
                s=join(cut.core,motifs)
                if s is not None:
                    stats['sanitized']+=1
                    product_mass=exact_mass(s)
                    if abs(product_mass-query_mass)<=tolerance+1e-8:
                        stats['mass_valid']+=1
                        # A replacement is one operation; a two-site completion is two.
                        names=(f'dn15_{arm}_site1',f'dn15_{arm}_site2') if arm=='motif_grammar' else (f'dn15_{arm}',)
                        adjusted=score+log(max(.05,float(relative.sim)))
                        prior=parent_products.get(s)
                        if prior is None or adjusted>prior[1]: parent_products[s]=(product_mass,adjusted,names)
                if stats['attempts']>=ATTEMPT_LIMIT or len(found)+len(parent_products)>=RAW_LIMIT:
                    stop=True
                    break
            if stop: break
        # products_min is the actual number of distinct products of this relative/rule family.
        for s,(product_mass,score,names) in sorted(parent_products.items()):
            provenance=(relative.rank,relative.key,names,len(parent_products))
            if s in found:
                old,oldscore=found[s]
                old.provenance.append(provenance)
                found[s]=(old,max(oldscore,score))
            else:
                found[s]=(Candidate(s,product_mass,provenance=[provenance]),score)
        if stop: break
    keyed={}
    invalid=0
    for s,(candidate,score) in sorted(found.items(),key=lambda x:(-x[1][1],x[0])):
        key,comp=key_and_composition(s)
        if key is None:
            invalid+=1
            continue
        if key in keyed:
            keyed[key].candidate.provenance.extend(candidate.provenance)
            continue
        candidate.key=key
        keyed[key]=Proposal(candidate,key,comp,score)
    stats.update(raw_smiles=len(found),raw_valid_keys=len(keyed),invalid_metric_keys=invalid,
                 search_saturated=int(stop),attempt_saturated=int(stats['attempts']>=ATTEMPT_LIMIT))
    return list(keyed.values()),dict(stats)


def augment(baseline,proposals):
    """Preserve all baseline rows/provenance and give new keys a separate 1,200-candidate budget."""
    from benchmark.scorer import key_and_composition
    base_keys={c.key or key_and_composition(c.smiles)[0] for c in baseline}
    fresh=[p for p in proposals if p.key not in base_keys]
    fresh.sort(key=lambda p:(-p.score,p.candidate.smiles))
    chosen=fresh[:EXTRA_LIMIT]
    raw=sorted([*baseline,*(p.candidate for p in fresh)],key=lambda c:c.smiles)
    capped=sorted([*baseline,*(p.candidate for p in chosen)],key=lambda c:c.smiles)
    return raw,capped,{'raw_new':len(fresh),'added':len(chosen),'cap_saturated':len(fresh)>EXTRA_LIMIT}
