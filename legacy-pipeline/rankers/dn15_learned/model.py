"""Sparse fitted proposal distributions, learned only from a filtered structure corpus."""
from __future__ import annotations
from collections import Counter, defaultdict
from math import log
from bisect import bisect_left, bisect_right
from rankers.dn15_learned.chemistry import mass, parse, single_cuts, pair_cuts


def token(*values): return '\t'.join(values)


def examples(smiles):
    m=parse(smiles)
    if m is None: return None
    singles=single_cuts(m)
    pairs=pair_cuts(m,singles)
    return {'single': sorted({(c.core,c.motif,c.env1,c.env2) for c in singles}),
            'pair': sorted({(p.scaffold[0],p.scaffold[1],p.envs[0],p.envs[1],*p.motifs) for p in pairs})}


def fit(examples_iter):
    """Fit three mechanisms; statistics count masked examples from distinct source molecules."""
    core=defaultdict(Counter)
    env_of={}
    ctx1,ctx2=defaultdict(Counter),defaultdict(Counter)
    grammar=defaultdict(Counter)
    copair=Counter()
    n=0
    unavailable=0
    for example in examples_iter:
        if example is None: continue
        n+=1
        for c,f,e1,e2 in example['single']:
            core[c][f]+=1
            env_of[c]=e1
            ctx1[e1][f]+=1
            ctx2[e2][f]+=1
        for exact,coarse,e1,e2,f1,f2 in example['pair']:
            unavailable+=int(exact=='__unavailable__')
            contexts=['coarse:'+coarse] if exact=='__unavailable__' else ['exact:'+exact,'coarse:'+coarse]
            for sc in contexts:
                grammar[token(sc,e1)][f1]+=1
                grammar[token(sc,e2)][f2]+=1
            copair[token(coarse,*sorted((f1,f2)))]+=1
    mmp=defaultdict(Counter)
    matched_cores=0
    for c,counts in core.items():
        opts=sorted(counts,key=lambda f:(-counts[f],f))[:64]
        if len(opts)<2: continue
        matched_cores+=1
        for a in opts:
            for b in opts:
                if a!=b: mmp[token(a,env_of[c])][b]+=1
    def pack(table,limit):
        return {k:dict(sorted(v.items(),key=lambda z:(-z[1],z[0]))[:limit]) for k,v in sorted(table.items())}
    doc={'format':1,'mmp':pack(mmp,512),'ctx1':pack(ctx1,4096),'ctx2':pack(ctx2,4096),
         'grammar':pack(grammar,512),'copair':dict(sorted(copair.items())),
         'stats':{'molecules':n,'distinct_cores':len(core),'matched_cores':matched_cores,
                  'mmp_contexts':len(mmp),'context1':len(ctx1),'context2':len(ctx2),'grammar_contexts':len(grammar),'generic_scaffold_unavailable_pair_examples':unavailable}}
    motifs=set()
    for table in ('mmp','ctx1','ctx2','grammar'):
        for values in doc[table].values(): motifs.update(values)
    doc['masses']={f:mass(f) for f in sorted(motifs)}
    doc['stats']['motifs']=len(motifs)
    return doc


class Model:
    def __init__(self,doc):
        self.doc=doc
        self.index={}
        self.totals={}
        self.top={}
        for kind in ('mmp','ctx1','ctx2','grammar'):
            for key,counts in doc[kind].items():
                fs=sorted(counts,key=lambda f:(doc['masses'][f],f))
                self.index[(kind,key)]=([doc['masses'][f] for f in fs],fs)
                self.totals[(kind,key)]=sum(counts.values())
                self.top[(kind,key)]=sorted(counts,key=lambda f:(-counts[f],f))

    def match(self,kind,key,target,tolerance):
        masses,fs=self.index.get((kind,key),([],[]))
        return fs[bisect_left(masses,target-tolerance):bisect_right(masses,target+tolerance)]

    def probability(self,kind,key,f):
        return self.doc[kind].get(key,{}).get(f,0)/max(1,self.totals.get((kind,key),0))

    def replacements(self,arm,cut,target,tolerance):
        if arm=='matched_pairs':
            key=token(cut.motif,cut.env1)
            matches=self.match('mmp',key,target,tolerance)
            score=lambda f:self.probability('mmp',key,f)
        elif arm=='context_completion':
            matches=set(self.match('ctx1',cut.env1,target,tolerance))|set(self.match('ctx2',cut.env2,target,tolerance))
            score=lambda f:.75*self.probability('ctx2',cut.env2,f)+.25*self.probability('ctx1',cut.env1,f)
        else: raise ValueError(arm)
        vals=[(f,log(max(score(f),1e-15))) for f in matches if f!=cut.motif]
        return sorted(vals,key=lambda x:(-x[1],x[0]))[:32]

    def grammar_key(self,scaffold,env):
        key=token('exact:'+scaffold[0],env)
        if key in self.doc['grammar']: return key
        return token('coarse:'+scaffold[1],env)

    def completions(self,pair,target,tolerance):
        keys=[self.grammar_key(pair.scaffold,e) for e in pair.envs]
        found={}
        for first in (0,1):
            second=1-first
            for f in self.top.get(('grammar',keys[first]),[])[:64]:
                if f==pair.motifs[first]: continue
                residual=target-self.doc['masses'][f]
                opts=self.match('grammar',keys[second],residual,tolerance)
                opts=sorted(opts,key=lambda z:(-self.doc['grammar'][keys[second]][z],z))[:16]
                for g in opts:
                    if g==pair.motifs[second]: continue
                    fs=(f,g) if first==0 else (g,f)
                    co=self.doc['copair'].get(token(pair.scaffold[1],*sorted(fs)),0)
                    score=sum(log(max(self.probability('grammar',k,x),1e-15)) for k,x in zip(keys,fs))+.25*log(1+co)
                    found[fs]=score
        return sorted(found.items(),key=lambda z:(-z[1],z[0]))[:64]
