"""Float32/64 all-ten-adduct correspondence; explicit fragment-carrier hypotheses.

All neutral assignments are integer formulas (top four, mode then mass error),
not equality on averaged soft assignments. H rearrangement requires identical
heavy atoms and a difference of one or two H atoms. Dehydrated precursors use a
reduced assignment bound; complementary cleavage is masked for those views.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from pipeline.subformula_ranker import tokenizer as T

CARRIERS = {
    "[M+H]+": (T.PROTON,), "[M+Na]+": (T.NA_ION,T.PROTON),
    "[M+K]+": (T.K_ION,T.PROTON), "[M+NH4]+": (T.NH4_ION,T.PROTON),
    "[M-H2O+H]+": (T.PROTON,), "[M-2H2O+H]+": (T.PROTON,),
    "[M-H]-": (-T.PROTON,), "[M+CH2O2-H]-": (T.HCOO_ION,-T.PROTON),
    "[M+Cl]-": (T.CL_ION,-T.PROTON,), "[M-H2O-H]-": (-T.PROTON,),
}
DEHYD = {"[M-H2O+H]+":1,"[M-2H2O+H]+":2,"[M-H2O-H]-":1}
FEATURES = ("shared_neutral_fragment", "h_rearrangement_heavy_identical", "complementary_cleavage",
            "na_exchange", "k_exchange", "nh4_exchange", "formate_exchange", "chloride_exchange", "dehydration")
STRATA = ("all", "intensity_ge_5pct", "mz_ge_150", "intensity_ge_5pct_and_mz_ge_150")
HBIT = 1 << 47
HMASK = 0x3FF << 47


def tolerance(m1,m2,dtype=np.float64):
    a,b = np.asarray(m1,dtype=dtype),np.asarray(m2,dtype=dtype)
    return np.maximum(dtype(0.003),dtype(15e-6)*np.maximum(a,b))


def kernel(m1,m2,target=0.0,*,summed=False,dtype=np.float64):
    a,b=np.asarray(m1,dtype=dtype)[:,None],np.asarray(m2,dtype=dtype)[None,:]
    err = (a+b if summed else a-b)-dtype(target)
    sigma = tolerance(a,b,dtype)
    return np.exp(dtype(-0.5)*(err/sigma)**2)


def filter_peaks(mz,inten,precursor=0.0):
    m,it=np.asarray(mz,np.float64),np.asarray(inten,np.float64)
    ok=np.isfinite(m)&np.isfinite(it)&(m>0)&(it>0)
    if precursor>0:
        ok &= m < precursor-1.5
    m,it=m[ok],it[ok]
    if not len(m):
        return m,it
    it=it/it.max()
    ok=it>=0.01
    m,it=m[ok],it[ok]
    if len(m)>64:
        ix=np.argsort(it)[-64:]
        m,it=m[ix],it[ix]
    ix=np.argsort(m)
    return m[ix],it[ix]


def neutral_assignments(mz,formula,adduct):
    """Use tokenizer's enumerator with zero ion additions to retain neutral keys."""
    parent=T.formula_to_parent_counts(formula).copy()
    nwater=DEHYD.get(adduct,0)
    parent[1]=max(0,int(parent[1])-2*nwater)
    parent[3]=max(0,int(parent[3])-nwater)
    # Parent bounds use formula.rules C,H,N,O order (the output ion keys
    # use C,H,O,N, which is deliberately a different representation).
    args=[int(x) for x in parent]
    out=[]
    for mass in mz:
        candidates={}
        for carrier in CARRIERS.get(adduct,()):
            keys=np.empty(T.MAX_CANDS_PER_PEAK,np.uint64)
            modes=np.empty(T.MAX_CANDS_PER_PEAK,np.int8)
            errs=np.empty(T.MAX_CANDS_PER_PEAK,np.float64)
            rdbe=np.empty(T.MAX_CANDS_PER_PEAK,np.int32)
            n=T._enum_channel_into_buf(float(mass),max(.003,15e-6*float(mass)),float(carrier),*args,
                0,0,0,0,0,0, 0,1,0,2,0,0, keys,modes,errs,rdbe,0)
            for i in range(n):
                k=int(keys[i]); val=(int(modes[i]),abs(float(errs[i])))
                if k not in candidates or val<candidates[k]:
                    candidates[k]=val
        out.append(tuple(sorted(candidates,key=lambda k:(candidates[k],k))[:4]))
    return out


@dataclass
class View:
    uid: str
    mz: np.ndarray
    inten: np.ndarray
    adduct: str
    formula: str
    mass: float
    formulas: list

    @classmethod
    def make(cls,uid,mz,inten,adduct,formula,mass,precursor=0):
        m,it=filter_peaks(mz,inten,precursor)
        return cls(uid,m,it,adduct,formula,mass,neutral_assignments(m,formula,adduct))


def formula_edges(a,b,h_rearr=False):
    edges=np.zeros((len(a.mz),len(b.mz)),bool)
    lookup={}
    for j,ks in enumerate(b.formulas):
        for k in ks:
            lookup.setdefault(k,[]).append(j)
    for i,ks in enumerate(a.formulas):
        for k in ks:
            if not h_rearr:
                edges[i,lookup.get(k,[])]=True
            else:
                h=(k & HMASK)>>47
                for d in (-2,-1,1,2):
                    if 0<=h+d<=1023:
                        edges[i,lookup.get(k+d*HBIT,[])]=True
    return edges


def relation_strengths(a,b,dtype=np.float64):
    z=np.zeros((len(a.mz),len(b.mz)),dtype)
    d={k:z.copy() for k in FEATURES}
    d[FEATURES[0]]=formula_edges(a,b)*shared_mass_kernel(a,b,dtype)
    h_mass=z.copy()
    for ca in CARRIERS.get(a.adduct,()):
        for cb in CARRIERS.get(b.adduct,()):
            for dh in (-2,-1,1,2):
                target=dtype(ca)-dtype(cb)+dtype(dh)*dtype(T.M_H)
                h_mass=np.maximum(h_mass,kernel(a.mz,b.mz,target,dtype=dtype))
    d[FEATURES[1]]=formula_edges(a,b,True)*h_mass
    opposite=a.adduct.endswith('+')!=b.adduct.endswith('+')
    if opposite and a.adduct not in DEHYD and b.adduct not in DEHYD:
        for ca in CARRIERS.get(a.adduct,()):
            for cb in CARRIERS.get(b.adduct,()):
                target=dtype(a.mass)+dtype(ca)+dtype(cb)
                d[FEATURES[2]]=np.maximum(d[FEATURES[2]],kernel(a.mz,b.mz,target,summed=True,dtype=dtype))
    specs=[("na_exchange","[M+Na]+","[M+H]+",T.NA_ION-T.PROTON),
           ("k_exchange","[M+K]+","[M+H]+",T.K_ION-T.PROTON),
           ("nh4_exchange","[M+NH4]+","[M+H]+",T.NH4_ION-T.PROTON),
           ("formate_exchange","[M+CH2O2-H]-","[M-H]-",T.HCOO_ION+T.PROTON),
           ("chloride_exchange","[M+Cl]-","[M-H]-",T.CL_ION+T.PROTON)]
    for name,add,base,shift in specs:
        if a.adduct==add and b.adduct==base:
            d[name]=kernel(a.mz,b.mz,shift,dtype=dtype)
        elif b.adduct==add and a.adduct==base:
            d[name]=kernel(a.mz,b.mz,-shift,dtype=dtype)
    diff=DEHYD.get(b.adduct,0)-DEHYD.get(a.adduct,0)
    if a.adduct.endswith('+')==b.adduct.endswith('+') and diff!=0:
        for ca in CARRIERS.get(a.adduct,()):
            for cb in CARRIERS.get(b.adduct,()):
                target=dtype(ca)-dtype(cb)+dtype(diff)*dtype(T.M_H2O)
                d["dehydration"]=np.maximum(d["dehydration"],kernel(a.mz,b.mz,target,dtype=dtype))
    return d


def edge_matrices(a,b,dtype=np.float64):
    return {k:v>=np.exp(-.5) for k,v in relation_strengths(a,b,dtype).items()}


def stratum_mask(a,b,stratum):
    ma,mb=np.ones(len(a.mz),bool),np.ones(len(b.mz),bool)
    if "5pct" in stratum:
        ma &= a.inten>=.05
        mb &= b.inten>=.05
    if "150" in stratum:
        ma &= a.mz>=150
        mb &= b.mz>=150
    return ma[:,None]&mb[None,:]


def pair_statistics(a,b,*,dtype=np.float64):
    e=edge_matrices(a,b,dtype)
    out=np.zeros((3,len(STRATA),len(FEATURES)),np.float64)
    for si,s in enumerate(STRATA):
        mask=stratum_mask(a,b,s)
        allowed_a=mask.any(axis=1)
        allowed_b=mask.any(axis=0)
        denom=int(allowed_a.sum()+allowed_b.sum())
        iw=float(a.inten[allowed_a].sum()+b.inten[allowed_b].sum())
        for fi,f in enumerate(FEATURES):
            hit=e[f]&mask
            ha,hb=hit.any(axis=1),hit.any(axis=0)
            out[0,si,fi]=float(hit.any())
            out[1,si,fi]=(ha.sum()+hb.sum())/max(1,denom)
            out[2,si,fi]=(a.inten[ha].sum()+b.inten[hb].sum())/max(1e-12,iw)
    return out


def pair_rates(a,b,*,dtype=np.float64):
    return pair_statistics(a,b,dtype=dtype)[0]


def shared_mass_kernel(a,b,dtype=np.float64):
    out=np.zeros((len(a.mz),len(b.mz)),dtype)
    for ca in CARRIERS.get(a.adduct,()):
        for cb in CARRIERS.get(b.adduct,()):
            out=np.maximum(out,kernel(a.mz,b.mz,dtype(ca)-dtype(cb),dtype=dtype))
    return out


def candidate_explanation(obs_a,obs_b,sim_a,sim_b):
    """Fraction of observed edges explained by candidate-specific simulated pairs.

    Both simulated endpoints must match and their edge must belong to the union
    of shared-neutral, H-rearrangement and complementary relations. The observed
    and simulated edge need not have the same particular relation type.
    """
    obs=edge_matrices(obs_a,obs_b)
    sim=edge_matrices(sim_a,sim_b)
    pa=shared_mass_kernel(obs_a,sim_a)>=np.exp(-.5)
    pb=shared_mass_kernel(obs_b,sim_b)>=np.exp(-.5)
    ma,mb=pa.astype(np.float32),pb.astype(np.float32)
    observed=obs[FEATURES[0]]|obs[FEATURES[1]]|obs[FEATURES[2]]
    simulated=sim[FEATURES[0]]|sim[FEATURES[1]]|sim[FEATURES[2]]
    covered=(ma@simulated.astype(np.float32)@mb.T)>0
    ow=np.sqrt(obs_a.inten[:,None]*obs_b.inten[None,:])
    sw=np.sqrt(sim_a.inten[:,None]*sim_b.inten[None,:])
    # Maximum support avoids rewarding candidate peak multiplicity.
    salience=np.zeros(observed.shape,np.float64)
    for si in range(len(sim_a.mz)):
        neg_best=np.max(pb*(simulated[si]*np.sqrt(sim_b.inten))[None,:],axis=1,initial=0.)
        support=pa[:,si,None]*np.sqrt(sim_a.inten[si])*neg_best[None,:]
        salience=np.maximum(salience,support)
    # Single-view endpoint support, with no cross-view relation information.
    ea,eb=pa.any(axis=1),pb.any(axis=1)
    wa=np.max(pa*np.sqrt(sim_a.inten)[None,:],axis=1,initial=0.)
    wb=np.max(pb*np.sqrt(sim_b.inten)[None,:],axis=1,initial=0.)
    independent=ea[:,None]&eb[None,:]
    independent_salience=wa[:,None]*wb[None,:]
    n=int(observed.sum())
    denom=max(1e-12,float((observed*ow).sum()))
    cross=float((observed&covered).sum()/max(1,n))
    weighted=float((observed*ow*salience).sum()/denom)
    single=float((observed&independent).sum()/max(1,n))
    single_weighted=float((observed*ow*independent_salience).sum()/denom)
    return {"unweighted":cross,"salience_weighted":weighted,
            "factorized_unweighted":single,"factorized_salience_weighted":single_weighted,
            "incremental_unweighted":cross-single,"incremental_salience_weighted":weighted-single_weighted,
            "single_view_pos":float(ea.mean()) if len(ea) else 0.,
            "single_view_neg":float(eb.mean()) if len(eb) else 0.,
            "single_view_pos_intensity":float((ea*obs_a.inten).sum()/max(1e-12,float(obs_a.inten.sum()))),
            "single_view_neg_intensity":float((eb*obs_b.inten).sum()/max(1e-12,float(obs_b.inten.sum()))),
            "observed_edges":n}
