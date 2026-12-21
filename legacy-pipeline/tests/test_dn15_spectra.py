"""Mechanism tests use synthetic spectra and structures, never DEV answers."""
from dataclasses import fields
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors
from predict.class3.generate import Relative
from clean.adducts import PROTON, NA
from rankers.dn15_spectra.generate import (Query,ObservedSpectrum,fragment,pieces,join,generate,ARMS,EXTRA_CAP)


def mass(s):
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(s))


def spec(masses,carrier=PROTON,noise=0):
    mz=tuple(sorted([x+carrier for x in masses]+([19.123+noise] if noise else [])))
    return ObservedSpectrum(mz,tuple(1/len(mz) for _ in mz),(carrier,))


def fixture(arm):
    if arm in ('complement','loss_paths'):
        target='CCOC(=O)c1ccccc1'
        rels=(Relative('tol','Cc1ccccc1',1),Relative('acet','COC(C)=O',2),Relative('prop','CCCO',3),Relative('ethylacet','CCOC(C)=O',4))
        a=fragment('*c1ccccc1').mass
        b=fragment('*C(=O)O*').mass
        masses=[a,mass(target)-a] if arm=='complement' else [a,a+b]
        specs=(spec(masses),)
    else:
        target='COc1ccc(C(C)=O)cc1'
        rels=(Relative('xyl','Cc1ccc(C)cc1',1),Relative('acet','CC(C)=O',2),Relative('anis','COc1ccccc1',3))
        core=fragment('*c1ccc(*)cc1').mass
        tail=fragment('*OC').mass
        specs=(spec([core,tail],noise=1),spec([core,tail],NA,noise=2))
    return target,Query(mass(target),rels,specs)


@pytest.mark.parametrize('arm',ARMS)
def test_real_assembly_and_spectral_gate(arm):
    target,q=fixture(arm)
    raw,cap,stats=generate(arm,q)
    target=Chem.MolToSmiles(Chem.MolFromSmiles(target))
    assert target in {p.candidate.smiles for p in raw}
    assert stats['attempts'] and stats['valid_assemblies']
    assert len(cap)<=EXTRA_CAP
    for p in raw:
        assert p.candidate.key and abs(p.candidate.mass-q.mass)<=5e-6*q.mass
        assert all(pr[3]>0 for pr in p.candidate.provenance)
        assert all(set().union(*map(set,t['donor_keys']))<= {r.key for r in q.relatives} for t in p.traces)
    assert generate(arm,Query(q.mass,q.relatives,()))[0]==[]


def test_consensus_requires_two_spectra():
    _,q=fixture('consensus_core')
    assert generate('consensus_core',Query(q.mass,q.relatives,q.spectra[:1]))[0]==[]


@pytest.mark.parametrize('arm',ARMS)
def test_deterministic_order_and_local_vocabulary(arm):
    _,q=fixture(arm)
    sig=lambda out:[(p.candidate.smiles,p.candidate.provenance,p.support) for p in out[0]]
    first=sig(generate(arm,q))
    assert first==sig(generate(arm,Query(q.mass,tuple(reversed(q.relatives)),q.spectra)))
    assert not generate(arm,Query(q.mass,(),q.spectra))[0]
    assert first==sig(generate(arm,q))


def test_input_contract_cannot_carry_answer_features():
    assert [x.name for x in fields(Query)]==['mass','relatives','spectra']
    assert [x.name for x in fields(ObservedSpectrum)]==['mz','weights','carriers']
    with pytest.raises(TypeError):
        Query(100.,(),(),answer='CC')


def test_attachment_mass_and_ports():
    a,b=fragment('*c1ccccc1'),fragment('*C(=O)OCC')
    s,m=join((a,b),[((0,0),(1,0))])
    assert s=='CCOC(=O)c1ccccc1'
    assert abs(m-a.mass-b.mass)<1e-6
    assert join((a,b),[]) is None
    assert fragment('*[N+](C)(C)C') is None
    r=Relative('m','CCOC(=O)c1ccccc1',1)
    assert all(len(f.ports)==2 for f in pieces(r,pairs=True))


def test_duplicate_query_exports_do_not_create_consensus():
    _,q=fixture('consensus_core')
    a=q.spectra[0]
    twin=ObservedSpectrum(tuple(m+1e-5 for m in a.mz),a.weights,a.carriers)
    assert not generate('consensus_core',Query(q.mass,q.relatives,(a,twin)))[0]


def test_adapter_drops_answer_columns_and_respects_adducts():
    import pandas as pd
    from rankers.dn15_spectra.run import clean_spectra
    rows=pd.DataFrame([{'ms2_mzs':[51.,70.],'ms2_normalized_intensities':[1.,.5],
                        'precursor_mz':100.,'adduct':'[M+Na]+','answer':'poison','formula':'poison','fp':'poison'}])
    s=clean_spectra(rows)
    assert len(s)==1 and set(s[0].carriers)=={PROTON,NA}
    assert s==clean_spectra(rows.drop(columns=['answer','formula','fp']))
    assert s==clean_spectra(pd.concat([rows,rows]))
    rows['adduct']='[M+2H]2+'
    assert clean_spectra(rows)==()


def test_frozen_feature_semantics_for_multi_piece_derivation():
    import numpy as np
    import pandas as pd
    from predict.class3.channel import base_features,ChannelModel,COL
    from rankers.dn15_spectra.run import CFG
    target,q=fixture('loss_paths')
    raw,_,_=generate('loss_paths',q)
    cs=[p.candidate for p in raw]
    analogues={r.key:(.4,.3,.4,0.) for r in q.relatives}
    rows=pd.DataFrame([{'ms2_mzs':q.spectra[0].mz,'ms2_normalized_intensities':[1.]*len(q.spectra[0].mz),
                       'precursor_mz':q.mass+PROTON,'adduct':'[M+H]+'}])
    X=base_features(cs,analogues,None,rows,1)
    assert np.all(X[:,COL['n_edits']]==3)
    assert np.all(X[:,COL['single']]==0)
    assert np.all(X[:,COL['products_min']]>0)
    model=ChannelModel.read(CFG['model'])
    p=model.proba(X,cs)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()


def test_recovery_requires_original_bytes_and_does_not_mask_drift(tmp_path,monkeypatch):
    import hashlib
    from rankers.dn15_spectra import recovery
    original=tmp_path/'missing'
    mirror=tmp_path/'mirror';mirror.mkdir()
    monkeypatch.setattr(recovery,'ORIGINAL',original)
    monkeypatch.setattr(recovery,'MIRROR',mirror)
    expected=hashlib.sha256(b'original bytes').hexdigest()
    recovered=mirror/'table';recovered.write_bytes(b'original bytes')
    assert recovery.resolve_pinned(original/'table',expected)==recovered
    with pytest.raises(ValueError):
        recovery.resolve_pinned(original/'table','0'*64)
    original.mkdir();(original/'table').write_bytes(b'changed bytes')
    with pytest.raises(ValueError):
        recovery.resolve_pinned(original/'table',expected)
    with pytest.raises(FileNotFoundError):
        recovery.resolve_pinned(original/'unrecovered',expected)
