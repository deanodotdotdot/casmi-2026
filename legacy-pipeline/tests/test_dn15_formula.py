"""Mechanism and leakage-boundary checks on synthetic inputs only."""
from dataclasses import fields
import copy

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from predict.class3.generate import Candidate, Relative
from rankers.dn15_formula import generators as G
from rankers.dn15_formula.run import narrow_input, fresh_candidates, candidate_rows, candidates


def query(smi):
    return G.Query(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi)),
                   (Relative('visible',smi,1,.7,.5),),())


def test_double_edge_swap_preserves_degrees_and_changes_multiple_bonds():
    m=G.kekule('CC1CCC(CC)CC1')
    initial={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds()}
    valid=[]
    for q in G.edge_moves(m):
        assert [a.GetDegree() for a in q.GetAtoms()]==[a.GetDegree() for a in m.GetAtoms()]
        edges={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in q.GetBonds()}
        assert len(initial-edges)==len(edges-initial)==2
        s=G.canonical(q)
        if s and G.formula(q)==G.formula(m):
            valid.append(s)
    assert 'CCC1CCC(CC)C1' in valid
    two_steps,_=G.graph_candidates(query('CC1CCC(CC)CC1'),'edge_swap')
    assert any(c.smiles=='CC(C)C1CCCCC1' and any(len(p[2])==2 for p in c.provenance) for c in two_steps)


def test_atom_bond_reconstruction_coordinates_four_changes():
    m=G.kekule('CCCOC(C)=O')
    valid=[]
    for q in G.atom_bond_moves(m):
        assert sum(a.GetAtomicNum()!=b.GetAtomicNum() for a,b in zip(m.GetAtoms(),q.GetAtoms()))==2
        assert sum(a.GetBondType()!=b.GetBondType() for a,b in zip(m.GetBonds(),q.GetBonds()))==2
        assert [(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds()]==[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in q.GetBonds()]
        s=G.canonical(q)
        if s and G.formula(q)==G.formula(m):
            valid.append(s)
    assert 'CC(O)CCC=O' in valid


@pytest.mark.parametrize('arm',G.ARMS)
def test_deterministic_valid_formula_candidates(arm):
    q=query('CCCOC(C)=O')
    first,stats=G.generate(q,arm)
    G.generate(query('CC(C)CC(=O)NC'),arm)
    second,_=G.generate(q,arm)
    assert first and candidate_rows(first)==candidate_rows(second)
    assert stats['attempts'] <= (3*G.BEAM_ATTEMPTS if arm=='formula_beam' else G.GRAPH_ATTEMPTS)
    for c in first:
        m=Chem.MolFromSmiles(c.smiles)
        assert m is not None and len(Chem.GetMolFrags(m))==1
        assert abs(Descriptors.ExactMolWt(m)-q.mass)<=q.mass*5e-6
        if arm!='formula_beam':
            assert G.formula(m)=='C5H10O2'


def test_formula_beam_is_parent_free_and_constructs_from_blocks():
    q=query('CCCOC(C)=O')
    plain=G.Query(q.mass,(),())
    a,stats=G.generate(plain,'formula_beam')
    b,_=G.generate(q,'formula_beam')
    assert candidate_rows(a)==candidate_rows(b)
    assert a and stats['parents']==0
    assert all(not c.provenance for c in a)
    assert any(Chem.MolFromSmiles(c.smiles).GetNumHeavyAtoms()>6 for c in a)


def test_generation_input_allowlist_excludes_answer_features():
    assert {f.name for f in fields(G.Query)}=={'mass','relatives','spectra'}
    good={'molecule_id':'id','condition':'exact','mass':100.,'references':[],'spectra':[]}
    assert narrow_input(good).mass==100
    for field in ('answer','formula','fp','group','scaffold'):
        with pytest.raises(AssertionError):
            narrow_input({**good,field:'secret'})


def test_metric_key_dedup_does_not_mutate_or_displace_baseline():
    # Enol/ketone canonicalization and stereochemistry follow the competition key.
    base=[Candidate('CC(=O)C',58.041865,provenance=[(1,'x',('old',),1)])]
    before=copy.deepcopy(candidate_rows(base))
    extra=[Candidate('CC(O)=C',58.041865),Candidate('CCC=O',58.041865),Candidate('bad',58.)]
    fresh,invalid=fresh_candidates(base,extra)
    assert candidate_rows(base)==before
    assert [c.smiles for c in fresh]==['CCC=O'] and invalid==1
    assert candidate_rows(candidates(before))==before


def test_mass_gate_and_actual_formula_inference():
    q=query('CCO')
    formulas,_=G.infer_formulas(G.Query(q.mass,(),()))
    assert ((2,0,1,0,0,0,0,0),6,'C2O1',None) in formulas
    wrong=G.Query(q.mass+1,q.relatives,())
    assert not G.graph_candidates(wrong,'edge_swap')[0]


def test_large_parent_proposals_are_lazy_and_deterministic():
    from itertools import islice
    m=G.kekule('COC(=O)'+'C'*25+'NCC(=O)O')
    # A bounded prefix does not allocate/sort the complete atom-pair x bond-pair grid.
    first=[Chem.MolToSmiles(x) for x in islice(G.atom_bond_moves(m),31)]
    second=[Chem.MolToSmiles(x) for x in islice(G.atom_bond_moves(m),31)]
    assert len(first)==31 and first==second


def test_worker_artifacts_keep_generation_separate_and_retain_control(tmp_path,monkeypatch):
    from rankers.dn15_formula import run as R
    monkeypatch.setattr(R,'BUILD',tmp_path)
    monkeypatch.setattr(R,'CFG',{**R.CFG,'model':str(R.ROOT/'predict/class3/channel_c3.json')})
    R.init_generation()
    q=query('CCCOC(C)=O')
    safe={'molecule_id':'synthetic','condition':'exact','mass':q.mass,
          'references':[['visible','CCCOC(C)=O',1,.7,.5,.6,0.]],'spectra':[]}
    R.one_generate((R.CONTROL,safe))
    base=R.read_gz(R.path_for(R.CONTROL,safe))
    for arm in G.ARMS:
        R.one_generate((arm,safe))
        generated=R.read_gz(R.path_for(arm,safe))
        assert generated['base']==base['base']
        assert generated['raw_extra']
        assert all('is_answer' not in c for c in generated['raw_extra'])
        assert len({c['key'] for c in generated['raw_extra']})==len(generated['raw_extra'])
        assert not base['base']  # shared generator deliberately skips a same-mass seed
        evaluation={'molecule_id':'synthetic','condition':'exact','group':'synthetic',
                    'original_panel':False,'cost_id':False,'answer':generated['raw_extra'][0]['smiles']}
        judged=R.one_coverage((arm,evaluation,0,False))
        assert judged['raw_reached'] and judged['reached'] and not judged['base_reached']
    from rankers.dn15_formula.verify import verify_job
    audited=verify_job(safe)
    assert all(audited[a]['views']==1 and audited[a]['independent_identity_samples']==1 for a in G.ARMS)
    assert all(audited[a]['baseline_unique_valid_keys']==0 and audited[a]['capped_unique_valid_keys']>0 for a in G.ARMS)
    # A duplicate metric key must fail even if both SMILES are valid products.
    import gzip,json
    path=R.path_for(G.ARMS[0],safe)
    damaged=R.read_gz(path)
    damaged['raw_extra'].append(copy.deepcopy(damaged['raw_extra'][0]))
    with gzip.open(path,'wt') as f:json.dump(damaged,f)
    with pytest.raises(AssertionError):verify_job(safe)


def test_formula_cache_reuses_exact_query_only_computation(tmp_path,monkeypatch):
    from rankers.dn15_formula import run as R
    monkeypatch.setattr(R,'BUILD',tmp_path)
    q=query('CCCOC(C)=O')
    raw,first=R.formula_products(q)
    R.clear_caches()
    cached,second=R.formula_products(G.Query(q.mass,(),()))
    assert not first['formula_cache_hit'] and second['formula_cache_hit']
    assert candidate_rows(raw)==candidate_rows(cached)
    direct,_=G.generate(q,'formula_beam')
    # Both an empty and a populated control retain exactly the same new keys
    # and order through the cached and uncached execution paths.
    for base in ([],[raw[0]]):
        expected,invalid=R.fresh_candidates(base,copy.deepcopy(direct))
        actual,invalid_cached=R.fresh_candidates(base,copy.deepcopy(cached))
        assert candidate_rows(actual)==candidate_rows(expected)
        assert invalid==invalid_cached
def test_recovery_is_path_only_and_keeps_external_inputs():
    from pathlib import Path
    from rankers.dn15_formula.recovered import resolve, RECOVERED
    assert resolve('/home/dean/mass-spec-c3-round10/predict/merge_params.json') == RECOVERED/'predict/merge_params.json'
    shared=Path('/home/dean/mass-spec/build/ranker/checkpoints/final/best.pt')
    assert resolve(shared) == shared
    neighbor=Path('/home/dean/mass-spec-c3-round10-other/file')
    assert resolve(neighbor) == neighbor

