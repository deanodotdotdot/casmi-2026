"""Mechanism, reconstruction, order and answer-blindness contracts for learned completion."""
import copy
import inspect
import json
import pytest
from rdkit import Chem
from benchmark.scorer import key_and_composition
from predict.class3.generate import Candidate, Relative
from rankers.dn15_learned.chemistry import canonical, parse, mass, single_cuts, pair_cuts, join
from rankers.dn15_learned.model import Model, examples, fit
from rankers.dn15_learned.generate import ARMS, EXTRA_LIMIT, propose, augment

TRAIN=['COc1ccccc1','CCOc1ccccc1','COc1ccc(F)cc1','CCOc1ccc(F)cc1',
       'COc1ccc(OCC)cc1','CCCOc1ccc(OCCCC)cc1']

@pytest.fixture(scope='module')
def model(): return Model(fit(map(examples,TRAIN)))

@pytest.mark.parametrize('s',TRAIN+['CC(=O)NCCc1ccccc1'])
def test_masked_reconstruction_and_mass_conservation(s):
    cuts=single_cuts(s)
    assert cuts
    for c in cuts:
        assert join(c.core,[c.motif])==canonical(parse(s))
        assert c.core_mass+c.motif_mass==pytest.approx(mass(s),abs=1e-8)
    for p in pair_cuts(s):
        assert join(p.core,p.motifs)==canonical(parse(s))
        assert p.core_mass+sum(mass(f) for f in p.motifs)==pytest.approx(mass(s),abs=1e-8)

@pytest.mark.parametrize('arm,parent,target',[
    ('matched_pairs','COc1ccc(N)cc1','CCOc1ccc(N)cc1'),
    # The old motif was never a training motif: context completion need not learn an old->new rule.
    ('context_completion','CCCCCCOc1ccc(N)cc1','CCOc1ccc(N)cc1'),
    ('motif_grammar','CCCCCOc1ccc(OCCCCC)cc1','COc1ccc(OCCCC)cc1'),
])
def test_learned_mechanism_generates_unseen_target(model,arm,parent,target):
    assert canonical(parse(target)) not in {canonical(parse(s)) for s in TRAIN}
    raw,stats=propose(arm,mass(target),[Relative('visible',parent,37,.8,.7)],model)
    assert key_and_composition(target) in {(p.key,p.composition) for p in raw}
    assert stats['mass_valid']>0 and stats['masked_sites']>0
    for p in raw:
        assert p.candidate.provenance[0][:2]==(37,'visible')
        assert abs(p.candidate.mass-mass(target))<=mass(target)*5e-6
        assert len(Chem.GetMolFrags(Chem.MolFromSmiles(p.candidate.smiles)))==1


def test_context_is_conditional_and_mmp_requires_observed_old_motif(model):
    parent='CCCCCCOc1ccc(N)cc1';target='CCOc1ccc(N)cc1'
    cuts=[c for c in single_cuts(parent) if c.motif=='CCCCCCO[*:1]']
    assert cuts
    c=cuts[0]
    assert model.replacements('context_completion',c,mass(target)-c.core_mass,1e-4)
    assert not model.replacements('matched_pairs',c,mass(target)-c.core_mass,1e-4)
    altered=copy.copy(c)
    object.__setattr__(altered,'env1','unseen nitrogen attachment')
    object.__setattr__(altered,'env2','unseen nitrogen attachment')
    assert not model.replacements('context_completion',altered,mass(target)-c.core_mass,1e-4)


def test_training_order_and_proposals_are_deterministic(model):
    assert fit(map(examples,TRAIN))==fit(map(examples,reversed(TRAIN)))
    rel=[Relative('r','CCCCCOc1ccc(OCCCCC)cc1',1,.7,.6)]
    a,ma=propose('motif_grammar',mass('COc1ccc(OCCCC)cc1'),rel,model)
    b,mb=propose('motif_grammar',mass('COc1ccc(OCCCC)cc1'),rel,Model(json.loads(json.dumps(model.doc))))
    assert a==b and ma==mb


def test_answer_blind_interface_and_no_hidden_parent(model):
    assert list(inspect.signature(propose).parameters)==['arm','query_mass','relatives','model']
    for arm in ARMS:
        raw,stats=propose(arm,200.,[],model)
        assert not raw and stats['parents']==0
    with pytest.raises(TypeError):propose('matched_pairs',200.,[],model,answer='CC')


def test_separate_budget_preserves_saturated_control(model):
    base=[Candidate('C'*i,mass('C'*i),provenance=[(1,'base',('original',),1)]) for i in range(1,301)]
    before=copy.deepcopy(base)
    raw,_=propose('matched_pairs',mass('CCOc1ccc(N)cc1'),[Relative('r','COc1ccc(N)cc1',1,.8,.7)],model)
    all_,cap,meta=augment(base,raw)
    assert meta['added']>0 and len(cap)>300
    assert base==before and all(c in cap for c in before)
    assert len(cap)<=300+EXTRA_LIMIT
    all2,cap2,meta2=augment(cap,raw)
    assert meta2['added']==0 and cap2==cap


def test_metric_key_and_composition_not_smiles_identity():
    assert key_and_composition('CC(=O)C')==key_and_composition('C=C(O)C')
    assert key_and_composition('CCO')!=key_and_composition('CCN')


def test_exclusion_id_parser_ignores_comments(tmp_path):
    from rankers.dn15_learned.train import read_ids
    p=tmp_path/'ids.txt'
    p.write_text('# description\n  # another comment\n\na\nb\n')
    assert read_ids(p)=={'a','b'}


def test_valid_coordination_complex_uses_declared_scaffold_backoff():
    from rankers.dn15_learned.chemistry import scaffold_keys
    s='CC1=[O+][Fe-3]2345[O]N1CCCC1NC(=O)CNC(=O)C(Cc6ccccc6)NC(=O)CNC(=O)C(CCCN([O]2)C(C)=[O+]3)NC(=O)C(CCCN([O]4)C(C)=[O+]5)NC1=O'
    assert parse(s) is not None
    exact,coarse=scaffold_keys(parse(s))
    assert exact=='__unavailable__' and coarse.startswith('r')
    doc=fit([examples(s)])
    assert doc['stats']['generic_scaffold_unavailable_pair_examples']>0
    assert not any(k.startswith('exact:__unavailable__') for k in doc['grammar'])


def test_recovery_requires_original_hash_and_rejects_unpinned_reads(tmp_path):
    import hashlib
    from rankers.dn15_learned.recovered import Resolver
    old=tmp_path/'missing';private=tmp_path/'private';private.mkdir()
    target=private/'input.json';target.write_text('original bytes')
    pins={str(old/'input.json'):hashlib.sha256(target.read_bytes()).hexdigest()}
    resolver=Resolver(old,private,pins,open)
    assert resolver.resolve(old/'input.json')==target
    with pytest.raises(PermissionError):resolver.resolve(old/'input.json','w')
    with pytest.raises(PermissionError):resolver.resolve(old/'unregistered.json')
    assert resolver.resolve(tmp_path/'elsewhere')==tmp_path/'elsewhere'
    target.write_text('changed bytes')
    with pytest.raises(ValueError):Resolver(old,private,pins,open).resolve(old/'input.json')
