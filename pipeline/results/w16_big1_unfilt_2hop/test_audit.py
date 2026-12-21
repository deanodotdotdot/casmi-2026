"""Focused mechanical checks for the archived experiment; no evaluation reads."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
from pipeline.results.w16_big1_unfilt_2hop import audit as A, search, placement


def test_tier3b_removes_parent_and_keeps_distant_parent():
    smi='Oc1ccccc1'
    keys={'answer':smi,'same':smi,'distant':'CCCCCCCCCC'}
    exc=A.BAD.compute_congener_exclusions({'answer'},smi,keys,regime='tier3b',tau_cluster=.72)
    assert exc=={'answer','same'}


def test_delta_catalog_has_both_orders():
    d1=A.VNG._delta(C=1,H=2)
    d2=A.VNG._delta(O=1)
    total=tuple(x+y for x,y in zip(d1,d2))
    assert (d1,d2) in A.PRM.CURATED_2HOP_BY_DELTA[total]
    assert (d2,d1) in A.PRM.CURATED_2HOP_BY_DELTA[total]


def test_h1_sparse_dot_parity():
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    smi='COc1ccccc1'
    logits=np.random.default_rng(42).normal(size=5286)
    assert abs(search.h1(smi,logits)-float(compute_fp_5286(smi)@logits))<1e-10


def test_generator_receives_no_truth():
    import inspect
    src=inspect.getsource(search.generate)
    assert 'truth_keys' not in src and 'primary_smiles' not in src


def test_rank1_and_live_order_guard():
    base=['known1','live1','known2','live2']
    out=placement.isolated_insert(base,['new','new'],promoted=False,spectral_margin=.3,admitted=True)
    assert out[0]==base[0]
    assert [k for k in out if k in base]==base
    assert placement.isolated_insert(base,['new'],promoted=False,spectral_margin=.3)==base
    assert placement.isolated_insert(base,['new'],promoted=True,spectral_margin=.3,admitted=True)==base


def test_like_for_like_formula_llr():
    assert placement.comparable_score(2.,-3.,.5)==.5
    assert placement.comparable_score(2.,-3.,.5)-placement.comparable_score(1.,-3.,.5)==1.


def test_class3_comparison_removes_truth_and_congeners_from_known_side():
    assert placement.surviving_known_top1(['answer','congener','known'],{'answer','congener'})=='known'
    assert placement.surviving_known_top1(['answer'],{'answer'}) is None


def test_context_restricts_reads_before_shared_loader(monkeypatch):
    from contextlib import contextmanager
    import pandas as pd
    class Guard:
        dev_ids={'a','b','unrequested'}
        @contextmanager
        def delegated_phase(self):
            assert self.dev_ids=={'a','b'}
            yield
    seen=[]
    monkeypatch.setattr(A.BAC,'BoardSimContext',lambda q,**kw:seen.append(set(q.molecule_id)))
    A.context(pd.DataFrame({'molecule_id':['a','b']}),Guard())
    assert seen==[{'a','b'}]
