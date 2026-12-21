"""MA-0B chemistry, lock predicates, source balance and small-slate contracts."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pipeline.results.w15_ma0b_hygiene import chemistry as C
from pipeline.results.w15_ma0b_hygiene import common
from pipeline.results.w15_ma0b_hygiene.sampler import PeakStore, MultiViewBatchSampler, collate_multiview, V_PROBS

pytestmark = pytest.mark.slow


def view(mz,adduct,*,keys=None,mass=300.,inten=None):
    m=np.asarray(mz,np.float64)
    return C.View(adduct,m,np.ones(len(m)) if inten is None else np.array(inten),adduct,"C15H24O6",mass,
                  keys if keys is not None else [() for _ in m])


def test_exact_all_ten_adduct_carriers_and_float32_resolution():
    assert len(C.CARRIERS)==10
    assert set(C.CARRIERS)==set(C.T.ADDUCT_MASS_SHIFTS)
    assert C.T.NA_ION-C.T.PROTON==pytest.approx(21.981944,abs=2e-6)
    assert C.T.K_ION-C.T.PROTON==pytest.approx(37.955882,abs=2e-6)
    assert C.T.NH4_ION-C.T.PROTON==pytest.approx(17.026549,abs=2e-6)
    assert C.T.HCOO_ION+C.T.PROTON==pytest.approx(46.005479,abs=2e-6)
    assert C.T.CL_ION+C.T.PROTON==pytest.approx(35.976678,abs=2e-6)
    assert float(C.tolerance(300,299))==pytest.approx(.0045)
    x64=C.kernel([300.],[300.+.011233],dtype=np.float64)
    x32=C.kernel([300.],[300.+.011233],dtype=np.float32)
    assert 0 < float(x64[0,0]) < .05
    assert np.allclose(x32,x64,atol=.0002)
    assert C.tolerance(30,40)==pytest.approx(.003)


@pytest.mark.parametrize("adduct",list(C.CARRIERS))
def test_shared_neutral_mass_uses_fragment_carrier(adduct):
    base="[M+H]+" if adduct.endswith('+') else "[M-H]-"
    carrier=C.CARRIERS[adduct][0]
    basecarrier=C.CARRIERS[base][0]
    a=view([160+carrier],adduct)
    b=view([160+basecarrier],base)
    assert C.shared_mass_kernel(a,b)[0,0]>.99999


def test_carrier_aware_complement_and_dehydration_mask():
    a=view([100+C.T.NA_ION],"[M+Na]+")
    b=view([200-C.T.PROTON],"[M-H]-")
    assert C.edge_matrices(a,b)["complementary_cleavage"][0,0]
    # The uncorrected 300-Da sum is wrong by 21.981944 Da.
    assert C.kernel(a.mz,b.mz,300.,summed=True)[0,0]==0
    dehyd=view([100+C.T.PROTON],"[M-H2O+H]+")
    assert not C.edge_matrices(dehyd,b)["complementary_cleavage"].any()


def test_h_rearrangement_requires_same_heavy_atoms():
    key=int(C.T._pack_ion_key(5,8,0,2,0,0,0,0,0,0,0))
    a=view([100.],"[M+H]+",keys=[(key,)])
    b=view([101.,102.,103.],"[M+H]+",keys=[(key+C.HBIT,), (key+2*C.HBIT,), (key+(1<<41),)])
    assert C.formula_edges(a,b,True).tolist()==[[True,True,False]]
    assert not C.formula_edges(a,b).any()


def test_neutral_enumerator_and_candidate_dependence():
    # Ethanol has a neutral CH4O fragment; protonated/deprotonated fragments
    # must recover the same integer formula without carrier H in the key.
    mass=12+4*C.T.M_H+C.T.M_O
    a=C.View.make("a",[mass+C.T.PROTON],[1.],"[M+H]+","C2H6O",46.041865)
    b=C.View.make("b",[mass-C.T.PROTON],[1.],"[M-H]-","C2H6O",46.041865)
    assert C.formula_edges(a,b).any()
    same=C.candidate_explanation(a,b,a,b)
    wrong_a=view([mass+C.T.PROTON+10],"[M+H]+")
    wrong_b=view([mass-C.T.PROTON+10],"[M-H]-")
    wrong=C.candidate_explanation(a,b,wrong_a,wrong_b)
    assert same["unweighted"]>wrong["unweighted"]
    assert same["salience_weighted"]>wrong["salience_weighted"]
    assert same["single_view_pos"]==same["single_view_neg"]==1.0
    assert same["incremental_unweighted"]==same["incremental_salience_weighted"]==0.0


def fake_store(ids,styled=False,adduct="[M+H]+"):
    ids=np.asarray(ids,np.int32)
    n=len(ids)
    return PeakStore(ids,np.tile([200.,100.],n).astype(np.float32),np.tile([1.,2.],n).astype(np.float32),
                     np.arange(n+1,dtype=np.int64)*2,np.full(n,adduct),styled)


class ShortSlate:
    def sample_for_mol(self,mol,k,rng):
        return [1000,1001] if mol%2 else []


@pytest.mark.parametrize("k",[4,8])
def test_grouped_sampler_exact_source_balance_t25_cap_and_small_slates(k):
    real=fake_store(np.repeat(np.arange(24),2))
    sim=fake_store(np.repeat(np.arange(30,70),2))
    t25=fake_store(np.arange(30,70),True,"[M+Na]+")
    s=MultiViewBatchSampler(real,sim,t25,ShortSlate(),set(range(70))|{1000,1001},k=k)
    counts=[]
    for _ in range(100):
        g=s.sample()
        assert len(g)==len({x["mol_idx"] for x in g})==16
        b=collate_multiview(g,s.stores,k)
        n=np.bincount(b["source_id"],minlength=3)
        assert n[0]==n[1]+n[2]
        assert n[2]<=int((n[1]+n[2])*.1)
        assert not b["needs_pg01"][b["source_id"]==2].any()
        assert b["needs_pg01"][b["source_id"]==1].all()
        assert np.all(b["negative_mol_idx"][~b["negative_mask"]]==-1)
        assert set(b["negative_mol_idx"][b["negative_mask"]])<={1000,1001}
        assert all(x["small_slate"] for x in g)
        assert np.all(b["mz"][:,:2]==[100,200])
        assert np.all(b["inten"][:,:2]==[1,.5])
        counts.extend(len(x["views"]) for x in g)
    assert np.arange(1,5)@V_PROBS==pytest.approx(2.4)
    assert abs(np.mean(counts)-2.4)<.15


def test_dev_read_predicates_precede_materialization(monkeypatch):
    calls=[]
    def fake_read(path,**kw):
        calls.append((str(path),kw.get("filters")))
        return pa.Table.from_pandas(pd.DataFrame({"case_id":["dev"],"fold":["2"]}))
    monkeypatch.setattr(common.pq,"read_table",fake_read)
    monkeypatch.setattr(common,"evaluation_entry",lambda ds:{"population":"population","answers":"answers","queries":{"up_to_3_spectra":"spectra"}})
    common.dev_molecules()
    common.dev_answers("enveda_natural_products")
    common.dev_spectra("enveda_natural_products",["dev"])
    assert ("is_dev04","==",True) in calls[0][1]
    assert ("fold","in",common.FOLDS) in calls[0][1]
    assert calls[1][1]==[("fold","in",common.FOLDS)]
    assert calls[2][1]==[("case_id","in",["dev"])]
    assert calls[3][1]==[("molecule_id","in",["dev"])]


def test_saved_manifests_have_locks_and_honest_gate():
    for name in ("leakage_3key_manifest.json","correspondence_controls.json","sampler_benchmark.json"):
        p=common.RES/name
        if not p.exists():
            continue  # Pure unit tests also run before full CPU measurements finish.
        data=json.loads(p.read_text())
        assert all(data[k]==v for k,v in common.LOCKS.items())
        if name.startswith("leakage"):
            assert data["total_key_overlaps"]==sum(sum(s["overlap_counts"].values()) for s in data["sources"].values())
        if name.startswith("correspondence"):
            assert (data["MA1A_RXN_CHEMISTRY_GATE"]=="PASS")== (
                all(v=="SUPPORTED" for v in data["gate_checks"].values()) and
                not any(v=="CONTRADICTED" for v in data.get("null_evidence_checks",{}).values()))


def test_identity_primitive_matches_full_resolver():
    from pipeline.evaluation import identity
    from pipeline.results.w15_ma0b_hygiene.audit_leakage import resolve_chunk
    smiles=["CCO","CC(=O)C","CC(O)=C","CC(=O)[O-].[Na+]","O=C1C=CC(=O)C=C1"]
    rows=resolve_chunk(list(enumerate(smiles)))
    for (i,plain,metric,failed),smi in zip(rows,smiles):
        expected=identity.resolve_one(smi)
        assert plain==expected["plain_ik14"]
        assert metric==expected["metric_key"]
        assert failed==(expected["tautomer_failed"] or expected["metric_key_failed"])


@pytest.mark.parametrize("a_add,b_add,ca,cb,water",[
    ("[M-H2O+H]+","[M-2H2O+H]+",C.T.PROTON,C.T.PROTON,1),
    ("[M+Na]+","[M-H2O+H]+",C.T.NA_ION,C.T.PROTON,1),
    ("[M+K]+","[M-2H2O+H]+",C.T.K_ION,C.T.PROTON,2),
    ("[M+NH4]+","[M-H2O+H]+",C.T.NH4_ION,C.T.PROTON,1),
    ("[M+CH2O2-H]-","[M-H2O-H]-",C.T.HCOO_ION,-C.T.PROTON,1),
    ("[M+Cl]-","[M-H2O-H]-",C.T.CL_ION,-C.T.PROTON,1),
])
@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_dehydration_actual_water_counts_and_fragment_carriers(a_add,b_add,ca,cb,water,dtype):
    a=view([200+ca],a_add)
    b=view([200-water*C.T.M_H2O+cb],b_add)
    assert C.edge_matrices(a,b,dtype)["dehydration"][0,0]
    assert C.edge_matrices(b,a,dtype)["dehydration"][0,0]


def test_boundary_rounding_is_measured_in_mass_tolerance_units():
    a=view([300.+C.T.PROTON],"[M+H]+")
    b=view([300.+C.T.NA_ION],"[M+Na]+")
    assert C.edge_matrices(a,b,np.float32)["na_exchange"].any()
    assert C.edge_matrices(a,b,np.float64)["na_exchange"].any()
    # One ULP can change a boundary flag, but not a clearly interior/exterior one.
    for scale,expected in [(.99,True),(1.01,False)]:
        x=300.+C.T.NA_ION
        sigma=max(.003,15e-6*x)
        near=view([x+scale*sigma],"[M+Na]+")
        assert bool(C.edge_matrices(a,near,np.float64)["na_exchange"][0,0])==expected
        assert bool(C.edge_matrices(a,near,np.float32)["na_exchange"][0,0])==expected


def test_single_view_factorized_comparator_and_three_state_evidence():
    from pipeline.results.w15_ma0b_hygiene.run_correspondence import evidence_status,formula_cluster_boot
    assert evidence_status({"n":2,"ci95":[.1,.2]})=="INSUFFICIENT"
    assert evidence_status({"n":10,"ci95":[.1,.2]})=="SUPPORTED"
    assert evidence_status({"n":10,"ci95":[-.1,0.]})=="CONTRADICTED"
    assert evidence_status({"n":10,"ci95":[-.1,.1]})=="INSUFFICIENT"
    x=np.arange(12,dtype=float).reshape(6,2)
    mean,ci,n=formula_cluster_boot(x,["A","A","B","B","C","C"])
    assert np.array_equal(mean,x.mean(axis=0))
    assert n==3 and ci.shape==(2,2)


def test_sampler_rejects_unstyled_t25_and_unverified_negatives():
    real=fake_store(np.repeat(np.arange(24),2))
    sim=fake_store(np.repeat(np.arange(30,70),2))
    with pytest.raises(ValueError,match="Na-only and already styled"):
        MultiViewBatchSampler(real,sim,fake_store([30],False,"[M+K]+"),ShortSlate(),set(range(70)))
    class BadSlate:
        def sample_for_mol(self,mol,k,rng):
            return [mol,999999]
    s=MultiViewBatchSampler(real,sim,fake_store([30],True,"[M+Na]+"),BadSlate(),set(range(70)))
    with pytest.raises(ValueError,match="verified molecule allowlist"):
        s.sample()


def test_read_guard_checks_file_handle_names_before_payload(monkeypatch):
    from types import SimpleNamespace
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    g=ReadGuard("unit",bootstrap=False)
    g.ids={"dev"}
    called=[]
    def fake(source,**kwargs):
        called.append(kwargs)
        return pa.table({"molecule_id":["dev"],"fold":["2"],"is_dev04":[True]})
    g.original=fake
    handle=SimpleNamespace(name=str(common.INPUTS/"dev04_cube/base_candidates.parquet"))
    with pytest.raises(PermissionError,match="missing positive predicate"):
        g.read_table(handle)
    assert not called
    g.read_table(handle,filters=[("molecule_id","in",["dev"])])
    assert len(called)==1 and g.records[-1]["file_handle_name_checked"]
    assert not g.measured_flags()["external_check_read"]
    locked=SimpleNamespace(name=str(common.INPUTS/"evaluation/casmi_forbidden/data.parquet"))
    with pytest.raises(PermissionError,match="locked path"):
        g.read_table(locked,filters=[("molecule_id","in",["dev"])])
    assert len(called)==1


def test_clean_sampler_mask_excludes_transitive_aliases_and_prefers_queries():
    from pipeline.results.w15_ma0b_hygiene.build_sampler_allowlist import make_allowlist
    f=pd.DataFrame({"mol_idx":[0,1,2,3],"ik14":["A","B","C","D"],
                    "rdkit_standardized":["A","B","C","D"],
                    "competition_tautomer":["X","X","Y","Y"],"failed":[False]*4})
    a=make_allowlist(f,{3},{"A"})
    assert a.allowed.tolist()==[False,False,False,True]
    assert a.exclusion_reason.tolist()==["banned_identity_group","banned_identity_group","duplicate_identity_group","keep"]


def test_pandas_guard_checks_predicate_before_opening(monkeypatch,tmp_path):
    from pipeline.results.w15_ma0b_hygiene import read_guard as R
    called=[]
    def fake(*args,**kwargs):
        called.append(kwargs)
        return pd.DataFrame({"molecule_id":["dev"]})
    monkeypatch.setattr(R,"RES",tmp_path)
    monkeypatch.setattr(pd,"read_parquet",fake)
    g=R.ReadGuard("pandas_unit",bootstrap=False)
    g.ids={"dev"}
    path=common.INPUTS/"dev04_cube/base_candidates.parquet"
    with g:
        with pytest.raises(PermissionError,match="missing positive predicate"):
            pd.read_parquet(path)
        assert not called
        pd.read_parquet(path,filters=[("molecule_id","in",["dev"])])
        assert len(called)==1
    assert json.loads((tmp_path/"pandas_unit.read_receipt.json").read_text())["measured_lock_flags"]["casmi_files_read"]==0
