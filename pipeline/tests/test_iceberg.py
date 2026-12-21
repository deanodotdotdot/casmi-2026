"""Comprehensive CPU-only (0 CU) test suite for Wave B: ICEBERG 2.1 timsTOF Multi-Adduct.

Verifies before any GPU training launches:
  1. Pure-PyTorch graph ops (`random_walk_pe`, `connected_components`, `batch_remove_single_atoms`,
     `slice_batched_graph`, `scatter_softmax`, `scatter_add_last`, `scatter_max_bool_last`) match
     exact dense/BFS reference implementations.
  2. Multi-adduct chemistry (`[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-H]-`,
     `[M+CH2O2-H]-`, `[M+Cl]-`), 5-class timsTOF instrument encoding, and pre-GPU `simulable_smiles` guards.
  3. `IcebergJoint` strict `weights_only=True` save/reload roundtrip, step-0 `timsTOF == QTOF` parity,
     and finite multi-adduct / multi-energy shared-DAG simulation.
  4. Official MIT MassSpecGym `msg_all` initialization bundle provenance & chemical peak sanity.
  5. Prebuilt zero-leakage local dataset (`0` overlap with `final_slice_t1.txt`, `exclude_keys.txt`,
     `exclude_alias_keys.txt`, `CASMI 2022`, `CASMI 2017`, `identity_registry` protected keys,
     `placeholder_answers.parquet`, and `0` train/val overlap across formulas, full keys, and 14-char blocks).
  6. Real 1-batch CPU forward + backward smoke test across ALL 3 training stages (`gen`, `inten`, `contr`)
     plus differentiable sparse hybrid similarity gradient check.
  7. `isomer_rank/stage.py` integration: bit-exact backward compat when off, `[M+Na]+`-only rescue in
     `backfill` mode, `ensemble`/`replace` modes, and upfront rejection of invalid/orphan flags.
  8. Offline Kaggle `code.zip` isolation (`0` `pipeline.results`, `dgl`, `torch_scatter`, `pygmtools`,
     `einops`, `pytorch_lightning` imports) and `kaggle_upload.py` / `notebook.py` guards.
  9. `colab_iceberg.py plan` 0-CU dry-run guarantee + `colab_iceberg.py <-> train_iceberg.py` CLI contract test.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline.iceberg import _chem as C
from pipeline.iceberg import _graph as G
from pipeline.iceberg import _model as M
from pipeline.paths import INPUTS, OUT

REPO_ROOT = Path(__file__).resolve().parents[2]
PRETRAINED_INIT = OUT / "iceberg" / "pretrained_msg_all" / "iceberg_msg_all_timstof_init.pt"
DATA_DIR = OUT / "iceberg_timstof" / "data"
FROZEN_DIR = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
IDENTITY_REG = INPUTS / "evaluation" / "_global" / "8d5c71a42914082d" / "identity_registry.parquet"
PLACEHOLDER_ANS = INPUTS / "predict" / "placeholder_answers.parquet"


def _load_script_module(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_joint_model() -> M.IcebergJoint:
    gen = M.IcebergGen(
        hidden_size=32,
        layers=2,
        dropout=0.0,
        pe_embed_k=14,
        max_broken=6,
        embed_adduct=True,
        embed_collision=True,
        embed_instrument=True,
        embed_elem_group=True,
        encode_forms=True,
        add_hs=True,
        timstof_conditioning=True,
    )
    inten = M.IcebergInten(
        hidden_size=32,
        gnn_layers=2,
        mlp_layers=1,
        frag_set_layers=1,
        dropout=0.0,
        pe_embed_k=0,
        embed_adduct=True,
        embed_collision=True,
        embed_instrument=True,
        embed_elem_group=True,
        encode_forms=True,
        add_hs=True,
        include_unshifted_mz=True,
        timstof_conditioning=True,
        allow_root_adduct_loss=True,
    )
    joint = M.IcebergJoint(gen, inten)
    joint.eval()
    return joint


# --------------------------------------------------------------------------------------------- 1. Pure-PyTorch graph ops


def test_graph_ops_exact_parity():
    i1 = C.mol_atom_info(C.simulable_smiles("CC(=O)Oc1ccccc1C(=O)O"))
    i2 = C.mol_atom_info(C.simulable_smiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C"))
    g1 = G.featurize_mol_graph(i1)
    g2 = G.featurize_mol_graph(i2)
    bg = G.batch_graphs([g1, g2])

    # 1a. random_walk_pe vs naive per-graph dense random walk transition power P^k (edge-weighted by bond order e_ind)
    pe_got = G.random_walk_pe(bg, k=14)
    pe_ref_parts = []
    for g in (g1, g2):
        n = int(g.num_nodes[0].item())
        adj = np.zeros((n, n), dtype=np.float64)
        for u, v, w in zip(g.src.tolist(), g.dst.tolist(), g.e_ind.tolist()):
            adj[u, v] += float(w)
        deg = adj.sum(axis=1, keepdims=True)
        p_mat = np.divide(adj, deg, out=np.zeros_like(adj), where=deg > 0)
        cur = np.eye(n, dtype=np.float64)
        cols = []
        for _ in range(14):
            cur = cur @ p_mat
            cols.append(np.diag(cur))
        pe_ref_parts.append(np.stack(cols, axis=1))
    pe_ref = torch.tensor(np.concatenate(pe_ref_parts, axis=0), dtype=torch.float32)
    assert torch.allclose(pe_got, pe_ref, atol=1e-6), f"RWPE max diff={(pe_got - pe_ref).abs().max()}"

    # 1b. connected_components on multi-component disconnected batch (isolated degree-0 -> 0; >=2-node comps -> 1..C)
    src = torch.tensor([0, 1, 2, 3, 5, 6, 6, 7], dtype=torch.long)
    dst = torch.tensor([1, 0, 3, 2, 6, 5, 7, 6], dtype=torch.long)
    cc = G.connected_components(src, dst, 9)
    assert cc[4].item() == 0 and cc[8].item() == 0
    assert cc[0] == cc[1] > 0 and cc[2] == cc[3] > 0 and cc[5] == cc[6] == cc[7] > 0
    assert len({cc[0].item(), cc[2].item(), cc[5].item()}) == 3

    # 1c. slice_batched_graph & batch_remove_single_atoms
    sub_b, _, _ = G.slice_batched_graph(bg, torch.tensor([1], dtype=torch.long))
    assert sub_b.total_nodes == g2.total_nodes and sub_b.total_edges == g2.total_edges

    n1 = g1.total_nodes
    rem, new_bidx, _ = G.batch_remove_single_atoms(
        g1,
        batch_idx=torch.tensor([0, 0], dtype=torch.long),
        sel_idx=torch.tensor([0, 3], dtype=torch.long),
        map_info={},
    )
    assert rem is not None and new_bidx is not None
    assert rem.batch_size >= 2 and all(int(x) < n1 for x in rem.num_nodes.tolist())

    # 1d. scatter_softmax, scatter_add_last, scatter_max_bool_last
    vals = torch.tensor([[1.0, 2.0, -1.0, 3.0, 0.5]])
    idx = torch.tensor([[0, 0, 1, 1, 2]], dtype=torch.long)
    sm = G.scatter_softmax(vals, idx, dim_size=3)
    assert torch.allclose(sm[0, 0:2], torch.softmax(vals[0, 0:2], dim=0), atol=1e-6)
    assert torch.allclose(sm[0, 2:4], torch.softmax(vals[0, 2:4], dim=0), atol=1e-6)
    assert torch.allclose(sm[0, 4:5], torch.ones(1), atol=1e-6)

    added = G.scatter_add_last(vals, idx, dim_size=3)
    assert torch.allclose(added, torch.tensor([[3.0, 2.0, 0.5]]), atol=1e-6)

    bsrc = torch.tensor([[False, True, False, False, True]])
    bmax = G.scatter_max_bool_last(bsrc, idx, dim_size=3)
    assert bmax.tolist() == [[True, False, True]]


# --------------------------------------------------------------------------------------------- 2. Chemistry & guards


def test_chem_adducts_instruments_and_simulable_guard():
    adduct_emb = C.build_adduct_embedder()
    assert adduct_emb.shape == (max(C.ion2onehot_pos.values()) + 1, 22)
    assert adduct_emb.shape == (14, 22)
    target_adducts = [
        "[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+",
        "[M-H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
    ]
    for ad in target_adducts:
        norm = C.normalize_iceberg_adduct(ad)
        assert norm in C.ion2onehot_pos, f"adduct {ad} -> {norm} missing from ion2onehot_pos"
        idx = C.ion2onehot_pos[norm]
        emb = adduct_emb[idx]
        assert emb.shape == (22,) and np.isfinite(emb).all()
        assert norm in C.ion2mass and np.isfinite(C.ion2mass[norm])

    # Instrument mapping (5-class timsTOF)
    assert C.normalize_iceberg_instrument("timsTOF", timstof_conditioning=True) == "timsTOF"
    assert C.normalize_iceberg_instrument("timsTOF", timstof_conditioning=False) == "QTOF"
    assert C.normalize_iceberg_instrument("Orbitrap", timstof_conditioning=True) == "Orbitrap"
    assert C.normalize_iceberg_instrument("unknown", timstof_conditioning=True) == "Unknown"

    # Pre-GPU simulable_smiles guard
    assert C.simulable_smiles("CC(=O)Oc1ccccc1C(=O)O") is not None
    assert C.simulable_smiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C") is not None
    for bad in [
        "",
        "not_a_smiles!!!",
        "C",                       # < 2 heavy atoms
        "O",                       # < 2 heavy atoms
        "CC(=O)O.[Na+]",           # disconnected salt
        "C" * 105,                 # > 100 heavy atoms
        "[Pt](Cl)(Cl)(N)N",        # unsupported metal element
        "[H+]",                    # 0 heavy atoms
    ]:
        assert C.simulable_smiles(bad) is None, f"expected None for {bad!r}"


# --------------------------------------------------------------------------------------------- 3. IcebergJoint & roundtrip


def test_tiny_iceberg_joint_save_reload_and_multi_adduct_simulate(tmp_path: Path):
    torch.manual_seed(0)
    model = _tiny_joint_model()
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]

    # Copy QTOF (col 1) -> timsTOF (col 4) in instrument embedder just like from_ms_pred_checkpoints does
    with torch.no_grad():
        qtof_id = C.instrument2onehot_pos_timstof["QTOF"]
        ts_id = C.instrument2onehot_pos_timstof["timsTOF"]
        model.gen.instrument_embedder[ts_id] = model.gen.instrument_embedder[qtof_id]
        model.inten.instrument_embedder[ts_id] = model.inten.instrument_embedder[qtof_id]

    # Step-0 timsTOF == QTOF exact parity
    out_qtof = M.simulate(model, smis, energies=35.0, adducts="[M+H]+", instruments="QTOF", max_nodes=12)
    out_ts = M.simulate(model, smis, energies=35.0, adducts="[M+H]+", instruments="timsTOF", max_nodes=12)
    for sq, st in zip(out_qtof, out_ts):
        assert sq is not None and st is not None
        assert np.allclose(sq.mz, st.mz, atol=1e-6)
        assert np.allclose(sq.intensity, st.intensity, atol=1e-6)

    # Strict weights_only=True save & reload roundtrip
    ckpt = tmp_path / "tiny_iceberg.pt"
    model.save(ckpt, extra={"test_tag": "tiny"})
    loaded = M.load_checkpoint(ckpt, device="cpu")
    raw_blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert raw_blob["extra"]["test_tag"] == "tiny"
    out_re = M.simulate(loaded, smis, energies=35.0, adducts="[M+H]+", instruments="timsTOF", max_nodes=12)
    for sa, sb in zip(out_ts, out_re):
        assert sa is not None and sb is not None
        assert np.allclose(sa.mz, sb.mz, atol=1e-6)
        assert np.allclose(sa.intensity, sb.intensity, atol=1e-6)

    # Shared-DAG multi-energy prediction across ALL 8 target adducts!
    info0 = C.mol_atom_info(C.simulable_smiles(smis[0]))
    adducts = [
        "[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+",
        "[M-H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
    ]
    for ad in adducts:
        grouped = loaded.predict_multi_energy_shared_dag(
            [info0], adducts=[ad], instruments=["timsTOF"], energies_per_mol=[[20.0, 40.0]], max_nodes=10, device="cpu"
        )
        assert len(grouped) == 1 and len(grouped[0]) == 2
        for entry in grouped[0]:
            mz, it = M.merge_rows(entry["rows_mz"], entry["rows_intensity"])
            assert len(mz) > 0 and len(mz) == len(it)
            assert np.isfinite(mz).all() and np.isfinite(it).all()
            assert (mz > 0.0).all() and (it > 0.0).all()


# --------------------------------------------------------------------------------------------- 4. Official MIT MassSpecGym init


@pytest.mark.skipif(not PRETRAINED_INIT.is_file(), reason="MassSpecGym pretrained init bundle absent")
def test_pretrained_msg_all_timstof_init_provenance_and_parity():
    raw_blob = torch.load(PRETRAINED_INIT, map_location="cpu", weights_only=True)
    src_str = json.dumps(raw_blob.get("extra", {})).lower()
    assert "msg" in src_str and "nist" not in src_str, f"unexpected provenance: {raw_blob.get('extra')}"

    model = M.load_checkpoint(PRETRAINED_INIT, threads=4, device="cpu")
    caffeine = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    sq, = M.simulate(model, [caffeine], energies=35.0, adducts="[M+H]+", instruments="QTOF", max_nodes=50)
    st, = M.simulate(model, [caffeine], energies=35.0, adducts="[M+H]+", instruments="timsTOF", max_nodes=50)
    assert sq is not None and st is not None
    assert np.allclose(sq.mz, st.mz, atol=1e-6) and np.allclose(sq.intensity, st.intensity, atol=1e-6)
    # Caffeine canonical [M+H]+ fragments: precursor ~195.09 and major fragment ~138.07
    top_idx = np.argsort(-st.intensity)[:10]
    top_mzs = st.mz[top_idx]
    assert np.any(np.abs(top_mzs - 195.088) < 0.08), f"missing caffeine precursor in {top_mzs}"
    assert np.any(np.abs(top_mzs - 138.066) < 0.08), f"missing caffeine m/z 138.07 in {top_mzs}"

    # Verify [M+Na]+, [M+K]+, [M-H]-, and [M+CH2O2-H]- simulate finite non-empty spectra directly
    for ad in ("[M+Na]+", "[M+K]+", "[M-H]-", "[M+CH2O2-H]-"):
        sa, = M.simulate(model, [caffeine], energies=35.0, adducts=ad, instruments="timsTOF", max_nodes=25)
        assert sa is not None and len(sa.mz) > 0 and np.isfinite(sa.mz).all() and np.isfinite(sa.intensity).all()


# --------------------------------------------------------------------------------------------- 5. Zero-leakage prebuilt dataset


@pytest.mark.skipif(not (DATA_DIR / "manifest.json").is_file(), reason="prebuilt ICEBERG dataset absent")
def test_zero_leakage_prebuilt_dataset_and_manifest():
    from clean.chem import normalize as chem_normalize
    from pipeline.evaluation import catalog

    man = json.loads((DATA_DIR / "manifest.json").read_text())
    audit = man["zero_leakage_audit"]
    assert audit["train_val_formula_overlap"] == 0
    assert audit["train_val_key_overlap"] == 0
    assert audit["train_val_k14_overlap"] == 0

    # Independently rebuild critical banned sets (ZERO CASMI spectra reads — answer keys only!)
    must_ban: set[str] = set()
    for fn in ("final_slice_t1.txt", "exclude_keys.txt", "exclude_alias_keys.txt"):
        p = FROZEN_DIR / fn
        if p.is_file():
            must_ban.update(ln.strip() for ln in p.read_text().splitlines() if ln.strip())
    for ds in ("casmi2022_transfer", "casmi2017"):
        ans = catalog.answers(ds)
        for col in ("metric_key", "plain_ik14"):
            if col in ans.columns:
                must_ban.update(str(v).strip() for v in ans[col].dropna() if str(v).strip())
    if IDENTITY_REG.is_file():
        reg = pq.read_table(IDENTITY_REG, columns=["key", "datasets", "protected_group"]).to_pandas()
        prot_mask = reg["protected_group"].astype(bool) | reg["datasets"].astype(str).str.contains(
            "casmi|enveda|timsbench", case=False, na=False
        )
        must_ban.update(str(v).strip() for v in reg.loc[prot_mask, "key"].dropna() if str(v).strip())
    if PLACEHOLDER_ANS.is_file():
        ph = pd.read_parquet(PLACEHOLDER_ANS)
        for s in ph["smiles"].dropna():
            r = chem_normalize(str(s))
            if r is not None:
                must_ban.add(r["molecule_key"])
                must_ban.add(r["inchikey14"])
    must_ban14 = {k[:14] for k in must_ban if len(k) >= 14}

    # Verify train_spectra.parquet directly
    tbl = pq.read_table(DATA_DIR / "train_spectra.parquet", columns=["molecule_key", "inchikey14", "formula", "adduct", "split"])
    mks = tbl.column("molecule_key").to_pylist()
    iks = tbl.column("inchikey14").to_pylist()
    forms = tbl.column("formula").to_pylist()
    ads = set(tbl.column("adduct").to_pylist())
    splits = tbl.column("split").to_pylist()

    uniq_mk = set(mks)
    uniq_k14 = {k[:14] for k in uniq_mk if len(k) >= 14} | {k[:14] for k in set(iks) if k and len(k) >= 14}
    assert uniq_mk.isdisjoint(must_ban), "LEAKAGE: full molecule_key hit in train_spectra.parquet!"
    assert uniq_k14.isdisjoint(must_ban14), "LEAKAGE: 14-char block hit in train_spectra.parquet!"

    tr_f = {f for f, s in zip(forms, splits) if s == "train"}
    va_f = {f for f, s in zip(forms, splits) if s == "val"}
    tr_k = {k for k, s in zip(mks, splits) if s == "train"}
    va_k = {k for k, s in zip(mks, splits) if s == "val"}
    tr_k14 = {k[:14] for k in tr_k if len(k) >= 14}
    va_k14 = {k[:14] for k in va_k if len(k) >= 14}
    assert tr_f.isdisjoint(va_f), "train/val formula overlap!"
    assert tr_k.isdisjoint(va_k), "train/val key overlap!"
    assert tr_k14.isdisjoint(va_k14), "train/val 14-char block overlap!"

    for req_ad in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+CH2O2-H]-", "[M+NH4]+", "[M-H2O+H]+", "[M+Cl]-"):
        assert req_ad in ads, f"missing required target adduct {req_ad}"

    # Verify isomer_decoys.parquet directly
    dec = pq.read_table(DATA_DIR / "isomer_decoys.parquet", columns=["formula", "molecule_key"]).to_pandas()
    dec_mk = set(dec["molecule_key"].astype(str).tolist())
    dec_k14 = {k[:14] for k in dec_mk if len(k) >= 14}
    assert dec_mk.isdisjoint(must_ban), "LEAKAGE: full molecule_key hit in isomer_decoys.parquet!"
    assert dec_k14.isdisjoint(must_ban14), "LEAKAGE: 14-char block hit in isomer_decoys.parquet!"
    assert set(dec["formula"].astype(str).tolist()).isdisjoint(va_f), "LEAKAGE: val formula in isomer_decoys.parquet!"


# --------------------------------------------------------------------------------------------- 6. 3-stage CPU forward+backward smoke


def test_train_iceberg_3stage_cpu_smoke_and_loss_grads(tmp_path: Path):
    TI = _load_script_module("train_iceberg_test_mod", "pipeline/results/iceberg_timstof/scripts/train_iceberg.py")

    # 6a. Differentiable sparse hybrid similarity gradient & exactness check
    torch.manual_seed(3)
    pred_mz = torch.tensor([[100.002, 138.068, 195.090, 210.000]], dtype=torch.float32)
    pred_it = torch.tensor([[0.4, 0.9, 0.7, 0.2]], dtype=torch.float32, requires_grad=True)
    pred_valid = torch.ones((1, 4), dtype=torch.bool)
    targ_mz = torch.tensor([[100.001, 138.066, 195.088]], dtype=torch.float32)
    targ_it = torch.tensor([[0.5, 1.0, 0.6]], dtype=torch.float32)
    targ_valid = torch.ones((1, 3), dtype=torch.bool)
    cut_mz = torch.tensor([220.0], dtype=torch.float32)
    hyb, cos_v, ent_v = TI.sparse_hybrid_similarity_batch(
        pred_mz, pred_it, pred_valid, targ_mz, targ_it, targ_valid, cut_mz, entropy_weight=0.5
    )
    assert hyb.shape == (1,) and torch.isfinite(hyb).all() and (0.0 <= hyb.item() <= 1.0001)
    assert torch.isfinite(cos_v).all() and torch.isfinite(ent_v).all()
    hyb.sum().backward()
    assert pred_it.grad is not None and torch.isfinite(pred_it.grad).all() and pred_it.grad.abs().sum().item() > 0.0

    # 6b. Build tiny synthetic train_spectra.parquet + isomer_decoys.parquet + tiny init ckpt
    init_ckpt = tmp_path / "init_tiny.pt"
    tiny = _tiny_joint_model()
    tiny.save(init_ckpt, extra={"source": "unit_test"})

    mols_spec = [
        ("K_ASP_00000001-UHFFFAOYSA-N", "CC(=O)Oc1ccccc1C(=O)O", "[M+H]+", "timsTOF", "train", 181.050, [93.034, 121.028, 138.031, 163.039], [0.25, 1.0, 0.6, 0.4]),
        ("K_ASP_00000001-UHFFFAOYSA-N", "CC(=O)Oc1ccccc1C(=O)O", "[M+Na]+", "timsTOF", "train", 203.032, [121.028, 161.021, 185.021], [0.4, 1.0, 0.5]),
        ("K_ASP_00000001-UHFFFAOYSA-N", "CC(=O)Oc1ccccc1C(=O)O", "[M-H]-", "timsTOF", "train", 179.035, [93.034, 137.024], [0.5, 1.0]),
        ("K_CAF_00000002-UHFFFAOYSA-N", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "[M+H]+", "timsTOF", "train", 195.088, [110.071, 138.066, 165.077], [0.3, 1.0, 0.5]),
        ("K_CAF_00000002-UHFFFAOYSA-N", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "[M+K]+", "QTOF", "train", 233.044, [138.066, 176.022], [0.6, 1.0]),
        ("K_CAF_00000002-UHFFFAOYSA-N", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "[M+CH2O2-H]-", "timsTOF", "train", 239.078, [137.058, 193.073], [0.4, 1.0]),
        ("K_IBU_00000003-UHFFFAOYSA-N", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M+H]+", "timsTOF", "val", 207.138, [119.086, 161.133], [0.4, 1.0]),
        ("K_IBU_00000003-UHFFFAOYSA-N", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M+Na]+", "timsTOF", "val", 229.120, [161.133, 185.131], [0.5, 1.0]),
    ]
    rows = []
    for mk, raw_s, ad, inst, sp, pmz, mzs, its in mols_spec:
        canon = C.simulable_smiles(raw_s)
        assert canon is not None
        rows.append({
            "molecule_key": mk,
            "inchikey14": mk[:14],
            "iceberg_smiles": canon,
            "formula": C.form_from_smi(canon),
            "natoms": np.int16(C.mol_atom_info(canon)["natoms"]),
            "cho_only": ("N" not in canon),
            "adduct": ad,
            "instrument": inst,
            "ingest_lib": "unit_test",
            "precursor_mz": np.float32(pmz),
            "ce_ev": np.float32(35.0),
            "ce_is_merged": False,
            "split": sp,
            "mz": [np.float32(x) for x in mzs],
            "intensity": [np.float32(x) for x in its],
        })
    train_pq = tmp_path / "train_spectra.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), train_pq)

    dec_rows = [
        {"formula": C.form_from_smi("CC(=O)Oc1ccccc1C(=O)O"), "molecule_key": "K_DEC_00000009-UHFFFAOYSA-N", "iceberg_smiles": C.simulable_smiles("CC(=O)Oc1ccc(C(=O)O)cc1")},
        {"formula": C.form_from_smi("CN1C=NC2=C1C(=O)N(C(=O)N2C)C"), "molecule_key": "K_DEC_00000010-UHFFFAOYSA-N", "iceberg_smiles": C.simulable_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")},
    ]
    decoy_pq = tmp_path / "isomer_decoys.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(dec_rows), preserve_index=False), decoy_pq)

    # Stage 1: gen (2 steps)
    gen_dir = tmp_path / "out_gen"
    gen_args = TI.parse_args([
        "--stage", "gen", "--init", str(init_ckpt), "--data", str(train_pq), "--out", str(gen_dir),
        "--steps", "2", "--batch", "2", "--lr", "1e-3", "--warmup", "1", "--max-nodes", "8",
        "--log-every", "1", "--eval-every", "2", "--device", "cpu", "--seed", "0",
    ])
    gen_res = TI.train(gen_args)
    assert np.isfinite(gen_res["best_score"])
    assert (gen_dir / "best.pt").is_file() and (gen_dir / "last.pt").is_file() and (gen_dir / "summary.json").is_file()
    m_gen = M.load_checkpoint(gen_dir / "last.pt", device="cpu")
    diff_gen = sum((a - b).abs().sum().item() for a, b in zip(tiny.gen.parameters(), m_gen.gen.parameters()))
    assert diff_gen > 0.0, "Stage 1 gen parameters did not update!"

    # Stage 2: inten (2 steps)
    inten_dir = tmp_path / "out_inten"
    inten_args = TI.parse_args([
        "--stage", "inten", "--init", str(gen_dir / "best.pt"), "--data", str(train_pq), "--out", str(inten_dir),
        "--steps", "2", "--batch", "2", "--lr", "1e-3", "--warmup", "1", "--max-nodes", "8",
        "--log-every", "1", "--eval-every", "2", "--device", "cpu", "--seed", "1",
    ])
    inten_res = TI.train(inten_args)
    assert np.isfinite(inten_res["best_score"])
    assert (inten_dir / "best.pt").is_file() and (inten_dir / "last.pt").is_file()
    m_inten_base = M.load_checkpoint(gen_dir / "best.pt", device="cpu")
    m_inten = M.load_checkpoint(inten_dir / "last.pt", device="cpu")
    diff_inten = sum((a - b).abs().sum().item() for a, b in zip(m_inten_base.inten.parameters(), m_inten.inten.parameters()))
    assert diff_inten > 0.0, "Stage 2 inten parameters did not update!"

    # Stage 3: contr (2 steps)
    contr_dir = tmp_path / "out_contr"
    contr_args = TI.parse_args([
        "--stage", "contr", "--init", str(inten_dir / "best.pt"), "--data", str(train_pq),
        "--decoys", str(decoy_pq), "--out", str(contr_dir),
        "--steps", "2", "--batch", "2", "--lr", "5e-4", "--warmup", "1", "--max-nodes", "8",
        "--k-decoys", "1", "--log-every", "1", "--eval-every", "2", "--device", "cpu", "--seed", "2",
    ])
    contr_res = TI.train(contr_args)
    assert np.isfinite(contr_res["best_score"])
    assert (contr_dir / "best.pt").is_file() and (contr_dir / "last.pt").is_file()
    m_contr_base = M.load_checkpoint(inten_dir / "best.pt", device="cpu")
    m_contr = M.load_checkpoint(contr_dir / "last.pt", device="cpu")
    diff_contr = sum((a - b).abs().sum().item() for a, b in zip(m_contr_base.inten.parameters(), m_contr.inten.parameters()))
    assert diff_contr > 0.0, "Stage 3 contr parameters did not update!"


# --------------------------------------------------------------------------------------------- 7. stage.py integration


def test_stage_iceberg_integration_backfill_ensemble_replace_and_guards(tmp_path: Path, monkeypatch):
    from clean.adducts import ADDUCTS
    from pipeline.formula.rules import mass_of, pack_keys, parse_formula
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.isomer_rank import score as SC
    from pipeline.isomer_rank import scorers as SR_SC
    from pipeline.isomer_rank import stage as IR

    ckpt = tmp_path / "tiny_iceberg.pt"
    _tiny_joint_model().save(ckpt, extra={"source": "stage_test"})

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccc(C(=O)O)cc1"]
    keys = [ST.competition_key(s) for s in smis]
    c0 = parse_formula("C9H8O4")
    fk0 = np.uint64(pack_keys(c0[None, :])[0])
    m0 = float(mass_of(c0[None, :])[0])

    # m1 has [M+H]+ (GLACIER covers it); m2 has [M+Na]+ ONLY (GLACIER returns NaN — the blind spot!)
    pd.DataFrame([
        {
            "molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+H]+",
            "precursor_mz": m0 + ADDUCTS["[M+H]+"][2],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.034, 121.028, 138.031], "ms2_normalized_intensities": [0.3, 1.0, 0.6],
        },
        {
            "molecule_id": "m2", "spectrum_id": "s2", "adduct": "[M+Na]+",
            "precursor_mz": m0 + ADDUCTS["[M+Na]+"][2],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [121.028, 161.021, 185.021], "ms2_normalized_intensities": [0.4, 1.0, 0.5],
        },
    ]).to_parquet(spec_path, index=False)

    rows_df = []
    for mid in ("m1", "m2"):
        for k, s in zip(keys, smis):
            rows_df.append({
                "molecule_id": mid, "formula_key": fk0, "formula_rank": np.int32(1), "formula_llr": 0.0,
                "key": k, "smiles": s, "pmid_count": np.int32(1), "patent_count": np.int32(0),
                "n_taxa": np.int32(0), **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS},
            })
    pd.DataFrame(rows_df).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}, {"molecule_id": "m2", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    base_cos = np.array([0.45, 0.35, 0.40, 0.38], dtype=np.float64)
    without = np.array([False, False], dtype=bool)
    glac_stub = np.array([0.60, 0.30, np.nan, np.nan], dtype=np.float64)
    glac_calls = []

    def _fake_glacier(*a, **k):
        glac_calls.append(1)
        return glac_stub.copy(), {"stub": True, "seconds": 0.0, "stores": [], "cache": None, "glacier": None}

    monkeypatch.setattr(SR_SC, "ranker_cosine", lambda *a, **k: (base_cos.copy(), without.copy(), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0}))
    monkeypatch.setattr(SR_SC, "glacier_cosine", _fake_glacier)
    monkeypatch.setattr("pipeline.isomer_rank.combiner.needs", lambda *a, **k: [])

    # 7a. Baseline (ICEBERG off)
    rec_off = IR.run(cand_dir, spec_path, tmp_path / "out_off", reference=None, weights="ranker-glacier", processes=1, threads=1, log=lambda *a: None)
    assert "iceberg" not in rec_off["config"]
    df_off = IR.read_ranked(tmp_path / "out_off").to_pandas().sort_values(["molecule_id", "key"]).reset_index(drop=True)
    assert df_off[df_off["molecule_id"] == "m1"]["simulated"].notna().all()
    assert df_off[df_off["molecule_id"] == "m2"]["simulated"].isna().all()

    # 7b. Backfill mode: m2 ([M+Na]+-only) is rescued with finite ICEBERG, m1 ([M+H]+) is BIT-EXACT unchanged!
    rec_bf = IR.run(
        cand_dir, spec_path, tmp_path / "out_bf", reference=None, weights="ranker-glacier",
        iceberg_checkpoint=ckpt, iceberg_mode="backfill", iceberg_max_nodes=8,
        processes=1, threads=1, log=lambda *a: None,
    )
    assert rec_bf["config"]["iceberg"]["mode"] == "backfill"
    assert rec_bf["config"]["iceberg"]["blend"]["backfilled_rows"] == 2
    assert rec_bf["config"]["iceberg"]["blend"]["blended_rows"] == 0
    df_bf = IR.read_ranked(tmp_path / "out_bf").to_pandas().sort_values(["molecule_id", "key"]).reset_index(drop=True)
    m1_off = df_off[df_off["molecule_id"] == "m1"]
    m1_bf = df_bf[df_bf["molecule_id"] == "m1"]
    assert np.array_equal(m1_off["simulated"].to_numpy(), m1_bf["simulated"].to_numpy())
    assert np.array_equal(m1_off["score"].to_numpy(), m1_bf["score"].to_numpy())
    assert df_bf[df_bf["molecule_id"] == "m2"]["simulated"].notna().all()

    # 7c. Ensemble mode: BOTH m1 (blended) and m2 (backfilled) have finite scores
    rec_ens = IR.run(
        cand_dir, spec_path, tmp_path / "out_ens", reference=None, weights="ranker-glacier",
        iceberg_checkpoint=ckpt, iceberg_mode="ensemble", iceberg_weight=0.35, iceberg_max_nodes=8,
        processes=1, threads=1, log=lambda *a: None,
    )
    assert rec_ens["config"]["iceberg"]["blend"]["blended_rows"] == 2
    assert rec_ens["config"]["iceberg"]["blend"]["backfilled_rows"] == 2
    df_ens = IR.read_ranked(tmp_path / "out_ens").to_pandas()
    assert df_ens["simulated"].notna().all()

    # 7d. Replace mode skips GLACIER completely!
    n_before = len(glac_calls)
    rec_rep = IR.run(
        cand_dir, spec_path, tmp_path / "out_rep", reference=None, weights="ranker-glacier",
        iceberg_checkpoint=ckpt, iceberg_mode="replace", iceberg_max_nodes=8,
        processes=1, threads=1, log=lambda *a: None,
    )
    assert len(glac_calls) == n_before, "iceberg_mode='replace' should skip calling GLACIER!"
    assert rec_rep["config"]["iceberg"]["mode"] == "replace"
    assert IR.read_ranked(tmp_path / "out_rep").to_pandas()["simulated"].notna().all()

    # 7e. Upfront validation guards
    with pytest.raises(ValueError, match="require iceberg_checkpoint"):
        IR.run(cand_dir, spec_path, tmp_path / "b1", reference=None, weights="ranker-glacier", iceberg_weight=0.5, log=lambda *a: None)
    with pytest.raises(ValueError, match="iceberg_energy_match"):
        IR.run(cand_dir, spec_path, tmp_path / "b2", reference=None, weights="ranker-glacier", iceberg_checkpoint=ckpt, iceberg_null_energy="merge204060", log=lambda *a: None)
    with pytest.raises(ValueError, match="glacier scorer"):
        IR.run(cand_dir, spec_path, tmp_path / "b3", reference=None, weights="formula-only", iceberg_checkpoint=ckpt, log=lambda *a: None)
    with pytest.raises(ValueError, match="listnet_model"):
        IR.run(cand_dir, spec_path, tmp_path / "b4", reference=None, weights="wave2_listnet_v2clean", iceberg_checkpoint=ckpt, log=lambda *a: None)
    with pytest.raises(ValueError, match="iceberg_weight"):
        IR.run(cand_dir, spec_path, tmp_path / "b5", reference=None, weights="ranker-glacier", iceberg_checkpoint=ckpt, iceberg_weight=np.bool_(True), log=lambda *a: None)


# --------------------------------------------------------------------------------------------- 8. Offline Kaggle code.zip & deploy guards


@pytest.mark.slow
def test_kaggle_offline_code_zip_isolation_and_deploy_guards(tmp_path: Path):
    K = _load_script_module("kaggle_upload_iceberg_test", "pipeline/deploy/kaggle_upload.py")

    files = sorted([
        *(str(f.relative_to(REPO_ROOT)) for d in ("pipeline", "clean") for f in (REPO_ROOT / d).rglob("*.py")),
        *(str(f.relative_to(REPO_ROOT)) for f in (REPO_ROOT / "pipeline" / "isomer_rank" / "weight_sets").glob("*.json")),
    ])
    files = [f for f in files if not f.startswith(("pipeline/tests/", "pipeline/results/", "pipeline/deploy/"))]
    assert any(f.startswith("pipeline/iceberg/") for f in files), "pipeline/iceberg/ missing from code.zip!"
    assert not any(f.startswith("pipeline/results/") for f in files)

    zpath = tmp_path / "code.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(REPO_ROOT / f, f)
    unpack = tmp_path / "unpacked"
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(unpack)

    probe = f"""
import sys
sys.path.insert(0, {str(unpack)!r})
BLOCKED = ('dgl', 'torch_scatter', 'torch_geometric', 'pygmtools', 'einops', 'pytorch_lightning', 'lightning', 'pipeline.results')
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        for b in BLOCKED:
            if fullname == b or fullname.startswith(b + '.'):
                raise ImportError(f'Blocked forbidden offline dependency: {{fullname}}')
        return None
sys.meta_path.insert(0, _Blocker())
import pipeline.iceberg
import pipeline.iceberg.scorer
import pipeline.isomer_rank.stage
import pipeline.run
import pipeline.submission
assert pipeline.iceberg.IcebergJoint is not None
assert pipeline.iceberg.scorer.score_shortlist is not None
print('OFFLINE_CODE_ZIP_OK')
"""
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=60, check=True)
    assert "OFFLINE_CODE_ZIP_OK" in res.stdout

    src = K.notebook_source(
        None,
        stack_options={
            "iceberg": "iceberg.pt",
            "iceberg_mode": "backfill",
            "iceberg_weight": 0.4,
            "iceberg_scale": 1.15,
            "iceberg_energy_match": True,
            "iceberg_null_energy": "merge204060",
            "iceberg_max_nodes": 80,
        },
    )
    assert "ICEBERG = 'iceberg.pt'" in src
    assert "ICEBERG_MODE = 'backfill'" in src
    assert "ICEBERG_WEIGHT = 0.4" in src
    assert "ICEBERG_SCALE = 1.15" in src
    assert "ICEBERG_ENERGY_MATCH = True" in src
    assert "ICEBERG_NULL_ENERGY = 'merge204060'" in src
    assert "ICEBERG_MAX_NODES = 80" in src

    for bad in (
        {"iceberg_weight": 0.4},
        {"iceberg": "iceberg.pt", "iceberg_null_energy": "merge204060"},
        {"iceberg": "iceberg*.pt"},
        {"iceberg": "iceberg.pt", "iceberg_weight": np.bool_(True)},
        {"iceberg": "iceberg.pt", "iceberg_max_nodes": 0},
        {"iceberg": "iceberg.pt", "listnet_model": "ln.json"},
    ):
        with pytest.raises(SystemExit):
            K.validate_stack_options(bad)
    with pytest.raises(SystemExit, match="ListNet"):
        K.validate_stack_options({"iceberg": "iceberg.pt"}, K.notebook_set("wave2_listnet_v2clean"))
    with pytest.raises(SystemExit, match="c > 0"):
        K.validate_stack_options({"iceberg": "iceberg.pt"}, K.notebook_set("formula-only"))


# --------------------------------------------------------------------------------------------- 9. Colab plan & CLI contract


def test_colab_iceberg_plan_dry_run_and_cli_contract(monkeypatch, capsys):
    CI = _load_script_module("colab_iceberg_plan_test", "pipeline/results/iceberg_timstof/scripts/colab_iceberg.py")
    TI = _load_script_module("train_iceberg_cli_test", "pipeline/results/iceberg_timstof/scripts/train_iceberg.py")

    # 9a. `plan` NEVER invokes Colab CLI
    monkeypatch.setattr(
        CI.colab_ops, "run_colab",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("plan MUST NEVER invoke colab CLI!")),
    )
    monkeypatch.setattr(
        sys, "argv",
        ["colab_iceberg.py", "plan", "--gpu", "H100", "--fallback-gpu", "G4,A100,L4", "--max-cu", "45.0"],
    )
    CI.main()
    out = capsys.readouterr().out
    doc = json.loads(out)
    assert doc["mode"] == "DRY_RUN_0_CU"
    assert doc["colab_called"] is False
    assert doc["gpu_order"] == ["H100", "G4", "A100", "L4"]
    assert doc["upload_sizes_mb"]["code_tar_gz"] > 0

    # 9b. Every stage command built by colab_iceberg.py parses cleanly through train_iceberg.parse_args()!
    ns = argparse.Namespace(
        gen_steps=6000, gen_batch_size=64, gen_lr=2e-4, gen_workers=8, gen_max_wall=2100,
        inten_steps=16000, inten_batch_size=32, inten_lr=2e-4, inten_max_wall=4200,
        contr_steps=6000, contr_batch_size=16, contr_lr=8e-5, contr_max_wall=2400,
        max_nodes=100, val_every=500, seed=0,
    )
    cmds = CI.build_stage_train_cmds(ns)
    for st_name in ("gen", "inten", "contr"):
        parsed = TI.parse_args(cmds[st_name][3:])  # strip `python3 -I <script>`
        assert parsed.stage == st_name
        assert parsed.banned_keys == "/content/vol/data/banned_keys_iceberg.txt"
        assert parsed.max_wall_seconds > 0
        if st_name == "gen":
            assert parsed.workers == 8

    # 9c. Exact training log filename parity (HIGH-5) and gen_best dev pull (LOW-5)
    assert CI.TRAIN_LOG_FILENAME == TI.TRAIN_LOG_FILENAME == "log.jsonl"
    pulls = dict(CI._stage_pull_spec(Path("/tmp/run"), Path("/tmp/dev")))
    for st_name in ("gen", "inten", "contr"):
        assert f"/content/vol/out/{st_name}/{TI.TRAIN_LOG_FILENAME}" in pulls
    assert "/content/vol/dev_out/dev_unseen_iceberg_gen_best.parquet" in pulls

    # 9d. MEDIUM-2: live CU budget helper respects --max-cu strictly (0 CU calls — mocked)
    import time as _t
    rem_ok = CI._remaining_wall_seconds(
        _t.monotonic() - 1800.0, "H100", max_cu=45.0, prior_ledger_cu=0.0, cu_before=None, cfg=Path("/tmp/x.json"), reserve_seconds=900.0
    )
    assert 8000.0 < rem_ok < 9000.0  # 45/14.5*3600 - 1800 - 900 ~= 8472s
    rem_zero = CI._remaining_wall_seconds(
        _t.monotonic() - 10800.0, "H100", max_cu=45.0, prior_ledger_cu=5.0, cu_before=None, cfg=Path("/tmp/x.json"), reserve_seconds=900.0
    )
    assert rem_zero == 0.0


# --------------------------------------------------------------------------------------------- 10. Pre-training audit regressions


def test_critical1_critical2_buffers_nan_ce_and_zero_drift(tmp_path: Path):
    """CRITICAL-1 & CRITICAL-2: fixed constants are buffers (never in .parameters()), NaN CEs produce
    strictly finite forward/backward gradients and map to 35.0 eV in IcebergSpectrumTable, and all 7
    fixed buffers have max_abs_diff == 0.0 across optimizer steps in all 3 stages."""
    TI = _load_script_module("train_iceberg_crit_test", "pipeline/results/iceberg_timstof/scripts/train_iceberg.py")

    tiny = _tiny_joint_model()
    # Verify NONE of the 7 fixed constants are nn.Parameters (even after requires_grad_(True)!)
    tiny.gen.requires_grad_(True)
    tiny.inten.requires_grad_(True)
    gen_param_names = {n for n, _ in tiny.gen.named_parameters()}
    inten_param_names = {n for n, _ in tiny.inten.named_parameters()}
    fixed_names = {
        "broken_onehot",
        "adduct_embedder",
        "collision_embedder_denominators",
        "collision_embed_merged",
        "instrument_embedder",
        "inten_buckets",
        "embedder.int_to_feat_matrix",
    }
    assert gen_param_names.isdisjoint(fixed_names), f"Fixed constant leaked into gen.parameters(): {gen_param_names & fixed_names}"
    assert inten_param_names.isdisjoint(fixed_names), f"Fixed constant leaked into inten.parameters(): {inten_param_names & fixed_names}"

    # Verify _collision_pe with NaN CEs gives exact finite output & zero NaN gradients
    ce_in = torch.tensor([35.0, float("nan"), 40.0], dtype=torch.float32)
    pe_out = M._collision_pe(ce_in, tiny.gen.collision_embedder_denominators, tiny.gen.collision_embed_merged)
    assert torch.isfinite(pe_out).all()
    assert torch.allclose(pe_out[1], tiny.gen.collision_embed_merged)

    # Snapshot all 7 buffers before training
    init_ckpt = tmp_path / "init_crit.pt"
    tiny.save(init_ckpt, extra={"source": "crit_test"})
    gen_bufs_before = {k: v.clone() for k, v in tiny.gen.named_buffers()}
    inten_bufs_before = {k: v.clone() for k, v in tiny.inten.named_buffers()}

    # Build parquet containing BOTH NaN CEs and finite CEs
    mols_spec = [
        ("K_ASP_00000001-UHFFFAOYSA-N", "CC(=O)Oc1ccccc1C(=O)O", "[M+H]+", "timsTOF", "train", 181.050, float("nan"), [93.034, 121.028, 138.031], [0.25, 1.0, 0.6]),
        ("K_ASP_00000001-UHFFFAOYSA-N", "CC(=O)Oc1ccccc1C(=O)O", "[M+Na]+", "timsTOF", "train", 203.032, float("nan"), [121.028, 161.021, 185.021], [0.4, 1.0, 0.5]),
        ("K_CAF_00000002-UHFFFAOYSA-N", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "[M+H]+", "timsTOF", "train", 195.088, 35.0, [110.071, 138.066, 165.077], [0.3, 1.0, 0.5]),
        ("K_IBU_00000003-UHFFFAOYSA-N", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M+H]+", "timsTOF", "val", 207.138, float("nan"), [119.086, 161.133], [0.4, 1.0]),
    ]
    rows = []
    for mk, raw_s, ad, inst, sp, pmz, ce, mzs, its in mols_spec:
        canon = C.simulable_smiles(raw_s)
        rows.append({
            "molecule_key": mk, "inchikey14": mk[:14], "iceberg_smiles": canon,
            "formula": C.form_from_smi(canon), "natoms": np.int16(C.mol_atom_info(canon)["natoms"]),
            "cho_only": ("N" not in canon), "adduct": ad, "instrument": inst, "ingest_lib": "unit_test",
            "precursor_mz": np.float32(pmz), "ce_ev": np.float32(ce), "ce_is_merged": bool(np.isnan(ce)),
            "split": sp, "mz": [np.float32(x) for x in mzs], "intensity": [np.float32(x) for x in its],
        })
    pq_p = tmp_path / "nan_ce.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), pq_p)

    # CRITICAL-2: IcebergSpectrumTable sanitizes all NaN CEs -> 35.0 eV
    tbl = TI.IcebergSpectrumTable(pq_p)
    assert np.isfinite(tbl.ce_ev).all() and np.allclose(tbl.ce_ev, 35.0)

    dec_pq = tmp_path / "dec.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"formula": C.form_from_smi("CC(=O)Oc1ccccc1C(=O)O"), "molecule_key": "K_DEC_00000009-UHFFFAOYSA-N", "iceberg_smiles": C.simulable_smiles("CC(=O)Oc1ccc(C(=O)O)cc1")},
    ]), preserve_index=False), dec_pq)

    # Run all 3 stages and assert: finite grad_norm in log.jsonl, step-0 val logged (HIGH-6), AND 0.0 buffer drift!
    cur_ckpt = init_ckpt
    for st, extra in (
        ("gen", []),
        ("inten", []),
        ("contr", ["--decoys", str(dec_pq), "--k-decoys", "1"]),
    ):
        od = tmp_path / f"crit_{st}"
        TI.train(TI.parse_args([
            "--stage", st, "--init", str(cur_ckpt), "--data", str(pq_p), "--out", str(od),
            "--steps", "2", "--batch", "2", "--lr", "1e-3", "--warmup", "1", "--max-nodes", "8",
            "--log-every", "1", "--eval-every", "2", "--device", "cpu", "--seed", "0", *extra,
        ]))
        log_recs = [json.loads(ln) for ln in (od / "log.jsonl").read_text().splitlines() if ln.strip()]
        assert any(r["type"] == "val" and r["step"] == 0 for r in log_recs), f"missing step-0 val in {st}"
        tr_recs = [r for r in log_recs if r["type"] == "train"]
        assert len(tr_recs) == 2 and all(np.isfinite(r["grad_norm"]) for r in tr_recs)
        if st == "contr":
            assert all("full_loss" in r for r in tr_recs)
        m_after = M.load_checkpoint(od / "last.pt", device="cpu")
        for k, v0 in gen_bufs_before.items():
            assert float((m_after.gen.get_buffer(k) - v0).abs().max().item()) == 0.0, f"gen buffer {k} drifted in {st}!"
        for k, v0 in inten_bufs_before.items():
            assert float((m_after.inten.get_buffer(k) - v0).abs().max().item()) == 0.0, f"inten buffer {k} drifted in {st}!"
        cur_ckpt = od / "best.pt"


def test_high1_high2_high7_tolerance_matching_merge_sum_and_leaf_stopping():
    """HIGH-1: boundary-crossing tolerance match; HIGH-2: merge_rows SUM; HIGH-7: noise/precursor filter + leaf stopping."""
    TI = _load_script_module("train_iceberg_h127_test", "pipeline/results/iceberg_timstof/scripts/train_iceberg.py")

    # HIGH-1: 195.088 vs 195.090 crosses a 0.01 Da floor boundary (floor*100 = 19508 vs 19509), diff = 0.002 <= 0.01 -> exact 1.0!
    pred_mz = torch.tensor([[195.090, 138.070]], dtype=torch.float32)
    pred_it = torch.tensor([[0.6, 1.0]], dtype=torch.float32, requires_grad=True)
    pred_val = torch.ones((1, 2), dtype=torch.bool)
    targ_mz = torch.tensor([[195.088, 138.066]], dtype=torch.float32)
    targ_it = torch.tensor([[0.6, 1.0]], dtype=torch.float32)
    targ_val = torch.ones((1, 2), dtype=torch.bool)
    cut_mz = torch.tensor([250.0], dtype=torch.float32)
    hyb, cos_v, ent_v = TI.sparse_hybrid_similarity_batch(pred_mz, pred_it, pred_val, targ_mz, targ_it, targ_val, cut_mz)
    assert abs(float(cos_v.item()) - 1.0) < 1e-4, f"expected cos=1.0 across 0.01 Da boundary, got {cos_v.item()}"
    assert abs(float(ent_v.item()) - 1.0) < 1e-4, f"expected ent=1.0 across 0.01 Da boundary, got {ent_v.item()}"
    assert abs(float(hyb.item()) - 1.0) < 1e-4
    # Perturbed intensities yield finite bounded gradients
    pred_it2 = torch.tensor([[0.3, 1.0]], dtype=torch.float32, requires_grad=True)
    hyb2, _, _ = TI.sparse_hybrid_similarity_batch(pred_mz, pred_it2, pred_val, targ_mz, targ_it, targ_val, cut_mz)
    hyb2.sum().backward()
    assert pred_it2.grad is not None and torch.isfinite(pred_it2.grad).all() and pred_it2.grad.abs().max().item() < 1e4

    # HIGH-2: merge_rows SUMS colliding rows in the same 0.01 Da bin and keeps strongest contributor's m/z
    mz_in = np.array([100.001, 100.004, 150.002], dtype=np.float64)
    it_in = np.array([0.25, 0.40, 0.80], dtype=np.float64)
    mz_m, it_m = M.merge_rows(mz_in, it_in)
    assert len(mz_m) == 2
    assert np.isclose(mz_m[0], 100.004, atol=1e-9)
    assert np.isclose(it_m[0], 0.65, atol=1e-9), f"expected SUM 0.65, got {it_m[0]}"
    assert np.isclose(it_m[1], 0.80, atol=1e-9)

    # HIGH-7: annotate_gen_tree filters noise (<0.005) & precursor (>prec-1.5) and produces leaf stopping targets (all-zero targ)
    info = C.mol_atom_info(C.simulable_smiles("CC(=O)Oc1ccccc1C(=O)O"))
    # Only noise/precursor peaks -> empty
    assert TI.annotate_gen_tree(info, "[M+H]+", np.array([181.050, 121.028]), np.array([1.0, 0.001]), precursor_mz=181.050) == []
    # Real aspirin fragment peaks (121.028, 138.031, 163.039) -> BOTH positive parent AND all-zero leaf targets!
    exs = TI.annotate_gen_tree(
        info, "[M+H]+",
        np.array([121.028, 138.031, 163.039, 181.050]),
        np.array([1.0, 0.6, 0.5, 1.0]),
        precursor_mz=181.050,
    )
    assert any(float(e["targ"].sum()) > 0.0 for e in exs), "missing positive parent examples"
    assert any(float(e["targ"].sum()) == 0.0 for e in exs), "missing all-zero leaf stopping examples!"


def test_high3_high4_medium3_low1_scorer_determinism_parity_and_precomputed_metric(tmp_path: Path, monkeypatch):
    """HIGH-3: batch/order invariance + share_dag shard isolation; HIGH-4: multi-ckpt parity filtering;
    MEDIUM-3: stage.py --iceberg-scores metric resolution; LOW-1: assert_zero_leakage checked count."""
    from pipeline.iceberg import scorer as SC_I
    from pipeline.isomer_rank import score as SC
    from pipeline.isomer_rank import scorers as SR_SC
    from pipeline.isomer_rank import stage as IR
    from pipeline.formula.rules import mass_of, pack_keys, parse_formula
    from pipeline.formula_to_isomer import structures as ST
    from clean.adducts import ADDUCTS

    ckpt1 = tmp_path / "m1.pt"
    ckpt2 = tmp_path / "m2.pt"
    m1 = _tiny_joint_model()
    m1.save(ckpt1)
    torch.manual_seed(99)
    m2 = _tiny_joint_model()
    m2.save(ckpt2)

    # HIGH-3a: batch-size and batch-order invariance for default share_dag=False AND explicit share_dag=True
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    jobs_a = {("[M+H]+", 20.0, "timsTOF"): smis, ("[M+H]+", 40.0, "timsTOF"): smis}
    jobs_b = {("[M+H]+", 20.0, "timsTOF"): list(reversed(smis)), ("[M+H]+", 40.0, "timsTOF"): list(reversed(smis))}
    out_bs1, _ = SC_I.simulate_missing_multi(jobs_a, ckpt1, max_nodes=8, device="cpu", threads=2, batch_size=1, log=lambda *a: None)
    out_bs4, _ = SC_I.simulate_missing_multi(jobs_b, ckpt1, max_nodes=8, device="cpu", threads=2, batch_size=4, log=lambda *a: None)
    for k in jobs_a:
        for s in smis:
            assert np.allclose(out_bs1[k][s][0], out_bs4[k][s][0], atol=1e-6)
            assert np.allclose(out_bs1[k][s][1], out_bs4[k][s][1], atol=1e-6)

    # share_dag=True single-energy vs multi-energy must match identically AND stay isolated in cache metadata
    cache_dir = tmp_path / "cache_sd"
    out_sd_multi, _ = SC_I.simulate_missing_multi(
        jobs_a, ckpt1, max_nodes=8, device="cpu", threads=2, batch_size=2, share_dag=True,
        caches={k: cache_dir for k in jobs_a}, log=lambda *a: None,
    )
    out_sd_single, _ = SC_I.simulate_missing_multi(
        {("[M+H]+", 20.0, "timsTOF"): smis[:1]}, ckpt1, max_nodes=8, device="cpu", threads=2, batch_size=1, share_dag=True, log=lambda *a: None,
    )
    assert np.allclose(out_sd_multi[("[M+H]+", 20.0, "timsTOF")][smis[0]][1], out_sd_single[("[M+H]+", 20.0, "timsTOF")][smis[0]][1], atol=1e-6)
    sha1 = SC_I.file_sha256(ckpt1)
    assert len(SC_I.store_lookup([cache_dir], set(smis), iceberg_sha256=sha1, adduct="[M+H]+", energy=20.0, instrument="timsTOF", max_nodes=8, share_dag=True)) == 2
    assert len(SC_I.store_lookup([cache_dir], set(smis), iceberg_sha256=sha1, adduct="[M+H]+", energy=20.0, instrument="timsTOF", max_nodes=8, share_dag=False)) == 0

    # HIGH-4: infer_dev records parity for EVERY checkpoint tag & eval_dev filters by winner_tag
    ID = _load_script_module("infer_dev_h4_test", "pipeline/results/iceberg_timstof/scripts/infer_dev.py")
    ED = _load_script_module("eval_dev_h4_test", "pipeline/results/iceberg_timstof/scripts/eval_dev.py")
    c_pq = tmp_path / "dev_cands.parquet"
    s_pq = tmp_path / "dev_specs.parquet"
    pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K1", "orig_row": 0, "in_shortlist": True, "smiles": smis[0]},
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K2", "orig_row": 1, "in_shortlist": True, "smiles": smis[1]},
    ]).to_parquet(c_pq, index=False)
    pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "adduct": "[M+H]+", "precursor_mz": 181.050, "ms2_mzs": [93.034, 121.028, 138.031], "ms2_normalized_intensities": [0.3, 1.0, 0.6], "collision_energy_ev": [35.0], "instrument_type": "timsTOF"},
    ]).to_parquet(s_pq, index=False)
    dev_out = tmp_path / "dev_out"
    ID.run_dev_inference(c_pq, s_pq, [("init", ckpt1), ("contr_best", ckpt2)], dev_out, max_nodes=8, device="cpu", threads=2, batch_size=2)
    par_p = dev_out / "gpu_parity_sample.parquet"
    par_df = pq.read_table(par_p).to_pandas()
    assert set(par_df["checkpoint_tag"].unique().tolist()) == {"init", "contr_best"}
    res_par = ED.verify_cpu_load_and_parity(ckpt2, par_p, s_pq, checkpoint_tag="contr_best", max_nodes=8)
    assert res_par["parity_pass_1e3"] is True and res_par["parity_rows_checked"] == 2
    with pytest.raises(ValueError, match="0 parity rows"):
        ED.verify_cpu_load_and_parity(ckpt2, par_p, s_pq, checkpoint_tag="nonexistent_tag", max_nodes=8)

    # MEDIUM-3: stage.py --iceberg-scores with infer_dev.py schema resolves iceberg_<metric> cleanly!
    cand_dir = tmp_path / "cand_m3"
    cand_dir.mkdir()
    keys = [ST.competition_key(s) for s in smis]
    c0 = parse_formula("C9H8O4")
    fk0 = np.uint64(pack_keys(c0[None, :])[0])
    m0 = float(mass_of(c0[None, :])[0])
    spec_m3 = tmp_path / "spec_m3.parquet"
    pd.DataFrame([
        {"molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+Na]+", "precursor_mz": m0 + ADDUCTS["[M+Na]+"][2], "collision_energy_ev": [35.0], "instrument_type": "timsTOF", "ms2_mzs": [121.028], "ms2_normalized_intensities": [1.0]},
    ]).to_parquet(spec_m3, index=False)
    pd.DataFrame([
        {"molecule_id": "m1", "formula_key": fk0, "formula_rank": np.int32(1), "formula_llr": 0.0, "key": k, "smiles": s, "pmid_count": np.int32(1), "patent_count": np.int32(0), "n_taxa": np.int32(0), **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS}}
        for k, s in zip(keys, smis)
    ]).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_m3)}}))
    pre_pq = tmp_path / "pre_scores.parquet"
    pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": keys[0], "iceberg_hybrid": 0.77, "iceberg_cosine": 0.88, "iceberg_entropy": 0.66},
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": keys[1], "iceberg_hybrid": 0.22, "iceberg_cosine": 0.33, "iceberg_entropy": 0.11},
    ]).to_parquet(pre_pq, index=False)
    monkeypatch.setattr(SR_SC, "ranker_cosine", lambda *a, **k: (np.array([0.4, 0.4]), np.array([False]), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0}))
    monkeypatch.setattr("pipeline.isomer_rank.combiner.needs", lambda *a, **k: [])
    rec_m3 = IR.run(
        cand_dir, spec_m3, tmp_path / "out_m3", reference=None, weights="ranker-glacier",
        iceberg_scores=pre_pq, iceberg_mode="replace", iceberg_metric="cosine", processes=1, threads=1, log=lambda *a: None,
    )
    assert rec_m3["config"]["iceberg"]["column"] == "iceberg_cosine"
    assert rec_m3["config"]["iceberg"]["rows_scored"] == 2

    # LOW-1: assert_zero_leakage counts ik14s in "checked"
    PD = _load_script_module("prepare_data_low1_test", "pipeline/results/iceberg_timstof/scripts/prepare_data.py")
    aud = PD.assert_zero_leakage("ik_only", [], set(), set(), ik14s=["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"])
    assert aud["checked"] == 2


# --------------------------------------------------------------------------------------------- 11. Round-2 audit regressions


def test_r2_scorer_flat_batch_cap_and_mol_cache_reuse(tmp_path: Path, monkeypatch):
    """HIGH-R2-1: when share_dag=False, flat_infos NEVER exceeds cur_bs even for 3-energy jobs,
    and reusing mol_cache skips redundant RDKit/graph featurization with bit-exact identical output."""
    from pipeline.iceberg import scorer as SC_I

    ckpt = tmp_path / "r2_tiny.pt"
    _tiny_joint_model().save(ckpt)

    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
    ]
    jobs = {
        ("[M+H]+", 20.0, "timsTOF"): smis,
        ("[M+H]+", 40.0, "timsTOF"): smis,
        ("[M+H]+", 60.0, "timsTOF"): smis,
    }

    # Spy on IcebergJoint.predict_batch to record every flat batch size
    observed_bs: list[int] = []
    orig_predict_batch = M.IcebergJoint.predict_batch

    def _spy_predict_batch(self, infos, *args, **kwargs):
        observed_bs.append(len(infos))
        return orig_predict_batch(self, infos, *args, **kwargs)

    monkeypatch.setattr(M.IcebergJoint, "predict_batch", _spy_predict_batch)

    # Reference at large batch_size=16 (12 flat jobs)
    out_ref, _ = SC_I.simulate_missing_multi(jobs, ckpt, max_nodes=8, device="cpu", threads=2, batch_size=16, log=lambda *a: None)
    assert observed_bs and max(observed_bs) <= 16

    # batch_size=4 with 3 energies/mol -> each batch must stay <= 4 (previously silently expanded to 12!)
    observed_bs.clear()
    out_bs4, _ = SC_I.simulate_missing_multi(jobs, ckpt, max_nodes=8, device="cpu", threads=2, batch_size=4, log=lambda *a: None)
    assert observed_bs and max(observed_bs) <= 4, f"flat_infos exceeded cur_bs=4: {observed_bs}"
    assert sum(observed_bs) == 12

    # batch_size=2 with 3 energies/mol -> single mol's energies are chunked so flat_infos NEVER exceeds 2!
    observed_bs.clear()
    out_bs2, _ = SC_I.simulate_missing_multi(jobs, ckpt, max_nodes=8, device="cpu", threads=2, batch_size=2, log=lambda *a: None)
    assert observed_bs and max(observed_bs) <= 2, f"flat_infos exceeded cur_bs=2: {observed_bs}"
    assert sum(observed_bs) == 12

    for k in jobs:
        for s in smis:
            assert np.allclose(out_ref[k][s][0], out_bs4[k][s][0], atol=1e-6)
            assert np.allclose(out_ref[k][s][1], out_bs4[k][s][1], atol=1e-6)
            assert np.allclose(out_ref[k][s][0], out_bs2[k][s][0], atol=1e-6)
            assert np.allclose(out_ref[k][s][1], out_bs2[k][s][1], atol=1e-6)

    # Shared mol_cache: 1st call populates cache; 2nd call makes ZERO RDKit/graph featurization calls & bit-exact output!
    mol_cache: dict = {}
    out_c1, _ = SC_I.simulate_missing_multi(
        jobs, ckpt, max_nodes=8, device="cpu", threads=2, batch_size=4, mol_cache=mol_cache, log=lambda *a: None
    )
    assert set(mol_cache.keys()) == set(smis)

    featurize_calls = {"info": 0, "graph": 0}
    orig_info = C.mol_atom_info
    orig_graph = G.featurize_mol_graph

    def _spy_info(*a, **k):
        featurize_calls["info"] += 1
        return orig_info(*a, **k)

    def _spy_graph(*a, **k):
        featurize_calls["graph"] += 1
        return orig_graph(*a, **k)

    monkeypatch.setattr(C, "mol_atom_info", _spy_info)
    monkeypatch.setattr(G, "featurize_mol_graph", _spy_graph)

    out_c2, _ = SC_I.simulate_missing_multi(
        jobs, ckpt, max_nodes=8, device="cpu", threads=2, batch_size=4, mol_cache=mol_cache, log=lambda *a: None
    )
    assert featurize_calls == {"info": 0, "graph": 0}, f"mol_cache missed: {featurize_calls}"
    for k in jobs:
        for s in smis:
            assert np.array_equal(out_c1[k][s][0], out_c2[k][s][0])
            assert np.array_equal(out_c1[k][s][1], out_c2[k][s][1])


def test_r2_infer_dev_incremental_parity_and_max_wall_seconds(tmp_path: Path, monkeypatch):
    """HIGH-R2-1: infer_dev.py writes gpu_parity_sample.parquet & timing_benchmark.json incrementally
    after EACH checkpoint, shares mol_cache, and stops cleanly between checkpoints at --max-wall-seconds."""
    ID = _load_script_module("infer_dev_r2_test", "pipeline/results/iceberg_timstof/scripts/infer_dev.py")

    ckpt1 = tmp_path / "c1.pt"
    ckpt2 = tmp_path / "c2.pt"
    ckpt3 = tmp_path / "c3.pt"
    _tiny_joint_model().save(ckpt1)
    torch.manual_seed(11)
    _tiny_joint_model().save(ckpt2)
    torch.manual_seed(22)
    _tiny_joint_model().save(ckpt3)

    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    c_pq = tmp_path / "dev_cands.parquet"
    s_pq = tmp_path / "dev_specs.parquet"
    pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K1", "orig_row": 0, "in_shortlist": True, "smiles": smis[0]},
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K2", "orig_row": 1, "in_shortlist": True, "smiles": smis[1]},
    ]).to_parquet(c_pq, index=False)
    pd.DataFrame([
        {
            "dataset": "enveda_natural_products", "molecule_id": "m1", "adduct": "[M+H]+", "precursor_mz": 181.050,
            "ms2_mzs": [93.034, 121.028, 138.031], "ms2_normalized_intensities": [0.3, 1.0, 0.6],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
        },
    ]).to_parquet(s_pq, index=False)

    # Advance a simulated monotonic clock past max_wall_seconds immediately after checkpoint #1 completes,
    # and assert incremental disk outputs exist BEFORE checkpoint #2 would even begin!
    fake_clock = {"t": 100.0}
    monkeypatch.setattr(ID.time, "monotonic", lambda: fake_clock["t"])

    orig_sim = ID.S.simulate_missing_multi
    seen_caches: list[int] = []

    def _wrapped_sim(*args, **kwargs):
        mc = kwargs.get("mol_cache")
        assert isinstance(mc, dict), "infer_dev must pass a shared mol_cache dict"
        seen_caches.append(id(mc))
        res = orig_sim(*args, **kwargs)
        fake_clock["t"] += 15.0  # push elapsed past max_wall_seconds=10.0 after 1st ckpt!
        return res

    monkeypatch.setattr(ID.S, "simulate_missing_multi", _wrapped_sim)

    out_dir = tmp_path / "dev_out_r2"
    timing = ID.run_dev_inference(
        c_pq, s_pq, [("contr_best", ckpt1), ("inten_best", ckpt2), ("gen_best", ckpt3)],
        out_dir, max_nodes=8, device="cpu", threads=2, batch_size=2, max_wall_seconds=10.0,
    )
    assert len(seen_caches) == 1
    assert timing["stopped_early_wall_cap"] is True
    assert timing["skipped_wall_cap"] == ["inten_best", "gen_best"]
    assert list(timing["checkpoints"].keys()) == ["contr_best"]
    assert (out_dir / "dev_unseen_iceberg_contr_best.parquet").is_file()
    assert not (out_dir / "dev_unseen_iceberg_inten_best.parquet").exists()
    assert not (out_dir / "dev_unseen_iceberg_gen_best.parquet").exists()

    # Incremental parity sample & timing JSON are both present and valid after the 1st checkpoint!
    par_df = pq.read_table(out_dir / "gpu_parity_sample.parquet").to_pandas()
    assert set(par_df["checkpoint_tag"].unique().tolist()) == {"contr_best"}
    assert len(par_df) == 2
    saved_timing = json.loads((out_dir / "timing_benchmark.json").read_text())
    assert saved_timing["stopped_early_wall_cap"] is True
    assert list(saved_timing["checkpoints"].keys()) == ["contr_best"]


def test_r2_colab_stage4_priority_budget_and_failed_alloc_cleanup(tmp_path: Path, monkeypatch, capsys):
    """HIGH-R2-1 + MEDIUM-R2-2: default --max-cu=60.0 with realistic worst-case <= max_cu,
    Stage-4 priority ordering (`contr_best` first, `gen_best` last) + `--max-wall-seconds`,
    and failed `allocate_session` calls `stop` defensively with 0 `download_chunked` calls & 0 `gpu=None` ledger rows."""
    CI = _load_script_module("colab_iceberg_r2_test", "pipeline/results/iceberg_timstof/scripts/colab_iceberg.py")
    ID = _load_script_module("infer_dev_r2_cli_test", "pipeline/results/iceberg_timstof/scripts/infer_dev.py")

    # 1. Default `plan` uses max_cu=60.0 and realistic Stage-4 estimates (1800s H100 / 2400s G4,A100) <= max_cu
    monkeypatch.setattr(
        CI.colab_ops, "run_colab",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("plan MUST NEVER invoke colab CLI!")),
    )
    monkeypatch.setattr(sys, "argv", ["colab_iceberg.py", "plan"])
    CI.main()
    doc = json.loads(capsys.readouterr().out)
    assert doc["max_cu_cap"] == 60.0
    assert doc["worst_case_wall_hours_cap"]["H100"] == round((2100 + 4200 + 2400 + 1800) / 3600.0, 2)
    assert doc["worst_case_wall_hours_cap"]["G4"] == round((2100 + 4200 + 2400 + 2400) / 3600.0, 2)
    assert all(v <= doc["max_cu_cap"] for v in doc["worst_case_cu_cap"].values())

    # 2. Stage-4 command orders highest-priority checkpoints first and parses cleanly through infer_dev.parse_args()
    ns4 = argparse.Namespace(max_nodes=100, infer_batch_size=64)
    cmd_full = CI.build_stage4_infer_cmd(ns4, ran_contr=True, max_wall_seconds=1650)
    parsed_full = ID.parse_args(cmd_full[3:])
    tags_full = [ID._parse_ckpt_arg(c)[0] for c in parsed_full.ckpt]
    assert tags_full == ["contr_best", "inten_best", "init", "contr_last", "gen_best"]
    assert parsed_full.max_wall_seconds == 1650.0

    cmd_noc = CI.build_stage4_infer_cmd(ns4, ran_contr=False, max_wall_seconds=900)
    parsed_noc = ID.parse_args(cmd_noc[3:])
    assert [ID._parse_ckpt_arg(c)[0] for c in parsed_noc.ckpt] == ["inten_best", "init", "gen_best"]

    # 3. MEDIUM-R2-2: failed allocate_session calls `stop` defensively, 0 download_chunked calls, 0 ledger rows!
    monkeypatch.setattr(CI, "COLAB_DIR", tmp_path / "colab")
    monkeypatch.setattr(CI, "CKPT_DIR", tmp_path / "ckpts")
    monkeypatch.setattr(CI, "DEV_SCORES_DIR", tmp_path / "dev_scores")
    ledger_p = tmp_path / "colab" / "cu_ledger.json"

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    init_p = tmp_path / "init.pt"
    init_p.write_bytes(b"stub")
    for fn in ("train_spectra.parquet", "isomer_decoys.parquet", "banned_keys_iceberg.txt"):
        (data_dir / fn).write_bytes(b"stub")
    cand_stub = tmp_path / "c.parquet"
    spec_stub = tmp_path / "s.parquet"
    cand_stub.write_bytes(b"stub")
    spec_stub.write_bytes(b"stub")
    monkeypatch.setattr(CI, "build_dev_infer_bundle", lambda *a, **k: (cand_stub, spec_stub))
    monkeypatch.setattr(CI, "build_code_tarball", lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"tar"), p)[2])

    colab_calls: list[tuple] = []
    dl_calls: list[tuple] = []

    class _Proc:
        def __init__(self, stdout: str = ""):
            self.stdout = stdout
            self.returncode = 0

    def _fake_run_colab(*a, **k):
        colab_calls.append(a)
        if a and a[0] == "usage":
            return _Proc("Current balance: 120.00 compute units\n")
        return _Proc("")

    def _fail_alloc(*a, **k):
        raise RuntimeError("Colab pool empty: H100/G4/A100/L4 unavailable")

    def _spy_download(*a, **k):
        dl_calls.append(a)
        raise AssertionError("download_chunked MUST NOT run when allocate_session failed!")

    monkeypatch.setattr(CI.colab_ops, "run_colab", _fake_run_colab)
    monkeypatch.setattr(CI.colab_ops, "allocate_session", _fail_alloc)
    monkeypatch.setattr(CI.colab_ops, "download_chunked", _spy_download)

    train_args = argparse.Namespace(
        session="test-fail-train", gpu="H100", fallback_gpu="G4,A100,L4", high_mem=False,
        init_ckpt=str(init_p), data_dir=str(data_dir), max_cu=60.0, min_balance=20.0,
        max_nodes=100, gen_steps=10, gen_batch_size=4, gen_lr=2e-4, gen_workers=2, gen_max_wall=600,
        inten_steps=10, inten_batch_size=4, inten_lr=2e-4, inten_max_wall=600,
        contr_steps=10, contr_batch_size=4, contr_lr=8e-5, contr_max_wall=600,
        val_every=5, infer_batch_size=8, run_name="fail_run", seed=0,
    )
    with pytest.raises(RuntimeError, match="Colab pool empty"):
        CI.cmd_train(train_args)
    assert any(c[:3] == ("stop", "-s", "test-fail-train") for c in colab_calls), f"stop not called: {colab_calls}"
    assert len(dl_calls) == 0
    assert not ledger_p.exists(), f"gpu=None ledger row should not have been written: {ledger_p.read_text()}"

    colab_calls.clear()
    infer_args = argparse.Namespace(
        session="test-fail-infer", gpu="H100", fallback_gpu="G4,A100,L4", high_mem=False,
        checkpoint=str(init_p), tag="eval", out_dir=str(tmp_path / "standalone"),
        instrument="timsTOF", max_nodes=100, infer_batch_size=8, min_balance=5.0,
    )
    with pytest.raises(RuntimeError, match="Colab pool empty"):
        CI.cmd_infer_dev(infer_args)
    assert any(c[:3] == ("stop", "-s", "test-fail-infer") for c in colab_calls), f"stop not called: {colab_calls}"
    assert len(dl_calls) == 0
    assert not ledger_p.exists()


