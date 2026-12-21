"""Wave 15 MA-1A-Lite pre-GPU contracts (all CPU, no Colab, no CASMI / external-check data).

  1. Default-OFF invariance: the shipped v2 checkpoint (and a random legacy-config model) gives bit-exact outputs
     (`max_abs_diff == 0.0`) against the `main` version of `model.py`, and the scorer matches the `main` scorer.
  2. Strict partial warm start: allowlisted new modules only; extra / shape-mismatched / non-allowlisted missing
     keys raise; `init_snapshot` taken after the load; health record PASS after a few optimizer steps.
  3. Gradient flow: unknown adduct row, unknown energy row, SY projection, both pooler gates, `tau_fp`, `tau_h2`.
  4. Graphormer layer checkpointing: gradient parity (< 1e-5) and fewer saved activations.
  5. Data: MA-0B mask never leaks, T25 `[M+Na]+`-only + `already_styled`, memory bank 256, small-slate fallback,
     view masking, sampler state resume determinism.
  6. Trainer: exact resume from a mid-run checkpoint, CU auto-abort at the K=4 check and at `k_ramp + offset`.
  7. Launcher dry run: `gpus == ["L4"]`, sync interval 1800, named sessions, `colab stop` in `finally`.
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from pipeline import model_health
from pipeline.paths import INPUTS, ROOT
from pipeline.subformula_ranker.data import (
    ENERGY_UNKNOWN_IDX,
    UNKNOWN_ADDUCT_ID,
    collate_w13c1_batch,
    make_synthetic_smoke_samples,
)
from pipeline.subformula_ranker.model import SubformulaRankerConfig, SubformulaRankerModel
from pipeline.subformula_ranker.multiview import (
    NEW_MODULE_PREFIXES,
    TAU_MAX,
    TAU_MIN,
    CheckpointedGraphormerLayer,
    ClsMemoryBank,
    MolIdMemoryBank,
    compute_sy_features,
    multiview_loss,
    warm_start_from_checkpoint,
)
from pipeline.subformula_ranker import multiview_data as MVD
from pipeline.subformula_ranker import train_multiview as TMV
from pipeline.subformula_ranker.tokenizer import TokenizerConfig

pytestmark = pytest.mark.slow

V2_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
TINY_G = {"num_encoder_layers": 2, "embedding_dim": 32, "ffn_embedding_dim": 64, "num_attention_heads": 4}
TINY_CFG = dict(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, d_int=16, fp_hidden=32, dropout=0.0, fp_dropout=0.0)
SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O", "COC(=O)c1ccccc1OC(C)=O", "O=C(O)c1ccc(OC(=O)C)cc1", "CC(=O)c1ccc(O)cc1C(=O)O",
    "O=C(O)c1ccccc1O", "O=C(O)c1ccc(O)cc1", "O=C(O)c1cccc(O)c1", "COc1cc(C=O)ccc1O", "COc1ccc(C=O)cc1O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CCCCc1ccc(C(C)C(=O)O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "COc1ccc2c(c1)oc(=O)c1ccccc21", "OCC1OC(O)C(O)C(O)C1O", "OCC1OC(O)C(O)C1O", "CCO", "CCCO",
    "c1ccc2ccccc2c1", "Oc1ccc2ccccc2c1", "CC(=O)Nc1ccc(O)cc1", "NC(=O)c1ccccc1O", "CC(N)C(=O)O", "NCC(=O)O",
]
EXCLUDED = [2, 7]


# --------------------------------------------------------------------------------------------- fixtures
def _legacy_module(name: str, relpath: str):
    """Import the `main` (merge-base) version of a module under a private name (needs git)."""
    try:
        base = subprocess.run(["git", "--no-optional-locks", "merge-base", "HEAD", "main"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        src = subprocess.run(["git", "--no-optional-locks", "show", f"{base}:{relpath}"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git main not available")
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(src, f"<main:{relpath}>", "exec"), mod.__dict__)
    return mod


def _tiny_model(**flags) -> SubformulaRankerModel:
    torch.manual_seed(0)
    cfg = SubformulaRankerConfig(**TINY_CFG, **flags)
    return SubformulaRankerModel(cfg=cfg, graphormer_args=TINY_G, tokenizer_cfg=TokenizerConfig(max_peaks=16))


def _tiny_v2_ckpt(path: Path) -> Path:
    _tiny_model().save(path, metadata={"kind": "tiny_v2_like"})
    return path


def _formula(smi: str) -> str:
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi))


def _spec_rows(rng, mol_ids, formulas, adducts_per_mol, e180_mols, extra=None):
    rows = {k: [] for k in ("mol_idx", "ik14", "formula_key", "formula_str", "polarity", "adduct", "precursor_mz", "ce_ev",
                            "is_stepped_ce", "is_e180", "is_real_timstof_non_e180", "source_kind", "mz", "inten", "num_peaks")}
    for m in mol_ids:
        for j, add in enumerate(adducts_per_mol(m)):
            n = int(rng.integers(5, 14))
            mz = np.sort(rng.uniform(40.0, 300.0, n)).astype(np.float32)
            rows["mol_idx"].append(int(m)); rows["ik14"].append(f"IK{m:012d}"); rows["formula_key"].append(0)
            rows["formula_str"].append(formulas[m]); rows["polarity"].append("+" if add.endswith("+") else "-")
            rows["adduct"].append(add); rows["precursor_mz"].append(float(mz[-1] + 1.0)); rows["ce_ev"].append(float(10 + 10 * j))
            rows["is_stepped_ce"].append(bool(j % 2)); rows["is_e180"].append(bool(m in e180_mols))
            rows["is_real_timstof_non_e180"].append(False); rows["source_kind"].append("test")
            rows["mz"].append(mz.tolist()); rows["inten"].append(rng.uniform(0.05, 1.0, n).astype(np.float32).tolist())
            rows["num_peaks"].append(n)
    return rows


def _list_schema():
    return pa.schema([("mol_idx", pa.int32()), ("ik14", pa.string()), ("formula_key", pa.uint64()), ("formula_str", pa.string()),
                      ("polarity", pa.string()), ("adduct", pa.string()), ("precursor_mz", pa.float32()), ("ce_ev", pa.float32()),
                      ("is_stepped_ce", pa.bool_()), ("is_e180", pa.bool_()), ("is_real_timstof_non_e180", pa.bool_()),
                      ("source_kind", pa.string()), ("mz", pa.list_(pa.float32())), ("inten", pa.list_(pa.float32())),
                      ("num_peaks", pa.int16())])


def write_pack(root: Path, *, t25_styled: bool = True, t25_bad_ik: bool = False) -> dict[str, Path]:
    rng = np.random.default_rng(7)
    n = len(SMILES)
    forms = [_formula(s) for s in SMILES]
    pack, t25 = root / "w13", root / "t25"
    pack.mkdir(parents=True, exist_ok=True)
    t25.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"mol_idx": pa.array(np.arange(n), pa.int32()), "ik14": [f"IK{m:012d}" for m in range(n)],
                             "smiles": SMILES, "formula_str": forms}), pack / "molecules.parquet")
    real_adds = lambda m: ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+H]+", "[M-H]-"][: 1 + (m % 5)]  # noqa: E731
    pq.write_table(pa.Table.from_pydict(_spec_rows(rng, range(n), forms, real_adds, set(range(0, n, 2))), schema=_list_schema()),
                   pack / "real_spectra.parquet")
    pq.write_table(pa.Table.from_pydict(_spec_rows(rng, range(n), forms, lambda m: ["[M+H]+", "[M-H]-"], set()), schema=_list_schema()),
                   pack / "sim_spectra.parquet")
    np.save(pack / "morgan4096_packed.npy", rng.integers(0, 256, (n, 512), dtype=np.uint8))
    np.save(pack / "maccs166_packed.npy", rng.integers(0, 256, (n, 21), dtype=np.uint8))
    np.save(pack / "morgan1024_r3_packed.npy", rng.integers(0, 256, (n, 128), dtype=np.uint8))
    # hard negatives: same-formula isomers when present, otherwise 3 arbitrary others (test-only); mol 0 gets 2 (+ excluded 2)
    indptr, mids = [0], []
    for m in range(n):
        same = [o for o in range(n) if o != m and forms[o] == forms[m]]
        nb = (same + [o for o in range(n) if o != m and o not in same])[: 10 if m != 0 else 3]
        if m == 0:
            nb = [1, 2, 3]  # 2 is excluded -> slate of 2 < K=4 (small-slate fallback)
        mids += nb
        indptr.append(len(mids))
    np.savez(pack / "formula_hard_negatives_tanimoto_v2_csr.npz", query_mol_indices=np.arange(n, dtype=np.int32),
             indptr=np.asarray(indptr, np.int64), mol_indices=np.asarray(mids, np.int32),
             tanimoto_q8=rng.integers(115, 243, len(mids)).astype(np.uint8))
    np.save(pack / "simulable_mask.npy", np.ones(n, dtype=np.bool_))
    t25_mols = list(range(0, n, 3))
    tbl = pa.Table.from_pydict(_spec_rows(rng, t25_mols, forms, lambda m: ["[M+Na]+", "[M+K]+", "[M-H2O+H]+"], set()), schema=_list_schema())
    if t25_styled:
        tbl = tbl.replace_schema_metadata({"already_styled": "true", "pg02_adduct_dropout_json": json.dumps(
            {"[M+K]+": 0.54, "[M+Na]+": 0.46, "[M-H2O+H]+": 0.2})})
    pq.write_table(tbl, t25 / MVD.T25_SPECTRA_FILE)
    pq.write_table(pa.table({"mol_idx": pa.array(t25_mols, pa.int32()),
                             "ik14": [("XXXXXXXXXXXXXX" if (t25_bad_ik and m == 3) else f"IK{m:012d}") for m in t25_mols]}),
                   t25 / MVD.T25_MOLECULES_FILE)
    ex = root / "excluded.json"
    ex.write_text(json.dumps({"schema_version": "w13_ma0b_excluded_mol_idx/v1", "source_sha256": MVD.MA0B_ALLOWLIST_SHA256,
                              "n_excluded": len(EXCLUDED), "mol_idx": EXCLUDED, "mol_idx_sha256": MVD.excluded_list_sha256(EXCLUDED)}))
    return {"pack": pack, "t25": t25, "excluded": ex, "mask": pack / "simulable_mask.npy"}


@pytest.fixture(scope="module")
def pack_paths(tmp_path_factory) -> dict[str, Path]:
    return write_pack(tmp_path_factory.mktemp("mv_pack"))


def _load(paths, **kw):
    args = dict(t25_dir=paths["t25"], exclusion_file=paths["excluded"], simulable_mask_path=paths["mask"],
                tok_cfg=TokenizerConfig(max_peaks=16), g=4, batches_per_epoch=7, seed=11, val_size=2, max_templates=20,
                expected_n_excluded=len(EXCLUDED))
    args.update(kw)
    return MVD.load_multiview_pack(paths["pack"], **args)


def _batch(pack, b=0):
    ds = MVD.MultiViewBatchDataset(pack.sampler, total_micro_batches=100, **pack.dataset_kwargs)
    return ds[b]


def _mv_batch_with_unknowns(pack) -> dict:
    """A real collated micro-batch with >=2 views per molecule and the unknown adduct / energy rows present."""
    for b in range(50):
        bt = _batch(pack, b)
        if bool((bt["n_views"] >= 2).sum() >= 2):
            break
    sb = bt["spec_batch"]
    sb["adduct_id"][0] = UNKNOWN_ADDUCT_ID
    sb["energy_vec"][1] = 0.0
    sb["energy_vec"][1, ENERGY_UNKNOWN_IDX] = 1.0
    return bt


# --------------------------------------------------------------------------------------------- 1. invariance & parity
@pytest.mark.parametrize("which", ["tiny_random", "shipped_v2"])
def test_default_off_bit_exact_invariance_vs_main_model(which, tmp_path) -> None:
    legacy = _legacy_module("_legacy_w13c1_model", "pipeline/subformula_ranker/model.py")
    if which == "shipped_v2":
        if not V2_CKPT.is_file():
            pytest.skip("shipped v2 checkpoint not installed")
        ckpt = V2_CKPT
    else:
        torch.manual_seed(3)
        lm = legacy.SubformulaRankerModel(cfg=legacy.SubformulaRankerConfig(**TINY_CFG), graphormer_args=TINY_G,
                                          tokenizer_cfg=TokenizerConfig(max_peaks=16))
        ckpt = lm.save(tmp_path / "legacy.pt")
    new, _ = SubformulaRankerModel.load(ckpt)
    old, _ = legacy.SubformulaRankerModel.load(ckpt)
    assert not new.cfg.use_sy_conditioning and not new.cfg.use_view_quality_pooler and not new.cfg.graphormer_grad_checkpointing
    assert new.view_quality_pooler is None and new.spec_encoder.conditioner.sy_proj is None
    assert list(new.state_dict()) == list(old.state_dict())
    new.eval(); old.eval()
    b = collate_w13c1_batch(make_synthetic_smoke_samples(6, tok_cfg=new.tokenizer_cfg))
    with torch.no_grad():
        a, c = new.encode_spectra(b["spec_batch"]), old.encode_spectra(b["spec_batch"])
        ma, mc = new.encode_molecules(b["cand_graphs"]), old.encode_molecules(b["cand_graphs"])
    # MA-1A-Joint adds at most two outputs (the fusion inputs; empty diff once merged onto main); every legacy output stays bit-exact
    assert set(a) - set(c) <= {"cond_vec", "peak_out"} and set(c) <= set(a)
    for k in c:
        max_abs_diff = float((a[k].float() - c[k].float()).abs().max())
        assert max_abs_diff == 0.0, k
    for k in mc:
        assert float((ma[k].float() - mc[k].float()).abs().max()) == 0.0, k
    new.train(); old.train()
    torch.manual_seed(5)
    la = new.forward_loss(b["spec_batch"], None, b["fp_targets"], cand_graph_batch=b["cand_graphs"], pos_cand_idx=b["pos_cand_idx"],
                          hn_cand_idx=b["hn_cand_idx"], hn_valid=b["hn_valid"])
    torch.manual_seed(5)
    lb = old.forward_loss(b["spec_batch"], None, b["fp_targets"], cand_graph_batch=b["cand_graphs"], pos_cand_idx=b["pos_cand_idx"],
                          hn_cand_idx=b["hn_cand_idx"], hn_valid=b["hn_valid"])
    assert float((la["loss"] - lb["loss"]).detach().abs()) == 0.0
    rec = new.build_health_record(new.snapshot_init_weights())
    assert "expected_modules" not in rec and "tau_fp" not in rec["scalars"]


def test_scorer_default_off_parity_vs_main_scorer(tmp_path) -> None:
    legacy_scorer = _legacy_module("_legacy_w13c1_scorer", "pipeline/subformula_ranker/scorer.py")
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    ckpt = _tiny_v2_ckpt(tmp_path / "tiny.pt")
    smis = SMILES[:6]
    mol_short = np.array([0, 0, 0, 1, 1, 1])
    rng = np.random.default_rng(0)
    spectra = {mi: [{"mzs": np.sort(rng.uniform(50, 200, 8)), "intensities": rng.uniform(0.1, 1, 8), "precursor_mz": 181.05,
                     "adduct": a, "collision_energy_ev": 20.0} for a in ("[M+H]+", "[M-H]-")] for mi in (0, 1)}
    outs = []
    for cls in (SubformulaRankerScorer, legacy_scorer.SubformulaRankerScorer):
        extra = {"bit_exact": True} if cls is SubformulaRankerScorer else {}
        sc = cls(ckpt, device="cpu", use_amp=False, **extra)
        outs.append(sc.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=spectra, n_mol=2,
                                       mol_formulas={0: _formula(smis[0]), 1: _formula(smis[3])}))
    for k in outs[1]:
        assert np.array_equal(outs[0][k], outs[1][k], equal_nan=True), k


def test_scorer_multiview_pooling_parity_with_training_pooler(tmp_path) -> None:
    """Live scorer view weights == the training `pool_weights` for one molecule (offline vs live parity)."""
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    m = _tiny_model(use_sy_conditioning=True, use_view_quality_pooler=True)
    with torch.no_grad():
        for p in m.view_quality_pooler.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    ckpt = m.save(tmp_path / "mv.pt")
    sc = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)
    rng = np.random.default_rng(1)
    recs = [{"mzs": np.sort(rng.uniform(50, 170, 8)), "intensities": rng.uniform(0.1, 1, 8), "precursor_mz": 181.05,
             "adduct": a, "collision_energy_ev": ce} for a, ce in (("[M+H]+", 20.0), ("[M-H]-", 40.0), ("[M+Na]+", None))]
    enc = sc._encode_spec_pairs({0: recs}, [(0, _formula(SMILES[0]))])[(0, _formula(SMILES[0]))]
    from pipeline.subformula_ranker.data import encode_adduct_id, encode_energy_vec, encode_polarity_id
    from pipeline.subformula_ranker.scorer import parse_collision_energy
    from pipeline.subformula_ranker.tokenizer import tokenize_spectrum

    toks = [tokenize_spectrum(r["mzs"], r["intensities"], r["precursor_mz"], _formula(SMILES[0]), r["adduct"], cfg=sc.tok_cfg)
            for r in recs]
    sb = {k: torch.from_numpy(np.stack([t[k] for t in toks])) for k in MVD.SPEC_KEYS}

    sb["precursor_mz"] = torch.full((3,), 181.05)
    sb["adduct_id"] = torch.tensor([encode_adduct_id(r["adduct"]) for r in recs])
    sb["polarity_id"] = torch.tensor([encode_polarity_id(r["adduct"]) for r in recs])
    sb["energy_vec"] = torch.from_numpy(np.stack([encode_energy_vec(parse_collision_energy(r["collision_energy_ev"])[0]) for r in recs]))
    sb["is_stepped_ce"] = torch.tensor([parse_collision_energy(r["collision_energy_ev"])[1] for r in recs])
    with torch.no_grad():
        e = sc.model.encode_spectra(sb)
        w_fp, w_h2 = sc.model.view_quality_pooler.pool_weights(e["view_gate_logits"], torch.tensor([[0, 1, 2]]), torch.ones(1, 3, dtype=torch.bool))
    max_diff = float((w_fp[0] - enc["view_w_fp"]).abs().max()), float((w_h2[0] - enc["view_w_h2"]).abs().max())
    assert max(max_diff) < 1e-6
    assert abs(float(enc["view_w_fp"].sum()) - 1.0) < 1e-6
    np.testing.assert_allclose(enc["mean_fp_logits"], (w_fp[0][:, None] * e["fp_logits"]).sum(0).numpy(), rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------------------------- 2. warm start & health
def test_warm_start_allowlist_snapshot_and_health(tmp_path, pack_paths) -> None:
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    model, info = TMV.build_model_from_warm_start(ckpt, sy=True, pooler=True, grad_ckpt=True)
    assert info["n_new"] > 0 and all(k.startswith(NEW_MODULE_PREFIXES) for k in info["new_keys"])
    src = torch.load(ckpt, weights_only=True)["state_dict"]
    for k, v in src.items():
        assert torch.equal(model.state_dict()[k], v), k
    snap = model.snapshot_init_weights()
    assert {"sy_conditioner", "view_quality_pooler"} <= set(snap)
    for k, v in snap["mol_graphormer"].items():
        assert torch.equal(v, src[f"mol_encoder.graphormer.{k}"].float())

    # rejections: extra key, shape mismatch, missing non-allowlisted key
    for mutate in ("extra", "shape", "missing"):
        bad = torch.load(ckpt, weights_only=True)
        sd = bad["state_dict"]
        if mutate == "extra":
            sd["spec_encoder.bogus.weight"] = torch.zeros(3)
        elif mutate == "shape":
            sd["fp_head.out_proj.bias"] = torch.zeros(7)
        else:
            sd.pop("spec_encoder.final_norm.weight")
        torch.save(bad, tmp_path / f"bad_{mutate}.pt")
        with pytest.raises(ValueError):
            TMV.build_model_from_warm_start(tmp_path / f"bad_{mutate}.pt", sy=True, pooler=True, grad_ckpt=False)

    pack = _load(pack_paths)
    bt = _mv_batch_with_unknowns(pack)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    bank, cbank = MolIdMemoryBank(256), ClsMemoryBank(256)
    for _ in range(6):
        out = multiview_loss(model, bt, bank=bank, cls_bank=cbank)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        bank.push(out["pos_atoms"], out["pos_mask"], out["pos_glob"], bt["mol_indices"])
        cbank.push(out["cls_views"], out["view_mol_ids"])
    rec = model.build_health_record(snap)
    assert rec["scalars"]["tau_fp"]["min"] == TAU_MIN and rec["scalars"]["tau_h2"]["max"] == TAU_MAX
    assert set(rec["expected_modules"]) == set(rec["rel_l2"]) and {"tau_fp", "tau_h2"} <= set(rec["expected_scalars"])
    assert model_health.check_record(rec) == [], model_health.check_record(rec)
    # the gate catches a widened clamp and a dropped module
    bad_rec = json.loads(json.dumps(rec))
    bad_rec["scalars"]["tau_fp"]["max"] = 50.0
    bad_rec["rel_l2"].pop("view_quality_pooler")
    fails = model_health.check_record(bad_rec)
    assert any("declared" in f for f in fails) and any("expected module" in f for f in fails)


# --------------------------------------------------------------------------------------------- 3. gradient flow
def test_unknown_conditioning_sy_and_pooler_gradient_flow(pack_paths) -> None:
    model = _tiny_model(use_sy_conditioning=True, use_view_quality_pooler=True)
    model.train()
    bt = _mv_batch_with_unknowns(_load(pack_paths))
    sy = compute_sy_features(bt["spec_batch"])
    assert sy.dtype == torch.float32 and sy.shape[1] == 5 and bool(((sy[:, :2] >= 0) & (sy[:, :2] <= 1)).all())
    assert float(sy[1, 4]) == 1.0 and float(sy[1, 3]) == 0.0  # unknown energy -> ce_unknown flag
    out = multiview_loss(model, bt)
    out["loss"].backward()
    cond = model.spec_encoder.conditioner
    assert float(cond.adduct_emb.weight.grad[UNKNOWN_ADDUCT_ID].abs().sum()) > 0  # adduct_unk
    assert float(cond.energy_emb.weight.grad[ENERGY_UNKNOWN_IDX].abs().sum()) > 0  # energy_unk
    for name, p in cond.sy_proj.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, f"sy_proj.{name}"
    for name, p in model.view_quality_pooler.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, f"view_quality_pooler.{name}"
    assert float(model.view_quality_pooler.raw_tau_fp.grad.abs()) > 0 and float(model.view_quality_pooler.raw_tau_h2.grad.abs()) > 0
    # V == 1 groups get exactly 1.0; padded views exactly 0
    one = (bt["n_views"] == 1)
    if bool(one.any()):
        assert torch.all(out["w_fp"][one, 0] == 1.0) and torch.all(out["w_h2"][one, 0] == 1.0)
    assert torch.all(out["w_fp"][~bt["view_mask"]] == 0.0)
    assert torch.allclose(out["w_h2"].sum(1), torch.ones(out["w_h2"].shape[0]))


def test_pooler_starts_near_uniform() -> None:
    m = _tiny_model(use_view_quality_pooler=True)
    with torch.no_grad():
        logits = m.view_quality_pooler.view_logits(torch.randn(6, 32), torch.randn(6, 32), torch.randn(6, 32), torch.rand(6, 5))
        w_fp, w_h2 = m.view_quality_pooler.pool_weights(logits, torch.tensor([[0, 1, 2], [3, 4, -1], [5, -1, -1]]),
                                                        torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=torch.bool))
    assert float((w_fp[0] - 1 / 3).abs().max()) < 0.02 and float((w_h2[1, :2] - 0.5).abs().max()) < 0.02
    assert float(w_fp[2, 0]) == 1.0 and float(w_fp[2, 1:].abs().sum()) == 0.0
    assert abs(float(m.view_quality_pooler.tau_fp.detach()) - 1.0) < 1e-6


# --------------------------------------------------------------------------------------------- 4. Graphormer checkpointing
def test_graphormer_checkpointing_gradient_parity_and_memory() -> None:
    torch.manual_seed(0)
    gz = dict(TINY_G, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0)
    a = SubformulaRankerModel(cfg=SubformulaRankerConfig(**TINY_CFG), graphormer_args=gz)
    b = SubformulaRankerModel(cfg=SubformulaRankerConfig(**TINY_CFG, graphormer_grad_checkpointing=True), graphormer_args=gz)
    b.load_state_dict(a.state_dict(), strict=True)
    assert all(isinstance(l, CheckpointedGraphormerLayer) for l in b.mol_encoder.graphormer.layers)
    assert not any(isinstance(l, CheckpointedGraphormerLayer) for l in a.mol_encoder.graphormer.layers)
    assert list(a.state_dict()) == list(b.state_dict())
    assert isinstance(copy.deepcopy(b).mol_encoder.graphormer.layers[0], CheckpointedGraphormerLayer)
    g = collate_w13c1_batch(make_synthetic_smoke_samples(8))["cand_graphs"]
    saved = {}
    for name, m in (("plain", a), ("ckpt", b)):
        m.train()
        nbytes = [0]

        def pack(t, nb=nbytes):
            nb[0] += t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = m.encode_molecules(g)
        (out["atom_tokens"].sum() + out["global_vec"].pow(2).sum()).backward()
        saved[name] = nbytes[0]
    max_abs_diff = max(float((pa_.grad - pb.grad).abs().max()) for pa_, pb in zip(a.mol_encoder.graphormer.parameters(),
                                                                                b.mol_encoder.graphormer.parameters()))
    assert max_abs_diff < 1e-5
    assert saved["ckpt"] < saved["plain"]
    with torch.no_grad():  # eval / inference path is the plain layer
        b.eval(); a.eval()
        assert float((a.encode_molecules(g)["atom_tokens"] - b.encode_molecules(g)["atom_tokens"]).abs().max()) == 0.0


# --------------------------------------------------------------------------------------------- 5. data contracts
def test_real_exclusion_file_matches_ma0b_manifest() -> None:
    ids = MVD.load_excluded_mol_idx()
    data = json.loads(MVD.EXCLUSION_FILE.read_text())
    assert ids.size == 1311 and data["exclusion_counts"] == {"banned_identity_group": 11, "duplicate_identity_group": 1300}
    assert data["source_sha256"] == "e3ec47428495a5066721551370d5c78a02cd09ff1b342b48270a9a4a5e50e7b2"
    assert {115453, 414509, 560606, 1344470} <= set(data["banned_group_mol_idx"]) <= set(ids.tolist())
    tampered = dict(data, mol_idx=data["mol_idx"][:-1] + [data["mol_idx"][-1] + 1])
    p = Path(str(MVD.EXCLUSION_FILE) + ".bad.json")
    try:
        p.write_text(json.dumps(tampered))
        with pytest.raises(ValueError):
            MVD.load_excluded_mol_idx(p)
    finally:
        p.unlink(missing_ok=True)


def test_exclusion_mask_never_enters_any_batch_and_small_slate(pack_paths) -> None:
    pack = _load(pack_paths, k_initial=4, k_final=4)
    s = pack.sampler
    assert not s.valid_mol_mask[EXCLUDED].any()
    for b in range(40):
        for grp in s.plan(b):
            assert grp["mol_idx"] not in EXCLUDED and not set(grp["negatives"]) & set(EXCLUDED)
    ds = MVD.MultiViewBatchDataset(s, total_micro_batches=40, **pack.dataset_kwargs)
    seen_small = False
    for b in range(12):
        bt = ds[b]
        assert not set(bt["cand_mol_indices"].tolist()) & set(EXCLUDED)
        assert len(set(bt["mol_indices"].tolist())) == bt["mol_indices"].numel()
        if 0 in bt["mol_indices"].tolist():
            gi = bt["mol_indices"].tolist().index(0)
            assert int(bt["hn_valid"][gi].sum()) == 2 and bool(bt["small_slate"][gi])  # slate [1, 3]: excluded 2 dropped
            assert set(bt["hn_cand_idx"][gi][~bt["hn_valid"][gi]].tolist()) == {-1}
            seen_small = True
    neg0 = MVD.sample_negatives_with_fallback(s.hard_negs, 0, 4, np.random.default_rng(0), s.valid_mol_mask)
    assert sorted(neg0) == [1, 3]
    with pytest.raises(RuntimeError):
        MVD.assert_batch_allowed({"mol_indices": torch.tensor([1]), "cand_mol_indices": torch.tensor([1, 7])}, frozenset(EXCLUDED))


def test_t25_sodium_only_already_styled_and_sidecar_join(pack_paths, tmp_path) -> None:
    pack = _load(pack_paths)
    t25 = pack.sampler.store_list[pack.sampler.store_id["t25"]]
    assert set(t25.adduct.tolist()) == {"[M+Na]+"} and t25.already_styled and t25.is_simulated
    assert not np.isin(t25.mol_idx, EXCLUDED).any()
    assert pack.stats["t25_k_and_dehydrated_rows_loaded"] == 0
    # styled rows never get PG-01 re-styling: materialize a T25-only group and compare raw vs tokenized m/z
    s = pack.sampler
    tid = s.store_id["t25"]
    mid = int(t25.mol_idx[0])
    row = int(s.row_index["t25"].rows(mid)[0])
    grp = [{"mol_idx": mid, "source": 3, "views": [(tid, row)], "negatives": [], "v_drawn": 1, "k": 0}]
    kw = pack.dataset_kwargs
    bt = MVD.materialize_groups(grp, s.store_list, np.random.default_rng(0), smiles=kw["smiles"], formulas=kw["formulas"],
                                fp_source=kw["fp_source"], tok_cfg=kw["tok_cfg"], template_bank=kw["template_bank"],
                                aug_cfg=kw["aug_cfg"], graph_cache=MVD.CompactGraphCache(100), sim_dropout=0.0)
    mz_raw = np.sort(t25.peaks(row)[0])[-16:]
    got = bt["spec_batch"]["peak_mz"][0][bt["spec_batch"]["peak_mask"][0]].numpy()
    assert np.allclose(np.sort(got), np.sort(mz_raw)) and bool(bt["view_styled"][0])
    bad = write_pack(tmp_path / "unstyled", t25_styled=False)
    with pytest.raises(ValueError, match="already_styled"):
        _load(bad)
    bad_ik = write_pack(tmp_path / "badik", t25_bad_ik=True)
    with pytest.raises(ValueError, match="IK14"):
        _load(bad_ik)


def test_multiview_batches_views_masks_and_real_only(pack_paths) -> None:
    pack = _load(pack_paths)
    ds = MVD.MultiViewBatchDataset(pack.sampler, total_micro_batches=30, **pack.dataset_kwargs)
    for b in range(10):
        bt = ds[b]
        vi, vm = bt["view_index"], bt["view_mask"]
        assert torch.equal(vm, vi >= 0)
        assert torch.equal(vm.sum(1), bt["n_views"]) and bool((bt["n_views"] <= bt["v_drawn"]).all())
        flat = vi[vm]
        assert torch.equal(flat.sort().values, torch.arange(bt["spec_batch"]["peak_mz"].shape[0]))
        for gi in range(vi.shape[0]):
            assert bool((bt["view_group"][vi[gi][vm[gi]]] == gi).all())
        plan = pack.sampler.plan(b)
        for g in plan:
            assert len(set(g["views"])) == len(g["views"])  # never duplicated
    draws = [g["v_drawn"] for b in range(300) for g in pack.sampler.plan(b)]
    freq = np.bincount(draws, minlength=5)[1:] / len(draws)
    assert np.allclose(freq, MVD.V_PROBS, atol=0.04) and abs(float(np.mean(draws)) - 2.40) < 0.08
    ro = _load(pack_paths, mix=MVD.MultiViewMixConfig(real_only=True))
    assert set(ro.sampler.store_id) == {"real"} and ro.stats["n_sim_rows"] == 0
    for b in range(5):
        assert all(g["source"] in (0, 1) for g in ro.sampler.plan(b))


def test_sampler_state_dict_exact_resume_and_bank_size(pack_paths) -> None:
    pack = _load(pack_paths)
    s = pack.sampler
    s.advance(9)
    sd = s.state_dict()
    assert sd["epoch"] == 1 and sd["cursor"] == 2
    ref = [s.plan(s.global_index() + i) for i in range(5)]
    s2 = _load(pack_paths).sampler
    s2.load_state_dict(sd)
    assert s2.global_index() == 9 and [s2.plan(s2.global_index() + i) for i in range(5)] == ref
    with pytest.raises(ValueError):
        s2.load_state_dict(dict(sd, seed=1))
    d1 = MVD.MultiViewBatchDataset(s, total_micro_batches=20, **pack.dataset_kwargs)[9]
    d2 = MVD.MultiViewBatchDataset(s2, total_micro_batches=20, **pack.dataset_kwargs)[9]
    for k in MVD.SPEC_KEYS:
        assert torch.equal(d1["spec_batch"][k], d2["spec_batch"][k])
    assert TMV.build_argparser().parse_args(["--out-dir", "x"]).memory_bank_size == 256
    bank = MolIdMemoryBank(256)
    for i in range(40):
        bank.push(torch.zeros(16, 3, 4), torch.ones(16, 3, dtype=torch.bool), torch.zeros(16, 4), torch.arange(16) + 16 * i)
    assert len(bank) >= 256 and len(bank) - 16 < 256 and bank.get()[3].shape[0] == len(bank)


# --------------------------------------------------------------------------------------------- 6. trainer resume & CU abort
def _train_args(paths, out, ckpt, *extra) -> list[str]:
    return ["--pack-dir", str(paths["pack"]), "--t25-pack-dir", str(paths["t25"]), "--exclusion-file", str(paths["excluded"]),
            "--expected-n-excluded", str(len(EXCLUDED)), "--simulable-mask", str(paths["mask"]), "--warm-start-ckpt", str(ckpt),
            "--out-dir", str(out), "--g", "4", "--grad-accum", "2", "--batches-per-epoch", "5", "--total-steps", "4",
            "--k-ramp-step", "2", "--num-workers", "0", "--val-size", "0", "--device", "cpu", "--cu-hard-cap", "1e9",
            "--warmup-steps", "1", "--log-every", "1", "--ckpt-every", "2", "--seed", "3", *extra]


def test_trainer_500_step_style_checkpoint_exact_resume(tmp_path, pack_paths) -> None:
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    assert TMV.build_argparser().parse_args(["--out-dir", "x"]).ckpt_every == 500
    assert TMV.main(_train_args(pack_paths, tmp_path / "full", ckpt)) == 0
    assert TMV.main(_train_args(pack_paths, tmp_path / "seg", ckpt, "--stop-after-step", "2")) == TMV.EXIT_INCOMPLETE
    seg = json.loads((tmp_path / "seg" / "train_summary.json").read_text())
    assert seg["status"] == "segment_stop_incomplete" and not seg["completed"] and seg["global_step"] == 2
    assert not json.loads((tmp_path / "seg" / "last.record.json").read_text())["completed"]
    with pytest.raises(FileNotFoundError):  # a missing resume file never silently restarts from step 0
        TMV.main(_train_args(pack_paths, tmp_path / "x", ckpt, "--resume", str(tmp_path / "nope.pt")))
    rs = torch.load(tmp_path / "seg" / "resume_state.pt", weights_only=False)
    assert rs["global_step"] == 2 and rs["sampler_state"]["epoch"] * 5 + rs["sampler_state"]["cursor"] == 4
    assert {"python", "numpy", "torch"} <= set(rs["rng_state"]) and rs["timing_log"] and rs["scheduler_state_dict"]
    assert TMV.main(_train_args(pack_paths, tmp_path / "seg", ckpt, "--resume", str(tmp_path / "seg" / "resume_state.pt"))) == 0
    a = torch.load(tmp_path / "full" / "last.pt", weights_only=True)["state_dict"]
    b = torch.load(tmp_path / "seg" / "last.pt", weights_only=True)["state_dict"]
    max_abs_diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    assert max_abs_diff == 0.0
    oa = torch.load(tmp_path / "full" / "resume_state.pt", weights_only=False)["optimizer_state_dict"]["state"]
    ob = torch.load(tmp_path / "seg" / "resume_state.pt", weights_only=False)["optimizer_state_dict"]["state"]
    assert all(torch.equal(oa[i]["exp_avg"], ob[i]["exp_avg"]) for i in oa)
    rec = json.loads((tmp_path / "full" / "last.record.json").read_text())
    assert rec["completed"] and rec["global_step"] == rec["total_steps"] == 4
    assert json.loads((tmp_path / "full" / "train_summary.json").read_text())["status"] == "completed"
    assert TMV.build_argparser().parse_args(["--out-dir", "x"]).ema_decay == 0.995
    assert {"view_quality_pooler", "sy_conditioner", "mol_graphormer"} <= set(rec["rel_l2"])
    assert rec["warm_start"]["n_new"] > 0 and rec["memory_bank_size"] == 256 and rec["casmi_files_read"] == 0


def test_cu_guard_projection_unit() -> None:
    lines = [f"step {s}/2400 elapsed={s * 6.0:.3f}s" for s in range(0, 101)]
    chk = TMV.cu_guard_check(step=100, timing_lines=lines, total_steps=2400, k_ramp_step=1200, phase="k4", startup_s=300,
                             prior_billed_s=0, elapsed_train_s=600, cu_hard_cap=12.0, min_delta_steps=100)
    # 6 s/step: 1100*6 + 1200*6*1.35 + 600 + 300 = 17,220 s -> 2 segments + 720 s setup -> 13.6 CU > 12
    assert chk["sec_per_step"] == 6.0 and chk["n_segments"] == 2 and chk["abort"] and chk["projected_billed_cu"] > 12.0
    fast = [f"step {s}/2400 elapsed={s * 3.0:.3f}s" for s in range(0, 101)]
    ok = TMV.cu_guard_check(step=100, timing_lines=fast, total_steps=2400, k_ramp_step=1200, phase="k4", startup_s=300,
                            prior_billed_s=0, elapsed_train_s=300, cu_hard_cap=12.0, min_delta_steps=100)
    assert not ok["abort"] and ok["projected_billed_cu"] < 12.0 and ok["reason"] == "ok"
    # 5 s/step: 14,500 s still to run in this segment > 14,040 s wall, although 11.5 CU < 12 -> abort now, not after the money
    mid = [f"step {s}/2400 elapsed={s * 5.0:.3f}s" for s in range(0, 101)]
    chk = TMV.cu_guard_check(step=100, timing_lines=mid, total_steps=2400, k_ramp_step=1200, phase="k4", startup_s=300,
                             prior_billed_s=0, elapsed_train_s=500, cu_hard_cap=12.0, min_delta_steps=100)
    assert chk["abort"] and chk["reason"] == "cannot_finish_in_segment" and chk["projected_billed_cu"] < 12.0


def test_k8_guard_fires_after_resume_inside_ramp_window(tmp_path, pack_paths) -> None:
    """A segment that resumes between K_ramp and K_ramp + offset still gets its K=8 check (timed in that segment)."""
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    out = tmp_path / "seg"
    base = ["--total-steps", "6", "--k-ramp-step", "2", "--cu-ramp-check-offset", "2", "--cu-check-step", "999", "--ckpt-every", "0"]
    assert TMV.main(_train_args(pack_paths, out, ckpt, *base, "--stop-after-step", "3")) == TMV.EXIT_INCOMPLETE
    assert json.loads((out / "train_summary.json").read_text())["cu_checks"] == []
    assert TMV.main(_train_args(pack_paths, out, ckpt, *base, "--cu-hard-cap", "1e-9", "--resume", str(out / "resume_state.pt"))) == TMV.EXIT_CU_ABORT
    abort = json.loads((out / "cu_abort.json").read_text())
    assert abort["step"] == 5 and abort["phase"] == "k8" and abort["projection"] is not None
    assert {"rel_l2_raw", "rel_l2_ema"} <= set(abort) and "view_quality_pooler" in abort["rel_l2_ema"]


@pytest.mark.parametrize("where", ["k4_step", "k_ramp_plus_offset"])
def test_trainer_cu_auto_abort_saves_checkpoint(tmp_path, pack_paths, where) -> None:
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    out = tmp_path / where
    extra = ["--cu-hard-cap", "1e-9", "--total-steps", "6", "--ckpt-every", "0"]
    extra += ["--cu-check-step", "2"] if where == "k4_step" else ["--cu-check-step", "999", "--k-ramp-step", "2", "--cu-ramp-check-offset", "1"]
    assert TMV.main(_train_args(pack_paths, out, ckpt, *extra)) == TMV.EXIT_CU_ABORT
    abort = json.loads((out / "cu_abort.json").read_text())
    assert abort["abort"] and abort["step"] == (2 if where == "k4_step" else 3)
    assert abort["phase"] == ("k4" if where == "k4_step" else "k8") and abort["setup_s_per_segment"] == 360.0
    assert torch.load(out / "resume_state.pt", weights_only=False)["global_step"] == abort["step"]
    assert (out / "last.pt").is_file() and json.loads((out / "train_summary.json").read_text())["status"] == "cu_abort"


# --------------------------------------------------------------------------------------------- 7. launcher
def _launcher():
    p = ROOT / "pipeline" / "results" / "w15_ma1a_lite" / "launch_ma1a_probe_and_lite.py"
    spec = importlib.util.spec_from_file_location("_w15_launcher", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_w15_launcher"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("mode", ["probe", "lite"])
def test_launcher_dry_run_l4_only_sync_and_session(tmp_path, mode) -> None:
    L = _launcher()
    files = {n: tmp_path / n for n in ("warm.pt", "mask.npy", "banned.txt")}
    for f in files.values():
        f.write_bytes(b"x")
    packs = {}
    for name in ("w13", "t25"):
        d = tmp_path / name
        d.mkdir()
        (d / "INSTALLED.json").write_text(json.dumps({"files": [{"path": "/x/a.parquet", "sha256": "ab" * 32}]}))
        packs[name] = d
    plan = L.launch(mode, out_dir=tmp_path / "out", dry_run=True, warm_start=files["warm.pt"], simulable_mask=files["mask.npy"],
                    banned_file=files["banned.txt"], w13_dir=packs["w13"], t25_dir=packs["t25"], real_only=(mode == "lite"))
    assert plan["gpus"] == ["L4"] and plan["dry_run"] and plan["checkpoint_sync_interval_seconds"] == 1800
    assert plan["session"] == {"probe": "w15-ma1a-probe", "lite": "w15-ma1a-lite-realonly"}[mode]
    assert plan["static_pack_datasets"] == ["deanodotdotdot/mass-spec-w13-unified-timstof-pack",
                                            "deanodotdotdot/mass-spec-w14-t25-iceberg-alkali-pack"][: 1 if mode == "lite" else 2]
    cmd = plan["remote_cmd"]
    assert "--grad-checkpointing" in cmd and "--memory-bank-size 256" in cmd and "--gpu-name L4" in cmd
    if mode == "probe":
        assert "--probe" in cmd and "--cu-hard-cap 1.5" in cmd and "--total-steps 25" in cmd and "--vram-limit-gb 20" in cmd
        assert "--cu-check-step 20" in cmd and "--val-size 0" in cmd and "--max-wall-seconds 540" in cmd
        assert plan["timeout_seconds"] == 600 and plan["cumulative_cu_check"]["projected_cumulative_cu"] <= 1.5
    else:
        assert "--real-only" in cmd and "--cu-hard-cap 12.0" in cmd and "--total-steps 2400" in cmd
        assert "--val-size" not in cmd and L.expected_data_check_config("lite", True)["val_size"] == 256
        assert plan["timeout_seconds"] == 14400 and plan["cumulative_cu_check"]["projected_cumulative_cu"] <= 12.0
    assert plan["download_files"] == list(L.OUT_FILES[mode]) and "cu_abort.json" not in plan["download_files"]
    assert ("probe_report.json" in plan["download_files"]) == (mode == "probe")
    assert ("last_ema.record.json" in plan["download_files"]) == (mode == "lite")
    with pytest.raises(PermissionError):
        L.launch(mode, out_dir=tmp_path / "out2", dry_run=False, warm_start=files["warm.pt"], w13_dir=packs["w13"], t25_dir=packs["t25"])


def _launch_fixture(tmp_path):
    files = {n: tmp_path / n for n in ("warm.pt", "mask.npy", "banned.txt", "resume_state.pt")}
    for i, f in enumerate(files.values()):
        f.write_bytes(bytes([i]) * 8)
    for name in ("w13", "t25"):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "INSTALLED.json").write_text(json.dumps({"files": [{"path": f"/x/{name}.parquet", "sha256": "ab" * 32}]}))
    return files


def _pass_record(path: Path, sha: str, verdicts=None) -> Path:
    path.write_text(json.dumps({"reviewed_sha": sha, "verdicts": verdicts or {"rev-fable-ma1a-pre": "PASS",
                                                                             "rev-astra-ma1a-pre": "PASS"}}))
    return path


def _data_check(L, path: Path, files, mode="lite", real_only=False, **over) -> Path:
    rec = {"mode": mode, "real_only": real_only, "t25": not real_only, "g": 16,
           "bucket_sizes": {"real_e180": 100, "real_other": 100, "sim": 100, "t25": 100},
           "fractions": {"real_e180": 0.25, "real_other": 0.25, "sim": 0.4, "t25": 0.1},
           "probe_pool": {"pool_size": 256, "views_required": 4} if mode == "probe" else {},
           "inputs_sha256": {"simulable_mask": L.sha256_file(files["mask.npy"]), "banned_ik14_file": L.sha256_file(files["banned.txt"])},
           "config": L.expected_data_check_config(mode, real_only)}
    rec.update(over)
    path.write_text(json.dumps(rec))
    return path


def test_launcher_reviewer_pass_and_data_check_gates(tmp_path) -> None:
    L = _launcher()
    files = _launch_fixture(tmp_path)
    head = "0123456789abcdef0123456789abcdef01234567"
    ok = L.require_reviewer_pass(_pass_record(tmp_path / "p.json", head), head=head)
    assert ok["reviewed_sha"] == head
    for bad in (_pass_record(tmp_path / "b0.json", head[:10]),  # a prefix is not the full HEAD
                _pass_record(tmp_path / "b1.json", "fedcba9876"), _pass_record(tmp_path / "b2.json", head, {"rev-fable-x": "PASS"}),
                _pass_record(tmp_path / "b3.json", head, {"rev-fable-x": "PASS", "rev-astra-x": "BLOCKED"})):
        with pytest.raises(PermissionError):
            L.require_reviewer_pass(bad, head=head)
    (tmp_path / "b4.json").write_text("PASS")
    with pytest.raises(PermissionError):
        L.require_reviewer_pass(tmp_path / "b4.json", head=head)
    L.require_data_check(_data_check(L, tmp_path / "d.json", files), "lite", False, files["mask.npy"], files["banned.txt"],
                         expected_config=L.expected_data_check_config("lite", False))
    stale = {**L.expected_data_check_config("lite", False), "val_size": 0}  # the R2 record's n_val_mols = 0
    with pytest.raises(RuntimeError, match="sampler configuration"):
        L.require_data_check(_data_check(L, tmp_path / "dv.json", files, config=stale), "lite", False, files["mask.npy"],
                             files["banned.txt"], expected_config=L.expected_data_check_config("lite", False))
    L.require_data_check(_data_check(L, tmp_path / "dp.json", files, mode="probe"), "probe", False, files["mask.npy"], files["banned.txt"])
    bads = [_data_check(L, tmp_path / "e1.json", files, mode="probe"),  # other mode
            _data_check(L, tmp_path / "e2.json", files, bucket_sizes={"real_e180": 100, "real_other": 100, "sim": 3, "t25": 100}),
            _data_check(L, tmp_path / "e3.json", files, inputs_sha256={"simulable_mask": "x", "banned_ik14_file": "y"}),
            _data_check(L, tmp_path / "e4.json", files, real_only=True)]
    for b in bads:
        with pytest.raises(RuntimeError):
            L.require_data_check(b, "lite", False, files["mask.npy"], files["banned.txt"])


def test_launcher_resume_upload_and_budget_sized_segment(tmp_path) -> None:
    L = _launcher()
    files = _launch_fixture(tmp_path)
    kw = dict(warm_start=files["warm.pt"], simulable_mask=files["mask.npy"], banned_file=files["banned.txt"],
              w13_dir=tmp_path / "w13", t25_dir=tmp_path / "t25")
    out = tmp_path / "out"
    first = L.launch("lite", out_dir=out, dry_run=True, **kw)
    assert first["segment_timeout_seconds"] == 14400 and "--resume" not in first["remote_cmd"]
    assert "--max-wall-seconds 13800" in first["remote_cmd"]
    ledger = out / "w15-ma1a-lite" / "colab_cu_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"spent_cu": 6.0, "elapsed_s": 7000, "allocated_gpu": "L4"}) + "\n")
    plan = L.launch("lite", out_dir=out, dry_run=True, resume_from=files["resume_state.pt"].parent, **kw)
    t = plan["segment_timeout_seconds"]
    assert t < 14400 and plan["prior_cumulative_cu"] == 6.0
    b = plan["segment_budget"]
    assert b["startup_deadline_seconds"] >= L.MIN_STARTUP_SECONDS and b["timeout_seconds"] == t
    assert 6.0 + (t + b["startup_deadline_seconds"] + 300) * 2.73 / 3600 <= 12.0 - 0.002 + 1e-9
    assert plan["cumulative_cu_check"]["projected_cumulative_cu"] <= 12.0
    assert f"--resume {L.REMOTE['resume']}" in plan["remote_cmd"] and f"--max-wall-seconds {t - 600}" in plan["remote_cmd"]
    for spent in (8.4991, 8.4999, 7.1234567):  # colab_client rounds the worst case up to 3 decimals before its cap check
        ledger.write_text(json.dumps({"spent_cu": spent, "allocated_gpu": "L4"}) + "\n")
        p2 = L.launch("lite", out_dir=out, dry_run=True, resume_from=files["resume_state.pt"], **kw)
        assert p2["cumulative_cu_check"]["projected_cumulative_cu"] <= 12.0
        b2 = p2["segment_budget"]
        assert spent + (b2["timeout_seconds"] + b2["startup_deadline_seconds"] + 300) * 2.73 / 3600 <= 12.0
    ledger.write_text(json.dumps({"spent_cu": 11.0, "allocated_gpu": "L4"}) + "\n")
    with pytest.raises(RuntimeError, match="budget exhausted"):
        L.launch("lite", out_dir=out, dry_run=True, resume_from=files["resume_state.pt"], **kw)
    with pytest.raises(FileNotFoundError):
        L.launch("lite", out_dir=tmp_path / "o2", dry_run=True, resume_from=tmp_path / "missing.pt", **kw)


def test_launcher_post_run_completion_and_both_health_records(tmp_path) -> None:
    L = _launcher()
    d = tmp_path / "run"
    d.mkdir()
    (d / "train_summary.json").write_text(json.dumps({"status": "wall_stop_incomplete", "global_step": 1700, "total_steps": 2400,
                                                       "completed": False}))
    good = {"rel_l2": {"a": 0.05}, "scalars": {"tau_fp": {"value": 1.0, "min": 0.2, "max": 5.0}}}
    (d / "last.record.json").write_text(json.dumps(good))
    (d / "last_ema.record.json").write_text(json.dumps({"rel_l2": {"a": 0.004}}))
    post = L.post_run_checks("lite", d)
    assert not post["completed"] and post["train_status"] == "wall_stop_incomplete"
    assert post["health_last.record.json"] == [] and post["health_last_ema.record.json"]
    assert post["exit_code"] == L.EXIT_INCOMPLETE and not post["ok"]
    # completed, but the EMA record fails health -> exit 6, never 0
    (d / "train_summary.json").write_text(json.dumps({"status": "completed", "global_step": 2400, "total_steps": 2400,
                                                       "completed": True}))
    post = L.post_run_checks("lite", d)
    assert post["completed"] and not post["health_ok"] and post["exit_code"] == L.EXIT_HEALTH
    (d / "last_ema.record.json").write_text(json.dumps(good))
    assert L.post_run_checks("lite", d)["exit_code"] == 0
    assert L.post_run_checks("lite", d, since=time.time() + 60)["exit_code"] == L.EXIT_INCOMPLETE  # stale files never count
    # probe: a wall-stopped probe (even with VRAM ok) is not a success
    pr = tmp_path / "probe"
    pr.mkdir()
    (pr / "train_summary.json").write_text(json.dumps({"status": "wall_stop_incomplete", "global_step": 9, "total_steps": 25,
                                                        "completed": False}))
    (pr / "probe_report.json").write_text(json.dumps({"steps": 9, "completed": False, "vram_ok": True}))
    assert L.post_run_checks("probe", pr)["exit_code"] == L.EXIT_INCOMPLETE
    (pr / "train_summary.json").write_text(json.dumps({"status": "completed", "global_step": 25, "total_steps": 25,
                                                        "completed": True}))
    (pr / "probe_report.json").write_text(json.dumps({"steps": 25, "completed": True, "vram_ok": False}))
    assert L.post_run_checks("probe", pr)["exit_code"] == L.EXIT_PROBE_VRAM
    (pr / "probe_report.json").write_text(json.dumps({"steps": 25, "completed": True, "vram_ok": True}))
    assert L.post_run_checks("probe", pr)["exit_code"] == 0


@pytest.mark.parametrize("mode", ["probe", "lite"])
def test_launcher_reads_downloads_after_nonzero_remote_exit(tmp_path, monkeypatch, mode) -> None:
    """colab_job downloads, stops the VM, then re-raises a non-zero remote exit: the launcher still runs its checks and
    returns the mapped exit code (with the resume command for lite) instead of a traceback."""
    L = _launcher()
    files = _launch_fixture(tmp_path)
    head = "0123456789abcdef0123456789abcdef01234567"
    seen = {}

    def fake_job(**kw):
        seen.update(kw)
        out = Path(kw["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        total = L.MODES[mode]["total_steps"]
        (out / "train_summary.json").write_text(json.dumps({"status": "wall_stop_incomplete", "global_step": total // 2,
                                                             "total_steps": total, "completed": False}))
        if mode == "probe":
            (out / "probe_report.json").write_text(json.dumps({"steps": total // 2, "completed": False, "vram_ok": True}))
        raise RuntimeError("remote command exited 5")

    monkeypatch.setattr(L, "run_colab_job", fake_job)
    plan = L.launch(mode, out_dir=tmp_path / "out", dry_run=False, warm_start=files["warm.pt"], simulable_mask=files["mask.npy"],
                    banned_file=files["banned.txt"], w13_dir=tmp_path / "w13", t25_dir=tmp_path / "t25", confirm_gpu_spend=True,
                    reviewer_pass_record=_pass_record(tmp_path / "pass.json", head), head_sha=head,
                    data_check_record=_data_check(L, tmp_path / "dc.json", files, mode=mode))
    assert "exited 5" in plan["remote_error"] and plan["post_run"]["exit_code"] == L.EXIT_INCOMPLETE
    assert ("next_step" in plan) == (mode == "lite")
    # Stock Colab: private Kaggle packs fall back to a SHA-checked chunk upload; the setup installs rdkit and needs numba
    assert [sp["local_pack_dir"] for sp in seen["static_packs"]] == [str(tmp_path / "w13"), str(tmp_path / "t25")]
    assert all(sp["fallback_to_upload"] is True and sp["expected_sha256"] for sp in seen["static_packs"])
    assert "'rdkit'" in seen["remote_setup_script"] and "_HAS_NUMBA is True" in seen["remote_setup_script"]

    def fails_early(**kw):
        raise RuntimeError("allocation failed")  # nothing ran: no fresh summary -> the error propagates

    monkeypatch.setattr(L, "run_colab_job", fails_early)
    with pytest.raises(RuntimeError, match="allocation"):
        L.launch(mode, out_dir=tmp_path / "out3", dry_run=False, warm_start=files["warm.pt"], simulable_mask=files["mask.npy"],
                 banned_file=files["banned.txt"], w13_dir=tmp_path / "w13", t25_dir=tmp_path / "t25", confirm_gpu_spend=True,
                 reviewer_pass_record=tmp_path / "pass.json", head_sha=head,
                 data_check_record=tmp_path / "dc.json")


def test_launcher_always_stops_named_session_in_finally(tmp_path) -> None:
    """A failing (fake) session still triggers `colab ... stop -s w15-ma1a-lite`; nothing reaches Colab."""
    L = _launcher()
    files = {n: tmp_path / n for n in ("warm.pt", "mask.npy", "banned.txt", "pass.json")}
    for i, f in enumerate(files.values()):
        f.write_bytes(bytes([i]) * 8)
    for name in ("w13", "t25"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "INSTALLED.json").write_text(json.dumps({"files": [{"path": f"/x/{name}.parquet", "sha256": "ab" * 32}]}))
    head = "0123456789abcdef0123456789abcdef01234567"
    _pass_record(files["pass.json"], head)
    dc = _data_check(L, tmp_path / "dc.json", {"mask.npy": files["mask.npy"], "banned.txt": files["banned.txt"]})
    calls, seen_gpus = [], []

    class FakeSession:
        def __init__(self, session, meta_dir, **kw):
            seen_gpus.append(kw["gpus"])

        def __enter__(self):
            raise RuntimeError("simulated allocation failure")

        def __exit__(self, *a):
            return False

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(RuntimeError, match="simulated"):
        L.launch("lite", out_dir=tmp_path / "out", dry_run=False, warm_start=files["warm.pt"], simulable_mask=files["mask.npy"],
                 banned_file=files["banned.txt"], w13_dir=tmp_path / "w13", t25_dir=tmp_path / "t25", confirm_gpu_spend=True,
                 reviewer_pass_record=files["pass.json"], head_sha=head, data_check_record=dc, session_factory=FakeSession,
                 run_cmd=fake_run)
    assert seen_gpus == [("L4",)]
    assert any("stop" in c and "w15-ma1a-lite" in c for c in calls)


# --------------------------------------------------------------------------------------------- 8. evaluation locks
def _eval_module():
    p = ROOT / "pipeline" / "results" / "w15_ma1a_lite" / "eval_ma1a_orthogonality.py"
    spec = importlib.util.spec_from_file_location("_w15_eval", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_w15_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_eval_dev_fold_lock_paths_and_regimes() -> None:
    import pandas as pd

    E = _eval_module()
    mols = pd.DataFrame({"dataset": ["enveda_natural_products"] * 5, "molecule_id": list("abcde"),
                         "fold": ["0", "4", "external_check", "2", "3"], "is_dev04": [True, True, True, False, True],
                         "has_pos": [True, True, True, True, True], "has_neg": [True, False, False, False, False],
                         "adducts_csv": ["[M+H]+,[M-H]-", "[M+H]+,[M+Na]+", "[M+H]+", "[M+H]+", "[M+H]+"],
                         "n_spectra": [2, 2, 1, 1, 3]})
    dev = E.dev_only(mols)
    assert dev["molecule_id"].tolist() == ["a", "b", "e"] and set(dev["fold"]) <= E.DEV_FOLDS
    r = E.regime_masks(dev)
    assert r["dual_pol"].tolist() == [True, False, False] and r["multi_add"].tolist() == [False, True, False]
    assert r["multi_ce"].tolist() == [False, False, True] and not r["single"].any()
    for bad in ("/x/build/evaluation/casmi2022/q.parquet", "/x/build/casmi_reach_v2_cache", "/x/sealed_1_3.json"):
        with pytest.raises(PermissionError):
            E.assert_safe_path(bad)
    with pytest.raises(Exception):
        E.dev_only(pd.DataFrame({"dataset": ["casmi2022"], "molecule_id": ["z"], "fold": ["0"], "is_dev04": [True]}))


def test_eval_refit_weights_nonnegative_and_std_locked() -> None:
    E = _eval_module()
    rng = np.random.default_rng(0)
    n_mol, per = 40, 6
    mol = np.repeat(np.arange(n_mol), per)
    ans = np.zeros(n_mol * per, dtype=bool)
    ans[::per] = True
    sig = ans.astype(float)
    inp = {"mol": mol, "n_mol": n_mol, "answer": ans, "offset": rng.normal(0, 0.1, len(mol)),
           "spectral": rng.normal(0, 2.0, len(mol)), "ranker": sig + rng.normal(0, 1, len(mol)),
           "glacier": rng.normal(0, 1, len(mol)), "flare_v1": rng.normal(0, 1, len(mol)), "flare_v2": rng.normal(0, 1, len(mol)),
           "ma1a": 2 * sig + rng.normal(0, 1, len(mol))}
    train = np.arange(n_mol) < 30
    fit = E.fit_linear_listwise(inp, (*E.REFIT_CHANNELS_4, "ma1a"), train, np.ones(n_mol))
    assert min(fit["weights"].values()) >= 0.0 and abs(sum(fit["weights"].values()) - 1.0) < 1e-9
    assert abs(fit["std_ratio_train"] - 1.0) < 1e-9
    assert fit["weights"]["ma1a"] > fit["weights"]["glacier"]


# --------------------------------------------------------------------------------------------- 9. R2 fixes (reviews #119, #121)
def test_fp32_scoring_pooling_and_alignment_under_bf16_autocast(pack_paths) -> None:
    """Under bf16 autocast the encoders may run in bf16, but MaxSim / global scores, pooling and the losses are fp32."""
    model = _tiny_model(use_sy_conditioning=True, use_view_quality_pooler=True)
    model.train()
    bt = _mv_batch_with_unknowns(_load(pack_paths))
    seen = {}
    orig = model.scorer.score_all_pairs

    def spy(**kw):
        out = orig(**kw)
        seen["score_dtype"] = out["score"].dtype
        seen["in_dtype"] = kw["peak_tokens"].dtype
        seen["autocast"] = torch.is_autocast_enabled("cpu") if hasattr(torch, "is_autocast_enabled") else None
        return out

    model.scorer.score_all_pairs = spy
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = multiview_loss(model, bt, bank=MolIdMemoryBank(256), cls_bank=ClsMemoryBank(256))
    assert seen["score_dtype"] == torch.float32 and seen["in_dtype"] == torch.float32 and seen["autocast"] is False
    for k in ("loss", "l_mol_h2_sf", "l_cross_view_align", "l_mol_global_infonce"):
        assert out[k].dtype == torch.float32 and torch.isfinite(out[k]), k
    assert out["w_h2"].dtype == torch.float32 and out["cls_views"].dtype == torch.float32
    out["loss"].backward()
    assert model.view_quality_pooler.raw_tau_h2.grad is not None


def test_t25_sodium_uses_pack_pg02_rate_not_generic(pack_paths, tmp_path, monkeypatch) -> None:
    pack = _load(pack_paths)
    s = pack.sampler
    t25 = s.store_list[s.store_id["t25"]]
    sim = s.store_list[s.store_id["sim"]]
    assert t25.subformula_dropout == 0.46 and sim.subformula_dropout is None
    assert pack.stats["t25_na_pg02_rate_x100"] == 46
    rates = []
    real_fn = MVD.apply_sim_subformula_dropout

    def spy(tok, drop_prob, rng, inplace=True):
        rates.append(round(float(drop_prob), 4))
        return real_fn(tok, drop_prob=drop_prob, rng=rng, inplace=inplace)

    monkeypatch.setattr(MVD, "apply_sim_subformula_dropout", spy)
    mid = int(t25.mol_idx[0])
    views = [(s.store_id["t25"], int(s.row_index["t25"].rows(mid)[0])), (s.store_id["sim"], int(s.row_index["sim"].rows(mid)[0]))]
    grp = [{"mol_idx": mid, "source": 3, "views": views, "negatives": [], "v_drawn": 2, "k": 0}]
    kw = pack.dataset_kwargs
    MVD.materialize_groups(grp, s.store_list, np.random.default_rng(0), smiles=kw["smiles"], formulas=kw["formulas"],
                           fp_source=kw["fp_source"], tok_cfg=kw["tok_cfg"], template_bank=kw["template_bank"],
                           aug_cfg=kw["aug_cfg"], graph_cache=MVD.CompactGraphCache(100), sim_dropout=0.20)
    assert rates == [0.46, 0.2]
    rates.clear()
    MVD.materialize_groups(grp, s.store_list, np.random.default_rng(0), smiles=kw["smiles"], formulas=kw["formulas"],
                           fp_source=kw["fp_source"], tok_cfg=kw["tok_cfg"], template_bank=kw["template_bank"],
                           aug_cfg=kw["aug_cfg"], graph_cache=MVD.CompactGraphCache(100), sim_dropout=0.0)
    assert rates == []  # validation: no PG-02 at all
    bad = write_pack(tmp_path / "nopg02")
    tbl = pq.read_table(bad["t25"] / MVD.T25_SPECTRA_FILE)
    pq.write_table(tbl.replace_schema_metadata({"already_styled": "true"}), bad["t25"] / MVD.T25_SPECTRA_FILE)
    with pytest.raises(ValueError, match="pg02_adduct_dropout_json"):
        _load(bad)


def test_missing_hard_negatives_or_mask_fail_fast(tmp_path) -> None:
    paths = write_pack(tmp_path / "p")
    (paths["pack"] / "formula_hard_negatives_tanimoto_v2_csr.npz").unlink()
    with pytest.raises(FileNotFoundError, match="hard-negative"):
        _load(paths)
    paths2 = write_pack(tmp_path / "q")
    with pytest.raises(FileNotFoundError, match="simulable mask"):
        _load(paths2, simulable_mask_path=tmp_path / "no_mask.npy")


def test_probe_pool_heaviest_four_view_molecules_and_data_check(tmp_path, pack_paths) -> None:
    pack = _load(pack_paths, force_v=4, probe_top_n=6)
    s = pack.sampler
    st = s.probe_stats
    assert st["pool_size"] == 6 and st["views_required"] == 4 and abs(sum(st["fractions"].values()) - 1.0) < 1e-9
    forms = pack.dataset_kwargs["formulas"]
    pool = [int(m) for i in range(4) for m in s.buckets[i].tolist()]
    for i in range(4):
        for m in s.buckets[i].tolist():
            assert len(s._candidate_views(i, int(m), np.random.default_rng(0))[0]) >= 4
    full = _load(pack_paths).sampler  # same holdout, no probe restriction
    eligible = sorted({int(m) for i in range(4) for m in full.buckets[i].tolist()
                       if len(full._candidate_views(i, int(m), np.random.default_rng(0))[0]) >= 4},
                      key=lambda m: -MVD.heavy_atoms(forms[m]))
    eligible = [MVD.heavy_atoms(forms[m]) for m in eligible]
    assert min(MVD.heavy_atoms(forms[m]) for m in pool) >= sorted(eligible, reverse=True)[min(5, len(eligible) - 1)]
    for b in range(3):
        assert all(g["v_drawn"] == 4 and len(g["views"]) == 4 for g in s.plan(b))
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    args = _train_args(pack_paths, tmp_path / "dc", ckpt, "--check-data-only", "--probe", "--probe-top-n", "6")
    assert TMV.main(args) == 0
    rec = json.loads((tmp_path / "dc" / "data_check.json").read_text())
    assert rec["mode"] == "probe" and rec["probe_pool"]["pool_size"] == 6 and rec["first_batch"]["max_views"] == 4
    assert sum(rec["bucket_sizes"].values()) >= 6 and rec["inputs_sha256"]["simulable_mask"]
    assert not (tmp_path / "dc" / "last.pt").exists()


def test_eval_read_guard_requires_dev_predicates(tmp_path) -> None:
    import pandas as pd

    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard

    mols = tmp_path / "cube" / "molecules.parquet"
    mols.parent.mkdir()
    pq.write_table(pa.table({"molecule_id": ["a", "b", "z"], "dataset": ["enveda_natural_products"] * 3,
                             "fold": ["0", "3", "external_check"], "is_dev04": [True, True, False]}), mols)
    cands = tmp_path / "cube" / "base_candidates.parquet"
    pq.write_table(pa.table({"molecule_id": ["a", "b", "z"], "key": ["k1", "k2", "k3"]}), cands)
    receipt = tmp_path / "receipt.json"
    with ReadGuard(receipt, extra_protected=[tmp_path / "cube"]) as g:
        with pytest.raises(PermissionError, match="without a positive"):
            pq.read_table(mols)
        with pytest.raises(PermissionError, match="without a positive"):
            with open(mols, "rb") as fh:
                pd.read_parquet(fh)
        with pytest.raises(PermissionError):  # fold predicate outside 0-4
            pq.read_table(mols, filters=[("fold", "in", ["0", "external_check"]), ("is_dev04", "==", True)])
        t = pq.read_table(mols, filters=[("fold", "in", ["0", "1", "2", "3", "4"]), ("is_dev04", "==", True)])
        assert t.num_rows == 2 and g.dev_ids == {"a", "b"}
        with pytest.raises(PermissionError, match="allowlist"):
            pq.read_table(cands, filters=[("molecule_id", "in", ["a", "z"])])
        assert pq.read_table(cands, filters=[("molecule_id", "in", ["a", "b"])]).num_rows == 2
        with pytest.raises(PermissionError, match="locked"):
            open(tmp_path / "build" / "evaluation" / "casmi2022" / "x.parquet", "rb")
    rec = json.loads(receipt.read_text())
    assert len(rec["reads"]) == 2 and len(rec["denied_attempts"]) == 5 and rec["external_check_rows_materialised"] == 0


def test_shipped_blend_hook_imports_on_main_and_touches_shortlist_only(monkeypatch) -> None:
    import pandas as pd

    from pipeline.results.w15_ma1a_lite import w13c1_blend_hook as H

    src = (ROOT / "pipeline" / "results" / "w15_ma1a_lite" / "eval_ma1a_orthogonality.py").read_text()
    assert "w14_t28" not in src and "ensemble_scorer" not in Path(H.__file__).read_text().split('"""', 2)[2]
    assert H.SHIPPED == {"mode": "mol_top1_pubchem", "w_base": 0.02, "w_pub": 0.35, "h1_frac": 0.25}
    n = 8
    base = np.linspace(1.0, 2.0, n)
    monkeypatch.setattr(H, "apply_t1a_v2_t1c", lambda ds, ctx: (base.copy(), None, 0.0))
    cand = pd.DataFrame({"molecule_id": ["m"] * n, "key": [f"k{i}" for i in range(n)], "orig_row": np.arange(n),
                         "in_shortlist": [True] * 5 + [False] * 3, "prior": np.zeros(n)})
    lookup = {"enveda_natural_products": {("m", f"k{i}", i): (float(i % 3), float(-i)) for i in range(n)}}
    ctx = {"candidates": cand, "mol_arr": np.zeros(n, dtype=np.int64), "mols": [0], "spec": {},
           "short": np.arange(5)}  # an integer index: the hook must not read it as a boolean mask
    stats: dict = {}
    out, _, _ = H.make_cube_hook(lookup, ann_keys={"k0"}, stats=stats)("enveda_natural_products", ctx)
    assert np.array_equal(out[5:], base[5:]) and not np.array_equal(out[:5], base[:5])
    assert stats["max_abs_std_ratio_err"] < 1e-9


# --------------------------------------------------------------------------------------------- 10. R3 fixes (reviews #127, #130)
def test_k8_check_after_resume_coincident_with_first_segment_check(tmp_path, pack_paths) -> None:
    """Resume 2 steps before the K-ramp (the 1,150 case at small scale): the segment's first check falls where only
    2 K=8 steps are timed. It is timed on those K=8 lines, yields a projection, and discharges the K=8 check."""
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    out = tmp_path / "seg"
    base = ["--total-steps", "10", "--k-ramp-step", "4", "--cu-check-step", "4", "--cu-ramp-check-offset", "2", "--ckpt-every", "0"]
    assert TMV.main(_train_args(pack_paths, out, ckpt, *base, "--stop-after-step", "2")) == TMV.EXIT_INCOMPLETE
    assert TMV.main(_train_args(pack_paths, out, ckpt, *base, "--resume", str(out / "resume_state.pt"))) == 0
    checks = json.loads((out / "train_summary.json").read_text())["cu_checks"]
    assert [c["step"] for c in checks] == [6] and checks[0]["phase"] == "k8" and checks[0]["projection"] is not None
    assert checks[0]["sec_per_step"] > 0 and checks[0]["projected_billed_cu"] >= 0
    assert "conditioner_pretrained" in checks[0]["rel_l2_raw"] and "conditioner_pretrained" in checks[0]["rel_l2_ema"]
    # the same resume with a tiny cap aborts at that check (it is never skipped)
    out2 = tmp_path / "seg2"
    assert TMV.main(_train_args(pack_paths, out2, ckpt, *base, "--stop-after-step", "2")) == TMV.EXIT_INCOMPLETE
    assert TMV.main(_train_args(pack_paths, out2, ckpt, *base, "--cu-hard-cap", "1e-9", "--resume",
                                str(out2 / "resume_state.pt"))) == TMV.EXIT_CU_ABORT
    assert json.loads((out2 / "cu_abort.json").read_text())["step"] == 6


def test_cu_check_without_enough_timing_is_retried_not_marked_done() -> None:
    lines = [f"step {s}/10 elapsed={s:.3f}s" for s in range(2, 5)]  # 2 K=8 lines only: delta 1 < 50
    chk = TMV.cu_guard_check(step=4, timing_lines=lines, total_steps=10, k_ramp_step=3, phase="k8", startup_s=0,
                             prior_billed_s=0, elapsed_train_s=4, cu_hard_cap=12.0, min_delta_steps=50)
    assert chk["projection"] is None and not chk["abort"]  # the trainer then keeps the check pending


def test_probe_exit_codes_need_every_step(tmp_path, pack_paths) -> None:
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    probe = ["--probe", "--probe-top-n", "6", "--k-ramp-step", "0", "--total-steps", "3", "--vram-limit-gb", "20"]
    assert TMV.main(_train_args(pack_paths, tmp_path / "short", ckpt, *probe, "--stop-after-step", "1")) == TMV.EXIT_INCOMPLETE
    rep = json.loads((tmp_path / "short" / "probe_report.json").read_text())
    assert not rep["completed"] and rep["steps"] == 1 and rep["total_steps"] == 3
    assert TMV.main(_train_args(pack_paths, tmp_path / "full", ckpt, *probe)) == 0
    rep = json.loads((tmp_path / "full" / "probe_report.json").read_text())
    assert rep["completed"] and rep["steps"] == 3 and rep["vram_ok"]
    assert "conditioner_pretrained" in rep["rel_l2_raw"] and "sy_conditioner" in rep["rel_l2_raw"]
    assert TMV.main(_train_args(pack_paths, tmp_path / "vram", ckpt, *probe[:-2], "--vram-limit-gb", "-1")) == TMV.EXIT_PROBE_VRAM


def test_validation_path_runs_in_training_and_in_data_check(tmp_path, pack_paths) -> None:
    ckpt = _tiny_v2_ckpt(tmp_path / "v2.pt")
    assert TMV.main(_train_args(pack_paths, tmp_path / "val", ckpt, "--val-size", "2", "--val-every", "2")) == 0
    summ = json.loads((tmp_path / "val" / "train_summary.json").read_text())
    vals = [h for h in summ["history"] if any(k.startswith("val") or "mrr" in k for k in h if k != "step")]
    assert vals and summ["val_final_ema"]
    assert all(np.isfinite(v) for v in summ["val_final_ema"].values())
    assert TMV.main(_train_args(pack_paths, tmp_path / "dc", ckpt, "--check-data-only", "--val-size", "2")) == 0
    rec = json.loads((tmp_path / "dc" / "data_check.json").read_text())
    assert rec["config"]["val_size"] == 2 and rec["validation"]["n_val_mols"] == 2
    assert rec["validation"]["n_val_batches"] >= 1 and rec["validation"]["evaluate_val_first_batch"]


def test_blend_hook_variance_lock_holds_with_nonzero_fix3_formula(monkeypatch) -> None:
    """The judge's total = spectral + prior + a * formula_llr_fix3. The hook must blend only the spectral term, so the
    blended spectral std equals the base spectral std (stdR == 1.0) even with a large formula term."""
    import pandas as pd

    from pipeline.evaluation import cube_hooks as CHK
    from pipeline.isomer_rank import combiner
    from pipeline.results.w15_ma1a_lite import w13c1_blend_hook as H

    rng = np.random.default_rng(0)
    n = 12
    a = float(combiner.resolve(CHK.DEFAULT_WEIGHT_SET)["a"])
    sp, prior, f3 = rng.normal(0, 1, n), rng.normal(0, 0.5, n), rng.normal(0, 2.0, n)
    tot = sp + prior + a * f3
    monkeypatch.setattr(H, "apply_t1a_v2_t1c", lambda ds, ctx: (tot.copy(), None, 0.0))
    cand = pd.DataFrame({"molecule_id": ["m"] * n, "key": [f"k{i}" for i in range(n)], "orig_row": np.arange(n),
                         "in_shortlist": [True] * 9 + [False] * 3, "prior": prior, "formula_llr_fix3": f3,
                         "formula_llr_legacy": np.zeros(n)})
    lookup = {"enveda_natural_products": {("m", f"k{i}", i): (float(rng.normal()), float(rng.normal())) for i in range(n)}}
    ctx = {"candidates": cand, "mol_arr": np.zeros(n, dtype=np.int64), "mols": [0], "spec": {}, "short": np.arange(9)}
    stats: dict = {}
    out, _, _ = H.make_cube_hook(lookup, ann_keys=set(), stats=stats)("enveda_natural_products", ctx)
    sl = slice(0, 9)
    sp_new = out[sl] - prior[sl] - a * f3[sl]
    assert abs(np.std(sp_new) / np.std(sp[sl]) - 1.0) < 1e-9 and stats["max_abs_std_ratio_err"] < 1e-9
    assert not np.allclose(sp_new, sp[sl]) and np.array_equal(out[9:], tot[9:])


def test_read_guard_delegated_phase_injects_and_refuses_raw_readers(tmp_path) -> None:
    import pyarrow.dataset as pads

    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard

    root = tmp_path / "prot"
    root.mkdir()
    pq.write_table(pa.table({"molecule_id": ["a", "b", "z"], "dataset": ["x"] * 3, "fold": ["0", "1", "external"],
                             "is_dev04": [True, True, False]}), root / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": ["a", "z"], "v": [1.0, 2.0]}), root / "scores.parquet")
    pq.write_table(pa.table({"key": ["k1", "k2"], "flag": [True, False]}), root / "flags.parquet")
    pq.write_table(pa.table({"fold": ["0", "x"], "v": [1, 2]}), root / "foldonly.parquet")
    pq.write_table(pa.table({"is_dev04": [True, False], "v": [1, 2]}), root / "devonly.parquet")
    pq.write_table(pa.table({"molecule_id": ["a", "b", "h"], "fold": ["0", "2", "holdout"], "is_dev04": [True, True, False]}),
                   root / "timstof_np_expanded.parquet")
    with ReadGuard(tmp_path / "r.json", extra_protected=[root]) as g:
        with pytest.raises(PermissionError):
            with g.delegated_phase():  # no allowlist yet
                pass
        pq.read_table(root / "molecules.parquet", filters=[("fold", "in", list("01234")), ("is_dev04", "==", True)])
        for raw in (lambda: pq.ParquetFile(root / "scores.parquet"), lambda: pads.dataset(str(root / "scores.parquet")),
                    lambda: pq.ParquetDataset(str(root / "scores.parquet"))):
            with pytest.raises(PermissionError, match="direct"):
                raw()
        assert pq.read_schema(root / "scores.parquet").names == ["molecule_id", "v"]  # footer only
        with pytest.raises(PermissionError):
            pq.read_table(root / "scores.parquet")  # strict phase: no predicate
        with g.delegated_phase():
            t = pq.read_table(root / "scores.parquet")
            assert t["molecule_id"].to_pylist() == ["a"]  # injected development predicate
            assert pd_read(root / "scores.parquet")["molecule_id"].tolist() == ["a"]
            assert pq.read_table(root / "flags.parquet").num_rows == 2  # no molecule columns
            assert pq.read_table(root / "foldonly.parquet")["fold"].to_pylist() == ["0"]  # injected fold predicate
            with pytest.raises(PermissionError, match="without a predicate"):
                pq.read_table(root / "devonly.parquet")
            m = pq.read_table(root / "timstof_np_expanded.parquet", filters=[("fold", "in", [*"01234", "holdout"])])
            assert m.num_rows == 3
        with pytest.raises(PermissionError):
            pq.read_table(root / "timstof_np_expanded.parquet", filters=[("fold", "in", ["0", "external"])])
    rec = json.loads((tmp_path / "r.json").read_text())
    assert {r["predicate"] for r in rec["reads"]} >= {"given", "injected molecule_id", "injected fold", "no molecule columns"}


def pd_read(path):
    import pandas as pd

    return pd.read_parquet(path)


def test_stock_colab_static_packs_upload_fallback_and_setup_script(tmp_path) -> None:
    """Both Kaggle packs are private (a stock Colab VM cannot pull them): every pack carries its installed directory
    and the chunk-upload fallback; `--real-only` sends only the W13 pack. The remote setup script is valid Python that
    unpacks the code the launcher uploads, installs a missing rdkit / numba / pyarrow and asserts the numba JIT."""
    import ast

    from pipeline import colab_job

    L = _launcher()
    for name in ("w13", "t25"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "INSTALLED.json").write_text(json.dumps({"files": [{"path": f"/x/{name}.parquet", "sha256": "ab" * 32}]}))
    full = L.static_packs(tmp_path / "w13", tmp_path / "t25")
    assert [sp["remote_dir"] for sp in full] == [L.REMOTE["w13"], L.REMOTE["t25"]]
    assert [sp["local_pack_dir"] for sp in full] == [str(tmp_path / "w13"), str(tmp_path / "t25")]
    assert all(sp["fallback_to_upload"] is True and sp["kaggle_dataset"] is None for sp in full)  # no 401 pull by default
    assert [sp["documented_kaggle_dataset"] for sp in full] == [L.KAGGLE_PACKS["w13"], L.KAGGLE_PACKS["t25"]]
    tried = L.static_packs(tmp_path / "w13", tmp_path / "t25", try_kaggle_pull=True)
    assert [sp["kaggle_dataset"] for sp in tried] == [L.KAGGLE_PACKS["w13"], L.KAGGLE_PACKS["t25"]]
    assert full[0]["expected_sha256"] == {"w13.parquet": "ab" * 32}
    real_only = L.static_packs(tmp_path / "w13", tmp_path / "t25", real_only=True)
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "INSTALLED.json").write_text(json.dumps({"files": []}))
    with pytest.raises(ValueError, match="lists no files"):
        L.static_packs(tmp_path / "w13", tmp_path / "empty")
    assert [sp["remote_dir"] for sp in real_only] == [L.REMOTE["w13"]]
    script = L.build_remote_setup_script()
    ast.parse(script)
    default_tarball = inspect.signature(colab_job.run_colab_job).parameters["remote_tarball_path"].default
    assert f"tarfile.open({default_tarball!r}" in script
    for d in ("/content/code", L.REMOTE["w13"], L.REMOTE["t25"], "/content/warm", "/content/resume", L.REMOTE["out"]):
        assert repr(d) in script
    assert "('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')" in script
    assert "pip', 'install'" in script and "assert _tok._HAS_NUMBA is True" in script


# --------------------------------------------------------------------------------------------- startup deadline (R5)
class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _colab(sub: str) -> list[str]:
    return ["/bin/colab", "--config", "/tmp/c.json", sub, "-s", "w15-ma1a-probe"]


def test_segment_budget_bounds_allocation_to_stop() -> None:
    """Startup deadline + job timeout + 180 s poll grace + 120 s teardown fit in the cap left by the ledger; the CU
    buffer handed to colab_job keeps its own cap check passing; the poll grace equals colab_client's default."""
    L = _launcher()
    from pipeline import colab_client

    assert inspect.signature(colab_client.poll_remote_job).parameters["deadline_grace_seconds"].default == L.POLL_GRACE_SECONDS
    assert "deadline_grace_seconds" not in inspect.getsource(L.run_colab_job)
    for mode, prior, timeout, startup in (("probe", 0.0, 600, 1075), ("probe", 0.0513, 600, 1007), ("lite", 0.0, 14400, 1121)):
        import tempfile

        led = Path(tempfile.mkdtemp()) / "l.jsonl"
        if prior:
            led.write_text(json.dumps({"spent_cu": prior, "elapsed_s": 67.6, "allocated_gpu": "L4"}) + "\n")
        b = L.segment_budget(mode, led)
        assert (b["timeout_seconds"], b["startup_deadline_seconds"]) == (timeout, startup)
        total_s = b["startup_deadline_seconds"] + b["timeout_seconds"] + L.POLL_GRACE_SECONDS + L.TEARDOWN_SECONDS
        assert prior + total_s * 2.73 / 3600 <= L.MODES[mode]["cu_hard_cap"] - L.ROUNDING_MARGIN_CU + 1e-9
        worst = round(b["timeout_seconds"] / 3600 * 2.73, 3)
        assert prior + worst + b["startup_buffer_cu"] <= L.MODES[mode]["cu_hard_cap"] - 0.001 + 1e-9


def test_startup_deadline_cuts_timeouts_and_raises_on_every_later_call() -> None:
    L = _launcher()
    clock, seen = _Clock(), []
    dl = L.StartupDeadline(100.0, monotonic=clock)
    run = dl.wrap_run_cmd(lambda cmd, **kw: seen.append((cmd[3], kw.get("timeout"))) or subprocess.CompletedProcess(cmd, 0, "", ""))
    run(_colab("upload"), timeout=300)  # inactive before the session starts: unchanged
    dl.start()
    clock.t += 40
    run(_colab("upload"), timeout=300)
    run(_colab("exec"), timeout=30)
    assert seen[1:] == [("upload", 60.0), ("exec", 30.0)] and seen[0] == ("upload", 300)
    clock.t += 61
    for _ in range(3):  # the pack pull swallows the first exception; every later call must raise again
        with pytest.raises(L.StartupDeadlineExceeded):
            run(_colab("upload"), timeout=300)
    assert dl.expired and not issubclass(L.StartupDeadlineExceeded, RuntimeError)
    clock.t -= 1000  # even a clock that goes back cannot reopen an expired deadline
    with pytest.raises(L.StartupDeadlineExceeded):
        run(_colab("exec"), timeout=30)
    for sub in ("stop", "usage", "sessions"):  # the stop and the CU accounting always run, untimed by the deadline
        run(_colab(sub), timeout=180)
    assert seen[-3:] == [("stop", 180), ("usage", 180), ("sessions", 180)]
    exec_fn = dl.wrap_exec_fn(lambda *a, **kw: "ran")
    with pytest.raises(L.StartupDeadlineExceeded):
        exec_fn("s", "print(1)", "cfg")
    dl.stop()
    assert run(_colab("download"), timeout=300).returncode == 0 and exec_fn("s", "x", "c") == "ran"


def test_startup_deadline_is_thread_safe_and_not_retried_by_colab_client() -> None:
    """4 upload threads hit the deadline together: each raises, none hangs; colab_client's retry loop does not retry
    it (a cut command's TimeoutExpired IS retried, and the retry then raises on entry)."""
    import concurrent.futures

    from pipeline import colab_client

    L = _launcher()
    clock = _Clock()
    dl = L.StartupDeadline(10.0, monotonic=clock)
    dl.start()
    calls = []

    def slow(cmd, **kw):
        calls.append(kw["timeout"])
        clock.t += 6  # each command uses 6 s of the 10 s
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    run = dl.wrap_run_cmd(slow)
    with pytest.raises(L.StartupDeadlineExceeded):
        colab_client._run_cmd_retry(_colab("upload"), timeout=300, retries=5, run_cmd=run, sleep_fn=lambda s: None,
                                    log=lambda m: None)
    assert calls == [10.0, 4.0]  # the third attempt raised on entry, the remaining retries never ran
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run, _colab("upload"), timeout=300) for _ in range(16)]
        errs = [f.exception(timeout=10) for f in futs]
    assert all(isinstance(e, L.StartupDeadlineExceeded) for e in errs) and len(calls) == 2


def test_deadline_session_starts_on_entry_and_ends_after_launch(tmp_path) -> None:
    L = _launcher()
    clock, log = _Clock(), []

    class Fake:
        def __init__(self, session, meta_dir, **kw):
            self.run = kw["run_cmd"]
            self.allocated_gpu = "L4"

        def __enter__(self):
            self.run(_colab("new"), timeout=600)
            return self

        def __exit__(self, *a):
            self.run(_colab("stop"), timeout=180)
            return False

        def upload_file_chunked(self, *a):
            clock.t += 50
            return self.run(_colab("upload"), timeout=300)

        def launch_detached(self, cmd, **kw):
            return self.run(_colab("exec"), timeout=120)

    def base_run(cmd, **kw):
        log.append((cmd[3], kw.get("timeout")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    dl = L.StartupDeadline(100.0, monotonic=clock)
    factory = L.deadline_session_factory(dl, Fake)
    with factory("w15-ma1a-probe", tmp_path, run_cmd=base_run) as sess:
        assert dl.active and sess.allocated_gpu == "L4"
        sess.upload_file_chunked()
        sess.launch_detached("python3 train")
        assert not dl.active
        clock.t += 10_000  # the job phase belongs to the poll timeout, not the startup deadline
        sess.upload_file_chunked()
    assert [c for c, _ in log] == ["new", "upload", "exec", "upload", "stop"]
    assert log[1][1] == 50.0 and log[3][1] == 300
    dl2 = L.StartupDeadline(100.0, monotonic=clock)
    with pytest.raises(L.StartupDeadlineExceeded):
        with L.deadline_session_factory(dl2, Fake)("w15-ma1a-probe", tmp_path, run_cmd=base_run) as sess:
            clock.t += 200
            sess.upload_file_chunked()
    assert log[-1] == ("stop", 180)  # the stop still ran after the deadline


def test_launcher_startup_deadline_abort_stops_vm_and_exits_7(tmp_path, monkeypatch) -> None:
    """A slow upload past the startup deadline: no training starts, the VM is stopped, the launcher reports exit 7."""
    L = _launcher()
    files = _launch_fixture(tmp_path)
    head = "0123456789abcdef0123456789abcdef01234567"
    clock, calls = _Clock(), []

    class Slow:
        def __init__(self, session, meta_dir, **kw):
            self.run = kw["run_cmd"]
            self.allocated_gpu = "L4"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.run(_colab("stop"), timeout=180)
            return False

        def exec_python(self, *a, **kw):
            return self.run(_colab("exec"), timeout=360)

        def upload_file_chunked(self, *a, **kw):
            clock.t += 400
            return self.run(_colab("upload"), timeout=300)

        def pull_static_pack_remote(self, *a, **kw):
            assert kw["kaggle_dataset"] is None and kw["fallback_to_upload"] is True
            return self.upload_file_chunked()

        def launch_detached(self, *a, **kw):
            raise AssertionError("training must not start after the startup deadline")

    def fake_run(cmd, **kw):
        calls.append(cmd[3] if len(cmd) > 3 else cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    plan = L.launch("probe", out_dir=tmp_path / "out", dry_run=False, warm_start=files["warm.pt"],
                    simulable_mask=files["mask.npy"], banned_file=files["banned.txt"], w13_dir=tmp_path / "w13",
                    t25_dir=tmp_path / "t25", confirm_gpu_spend=True, reviewer_pass_record=_pass_record(tmp_path / "pass.json", head),
                    head_sha=head, data_check_record=_data_check(L, tmp_path / "dc.json", files, mode="probe"),
                    session_factory=Slow, run_cmd=fake_run, monotonic_fn=clock)
    assert plan["post_run"]["exit_code"] == L.EXIT_STARTUP_DEADLINE == 7
    assert "StartupDeadlineExceeded" in plan["remote_error"] and "stop and report" in plan["next_step"]
    assert plan["segment_budget"]["startup_deadline_seconds"] == 1075 and plan["kaggle_pull_tried"] is False
    assert "stop" in calls and "exec" in calls
