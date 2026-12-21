"""MA-1A-Joint: cross-view peak fusion + joint all-view MaxSim + fused Head-1 FP, behind checkpoint flags.

1. Bit-exact parity with the MA-1A-Lite code (commit `1d24f01f`) for the shipped v2 configuration (all flags off) and the
   MA-1A-Lite configuration (SY + pooler, Joint flags off): state_dict keys, encoder outputs, the multi-view loss and
   the live scorer. v2 is also checked against `main`.
2. Exact view-order permutation invariance of the joint score and the fused FP logits (V = 4 views of different
   adducts, polarities and collision energies), in the model and in the live scorer.
3. Train-vs-scorer parity: `multiview_loss` molecule scores / fused FP logits == `SubformulaRankerScorer`.
4. Step-1 gradient flow into every parameter of the fusion, pooler, conditioner, spectrum encoder, FP head and
   molecule encoder.
5. Strict warm start from mock v2 and MA-1A-Lite checkpoints, save / load roundtrip, health record, LR groups.
6. Edge cases: V = 1, a view with no valid peak, V = 16; `--v-choices` / `--v-probs` / `--source-fracs`; the trainer.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from pipeline import model_health
from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph
from pipeline.paths import ROOT
from pipeline.subformula_ranker import multiview_data as MVD
from pipeline.subformula_ranker import train_multiview as TMV
from pipeline.subformula_ranker.data import (
    collate_w13c1_batch,
    encode_adduct_id,
    encode_energy_vec,
    encode_polarity_id,
    make_synthetic_smoke_samples,
)
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS
from pipeline.subformula_ranker.model import SubformulaRankerConfig, SubformulaRankerModel
from pipeline.subformula_ranker.multiview import (
    NEW_MODULE_PREFIXES,
    ClsMemoryBank,
    CrossViewPeakFusion,
    MolIdMemoryBank,
    MultiViewLossWeights,
    multiview_loss,
)
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer, parse_collision_energy
from pipeline.subformula_ranker.tokenizer import TokenizerConfig, tokenize_spectrum
from pipeline.tests.test_w15_ma1a_lite import (
    EXCLUDED,
    SMILES,
    TINY_CFG,
    TINY_G,
    V2_CKPT,
    _formula,
    _legacy_module,
    _load,
    _mv_batch_with_unknowns,
    _train_args,
    write_pack,
)

pytestmark = pytest.mark.slow

LITE_COMMIT = "1d24f01f"  # MA-1A-Lite tip this branch starts from
JOINT_FLAGS = dict(use_sy_conditioning=True, use_view_quality_pooler=True, use_cross_view_fusion=True,
                   use_joint_maxsim=True, use_fused_fp_head=True)
LITE_FLAGS = dict(use_sy_conditioning=True, use_view_quality_pooler=True)
FOUR_VIEWS = (("[M+H]+", 20.0), ("[M-H]-", 40.0), ("[M+Na]+", None), ("[M+NH4]+", "10-30-50"))


# --------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def pack_paths(tmp_path_factory) -> dict[str, Path]:
    return write_pack(tmp_path_factory.mktemp("mv_joint_pack"))


def _module_at(commit: str, name: str, relpath: str, rewrites: dict[str, str] | None = None):
    """Import `relpath` as of `commit` under a private name; `rewrites` re-point its imports at other private modules."""
    try:
        src = subprocess.run(["git", "--no-optional-locks", "show", f"{commit}:{relpath}"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"git object {commit}:{relpath} not available")
    for old, new in (rewrites or {}).items():
        assert old in src, old
        src = src.replace(old, new)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(src, f"<{commit}:{relpath}>", "exec"), mod.__dict__)
    return mod


def _lite_ref():
    """The MA-1A-Lite `multiview`, `model` and `scorer` modules, each importing only the others of the same commit."""
    mv = _module_at(LITE_COMMIT, "_lite_ref_multiview", "pipeline/subformula_ranker/multiview.py")
    model = _module_at(LITE_COMMIT, "_lite_ref_model", "pipeline/subformula_ranker/model.py",
                       {"from pipeline.subformula_ranker.multiview import": "from _lite_ref_multiview import"})
    scorer = _module_at(LITE_COMMIT, "_lite_ref_scorer", "pipeline/subformula_ranker/scorer.py",
                        {"from pipeline.subformula_ranker.model import": "from _lite_ref_model import"})
    return mv, model, scorer


def _tiny(**flags) -> SubformulaRankerModel:
    torch.manual_seed(0)
    return SubformulaRankerModel(cfg=SubformulaRankerConfig(**TINY_CFG, **flags), graphormer_args=TINY_G,
                                 tokenizer_cfg=TokenizerConfig(max_peaks=16))


def _perturb_new_modules(m: SubformulaRankerModel, scale: float = 0.3) -> SubformulaRankerModel:
    """Move the near-identity / zero-initialised new parameters away from their start so the tests exercise them."""
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for mod in (m.cross_view_fusion, m.view_quality_pooler, m.spec_encoder.conditioner.sy_proj):
            if mod is None:
                continue
            for p in mod.parameters():
                p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def _joint(**over) -> SubformulaRankerModel:
    return _perturb_new_modules(_tiny(**{**JOINT_FLAGS, **over}))


def _records(rng, views=FOUR_VIEWS, n_peaks=8, pmz=181.05):
    return [{"mzs": np.sort(rng.uniform(50, 170, n_peaks)), "intensities": rng.uniform(0.1, 1, n_peaks), "precursor_mz": pmz,
             "adduct": a, "collision_energy_ev": ce} for a, ce in views]


def _spec_batch(recs, form: str, tok_cfg: TokenizerConfig) -> dict[str, torch.Tensor]:
    """Tokenize scorer-style records exactly as `SubformulaRankerScorer._encode_spec_pairs` does (independent code)."""
    toks = [tokenize_spectrum(r["mzs"], r["intensities"], r["precursor_mz"], form, r["adduct"], cfg=tok_cfg) for r in recs]
    sb = {k: torch.from_numpy(np.stack([t[k] for t in toks])) for k in MVD.SPEC_KEYS}
    sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32)
    sb["adduct_id"] = torch.tensor([encode_adduct_id(r["adduct"]) for r in recs])
    sb["polarity_id"] = torch.tensor([encode_polarity_id(r["adduct"]) for r in recs])
    ces = [parse_collision_energy(r["collision_energy_ev"]) for r in recs]
    sb["energy_vec"] = torch.from_numpy(np.stack([encode_energy_vec(c[0]) for c in ces]))
    sb["is_stepped_ce"] = torch.tensor([c[1] for c in ces])
    return sb


def _cat_spec(sbs) -> dict[str, torch.Tensor]:
    return {k: torch.cat([s[k] for s in sbs], dim=0) for k in sbs[0]}


def _fp16_molecules(model: SubformulaRankerModel):
    """Make `encode_molecules` return the fp16-rounded tokens the live scorer caches (so parity can be exact)."""
    orig = model.encode_molecules

    def enc(g):
        out = dict(orig(g))
        out["atom_tokens"] = out["atom_tokens"].half().float()
        out["global_vec"] = out["global_vec"].half().float()
        return out
    model.encode_molecules = enc
    return orig


def _joint_scores(model, sb, view_index, view_mask, cand) -> tuple[torch.Tensor, torch.Tensor]:
    enc = model.encode_spectra(sb)
    f = model.fuse_molecule_views(enc, sb, view_index, view_mask)
    sc = model.scorer.score_all_pairs(f["pt_joint"], f["pm_joint"], f["pw_joint"], f["gv_joint"], cand["atom_tokens"],
                                      cand["atom_mask"], cand["global_vec"])["score"]
    return sc, f["fp_logits_mol"]


# --------------------------------------------------------------------------------------------- 1. legacy parity
@pytest.mark.parametrize("which", ["v2", "lite"])
def test_flags_off_bit_exact_vs_ma1a_lite_model_loss_and_scorer(which, tmp_path, pack_paths) -> None:
    ref_mv, ref_model, ref_scorer = _lite_ref()
    flags = {} if which == "v2" else LITE_FLAGS
    torch.manual_seed(3)
    ref = ref_model.SubformulaRankerModel(cfg=ref_model.SubformulaRankerConfig(**TINY_CFG, **flags), graphormer_args=TINY_G,
                                          tokenizer_cfg=TokenizerConfig(max_peaks=16))
    if which == "lite":
        with torch.no_grad():
            for p in list(ref.view_quality_pooler.parameters()) + list(ref.spec_encoder.conditioner.sy_proj.parameters()):
                p.add_(torch.randn_like(p) * 0.3)
    ckpt = ref.save(tmp_path / f"{which}.pt")
    new, _ = SubformulaRankerModel.load(ckpt)
    old, _ = ref_model.SubformulaRankerModel.load(ckpt)
    assert not new.cfg.uses_joint_views and new.cross_view_fusion is None
    assert not hasattr(old, "cross_view_fusion")
    assert list(new.state_dict()) == list(old.state_dict())
    assert sorted(new.module_groups()) == sorted(old.module_groups())

    new.eval(); old.eval()
    b = collate_w13c1_batch(make_synthetic_smoke_samples(6, tok_cfg=new.tokenizer_cfg))
    with torch.no_grad():
        a, c = new.encode_spectra(b["spec_batch"]), old.encode_spectra(b["spec_batch"])
    assert set(a) - set(c) == {"cond_vec", "peak_out"}
    for k in c:
        assert float((a[k].float() - c[k].float()).abs().max()) == 0.0, k

    # the multi-view objective (flags off -> the MA-1A-Lite objective, same default weights)
    bt = _mv_batch_with_unknowns(_load(pack_paths))
    new.train(); old.train()
    torch.manual_seed(5)
    la = multiview_loss(new, bt, bank=MolIdMemoryBank(8), cls_bank=ClsMemoryBank(8))
    torch.manual_seed(5)
    lb = ref_mv.multiview_loss(old, bt, bank=ref_mv.MolIdMemoryBank(8), cls_bank=ref_mv.ClsMemoryBank(8))
    for k in lb:
        assert float((la[k].detach().float() - lb[k].detach().float()).abs().max()) == 0.0, k
    la["loss"].backward(); lb["loss"].backward()
    for (n1, p1), (n2, p2) in zip(new.named_parameters(), old.named_parameters()):
        assert n1 == n2 and ((p1.grad is None) == (p2.grad is None)), n1
        if p1.grad is not None:
            assert float((p1.grad - p2.grad).abs().max()) == 0.0, n1
    rec_new = new.build_health_record(new.snapshot_init_weights())
    rec_old = old.build_health_record(old.snapshot_init_weights())
    assert json.dumps(rec_new, sort_keys=True) == json.dumps(rec_old, sort_keys=True)

    # live scorer: every output array equal (disable W16 length-bucketing reorder for bit-exact parity vs pre-W16 commit)
    rng = np.random.default_rng(0)
    smis = SMILES[:6]
    spectra = {0: _records(rng, FOUR_VIEWS[:2]), 1: _records(rng, FOUR_VIEWS)}
    outs = []
    for cls in (SubformulaRankerScorer, ref_scorer.SubformulaRankerScorer):
        extra = {"bit_exact": True} if cls is SubformulaRankerScorer else {}
        sc = cls(ckpt, device="cpu", use_amp=False, spec_batch_size=3, **extra)
        outs.append(sc.score_shortlist(mol_short=np.array([0, 0, 0, 1, 1, 1]), smiles_short=smis, mol_spectra=spectra,
                                       n_mol=2, mol_formulas={0: _formula(smis[0]), 1: _formula(smis[3])}))
    for k in outs[1]:
        assert np.array_equal(outs[0][k], outs[1][k], equal_nan=True), k


def test_v2_flags_off_bit_exact_vs_main_and_shipped(tmp_path) -> None:
    legacy = _legacy_module("_legacy_w13c1_model_joint", "pipeline/subformula_ranker/model.py")
    ckpts = [legacy.SubformulaRankerModel(cfg=legacy.SubformulaRankerConfig(**TINY_CFG), graphormer_args=TINY_G,
                                          tokenizer_cfg=TokenizerConfig(max_peaks=16)).save(tmp_path / "main.pt")]
    if V2_CKPT.is_file():
        ckpts.append(V2_CKPT)
    for ckpt in ckpts:
        new, _ = SubformulaRankerModel.load(ckpt)
        old, _ = legacy.SubformulaRankerModel.load(ckpt)
        assert list(new.state_dict()) == list(old.state_dict())
        new.eval(); old.eval()
        b = collate_w13c1_batch(make_synthetic_smoke_samples(4, tok_cfg=new.tokenizer_cfg))
        with torch.no_grad():
            a, c = new.encode_spectra(b["spec_batch"]), old.encode_spectra(b["spec_batch"])
        for k in c:
            assert float((a[k].float() - c[k].float()).abs().max()) == 0.0, (ckpt, k)


# --------------------------------------------------------------------------------------------- 2. permutation invariance
def test_view_order_permutation_invariance_model_and_scorer(tmp_path) -> None:
    m = _joint()
    m.eval()
    rng = np.random.default_rng(4)
    form = _formula(SMILES[0])
    recs = _records(rng)
    sb = _spec_batch(recs, form, m.tokenizer_cfg)
    assert len(set(sb["polarity_id"].tolist())) == 2 and len(set(sb["adduct_id"].tolist())) == 4
    cand = m.encode_molecules(collate_compact_graphs([featurize_compact_graph(s, canonicalized=False, strip_stereo=False,
                                                                              fp16_x=True) for s in SMILES[:5]]))
    vm = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        ref_sc, ref_fp = _joint_scores(m, sb, torch.arange(4).view(1, 4), vm, cand)
        for perm in ([3, 1, 0, 2], [1, 2, 3, 0], [2, 3, 1, 0]):
            # permute the flat rows (encoder input order) ...
            sb_p = {k: v[perm] for k, v in sb.items()}
            sc, fp = _joint_scores(m, sb_p, torch.arange(4).view(1, 4), vm, cand)
            assert float((sc - ref_sc).abs().max()) < 1e-5 and float((fp - ref_fp).abs().max()) < 1e-5
            # ... and the view_index order over the same rows
            sc2, fp2 = _joint_scores(m, sb, torch.tensor([perm]), vm, cand)
            assert float((sc2 - ref_sc).abs().max()) < 1e-5 and float((fp2 - ref_fp).abs().max()) < 1e-5
    # the fused views really mix (not an identity): a view's fused CLS depends on the other views
    with torch.no_grad():
        enc = m.encode_spectra(sb)
        f4 = m.fuse_molecule_views(enc, sb, torch.arange(4).view(1, 4), vm)
        f1 = m.fuse_molecule_views(enc, sb, torch.tensor([[0]]), torch.ones(1, 1, dtype=torch.bool))
    assert float((f4["cls_fused"][0, 0] - f1["cls_fused"][0, 0]).abs().max()) > 1e-4

    ckpt = m.save(tmp_path / "joint.pt")
    sc = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)
    sc._ensure_smiles_encoded(SMILES[:5])
    items = [sc._smi_cache[s] for s in SMILES[:5]]
    base = sc._encode_spec_pairs({0: recs}, [(0, form)])[(0, form)]
    h2_ref, _ = sc._score_cached_items(base, items)
    for perm in ([3, 1, 0, 2], [2, 0, 3, 1]):
        e = sc._encode_spec_pairs({0: [recs[i] for i in perm]}, [(0, form)])[(0, form)]
        h2, _ = sc._score_cached_items(e, items)
        assert float(np.abs(h2 - h2_ref).max()) < 1e-5
        assert float(np.abs(e["mean_fp_logits"] - base["mean_fp_logits"]).max()) < 1e-5
    assert base["peak_tokens"].ndim == 3 and base["peak_tokens"].shape[0] == 1 and base["joint_pool"]


# --------------------------------------------------------------------------------------------- 3. train vs live scorer
@pytest.mark.parametrize("over", [{}, {"use_cross_view_fusion": False, "use_fused_fp_head": False}])
def test_train_vs_scorer_parity(over, tmp_path) -> None:
    """`multiview_loss` molecule scores / FP logits == the live scorer, for 3 molecules with V = 1, 2, 4 in ONE batch."""
    m = _joint(**over)
    ckpt = m.save(tmp_path / "joint.pt")
    sc = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False, spec_batch_size=3)
    model = sc.model  # the very weights the scorer uses
    rng = np.random.default_rng(9)
    forms = [_formula(SMILES[i]) for i in (0, 9, 12)]
    recs = {0: _records(rng, FOUR_VIEWS[:1]), 1: _records(rng, FOUR_VIEWS[1:3], n_peaks=11),
            2: _records(rng, FOUR_VIEWS, n_peaks=5, pmz=303.05)}
    cands = SMILES[:5]
    enc_s = sc._encode_spec_pairs(recs, [(i, forms[i]) for i in range(3)])
    sc._ensure_smiles_encoded(cands)
    items = [sc._smi_cache[s] for s in cands]

    sb = _cat_spec([_spec_batch(recs[i], forms[i], model.tokenizer_cfg) for i in range(3)])
    batch = {
        "spec_batch": sb,
        "view_index": torch.tensor([[0, -1, -1, -1], [1, 2, -1, -1], [3, 4, 5, 6]]),
        "view_group": torch.tensor([0, 1, 1, 2, 2, 2, 2]),
        "cand_graphs": collate_compact_graphs([featurize_compact_graph(s, canonicalized=False, strip_stereo=False, fp16_x=True)
                                               for s in cands]),
        "fp_targets": torch.zeros(3, FP_TOTAL_BITS), "pos_cand_idx": torch.tensor([0, 1, 2]),
        "hn_cand_idx": torch.tensor([[3], [4], [3]]), "hn_valid": torch.ones(3, 1, dtype=torch.bool),
        "mol_indices": torch.tensor([100, 101, 102]), "cand_mol_indices": torch.tensor([100, 101, 102, 103, 104]),
    }
    batch["view_mask"] = batch["view_index"] >= 0
    _fp16_molecules(model)
    with torch.no_grad():
        out = multiview_loss(model, batch)
    for i in range(3):
        h2, _ = sc._score_cached_items(enc_s[(i, forms[i])], items)
        assert float(np.abs(out["mol_scores"][i, :5].numpy() - h2).max()) < 1e-5, i
        assert float(np.abs(out["fp_mol"][i].numpy() - enc_s[(i, forms[i])]["mean_fp_logits"]).max()) < 1e-5, i
    assert torch.isfinite(out["loss"]) and float(out["w_h2"][0, 0]) == 1.0


# --------------------------------------------------------------------------------------------- 4. gradient flow
# A constant added to every view's gate logit cancels in the pooler's softmax, so these two biases get exactly zero
# gradient by construction (MA-1A-Lite behaviour, unchanged here).
SOFTMAX_SHIFT_INVARIANT = {"view_quality_pooler.gate_fp.2.bias", "view_quality_pooler.gate_h2.2.bias"}


def _with_assigned_peaks(bt: dict) -> dict:
    """The random test pack has no peak with an M2 subformula; copy assigned candidate rows from the real-chemistry
    synthetic samples into the first views so the subformula branch of the peak embedder is exercised."""
    sb = bt["spec_batch"]
    syn = collate_w13c1_batch(make_synthetic_smoke_samples(6, tok_cfg=TokenizerConfig(max_peaks=16)))["spec_batch"]
    n = min(6, sb["peak_mask"].shape[0])
    for k in ("cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag"):
        sb[k][:n] = syn[k][:n]
    sb["peak_mask"][:n] = sb["peak_mask"][:n] | syn["peak_mask"][:n]
    assert bool((sb["assigned_flag"][:n] > 0.5).any())
    # a second candidate (same counts, larger ppm error) on assigned peaks, so the candidate softmax has a choice
    one = sb["cand_valid"][..., 0] & ~sb["cand_valid"][..., 1]
    sb["cand_valid"][..., 1] |= one
    sb["cand_counts"][..., 1, :][one] = sb["cand_counts"][..., 0, :][one]
    sb["cand_feats"][..., 1, :][one] = sb["cand_feats"][..., 0, :][one]
    sb["cand_ppm"][..., 1][one] = sb["cand_ppm"][..., 0][one] + 4.0
    sb["cand_feats"][..., 1, 11][one] = sb["cand_feats"][..., 0, 11][one] + 4.0
    return bt


def test_step1_gradient_reaches_every_parameter(pack_paths) -> None:
    m = _tiny(**JOINT_FLAGS)  # fresh init: near-identity fusion, zero bias tables
    m.train()
    bt = _with_assigned_peaks(_mv_batch_with_unknowns(_load(pack_paths)))
    pol = bt["spec_batch"]["polarity_id"]
    multi = [gi for gi in range(bt["view_index"].shape[0]) if int(bt["view_mask"][gi].sum()) >= 2]
    assert multi and any(len(set(pol[bt["view_index"][gi][bt["view_mask"][gi]]].tolist())) == 2 for gi in multi)
    out = multiview_loss(m, bt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    groups = {"cross_view_fusion": m.cross_view_fusion, "view_quality_pooler": m.view_quality_pooler,
              "conditioner": m.spec_encoder.conditioner, "spec_encoder": m.spec_encoder, "fp_head": m.fp_head,
              "mol_encoder": m.mol_encoder, "scorer": m.scorer}
    missing = []
    for gname, mod in groups.items():
        for name, p in mod.named_parameters():
            full = f"{gname}.{name}"
            assert p.grad is not None and bool(torch.isfinite(p.grad).all()), full
            if full in SOFTMAX_SHIFT_INVARIANT:
                assert float(p.grad.abs().sum()) < 1e-6, full
            elif float(p.grad.abs().sum()) == 0.0:
                missing.append(full)
    assert not missing, missing
    cond = m.spec_encoder.conditioner
    assert {"adduct_emb.weight", "energy_emb.weight", "polarity_emb.weight", "stepped_emb.weight"} <= {
        n for n, p in cond.named_parameters() if float(p.grad.abs().sum()) > 0}
    assert all(float(p.grad.abs().sum()) > 0 for p in cond.sy_proj.parameters())
    fus = m.cross_view_fusion
    for tbl in (fus.view_rel_bias, fus.pol_rel_bias, fus.role_rel_bias):  # every row of the three bias tables
        assert bool((tbl.weight.grad.abs().sum(dim=1) > 0).all())
    assert {"qkv", "out_proj", "ffn"} <= {n.split(".")[2] for n, _ in fus.named_parameters() if n.startswith("layers.")}
    # the gradient-checkpointed fusion gives the same gradients
    m2 = _tiny(**JOINT_FLAGS, grad_checkpointing=True)
    m2.load_state_dict(m.state_dict())
    m2.train()
    multiview_loss(m2, bt)["loss"].backward()
    for (n, p1), (_, p2) in zip(m.cross_view_fusion.named_parameters(), m2.cross_view_fusion.named_parameters()):
        assert float((p1.grad - p2.grad).abs().max()) < 1e-5, n


def test_fresh_fusion_is_near_identity() -> None:
    m = _tiny(**JOINT_FLAGS)
    m.eval()
    b = collate_w13c1_batch(make_synthetic_smoke_samples(4, tok_cfg=m.tokenizer_cfg))
    with torch.no_grad():
        enc = m.encode_spectra(b["spec_batch"])
        f = m.fuse_molecule_views(enc, b["spec_batch"], torch.tensor([[0, 1], [2, 3]]), torch.ones(2, 2, dtype=torch.bool))
    p_eff = f["peak_tokens_fused"].shape[2]
    diff = (f["peak_tokens_fused"].reshape(4, p_eff, -1) - enc["peak_tokens"][:, :p_eff]).abs().max()
    assert float(diff) < 0.05 and float((f["cls_fused"].reshape(4, -1) - enc["cls_emb"]).abs().max()) < 0.05
    for t in (m.cross_view_fusion.view_rel_bias, m.cross_view_fusion.pol_rel_bias, m.cross_view_fusion.role_rel_bias):
        assert float(t.weight.detach().abs().sum()) == 0.0


# --------------------------------------------------------------------------------------------- 5. warm start & health
@pytest.mark.parametrize("source", ["v2", "lite"])
def test_warm_start_roundtrip_health_and_lr_groups(source, tmp_path, pack_paths) -> None:
    src_model = _tiny() if source == "v2" else _perturb_new_modules(_tiny(**LITE_FLAGS))
    ckpt = src_model.save(tmp_path / f"{source}.pt")
    model, info = TMV.build_model_from_warm_start(ckpt, sy=True, pooler=True, grad_ckpt=False, cross_view_fusion=True,
                                                  cross_view_n_layers=2, joint_maxsim=True, fused_fp_head=True)
    assert model.cfg.uses_joint_views and model.cross_view_fusion is not None and len(model.cross_view_fusion.layers) == 2
    assert all(k.startswith(NEW_MODULE_PREFIXES) for k in info["new_keys"])
    assert any(k.startswith("cross_view_fusion.") for k in info["new_keys"])
    if source == "lite":
        assert all(k.startswith("cross_view_fusion.") for k in info["new_keys"])
    src = torch.load(ckpt, weights_only=True)["state_dict"]
    for k, v in src.items():
        assert torch.equal(model.state_dict()[k], v), k
    args = TMV.build_argparser().parse_args(["--out-dir", "x"])
    groups = {g["name"]: {id(p) for p in g["params"]} for g in TMV.param_groups(model, args, info)}
    fusion_ids = {id(p) for p in model.cross_view_fusion.parameters()}
    assert fusion_ids <= groups["new"]
    assert sum(len(v) for v in groups.values()) == len({id(p) for p in model.parameters()})

    snap = model.snapshot_init_weights()
    assert "cross_view_fusion" in snap
    bt = _mv_batch_with_unknowns(_load(pack_paths))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    bank, cbank = MolIdMemoryBank(64), ClsMemoryBank(64)
    for _ in range(6):
        out = multiview_loss(model, bt, bank=bank, cls_bank=cbank)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        bank.push(out["pos_atoms"], out["pos_mask"], out["pos_glob"], bt["mol_indices"])
        cbank.push(out["cls_views"], out["view_mol_ids"])
    rec = model.build_health_record(snap)
    assert "cross_view_fusion" in rec["expected_modules"] and set(rec["expected_modules"]) == set(rec["rel_l2"])
    assert rec["joint_views"] == {"use_cross_view_fusion": True, "cross_view_n_layers": 2, "use_joint_maxsim": True,
                                  "use_fused_fp_head": True}
    assert model_health.check_record(rec) == [], model_health.check_record(rec)
    bad = json.loads(json.dumps(rec))
    bad["rel_l2"].pop("cross_view_fusion")
    assert any("expected module" in f for f in model_health.check_record(bad))

    # save / strict weights_only load roundtrip, identical outputs
    p = model.save(tmp_path / "joint.pt")
    payload = torch.load(p, weights_only=True)
    assert payload["config"]["use_cross_view_fusion"] and payload["config"]["cross_view_n_layers"] == 2
    loaded, _ = SubformulaRankerModel.load(p)
    assert list(loaded.state_dict()) == list(model.state_dict())
    model.eval(); loaded.eval()
    with torch.no_grad():
        a = model.fuse_molecule_views(model.encode_spectra(bt["spec_batch"]), bt["spec_batch"], bt["view_index"], bt["view_mask"])
        b = loaded.fuse_molecule_views(loaded.encode_spectra(bt["spec_batch"]), bt["spec_batch"], bt["view_index"], bt["view_mask"])
    for k in ("pt_joint", "pw_joint", "gv_joint", "fp_logits_mol"):
        assert torch.equal(a[k], b[k]), k

    # warm start from a checkpoint that already has the fusion: nothing new, fusion trains with the backbone
    m3, info3 = TMV.build_model_from_warm_start(p, sy=True, pooler=True, grad_ckpt=False, cross_view_fusion=True)
    assert info3["n_new"] == 0 and m3.cfg.use_joint_maxsim and m3.cfg.use_fused_fp_head
    g3 = {g["name"]: {id(q) for q in g["params"]} for g in TMV.param_groups(m3, args, info3)}
    assert {id(q) for q in m3.cross_view_fusion.parameters()} <= g3["backbone"]
    with pytest.raises(ValueError):
        TMV.build_model_from_warm_start(p, sy=True, pooler=True, grad_ckpt=False, cross_view_fusion=True, cross_view_n_layers=3)
    # a joint checkpoint never loads into a model without the fusion (unexpected keys)
    with pytest.raises(ValueError):
        TMV.warm_start_from_checkpoint(_tiny(**LITE_FLAGS), p)


# --------------------------------------------------------------------------------------------- 6. edge cases
def test_single_view_and_empty_view_and_padding() -> None:
    m = _joint()
    m.eval()
    b = collate_w13c1_batch(make_synthetic_smoke_samples(5, tok_cfg=m.tokenizer_cfg))
    sb = {k: v.clone() for k, v in b["spec_batch"].items()}
    sb["peak_mask"][2] = False  # view 2 (inside the V = 3 group) has no valid peak
    vi = torch.tensor([[0, -1, -1], [1, 2, 3], [4, -1, -1]])
    vm = vi >= 0
    with torch.no_grad():
        enc = m.encode_spectra(sb)
        f = m.fuse_molecule_views(enc, sb, vi, vm)
    for k, v in f.items():
        if v.is_floating_point():
            assert bool(torch.isfinite(v).all()), k
    assert torch.allclose(f["pw_joint"].sum(dim=1), torch.ones(3))
    assert float(f["w_h2"][0, 0]) == 1.0 and float(f["w_fp"][2, 0]) == 1.0 and float(f["w_h2"][0, 1:].abs().sum()) == 0.0
    assert not bool(f["peak_mask_fused"][1, 1].any()) and float(f["peak_weights_fused"][1, 1].abs().sum()) == 0.0
    p_eff = f["peak_mask_fused"].shape[2]
    assert not bool(f["pm_joint"].view(3, 3, p_eff)[0, 1:].any())  # padded views never enter the joint pool
    # a padded group (V = 1 within V_max = 3) equals the same molecule fused alone
    with torch.no_grad():
        f1 = m.fuse_molecule_views(enc, sb, torch.tensor([[0]]), torch.ones(1, 1, dtype=torch.bool))
    q = f1["pt_joint"].shape[1]
    assert float((f["pt_joint"][0, :q] - f1["pt_joint"][0]).abs().max()) < 1e-5
    assert float((f["fp_logits_mol"][0] - f1["fp_logits_mol"][0]).abs().max()) < 1e-5
    # a molecule with no valid peak at all stays finite
    sb["peak_mask"][4] = False
    with torch.no_grad():
        f0 = m.fuse_molecule_views(m.encode_spectra(sb), sb, torch.tensor([[4]]), torch.ones(1, 1, dtype=torch.bool))
    assert all(bool(torch.isfinite(v).all()) for v in f0.values() if v.is_floating_point())
    assert CrossViewPeakFusion.effective_peaks(sb["peak_mask"][[4]].view(1, 1, -1), torch.ones(1, 1, dtype=torch.bool)) == 1


def test_sixteen_view_stress_is_finite_and_bounded() -> None:
    m = _joint()
    m.train()  # training path (autograd) on purpose
    tok = TokenizerConfig(max_peaks=64)
    rng = np.random.default_rng(2)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"]
    recs = [{"mzs": np.sort(rng.uniform(40, 300, 60)), "intensities": rng.uniform(0.05, 1, 60), "precursor_mz": 301.0,
             "adduct": adducts[i % 4], "collision_energy_ev": float(10 + 5 * i)} for i in range(16)]
    sb = _spec_batch(recs, _formula(SMILES[12]), tok)
    t0 = time.perf_counter()
    enc = m.encode_spectra(sb)
    f = m.fuse_molecule_views(enc, sb, torch.arange(16).view(1, 16), torch.ones(1, 16, dtype=torch.bool))
    cand = m.encode_molecules(collate_compact_graphs([featurize_compact_graph(s, canonicalized=False, strip_stereo=False,
                                                                              fp16_x=True) for s in SMILES[:4]]))
    sc = m.scorer.score_all_pairs(f["pt_joint"], f["pm_joint"], f["pw_joint"], f["gv_joint"], cand["atom_tokens"],
                                  cand["atom_mask"], cand["global_vec"])["score"]
    (sc.sum() + f["fp_logits_mol"].mean()).backward()
    assert time.perf_counter() - t0 < 60.0
    p_eff = f["peak_mask_fused"].shape[2]
    assert p_eff <= 64 and f["pt_joint"].shape[1] == 16 * p_eff
    assert bool(torch.isfinite(sc).all()) and bool(torch.isfinite(f["fp_logits_mol"]).all())
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    # attention bias memory: G * H * L^2 floats, L = 16 * (1 + P_eff)
    bias = m.cross_view_fusion.attention_bias(sb["polarity_id"].view(1, 16), 16, p_eff)
    assert tuple(bias.shape) == (1, TINY_CFG["n_heads"], 16 * (1 + p_eff), 16 * (1 + p_eff))
    assert bias.numel() * 4 < 64 * 2**20


def test_v_schedule_and_source_fracs_sampler(pack_paths) -> None:
    ap = TMV.build_argparser()
    base = ap.parse_args(["--out-dir", "x"])
    assert TMV.parse_v_schedule(base.v_choices, base.v_probs) == (MVD.V_CHOICES, MVD.V_PROBS)
    assert base.source_fracs is None and not base.cross_view_fusion and base.cross_view_n_layers == 2
    # the default data-check config keeps its pre-Joint key set (existing records stay valid)
    assert "v_schedule" not in TMV.data_check_config(base) and "source_fracs" not in TMV.data_check_config(base)
    args = ap.parse_args(["--out-dir", "x", "--v-choices", "1,2,3,4,6", "--v-probs", "0.1,0.2,0.2,0.2,0.3",
                          "--source-fracs", "0.3,0.3,0.3,0.1", "--t25-pack-dir", "t"])
    vc, vp = TMV.parse_v_schedule(args.v_choices, args.v_probs)
    mix = TMV.build_mix_config(args)
    assert np.allclose(mix.fractions(), [0.3, 0.3, 0.3, 0.1])
    assert TMV.data_check_config(args)["v_schedule"] == [list(vc), list(vp)]
    pack = _load(pack_paths, mix=mix, v_choices=vc, v_probs=vp)
    plans = [pack.sampler.plan(b) for b in range(400)]
    draws = np.array([g["v_drawn"] for pl in plans for g in pl])
    freq = np.array([(draws == v).mean() for v in vc])
    assert set(draws.tolist()) == set(vc) and np.allclose(freq, vp, atol=0.04)
    srcs = np.array([g["source"] for pl in plans for g in pl])
    assert np.allclose(np.bincount(srcs, minlength=4) / srcs.size, [0.3, 0.3, 0.3, 0.1], atol=0.04)
    assert max(len(g["views"]) for pl in plans for g in pl) > 4  # V = 6 really yields more than 4 views
    ds = MVD.MultiViewBatchDataset(pack.sampler, total_micro_batches=10, **pack.dataset_kwargs)
    assert int(ds[0]["view_index"].shape[1]) <= 6
    # the default schedule draws exactly what the MA-1A-Lite sampler drew
    d0, d1 = _load(pack_paths), _load(pack_paths, v_choices=MVD.V_CHOICES, v_probs=MVD.V_PROBS)
    assert [d0.sampler.plan(b) for b in range(20)] == [d1.sampler.plan(b) for b in range(20)]
    for bad in (("1,2", "0.5"), ("0,1", "0.5,0.5"), ("1,2", "0.6,0.6")):
        with pytest.raises(ValueError):
            TMV.parse_v_schedule(*bad)
    with pytest.raises(ValueError):
        TMV.build_mix_config(ap.parse_args(["--out-dir", "x", "--real-only", "--source-fracs", "0.3,0.3,0.3,0.1"]))
    with pytest.raises(ValueError):
        TMV.build_mix_config(ap.parse_args(["--out-dir", "x", "--source-fracs", "0.5,0.5"]))


def test_trainer_cross_view_fusion_end_to_end(tmp_path, pack_paths) -> None:
    ckpt = _perturb_new_modules(_tiny(**LITE_FLAGS)).save(tmp_path / "lite_last_ema.pt")
    out = tmp_path / "joint"
    rc = TMV.main(_train_args(pack_paths, out, ckpt)
                  + ["--cross-view-fusion", "--v-choices", "1,2,3,4,6", "--v-probs", "0.1,0.2,0.3,0.2,0.2",
                     "--source-fracs", "0.3,0.3,0.3,0.1", "--val-size", "2", "--val-every", "2"])
    assert rc == 0
    rec = json.loads((out / "last.record.json").read_text())
    assert rec["experiment"] == "w15_ma1a_joint" and "cross_view_fusion" in rec["rel_l2"]
    assert rec["loss_weights"] == MultiViewLossWeights.joint().to_dict()
    assert rec["v_choices"] == [1, 2, 3, 4, 6] and rec["warm_start_new_keys"]
    assert all(k.startswith("cross_view_fusion.") for k in rec["warm_start_new_keys"])
    assert rec["lr_groups"]["new"] == TMV.build_argparser().parse_args(["--out-dir", "x"]).lr_new
    summ = json.loads((out / "train_summary.json").read_text())
    assert summ["status"] == "completed" and "val_sf_mrr_pooled" in summ["val_final_ema"]
    loaded, _ = SubformulaRankerModel.load(out / "last_ema.pt")
    assert loaded.cfg.use_cross_view_fusion and loaded.cfg.use_joint_maxsim and loaded.cfg.use_fused_fp_head
    with pytest.raises(ValueError):
        TMV.main(_train_args(pack_paths, tmp_path / "bad", ckpt) + ["--cross-view-fusion", "--joint-maxsim-only"])


def test_joint_maxsim_only_ablation_scorer_parity(tmp_path) -> None:
    """`--joint-maxsim-only`: joint pool over UNFUSED per-view tokens; no fusion module is created."""
    m = _perturb_new_modules(_tiny(**LITE_FLAGS, use_joint_maxsim=True))
    assert m.cross_view_fusion is None and m.cfg.uses_joint_views
    ckpt = m.save(tmp_path / "jm.pt")
    sc = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)
    rng = np.random.default_rng(6)
    recs = _records(rng)
    form = _formula(SMILES[0])
    e = sc._encode_spec_pairs({0: recs}, [(0, form)])[(0, form)]
    sb = _spec_batch(recs, form, sc.tok_cfg)
    with torch.no_grad():
        enc = sc.model.encode_spectra(sb)
    # the joint pool holds every view's own (unfused) tokens; the FP stays the w_fp-pooled per-view logits
    n_p = enc["peak_tokens"].shape[1]
    assert torch.equal(e["peak_tokens"][0].view(4, n_p, -1), enc["peak_tokens"])
    np.testing.assert_allclose(e["mean_fp_logits"], (e["view_w_fp"][:, None] * enc["fp_logits"]).sum(0).numpy(),
                               rtol=1e-6, atol=1e-6)


def test_joint_loss_fp32_scoring_under_bf16_autocast(pack_paths) -> None:
    """Under bf16 autocast the encoders and the fusion may run in bf16; the joint MaxSim, pooling, the fused FP head
    and the losses run in fp32 with autocast disabled."""
    model = _joint()
    model.train()
    bt = _mv_batch_with_unknowns(_load(pack_paths))
    seen: list[tuple] = []
    orig_sc, orig_fp = model.scorer.score_all_pairs, model.fp_head.forward

    def spy(**kw):
        out = orig_sc(**kw)
        seen.append(("score", kw["peak_tokens"].dtype, out["score"].dtype, torch.is_autocast_enabled("cpu")))
        return out

    def fp_spy(x):
        out = orig_fp(x)
        seen.append(("fp", x.dtype, out.dtype, torch.is_autocast_enabled("cpu")))
        return out

    orig_pool = model.spec_encoder.pool_and_project
    pools: list[tuple] = []

    def pool_spy(cls_out, peak_out, peak_mask, **kw):
        out = orig_pool(cls_out, peak_out, peak_mask, **kw)
        pools.append((kw.get("fp32_pool", False), cls_out.detach(), peak_out.detach(), peak_mask, out))
        return out

    model.scorer.score_all_pairs = spy
    model.fp_head.forward = fp_spy
    model.spec_encoder.pool_and_project = pool_spy
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = multiview_loss(model, bt, bank=MolIdMemoryBank(64), cls_bank=ClsMemoryBank(64))
    # the fused peak reduction is fp32: fp_pool == cls + sum_p w_p * peak, recomputed in fp32 from the same operands
    fused_pools = [p for p in pools if p[0]]
    assert len(fused_pools) == 1
    _, cls_in, peak_in, _, po = fused_pools[0]
    assert po["peak_weights"].dtype == torch.float32 and po["fp_pool"].dtype == torch.float32
    ref = cls_in.float() + torch.einsum("bp,bpd->bd", po["peak_weights"].detach(), peak_in.float())
    assert float((po["fp_pool"].detach() - ref).abs().max()) < 1e-5
    scores = [s for s in seen if s[0] == "score"]
    assert len(scores) == 2  # per-view (auxiliary) + joint molecule pool
    assert all(s[1] == torch.float32 and s[2] == torch.float32 and s[3] is False for s in scores)
    assert ("fp", torch.float32, torch.float32, False) in seen  # the fused molecule FP head
    for k in ("loss", "l_mol_h2_sf", "l_view_h2_sf", "l_mol_fp_bce", "l_mol_global_infonce", "l_cross_view_align"):
        assert out[k].dtype == torch.float32 and torch.isfinite(out[k]), k
    out["loss"].backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.cross_view_fusion.parameters())
