"""MA-1A-Joint-Rxn: the 12-dim fp32 cross-view chemistry pair bias inside `CrossViewPeakFusion`, behind the checkpoint
flag `use_rxn_pair_bias` (default False).

1. Bit-exact parity with the MA-1A-Joint code (commit `d674baee`) for v2, MA-1A-Lite and MA-1A-Joint configurations
   (flag off): state_dict keys, module groups, encoder outputs, the multi-view loss and its gradients, the health
   record and the live scorer. The tokenizer keeps every existing output and adds `parent_counts`.
2. Chemistry: `parent_counts` element order (C, H, O, N, ...), the `ADDUCT_VOCAB` -> tokenizer adduct lookup, the
   ion -> neutral candidate conversion for all 10 adducts (mass-consistent with a carrier of the adduct, cross-checked
   against the MA-0B chemistry module), and every one of the 12 channels on planted fragments for all 10 adducts.
3. Exact fp32 masses: N2 / CO (0.01123 Da at m/z 300) resolves (< 0.05) also under bf16 autocast.
4. View-order permutation invariance, train-vs-scorer parity, step-1 gradients, strict warm starts from v2, MA-1A-Lite
   and MA-1A-Joint checkpoints, LR groups, health record, V = 1 / empty view / V = 16, and the trainer.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from pipeline import model_health
from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB
from pipeline.subformula_ranker import multiview as MV
from pipeline.subformula_ranker import multiview_data as MVD
from pipeline.subformula_ranker import scorer as SC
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
    RXN_CARRIERS,
    RXN_FEATURE_NAMES,
    ClsMemoryBank,
    MolIdMemoryBank,
    compute_sy_features,
    ion_to_neutral_cand_counts,
    multiview_loss,
    pack_heavy_key,
    rxn_pair_features,
    vocab_to_tok_adduct,
)
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer, parse_collision_energy
from pipeline.subformula_ranker import tokenizer as T
from pipeline.subformula_ranker.tokenizer import TokenizerConfig, exact_mass_from_formula, tokenize_spectrum
from pipeline.tests.test_w15_ma1a_joint import (
    JOINT_FLAGS,
    LITE_FLAGS,
    _fp16_molecules,
    _module_at,
    _perturb_new_modules,
    _tiny,
)
from pipeline.tests.test_w15_ma1a_lite import (
    SMILES,
    TINY_CFG,
    TINY_G,
    _formula,
    _load,
    _mv_batch_with_unknowns,
    _train_args,
    write_pack,
)

pytestmark = pytest.mark.slow

JOINT_COMMIT = "d674baee"  # MA-1A-Joint tip this branch starts from
MA0B_COMMIT = "97501112"   # MA-0B chemistry module (pipeline/results/w15_ma0b_hygiene/chemistry.py)
RXN_FLAGS = dict(JOINT_FLAGS, use_rxn_pair_bias=True)
F = {n: i for i, n in enumerate(RXN_FEATURE_NAMES)}
TOK16 = TokenizerConfig(max_peaks=16)

# A molecule with C, H, N, O (H >= 4 and O >= 2 for [M-2H2O+H]+), a neutral fragment X and its complement Y = M - X.
PARENT = "C10H13NO4"
X_FRAG = "C7H6O2"
Y_FRAG = "C3H7NO2"
M_PAR = exact_mass_from_formula(PARENT)
M_X = exact_mass_from_formula(X_FRAG)
M_Y = exact_mass_from_formula(Y_FRAG)


@pytest.fixture(scope="module")
def pack_paths(tmp_path_factory) -> dict[str, Path]:
    return write_pack(tmp_path_factory.mktemp("mv_rxn_pack"))


# --------------------------------------------------------------------------------------------- helpers
def _joint_ref():
    """The MA-1A-Joint `multiview`, `model` and `scorer` modules, each importing only the others of the same commit."""
    mv = _module_at(JOINT_COMMIT, "_jref_multiview", "pipeline/subformula_ranker/multiview.py")
    model = _module_at(JOINT_COMMIT, "_jref_model", "pipeline/subformula_ranker/model.py",
                       {"from pipeline.subformula_ranker.multiview import": "from _jref_multiview import"})
    scorer = _module_at(JOINT_COMMIT, "_jref_scorer", "pipeline/subformula_ranker/scorer.py",
                        {"from pipeline.subformula_ranker.model import": "from _jref_model import"})
    return mv, model, scorer


def _ma0b():
    return _module_at(MA0B_COMMIT, "_ma0b_chemistry", "pipeline/results/w15_ma0b_hygiene/chemistry.py")


def _rxn(**over) -> SubformulaRankerModel:
    return _perturb_new_modules(_tiny(**{**RXN_FLAGS, **over}))


def _spec_batch(recs, form: str, tok_cfg: TokenizerConfig = TOK16) -> dict[str, torch.Tensor]:
    """Scorer-style records -> one flat spec batch with the chemistry keys (independent of the scorer's code)."""
    toks = [tokenize_spectrum(r["mzs"], r["intensities"], r["precursor_mz"], form, r["adduct"], cfg=tok_cfg) for r in recs]
    sb = {k: torch.from_numpy(np.stack([t[k] for t in toks])) for k in MVD.SPEC_KEYS + MVD.RXN_SPEC_KEYS}
    sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32)
    sb["adduct_id"] = torch.tensor([encode_adduct_id(r["adduct"]) for r in recs])
    sb["polarity_id"] = torch.tensor([encode_polarity_id(r["adduct"]) for r in recs])
    ces = [parse_collision_energy(r["collision_energy_ev"]) for r in recs]
    sb["energy_vec"] = torch.from_numpy(np.stack([encode_energy_vec(c[0]) for c in ces]))
    sb["is_stepped_ce"] = torch.tensor([c[1] for c in ces])
    return sb


def _cat_spec(sbs) -> dict[str, torch.Tensor]:
    return {k: torch.cat([s[k] for s in sbs], dim=0) for k in sbs[0]}


def _rec(adduct: str, mzs, ce=20.0, pmz=None, intens=None) -> dict:
    mzs = np.asarray(mzs, dtype=np.float64)
    it = np.linspace(1.0, 0.3, len(mzs)) if intens is None else np.asarray(intens, dtype=np.float64)
    return {"mzs": mzs, "intensities": it, "precursor_mz": M_PAR + T.ADDUCT_MASS_SHIFTS[adduct] if pmz is None else pmz,
            "adduct": adduct, "collision_energy_ev": ce}


def _chem_records() -> list[dict]:
    """Four views of PARENT whose peaks carry real, mutually related chemistry (fragments, complements, precursors)."""
    return [
        _rec("[M+H]+", [M_X + T.PROTON, M_Y + T.PROTON, 105.0335, M_PAR + T.PROTON], ce=20.0),
        _rec("[M-H]-", [M_X - T.PROTON, M_Y - T.PROTON, M_PAR - T.PROTON], ce=40.0),
        _rec("[M+Na]+", [M_X + T.NA_ION, M_X + T.PROTON, M_PAR + T.NA_ION], ce=None),
        _rec("[M+NH4]+", [M_X + T.NH4_ION, M_X + T.PROTON, M_PAR + T.NH4_ION], ce="10-30-50"),
    ]


def _features(recs, form: str = PARENT, weights: str = "uniform") -> tuple[torch.Tensor, dict]:
    """`rxn_pair_features` on one molecule; returns `(feats (L, L, 12), batch)` with `batch["idx"](v, mz)` the token."""
    sb = _spec_batch(recs, form)
    v_n, p_n = sb["peak_mask"].shape[0], sb["peak_mask"].shape[1]
    cv = sb["cand_valid"].float()
    w = cv / cv.sum(-1, keepdim=True).clamp(min=1.0) if weights == "uniform" else torch.rand(cv.shape) * cv
    sy = compute_sy_features(sb)
    g = lambda t: t.unsqueeze(0)  # noqa: E731
    feats = rxn_pair_features(
        peak_mz=g(sb["peak_mz"]), peak_rel_inten=g(sb["peak_rel_inten"]), peak_mask=g(sb["peak_mask"]),
        view_mask=torch.ones(1, v_n, dtype=torch.bool), assigned_flag=g(sb["assigned_flag"]),
        cand_counts=g(sb["cand_counts"]), cand_valid=g(sb["cand_valid"]), cand_tier=g(sb["cand_tier"]),
        cand_weights=g(w), adduct_id=g(sb["adduct_id"]), polarity_id=g(sb["polarity_id"]),
        precursor_mz=g(sb["precursor_mz"]), parent_counts=g(sb["parent_counts"]), ce_norm=g(sy[:, 3]),
        ce_unknown=g(sy[:, 4]), is_stepped=g(sb["is_stepped_ce"]),
    )[0]

    def idx(v: int, mz: float) -> int:
        pm = sb["peak_mz"][v].double()
        p = int(torch.argmin((pm - mz).abs() + (~sb["peak_mask"][v]).double() * 1e9))
        assert abs(float(pm[p]) - mz) < 1e-3, (v, mz)
        return v * p_n + p

    sb["idx"] = idx
    sb["weights"] = w
    return feats, sb


def _neutral_set(sb, v: int, mz: float) -> set[tuple[int, ...]]:
    p = sb["idx"](v, mz) % sb["peak_mask"].shape[1]
    ta = vocab_to_tok_adduct(sb["adduct_id"])
    neu, ok = ion_to_neutral_cand_counts(sb["cand_counts"], sb["cand_tier"], ta, sb["peak_mz"], sb["parent_counts"])
    return {tuple(int(round(x)) for x in neu[v, p, k].tolist()) for k in range(neu.shape[2]) if bool(ok[v, p, k])}


def _counts(formula: str) -> tuple[int, ...]:
    pc = T.formula_to_parent_counts(formula)
    return tuple(int(pc[list(T.ELEMENTS).index(el)]) for el in T.SUBFORMULA_ELEMENT_ORDER)


ADDUCT_CARRIER_PROTON_FORM = {T.NH4_ION: "NH3", T.HCOO_ION: "CH2O2", T.CL_ION: "HCl"}


def _expected_neutral(frag: str, carrier: float, parent: str = PARENT) -> tuple[int, ...]:
    """The documented reading of `frag` carried by `carrier`: an NH4+ / HCOO- / Cl- carried ion has the same formula as
    the protonated / deprotonated `frag + NH3 / CH2O2 / HCl`; that reading wins when it is a sub-formula of the parent."""
    f = np.array(_counts(frag))
    if carrier in ADDUCT_CARRIER_PROTON_FORM:
        alt = f + np.array(_counts(ADDUCT_CARRIER_PROTON_FORM[carrier]))
        if (alt <= np.array(_counts(parent))).all():
            return tuple(int(x) for x in alt)
    return tuple(int(x) for x in f)


def _with_rxn_assigned_peaks(bt: dict) -> dict:
    """Give the first views real candidate rows (copied from the synthetic samples, tier 0 = even-electron) so the
    assignment-marginalized channels and the candidate softmax are exercised."""
    sb = bt["spec_batch"]
    syn = collate_w13c1_batch(make_synthetic_smoke_samples(6, tok_cfg=TOK16))["spec_batch"]
    n = min(6, sb["peak_mask"].shape[0])
    for k in ("cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag", "peak_mz"):
        sb[k][:n] = syn[k][:n]
    sb["peak_mask"][:n] = syn["peak_mask"][:n]
    one = sb["cand_valid"][..., 0] & ~sb["cand_valid"][..., 1]
    sb["cand_valid"][..., 1] |= one
    sb["cand_counts"][..., 1, :][one] = sb["cand_counts"][..., 0, :][one]
    sb["cand_feats"][..., 1, :][one] = sb["cand_feats"][..., 0, :][one]
    sb["cand_ppm"][..., 1][one] = sb["cand_ppm"][..., 0][one] + 4.0
    sb["cand_feats"][..., 1, 11][one] = sb["cand_feats"][..., 0, 11][one] + 4.0
    sb["cand_tier"] = torch.where(sb["cand_valid"], torch.zeros_like(sb["cand_tier"]), torch.full_like(sb["cand_tier"], -1))
    # the same peak m/z in the first two views (so the same-carrier kernel fires across views)
    sb["peak_mz"][1, :4] = sb["peak_mz"][0, :4]
    sb["peak_mask"][1, :4] = True
    return bt


def _rxn_batch(model: SubformulaRankerModel, recs_per_mol, forms, cands):
    sb = _cat_spec([_spec_batch(recs_per_mol[i], forms[i], model.tokenizer_cfg) for i in range(len(forms))])
    sizes = [len(r) for r in recs_per_mol]
    v_max = max(sizes)
    vi = torch.full((len(sizes), v_max), -1, dtype=torch.long)
    j = 0
    for gi, n in enumerate(sizes):
        vi[gi, :n] = torch.arange(j, j + n)
        j += n
    g_n = len(sizes)
    return {
        "spec_batch": sb, "view_index": vi, "view_mask": vi >= 0,
        "view_group": torch.tensor([gi for gi, n in enumerate(sizes) for _ in range(n)]),
        "cand_graphs": collate_compact_graphs([featurize_compact_graph(s, canonicalized=False, strip_stereo=False, fp16_x=True)
                                               for s in cands]),
        "fp_targets": torch.zeros(g_n, FP_TOTAL_BITS), "pos_cand_idx": torch.arange(g_n),
        "hn_cand_idx": torch.full((g_n, 1), g_n), "hn_valid": torch.ones(g_n, 1, dtype=torch.bool),
        "mol_indices": torch.arange(100, 100 + g_n), "cand_mol_indices": torch.arange(100, 100 + len(cands)),
    }


# --------------------------------------------------------------------------------------------- 1. legacy parity
@pytest.mark.parametrize("which", ["v2", "lite", "joint"])
def test_flag_off_bit_exact_vs_ma1a_joint_model_loss_and_scorer(which, tmp_path, pack_paths) -> None:
    ref_mv, ref_model, ref_scorer = _joint_ref()
    flags = {"v2": {}, "lite": LITE_FLAGS, "joint": JOINT_FLAGS}[which]
    torch.manual_seed(3)
    ref = ref_model.SubformulaRankerModel(cfg=ref_model.SubformulaRankerConfig(**TINY_CFG, **flags), graphormer_args=TINY_G,
                                          tokenizer_cfg=TOK16)
    with torch.no_grad():
        for mod in (getattr(ref, "cross_view_fusion", None), getattr(ref, "view_quality_pooler", None),
                    ref.spec_encoder.conditioner.sy_proj):
            for p in ([] if mod is None else mod.parameters()):
                p.add_(torch.randn_like(p) * 0.3)
    ckpt = ref.save(tmp_path / f"{which}.pt")
    new, _ = SubformulaRankerModel.load(ckpt)
    old, _ = ref_model.SubformulaRankerModel.load(ckpt)
    assert not new.cfg.use_rxn_pair_bias
    assert new.cross_view_fusion is None or new.cross_view_fusion.rxn_pair_mlp is None
    assert list(new.state_dict()) == list(old.state_dict())
    assert sorted(new.module_groups()) == sorted(old.module_groups())

    new.eval(); old.eval()
    b = collate_w13c1_batch(make_synthetic_smoke_samples(6, tok_cfg=new.tokenizer_cfg))
    with torch.no_grad():
        a, c = new.encode_spectra(b["spec_batch"]), old.encode_spectra(b["spec_batch"])
    assert set(a) == set(c)
    for k in c:
        assert float((a[k].float() - c[k].float()).abs().max()) == 0.0, k

    # the multi-view objective on a pack batch that now also carries `cand_tier` / `parent_counts`
    bt = _with_rxn_assigned_peaks(_mv_batch_with_unknowns(_load(pack_paths)))
    assert set(MVD.RXN_SPEC_KEYS) <= set(bt["spec_batch"])
    new.train(); old.train()
    torch.manual_seed(5)
    la = multiview_loss(new, bt, bank=MolIdMemoryBank(8), cls_bank=ClsMemoryBank(8))
    torch.manual_seed(5)
    lb = ref_mv.multiview_loss(old, bt, bank=ref_mv.MolIdMemoryBank(8), cls_bank=ref_mv.ClsMemoryBank(8))
    assert set(la) == set(lb)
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
    smis = SMILES[:6]
    spectra = {0: _chem_records()[:2], 1: _chem_records()}
    outs = []
    for cls in (SubformulaRankerScorer, ref_scorer.SubformulaRankerScorer):
        extra = {"bit_exact": True} if cls is SubformulaRankerScorer else {}
        sc = cls(ckpt, device="cpu", use_amp=False, spec_batch_size=3, **extra)
        outs.append(sc.score_shortlist(mol_short=np.array([0, 0, 0, 1, 1, 1]), smiles_short=smis, mol_spectra=spectra,
                                       n_mol=2, mol_formulas={0: _formula(smis[0]), 1: _formula(smis[3])}))
    for k in outs[1]:
        assert np.array_equal(outs[0][k], outs[1][k], equal_nan=True), k


def test_tokenizer_keeps_every_output_and_adds_parent_counts_in_subformula_order() -> None:
    old_tok = _module_at(JOINT_COMMIT, "_jref_tokenizer", "pipeline/subformula_ranker/tokenizer.py")
    rng = np.random.default_rng(1)
    for form, add in (("C2H6O", "[M+H]+"), ("C10H13NO4", "[M-H]-"), ("C2H7NO3S", "[M+Na]+"), ("C9H8ClNO2", "[M+Cl]-")):
        mz = np.sort(rng.uniform(20, 200, 12))
        it = rng.uniform(0.1, 1, 12)
        pmz = exact_mass_from_formula(form) + T.ADDUCT_MASS_SHIFTS[add]
        new = tokenize_spectrum(mz, it, pmz, form, add, cfg=TOK16)
        old = old_tok.tokenize_spectrum(mz, it, pmz, form, add, cfg=old_tok.TokenizerConfig(max_peaks=16))
        assert set(new) == set(old) | {"parent_counts"}
        for k in old:
            assert np.array_equal(new[k], old[k]), (form, k)
        assert new["parent_counts"].dtype == np.float32 and new["parent_counts"].shape == (10,)
    # explicit element order (C, H, O, N, P, S, F, Cl, Br, I): not formula.rules.ELEMENTS (C, H, N, O, ...)
    pc = lambda f: tokenize_spectrum([50.0], [1.0], 100.0, f, "[M+H]+", cfg=TOK16)["parent_counts"].astype(int).tolist()  # noqa: E731
    assert T.SUBFORMULA_ELEMENT_ORDER[:4] == ("C", "H", "O", "N") and tuple(T.ELEMENTS[:4]) == ("C", "H", "N", "O")
    assert pc("C2H6O") == [2, 6, 1, 0, 0, 0, 0, 0, 0, 0]          # ethanol
    assert pc("C2H5NO2") == [2, 5, 2, 1, 0, 0, 0, 0, 0, 0]        # glycine: O = 2, N = 1
    assert pc("C5H5N5O") == [5, 5, 1, 5, 0, 0, 0, 0, 0, 0]        # guanine: O = 1, N = 5
    assert pc("C2H7NO3S") == [2, 7, 3, 1, 0, 1, 0, 0, 0, 0]       # taurine
    assert pc("C3H5BrClFINOPS") == [3, 5, 1, 1, 1, 1, 1, 1, 1, 1]
    # the same order as the candidate counts: an [M+H]+ precursor peak's best candidate is the protonated parent
    tok = tokenize_spectrum([exact_mass_from_formula("C2H5NO2") + T.PROTON], [1.0], 76.04, "C2H5NO2", "[M+H]+", cfg=TOK16)
    assert tok["cand_counts"][0, 0].astype(int).tolist() == [2, 6, 2, 1, 0, 0, 0, 0, 0, 0]


def test_vocab_to_tokenizer_adduct_lookup() -> None:
    """`spec_batch["adduct_id"]` holds `featurise.ADDUCT_VOCAB` ids, which are NOT the tokenizer's `ADDUCT_LIST` ids."""
    vocab_ids = torch.tensor([encode_adduct_id(a) for a in T.ADDUCT_LIST])
    assert vocab_to_tok_adduct(vocab_ids).tolist() == list(range(10))
    assert vocab_ids.tolist() != list(range(10))  # e.g. [M+Na]+ is vocab 4 but tokenizer 1: a raw id would be wrong
    assert encode_adduct_id("[M+Na]+") == 4 and T.ADDUCT_TO_ID["[M+Na]+"] == 1
    others = torch.tensor([ADDUCT_VOCAB.index(a) for a in ("unknown", "[M+Li]+", "[2M+H]+", "[M+Br]-")] + [-1, 999])
    assert vocab_to_tok_adduct(others).tolist() == [-1] * 6
    assert len(MV.VOCAB_TO_TOK_ADDUCT) == len(ADDUCT_VOCAB)
    assert MVD.RXN_SPEC_KEYS == MV.RXN_SPEC_KEYS == SC._RXN_SPEC_ARRAY_KEYS


def test_chemistry_tables_match_ma0b_module() -> None:
    ma0b = _ma0b()
    assert set(ma0b.CARRIERS) == set(T.ADDUCT_LIST) == set(RXN_CARRIERS)
    for a in T.ADDUCT_LIST:
        assert RXN_CARRIERS[a] == tuple(ma0b.CARRIERS[a]), a
    assert MV.DEHYD_WATERS == ma0b.DEHYD
    m1 = np.array([50.0, 150.0, 300.0, 300.0, 812.3], dtype=np.float64)
    m2 = np.array([49.0, 150.002, 300.01123, 280.0, 812.31], dtype=np.float64)
    sig = torch.clamp(MV.SIGMA_PPM * torch.maximum(torch.tensor(m1), torch.tensor(m2)), min=MV.SIGMA_FLOOR_DA)
    assert np.allclose(sig.numpy(), ma0b.tolerance(m1, m2), rtol=0, atol=1e-12)
    for target in (0.0, T.NA_ION - T.PROTON, 2 * T.PROTON):
        ref = ma0b.kernel(m1, m2 - target, target, dtype=np.float64)
        mine = MV._gauss(torch.tensor(m1)[:, None] - torch.tensor(m2 - target)[None, :] - target,
                         torch.clamp(MV.SIGMA_PPM * torch.maximum(torch.tensor(m1)[:, None], torch.tensor(m2 - target)[None, :]),
                                     min=MV.SIGMA_FLOOR_DA))
        assert np.allclose(mine.numpy(), ref, rtol=0, atol=1e-9)


# --------------------------------------------------------------------------------------------- 2. ion -> neutral
@pytest.mark.parametrize("adduct", T.ADDUCT_LIST)
def test_ion_to_neutral_all_ten_adducts_mass_consistent_and_ma0b_crosscheck(adduct) -> None:
    """Every converted candidate is a non-negative sub-formula of the (dehydrated) parent and `mass + carrier` lands on
    its peak for one of the adduct's carriers; each planted neutral fragment is recovered; MA-0B's enumeration (its own
    carriers and parent bound) contains every converted neutral of the planted peaks."""
    ma0b = _ma0b()
    n_w = MV.DEHYD_WATERS.get(adduct, 0)
    par = np.array(_counts(PARENT))
    par[1] -= 2 * n_w
    par[2] -= n_w
    frags = ["C7H6O2", "C6H6O", "C4H5NO", "C3H7NO2", "C7H5O2"]  # the last one is odd-electron (radical, tier 2)
    peaks = [(f, c, exact_mass_from_formula(f) + c) for f in frags for c in RXN_CARRIERS[adduct]
             if all(np.array(_counts(f)) <= par)]
    mzs = np.array(sorted(p[2] for p in peaks))
    tok = tokenize_spectrum(mzs, np.ones(len(mzs)), M_PAR + T.ADDUCT_MASS_SHIFTS[adduct], PARENT, adduct, cfg=TOK16)
    ta = torch.tensor([T.ADDUCT_TO_ID[adduct]])
    neu, ok = ion_to_neutral_cand_counts(torch.from_numpy(tok["cand_counts"])[None], torch.from_numpy(tok["cand_tier"])[None],
                                         ta, torch.from_numpy(tok["peak_mz"])[None], torch.from_numpy(tok["parent_counts"])[None])
    neu, ok = neu[0].round().long().numpy(), ok[0].numpy()
    assert np.array_equal(ok, tok["cand_valid"])  # every tokenizer candidate converts
    em = np.array(MV._ELEM_MASS)
    for p in range(len(mzs)):
        tol = max(0.002, 15e-6 * mzs[p])
        for k in np.nonzero(ok[p])[0]:
            assert (neu[p, k] >= 0).all() and (neu[p, k] <= par).all(), (p, k, neu[p, k])
            m = float(neu[p, k] @ em)
            assert min(abs(m + c - mzs[p]) for c in RXN_CARRIERS[adduct]) <= tol + 1e-6, (p, k, neu[p, k])
    tok_mz = tok["peak_mz"].astype(np.float64)
    for f, c, mz in peaks:
        p = int(np.argmin(np.abs(tok_mz - mz)))
        found = {tuple(neu[p, k]) for k in np.nonzero(ok[p])[0]}
        assert _expected_neutral(f, c) in found or ok[p].sum() == 4, (f, c, found)
    # MA-0B enumerates neutral fragments directly (zero ion additions) per carrier, against the reduced parent
    for p in range(len(mzs)):
        ref: set[tuple[int, ...]] = set()
        args = [int(x) for x in T.formula_to_parent_counts(PARENT)]
        args[1] -= 2 * n_w
        args[3] -= n_w
        for carrier in ma0b.CARRIERS[adduct]:
            keys = np.empty(T.MAX_CANDS_PER_PEAK, np.uint64)
            buf = (np.empty(T.MAX_CANDS_PER_PEAK, np.int8), np.empty(T.MAX_CANDS_PER_PEAK, np.float64),
                   np.empty(T.MAX_CANDS_PER_PEAK, np.int32))
            n = T._enum_channel_into_buf(float(mzs[p]), max(.003, 15e-6 * float(mzs[p])), float(carrier), *args,
                                         0, 0, 0, 0, 0, 0, 0, 1, 0, 2, -1, -1, keys, *buf, 0)
            row = np.empty(10, np.int32)
            for i in range(n):
                T._unpack_ion_key_into(keys[i], row)
                ref.add(tuple(int(x) for x in row))
        for k in np.nonzero(ok[p])[0]:
            assert tuple(neu[p, k]) in ref, (adduct, p, neu[p, k])


def test_ion_to_neutral_metal_radical_needs_the_mass_residual() -> None:
    """An odd-electron fragment carried by Na+ is tier 2, like an odd-electron protonated one: only the m/z residual
    tells them apart. The residual rule keeps the Na-carried radical as is (a tier-only rule would remove one H)."""
    rad = "C7H5O2"
    mz = exact_mass_from_formula(rad) + T.NA_ION
    tok = tokenize_spectrum([mz], [1.0], M_PAR + T.NA_ION, PARENT, "[M+Na]+", cfg=TOK16)
    k = [i for i in range(4) if tok["cand_valid"][0, i] and tuple(tok["cand_counts"][0, i].astype(int)) == _counts(rad)]
    assert k and int(tok["cand_tier"][0, k[0]]) == 2
    cc, ct = torch.from_numpy(tok["cand_counts"])[None], torch.from_numpy(tok["cand_tier"])[None]
    ta = torch.tensor([T.ADDUCT_TO_ID["[M+Na]+"]])
    with_mz, _ = ion_to_neutral_cand_counts(cc, ct, ta, torch.from_numpy(tok["peak_mz"])[None])
    tier_only, _ = ion_to_neutral_cand_counts(cc, ct, ta)
    assert tuple(with_mz[0, 0, k[0]].long().tolist()) == _counts(rad)
    assert int(tier_only[0, 0, k[0], 1]) == 4  # documented fallback without m/z
    # and the same radical matches exactly across [M+Na]+ (metal) and [M+H]+ (proton) views
    feats, sb = _features([_rec("[M+Na]+", [mz]), _rec("[M+H]+", [exact_mass_from_formula(rad) + T.PROTON])])
    i, j = sb["idx"](0, mz), sb["idx"](1, exact_mass_from_formula(rad) + T.PROTON)
    assert float(feats[i, j, F["marg_exact_neutral_frag"]]) > 0.2


def test_marginalized_channels_equal_dense_reference() -> None:
    """The (K x K) accumulation loop equals the dense definition sum_{a,b} p_ia p_jb 1[...] on random candidates."""
    g = torch.Generator().manual_seed(0)
    g_n, v_n, p_n, k_n = 2, 3, 5, 4
    par = torch.tensor([3, 8, 2, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    counts = torch.zeros(g_n, v_n, p_n, k_n, 10)
    counts[..., 0] = torch.randint(0, 4, (g_n, v_n, p_n, k_n), generator=g).float()
    counts[..., 2] = torch.randint(0, 3, (g_n, v_n, p_n, k_n), generator=g).float()
    counts[..., 3] = torch.randint(0, 2, (g_n, v_n, p_n, k_n), generator=g).float()
    counts[..., 1] = torch.randint(1, 7, (g_n, v_n, p_n, k_n), generator=g).float()
    cv = torch.rand(g_n, v_n, p_n, k_n, generator=g) > 0.3
    tier = torch.where(cv, torch.zeros_like(cv, dtype=torch.int8), torch.full_like(cv, -1, dtype=torch.int8))
    w = torch.rand(g_n, v_n, p_n, k_n, generator=g) * cv
    adds = torch.tensor([[encode_adduct_id("[M+H]+"), encode_adduct_id("[M-H]-"), encode_adduct_id("[M+H]+")]] * g_n)
    pol = torch.tensor([[1, 0, 1]] * g_n)
    mz = torch.rand(g_n, v_n, p_n, generator=g) * 100 + 50
    feats = rxn_pair_features(
        peak_mz=mz, peak_rel_inten=torch.rand(g_n, v_n, p_n, generator=g), peak_mask=torch.ones(g_n, v_n, p_n, dtype=torch.bool),
        view_mask=torch.ones(g_n, v_n, dtype=torch.bool), assigned_flag=torch.ones(g_n, v_n, p_n), cand_counts=counts,
        cand_valid=cv, cand_tier=tier, cand_weights=w, adduct_id=adds, polarity_id=pol, precursor_mz=torch.full((g_n, v_n), 200.0),
        parent_counts=par.expand(g_n, v_n, 10), ce_norm=torch.zeros(g_n, v_n), ce_unknown=torch.ones(g_n, v_n),
        is_stepped=torch.zeros(g_n, v_n))
    neu, ok = ion_to_neutral_cand_counts(counts, tier, vocab_to_tok_adduct(adds), mz, par.expand(g_n, v_n, 10))
    nl = neu.round().long().reshape(g_n, v_n * p_n, k_n, 10)
    pr = (w * ok * cv).reshape(g_n, v_n * p_n, k_n)
    hv = list(MV._HEAVY_IDX)
    ref = torch.zeros(g_n, v_n * p_n, v_n * p_n, 3)
    pos = [1, 0, 1]
    for gi in range(g_n):
        for i in range(v_n * p_n):
            for j in range(v_n * p_n):
                if i // p_n == j // p_n:
                    continue
                for a in range(k_n):
                    for b in range(k_n):
                        fa, fb, pab = nl[gi, i, a], nl[gi, j, b], float(pr[gi, i, a] * pr[gi, j, b])
                        dh = abs(int(fa[1]) - int(fb[1]))
                        same_heavy = bool((fa[hv] == fb[hv]).all())
                        ref[gi, i, j, 0] += pab * (same_heavy and dh == 0)
                        ref[gi, i, j, 1] += pab * (same_heavy and dh in (1, 2))
                        comp = bool((fa[hv] + fb[hv] == par.long()[hv]).all()) and abs(int(fa[1] + fb[1]) - 8) <= 2
                        ref[gi, i, j, 2] += pab * (comp and pos[i // p_n] != pos[j // p_n])
    got = feats[..., [F["marg_exact_neutral_frag"], F["marg_h_rearr_neutral_frag"], F["marg_comp_cleavage"]]]
    assert float(ref.abs().sum()) > 0 and float(ref[..., 2].abs().sum()) > 0
    assert torch.allclose(got, ref, atol=1e-6)


def test_pack_heavy_key_exact_and_overflow_safe() -> None:
    c = torch.tensor([[127, 0, 63, 63, 63, 63, 63, 63, 63, 63], [127, 99, 63, 63, 63, 63, 63, 63, 63, 62],
                      [128, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 64, 0, 0, 0, 0, 0, 0, 0], [1, 0, -1, 0, 0, 0, 0, 0, 0, 0],
                      [0, 5, 0, 1, 0, 0, 0, 0, 0, 0], [0, 7, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    key, ok = pack_heavy_key(c)
    assert ok.tolist() == [True, True, False, False, False, True, True]
    assert int(key[0]) == (1 << 55) - 1 and int(key[0]) != int(key[1])
    assert int(key[5]) != int(key[6])  # N1 vs O1 (H ignored by the heavy key)
    rng = np.random.default_rng(0)
    a = torch.from_numpy(rng.integers(0, 4, (4000, 10))).float()
    ka, _ = pack_heavy_key(a)
    heavy = a[:, list(MV._HEAVY_IDX)]
    eq_key = ka[:, None] == ka[None, :]
    eq_cnt = (heavy[:, None, :] == heavy[None, :, :]).all(-1)
    assert torch.equal(eq_key, eq_cnt)


# --------------------------------------------------------------------------------------------- 3. the 12 channels
@pytest.mark.parametrize("adduct", T.ADDUCT_LIST)
def test_all_twelve_channels_for_every_adduct(adduct) -> None:
    """View 0: the adduct under test (fragment X on each of its carriers + its precursor); view 1: [M+H]+ (X, Y and
    precursor); view 2: [M-H]- (X, Y and precursor). Y = M - X is X's complement."""
    pos = adduct.endswith("+")
    dehyd = adduct in MV.DEHYD_WATERS
    x_peaks = [M_X + c for c in RXN_CARRIERS[adduct]]
    prec = M_PAR + T.ADDUCT_MASS_SHIFTS[adduct]
    recs = [_rec(adduct, x_peaks + [prec], ce=20.0),
            _rec("[M+H]+", [M_X + T.PROTON, M_Y + T.PROTON, M_PAR + T.PROTON], ce=30.0),
            _rec("[M-H]-", [M_X - T.PROTON, M_Y - T.PROTON, M_PAR - T.PROTON], ce=40.0)]
    feats, sb = _features(recs)
    assert torch.isfinite(feats).all()
    assert torch.allclose(feats, feats.transpose(0, 1), atol=1e-6)  # every channel is symmetric in (i, j)
    p_h, p_n = sb["idx"](1, M_PAR + T.PROTON), sb["idx"](2, M_PAR - T.PROTON)
    p_a = sb["idx"](0, prec)
    same_pol_base = p_h if pos else p_n
    hi = lambda i, j, name: float(feats[i, j, F[name]])  # noqa: E731

    # 1-3: every carrier's X peak is assigned and matches X of both reference views exactly (neutral X)
    for c, mz in zip(RXN_CARRIERS[adduct], x_peaks):
        i = sb["idx"](0, mz)
        reads_as_x = _expected_neutral(X_FRAG, c) == _counts(X_FRAG)
        assert _expected_neutral(X_FRAG, c) in _neutral_set(sb, 0, mz), (adduct, mz)
        assert hi(i, sb["idx"](1, M_X + T.PROTON), "both_asgn_prob") == 1.0
        for v, ref in ((1, M_X + T.PROTON), (2, M_X - T.PROTON)):
            if reads_as_x:
                assert hi(i, sb["idx"](v, ref), "marg_exact_neutral_frag") > 0.05, (adduct, mz, v)
            elif (v == 1) == pos:  # an adduct-carried X vs the same-polarity protonated / deprotonated X
                assert hi(i, sb["idx"](v, ref), "k_neutral_adduct_exchange") > 0.99, (adduct, mz, v)
        # 4 + 10: complementary cleavage against the opposite-polarity view's Y peak (masked for dehydrated views)
        opp_y = sb["idx"](2, M_Y - T.PROTON) if pos else sb["idx"](1, M_Y + T.PROTON)
        if dehyd:
            assert hi(i, opp_y, "marg_comp_cleavage") == 0.0 and hi(i, opp_y, "k_comp_cleavage_carrier_aware") == 0.0
        else:
            if reads_as_x:
                assert hi(i, opp_y, "marg_comp_cleavage") > 0.05, (adduct, mz)
            assert hi(i, opp_y, "k_comp_cleavage_carrier_aware") > 0.99, (adduct, mz)
    # 5: same carrier, 0 Da (the X+H peak of view 0 and view 1 for proton-carrier positive adducts)
    if pos and T.PROTON in RXN_CARRIERS[adduct]:
        assert hi(sb["idx"](0, M_X + T.PROTON), sb["idx"](1, M_X + T.PROTON), "k_same_carrier_0da") > 0.99
    # 6: 2H between the [M+H]+ and [M-H]- views (fragments and precursors), never within one polarity
    assert hi(p_h, p_n, "k_pos_neg_2h") > 0.99 and hi(sb["idx"](1, M_X + T.PROTON), sb["idx"](2, M_X - T.PROTON), "k_pos_neg_2h") > 0.99
    assert float(feats[:, :, F["k_pos_neg_2h"]][sb["idx"](1, M_Y + T.PROTON), p_h]) == 0.0  # same view
    # 7-9: precursor-level carrier exchange / dehydration against the same-polarity base precursor
    expect = {"k_metal_exchange": adduct in MV.METAL_SHIFTS,
              "k_neutral_adduct_exchange": adduct in MV.NEUTRAL_ADDUCT_SHIFTS, "k_dehyd_shift": dehyd}
    for name, on in expect.items():
        val = hi(p_a, same_pol_base, name)
        assert (val > 0.99) if on else (val == 0.0), (adduct, name, val)
        assert hi(p_a, p_n if pos else p_h, name) == 0.0  # opposite polarity: never
    # 11: CE contrast needs the same adduct; 12: salience is the strongest evidence times an intensity factor
    assert float(feats[..., F["inten_contrast_multice"]].abs().max()) == 0.0
    ev = feats[..., [F[n] for n in RXN_FEATURE_NAMES[1:10]]].amax(-1)
    li = torch.log(sb["peak_rel_inten"].reshape(-1).float() + 1e-3)
    sal = ev * torch.tanh(0.25 * (li[:, None] + li[None, :]) + 1.0)
    pm = sb["peak_mask"].reshape(-1)
    v_of = torch.arange(3).repeat_interleave(sb["peak_mask"].shape[1])
    cross = pm[:, None] & pm[None, :] & (v_of[:, None] != v_of[None, :])
    assert torch.allclose(feats[..., F["joint_inten_salience"]], sal * cross, atol=1e-6)
    # every channel is exactly zero on same-view and padded pairs
    assert float(feats[~cross].abs().max()) == 0.0


def test_mass_kernels_exact_shifts_and_n2_co_resolution() -> None:
    m = 300.0
    cases = [  # (adducts, (m_i, m_j), channel)
        (("[M+H]+", "[M+H]+"), (m, m), "k_same_carrier_0da"),                  # + 0.01123 below: N2 vs CO at m/z 300
        (("[M+H]+", "[M-H]-"), (m, m - 2.014553), "k_pos_neg_2h"),
        (("[M+Na]+", "[M+H]+"), (m + 21.981945, m), "k_metal_exchange"),
        (("[M+K]+", "[M+NH4]+"), (m + 37.955882, m), "k_metal_exchange"),
        (("[M+NH4]+", "[M+H]+"), (m + 17.026549, m), "k_neutral_adduct_exchange"),
        (("[M+CH2O2-H]-", "[M-H]-"), (m + 46.005479, m), "k_neutral_adduct_exchange"),
        (("[M+Cl]-", "[M-H]-"), (m + 35.976678, m), "k_neutral_adduct_exchange"),
        (("[M+H]+", "[M-H2O+H]+"), (m, m - 18.010565), "k_dehyd_shift"),
        (("[M+H]+", "[M-2H2O+H]+"), (m, m - 2 * 18.010565), "k_dehyd_shift"),
        (("[M-H2O+H]+", "[M-2H2O+H]+"), (m, m - 18.010565), "k_dehyd_shift"),
        (("[M-H]-", "[M-H2O-H]-"), (m, m - 18.010565), "k_dehyd_shift"),
    ]
    for (a, b), (mi, mj), name in cases:
        top = max(mi, mj)
        mi, mj = mi - top + m, mj - top + m  # the heavier peak at m/z 300: sigma = 4.5 mDa
        for autocast in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                exact, sb = _features([_rec(a, [mi]), _rec(b, [mj])])
                n2co, sb2 = _features([_rec(a, [mi]), _rec(b, [mj + 0.01123])])
            assert exact.dtype == torch.float32
            i, j = sb["idx"](0, mi), sb["idx"](1, mj)
            assert float(exact[i, j, F[name]]) > 0.999 and float(exact[j, i, F[name]]) > 0.999, (a, b, name)
            v = float(n2co[sb2["idx"](0, mi), sb2["idx"](1, mj + 0.01123), F[name]])
            assert v < 0.05, (a, b, name, v)  # 0.01123 Da at ~300: sigma 4.5 mDa -> exp(-3.1) = 0.044
    # the 2H kernel is signed (m_pos - m_neg = +2H, never -2H)
    f, sb = _features([_rec("[M+H]+", [m]), _rec("[M-H]-", [m + 2.014553])])
    assert float(f[sb["idx"](0, m), sb["idx"](1, m + 2.014553), F["k_pos_neg_2h"]]) < 1e-6


def test_carrier_aware_complementary_cleavage_and_dehydrated_mask() -> None:
    """[M+Na]+ + [M-H]-: Na-carried X and deprotonated Y sum to M + Na - H; the dehydrated precursor view is masked."""
    i_mz, j_mz = M_X + T.NA_ION, M_Y - T.PROTON
    f, sb = _features([_rec("[M+Na]+", [i_mz]), _rec("[M-H]-", [j_mz])])
    i, j = sb["idx"](0, i_mz), sb["idx"](1, j_mz)
    assert float(f[i, j, F["k_comp_cleavage_carrier_aware"]]) > 0.999
    assert float(f[i, j, F["marg_comp_cleavage"]]) > 0.05
    # without the carrier (assume H+ / H-) the sum misses by 21.98 Da
    f_h, sb_h = _features([_rec("[M+H]+", [i_mz]), _rec("[M-H]-", [j_mz])])
    assert float(f_h[sb_h["idx"](0, i_mz), sb_h["idx"](1, j_mz), F["k_comp_cleavage_carrier_aware"]]) < 1e-6
    # HCOO- carried Y with a protonated X: M + H + HCOO
    f2, sb2 = _features([_rec("[M+H]+", [M_X + T.PROTON]), _rec("[M+CH2O2-H]-", [M_Y + T.HCOO_ION])])
    assert float(f2[sb2["idx"](0, M_X + T.PROTON), sb2["idx"](1, M_Y + T.HCOO_ION), F["k_comp_cleavage_carrier_aware"]]) > 0.999
    for dehyd in ("[M-H2O+H]+", "[M-2H2O+H]+"):
        f3, _ = _features([_rec(dehyd, [M_X + T.PROTON]), _rec("[M-H]-", [j_mz])])
        assert float(f3[..., F["k_comp_cleavage_carrier_aware"]].abs().max()) == 0.0
        assert float(f3[..., F["marg_comp_cleavage"]].abs().max()) == 0.0
    f4, _ = _features([_rec("[M+H]+", [M_X + T.PROTON]), _rec("[M-H2O-H]-", [M_Y - T.PROTON])])
    assert float(f4[..., F["k_comp_cleavage_carrier_aware"]].abs().max()) == 0.0


def test_h_rearrangement_and_marginalized_exact_match_values() -> None:
    """X+H (pos) vs (X+H)-H (neg): same heavy atoms, one H apart -> H-rearrangement, not an exact match; the exact
    match equals the product of the two candidates' softmax weights."""
    f, sb = _features([_rec("[M+H]+", [M_X + T.PROTON]), _rec("[M-H]-", [exact_mass_from_formula("C7H8O2") - T.PROTON])],
                      weights="random")
    i, j = sb["idx"](0, M_X + T.PROTON), sb["idx"](1, exact_mass_from_formula("C7H8O2") - T.PROTON)
    assert float(f[i, j, F["marg_h_rearr_neutral_frag"]]) > 0.0 and float(f[i, j, F["marg_exact_neutral_frag"]]) == 0.0
    f2, sb2 = _features([_rec("[M+H]+", [M_X + T.PROTON]), _rec("[M+Na]+", [M_X + T.NA_ION])], weights="random")
    i, j = sb2["idx"](0, M_X + T.PROTON), sb2["idx"](1, M_X + T.NA_ION)
    ta = vocab_to_tok_adduct(sb2["adduct_id"])
    neu, ok = ion_to_neutral_cand_counts(sb2["cand_counts"], sb2["cand_tier"], ta, sb2["peak_mz"], sb2["parent_counts"])
    p_n = sb2["peak_mask"].shape[1]
    pi, pj = i % p_n, j % p_n
    w = sb2["weights"]
    want = sum(float(w[0, pi, a] * w[1, pj, b]) for a in range(4) for b in range(4)
               if ok[0, pi, a] and ok[1, pj, b] and torch.equal(neu[0, pi, a], neu[1, pj, b]))
    assert want > 0 and abs(float(f2[i, j, F["marg_exact_neutral_frag"]]) - want) < 1e-6


def test_multi_ce_intensity_contrast_signed_and_masked() -> None:
    mz = [M_X + T.PROTON, M_Y + T.PROTON]

    def contrast(ce0, ce1, add1="[M+H]+", i0=(1.0, 0.2), i1=(0.25, 0.9)):
        f, sb = _features([_rec("[M+H]+", mz, ce=ce0, intens=i0), _rec(add1, mz, ce=ce1, intens=i1)])
        return f[sb["idx"](0, mz[0]), sb["idx"](1, mz[0]), F["inten_contrast_multice"]], f, sb

    v, f, sb = contrast(20.0, 40.0)
    i_rel = [float(sb["peak_rel_inten"][v_][int(torch.argmin((sb["peak_mz"][v_] - mz[0]).abs()))]) for v_ in (0, 1)]
    assert abs(i_rel[0] - 1.0) < 1e-6 and abs(i_rel[1] - 0.25 / 0.9) < 1e-6  # base-peak normalised by the tokenizer
    want = np.tanh(0.5 * (np.log(i_rel[0] + 1e-3) - np.log(i_rel[1] + 1e-3))) * -1.0  # sign(CE_i - CE_j) = sign(20 - 40)
    assert abs(float(v) - want * float(f[sb["idx"](0, mz[0]), sb["idx"](1, mz[0]), F["k_same_carrier_0da"]])) < 1e-5
    assert float(v) < 0
    assert abs(float(f[sb["idx"](1, mz[0]), sb["idx"](0, mz[0]), F["inten_contrast_multice"]]) - float(v)) < 1e-6
    v_swap, _, _ = contrast(40.0, 20.0)
    assert abs(float(v_swap) + float(v)) < 1e-6  # swapping the CEs flips the sign
    for ce0, ce1, add1 in ((20.0, "10-30-50", "[M+H]+"), (20.0, None, "[M+H]+"), (20.0, 21.0, "[M+H]+"),
                           (20.0, 40.0, "[M+NH4]+"), (None, None, "[M+H]+")):
        val, f, _ = contrast(ce0, ce1, add1)
        assert float(f[..., F["inten_contrast_multice"]].abs().max()) == 0.0, (ce0, ce1, add1)


# --------------------------------------------------------------------------------------------- 4. model behaviour
def test_bias_placement_zero_on_cls_and_same_view_and_bounded() -> None:
    m = _rxn()
    m.eval()
    sb = _spec_batch(_chem_records(), PARENT, m.tokenizer_cfg)
    with torch.no_grad():
        enc = m.encode_spectra(sb)
        vi = torch.arange(4).view(1, 4)
        vm = torch.ones(1, 4, dtype=torch.bool)
        fus = m.cross_view_fusion
        p_eff = fus.effective_peaks(sb["peak_mask"][vi], vm)
        pm = sb["peak_mask"].bool()[vi][:, :, :p_eff]
        rb = fus.rxn_attention_bias(m.rxn_inputs(enc, sb, vi), pm, vm, sb["polarity_id"][vi], enc["sy_feats"][vi], p_eff)
    per = 1 + p_eff
    r6 = rb.view(1, TINY_CFG["n_heads"], 4, per, 4, per)
    assert rb.dtype == torch.float32 and float(rb.abs().max()) < MV.RXN_BIAS_BOUND
    assert float(r6[:, :, :, 0].abs().max()) == 0.0 and float(r6[:, :, :, :, :, 0].abs().max()) == 0.0  # CLS rows / cols
    for v in range(4):
        assert float(r6[:, :, v, :, v].abs().max()) == 0.0  # same view
    assert float(r6.abs().sum()) > 0.0
    assert torch.allclose(rb, rb.transpose(-1, -2), atol=1e-6)  # symmetric features -> symmetric bias
    # the bias really changes the fused outputs
    with torch.no_grad():
        f1 = m.fuse_molecule_views(enc, sb, vi, vm)
        m.cross_view_fusion.rxn_pair_mlp[2].weight.mul_(0.0)
        m.cross_view_fusion.rxn_pair_mlp[2].bias.mul_(0.0)
        f0 = m.fuse_molecule_views(enc, sb, vi, vm)
    assert float((f1["fp_logits_mol"] - f0["fp_logits_mol"]).abs().max()) > 1e-5


def _joint_scores(model, sb, view_index, view_mask, cand):
    enc = model.encode_spectra(sb)
    f = model.fuse_molecule_views(enc, sb, view_index, view_mask)
    sc = model.scorer.score_all_pairs(f["pt_joint"], f["pm_joint"], f["pw_joint"], f["gv_joint"], cand["atom_tokens"],
                                      cand["atom_mask"], cand["global_vec"])["score"]
    return sc, f["fp_logits_mol"]


def test_view_order_permutation_invariance_model_and_scorer(tmp_path) -> None:
    m = _rxn()
    m.eval()
    recs = _chem_records()
    sb = _spec_batch(recs, PARENT, m.tokenizer_cfg)
    assert len(set(sb["polarity_id"].tolist())) == 2 and len(set(sb["adduct_id"].tolist())) == 4
    assert int((sb["assigned_flag"] > 0.5).sum()) >= 8
    cand = m.encode_molecules(collate_compact_graphs([featurize_compact_graph(s, canonicalized=False, strip_stereo=False,
                                                                              fp16_x=True) for s in SMILES[:5]]))
    vm = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        ref_sc, ref_fp = _joint_scores(m, sb, torch.arange(4).view(1, 4), vm, cand)
        for perm in ([3, 1, 0, 2], [1, 2, 3, 0], [2, 3, 1, 0]):
            sb_p = {k: v[perm] for k, v in sb.items()}
            sc, fp = _joint_scores(m, sb_p, torch.arange(4).view(1, 4), vm, cand)
            assert float((sc - ref_sc).abs().max()) < 1e-5 and float((fp - ref_fp).abs().max()) < 1e-5
            sc2, fp2 = _joint_scores(m, sb, torch.tensor([perm]), vm, cand)
            assert float((sc2 - ref_sc).abs().max()) < 1e-5 and float((fp2 - ref_fp).abs().max()) < 1e-5

    ckpt = m.save(tmp_path / "rxn.pt")
    sc = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)
    sc._ensure_smiles_encoded(SMILES[:5])
    items = [sc._smi_cache[s] for s in SMILES[:5]]
    base = sc._encode_spec_pairs({0: recs}, [(0, PARENT)])[(0, PARENT)]
    h2_ref, _ = sc._score_cached_items(base, items)
    for perm in ([3, 1, 0, 2], [2, 0, 3, 1]):
        e = sc._encode_spec_pairs({0: [recs[i] for i in perm]}, [(0, PARENT)])[(0, PARENT)]
        h2, _ = sc._score_cached_items(e, items)
        assert float(np.abs(h2 - h2_ref).max()) < 1e-5
        assert float(np.abs(e["mean_fp_logits"] - base["mean_fp_logits"]).max()) < 1e-5


def test_train_vs_scorer_parity(tmp_path) -> None:
    """`multiview_loss` molecule scores / FP logits == the live scorer, for 3 molecules with V = 1, 2, 4 in ONE batch."""
    m = _rxn()
    ckpt = m.save(tmp_path / "rxn.pt")
    sc = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False, spec_batch_size=3)
    model = sc.model
    forms = [PARENT, PARENT, _formula(SMILES[12])]
    chem = _chem_records()
    rng = np.random.default_rng(9)
    recs = {0: chem[:1], 1: chem[1:3],
            2: [dict(r, mzs=np.sort(rng.uniform(50, 290, 6)), intensities=rng.uniform(0.1, 1, 6), precursor_mz=303.05)
                for r in chem]}
    cands = SMILES[:5]
    enc_s = sc._encode_spec_pairs(recs, [(i, forms[i]) for i in range(3)])
    sc._ensure_smiles_encoded(cands)
    items = [sc._smi_cache[s] for s in cands]
    batch = _rxn_batch(model, [recs[i] for i in range(3)], forms, cands)
    batch["hn_cand_idx"] = torch.tensor([[3], [4], [3]])
    _fp16_molecules(model)
    with torch.no_grad():
        out = multiview_loss(model, batch)
    for i in range(3):
        h2, _ = sc._score_cached_items(enc_s[(i, forms[i])], items)
        assert float(np.abs(out["mol_scores"][i, :5].numpy() - h2).max()) < 1e-5, i
        assert float(np.abs(out["fp_mol"][i].numpy() - enc_s[(i, forms[i])]["mean_fp_logits"]).max()) < 1e-5, i
    assert torch.isfinite(out["loss"])


def test_step1_gradient_reaches_every_rxn_and_fusion_parameter(pack_paths) -> None:
    m = _tiny(**RXN_FLAGS)  # fresh init: rxn MLP output std 1e-3
    m.train()
    bt = _with_rxn_assigned_peaks(_mv_batch_with_unknowns(_load(pack_paths)))
    out = multiview_loss(m, bt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    missing = []
    for name, p in m.cross_view_fusion.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), name
        if float(p.grad.abs().sum()) == 0.0:
            missing.append(name)
    assert not missing, missing
    assert {n for n, _ in m.cross_view_fusion.rxn_pair_mlp.named_parameters()} == {"0.weight", "0.bias", "2.weight", "2.bias"}
    # every output head of the rxn MLP and every pair feature column that is non-zero in the batch gets gradient
    assert bool((m.cross_view_fusion.rxn_pair_mlp[2].weight.grad.abs().sum(dim=1) > 0).all())
    # the gradient-checkpointed fusion gives the same gradients
    m2 = _tiny(**RXN_FLAGS, grad_checkpointing=True)
    m2.load_state_dict(m.state_dict())
    m2.train()
    multiview_loss(m2, bt)["loss"].backward()
    for (n, p1), (_, p2) in zip(m.cross_view_fusion.named_parameters(), m2.cross_view_fusion.named_parameters()):
        assert float((p1.grad - p2.grad).abs().max()) < 1e-5, n


def test_bf16_autocast_keeps_fp32_masses_and_bias() -> None:
    m = _rxn()
    m.eval()
    recs = [_rec("[M+H]+", [300.0, M_X + T.PROTON]), _rec("[M+NH4]+", [300.01123, M_X + T.PROTON])]
    sb = _spec_batch(recs, PARENT, m.tokenizer_cfg)
    vi, vm = torch.arange(2).view(1, 2), torch.ones(1, 2, dtype=torch.bool)
    fus = m.cross_view_fusion
    seen = []
    orig = MV.rxn_pair_features

    def spy(**kw):
        out = orig(**kw)
        seen.append(out)
        return out

    MV.rxn_pair_features = spy
    try:
        with torch.no_grad():
            enc32 = m.encode_spectra(sb)
            p_eff = fus.effective_peaks(sb["peak_mask"][vi], vm)
            pm = sb["peak_mask"].bool()[vi][:, :, :p_eff]
            args = (pm, vm, sb["polarity_id"][vi], enc32["sy_feats"][vi], p_eff)
            rb32 = fus.rxn_attention_bias(m.rxn_inputs(enc32, sb, vi), *args)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                rb16 = fus.rxn_attention_bias(m.rxn_inputs(enc32, sb, vi), *args)
                enc16 = m.encode_spectra(sb)
                f16 = m.fuse_molecule_views(enc16, sb, vi, vm)
    finally:
        MV.rxn_pair_features = orig
    assert rb16.dtype == torch.float32 and torch.equal(rb16, rb32)
    assert all(s.dtype == torch.float32 for s in seen) and torch.equal(seen[0], seen[1])
    i = int(torch.argmin((sb["peak_mz"][0] - 300.0).abs()))
    j = p_eff + int(torch.argmin((sb["peak_mz"][1] - 300.01123).abs()))
    assert float(seen[2][0, i, j, F["k_same_carrier_0da"]]) < 0.05  # N2/CO still resolved under bf16 autocast
    assert bool(torch.isfinite(f16["fp_logits_mol"]).all())


def test_v1_empty_view_and_sixteen_views() -> None:
    m = _rxn()
    m.eval()
    joint = _tiny(**JOINT_FLAGS)
    joint.load_state_dict({k: v for k, v in m.state_dict().items() if ".rxn_pair_mlp." not in k}, strict=True)
    joint.eval()
    sb = _spec_batch(_chem_records(), PARENT, m.tokenizer_cfg)
    with torch.no_grad():
        # V = 1: no cross-view pair -> the chemistry bias is exactly zero; outputs equal the Joint model's
        for v in range(4):
            a = m.fuse_molecule_views(m.encode_spectra(sb), sb, torch.tensor([[v]]), torch.ones(1, 1, dtype=torch.bool))
            b = joint.fuse_molecule_views(joint.encode_spectra(sb), sb, torch.tensor([[v]]), torch.ones(1, 1, dtype=torch.bool))
            for k in ("pt_joint", "pw_joint", "gv_joint", "fp_logits_mol"):
                assert torch.equal(a[k], b[k]), (v, k)
        # a view with no valid peak inside a V = 3 group, and padding
        sb2 = {k: v.clone() for k, v in sb.items()}
        sb2["peak_mask"][2] = False
        vi = torch.tensor([[0, -1, -1], [1, 2, 3]])
        f = m.fuse_molecule_views(m.encode_spectra(sb2), sb2, vi, vi >= 0)
    assert all(bool(torch.isfinite(t).all()) for t in f.values() if t.is_floating_point())
    # V = 16 x 64 peaks, training path with autograd
    m.train()
    tok = TokenizerConfig(max_peaks=64)
    rng = np.random.default_rng(2)
    adducts = list(T.ADDUCT_LIST) + ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+Li]+", "unknown", "[M+NH4]+"]
    recs = [{"mzs": np.sort(np.concatenate([rng.uniform(40, 200, 58), [M_X + c for c in RXN_CARRIERS.get(adducts[i], (T.PROTON,))]])),
             "intensities": rng.uniform(0.05, 1, 58 + len(RXN_CARRIERS.get(adducts[i], (T.PROTON,)))),
             "precursor_mz": M_PAR + T.ADDUCT_MASS_SHIFTS.get(adducts[i], T.PROTON), "adduct": adducts[i],
             "collision_energy_ev": float(10 + 5 * i)} for i in range(16)]
    sb16 = _spec_batch(recs, PARENT, tok)
    t0 = time.perf_counter()
    enc = m.encode_spectra(sb16)
    f = m.fuse_molecule_views(enc, sb16, torch.arange(16).view(1, 16), torch.ones(1, 16, dtype=torch.bool))
    (f["pt_joint"].sum() + f["fp_logits_mol"].mean()).backward()
    assert time.perf_counter() - t0 < 120.0
    assert bool(torch.isfinite(f["fp_logits_mol"]).all())
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    assert float(m.cross_view_fusion.rxn_pair_mlp[0].weight.grad.abs().sum()) > 0


def test_missing_rxn_keys_raise_and_config_guards() -> None:
    m = _rxn()
    m.eval()
    sb = _spec_batch(_chem_records(), PARENT, m.tokenizer_cfg)
    for k in MV.RXN_SPEC_KEYS:
        bad = {kk: v for kk, v in sb.items() if kk != k}
        with pytest.raises(KeyError, match=k):
            with torch.no_grad():
                m.fuse_molecule_views(m.encode_spectra(bad), bad, torch.arange(4).view(1, 4), torch.ones(1, 4, dtype=torch.bool))
    with pytest.raises(ValueError):
        SubformulaRankerConfig(**TINY_CFG, use_rxn_pair_bias=True)  # needs the cross-view fusion
    with pytest.raises(ValueError):
        SubformulaRankerConfig(**TINY_CFG, **JOINT_FLAGS, use_rxn_pair_bias=True, rxn_pair_hidden=0)


# --------------------------------------------------------------------------------------------- 5. warm start & health
@pytest.mark.parametrize("source", ["v2", "lite", "joint"])
def test_warm_start_roundtrip_health_and_lr_groups(source, tmp_path, pack_paths) -> None:
    src_model = {"v2": lambda: _tiny(), "lite": lambda: _perturb_new_modules(_tiny(**LITE_FLAGS)),
                 "joint": lambda: _perturb_new_modules(_tiny(**JOINT_FLAGS))}[source]()
    ckpt = src_model.save(tmp_path / f"{source}.pt")
    model, info = TMV.build_model_from_warm_start(ckpt, sy=True, pooler=True, grad_ckpt=False, cross_view_fusion=True,
                                                  joint_maxsim=True, fused_fp_head=True, rxn_pair_bias=True)
    assert model.cfg.use_rxn_pair_bias and model.cross_view_fusion.rxn_pair_mlp is not None
    assert all(k.startswith(MV.NEW_MODULE_PREFIXES) for k in info["new_keys"])
    rxn_keys = {f"cross_view_fusion.rxn_pair_mlp.{n}" for n, _ in model.cross_view_fusion.rxn_pair_mlp.named_parameters()}
    assert rxn_keys <= set(info["new_keys"])
    if source == "joint":
        assert set(info["new_keys"]) == rxn_keys
    src = torch.load(ckpt, weights_only=True)["state_dict"]
    for k, v in src.items():
        assert torch.equal(model.state_dict()[k], v), k
    args = TMV.build_argparser().parse_args(["--out-dir", "x"])
    groups = {g["name"]: {id(p) for p in g["params"]} for g in TMV.param_groups(model, args, info)}
    rxn_ids = {id(p) for p in model.cross_view_fusion.rxn_pair_mlp.parameters()}
    rest_ids = {id(p) for p in model.cross_view_fusion.parameters()} - rxn_ids
    assert rxn_ids <= groups["new"]
    assert rest_ids <= (groups["backbone"] if source == "joint" else groups["new"])
    assert sum(len(v) for v in groups.values()) == len({id(p) for p in model.parameters()})

    snap = model.snapshot_init_weights()
    assert "rxn_pair_bias" in snap and "cross_view_fusion" in snap
    bt = _with_rxn_assigned_peaks(_mv_batch_with_unknowns(_load(pack_paths)))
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
    assert "rxn_pair_bias" in rec["expected_modules"] and set(rec["expected_modules"]) == set(rec["rel_l2"])
    assert rec["rel_l2"]["rxn_pair_bias"] >= 0.01
    assert rec["joint_views"] == {"use_cross_view_fusion": True, "cross_view_n_layers": 2, "use_joint_maxsim": True,
                                  "use_fused_fp_head": True, "use_rxn_pair_bias": True, "rxn_pair_hidden": 32}
    assert model_health.check_record(rec) == [], model_health.check_record(rec)
    bad = json.loads(json.dumps(rec))
    bad["rel_l2"].pop("rxn_pair_bias")
    assert any("expected module" in f for f in model_health.check_record(bad))
    bad["rel_l2"]["rxn_pair_bias"] = 0.001
    assert any("rxn_pair_bias" in f for f in model_health.check_record(bad))

    p = model.save(tmp_path / "rxn.pt")
    assert torch.load(p, weights_only=True)["config"]["use_rxn_pair_bias"]
    loaded, _ = SubformulaRankerModel.load(p)
    assert list(loaded.state_dict()) == list(model.state_dict())
    model.eval(); loaded.eval()
    with torch.no_grad():
        a = model.fuse_molecule_views(model.encode_spectra(bt["spec_batch"]), bt["spec_batch"], bt["view_index"], bt["view_mask"])
        b = loaded.fuse_molecule_views(loaded.encode_spectra(bt["spec_batch"]), bt["spec_batch"], bt["view_index"], bt["view_mask"])
    for k in ("pt_joint", "pw_joint", "gv_joint", "fp_logits_mol"):
        assert torch.equal(a[k], b[k]), k

    # from a checkpoint that already has the chemistry bias: nothing new, all of the fusion trains with the backbone
    m3, info3 = TMV.build_model_from_warm_start(p, sy=True, pooler=True, grad_ckpt=False, cross_view_fusion=True,
                                                rxn_pair_bias=True)
    assert info3["n_new"] == 0 and m3.cfg.use_rxn_pair_bias
    g3 = {g["name"]: {id(q) for q in g["params"]} for g in TMV.param_groups(m3, args, info3)}
    assert {id(q) for q in m3.cross_view_fusion.parameters()} <= g3["backbone"]
    # flags are never switched off, the hidden width never changes, and a rxn checkpoint never loads without it
    m4, _ = TMV.build_model_from_warm_start(p, sy=True, pooler=True, grad_ckpt=False)
    assert m4.cfg.use_rxn_pair_bias
    with pytest.raises(ValueError):
        TMV.build_model_from_warm_start(p, sy=True, pooler=True, grad_ckpt=False, cross_view_fusion=True,
                                        rxn_pair_bias=True, rxn_pair_hidden=16)
    with pytest.raises(ValueError):
        TMV.warm_start_from_checkpoint(_tiny(**JOINT_FLAGS), p)
    if source != "joint":  # the chemistry bias alone (no fusion in the source, none asked for) is refused
        with pytest.raises(ValueError):
            TMV.build_model_from_warm_start(ckpt, sy=True, pooler=True, grad_ckpt=False, rxn_pair_bias=True)


def test_trainer_rxn_pair_bias_end_to_end_from_joint(tmp_path, pack_paths) -> None:
    ckpt = _perturb_new_modules(_tiny(**JOINT_FLAGS)).save(tmp_path / "joint_last_ema.pt")
    out = tmp_path / "rxn"
    rc = TMV.main(_train_args(pack_paths, out, ckpt) + ["--rxn-pair-bias", "--val-size", "2", "--val-every", "2"])
    assert rc == 0
    rec = json.loads((out / "last.record.json").read_text())
    assert rec["experiment"] == "w15_ma1a_joint_rxn" and "rxn_pair_bias" in rec["rel_l2"]
    assert rec["warm_start_new_keys"] and all(".rxn_pair_mlp." in k for k in rec["warm_start_new_keys"])
    assert rec["joint_views"]["use_rxn_pair_bias"] is True
    summ = json.loads((out / "train_summary.json").read_text())
    assert summ["status"] == "completed" and "val_sf_mrr_pooled" in summ["val_final_ema"]
    loaded, _ = SubformulaRankerModel.load(out / "last_ema.pt")
    assert loaded.cfg.use_rxn_pair_bias and loaded.cfg.use_cross_view_fusion
    args = TMV.build_argparser().parse_args(["--out-dir", "x"])
    assert not args.rxn_pair_bias and args.rxn_pair_hidden == 32
