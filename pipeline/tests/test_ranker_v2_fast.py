"""Unit and numerical-parity tests for the Ranker-v2 fast L4 trainer (`pipeline/results/ranker_v2/ranker/`).

Verifies:
1. Sparse non-pad `front_end` matches dense eager `front_end` (< 1e-5 fp32) in BOTH forward and backward gradients,
   including edge cases (`K=0` zero batch, full 101 active peaks, `sparse_ff_tail=True` in eval mode, both condition modes).
2. Fused `SDPA` in `dreams_layers.py` matches eager `MultiheadAttention` and `TransformerEncoder` (< 1e-5 fp32) in BOTH
   forward and backward gradients, preserving DreaMS's exact `(B, 1, N, 1)` query-mask semantics.
3. Vectorized `SpectrumStore.spectra(..., fast=True)` is bit-for-bit identical to legacy `preprocess_spectrum` across
   `"linear"` and `"sqrt"`, 0..250 peaks, duplicate-intensity ties, and all-zero intensities.
4. Multi-parquet & manifest JSON (`Exp 2a`) simulated data loading and weighted per-adduct / per-source sampling
   (including zero-H positive-only molecules and schema check against real `factory_manifest.json` when present).
5. End-to-end 2-epoch CPU training parity (`fast_path=True` vs `fast_path=False`, with curriculum hard negatives,
   `frozen -> all` warmup transition, and multi-polarity simulated batches) plus strict checkpoint compatibility with
   `pipeline/isomer_rank/model.py` (`PairModel.load(..., strict=True)`), including clean `state_dict()` with compile.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
RANKER_V2_PARENT = REPO_ROOT / "pipeline" / "results" / "ranker_v2"

from pipeline.isomer_rank.model import PairModel as InferencePairModel  # noqa: E402

# Populated only inside the module-scoped fixture below so pytest collection and
# sibling tests (e.g. test_isomer_rank.py importing legacy-pipeline/ranker) never
# see sys.path or sys.modules["ranker*"] contaminated by ranker_v2.
DreamsBackbone = backbone_args = None
ADDUCT_VOCAB = N_PEAKS = Batch = SpectrumStore = SubsetSampler = None
build_row_sampling_cdfs = load_simulated = parse_simulated_adduct_weights = None
preprocess_spectrum = resolve_simulated_sources = None
MultiheadAttention = TransformerEncoder = None
Temperature = None
FingerprintEncoder = PairModel = SpectrumEncoder = None
Config = make_config = parse_overrides = train = None


@pytest.fixture(scope="module", autouse=True)
def _isolate_ranker_v2_imports():
    """Load `pipeline/results/ranker_v2/ranker` strictly within this module and restore `sys.path`/`sys.modules`."""
    saved_path = list(sys.path)
    saved_modules = {k: v for k, v in sys.modules.items() if k == "ranker" or k.startswith("ranker.")}
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(RANKER_V2_PARENT))
    try:
        from ranker.backbone import DreamsBackbone as _DB, backbone_args as _ba
        from ranker.data import (
            ADDUCT_VOCAB as _AV,
            N_PEAKS as _NP,
            Batch as _Batch,
            SpectrumStore as _SS,
            SubsetSampler as _SubS,
            build_row_sampling_cdfs as _brc,
            load_simulated as _ls,
            parse_simulated_adduct_weights as _psaw,
            preprocess_spectrum as _ps,
            resolve_simulated_sources as _rss,
        )
        from ranker.dreams_layers import MultiheadAttention as _MHA, TransformerEncoder as _TE
        from ranker.loss import Temperature as _Temp
        from ranker.model import FingerprintEncoder as _FE, PairModel as _PM, SpectrumEncoder as _SE
        from ranker.train import Config as _Cfg, make_config as _mc, parse_overrides as _po, train as _tr

        g = globals()
        g.update(
            DreamsBackbone=_DB,
            backbone_args=_ba,
            ADDUCT_VOCAB=_AV,
            N_PEAKS=_NP,
            Batch=_Batch,
            SpectrumStore=_SS,
            SubsetSampler=_SubS,
            build_row_sampling_cdfs=_brc,
            load_simulated=_ls,
            parse_simulated_adduct_weights=_psaw,
            preprocess_spectrum=_ps,
            resolve_simulated_sources=_rss,
            MultiheadAttention=_MHA,
            TransformerEncoder=_TE,
            Temperature=_Temp,
            FingerprintEncoder=_FE,
            PairModel=_PM,
            SpectrumEncoder=_SE,
            Config=_Cfg,
            make_config=_mc,
            parse_overrides=_po,
            train=_tr,
        )
        yield
    finally:
        for k in [m for m in list(sys.modules) if m == "ranker" or m.startswith("ranker.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path

TINY_BACKBONE_ARGS = {
    "d_fourier": 32,
    "d_peak": 16,
    "d_mz_token": 0,
    "n_layers": 2,
    "n_heads": 4,
    "fourier_strategy": "voronov_et_al",
    "fourier_num_freqs": 32,
    "fourier_min_freq": 1e-3,
    "fourier_trainable": False,
    "ff_fourier_depth": 3,
    "ff_fourier_d": 32,
    "ff_peak_depth": 1,
    "dropout": 0.0,
    "att_dropout": 0.0,
    "ff_dropout": 0.0,
    "residual_dropout": 0.0,
    "no_ffs_bias": False,
    "no_transformer_bias": True,
    "pre_norm": True,
    "scnorm": False,
    "attn_mech": "dot-product",
    "charge_feature": False,
    "graphormer_mz_diffs": True,
    "graphormer_parametrized": False,
    "vanilla_transformer": False,
    "max_mz": 1000.0,
    "prec_intens": 1.1,
    "max_tbxic_stdev": 1e-4,
}


def _make_batch(bsz: int = 6, seed: int = 0, peak_counts: list[int] | None = None) -> Batch:
    rng = np.random.default_rng(seed)
    spec = np.zeros((bsz, N_PEAKS + 1, 2), dtype=np.float32)
    counts = peak_counts if peak_counts is not None else [0, 1, 15, 35, 70, 100][:bsz]
    while len(counts) < bsz:
        counts.append(int(rng.integers(5, 80)))
    for i, c in enumerate(counts):
        spec[i, 0, 0] = float(rng.uniform(150.0, 995.0))
        spec[i, 0, 1] = 1.1
        if c > 0:
            spec[i, 1 : 1 + c, 0] = np.sort(rng.uniform(50.0, spec[i, 0, 0], size=c)).astype(np.float32)
            spec[i, 1 : 1 + c, 1] = rng.uniform(0.01, 1.0, size=c).astype(np.float32)
    adduct = torch.tensor(rng.integers(0, len(ADDUCT_VOCAB), size=bsz), dtype=torch.long)
    inst = torch.zeros(bsz, dtype=torch.long)
    energy = torch.zeros((bsz, 31), dtype=torch.float32)
    energy[:, 4] = 1.0
    return Batch(torch.from_numpy(spec), adduct, inst, energy)


# ---------------------------------------------------------------------------------------------------------------
# 1. Sparse non-pad front_end numerical parity (forward & backward)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("condition_mode", ["additive", "tokens"])
@pytest.mark.parametrize("sparse_ff_tail", [False, True])
def test_sparse_front_end_forward_and_backward_parity(condition_mode: str, sparse_ff_tail: bool) -> None:
    torch.manual_seed(42)
    bb_dense = DreamsBackbone(backbone_args(TINY_BACKBONE_ARGS))
    enc_dense = SpectrumEncoder(bb_dense, fourier_periods=(2000.0, 4000.0), condition_mode=condition_mode)
    # Give fourier_ext and tokens non-zero weights so their gradients are non-trivial
    with torch.no_grad():
        enc_dense.fourier_ext.proj.weight.normal_(0.0, 0.1)
        enc_dense.tokens.adduct.weight.normal_(0.0, 0.05)

    enc_sparse = copy.deepcopy(enc_dense)
    enc_sparse.sparse_front_end = True
    enc_sparse.sparse_ff_tail = sparse_ff_tail

    batch = _make_batch(bsz=6, seed=7, peak_counts=[0, 1, 12, 35, 80, 100])
    target = torch.randn(6, bb_dense.d_model)

    out_d = enc_dense(batch)
    out_s = enc_sparse(batch)
    assert torch.isfinite(out_s).all()
    assert (out_d - out_s).abs().max().item() < 1e-5

    ((out_d - target) ** 2).sum().backward()
    ((out_s - target) ** 2).sum().backward()

    for (n_d, p_d), (n_s, p_s) in zip(enc_dense.named_parameters(), enc_sparse.named_parameters()):
        assert n_d == n_s
        if p_d.grad is None:
            assert p_s.grad is None
        else:
            diff = (p_d.grad - p_s.grad).abs().max().item()
            assert diff < 1e-5, f"grad mismatch on {n_d}: {diff}"


def test_sparse_front_end_all_zero_edge_case() -> None:
    """Verify sparse front_end handles K=0 (all zeros) cleanly without crashing."""
    torch.manual_seed(1)
    bb = DreamsBackbone(backbone_args(TINY_BACKBONE_ARGS))
    enc_d = SpectrumEncoder(bb, fourier_periods=(2000.0, 4000.0)).eval()
    enc_s = copy.deepcopy(enc_d).eval()
    enc_s.sparse_front_end = True
    spec = torch.zeros((2, N_PEAKS + 1, 2), dtype=torch.float32)
    f_d = enc_d.fourier_features(spec)
    f_s = enc_s.fourier_features(spec)
    assert (f_d - f_s).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------------------------------------------
# 2. Fused SDPA numerical parity & exact (B, 1, N, 1) query-mask semantics
# ---------------------------------------------------------------------------------------------------------------


def test_sdpa_exact_query_mask_semantics_and_gradients() -> None:
    torch.manual_seed(123)
    ns = backbone_args(TINY_BACKBONE_ARGS)
    mha_eager = MultiheadAttention(ns)
    mha_sdpa = copy.deepcopy(mha_eager)
    mha_sdpa.use_sdpa = True

    B, N, D = 4, N_PEAKS + 1, ns.d_model
    x0 = torch.randn(B, N, D)
    sums0 = torch.randn(B, N)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[0, 10:] = True
    mask[1, 1:] = True
    mask[2, 55:] = True
    # batch item 3 has zero padded tokens

    # Forward + backward parity
    x_e, s_e = x0.clone().requires_grad_(True), sums0.clone().requires_grad_(True)
    bias_e = DreamsBackbone.attention_bias(s_e)
    out_e, w_e = mha_eager(x_e, x_e, x_e, mask, bias_e, need_weights=True)
    # Verify eager padded query rows have exact uniform 1/N attention weights
    assert torch.allclose(w_e[0, :, 10:, :], torch.full_like(w_e[0, :, 10:, :], 1.0 / N), atol=1e-6)

    x_s, s_s = x0.clone().requires_grad_(True), sums0.clone().requires_grad_(True)
    bias_s = DreamsBackbone.attention_bias(s_s)
    out_s, w_s = mha_sdpa(x_s, x_s, x_s, mask, bias_s, need_weights=False)
    assert w_s is None
    assert torch.isfinite(out_s).all()
    assert (out_e - out_s).abs().max().item() < 1e-5

    grad_out = torch.randn_like(out_e)
    (out_e * grad_out).sum().backward()
    (out_s * grad_out).sum().backward()
    assert (x_e.grad - x_s.grad).abs().max().item() < 1e-5
    assert (s_e.grad - s_s.grad).abs().max().item() < 1e-5
    assert (mha_eager.weights.grad - mha_sdpa.weights.grad).abs().max().item() < 1e-5

    # Crucial check: real queries MUST still attend to padded key positions (query mask, NOT key mask!).
    # Perturbing padded positions of x must change row-0 output identically in eager and SDPA.
    x_pert = x0.clone()
    x_pert[0, 20:, :] += 5.0
    with torch.no_grad():
        out_e2, _ = mha_eager(x_pert, x_pert, x_pert, mask, DreamsBackbone.attention_bias(sums0))
        out_s2, _ = mha_sdpa(x_pert, x_pert, x_pert, mask, DreamsBackbone.attention_bias(sums0), need_weights=False)
    assert (out_e2[0, 0] - out_e.detach()[0, 0]).abs().max().item() > 1e-2, "real query must attend to padded keys"
    assert (out_e2 - out_s2).abs().max().item() < 1e-5


def test_transformer_encoder_full_sdpa_parity() -> None:
    torch.manual_seed(99)
    bb_eager = DreamsBackbone(backbone_args(TINY_BACKBONE_ARGS))
    enc_eager = SpectrumEncoder(bb_eager, fourier_periods=(2000.0, 4000.0))
    enc_fast = copy.deepcopy(enc_eager)
    enc_fast.sparse_front_end = True
    enc_fast.backbone.transformer_encoder.set_sdpa(True, align_bias=True)

    batch = _make_batch(bsz=5, seed=11, peak_counts=[0, 4, 35, 68, 100])
    out_e = enc_eager(batch)
    out_f = enc_fast(batch)
    assert (out_e - out_f).abs().max().item() < 1e-5

    g = torch.randn_like(out_e)
    (out_e * g).sum().backward()
    (out_f * g).sum().backward()
    for (n_e, p_e), (n_f, p_f) in zip(enc_eager.named_parameters(), enc_fast.named_parameters()):
        assert n_e == n_f
        if p_e.grad is not None:
            assert (p_e.grad - p_f.grad).abs().max().item() < 1e-5, f"grad mismatch on {n_e}"


# ---------------------------------------------------------------------------------------------------------------
# 3. Vectorized SpectrumStore.spectra bit-for-bit parity vs legacy preprocess_spectrum
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("intensity_transform", ["linear", "sqrt"])
def test_vectorized_spectrum_store_exact_parity(intensity_transform: str) -> None:
    rng = np.random.default_rng(1234)
    # Cover every edge case: 0 peaks, 1 peak, 35 peaks, 100 peaks, 101 peaks, 250 peaks, ties, all-zero intensities
    specs = [
        (np.array([], np.float32), np.array([], np.float32), 250.1234),
        (np.array([100.05], np.float32), np.array([0.8], np.float32), 300.25),
        (np.sort(rng.uniform(50, 400, 35)).astype(np.float32), rng.uniform(0.001, 1.0, 35).astype(np.float32), 410.22),
        (np.sort(rng.uniform(50, 500, 100)).astype(np.float32), rng.uniform(0.001, 1.0, 100).astype(np.float32), 510.33),
        (np.sort(rng.uniform(50, 600, 101)).astype(np.float32), rng.uniform(0.001, 1.0, 101).astype(np.float32), 610.44),
        (np.sort(rng.uniform(50, 900, 250)).astype(np.float32), np.round(rng.uniform(0.0, 1.0, 250), 2).astype(np.float32), 910.55),
        (np.array([80.0, 120.0, 160.0], np.float32), np.array([0.0, 0.0, 0.0], np.float32), 200.0),
    ]
    mz_all = np.concatenate([m for m, _, _ in specs]) if specs else np.zeros(0, np.float32)
    it_all = np.concatenate([i for _, i, _ in specs]) if specs else np.zeros(0, np.float32)
    lens = np.array([len(m) for m, _, _ in specs], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    prec = np.array([p for _, _, p in specs], np.float64)
    n = len(specs)
    store = SpectrumStore(
        mz_all, it_all, offsets, prec,
        np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros((n, 31), np.uint8), np.arange(n, dtype=np.int64),
        intensity_transform=intensity_transform,
    )
    rows = np.array([0, 1, 2, 3, 4, 5, 6, 2, 5, 0], dtype=np.int64)
    legacy = store.spectra(rows, fast=False)
    vec = store.spectra(rows, fast=True)
    assert vec.shape == legacy.shape == (len(rows), N_PEAKS + 1, 2)
    assert np.array_equal(vec, legacy), f"max abs diff: {np.abs(vec - legacy).max()}"

    # Empty selection
    empty = store.spectra(np.zeros(0, dtype=np.int64), fast=True)
    assert empty.shape == (0, N_PEAKS + 1, 2)


# ---------------------------------------------------------------------------------------------------------------
# 4. Multi-polarity Exp 2a loader + adduct-weighted sampling
# ---------------------------------------------------------------------------------------------------------------


def _write_sim_parquet(path: Path, keys: list[str], adduct: str, variants: tuple[str, ...] = ("20", "40", "60", "sum")) -> None:
    ce_map = {"20": [20.0], "40": [40.0], "60": [60.0], "sum": [20.0, 40.0, 60.0]}
    rows_k, rows_a, rows_i, rows_ce, rows_p, rows_mz, rows_it, rows_v = [], [], [], [], [], [], [], []
    for idx, k in enumerate(keys):
        for v in variants:
            rows_k.append(k)
            rows_a.append(adduct)
            rows_i.append("timsTOF")
            rows_ce.append(ce_map[v])
            rows_p.append(200.0 + idx)
            rows_mz.append([100.0 + idx, 150.0 + idx])
            rows_it.append([0.5, 1.0])
            rows_v.append(v)
    tbl = pa.table({
        "molecule_key": pa.array(rows_k, pa.string()),
        "adduct": pa.array(rows_a, pa.string()),
        "instrument_class": pa.array(rows_i, pa.string()),
        "collision_energy_ev": pa.array(rows_ce, pa.list_(pa.float64())),
        "precursor_mz": pa.array(rows_p, pa.float64()),
        "ms2_mzs": pa.array(rows_mz, pa.list_(pa.float32())),
        "ms2_normalized_intensities": pa.array(rows_it, pa.list_(pa.float32())),
        "variant": pa.array(rows_v, pa.string()),
    })
    pq.write_table(tbl, path)


def test_exp2a_multi_polarity_loader_and_adduct_weights(tmp_path: Path) -> None:
    all_keys = [f"SIMKEY{i:08d}" for i in range(10)]
    neg_keys = all_keys[:8]  # last 2 simulate zero-H pos-only molecules!
    mol_tbl = pa.table({
        "molecule_key": pa.array(all_keys, pa.string()),
        "smiles": pa.array(["CCO"] * len(all_keys), pa.string()),
        "exact_mass": pa.array([200.0 + i for i in range(len(all_keys))], pa.float64()),
        "has_pos_mh": pa.array([True] * 10),
        "has_neg_mh": pa.array([True] * 8 + [False] * 2),
        "has_neg_formate": pa.array([True] * 8 + [False] * 2),
    })
    mol_path = tmp_path / "simulated_molecules.parquet"
    pq.write_table(mol_tbl, mol_path)

    p_pos = tmp_path / "simulated_s3_arm3_pos_mh.parquet"
    p_neg = tmp_path / "simulated_s2_neg_mh.parquet"
    p_fmt = tmp_path / "simulated_s2_neg_formate.parquet"
    _write_sim_parquet(p_pos, all_keys, "[M+H]+")
    _write_sim_parquet(p_neg, neg_keys, "[M-H]-")
    _write_sim_parquet(p_fmt, neg_keys, "[M+CH2O2-H]-")

    manifest_path = tmp_path / "factory_manifest.json"
    manifest_path.write_text(json.dumps({
        "molecules_table": {"path": str(mol_path)},
        "datasets": {
            "pos_mh": {"path": str(p_pos), "adduct": "[M+H]+"},
            "neg_mh": {"path": str(p_neg), "adduct": "[M-H]-"},
            "neg_formate": {"path": str(p_fmt), "adduct": "[M+CH2O2-H]-"},
        },
    }))

    # Test manifest resolution AND comma-separated resolution
    sources_m, mol_m = resolve_simulated_sources(str(manifest_path))
    assert [n for n, _ in sources_m] == ["pos_mh", "neg_mh", "neg_formate"]
    assert mol_m == mol_path

    sources_csv, mol_csv = resolve_simulated_sources(f"{p_pos},{p_neg},{p_fmt}")
    assert len(sources_csv) == 3 and mol_csv == mol_path

    # Load multi-polarity store
    mol_index = {k: i for i, k in enumerate(all_keys)}
    store, src_ids, per_src = load_simulated(sources_m, set(all_keys), mol_index, log=lambda *_: None, return_sources=True)
    assert per_src == {"pos_mh": 40, "neg_mh": 32, "neg_formate": 32}
    assert store.n == 104 and len(src_ids) == 104

    # Parse all 3 weight formats
    m1, w1 = parse_simulated_adduct_weights("50:35:15", ["pos_mh", "neg_mh", "neg_formate"])
    m2, w2 = parse_simulated_adduct_weights("pos_mh:50,neg_mh:35,neg_formate:15", ["pos_mh", "neg_mh", "neg_formate"])
    m3, w3 = parse_simulated_adduct_weights("[M+H]+:0.5,[M-H]-:0.35,[M+CH2O2-H]-:0.15", ["pos_mh", "neg_mh", "neg_formate"])
    assert (m1, w1) == ("source", {0: 50.0, 1: 35.0, 2: 15.0})
    assert (m2, w2) == ("source", {0: 50.0, 1: 35.0, 2: 15.0})
    assert m3 == "adduct" and w3[ADDUCT_VOCAB.index("[M+H]+")] == 0.5

    # Verify empirical sampling matches 50:35:15 for 3-adduct molecules AND 100% pos_mh for zero-H molecules!
    rows_by_mol = store.rows_by_molecule(len(all_keys))
    row_sampling = build_row_sampling_cdfs(rows_by_mol, src_ids, w1, n_groups=3)
    rng = np.random.default_rng(0)
    sampler = SubsetSampler(rows_by_mol, batch_size=10, rng=rng, masses=np.arange(10, dtype=np.float64), n_epoch=10, batch_mode="random", row_sampling=row_sampling)
    counts_3 = np.zeros(3, dtype=np.int64)
    counts_pos_only = np.zeros(3, dtype=np.int64)
    for _ in range(2500):
        for mols, rows in sampler.epoch():
            for m, r in zip(mols, rows):
                s = int(src_ids[r])
                if m < 8:
                    counts_3[s] += 1
                else:
                    counts_pos_only[s] += 1
    shares = counts_3 / counts_3.sum()
    assert abs(shares[0] - 0.50) < 0.015, shares
    assert abs(shares[1] - 0.35) < 0.015, shares
    assert abs(shares[2] - 0.15) < 0.015, shares
    assert counts_pos_only[0] == counts_pos_only.sum() and counts_pos_only[1] == 0 and counts_pos_only[2] == 0

    # If a real sim_factory manifest exists on this box, validate resolution & schema compatibility
    from pipeline.paths import INPUTS

    real_manifest = INPUTS / "sim_factory" / "factory_manifest.json"
    if not real_manifest.is_file():
        real_manifest = REPO_ROOT.parent / "mass-spec-exp-sim-factory" / "build" / "sim_factory" / "factory_manifest.json"
    if real_manifest.is_file():
        real_sources, real_mols = resolve_simulated_sources(str(real_manifest))
        assert [n for n, _ in real_sources] == ["pos_mh", "neg_mh", "neg_formate"]
        assert real_mols.is_file()
        for _, sp in real_sources:
            assert sp.is_file()


# ---------------------------------------------------------------------------------------------------------------
# 5. End-to-end CPU training parity (fast_path=True vs False) & strict PairModel.load compatibility
# ---------------------------------------------------------------------------------------------------------------


def _build_tiny_dataset(tmp_path: Path) -> dict[str, Path]:
    smiles_pool = [
        "CCO", "CCC", "CCCC", "CC(C)O", "CC(=O)O", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
        "CC(=O)OC", "CCC(=O)O", "CCCCO", "CC(C)CO", "c1ccncc1", "CC(=O)N", "CCNCC", "CCOCC",
        "C1CCCCC1", "C1CCCC1", "CC1CCCCC1", "c1ccc(O)cc1", "c1ccc(N)cc1", "CC(=O)c1ccccc1",
        "COc1ccccc1", "CCOc1ccccc1", "CCOC(=O)C", "CCC(=O)OC", "CCCC(=O)O", "CCCCC", "CCCCCC", "CC(C)CC",
        "CC(C)(C)O", "CC(O)CC", "CCC(O)C", "CC(=O)CC", "CCC(=O)CC", "c1ccc(C)cc1C", "c1ccc(Cl)cc1", "c1ccc(F)cc1",
        "CC(N)C(=O)O", "NCC(=O)O",
    ]
    n_lib = 24
    lib_keys = [f"LIBMOL{i:08d}" for i in range(n_lib)]
    sim_keys = [f"SIMMOL{i:08d}" for i in range(10)]
    pool_extra_keys = [f"POOLMO{i:08d}" for i in range(6)]

    # Library parquet
    l_k, l_s, l_a, l_i, l_ce, l_p, l_mz, l_it, l_ing = [], [], [], [], [], [], [], [], []
    for idx, k in enumerate(lib_keys):
        for rep in range(2):
            l_k.append(k)
            l_s.append(smiles_pool[idx])
            l_a.append("[M+H]+" if rep == 0 else "[M-H]-")
            l_i.append("timsTOF")
            l_ce.append([20.0 + 20.0 * rep])
            l_p.append(120.0 + idx * 0.0001)
            l_mz.append([50.0 + idx, 75.0 + idx, 95.0 + idx])
            l_it.append([0.2, 0.7, 1.0])
            l_ing.append("mona" if idx % 3 else "enveda-180")
    lib_path = tmp_path / "combined.parquet"
    pq.write_table(pa.table({
        "molecule_key": pa.array(l_k, pa.string()),
        "normalized_smiles": pa.array(l_s, pa.string()),
        "adduct": pa.array(l_a, pa.string()),
        "instrument_class": pa.array(l_i, pa.string()),
        "collision_energy_ev": pa.array(l_ce, pa.list_(pa.float64())),
        "precursor_mz": pa.array(l_p, pa.float64()),
        "ms2_mzs": pa.array(l_mz, pa.list_(pa.float32())),
        "ms2_normalized_intensities": pa.array(l_it, pa.list_(pa.float32())),
        "ingest_lib": pa.array(l_ing, pa.string()),
    }), lib_path)

    # Pool parquet (all near 120 Da so 5 ppm windows overlap for hard negatives!)
    all_pool_keys = lib_keys + sim_keys + pool_extra_keys
    pool_path = tmp_path / "pool.parquet"
    pq.write_table(pa.table({
        "molecule_key": pa.array(all_pool_keys, pa.string()),
        "smiles": pa.array(smiles_pool[: len(all_pool_keys)], pa.string()),
        "exact_mass": pa.array([120.0 + 1e-5 * i for i in range(len(all_pool_keys))], pa.float64()),
        "tier": pa.array(["A"] * len(all_pool_keys), pa.string()),
    }), pool_path)

    # Multi-polarity simulated parquets + manifest
    sim_dir = tmp_path / "sim"
    sim_dir.mkdir()
    sim_mol_path = sim_dir / "simulated_molecules.parquet"
    pq.write_table(pa.table({
        "molecule_key": pa.array(sim_keys, pa.string()),
        "smiles": pa.array(smiles_pool[n_lib : n_lib + len(sim_keys)], pa.string()),
    }), sim_mol_path)
    p_pos = sim_dir / "sim_pos.parquet"
    p_neg = sim_dir / "sim_neg.parquet"
    _write_sim_parquet(p_pos, sim_keys, "[M+H]+", variants=("20", "40"))
    _write_sim_parquet(p_neg, sim_keys[:8], "[M-H]-", variants=("20", "40"))
    manifest = sim_dir / "factory_manifest.json"
    manifest.write_text(json.dumps({
        "molecules_table": {"path": str(sim_mol_path)},
        "datasets": {"pos_mh": {"path": str(p_pos)}, "neg_mh": {"path": str(p_neg)}},
    }))

    ex_path = tmp_path / "exclude.txt"
    ex_path.write_text("EXCLUDED000001\n")
    return {"library": lib_path, "pool": pool_path, "exclude": ex_path, "manifest": manifest}


@pytest.mark.slow
def test_cpu_smoke_fast_vs_baseline_parity_and_checkpoint_compat(tmp_path: Path) -> None:
    ds = _build_tiny_dataset(tmp_path)
    common = dict(
        preset="E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        epochs=2,
        warmup_epochs=1,
        batch_size=8,
        n_val_molecules=4,
        n_train_molecules=20,
        hard_negatives=True,
        k_negatives=4,
        curriculum_final_share=0.5,
        ppm=500000.0,
        device="cpu",
        processes=1,
        log_every=2,
        seed=7,
        condition_dropout=0.1,
        energy_dropout=0.5,
        intensity_transform="sqrt",
        simulated=str(ds["manifest"]),
        simulated_adduct_weights="60:40",
        simulated_cap=0.4,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        results_dir=str(tmp_path / "results"),
    )

    cfg_base = make_config(**common, run_name="smoke_base", fast_path=False)
    cfg_fast = make_config(**common, run_name="smoke_fast", fast_path=True)

    rec_base = train(cfg_base, log=lambda *_: None)
    rec_fast = train(cfg_fast, log=lambda *_: None)

    assert len(rec_base["epochs"]) == len(rec_fast["epochs"]) == 2
    assert rec_fast["fast_path"]["sparse_front_end"] is True
    assert rec_fast["fast_path"]["use_sdpa"] is True
    assert rec_fast["fast_path"]["prefetch_batches"] is True
    assert rec_fast["fast_path"]["defer_loss_sync"] is True
    assert rec_base["fast_path"]["sparse_front_end"] is False
    assert rec_base["fast_path"]["use_sdpa"] is False

    # Because TINY_BACKBONE_ARGS has dropout=0.0, both epochs (including hard-negative curriculum!) must match tightly!
    for e_b, e_f in zip(rec_base["epochs"], rec_fast["epochs"]):
        assert abs(e_b["loss"] - e_f["loss"]) < 1e-4, (e_b["loss"], e_f["loss"])
        assert e_b["negatives_used"] == e_f["negatives_used"]

    # Check 100% checkpoint compatibility with production inference loader `pipeline/isomer_rank/model.py`!
    ckpt_path = tmp_path / "ckpts" / "smoke_fast" / "best.pt"
    assert ckpt_path.is_file()
    inf_model, inf_rec = InferencePairModel.load(ckpt_path, device="cpu")
    train_model, _ = PairModel.load(ckpt_path, device="cpu")
    assert inf_rec["intensity_transform"] == "sqrt"
    assert not any("_orig_mod" in k for k in train_model.state_dict())

    # Embeddings from production InferencePairModel must match ranker_v2 PairModel identically!
    batch = _make_batch(bsz=4, seed=99)
    feats = torch.randn(4, 4096)
    with torch.no_grad():
        s_inf = inf_model.encode_spectra(batch)
        s_tr = train_model.encode_spectra(batch)
        t_inf = inf_model.encode_structures(feats)
        t_tr = train_model.encode_structures(feats)
    assert (s_inf - s_tr).abs().max().item() < 1e-5
    assert (t_inf - t_tr).abs().max().item() < 1e-5


def test_parse_overrides_bool_optional() -> None:
    ov = parse_overrides(["fast_path=false", "use_sdpa=true", "compile_model=none", "simulated_adduct_weights=50:35:15"])
    assert ov == {
        "fast_path": False,
        "use_sdpa": True,
        "compile_model": None,
        "simulated_adduct_weights": "50:35:15",
    }


@pytest.mark.slow
def test_compiled_pair_model_runs_and_saves_clean_state_dict(tmp_path: Path) -> None:
    """Verify `compile_model=True` executes cleanly (no OptimizedModule.__len__ bug) and preserves exact state_dict."""
    torch.manual_seed(0)
    bb = DreamsBackbone(backbone_args(TINY_BACKBONE_ARGS))
    enc = SpectrumEncoder(bb, fourier_periods=(2000.0, 4000.0))
    struct = FingerprintEncoder(out_dim=bb.d_model)
    model = PairModel(enc, struct, Temperature(0.05), dict(vars(bb.args)), mixed_precision=False)
    expected_keys = list(model.state_dict().keys())

    # Use eager backend on CPU so test stays fast (<1s) while still exercising OptimizedModule wrapping!
    model.spectrum_encoder._compiled["transformer"] = torch.compile(
        model.spectrum_encoder.backbone.transformer_encoder, backend="eager", dynamic=True
    )
    model._compiled["structure"] = torch.compile(model.structure_encoder, backend="eager", dynamic=True)
    model.spectrum_encoder.sparse_front_end = True
    model.spectrum_encoder.backbone.transformer_encoder.set_sdpa(True)

    batch = _make_batch(bsz=4, seed=3)
    feats = torch.randn(4, 4096)
    s = model.encode_spectra(batch)
    t = model.encode_structures(feats)
    assert torch.isfinite(s).all() and torch.isfinite(t).all()
    assert list(model.state_dict().keys()) == expected_keys
    assert not any("_orig_mod" in k for k in model.state_dict())

    out_ckpt = tmp_path / "compiled.pt"
    model.save(out_ckpt, {"structure_encoder": "fingerprint", "intensity_transform": "sqrt"})
    inf_model, _ = InferencePairModel.load(out_ckpt, device="cpu")
    model.eval()
    with torch.no_grad():
        assert (inf_model.encode_spectra(batch) - model.encode_spectra(batch)).abs().max().item() < 1e-5


def test_sdpa_att_dropout_padded_row_backward() -> None:
    """Verify SDPA with non-zero att_dropout keeps padded query rows finite and zero-grad into padded q/bias."""
    torch.manual_seed(7)
    args_d = dict(TINY_BACKBONE_ARGS, att_dropout=0.1)
    ns = backbone_args(args_d)
    mha = MultiheadAttention(ns).train()
    mha.use_sdpa = True

    B, N, D = 3, N_PEAKS + 1, ns.d_model
    x = torch.randn(B, N, D, requires_grad=True)
    sums = torch.randn(B, N, requires_grad=True)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[0, 12:] = True
    mask[1, 3:] = True

    bias = DreamsBackbone.attention_bias(sums)
    bias.retain_grad()
    out, _ = mha(x, x, x, mask, bias, need_weights=False)
    assert torch.isfinite(out).all()
    # Loss ONLY on padded query positions -> bias on padded query rows must have zero gradient
    loss = (out * mask.unsqueeze(-1).float()).sum()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(sums.grad).all()
    assert bias.grad[0, 12:, :, :].abs().max().item() == 0.0
    assert bias.grad[1, 3:, :, :].abs().max().item() == 0.0


def test_sparse_front_end_dropout_parity_when_sparse_ff_tail_false() -> None:
    """With dropout=0.1 and sparse_ff_tail=False, sparse front_end preserves exact per-token dropout parity."""
    args_d = dict(TINY_BACKBONE_ARGS, dropout=0.1)
    torch.manual_seed(17)
    bb_dense = DreamsBackbone(backbone_args(args_d))
    enc_dense = SpectrumEncoder(bb_dense, fourier_periods=(2000.0, 4000.0)).train()
    with torch.no_grad():
        enc_dense.fourier_ext.proj.weight.normal_(0.0, 0.1)
    enc_sparse = copy.deepcopy(enc_dense).train()
    enc_sparse.sparse_front_end = True
    enc_sparse.sparse_ff_tail = False

    batch = _make_batch(bsz=4, seed=5, peak_counts=[0, 5, 25, 60])
    target = torch.randn(4, bb_dense.d_model)

    torch.manual_seed(999)
    out_d = enc_dense(batch)
    ((out_d - target) ** 2).sum().backward()

    torch.manual_seed(999)
    out_s = enc_sparse(batch)
    ((out_s - target) ** 2).sum().backward()

    assert (out_d - out_s).abs().max().item() < 1e-5
    for (n_d, p_d), (_, p_s) in zip(enc_dense.named_parameters(), enc_sparse.named_parameters()):
        if p_d.grad is not None:
            assert (p_d.grad - p_s.grad).abs().max().item() < 1e-5, f"dropout grad mismatch on {n_d}"
