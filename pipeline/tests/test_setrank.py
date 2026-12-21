"""Unit tests for Structure 3: Zero-Identity Listwise SetRank + Soft-Capped Prior."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pipeline.isomer_rank import setrank as SR
from pipeline.isomer_rank import simulated as SIM


def test_forbidden_column_guard_raises() -> None:
    """Passing ANY identity, prior, split, or target column to Stage A must raise ValueError."""
    forbidden_samples = [
        "smiles", "key", "inchikey", "annotated", "is_annotated", "obtainable",
        "np_score", "np_share", "np_value", "pubmed", "pmid_count", "patent_count",
        "coconut", "in_coconut", "prior", "prior_total", "dataset", "fold",
        "is_answer", "trained_on", "in_library", "pubchem_only", "pfs",
    ]
    for col in forbidden_samples:
        with pytest.raises(ValueError, match="Forbidden"):
            SR.validate_feature_columns(["cos_mean", col])
        with pytest.raises(ValueError, match="Forbidden"):
            SR.SetRankNet(in_features=2, feature_names=["cos_mean", col])
        with pytest.raises(ValueError, match="Forbidden"):
            SR.rank_product_score(np.array([0, 0]), {"cos_mean": np.array([0.5, 0.2]), col: np.array([1.0, 0.0])})

    # Default schema must pass cleanly
    assert SR.validate_feature_columns(SR.SPECTRAL_FEATURE_SCHEMA) == SR.SPECTRAL_FEATURE_SCHEMA


def test_setrank_exact_permutation_equivariance() -> None:
    """Shuffling candidate rows must permute SetRankNet outputs identically (atol=1e-5)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    D = len(SR.SPECTRAL_FEATURE_SCHEMA)
    for use_attn in (True, False):
        for rmode in ("none", "zscore", "linear_gated"):
            res_idx = [SR.SPECTRAL_FEATURE_SCHEMA.index("cos_mean_z"), SR.SPECTRAL_FEATURE_SCHEMA.index("glacier_hybrid_z")] if rmode == "zscore" else []
            model = SR.SetRankNet(
                in_features=D, d_model=32, n_heads=4, n_layers=2, dim_ff=64, dropout=0.0,
                use_attention=use_attn, residual_mode=rmode, residual_indices=res_idx,
                feature_names=SR.SPECTRAL_FEATURE_SCHEMA,
            )
            if rmode == "linear_gated":
                torch.nn.init.normal_(model.lin.weight, std=0.5)
            model.eval()
            B, K = 3, 12
            x = torch.from_numpy(rng.normal(size=(B, K, D)).astype(np.float32))
            mask = torch.ones((B, K), dtype=torch.bool)
            mask[1, 9:] = False
            mask[2, 5:] = False

            with torch.no_grad():
                out_orig = model(x, mask)

            # Permute valid positions independently in each molecule
            x_shuf = x.clone()
            perms = []
            for b in range(B):
                n_valid = int(mask[b].sum().item())
                p = rng.permutation(n_valid)
                perms.append(p)
                x_shuf[b, :n_valid] = x[b, p]

            with torch.no_grad():
                out_shuf = model(x_shuf, mask)

            for b, p in enumerate(perms):
                n_valid = len(p)
                expected = out_orig[b, p]
                got = out_shuf[b, :n_valid]
                assert torch.allclose(got, expected, atol=1e-5), (
                    f"Permutation equivariance violated (attn={use_attn}, rmode={rmode}): "
                    f"max diff={(got - expected).abs().max().item()}"
                )


def test_feature_builder_permutation_equivariance_with_exact_ties() -> None:
    """Even with exact ties, build_shortlist_features is strictly permutation-equivariant."""
    rng = np.random.default_rng(123)
    k = 8
    mol = np.zeros(k, dtype=np.int64)
    # Include exact ties in cosines, glacier, and formula_llr
    c1 = np.array([0.5, 0.5, 0.8, 0.2, 0.8, 0.1, 0.5, 0.3])
    c2 = np.array([0.4, 0.4, 0.7, 0.3, 0.7, 0.2, 0.4, 0.3])
    c3 = np.array([0.6, 0.6, 0.9, 0.1, 0.9, 0.0, 0.6, 0.4])
    rg = rng.uniform(0.0, 1.0, size=(k, len(SR.RICH_GLACIER_COLS)))
    rg[1] = rg[0]  # exact tie
    fllr = np.array([0.0, 0.0, -1.2, -1.2, -3.5, 0.0, -1.2, -3.5])
    fkey = np.array([1, 1, 2, 2, 3, 1, 2, 3], dtype=np.uint64)
    fw = np.array([0.1, 0.1, -0.2, 0.5, 0.0, 0.3, -0.2, 0.1])
    lo = np.array([0.0, 0.0, 0.1, -0.1, 0.0, 0.2, 0.1, -0.1])
    qctx = {
        "log1p_n_pos_spectra": np.array([math.log1p(2)]),
        "log1p_n_neg_spectra": np.array([math.log1p(1)]),
        "log1p_mean_pos_peaks": np.array([math.log1p(20)]),
        "log1p_mean_neg_peaks": np.array([math.log1p(15)]),
        "mean_query_entropy": np.array([2.1]),
        "has_pos_query": np.array([1.0]),
        "has_neg_query": np.array([1.0]),
    }

    X1, _, _ = SR.build_shortlist_features(
        mol, {"sim67": c1, "sim67_timstof": c2, "final30b": c3}, rg, fllr, fkey, fw, lo, qctx
    )
    perm = rng.permutation(k)
    X2, _, _ = SR.build_shortlist_features(
        mol[perm],
        {"sim67": c1[perm], "sim67_timstof": c2[perm], "final30b": c3[perm]},
        rg[perm], fllr[perm], fkey[perm], fw[perm], lo[perm], qctx,
    )
    assert np.allclose(X2, X1[perm], atol=1e-6)


def test_setrank_masking_invariance() -> None:
    """Padding candidates with mask=False must NEVER affect unmasked candidate scores (atol=1e-5)."""
    torch.manual_seed(11)
    D = 16
    model = SR.SetRankNet(in_features=D, d_model=32, n_heads=4, n_layers=2, dim_ff=64, dropout=0.0)
    model.eval()

    x_base = torch.randn(2, 10, D)
    mask = torch.ones((2, 10), dtype=torch.bool)
    mask[0, 6:] = False
    mask[1, 4:] = False

    x_pert = x_base.clone()
    x_pert[0, 6:] = 999.0  # Extreme garbage in masked slots
    x_pert[1, 4:] = -1234.5

    with torch.no_grad():
        s1 = model(x_base, mask)
        s2 = model(x_pert, mask)

    assert torch.allclose(s1[0, :6], s2[0, :6], atol=1e-5)
    assert torch.allclose(s1[1, :4], s2[1, :4], atol=1e-5)
    assert torch.all(s1[~mask] == 0.0)
    assert torch.all(s2[~mask] == 0.0)


def test_null_query_collapse() -> None:
    """Identical/zeroed candidate features must produce strictly constant output scores."""
    torch.manual_seed(3)
    D = len(SR.SPECTRAL_FEATURE_SCHEMA)
    model = SR.SetRankNet(
        in_features=D, d_model=32, n_heads=4, n_layers=2, dim_ff=64, dropout=0.0,
        feature_names=SR.SPECTRAL_FEATURE_SCHEMA,
    )
    model.eval()

    # 1. All-zero features
    x_zero = torch.zeros(4, 15, D)
    mask = torch.ones((4, 15), dtype=torch.bool)
    mask[2, 7:] = False
    with torch.no_grad():
        out_zero = model(x_zero, mask)
    for b in range(4):
        vals = out_zero[b, mask[b]]
        assert float(vals.max() - vals.min()) < 1e-6

    # 2. All-equal non-zero (e.g., non-zero query context repeated identically across candidates)
    vec = torch.randn(1, 1, D)
    x_eq = vec.expand(2, 10, D).clone()
    with torch.no_grad():
        out_eq = model(x_eq, torch.ones((2, 10), dtype=torch.bool))
    for b in range(2):
        assert float(out_eq[b].max() - out_eq[b].min()) < 1e-6


def test_stage_b_soft_cap_bounds_and_monotonicity() -> None:
    """Stage B satisfies |final - stage_a| <= delta_max, monotonicity, and identity at delta_max=0."""
    sa = np.array([1.2, -0.5, 0.3, 2.0, -1.1])
    pr = np.array([-1e6, -5.0, 0.0, 5.0, 1e6])
    mol = np.zeros(5, dtype=np.int64)

    # Exact identity when delta_max == 0
    out0 = SR.apply_bounded_prior(sa, pr, delta_max=0.0, mol_codes=mol)
    assert np.array_equal(out0, sa)

    # Strict bound for finite delta_max even at prior = +/- 1e6
    for dmax in (0.5, 1.0, 2.5, 5.0):
        for center in (False, True):
            out = SR.apply_bounded_prior(sa, pr, delta_max=dmax, mol_codes=mol, center_prior=center)
            diff = out - sa
            assert np.all(np.abs(diff) <= dmax + 1e-12)
            # Monotonically non-decreasing in prior
            assert np.all(np.diff(diff) >= -1e-12)

    # Uncapped at delta_max == inf
    out_inf = SR.apply_bounded_prior(sa, pr, delta_max=float("inf"), mol_codes=mol, center_prior=False)
    assert np.allclose(out_inf, sa + pr)

    # Negative delta_max rejected
    with pytest.raises(ValueError):
        SR.apply_bounded_prior(sa, pr, delta_max=-0.1)


def test_rank_product_and_rrf_exactness() -> None:
    """Verify exact Rank-Product and RRF formulas on synthetic multi-modality rankings."""
    mol = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    # Mol 0: c0 ranks (1, 2), c1 ranks (2, 1), c2 ranks (3, 3)
    # Mol 1: m2 is constant (inactive!) so only m1 ranks c3 (1) > c4 (2)
    m1 = np.array([0.9, 0.5, 0.1, 0.8, 0.2])
    m2 = np.array([0.4, 0.8, 0.1, 0.5, 0.5])

    rp = SR.rank_product_score(mol, {"cos_mean": m1, "glacier_hybrid": m2})
    assert rp[0] == pytest.approx(-0.5 * (math.log(1.0) + math.log(2.0)))
    assert rp[1] == pytest.approx(-0.5 * (math.log(2.0) + math.log(1.0)))
    assert rp[2] == pytest.approx(-0.5 * (math.log(3.0) + math.log(3.0)))
    assert rp[3] == pytest.approx(-math.log(1.0))
    assert rp[4] == pytest.approx(-math.log(2.0))

    rrf60 = SR.rrf_score(mol, {"cos_mean": m1, "glacier_hybrid": m2}, k=60.0)
    assert rrf60[0] == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)
    assert rrf60[1] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert rrf60[2] == pytest.approx(2.0 / 63.0)
    assert rrf60[3] == pytest.approx(1.0 / 61.0)
    assert rrf60[4] == pytest.approx(1.0 / 62.0)


def test_rich_spectrum_metrics_matches_simulated_and_coverage() -> None:
    """Verify rich_spectrum_metrics matches simulated.cosine & entropy_similarity exactly, and computes fwd_cov/rev_miss."""
    cut = 200.0
    mmz = np.array([100.0, 150.0], np.float64)
    # Linear intensities [0.8, 0.2] -> unit sqrt weights
    mw = np.sqrt(np.array([0.8, 0.2], np.float64))
    # Simulation matches peak 100.0 (intensity 0.3) and predicts an extra missing peak at 180.0 (intensity 0.7)
    smz = np.array([100.0, 180.0], np.float64)
    sit = np.array([0.3, 0.7], np.float64)

    c, e, fwd_cov, rev_miss = SR.rich_spectrum_metrics(cut, mmz, mw, smz, sit)
    assert c == pytest.approx(SIM.cosine(cut, mmz, mw, smz, sit), abs=1e-12)
    assert e == pytest.approx(SIM.entropy_similarity(cut, mmz, mw, smz, sit), abs=1e-12)
    assert fwd_cov == pytest.approx(0.8, abs=1e-12)   # 80% of query intensity explained
    assert rev_miss == pytest.approx(0.7, abs=1e-12)  # 70% of simulated intensity missing from query

    # Empty simulation
    c0, e0, f0, r0 = SR.rich_spectrum_metrics(cut, mmz, mw, np.zeros(0), np.zeros(0))
    assert (c0, e0, f0, r0) == (0.0, 0.0, 0.0, 1.0)


def test_strict_fold_isolation_and_external_check_exclusion() -> None:
    """Verify zero train/inner_val/outer_test overlap and strict exclusion of external_check."""
    folds = ["0", "1", "2", "3", "4", "external_check", "0", "external_check", "2", "4"]
    datasets = ["enveda", "enveda", "pub", "pub", "gnps", "enveda", "gnps", "pub", "gnps", "pub"]

    splits = SR.make_nested_cv_splits(folds)
    assert set(splits.keys()) == {"0", "1", "2", "3", "4"}
    all_test = set()
    for fk, sp in splits.items():
        tr, va, te = set(sp["train"].tolist()), set(sp["inner_val"].tolist()), set(sp["outer_test"].tolist())
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
        # external_check rows (indices 5 and 7) NEVER appear anywhere in CV!
        assert 5 not in tr and 5 not in va and 5 not in te
        assert 7 not in tr and 7 not in va and 7 not in te
        all_test |= te
    assert all_test == {0, 1, 2, 3, 4, 6, 8, 9}

    lodo = SR.make_lodo_split(datasets, folds, train_datasets=["pub", "gnps"], test_datasets=["enveda"], val_fold="4")
    tr_l, va_l, te_l = set(lodo["train"].tolist()), set(lodo["inner_val"].tolist()), set(lodo["outer_test"].tolist())
    assert tr_l.isdisjoint(va_l) and tr_l.isdisjoint(te_l) and va_l.isdisjoint(te_l)
    assert 7 not in tr_l and 7 not in va_l  # external_check excluded from LODO train/val!
    assert te_l == {0, 1, 5}


def test_zero_variance_train_feature_masking_and_end_to_end_training() -> None:
    """Zero-variance features on train (e.g., negative GLACIER on GNPS-only LODO) must not inject noise at test time."""
    rng = np.random.default_rng(99)
    M, K, D = 30, 8, 6
    fnames = [f"cos_m{i}" for i in range(D)]
    X = rng.normal(size=(M, K, D)).astype(np.float32)
    X[:, :, -1] = 0.0  # Feature D-1 is identically 0 during training!
    # True answer has highest feature 0
    labels = np.zeros((M, K), dtype=np.float32)
    for m in range(M):
        best = int(np.argmax(X[m, :, 0]))
        labels[m, best] = 1.0
    mask = np.ones((M, K), dtype=bool)
    row_idx = np.arange(M * K, dtype=np.int64).reshape(M, K)
    packed = SR.PackedShortlists(
        X=X, mask=mask, labels=labels, row_indices=row_idx,
        mol_ids=[f"m{i}" for i in range(M)],
        datasets=np.array(["ds0"] * M, dtype=object),
        folds=np.array([str(i % 5) for i in range(M)], dtype=object),
        feature_names=fnames,
    )
    for loss_name in ("listnet_ce", "lambdarank_mrr"):
        cfg = SR.TrainConfig(d_model=16, n_heads=2, n_layers=1, dim_ff=32, dropout=0.0, loss_name=loss_name, max_epochs=8, batch_size=16)
        model, info = SR.train_setrank_model(packed, np.arange(24), np.arange(24, 30), cfg)
        assert info["n_params"] > 0
        # At test time, perturb unseen zero-variance feature D-1 wildly: outputs must be bit-identical!
        X_te = X[24:].copy()
        X_te_pert = X_te.copy()
        X_te_pert[:, :, -1] = 1000.0
        p1 = SR.predict_setrank_padded(model, X_te, mask[24:])
        p2 = SR.predict_setrank_padded(model, X_te_pert, mask[24:])
        assert np.allclose(p1, p2, atol=1e-6)

        nc = SR.null_query_control(model, packed, np.arange(24, 30), seed=0)
        assert nc["zeroed_max_logit_spread"] < 1e-5

