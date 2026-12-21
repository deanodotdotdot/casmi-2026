"""F7-AnaCross: retrieval rules, cross-slate masking, exact blind and stereo controls, equivariance, conditioning
gradients, physics kernels and the donor-null loss (synthetic data only; no reference, no RDKit search)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import pack_builder as PB
from pipeline.orth_anacross import physics as PH
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross import train as T
from pipeline.orth_anacross.model import AnaCross, AnaCrossConfig

SMALL = dict(d=64, n_heads=4, enc_layers=1, cross_layers=2, slate_layers=1, agg_heads=4, n_fourier=8, dropout=0.0)


@pytest.fixture(scope="module")
def pack(tmp_path_factory) -> T.PackData:
    p = PB.build_synthetic_pack(tmp_path_factory.mktemp("anacross") / "pack", seed=3)
    return T.PackData(p)


def _model(seed: int = 0) -> AnaCross:
    torch.manual_seed(seed)
    return AnaCross(AnaCrossConfig(**SMALL)).eval()


def _entries(d: T.PackData, n: int = 6) -> list[tuple[int, list[int]]]:
    out = []
    for i in range(n):
        cs, _ = d.slate(i)
        out.append((int(d.answer_spectra(int(cs[0]))[0]), [int(c) for c in cs]))
    return out


# ----------------------------------------------------------------------------- retrieval


def _toy_refstructs(n: int = 40, seed: int = 0) -> tuple[R.RefStructs, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.random(C.FP_BITS) < 0.05
    bits = np.array([base ^ (rng.random(C.FP_BITS) < 0.01 * (1 + i % 5)) for i in range(n)])
    fp = np.packbits(bits, axis=1)
    keys = [f"KEY{i:011d}-AAAAAAAAAA-N" for i in range(n)]
    ik14 = [k[:14] for k in keys]
    mass = 300.0 + rng.uniform(-50, 50, n)
    mass[-1] = 900.0  # outside every window
    return R.RefStructs(keys, [f"C{i}" for i in range(n)], ik14, mass, fp), bits


def test_struct_topm_is_strictly_non_self_non_ban_and_windowed() -> None:
    rs, bits = _toy_refstructs()
    q = np.arange(6)
    allowed = np.ones(len(rs), bool)
    banned = np.array([7, 8, 9])
    allowed[banned] = False
    ids = np.array([rs.identity_codes(rs.keys[i], rs.ik14[i]) for i in q], np.int64)
    rows, tt = R.struct_topm(rs, rs.fp[q], rs.mass[q], ids, allowed, m=C.N_STORE, threads=1)
    for i in q:
        got = rows[i][rows[i] >= 0]
        assert len(got) > 0
        assert i not in got  # strictly non-self (the identity code excludes the query's own row)
        assert not np.isin(got, banned).any()  # never a banned row
        assert np.all(np.abs(rs.mass[got] - rs.mass[i]) <= C.STRUCT_WINDOW_DA)
        assert np.all(tt[i][rows[i] >= 0] >= C.STRUCT_MIN_T)
        assert np.all(np.diff(tt[i][rows[i] >= 0]) <= 1e-12)  # best first
        a, b = bits[i], bits[got[0]]
        assert tt[i][0] == pytest.approx((a & b).sum() / (a | b).sum(), abs=1e-9)


def test_banned_mask_matches_key_and_ik14() -> None:
    keys = np.array(["AAAAAAAAAAAAAA-BBBBBBBBBB-N", "CCCCCCCCCCCCCC-DDDDDDDDDD-N", "EEEEEEEEEEEEEE-FFFFFFFFFF-N"], dtype=object)
    ik = np.array(["", "ZZZZZZZZZZZZZZ", "EEEEEEEEEEEEEE"], dtype=object)
    m = PB.banned_mask([keys, ik], {"AAAAAAAAAAAAAA-XXXXXXXXXX-N", "ZZZZZZZZZZZZZZ"})
    assert m.tolist() == [True, True, False]


# ----------------------------------------------------------------------------- collation


def test_xset_masking_drops_relatives_that_are_slate_members(pack: T.PackData) -> None:
    hit = 0
    for i in range(len(pack.sl["slate_ptr"]) - 1):
        cs, _ = pack.slate(i)
        cs = np.asarray(cs, np.int64)
        members = set(np.unique(pack.cand["idh"][cs].ravel()).tolist())
        rid, sid, _, _ = T.candidate_relatives(pack, cs, 1, xset=True)
        for r in rid[rid >= 0]:
            assert not (set(pack.rel["idh"][r].tolist()) & members)
        rid0, _, _, _ = T.candidate_relatives(pack, cs, 1, xset=False)
        hit += int((rid0 >= 0).sum() > (rid >= 0).sum())
        assert np.all((rid >= 0) == (sid >= 0))
        assert np.all(rid.shape == (len(cs), C.M_REL))
    assert hit > 0  # the synthetic pack plants member-identical relatives: some slate must lose one


def test_make_batch_canonical_positions_and_dedup(pack: T.PackData) -> None:
    b = T.make_batch(pack, _entries(pack))
    pm, pu = b["pair_mask"].numpy(), b["pair_u"].numpy()
    assert np.all((pu >= 0) == pm)
    assert pu.max() + 1 == b["r_mz"].shape[0]  # unique relative spectra only
    for j, (_, cs) in enumerate(_entries(pack)):
        p = b["pos"][j, :len(cs)].numpy()
        assert sorted(p.tolist()) == list(range(len(cs)))


# ----------------------------------------------------------------------------- model controls


def test_config_forbids_instrument_token_and_stereo() -> None:
    assert AnaCrossConfig().use_instrument_token is False and AnaCrossConfig().strip_stereo is True
    with pytest.raises(ValueError):
        AnaCrossConfig(use_instrument_token=True)
    with pytest.raises(ValueError):
        AnaCrossConfig(strip_stereo=False)


def test_p3_blind_is_exactly_zero(pack: T.PackData) -> None:
    m = _model()
    b = T.make_batch(pack, _entries(pack), no_peaks=True)
    with torch.no_grad():
        z = m(b)["z"]
    cm = b["cand_mask"]
    assert torch.all(z[cm] == 0.0)
    assert torch.all(torch.isneginf(z[~cm]))


def test_p3_blind_exactly_zero_in_two_level_scorer(pack: T.PackData) -> None:
    m = _model()
    ents = _entries(pack)
    uq, uc, ju = [], [], []
    for q, cs in ents:
        ju.append([len(uq) + i for i in range(len(cs))])
        uq += [q] * len(cs)
        uc += cs
    K = max(map(len, ju))
    jarr = np.array([j + [-1] * (K - len(j)) for j in ju], np.int64)
    zb = SC.score_bundle(m, pack, np.array(uq), np.array(uc), jarr, torch.device("cpu"), no_peaks=True, log=lambda *_: None)
    assert np.nanmax(np.abs(zb)) == 0.0
    zr = SC.score_bundle(m, pack, np.array(uq), np.array(uc), jarr, torch.device("cpu"), log=lambda *_: None)
    with torch.no_grad():
        ref = m(T.make_batch(pack, ents, xset=False))["z"]
    for j, (_, cs) in enumerate(ents):  # two-level == one-pass forward (no cross-set mask in either)
        want = T.input_order(ref, T.make_batch(pack, ents, xset=False)["pos"], j, len(cs))
        np.testing.assert_allclose(zr[j, :len(cs)], want, atol=1e-4)
    assert np.all(np.isfinite(zr[jarr >= 0]))


def test_p3_stereo_is_exactly_zero_by_construction() -> None:
    a = C.strip_smiles("C[C@H](N)C(=O)O")
    b = C.strip_smiles("C[C@@H](N)C(=O)O")
    c = C.strip_smiles("CC(N)C(=O)O")
    assert a == b == c
    ra, rb = C.chem_record(a), C.chem_record(b)
    for k in ("fp1", "fp2", "fp3", "fpm"):
        assert np.array_equal(ra[k], rb[k])
    # enantiomers map to one node, so every model input (and therefore every score) is identical


def test_permutation_equivariance(pack: T.PackData) -> None:
    m = _model()
    ents = _entries(pack)
    rng = np.random.default_rng(0)
    perm = [(q, list(np.asarray(cs)[rng.permutation(len(cs))])) for q, cs in ents]
    with torch.no_grad():
        z1 = m(T.make_batch(pack, ents))["z"]
        z2 = m(T.make_batch(pack, perm))["z"]
    b1, b2 = T.make_batch(pack, ents), T.make_batch(pack, perm)
    for j, ((_, c1), (_, c2)) in enumerate(zip(ents, perm)):
        s1 = dict(zip(c1, T.input_order(z1, b1["pos"], j, len(c1))))
        s2 = dict(zip(c2, T.input_order(z2, b2["pos"], j, len(c2))))
        for c in c1:
            assert s1[c] == pytest.approx(s2[c], abs=1e-5)


def test_conditioning_embeddings_receive_gradient(pack: T.PackData) -> None:
    m = _model().train()
    s = T.Sampler(pack, seed=1, n_slates=6, n_pairs=3)
    item = T.collate_step(pack, s.draw(0), 0)
    loss, _ = T.step_losses(m, item, twin_margin=1.0, lambda_twin=0.5, lambda_blind=1.0, lambda_null=0.5)
    loss.backward()
    e = m.enc
    for name, w in (("adduct", e.adduct_emb.weight), ("polarity", e.polarity_emb.weight), ("ce_kind", e.ce_kind_emb.weight),
                    ("ce_val", e.ce_val.weight)):
        assert w.grad is not None and float(w.grad.norm()) > 0, name
    assert float(e.adduct_emb.weight.grad[0].norm()) > 0 or float(e.polarity_emb.weight.grad[0].norm()) > 0  # unknown rows
    assert all(v > 0 for v in m.conditioning_norms().values())


def test_donor_null_loss_is_finite_with_gradient(pack: T.PackData) -> None:
    m = _model().train()
    s = T.Sampler(pack, seed=2, n_slates=8, n_pairs=2)
    item = T.collate_step(pack, s.draw(3), 3)
    assert "d_mz" in item["bs"] and bool(item["bs"]["d_valid"].any())
    loss, parts = T.step_losses(m, item, twin_margin=1.0, lambda_twin=0.0, lambda_blind=0.0, lambda_null=1.0)
    assert np.isfinite(parts["null"]) and parts["null"] >= 0
    m.zero_grad()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert sum(float(p.grad.norm()) for p in m.cross.parameters() if p.grad is not None) > 0  # flows through the donor pass


# ----------------------------------------------------------------------------- physics


def _spec(mz: list[float], it: list[float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.tensor([mz]), torch.tensor([it]), torch.ones(1, len(mz), dtype=torch.bool)


def test_physics_direct_and_dm_shifted_kernels() -> None:
    qm, qi, qk = _spec([100.0, 150.0, 200.0], [1.0, 0.5, 0.25])
    rm, ri, rk = _spec([100.0, 150.0, 200.0], [1.0, 0.5, 0.25])
    one = torch.ones(1, dtype=torch.bool)
    v = PH.physics_vector(qm, qi, qk, torch.tensor([400.0]), rm, ri, rk, torch.tensor([400.0]), torch.tensor([0.0]), one, one)
    names = dict(zip(PH.PHYS_NAMES, v[0].tolist()))
    assert names["direct_cos"] == pytest.approx(1.0, abs=1e-5)
    assert names["direct_ent"] == pytest.approx(1.0, abs=1e-5)
    # relative shifted by dM = +14.01565 (one CH2): the direct kernel misses, the shifted kernel matches exactly
    dm = 14.01565
    rm2 = rm - dm
    v2 = PH.physics_vector(qm, qi, qk, torch.tensor([400.0]), rm2, ri, rk, torch.tensor([400.0 - dm]),
                           torch.tensor([dm]), one, one)
    n2 = dict(zip(PH.PHYS_NAMES, v2[0].tolist()))
    assert n2["direct_cos"] == pytest.approx(0.0, abs=1e-6)
    assert n2["shifted_cos"] == pytest.approx(1.0, abs=1e-5)
    assert n2["modcos"] == pytest.approx(1.0, abs=1e-5)
    bf = PH.bias_features(qm, qi, rm2, ri, torch.tensor([dm]))
    assert bf.shape == (1, 3, 3, PH.N_BIAS)
    assert torch.allclose(torch.diagonal(bf[0, :, :, 1]), torch.ones(3), atol=1e-5)  # shifted kernel on the diagonal
    assert float(torch.diagonal(bf[0, :, :, 0]).max()) < 1e-6  # direct kernel off


def test_physics_zero_without_query_peaks() -> None:
    qm, qi = torch.zeros(1, 3), torch.zeros(1, 3)
    qk = torch.zeros(1, 3, dtype=torch.bool)
    rm, ri, rk = _spec([100.0, 150.0, 200.0], [1.0, 0.5, 0.25])
    one = torch.ones(1, dtype=torch.bool)
    v = PH.physics_vector(qm, qi, qk, torch.tensor([400.0]), rm, ri, rk, torch.tensor([400.0]), torch.tensor([0.0]), one, one)
    assert torch.all(v[0, :-2] == 0.0)


def test_bundle_roundtrip(tmp_path: Path, pack: T.PackData) -> None:
    uq, uc, ju = np.array([0, 0]), np.array([1, 2]), np.array([[0, 1]])
    p = SC.save_bundle(tmp_path / "b.npz", pack, uq, uc, ju, {"n_real_jobs": np.array([1])})
    st, a, b, c, extra = SC.load_bundle(p)
    assert np.array_equal(a, uq) and np.array_equal(b, uc) and np.array_equal(c, ju) and int(extra["n_real_jobs"][0]) == 1
    for k in pack.cand:
        assert np.array_equal(st.cand[k], pack.cand[k])


def _all_empty_entries(d: T.PackData, n: int = 3) -> list[tuple[int, list[int]]]:
    empty = np.flatnonzero((d.cand["rel_idx"] < 0).all(1))
    assert len(empty) >= 2 * n, "the synthetic pack plants candidates without relatives"
    return [(int(d.answer_spectra(int(empty[2 * i]))[0]), [int(empty[2 * i]), int(empty[2 * i + 1])]) for i in range(n)]


def test_all_empty_relative_batch_forward_backward(pack: T.PackData) -> None:
    """A batch in which no candidate has a relative (pair_mask.sum() == 0, as real pack slate 2095) must not crash: every
    candidate gets the learned empty vector, z is finite, and the gradient is finite and reaches the empty vector."""
    ents = _all_empty_entries(pack)
    m = _model().train()
    b = T.make_batch(pack, ents)
    assert int(b["pair_mask"].sum()) == 0
    out = m(b)
    cm = b["cand_mask"]
    assert torch.isfinite(out["z"][cm]).all() and torch.isfinite(out["real"][cm]).all()
    loss = out["real"][cm].pow(2).sum() + out["z"][cm].pow(2).sum() + out["blind"][cm].pow(2).sum()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert m.empty.grad is not None and float(m.empty.grad.norm()) > 0
    with torch.no_grad():  # the two-level scorer takes the same path
        cr, cb = m.eval().cand_vectors(b, "q")
    assert torch.equal(cr[cm], m.empty.expand_as(cr)[cm].to(cr.dtype))
    assert torch.equal(cb[cm], m.empty.expand_as(cb)[cm].to(cb.dtype))


def test_all_empty_relative_training_step(pack: T.PackData) -> None:
    """The full step loss (slate, blind, donor-null) on an all-empty-relative slate batch is finite with finite gradients."""
    ents = _all_empty_entries(pack, 2)
    donors = [int(pack.answer_spectra(int(np.flatnonzero((pack.cand["rel_idx"] >= 0).any(1))[0]))[0])] * len(ents)
    b = T.make_batch(pack, ents, donors=donors)
    assert int(b["pair_mask"].sum()) == 0
    m = _model().train()
    out = m(b, queries=("q", "d"))
    cm = b["cand_mask"]
    loss = T.masked_sq_mean(out["d"]["z"], cm) + out["q"]["real"][cm].logsumexp(0) + T.blind_penalty(out["q"]["blind"], cm)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
