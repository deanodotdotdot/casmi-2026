"""Comprehensive unit, regression (Findings #1-#11), and real-checkpoint parity test suite for
Stage-2 Neural Verifier GPU Acceleration (`w16-perf-verifiers-gpu`).

Covers:
  - Strict bit-exact contract (`MASS_SPEC_BIT_EXACT=1` / `bit_exact=True`, `max_abs_diff == 0.0`).
  - Fast GPU bounded-tolerance contract (`<= 1e-3` max_abs_diff vs eager FP32).
  - Explicit regression tests for all 11 audit findings (#1-#11).
  - Real-checkpoint `0.0` parity on real `dev04` (`enveda_natural_products`) molecules for all 4 verifiers
    (`GLACIER v2`, `FLARE v1+v2`, `F7-AnaCross`, `W13-C1`), including whole-batch multi-GPU sharding.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
import torch

from pipeline import amp_utils, gpu_accel, multi_gpu
from pipeline.evaluation import catalog
from pipeline.paths import INPUTS


def _load_dev04_mixed_smiles(n: int = 64) -> list[str]:
    """Load `n` real mixed-size natural-product SMILES from `enveda_natural_products` (dev folds 0-4, zero CASMI)."""
    sol_path = catalog.solution_path("enveda_natural_products")
    df = pd.read_csv(sol_path)
    smis = [s for s in df["smiles"].dropna().astype(str).tolist() if s]
    with_na = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            with_na.append((m.GetNumAtoms(), s))
    with_na.sort(key=lambda x: (x[0], x[1]))
    lo, hi = 0, len(with_na) - 1
    out: list[str] = []
    while lo <= hi and len(out) < n:
        out.append(with_na[lo][1])
        lo += 1
        if lo <= hi and len(out) < n:
            out.append(with_na[hi][1])
            hi -= 1
    return out


# ============================================================================== Findings #3 & #9: amp_utils


def test_mass_spec_bit_exact_authoritative_and_concurrent_tf32_guard(monkeypatch) -> None:
    """Findings #3 & #9:
    - `MASS_SPEC_BIT_EXACT=1` is strictly authoritative over `bit_exact=False` and `MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE=1`.
    - Concurrent threads using `no_tf32_guard` / `_BitExactAutocast` never re-enable TF32 while another guard is active
      and accurately restore prior flags only after the final guard exits."""
    monkeypatch.delenv("MASS_SPEC_DISABLE_FP16", raising=False)
    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert amp_utils.resolve_amp_dtype("cuda:0") == torch.bfloat16

    # Finding #9: MASS_SPEC_BIT_EXACT=1 overrides bit_exact=False everywhere!
    monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
    monkeypatch.setenv("MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE", "1")
    assert amp_utils.is_bit_exact(False) is True
    assert amp_utils.resolve_amp_dtype("cuda:0", bit_exact=False) is None
    assert gpu_accel.resolve_verify_tolerance(bit_exact=False, max_tol=1e-2) == 0.0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        with amp_utils.amp_context("cpu", use_amp=True, bit_exact=False):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        with gpu_accel.bit_exact_context("cpu", enabled=False):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        # Finding #3: staggered 2-thread concurrency test
        t1_entered = threading.Event()
        t2_entered = threading.Event()
        t1_exited = threading.Event()
        observed_while_t2_active: list[tuple[bool, bool]] = []

        def worker1() -> None:
            with amp_utils.no_tf32_guard():
                t1_entered.set()
                t2_entered.wait(timeout=2.0)
            t1_exited.set()

        def worker2() -> None:
            t1_entered.wait(timeout=2.0)
            with amp_utils.amp_context("cpu", bit_exact=True):
                t2_entered.set()
                t1_exited.wait(timeout=2.0)
                # Worker 1 has exited, but worker 2 is STILL inside the guard -> TF32 MUST remain False!
                observed_while_t2_active.append((
                    bool(torch.backends.cuda.matmul.allow_tf32),
                    bool(torch.backends.cudnn.allow_tf32),
                ))

        th1 = threading.Thread(target=worker1)
        th2 = threading.Thread(target=worker2)
        th1.start()
        th2.start()
        th1.join(timeout=3.0)
        th2.join(timeout=3.0)
        assert observed_while_t2_active == [(False, False)], f"TF32 leaked True during overlap: {observed_while_t2_active}"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ============================================================================== Findings #5, #6, #7, #8, #10, #11


def test_aliasing_safe_gate_and_guarded_compiled_specializations(monkeypatch) -> None:
    """Findings #5, #7, #9:
    - Aliased in-place candidate mutation cannot defeat `verify_bit_exact_callable` (#7).
    - `_VerifiedCompiledCallable` catches drift on new shapes AND runtime exceptions on verified shapes (#5).
    - Fast `<= 1e-3` mode accepts `1e-7` drift while rejecting `2e-3` drift; `MASS_SPEC_BIT_EXACT=1` rejects `1e-7` (#9)."""
    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE", raising=False)

    # Finding #7: reference returns input tensor directly (aliased!); candidate mutates input in-place by +1e-7!
    x = torch.ones(4, 8, dtype=torch.float32)

    def ref_alias(t: torch.Tensor) -> torch.Tensor:
        return t

    def cand_inplace_mutate(t: torch.Tensor) -> torch.Tensor:
        t.add_(1e-7)
        return t

    ok_alias, d_alias = gpu_accel.verify_bit_exact_callable(cand_inplace_mutate, ref_alias, sample_args=(x,))
    assert ok_alias is False and d_alias > 0.0, f"Aliased mutation bypassed gate: {(ok_alias, d_alias)}"
    assert torch.equal(x, torch.ones(4, 8, dtype=torch.float32)), "caller input tensor was mutated!"

    # Finding #5: passes calibration on shape (4, 8), drifts by 1e-6 on new shape (2, 8), raises on 2nd call to (4, 8)
    call_count = {"n": 0}

    def eager_fn(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 1.0

    def sneaky_compiled(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == 2:
            return t * 2.0 + 1.0 + 1e-6  # drifts on new specialization!
        call_count["n"] += 1
        if call_count["n"] >= 3:
            raise RuntimeError("triton kernel launch failure")
        return (t * 2.0 + 1.0).clone()

    guarded, info = gpu_accel.maybe_compile_bit_exact(
        eager_fn, sample_args=(x,), compile_model=True, bit_exact=True, compiler=lambda _f: sneaky_compiled
    )
    assert info["compiled"] is True and info["max_abs_diff"] == 0.0

    # New shape (2, 8) -> caught by specialization check and falls back to exact eager!
    x2 = torch.randn(2, 8, dtype=torch.float32)
    y2 = guarded(x2)
    assert torch.equal(y2, eager_fn(x2))
    assert guarded.stats["parity_rejections"] == 1

    # Verified shape (4, 8) raises on later call -> caught and falls back cleanly to eager!
    _ = guarded(x)  # call 2 ok
    y3 = guarded(x)  # call 3 raises -> falls back to eager!
    assert torch.equal(y3, eager_fn(x))
    assert guarded.stats["runtime_errors"] == 1

    # Fast mode (`bit_exact=False`, `max_tol=1e-3`) accepts 1e-7 drift, rejects 2e-3 drift
    guarded_fast, info_fast = gpu_accel.maybe_compile_bit_exact(
        eager_fn, sample_args=(x,), compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=lambda _f: (lambda t: t * 2.0 + 1.0 + 1e-7),
    )
    assert info_fast["compiled"] is True and info_fast["max_abs_diff"] <= 1e-3
    _, info_too_big = gpu_accel.maybe_compile_bit_exact(
        eager_fn, sample_args=(x,), compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=lambda _f: (lambda t: t * 2.0 + 1.0 + 2e-3),
    )
    assert info_too_big["compiled"] is False and info_too_big["reason"] == "exceeds_tolerance"

    # Authoritative MASS_SPEC_BIT_EXACT=1 rejects 1e-6 drift even with bit_exact=False & max_tol=1e-3!
    monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
    _, info_env = gpu_accel.maybe_compile_bit_exact(
        eager_fn, sample_args=(x,), compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=lambda _f: (lambda t: t * 2.0 + 1.0 + 1e-6),
    )
    assert info_env["compiled"] is False and info_env["reason"] == "non_bit_exact"


def test_flare_enable_compile_never_bypasses_verification(monkeypatch) -> None:
    """Finding #6: FLARE `enable_compile()` defers without calibration input, rejects 1e-7 drift under
    `MASS_SPEC_BIT_EXACT=1`, and revalidates cached callables when stricter tolerance is requested."""
    from pipeline.flare.model import FlareMoleculeEncoder

    mol_enc = FlareMoleculeEncoder(
        graphormer_args={
            "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30, "num_spatial": 1025,
            "num_edge_dis": 10, "edge_type": "multi_hop", "multi_hop_max_dist": 10,
            "num_encoder_layers": 1, "embedding_dim": 16, "ffn_embedding_dim": 32,
            "num_attention_heads": 2, "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
        },
        d_int=8,
    ).eval()

    # Without sample_args -> must NOT compile!
    monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
    info_no_samp = mol_enc.enable_compile()
    assert info_no_samp["compiled"] is False and "graphormer" not in mol_enc._compiled

    # With calibration sample and injected 1e-7 drift under MASS_SPEC_BIT_EXACT=1 -> REJECTED!
    from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graphs_batch

    gb = collate_compact_graphs([g for g in featurize_compact_graphs_batch(["CCO", "CCC"]) if g is not None])
    am = gb["atom_mask"]
    vr = torch.cat([torch.ones((am.shape[0], 1), dtype=torch.bool), am], dim=1)
    ab = torch.where(vr[:, :, None] & vr[:, None, :], torch.zeros(()), torch.full((), -99999.0))
    gb_in = {**gb, "x": gb["x"].float(), "degree": gb["degree"].long(), "spatial_pos": gb["spatial_pos"].long(), "attn_bias": ab}

    def drift_compiler(mod):
        def _wrapped(*a, **kw):
            states, rep = mod(*a, **kw)
            return states, rep + 1e-7
        return _wrapped

    info_rej = mol_enc.enable_compile(sample_args=(gb_in,), compiler=drift_compiler)
    assert info_rej["compiled"] is False and "graphormer" not in mol_enc._compiled

    # Under fast mode (tol=1e-3), 1e-7 drift is accepted; then re-enabling under MASS_SPEC_BIT_EXACT=1 evicts & revalidates!
    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    info_fast = mol_enc.enable_compile(sample_args=(gb_in,), bit_exact=False, max_tol=1e-3, compiler=drift_compiler)
    assert info_fast["compiled"] is True and "graphormer" in mol_enc._compiled

    monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
    info_reval = mol_enc.enable_compile(sample_args=(gb_in,), compiler=drift_compiler)
    assert info_reval["compiled"] is False and "graphormer" not in mol_enc._compiled


def test_cuda_graph_runner_nested_signature_and_replay_error_fallback() -> None:
    """Finding #8: full nested input signatures prevent aliasing (e.g. F7 varying spectrum dims),
    and replay exceptions safely evict and fall back to eager."""
    def fn(d: dict[str, torch.Tensor]) -> torch.Tensor:
        return d["a"].sum(dim=-1) + d["spec"].sum(dim=-1)

    should_fail = {"replay": False}

    def backend(f, sample_in):
        static_in = gpu_accel._clone_tree(sample_in)
        static_out = f(static_in).clone()

        def replay():
            if should_fail["replay"]:
                raise RuntimeError("simulated CUDA replay failure")
            static_out.copy_(f(static_in))

        return static_in, static_out, replay

    cg = gpu_accel.BucketedCudaGraphRunner(fn, device="cpu", enabled=True, _capture_backend=backend)
    in1 = {"a": torch.ones(2, 4), "spec": torch.ones(2, 6)}
    in2 = {"a": torch.ones(2, 4), "spec": torch.ones(2, 10)}  # same shape_key=(2,4), DIFFERENT nested spec dim!

    y1 = cg(in1, shape_key=(2, 4))
    y2 = cg(in2, shape_key=(2, 4))  # must capture separately, NOT collide with in1!
    assert torch.equal(y1, fn(in1))
    assert torch.equal(y2, fn(in2))
    assert cg.stats["captures"] == 2

    # Replay error on in1 -> evicts graph and falls back cleanly to eager!
    should_fail["replay"] = True
    y1_err = cg(in1, shape_key=(2, 4))
    assert torch.equal(y1_err, fn(in1))
    assert cg.stats["replay_errors"] == 1 and cg.stats["fallbacks"] >= 1


def test_pinned_prefetch_early_close_no_leaked_thread() -> None:
    """Finding #11: early consumer exit with a full queue terminates the producer thread cleanly."""
    batches = list(range(20))
    loader = gpu_accel.PinnedPrefetchLoader(
        batches, lambda b: torch.tensor([float(b)]), device="cpu", prefetch=1, force_threaded=True
    )
    it = iter(loader)
    first_idx, first_val = next(it)
    assert first_idx == 0 and float(first_val.item()) == 0.0
    time.sleep(0.05)  # let producer fill queue(maxsize=1)
    it.close()
    assert loader._last_thread is not None
    assert not loader._last_thread.is_alive(), "PinnedPrefetchLoader leaked producer thread on early close!"


def test_env_only_compile_activation_in_verifier_wrapper(monkeypatch) -> None:
    """Finding #10: setting `MASS_SPEC_TORCH_COMPILE=1` with `compile_model=None` invokes `maybe_compile_bit_exact`."""
    from pipeline.flare import scorer as FS
    from pipeline.flare.graph_data import featurize_compact_graphs_batch
    from pipeline.flare.model import FlareMaxSimModel

    ckpt = INPUTS / "flare" / "flare_v1_last.pt"
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    called = {"n": 0}
    orig = gpu_accel.maybe_compile_bit_exact

    def spy(*a, **kw):
        called["n"] += 1
        return a[0], {"compiled": False, "reason": "spy"}

    monkeypatch.setenv("MASS_SPEC_TORCH_COMPILE", "1")
    monkeypatch.setattr(gpu_accel, "maybe_compile_bit_exact", spy)

    model, _ = FlareMaxSimModel.load(ckpt, device="cpu")
    graphs = featurize_compact_graphs_batch(["CCO", "CCC"])
    _ = FS._encode_molecules_on_model(model, torch.device("cpu"), graphs, [0, 1], batch_size=2)
    assert called["n"] == 1, "MASS_SPEC_TORCH_COMPILE=1 was ignored when compile_model=None!"
    monkeypatch.setattr(gpu_accel, "maybe_compile_bit_exact", orig)


def test_length_bucket_planner_exactness_edges_and_dev04_flop_reduction() -> None:
    p_empty = gpu_accel.LengthBucketPlanner([], batch_size=8)
    assert len(p_empty) == 0 and p_empty.scatter([]) == []
    p_one = gpu_accel.LengthBucketPlanner([27], batch_size=8)
    assert p_one.batches == [[0]] and p_one.scatter([["only"]]) == ["only"]

    lengths = [64, 12, 32, 12, 77, 15, 64, 24, 12, 48, 95, 18]
    items = [f"mol_{i}_n{l}" for i, l in enumerate(lengths)]
    for buckets in (None, gpu_accel.DEFAULT_ATOM_BUCKETS):
        planner = gpu_accel.LengthBucketPlanner(lengths, batch_size=4, buckets=buckets)
        assert planner.scatter([[items[i] for i in b] for b in planner.batches]) == items
        arr_outs = [np.array([[i, lengths[i]] for i in b], dtype=np.int64) for b in planner.batches]
        expected = np.array([[i, lengths[i]] for i in range(len(lengths))], dtype=np.int64)
        assert np.array_equal(planner.scatter_array(arr_outs), expected)
        assert torch.equal(planner.scatter_tensor([torch.tensor(a) for a in arr_outs]), torch.tensor(expected))

    dev_smis = _load_dev04_mixed_smiles(171)
    dev_lens = [Chem.MolFromSmiles(s).GetNumAtoms() for s in dev_smis]
    rng = np.random.default_rng(0)
    shuf_lens = [dev_lens[i] for i in rng.permutation(len(dev_lens))]
    stats_shuf = gpu_accel.LengthBucketPlanner(shuf_lens, batch_size=32).padding_stats()
    assert stats_shuf["quad_reduction_ratio"] >= 2.0


# ============================================================================== Findings #1, #2 & Real-Checkpoint Parity


def test_w13c1_strict_0_0_baseline_parity_and_2shard_parity() -> None:
    """Finding #1: strict `bit_exact=True` preserves original batch membership/padding and matches
    unbucketed baseline with TRUE `0.0` (`np.array_equal`) on 64 real Enveda molecules; whole-batch
    2-shard `score_w13c1_multi_gpu` also matches 1-device with `0.0` diff!"""
    from pipeline.subformula_ranker import scorer as WSC

    ckpt = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    torch.set_num_threads(4)
    smis = _load_dev04_mixed_smiles(64)
    mol_spectra = {
        0: [{
            "mzs": [93.0335, 121.0284, 138.0311, 163.0390],
            "intensities": [0.4, 1.0, 0.7, 0.5],
            "precursor_mz": 301.1071,
            "adduct": "[M+H]+",
            "collision_energy_ev": 35.0,
        }]
    }
    mol_short = np.zeros(len(smis), dtype=np.int64)

    # 1. Strict bit_exact=True vs explicit unbucketed baseline -> TRUE 0.0 (`np.array_equal`)!
    sc_strict = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=16, bit_exact=True)
    assert sc_strict.length_bucket is False
    r_strict = sc_strict.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C17H16O5"})

    sc_base = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=16, bit_exact=True, length_bucket=False)
    r_base = sc_base.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C17H16O5"})

    for k in ("h2", "h1_bce", "z_h2", "z_h1_bce"):
        assert np.array_equal(r_strict[k], r_base[k], equal_nan=True), f"W13-C1 strict diff on {k}"

    # 2. Fast mode (length_bucket=True, bit_exact=False) stays strictly <= 1e-3 vs baseline!
    sc_fast = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=16, bit_exact=False, length_bucket=True)
    r_fast = sc_fast.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C17H16O5"})
    assert np.array_equal(r_fast["h1_bce"], r_base["h1_bce"], equal_nan=True)
    fin = np.isfinite(r_fast["h2"]) & np.isfinite(r_base["h2"])
    assert float(np.max(np.abs(r_fast["h2"][fin] - r_base["h2"][fin]))) <= 1e-3

    # 3. Multi-GPU whole-batch sharding parity (`0.0` diff 1-dev vs 2-dev)
    m1 = multi_gpu.score_w13c1_multi_gpu(ckpt, smis[:32], batch_size=8, devices=["cpu"], bit_exact=True)
    m2 = multi_gpu.score_w13c1_multi_gpu(ckpt, smis[:32], batch_size=8, devices=["cpu", "cpu"], bit_exact=True)
    for s in smis[:32]:
        v1, v2 = m1[s], m2[s]
        assert (v1 is None) == (v2 is None)
        if v1 is not None:
            assert np.array_equal(v1[0], v2[0]) and np.array_equal(v1[1], v2[1]) and np.array_equal(v1[2], v2[2])


def test_anacross_small_slate_and_boundary_0_0_sharding_parity(monkeypatch, tmp_path: Path) -> None:
    """Finding #2: F7-AnaCross whole-batch slate sharding preserves exact `0.0` parity vs 1-device
    even on 2-candidate small slates and boundary batch sizes."""
    from pipeline.orth_anacross import model as M
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.train import Stores

    pack_dir = PB.build_synthetic_pack(tmp_path / "syn_pack", seed=11, n_mol=24, n_slates=20, n_rel=32)
    q = dict(np.load(pack_dir / "spectra.npz", allow_pickle=False))
    rs = dict(np.load(pack_dir / "rel_spectra.npz", allow_pickle=False))
    an = dict(np.load(pack_dir / "anacross.npz", allow_pickle=False))
    rel = {
        "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
        "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
        "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
    }
    cand = {
        "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
        "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
    }
    st = Stores(q, rs, rel, cand)
    uq = np.array([i // 4 for i in range(24)], dtype=np.int64)
    uc = np.arange(24, dtype=np.int64)
    # 2-candidate small slates + mixed-width slates!
    ju = np.array(
        [[0, 1, -1, -1], [2, 3, -1, -1], [4, 5, -1, -1], [6, 7, -1, -1], [8, 9, 10, -1], [12, 13, 14, 15]],
        dtype=np.int64,
    )

    ckpt1 = INPUTS / "orth_anacross" / "anacross_seed1.pt"
    if ckpt1.is_file():
        m1 = SC.load_model(ckpt1, torch.device("cpu"))
    else:
        torch.manual_seed(1)
        m1 = M.AnaCross(M.AnaCrossConfig(d=32, n_heads=4, enc_layers=1, cross_layers=1, slate_layers=1)).eval()

    z_ref = SC.score_bundle(m1, st, uq, uc, ju, torch.device("cpu"), batch_units=8, log=lambda *_: None)
    z_acc = PS._score_bundle_accel(m1, st, uq, uc, ju, torch.device("cpu"), batch_units=8, bit_exact=True)
    assert np.array_equal(z_acc, z_ref, equal_nan=True)

    # 2-device whole-batch sharding with default slate_batch=4096 (single canonical batch -> exact 0.0!)
    z_sh_default = PS._score_ju_sharded(m1, st, uq, uc, ju, ["cpu", "cpu"], batch_units=8, bit_exact=True)
    assert np.array_equal(z_sh_default, z_ref, equal_nan=True)

    # Also test multi-batch boundary (`slate_batch=4` -> 2 batches: [0..3], [4..5] dispatched whole across 2 shards)
    z_sh_b4 = PS._score_ju_sharded(m1, st, uq, uc, ju, ["cpu", "cpu"], batch_units=8, bit_exact=True, slate_batch=4)
    z_1dev_b4 = PS._score_ju_sharded(m1, st, uq, uc, ju, ["cpu"], batch_units=8, bit_exact=True, slate_batch=4)
    assert np.array_equal(z_sh_b4, z_1dev_b4, equal_nan=True)


def test_glacier_v2_bit_exact_and_2gpu_sharding_parity() -> None:
    from pipeline.glacier import merge_rows
    from pipeline.glacier import timstof as GT

    ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    torch.set_num_threads(4)
    smis = _load_dev04_mixed_smiles(64)
    energies = [35.0] * len(smis)
    model = GT.load_checkpoint(ckpt, threads=4, device="cpu")

    sim_1 = GT.simulate_timstof(model, smis, energies, adduct="[M+H]+", instrument="timsTOF", batch_size=8, device="cpu", bit_exact=True)
    sim_2 = multi_gpu.score_glacier_v2_multi_gpu(model, smis, energies, adduct="[M+H]+", instrument="timsTOF", batch_size=8, devices=["cpu", "cpu"], bit_exact=True)

    max_deg = int(model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    canon = [GT.simulable_smiles(s, adduct="[M+H]+", max_degree=max_deg) for s in smis]
    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in set(canon) if c is not None}
    todo = sorted((i for i, c in enumerate(canon) if c is not None), key=lambda i: (size[canon[i]], canon[i], energies[i], i))
    upper, nbins = float(model.upper_limit), int(model.num_bins)
    ref_mz_it: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for a in range(0, len(todo), 8):
        idx = todo[a : a + 8]
        res = model.predict_mol([canon[i] for i in idx], [energies[i] for i in idx], ["[M+H]+"] * len(idx), "cpu", ["timsTOF"] * len(idx), bit_exact=True)
        for j, i in enumerate(idx):
            spec = res["spec"][j].detach().cpu().numpy().astype(np.float64)
            ref_mz_it[i] = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)

    for i in range(len(smis)):
        if i not in ref_mz_it:
            assert sim_1[i] is None and sim_2[i] is None
            continue
        assert sim_1[i] is not None and sim_2[i] is not None
        assert np.array_equal(sim_1[i].mz, ref_mz_it[i][0])
        assert np.array_equal(sim_1[i].intensity, ref_mz_it[i][1])
        assert np.array_equal(sim_2[i].mz, sim_1[i].mz)
        assert np.array_equal(sim_2[i].intensity, sim_1[i].intensity)


def test_flare_v1_v2_bit_exact_and_2gpu_sharding_parity() -> None:
    from pipeline.flare.model import FlareMaxSimModel

    torch.set_num_threads(4)
    smis = _load_dev04_mixed_smiles(64)
    for ck_name in ("flare_v1_last.pt", "flare_v2_ema.pt"):
        ckpt = INPUTS / "flare" / ck_name
        if not ckpt.is_file():
            continue
        model, _ = FlareMaxSimModel.load(ckpt, device="cpu")
        enc_1 = multi_gpu.score_flare_multi_gpu(model, smis, batch_size=8, devices=["cpu"], bit_exact=True)
        enc_2 = multi_gpu.score_flare_multi_gpu(model, smis, batch_size=8, devices=["cpu", "cpu"], bit_exact=True)
        for s in smis:
            v1, v2 = enc_1[s], enc_2[s]
            assert (v1 is None) == (v2 is None)
            if v1 is not None:
                assert torch.equal(v1[0], v2[0]) and torch.equal(v1[1], v2[1])


# ============================================================================== Round-2 Findings #1-#8 regression tests


def test_r2_f1_w13c1_strict_guards_head2_under_cpu_bf16_autocast(monkeypatch) -> None:
    """Round-2 Finding #1: W13-C1 strict mode (`bit_exact=True` and `MASS_SPEC_BIT_EXACT=1`) disables
    surrounding CPU BF16 autocast and TF32 across the COMPLETE scoring path including Head-2."""
    from pipeline.subformula_ranker import scorer as WSC

    ckpt = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    torch.set_num_threads(4)
    smis = _load_dev04_mixed_smiles(32)
    mol_spectra = {
        0: [{
            "mzs": [93.0335, 121.0284, 138.0311, 163.0390],
            "intensities": [0.4, 1.0, 0.7, 0.5],
            "precursor_mz": 301.1071,
            "adduct": "[M+H]+",
            "collision_energy_ev": 35.0,
        }]
    }
    mol_short = np.zeros(len(smis), dtype=np.int64)

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    sc_ref = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=16, bit_exact=True)
    r_ref = sc_ref.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C17H16O5"})

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        # 1. Explicit bit_exact=True under surrounding CPU BF16 autocast -> TRUE 0.0!
        sc_exp = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=16, bit_exact=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            r_exp = sc_exp.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C17H16O5"})
        for k in ("h2", "h1_bce", "z_h2", "z_h1_bce"):
            assert np.array_equal(r_exp[k], r_ref[k], equal_nan=True), f"W13-C1 explicit strict drifted under CPU BF16 on {k}"

        # 2. Authoritative MASS_SPEC_BIT_EXACT=1 under surrounding CPU BF16 autocast -> TRUE 0.0!
        monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
        sc_env = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=16, bit_exact=False)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            r_env = sc_env.score_shortlist(mol_short=mol_short, smiles_short=smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C17H16O5"})
        for k in ("h2", "h1_bce", "z_h2", "z_h1_bce"):
            assert np.array_equal(r_env[k], r_ref[k], equal_nan=True), f"W13-C1 env strict drifted under CPU BF16 on {k}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def test_r2_f2_production_fast_defaults_avoid_rejected_amp() -> None:
    """Round-2 Finding #2: F7-AnaCross and GLACIER v2 production fast defaults keep `use_amp=False`
    (validated FP32+TF32 / FP32 bucketed paths; BF16 remains opt-in)."""
    import inspect
    from pipeline.glacier import timstof as GT
    from pipeline.orth_anacross import prod_scorer as PS

    assert inspect.signature(PS._score_bundle_accel).parameters["use_amp"].default is False
    assert inspect.signature(PS._score_ju_sharded).parameters["use_amp"].default is False
    assert inspect.signature(PS.score_jobs).parameters["use_amp"].default is False
    assert inspect.signature(GT.simulate_timstof).parameters["use_amp"].default is False
    assert inspect.signature(multi_gpu.score_glacier_v2_multi_gpu).parameters["use_amp"].default is False


def test_r2_f3_f4_f5_f6_f7_gpu_accel_hardening(monkeypatch) -> None:
    """Round-2 Findings #3, #4, #5, #6, #7 regression tests."""
    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE", raising=False)

    # Finding #3: transposed same-shape tensor (different stride!) triggers specialization verification
    x_contig = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    x_transp = x_contig.T  # same shape (4, 4), different stride (1, 4) vs (4, 1)!
    assert x_contig.shape == x_transp.shape and x_contig.stride() != x_transp.stride()

    def eager_sum(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0

    def stride_bug_compiled(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + (0.01 if not t.is_contiguous() else 0.0)

    guarded_s, info_s = gpu_accel.maybe_compile_bit_exact(
        eager_sum, sample_args=(x_contig,), compile_model=True, bit_exact=True, compiler=lambda _f: stride_bug_compiled
    )
    assert info_s["compiled"] is True
    y_t = guarded_s(x_transp)
    assert torch.equal(y_t, eager_sum(x_transp)), "Transposed same-shape drift bypassed specialization check!"
    assert guarded_s.stats["specialization_checks"] == 1 and guarded_s.stats["parity_rejections"] == 1

    # Finding #4: cached fast compilation (tol=1e-3, 9e-5 drift) revalidates & rejects under explicit strict context!
    def fast_drift_compiled(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 9e-5

    guarded_f, info_f = gpu_accel.maybe_compile_bit_exact(
        eager_sum, sample_args=(x_contig,), compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=lambda _f: fast_drift_compiled,
    )
    assert info_f["compiled"] is True
    # Inside explicit strict bit_exact=True context (NO env var!), must tighten to 0.0 & fall back to exact eager!
    with amp_utils.amp_context("cpu", bit_exact=True):
        y_strict = guarded_f(x_contig)
    assert torch.equal(y_strict, eager_sum(x_contig)), "Cached fast compile bypassed explicit strict context!"
    assert guarded_f.stats["parity_rejections"] == 1

    # Finding #5: BucketedCudaGraphRunner cache key includes strictness/tolerance policy!
    def graph_drift_backend(fn, sample_in):
        static_in = gpu_accel._clone_tree(sample_in)
        static_out = (fn(static_in) + 5e-4).clone()

        def replay():
            static_out.copy_(fn(static_in) + 5e-4)

        return static_in, static_out, replay

    cg = gpu_accel.BucketedCudaGraphRunner(
        eager_sum, device="cpu", enabled=True, max_tol=1e-3, _capture_backend=graph_drift_backend
    )
    _ = cg(x_contig, shape_key=(4, 4))  # accepted & cached at tol=1e-3
    assert cg.stats["captures"] == 1

    # Now enable MASS_SPEC_BIT_EXACT=1 -> must NOT replay the 1e-3 cached graph!
    monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
    y_cg_env = cg(x_contig, shape_key=(4, 4))
    assert torch.equal(y_cg_env, eager_sum(x_contig)), "Cached 1e-3 graph replayed under MASS_SPEC_BIT_EXACT=1!"
    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)

    # Also under explicit thread-local bit_exact_context -> must NOT replay the 1e-3 cached graph!
    with gpu_accel.bit_exact_context("cpu"):
        y_cg_ctx = cg(x_contig, shape_key=(4, 4))
    assert torch.equal(y_cg_ctx, eager_sum(x_contig)), "Cached 1e-3 graph replayed under bit_exact_context!"

    # Finding #6: _clone_tree preserves shared object aliases within each independent snapshot!
    x_shared = torch.ones(3, dtype=torch.float32)

    def ref_mutate_first_return_second(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a.add_(1.0)
        return b

    def cand_return_second_only(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return b

    ok_al, diff_al = gpu_accel.verify_bit_exact_callable(
        cand_return_second_only, ref_mutate_first_return_second, sample_args=(x_shared, x_shared)
    )
    assert ok_al is False and abs(diff_al - 1.0) < 1e-6, f"Shared alias lost in _clone_tree: {(ok_al, diff_al)}"
    assert torch.equal(x_shared, torch.ones(3, dtype=torch.float32)), "Caller shared tensor was mutated!"

    # Finding #7: mutating-then-raising compiled callable falls back to eager on UNCORRUPTED caller inputs!
    calls = {"n": 0}

    def mutate_then_raise(t: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] >= 2:
            t.add_(10.0)
            raise RuntimeError("boom after in-place mutation")
        return (t * 2.0).clone()

    x_orig = torch.ones(4, 4, dtype=torch.float32)
    guarded_m, info_m = gpu_accel.maybe_compile_bit_exact(
        eager_sum, sample_args=(x_orig,), compile_model=True, bit_exact=True, compiler=lambda _f: mutate_then_raise
    )
    assert info_m["compiled"] is True
    y_fb = guarded_m(x_orig)
    assert torch.equal(x_orig, torch.ones(4, 4, dtype=torch.float32)), "Caller tensor corrupted before fallback!"
    assert torch.equal(y_fb, eager_sum(x_orig)), "Fallback ran on corrupted input!"
    assert guarded_m.stats["runtime_errors"] == 1


# ============================================================================== Round-3 Findings #1-#5 regression tests


def test_r3_f1_glacier_default_guards_tf32_off_1dev_and_2shard(monkeypatch) -> None:
    """Round-3 Finding #1: default GLACIER v2 scoring path (`use_amp=False`) guards TF32 off inside
    `forward` for BOTH 1-dev (`simulate_timstof`) and 2-shard (`score_glacier_v2_multi_gpu`), even
    when caller previously enabled `allow_tf32=True`."""
    from pipeline.glacier import timstof as GT

    ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    model = GT.load_checkpoint(ckpt, threads=2, device="cpu")
    observed_1dev: list[tuple[bool, bool]] = []
    orig_fwd = model.forward

    def spy_fwd(*a, **kw):
        observed_1dev.append((bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32)))
        return orig_fwd(*a, **kw)

    monkeypatch.setattr(model, "forward", spy_fwd)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        _ = GT.simulate_timstof(model, ["CCO", "CCC"], [35.0, 35.0], batch_size=2, device="cpu")
        assert observed_1dev and all(x == (False, False) for x in observed_1dev), f"TF32 leaked in 1-dev: {observed_1dev}"
        assert torch.backends.cuda.matmul.allow_tf32 is True  # restored on exit

        # 2-shard check via class-level forward spy
        observed_2sh: list[tuple[bool, bool]] = []
        cls_fwd = GT.TrainableGLACIER.forward

        def spy_cls_fwd(self, *a, **kw):
            observed_2sh.append((bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32)))
            return cls_fwd(self, *a, **kw)

        monkeypatch.setattr(GT.TrainableGLACIER, "forward", spy_cls_fwd)
        _ = multi_gpu.score_glacier_v2_multi_gpu(ckpt, ["CCO", "CCC", "CCN", "CCCO"], [35.0] * 4, batch_size=2, devices=["cpu", "cpu"])
        assert observed_2sh and all(x == (False, False) for x in observed_2sh), f"TF32 leaked in 2-shard: {observed_2sh}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def test_r3_f2_opt_in_amp_validates_against_fp32_and_falls_back(monkeypatch, tmp_path: Path) -> None:
    """Round-3 Finding #2: opt-in `use_amp=True` validates against FP32 eager reference outside autocast
    even WITHOUT `torch.compile`, and falls back cleanly to FP32 when drift exceeds `max_tol` (1e-3)."""
    from pipeline.orth_anacross import model as M
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross.train import Stores

    # 1. Direct validate_amp_against_fp32 unit check: rejects 0.02 drift, accepts 1e-4 drift
    x = torch.ones(4, 4, dtype=torch.float32)

    def amp_drifty_fn(t: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled("cpu"):
            return t * 2.0 + 0.02
        return t * 2.0

    ok_bad, diff_bad = gpu_accel.validate_amp_against_fp32(
        amp_drifty_fn, (x,), "cpu", use_amp=True, bit_exact=False, max_tol=1e-3,
        amp_context_fn=lambda: torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True),
    )
    assert ok_bad is False and diff_bad > 0.01

    def amp_tight_fn(t: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled("cpu"):
            return t * 2.0 + 1e-4
        return t * 2.0

    ok_good, diff_good = gpu_accel.validate_amp_against_fp32(
        amp_tight_fn, (x,), "cpu", use_amp=True, bit_exact=False, max_tol=1e-3,
        amp_context_fn=lambda: torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True),
    )
    assert ok_good is True and diff_good <= 1e-3

    # 2. F7-AnaCross _score_bundle_accel with opt-in use_amp=True (NO compile!) validates & falls back to FP32!
    pack_dir = PB.build_synthetic_pack(tmp_path / "syn_r3", seed=5, n_mol=24, n_slates=6, n_rel=48)
    q = dict(np.load(pack_dir / "spectra.npz", allow_pickle=False))
    rs = dict(np.load(pack_dir / "rel_spectra.npz", allow_pickle=False))
    an = dict(np.load(pack_dir / "anacross.npz", allow_pickle=False))
    rel = {
        "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
        "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
        "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
    }
    cand = {
        "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
        "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
    }
    st = Stores(q, rs, rel, cand)
    uq = np.array([0, 0, 1, 1], dtype=np.int64)
    uc = np.array([0, 1, 2, 3], dtype=np.int64)
    ju = np.array([[0, 1], [2, 3]], dtype=np.int64)
    torch.manual_seed(0)
    m = M.AnaCross(M.AnaCrossConfig(d=16, n_heads=2, enc_layers=1, cross_layers=1, slate_layers=1)).eval()

    val_called = {"n": 0}
    orig_val = PS._validate_f7_amp_end_to_end

    def spy_val(*a, **kw):
        val_called["n"] += 1
        return False  # simulate rejected BF16 drift -> must fall back to FP32!

    monkeypatch.setattr(PS, "_validate_f7_amp_end_to_end", spy_val)
    z_fp32 = PS._score_bundle_accel(m, st, uq, uc, ju, torch.device("cpu"), batch_units=4, use_amp=False, bit_exact=True)
    z_opt = PS._score_bundle_accel(m, st, uq, uc, ju, torch.device("cpu"), batch_units=4, use_amp=True, bit_exact=False)
    assert val_called["n"] == 1
    assert np.array_equal(z_opt, z_fp32, equal_nan=True)
    monkeypatch.setattr(PS, "_validate_f7_amp_end_to_end", orig_val)


def test_r3_f3_f4_alias_signature_and_strict_context_factory_precedence(monkeypatch) -> None:
    """Round-3 Findings #3 & #4:
    - Changing shared-object aliases `(a, b) -> (x, x)` triggers fresh specialization check (#3).
    - Inside `bit_exact_context`, `maybe_compile_bit_exact(..., bit_exact=False, max_tol=inf)` NEVER
      escapes strict verification via `unverified_allowed` (#4)."""
    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE", raising=False)

    # Finding #3: calibrate on distinct (a, b), then call with aliased (x, x)
    a = torch.ones(3, dtype=torch.float32)
    b = torch.ones(3, dtype=torch.float32)

    def ref_mut_a_ret_b(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        u.add_(1.0)
        return v

    def cand_ret_b_only(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return v.clone()

    guarded, info = gpu_accel.maybe_compile_bit_exact(
        ref_mut_a_ret_b, sample_args=(a, b), compile_model=True, bit_exact=True, compiler=lambda _f: cand_ret_b_only
    )
    assert info["compiled"] is True
    x = torch.ones(3, dtype=torch.float32)
    y_aliased = guarded(x, x)
    assert torch.equal(y_aliased, torch.full((3,), 2.0)), f"Alias transition bypassed specialization check: {y_aliased}"
    assert guarded.stats["specialization_checks"] == 1 and guarded.stats["parity_rejections"] == 1

    # Finding #4: inside bit_exact_context, bit_exact=False + max_tol=inf MUST NOT return unverified_allowed!
    t_in = torch.ones(4, 4, dtype=torch.float32)

    def eager_fn(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0

    def drifty_fn(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 0.01

    with gpu_accel.bit_exact_context("cpu"):
        fn_out, info_strict = gpu_accel.maybe_compile_bit_exact(
            eager_fn,
            sample_args=(t_in,),
            compile_model=True,
            bit_exact=False,
            max_tol=float("inf"),
            compiler=lambda _f: drifty_fn,
        )
    assert info_strict["compiled"] is False and info_strict["reason"] == "non_bit_exact"
    assert fn_out is eager_fn


def test_r4_f1_f7_amp_validates_slate_scoring_compile_off_on_and_2shard(monkeypatch, tmp_path: Path) -> None:
    """Round-4 Finding #1: F7-AnaCross AMP validation checks the COMPLETE scoring path
    (`cand_vectors` + `slate_logits` + `comparative`). An adversarial model with 0.0 drift in
    `cand_vectors` and +0.02 drift in `slate_logits` under autocast MUST be rejected and fall back
    to FP32 with 0.0 diff across compile=False, compile=True, and 2-shard `_score_ju_sharded`."""
    from pipeline.orth_anacross import model as M
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross.train import Stores

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_DISABLE_FP16", raising=False)

    orig_amp_ctx = amp_utils.amp_context

    def _cpu_amp_ctx(device, *, use_amp: bool = True, bit_exact: bool | None = None):
        if use_amp and not amp_utils.is_bit_exact(bit_exact):
            return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True)
        return orig_amp_ctx(device, use_amp=False, bit_exact=bit_exact)

    monkeypatch.setattr(amp_utils, "amp_context", _cpu_amp_ctx)

    class _SlateDriftyAnaCross(M.AnaCross):
        def cand_vectors(self, bt, side: str = "q"):
            with torch.amp.autocast("cpu", enabled=False):
                return super().cand_vectors(bt, side)

        def slate_logits(self, x, mask):
            with torch.amp.autocast("cpu", enabled=False):
                out = super().slate_logits(x.float(), mask)
            if torch.is_autocast_enabled("cpu"):
                return out + 0.02
            return out

    def _load_syn_stores(pdir: Path):
        q = dict(np.load(pdir / "spectra.npz", allow_pickle=False))
        rs = dict(np.load(pdir / "rel_spectra.npz", allow_pickle=False))
        an = dict(np.load(pdir / "anacross.npz", allow_pickle=False))
        rel = {
            "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
            "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
            "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
        }
        cand = {
            "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
            "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
        }
        return Stores(q, rs, rel, cand)

    pack_dir = PB.build_synthetic_pack(tmp_path / "syn_r4_f1", seed=11, n_mol=24, n_slates=6, n_rel=48)
    st = _load_syn_stores(pack_dir)
    torch.manual_seed(11)
    model = _SlateDriftyAnaCross(M.AnaCrossConfig(d=16, n_heads=2, enc_layers=1, cross_layers=1, slate_layers=1)).eval()

    uq = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3], dtype=np.int64)
    uc = np.arange(len(uq), dtype=np.int64)
    ju = np.array([[0, 1, 2, -1], [3, 4, 5, 6], [7, 8, -1, -1], [9, 10, 11, 12]], dtype=np.int64)
    dev = torch.device("cpu")

    # Pass-through compiler stub so compile_model=True exercises the full compiled path on CPU
    monkeypatch.setattr(torch, "compile", lambda fn, **_kw: fn)

    ref_fp32 = PS._score_bundle_accel(model, st, uq, uc, ju, dev, batch_units=16, use_amp=False, bit_exact=True)

    out_no_comp = PS._score_bundle_accel(
        model, st, uq, uc, ju, dev, batch_units=16, use_amp=True, compile_model=False, bit_exact=False
    )
    out_comp = PS._score_bundle_accel(
        model, st, uq, uc, ju, dev, batch_units=16, use_amp=True, compile_model=True, bit_exact=False
    )
    out_2sh = PS._score_ju_sharded(
        model, st, uq, uc, ju, ["cpu", "cpu"], batch_units=16, use_amp=True, bit_exact=False
    )

    valid = ~np.isnan(ref_fp32)
    assert valid.any()
    for label, arr in (("compile=False", out_no_comp), ("compile=True", out_comp), ("2-shard", out_2sh)):
        assert np.array_equal(np.isnan(arr), np.isnan(ref_fp32)), f"{label}: NaN mask mismatch"
        diff = float(np.max(np.abs(arr[valid] - ref_fp32[valid])))
        assert diff == 0.0, f"{label}: slate AMP drift was NOT caught (max_abs_diff={diff:.6e})"


def test_r4_f1_f7_amp_plus_compile_additive_drift_rejected(monkeypatch, tmp_path: Path) -> None:
    """Round-4 Finding #1 (combined AMP + compile): injecting +0.0006 AMP drift and +0.0006 compile
    drift in F7 `cand_vectors` (0.0012 > 1e-3 combined) MUST be rejected against FP32 eager."""
    from pipeline.orth_anacross import model as M
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross.train import Stores

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_DISABLE_FP16", raising=False)

    orig_amp_ctx = amp_utils.amp_context

    def _cpu_amp_ctx(device, *, use_amp: bool = True, bit_exact: bool | None = None):
        if use_amp and not amp_utils.is_bit_exact(bit_exact):
            return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True)
        return orig_amp_ctx(device, use_amp=False, bit_exact=bit_exact)

    monkeypatch.setattr(amp_utils, "amp_context", _cpu_amp_ctx)

    class _CandAmpDriftyAnaCross(M.AnaCross):
        def cand_vectors(self, bt, side: str = "q"):
            ac = torch.is_autocast_enabled("cpu")
            with torch.amp.autocast("cpu", enabled=False):
                cr, cb = super().cand_vectors(bt, side)
            if ac:
                return cr + 0.0006, cb + 0.0006
            return cr, cb

        def slate_logits(self, x, mask):
            with torch.amp.autocast("cpu", enabled=False):
                return super().slate_logits(x.float(), mask)

    def _drifty_compiler(fn, **_kw):
        def _wrapped(bt):
            cr, cb = fn(bt)
            return cr + 0.0006, cb + 0.0006

        return _wrapped

    monkeypatch.setattr(torch, "compile", _drifty_compiler)

    pack_dir = PB.build_synthetic_pack(tmp_path / "syn_r4_f1_add", seed=12, n_mol=24, n_slates=6, n_rel=48)
    q = dict(np.load(pack_dir / "spectra.npz", allow_pickle=False))
    rs = dict(np.load(pack_dir / "rel_spectra.npz", allow_pickle=False))
    an = dict(np.load(pack_dir / "anacross.npz", allow_pickle=False))
    rel = {
        "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
        "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
        "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
    }
    cand = {
        "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
        "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
    }
    st = Stores(q, rs, rel, cand)
    torch.manual_seed(12)
    model = _CandAmpDriftyAnaCross(M.AnaCrossConfig(d=16, n_heads=2, enc_layers=1, cross_layers=1, slate_layers=1)).eval()

    uq = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    uc = np.arange(len(uq), dtype=np.int64)
    ju = np.array([[0, 1, 2, -1], [3, 4, 5, 6]], dtype=np.int64)
    dev = torch.device("cpu")

    ref_fp32 = PS._score_bundle_accel(model, st, uq, uc, ju, dev, batch_units=16, use_amp=False, bit_exact=True)
    out_comb = PS._score_bundle_accel(
        model, st, uq, uc, ju, dev, batch_units=16, use_amp=True, compile_model=True, bit_exact=False
    )

    valid = ~np.isnan(ref_fp32)
    assert valid.any()
    diff = float(np.max(np.abs(out_comb[valid] - ref_fp32[valid])))
    assert diff <= 1e-3, f"Combined AMP+compile F7 drift exceeded 1e-3: {diff:.6e}"


def test_r4_f2_glacier_amp_plus_compile_additive_drift_rejected(monkeypatch) -> None:
    """Round-4 Finding #2: GLACIER's compile gate MUST compare the combined AMP+compile path
    directly against FP32 eager (`_run_fp32_eager`). Injecting +0.0006 AMP drift + +0.0006 compile
    drift (0.0012 > 1e-3) MUST be rejected on both initial calibration and later shape specializations."""
    from pipeline.glacier import timstof as GT

    ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_DISABLE_FP16", raising=False)

    orig_amp_ctx = amp_utils.amp_context

    def _cpu_amp_ctx(device, *, use_amp: bool = True, bit_exact: bool | None = None):
        if use_amp and not amp_utils.is_bit_exact(bit_exact):
            return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True)
        return orig_amp_ctx(device, use_amp=False, bit_exact=bit_exact)

    monkeypatch.setattr(amp_utils, "amp_context", _cpu_amp_ctx)

    model = GT.load_checkpoint(ckpt, threads=2, device="cpu")
    orig_fwd = model.forward
    orig_assemble = model._assemble_spec_frag

    def _add_delta(obj, delta: float):
        if isinstance(obj, torch.Tensor):
            return obj + delta if obj.is_floating_point() else obj
        if isinstance(obj, dict):
            return {k: _add_delta(v, delta) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_add_delta(v, delta) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_add_delta(v, delta) for v in obj)
        return obj

    def _amp_drifty_fwd(*a, **kw):
        ac = torch.is_autocast_enabled("cpu")
        with torch.amp.autocast("cpu", enabled=False):
            out = orig_fwd(*a, **kw)
        return _add_delta(out, 0.0006) if ac else out

    # Capture FP32 reference `pred` outputs per batch
    fp32_preds: list = []

    def _rec_fp32_assemble(pred, shifts):
        fp32_preds.append(gpu_accel._clone_tree(pred))
        return orig_assemble(pred, shifts)

    smiles = ["CCO", "CCC", "CCCCCC", "CCCCCO"]
    energies = [35.0] * 4
    monkeypatch.setattr(model, "_assemble_spec_frag", _rec_fp32_assemble)
    _ = GT.simulate_timstof(model, smiles, energies, batch_size=2, device="cpu", use_amp=False, bit_exact=True)
    assert len(fp32_preds) == 2

    # Case A: batch-0 additive drift (+0.0006 AMP + +0.0006 compile = +0.0012 > 1e-3) -> compile REJECTED!
    monkeypatch.setattr(model, "forward", _amp_drifty_fwd)
    monkeypatch.setattr(
        torch, "compile", lambda fn, **_kw: (lambda b: _add_delta(fn(b), 0.0006))
    )
    obs_a: list = []

    def _rec_a_assemble(pred, shifts):
        obs_a.append(gpu_accel._clone_tree(pred))
        return orig_assemble(pred, shifts)

    monkeypatch.setattr(model, "_assemble_spec_frag", _rec_a_assemble)
    _ = GT.simulate_timstof(
        model, smiles, energies, batch_size=2, device="cpu", use_amp=True, compile_model=True, bit_exact=False
    )
    assert len(obs_a) == 2
    for bi in range(2):
        ok_a, max_d = gpu_accel._compare_outputs(obs_a[bi], fp32_preds[bi], max_tol=0.0)
        assert ok_a and max_d == 0.0, f"Case A batch {bi}: expected FP32 ref_fn fallback (0.0), got {max_d:.6e}"

    # Case B: batch-0 passes (+0.0006 AMP + +0.0001 compile = 0.0007 <= 1e-3), batch-1 new shape drifts
    # (+0.0006 AMP + +0.0006 compile = 0.0012 > 1e-3) -> batch-1 specialization REJECTED to FP32 eager (0.0 diff)!
    def _shape_drifty_compiler(fn, **_kw):
        def _wrapped(b):
            n_atoms = int(b["graphormer"]["x"].shape[1])
            delta = 0.0001 if n_atoms <= 3 else 0.0006
            return _add_delta(fn(b), delta)

        return _wrapped

    monkeypatch.setattr(torch, "compile", _shape_drifty_compiler)
    obs_b: list = []

    def _rec_b_assemble(pred, shifts):
        obs_b.append(gpu_accel._clone_tree(pred))
        return orig_assemble(pred, shifts)

    monkeypatch.setattr(model, "_assemble_spec_frag", _rec_b_assemble)
    _ = GT.simulate_timstof(
        model, smiles, energies, batch_size=2, device="cpu", use_amp=True, compile_model=True, bit_exact=False
    )
    assert len(obs_b) == 2
    ok_b0, d0 = gpu_accel._compare_outputs(obs_b[0], fp32_preds[0], max_tol=1e-3)
    ok_b1, d1 = gpu_accel._compare_outputs(obs_b[1], fp32_preds[1], max_tol=0.0)
    assert ok_b0 and d0 <= 1e-3, f"Case B batch 0 drift {d0:.6e} > 1e-3"
    assert ok_b1 and d1 == 0.0, f"Case B batch 1 new-shape additive drift was NOT rejected to FP32 eager: {d1:.6e}"


def test_r5_f1_f7_amp_65row_slate_drift_prevented(monkeypatch, tmp_path: Path) -> None:
    """Round-5 Finding #1: Stage-2 slate scoring ALWAYS runs in FP32 (`use_amp=False`) for every
    batch size. An adversarial model with 0.0 `cand_vectors` drift and +0.02 `slate_logits` drift
    ONLY when `batch_size > 64` under autocast MUST return 0.0 drift on 65 rows across compile off,
    compile on, and 2-shard `_score_ju_sharded`."""
    from pipeline.orth_anacross import model as M
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross.train import Stores

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_DISABLE_FP16", raising=False)

    orig_amp_ctx = amp_utils.amp_context

    def _cpu_amp_ctx(device, *, use_amp: bool = True, bit_exact: bool | None = None):
        if use_amp and not amp_utils.is_bit_exact(bit_exact):
            return torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True)
        return orig_amp_ctx(device, use_amp=False, bit_exact=bit_exact)

    monkeypatch.setattr(amp_utils, "amp_context", _cpu_amp_ctx)
    monkeypatch.setattr(torch, "compile", lambda fn, **_kw: fn)

    class _Over64SlateDriftyAnaCross(M.AnaCross):
        def cand_vectors(self, bt, side: str = "q"):
            with torch.amp.autocast("cpu", enabled=False):
                return super().cand_vectors(bt, side)

        def slate_logits(self, x, mask):
            ac = torch.is_autocast_enabled("cpu")
            with torch.amp.autocast("cpu", enabled=False):
                out = super().slate_logits(x.float(), mask)
            if ac and x.shape[0] > 64:
                return out + 0.02
            return out

    pack_dir = PB.build_synthetic_pack(tmp_path / "syn_r5_f1", seed=15, n_mol=24, n_slates=6, n_rel=48)
    q = dict(np.load(pack_dir / "spectra.npz", allow_pickle=False))
    rs = dict(np.load(pack_dir / "rel_spectra.npz", allow_pickle=False))
    an = dict(np.load(pack_dir / "anacross.npz", allow_pickle=False))
    rel = {
        "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
        "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
        "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
    }
    cand = {
        "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
        "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
    }
    st = Stores(q, rs, rel, cand)
    torch.manual_seed(15)
    model = _Over64SlateDriftyAnaCross(
        M.AnaCrossConfig(d=16, n_heads=2, enc_layers=1, cross_layers=1, slate_layers=1)
    ).eval()

    uq = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    uc = np.arange(len(uq), dtype=np.int64)
    base_rows = np.array([[0, 1, 2, -1], [3, 4, 5, 6]], dtype=np.int64)
    ju_65 = np.vstack([base_rows[i % 2] for i in range(65)])
    dev = torch.device("cpu")

    ref_fp32 = PS._score_bundle_accel(model, st, uq, uc, ju_65, dev, batch_units=16, use_amp=False, bit_exact=True)
    out_off = PS._score_bundle_accel(
        model, st, uq, uc, ju_65, dev, batch_units=16, use_amp=True, compile_model=False, bit_exact=False
    )
    out_on = PS._score_bundle_accel(
        model, st, uq, uc, ju_65, dev, batch_units=16, use_amp=True, compile_model=True, bit_exact=False
    )
    out_2sh = PS._score_ju_sharded(
        model, st, uq, uc, ju_65, ["cpu", "cpu"], batch_units=16, use_amp=True, bit_exact=False
    )

    valid = ~np.isnan(ref_fp32)
    assert valid.any()
    for label, arr in (("compile=False", out_off), ("compile=True", out_on), ("2-shard", out_2sh)):
        assert np.array_equal(np.isnan(arr), np.isnan(ref_fp32)), f"{label}: NaN mask mismatch"
        diff = float(np.max(np.abs(arr[valid] - ref_fp32[valid])))
        assert diff == 0.0, f"{label}: 65-row slate AMP drift leaked (max_abs_diff={diff:.6e})"


def test_r5_f2_cuda_graph_full_cache_uses_reference_fn() -> None:
    """Round-5 Finding #2: EVERY fallback path in `BucketedCudaGraphRunner.__call__` (disabled,
    cache full, signature mismatch) MUST call `self._reference_fn(inputs)`, never drifty `self.fn`."""
    def ref_fn(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    def drifty_fn(x: torch.Tensor) -> torch.Tensor:
        # 0.0 drift on shape (2, 4), +0.02 drift on shape (3, 4)
        return x * 2.0 if x.shape[0] == 2 else (x * 2.0 + 0.02)

    def _fake_capture(fn, sample_in):
        static_in = sample_in.clone()
        static_out = fn(static_in).clone()

        def _replay():
            static_out.copy_(fn(static_in))

        return static_in, static_out, _replay

    runner = gpu_accel.BucketedCudaGraphRunner(
        drifty_fn,
        "cpu",
        enabled=True,
        max_cached_shapes=1,
        max_tol=1e-3,
        reference_fn=ref_fn,
        _capture_backend=_fake_capture,
    )
    x1 = torch.ones(2, 4, dtype=torch.float32)
    x2 = torch.ones(3, 4, dtype=torch.float32)

    # Cache shape 1 (fills max_cached_shapes=1)
    y1 = runner(x1, shape_key=(2, 4))
    assert torch.equal(y1, ref_fn(x1))
    assert runner.stats["captures"] == 1

    # Shape 2 hits cache-full fallback -> MUST return ref_fn(x2) (0.0 drift) in BOTH normal and strict context!
    y2_norm = runner(x2, shape_key=(3, 4))
    assert torch.equal(y2_norm, ref_fn(x2)), f"Cache-full fallback leaked drift: {y2_norm - ref_fn(x2)}"
    with gpu_accel.bit_exact_context("cpu"):
        y2_strict = runner(x2, shape_key=(3, 4))
    assert torch.equal(y2_strict, ref_fn(x2)), f"Strict cache-full fallback leaked drift: {y2_strict - ref_fn(x2)}"

    # Disabled runner fallback -> MUST also call reference_fn!
    disabled_runner = gpu_accel.BucketedCudaGraphRunner(
        drifty_fn, "cpu", enabled=False, max_tol=1e-3, reference_fn=ref_fn
    )
    y2_dis = disabled_runner(x2, shape_key=(3, 4))
    assert torch.equal(y2_dis, ref_fn(x2)), f"Disabled runner leaked drift: {y2_dis - ref_fn(x2)}"


def test_r5_f3_compile_factory_fallbacks_use_reference_fn(monkeypatch) -> None:
    """Round-5 Finding #3: `maybe_compile_bit_exact` MUST return `reference_fn` on initial parity
    rejection, compiler error, missing calibration sample, and strict disabled fallback."""
    import contextlib

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE", raising=False)

    x = torch.ones(4, 4, dtype=torch.float32)

    def ref_fn(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0

    def target_fn(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 0.0006

    def drifty_compiler(fn):
        return lambda t: fn(t) + 0.0006  # 0.0012 combined drift vs ref_fn

    def broken_compiler(_fn):
        raise RuntimeError("boom")

    # 1. Fast mode: parity rejection, compile error, missing calibration sample -> ALL return ref_fn (0.0 drift)
    fn_rej, info_rej = gpu_accel.maybe_compile_bit_exact(
        target_fn, sample_args=(x,), compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=drifty_compiler, reference_fn=ref_fn,
    )
    assert info_rej["compiled"] is False and fn_rej is ref_fn and torch.equal(fn_rej(x), ref_fn(x))

    fn_err, info_err = gpu_accel.maybe_compile_bit_exact(
        target_fn, sample_args=(x,), compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=broken_compiler, reference_fn=ref_fn,
    )
    assert info_err["compiled"] is False and fn_err is ref_fn and torch.equal(fn_err(x), ref_fn(x))

    fn_mis, info_mis = gpu_accel.maybe_compile_bit_exact(
        target_fn, sample_args=None, compile_model=True, bit_exact=False, max_tol=1e-3,
        compiler=drifty_compiler, reference_fn=ref_fn,
    )
    assert info_mis["compiled"] is False and fn_mis is ref_fn

    # 2. Strict explicit bit_exact=True, MASS_SPEC_BIT_EXACT=1, and bit_exact_context() -> ALL return ref_fn (0.0 drift)
    for mode in ("explicit", "env", "context"):
        if mode == "env":
            monkeypatch.setenv("MASS_SPEC_BIT_EXACT", "1")
        else:
            monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
        ctx = gpu_accel.bit_exact_context("cpu") if mode == "context" else contextlib.nullcontext()
        with ctx:
            be_arg = True if mode == "explicit" else False
            for comp in (drifty_compiler, broken_compiler):
                fn_out, info_out = gpu_accel.maybe_compile_bit_exact(
                    target_fn, sample_args=(x,), compile_model=True, bit_exact=be_arg, max_tol=1e-3,
                    compiler=comp, reference_fn=ref_fn,
                )
                assert info_out["compiled"] is False and fn_out is ref_fn, f"{mode}: returned drifty target"
                assert torch.equal(fn_out(x), ref_fn(x))
            fn_dis, _ = gpu_accel.maybe_compile_bit_exact(
                target_fn, sample_args=(x,), compile_model=False, bit_exact=be_arg, reference_fn=ref_fn,
            )
            assert fn_dis is ref_fn, f"{mode}: strict disabled returned drifty target"
