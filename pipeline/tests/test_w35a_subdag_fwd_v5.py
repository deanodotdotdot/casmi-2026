"""Unit tests for Wave 35A (`SubDAG-512`): 4-level DAG chemistry, exact loss parity, P3, health, and Colab plan."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import model_health as MH  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import colab_run_w35a as COLAB  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import dag_chemistry as CHEM  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import eval_subdag as EVAL  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import model_subdag as MOD  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import scoring_subdag as SCORE  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import train_subdag as TRAIN  # noqa: E402

RES_DIR = ROOT / "pipeline" / "results" / "w35a_subdag_fwd_v5"


def _tiny_cfg() -> MOD.SubDAGConfig:
    return MOD.SubDAGConfig(
        d_model=32,
        d_edge=24,
        d_ff=64,
        d_frag=32,
        d_dag_edge=16,
        d_frag_ff=64,
        n_mpnn_layers=6,
        n_dag_layers=3,
        dropout=0.0,
    )


def _bruteforce_spectral_loss(
    logits: torch.Tensor,
    slot_mz: torch.Tensor,
    slot_valid: torch.Tensor,
    target_mz: torch.Tensor,
    target_int: torch.Tensor,
    target_valid: torch.Tensor,
    prec_mz: torch.Tensor,
    *,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> tuple[float, float]:
    """Independent O(B*T*K) brute-force reference for `compute_subdag_spectral_loss` fragment view."""
    B = logits.shape[0]
    cos_vals, ent_vals = [], []
    ln4 = float(np.log(4.0))
    for b in range(B):
        cut = float(prec_mz[b].detach()) - 1.5
        tmask = target_valid[b] & (target_mz[b] <= cut) & (target_mz[b] > 0.0) & (target_int[b] > 0.0)
        tmz = target_mz[b][tmask].detach().float()
        tint = target_int[b][tmask].detach().float()
        if tmz.numel() == 0:
            continue
        smask = slot_valid[b] & (slot_mz[b] <= cut)
        s_logits = logits[b].detach().float().masked_fill(~smask, -1e9)
        sp_all = F.softmax(s_logits, dim=-1)
        smz = slot_mz[b][smask].detach().float()
        sp = sp_all[smask]

        # Independent O(T * K) brute-force nearest-peak distance matrix
        diff = (smz[:, None] - tmz[None, :]).abs()
        min_d, idx = diff.min(dim=1)
        tol = torch.clamp(tmz[idx] * (tol_ppm * 1e-6), min=tol_da)
        hit = min_d <= tol

        p_matched = torch.zeros_like(tint)
        if hit.any():
            p_matched.scatter_add_(0, idx[hit], sp[hit])

        y = tint / tint.sum().clamp(min=1e-8)
        cos_v = (torch.sqrt(p_matched.clamp(min=0.0) + 1e-7) * torch.sqrt(y.clamp(min=0.0))).sum().clamp(0.0, 1.0)
        a = p_matched.clamp(min=1e-7)
        bb = y.clamp(min=1e-7)
        ab = a + bb
        g = ab * torch.log(ab) - a * torch.log(a) - bb * torch.log(bb)
        g = torch.where(p_matched > 0.0, g, torch.zeros_like(g))
        ent_v = (g.sum() / ln4).clamp(0.0, 1.0)
        cos_vals.append(float(cos_v))
        ent_vals.append(float(ent_v))
    return float(np.mean(cos_vals)), float(np.mean(ent_vals))


def test_subdag_stereo_bit_exact_macrocycle_acyclicity_and_csr_roundtrip(tmp_path: Path) -> None:
    # 1. Enantiomers + E/Z geometric isomers must produce BIT-EXACT identical SubDAGGraph & tensors!
    pairs = [
        ("C[C@H](O)C(=O)O[C@@H]1CC[C@H](O)C1", "C[C@@H](O)C(=O)O[C@H]1CC[C@@H](O)C1"),
        ("CC/C=C/CC(=O)O[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O", "CC/C=C\\CC(=O)O[C@@H]1O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]1O"),
    ]
    for s1, s2 in pairs:
        g1 = CHEM.featurize_subdag(s1)
        g2 = CHEM.featurize_subdag(s2)
        assert g1 is not None and g2 is not None
        assert g1.canonical_smiles == g2.canonical_smiles
        assert g1.n_frags == g2.n_frags and g1.n_dag_edges == g2.n_dag_edges
        b1 = MOD.collate_subdag_graphs([g1], adducts=[1], instruments=[1], ce_kinds=[1], ce_evs=[40.0], ce_knowns=[True])
        b2 = MOD.collate_subdag_graphs([g2], adducts=[1], instruments=[1], ce_kinds=[1], ce_evs=[40.0], ce_knowns=[True])
        for k, v in b1.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, b2[k]), f"Stereo mismatch in collated tensor {k}"

    # 2. Macrocycle (20-membered macrolide/depsipeptide, rlen > 18) & strict DAG acyclicity!
    macro_smi = "CC1OC(=O)CC(O)CC(O)CC(=O)OC(C)CC(O)CC(O)CC(=O)OCC1O"
    flav_glyc = "O=c1c(O[C@@H]2O[C@H](CO[C@@H]3O[C@@H](C)[C@H](O)[C@@H](O)[C@H]3O)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    graphs: list[CHEM.SubDAGGraph | None] = [CHEM.featurize_subdag(macro_smi), CHEM.featurize_subdag(flav_glyc), None]
    assert graphs[0] is not None and graphs[1] is not None
    # Macrocycle must trigger ring cleavages (kind == 2) and multi-level DAG cascades!
    assert (graphs[0].frag_kind == 2).any(), "Macrocycle failed to generate macrocycle ring cleavages"
    assert (graphs[1].frag_depth == 3).any(), "Diglycoside flavonol failed to reach Depth 3 cascades"
    for g in (graphs[0], graphs[1]):
        assert int(g.frag_depth[0]) == 0 and int(g.frag_kind[0]) == 0
        assert g.n_dag_edges > 0
        assert np.all(g.frag_depth[g.dag_src] < g.frag_depth[g.dag_dst]), "DAG edge violates strict acyclicity!"

    # 3. Zero-pickle CSR roundtrip (`allow_pickle=False`)
    npz_p = tmp_path / "subdag_cache.npz"
    CHEM.save_subdag_cache_npz(npz_p, graphs)
    loaded = CHEM.load_subdag_cache_npz(npz_p, [macro_smi, flav_glyc, ""])
    assert loaded[2] is None
    for orig, rec in zip(graphs[:2], loaded[:2]):
        assert orig is not None and rec is not None
        assert orig.n_atoms == rec.n_atoms and orig.n_frags == rec.n_frags and orig.n_dag_edges == rec.n_dag_edges
        for field in (
            "atom_cat", "atom_cont", "bond_u", "bond_v", "bond_cat",
            "frag_depth", "frag_kind", "frag_mask_lo", "frag_mask_hi",
            "frag_cut_b1", "frag_cut_b2", "frag_cut_b3", "frag_loss_vocab",
            "frag_mass", "frag_elem", "dag_src", "dag_dst",
            "dag_edge_kind", "dag_edge_bond", "dag_edge_dmz",
        ):
            assert np.array_equal(getattr(orig, field), getattr(rec, field)), f"CSR mismatch in {field}"


def test_searchsorted_loss_matches_bruteforce_and_gradients_flow_every_cond_token(tmp_path: Path) -> None:
    torch.manual_seed(42)
    smis = [
        "COc1ccc2c(c1)OC(c1ccc(O)c(OC)c1)CC2=O",
        "CC(=O)OC1CC2CCC1(C)C2(C)C",
        "O=C(O)c1cc(O)c(O)c(O)c1",
        "CC(C)CC(NC(=O)C(N)Cc1ccc(O)cc1)C(=O)O",
    ]
    gs = [CHEM.featurize_subdag(s) for s in smis]
    assert all(g is not None for g in gs)
    gs_ok = [g for g in gs if g is not None]

    # Build a batch covering ALL 11 adducts (0..10), ALL 5 instruments (0..4), ALL 3 CE kinds (0..2), ALL 3 polarities (0..2)
    B = 11
    b_gs = [gs_ok[i % len(gs_ok)] for i in range(B)]
    adducts = list(range(11))
    instruments = [i % 5 for i in range(B)]
    ce_kinds = [i % 3 for i in range(B)]
    polarities = [i % 3 for i in range(B)]
    ce_evs = [0.0 if ck == 0 else (35.0 if ck == 1 else 40.0) for ck in ce_kinds]
    ce_mins = [0.0 if ck == 0 else (35.0 if ck == 1 else 20.0) for ck in ce_kinds]
    ce_maxs = [0.0 if ck == 0 else (35.0 if ck == 1 else 60.0) for ck in ce_kinds]
    ce_knowns = [ck != 0 for ck in ce_kinds]

    batch = MOD.collate_subdag_graphs(
        b_gs,
        adducts=adducts,
        polarities=polarities,
        instruments=instruments,
        ce_kinds=ce_kinds,
        ce_mins=ce_mins,
        ce_evs=ce_evs,
        ce_maxs=ce_maxs,
        ce_knowns=ce_knowns,
    )
    model = MOD.SubDAGModel(_tiny_cfg())
    init_snaps = TRAIN.snapshot_init_weights(model)
    out = model(batch)

    # Synthesize realistic target peaks from valid fragment slots (below precursor - 1.5 Da) + noise peaks
    T = 16
    tmz = torch.zeros((B, T), dtype=torch.float32)
    tint = torch.zeros((B, T), dtype=torch.float32)
    tval = torch.zeros((B, T), dtype=torch.bool)
    for b in range(B):
        ok_mzs = out["slot_mz"][b][out["slot_valid"][b] & (out["slot_mz"][b] <= out["prec_mz"][b] - 2.0) & (out["slot_mz"][b] > 20.0)]
        chosen = torch.sort(ok_mzs[:12]).values if ok_mzs.numel() >= 4 else torch.tensor([60.0, 90.0, 120.0, 150.0])
        k = min(T, int(chosen.numel()))
        tmz[b, :k] = chosen[:k] + 0.002
        tint[b, :k] = torch.linspace(0.2, 1.0, k)
        tval[b, :k] = True

    # 1. Exact parity of O(B*K*log T) searchsorted loss vs O(B*T*K) brute-force reference!
    loss, met = MOD.compute_subdag_spectral_loss(out, tmz, tint, tval)
    bf_cos, bf_ent = _bruteforce_spectral_loss(
        out["logits"], out["slot_mz"], out["slot_valid"], tmz, tint, tval, out["prec_mz"],
        tol_da=MOD.TOL_DA, tol_ppm=MOD.TOL_PPM,
    )
    assert abs(float(met["cos_frag_t"]) - bf_cos) < 1e-6, f"cos mismatch: {float(met['cos_frag_t'])} vs {bf_cos}"
    assert abs(float(met["ent_frag_t"]) - bf_ent) < 1e-6, f"ent mismatch: {float(met['ent_frag_t'])} vs {bf_ent}"

    # 2. Gradient flow to EVERY conditioning embedding token + raw_nl_gate + DAG & MPNN layers!
    loss.backward()
    for name, emb in [
        ("adduct_emb", model.cond_enc.adduct_emb),
        ("instrument_emb", model.cond_enc.instrument_emb),
        ("ce_kind_emb", model.cond_enc.ce_kind_emb),
        ("polarity_emb", model.cond_enc.polarity_emb),
    ]:
        assert emb.weight.grad is not None, f"Missing gradient on {name}"
        row_norms = emb.weight.grad.norm(dim=-1)
        assert torch.all(row_norms > 0), f"Zero gradient token(s) in {name}: {row_norms.tolist()}"
    assert model.raw_nl_gate.grad is not None and float(model.raw_nl_gate.grad.abs()) > 0.0

    # 3. Model health record + strict weights_only=True checkpoint roundtrip!
    opt = torch.optim.AdamW(TRAIN.build_optimizer_param_groups(model, lr=5e-2, weight_decay=0.0))
    opt.step()
    rec = TRAIN.compute_model_health(model, init_snaps)
    assert MH.check_record(rec) == [], f"Health check failed: {MH.check_record(rec)}"

    ckpt_p = tmp_path / "tiny_subdag.pt"
    MOD.save_checkpoint(ckpt_p, model, epoch=1, global_step=1, metrics={"val_non_hyb": 0.5}, ema_state=model.state_dict())
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    assert "state_dict" in raw and "ema_state_dict" in raw
    reloaded, meta = MOD.load_checkpoint(ckpt_p, map_location="cpu", use_ema=True)
    assert meta["epoch"] == 1
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        diff = (model(batch)["logits"] - reloaded(batch)["logits"]).abs().max().item()
    assert diff == 0.0

    # 4. Verify `evaluate_split` succeeds cleanly on `metasci_zs.npz` schema (NO `is_e180` or `polarity` keys!)
    ms_sp = {
        "peak_ptr": np.array([0, 3, 6], dtype=np.int64),
        "peak_mz": np.array([85.03, 103.04, 131.07, 91.05, 119.05, 147.08], dtype=np.float32),
        "peak_int": np.array([0.4, 1.0, 0.7, 0.5, 1.0, 0.6], dtype=np.float16),
        "mol_idx": np.array([0, 1], dtype=np.int32),
        "adduct": np.array([1, 2], dtype=np.int8),
        "instrument": np.array([1, 1], dtype=np.int8),
        "ce_kind": np.array([1, 0], dtype=np.int8),
        "ce_min": np.array([40.0, 0.0], dtype=np.float32),
        "ce_ev": np.array([40.0, 0.0], dtype=np.float32),
        "ce_max": np.array([40.0, 0.0], dtype=np.float32),
        "ce_known": np.array([True, False], dtype=np.bool_),
        "prec_mz": np.array([285.11, 223.13], dtype=np.float32),
    }
    ms_rep = TRAIN.evaluate_split(
        reloaded, np.array([0, 1], dtype=np.int64), ms_sp, gs_ok,
        device=torch.device("cpu"), batch_size=2, use_amp=False,
    )
    assert ms_rep["n"] == 2 and np.isfinite(ms_rep["hyb_frag"])


def test_p3_blind_zero_p3_stereo_zero_tie_safe_mrr_and_fail_closed_health(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = MOD.SubDAGModel(_tiny_cfg()).eval()
    mids = ["d|m1", "d|m1", "d|m2", "d|m2"]
    smis = [
        "C[C@H](O)C(=O)O[C@@H]1CC[C@H](O)C1",
        "C[C@@H](O)C(=O)O[C@H]1CC[C@@H](O)C1",
        "CC/C=C/CC(=O)OC1OC(CO)C(O)C(O)C1O",
        "CC/C=C\\CC(=O)OC1OC(CO)C(O)C(O)C1O",
    ]
    q = {
        "d|m1": [{"mz": [85.0289, 103.0395, 131.0708], "inten": [0.4, 1.0, 0.7], "precursor_mz": 203.0914, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": [40.0]}],
        "d|m2": [{"mz": [113.0603, 163.0606, 181.0712], "inten": [0.8, 1.0, 0.5], "precursor_mz": 291.1438, "adduct": "[M+H]+", "instrument_type": "Orbitrap", "ce_ev": []}],
    }
    p3 = SCORE.run_p3_and_gpu_cpu_parity(
        model, mids, smis, q, device=torch.device("cpu"), use_amp=False, n_check=4, null_ce_policy="merge204060"
    )
    assert p3["p3_pass"] is True
    assert p3["p3_blind_max_abs"] == 0.0
    assert p3["p3_stereo_tensor_bit_exact"] is True
    assert p3["p3_stereo_max_abs_diff"] == 0.0
    assert p3["parity_pass"] is True

    # Conservative tie-safe MRR@25 must NOT inflate tied all-zero scores!
    tied_df = pd.DataFrame({
        "dataset": ["ds"] * 16,
        "molecule_id": ["m1"] * 16,
        "is_answer": [True] + [False] * 15,
        "score": [0.5] * 16,
    })
    m = EVAL.compute_tie_safe_mrr25(tied_df, "score")
    assert m["mrr25"] == round(1.0 / 16.0, 5)
    assert m["r1"] == 0.0

    # Fail-closed model_health CLI check when companion `.record.json` is missing!
    ok, rc, fails = EVAL.run_model_health_cli_fail_closed(tmp_path / "missing.pt")
    assert ok is False and rc != 0 and len(fails) >= 1

    # Strict path locks block CASMI / sealed_1_3 / final_slice_t1
    for bad in ("casmi_2022/data", "sealed_1_3/foo", "final_slice_t1.txt"):
        with pytest.raises(PermissionError):
            EVAL._guard(Path(bad))

    # Parallel sparse-CSR merge MUST match sequential merge_predicted_peaks to exact 0.0!
    from concurrent.futures import ThreadPoolExecutor
    from pipeline.fiora_g3.scoring import MERGE_DA, SIMULATED_TOP, merge_predicted_peaks

    rng = np.random.default_rng(123)
    B_m, K_m = 32, 4096
    smz = rng.uniform(50.0, 500.0, size=(B_m, K_m)).astype(np.float32)
    probs = torch.softmax(torch.from_numpy(rng.normal(-5.0, 2.5, size=(B_m, K_m)).astype(np.float32)), dim=-1).numpy()
    sval = rng.random((B_m, K_m)) > 0.5
    seq = [merge_predicted_peaks(smz[i][sval[i]], probs[i][sval[i]], merge_da=MERGE_DA, top_k=SIMULATED_TOP) for i in range(B_m)]
    keep = sval & (probs >= SCORE.MIN_KEEP_PROB) & (smz > 0.0) & np.isfinite(smz) & np.isfinite(probs)
    counts = keep.sum(axis=1)
    mz_flat = np.ascontiguousarray(smz[keep], dtype=np.float64)
    pr_flat = np.ascontiguousarray(probs[keep], dtype=np.float64)
    with ThreadPoolExecutor(max_workers=4) as pool:
        par = SCORE.merge_sparse_csr_batch(mz_flat, pr_flat, counts, pool=pool, n_threads=4)
    for (am, ap), (bm, bp) in zip(seq, par):
        assert np.array_equal(am, bm) and np.array_equal(ap, bp)

    # Round-robin chiral selector must spread across >= 20 distinct molecules
    many_mids = [f"d|m{i}" for i in range(30) for _ in range(5)]
    many_smis = ["C[C@H](O)C(=O)O" for _ in many_mids]
    many_q = {f"d|m{i}": [{"mz": [100.0], "inten": [1.0], "precursor_mz": 200.0}] for i in range(30)}
    picked = SCORE._select_diverse_chiral_indices(many_mids, many_smis, many_q, 64)
    assert len(picked) == 64 and len({many_mids[i] for i in picked}) == 30


def test_colab_plan_honest_cu_caps_isolated_code_tar_and_committed_records(tmp_path: Path) -> None:
    # 1. Verify standalone code.tar.gz unpacks and imports cleanly in an isolated directory!
    code_tar = tmp_path / "code.tar.gz"
    COLAB.build_code_tar(code_tar)
    iso = tmp_path / "iso"
    iso.mkdir()
    with tarfile.open(code_tar, "r:gz") as tf:
        tf.extractall(iso, filter="data")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(iso)
    for script in ("train_subdag.py", "eval_subdag.py"):
        proc = subprocess.run(
            [sys.executable, str(iso / "pipeline" / "results" / "w35a_subdag_fwd_v5" / script), "--help"],
            env=env, capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Isolated import failed for {script}: {proc.stderr}"

    # 2. Honest worst-case CU ceilings include setup + upload + unpack + download + 4*grace overheads!
    a100_b = COLAB.compute_worst_case_cu(COLAB.A100_TIMEOUTS, 12.0)
    l4_b = COLAB.compute_worst_case_cu(COLAB.L4_TIMEOUTS, 2.73)
    assert a100_b["download_overhead_s"] == COLAB.DOWNLOAD_OVERHEAD_S
    assert a100_b["worst_case_total_seconds"] > sum(COLAB.A100_TIMEOUTS.values()) + 800
    assert a100_b["worst_case_cu"] <= COLAB.A100_MAX_CU_CAP
    assert l4_b["worst_case_cu"] <= COLAB.L4_MAX_CU_CAP

    # 3. Verify committed Phase-1 records pass all invariants!
    step0 = json.loads((RES_DIR / "step0_dag_oracle.json").read_text(encoding="utf-8"))
    assert step0["casmi_files_read"] == 0
    assert step0["stereo_bit_exact"] is True
    assert step0["dag_strictly_acyclic"] is True
    assert step0["featurization_speed"]["subdag_512_nodl_ms_per_mol"] <= 3.5
    s0_non = step0["val_non_e180_15mDa_20ppm"]
    assert s0_non["subdag_512_nodl_ee"]["gt500"] > s0_non["fiora_g3"]["gt500"] + 0.02

    plan = json.loads((RES_DIR / "colab_launch_plan.json").read_text(encoding="utf-8"))
    assert plan["casmi_files_read"] == 0 and plan["colab_cu_spent"] == 0.0
    assert plan["cu_budget"]["A100"]["worst_case_cu"] <= plan["cu_budget"]["A100"]["approved_cap_cu"]
    assert plan["cu_budget"]["L4"]["worst_case_cu"] <= plan["cu_budget"]["L4"]["approved_cap_cu"]

    smoke_rec = json.loads((RES_DIR / "cpu_smoke.record.json").read_text(encoding="utf-8"))
    assert MH.check_record(smoke_rec) == []
    smoke_eval = json.loads((RES_DIR / "cpu_smoke_eval.json").read_text(encoding="utf-8"))
    assert smoke_eval["casmi_files_read"] == 0
    assert smoke_eval["p3_pass"] is True
    assert smoke_eval["p3_stereo_tensor_bit_exact"] is True
    assert smoke_eval["p3_stereo_max_abs_diff"] == 0.0
    assert smoke_eval["p3_blind_max_abs"] == 0.0
    assert smoke_eval["parity_pass"] is True
    assert smoke_eval["model_health_pass"] is True
    assert smoke_eval["model_health_cli_rc"] == 0


def test_stage2_timstof_hygiene_and_lr_calibration() -> None:
    from pipeline.results.w35a_subdag_fwd_v5 import train_stage2 as TS2

    # 1. Wave 25A timsTOF hygiene: remaps GNPS & stray null-CE timsTOF -> QTOF, preserves native Enveda/MetaSci
    tims = CHEM.INSTRUMENT_TO_ID["timsTOF"]
    qtof = CHEM.INSTRUMENT_TO_ID["QTOF"]
    sp_b = {
        "mol_idx": np.array([0, 1, 2, 3, 4], dtype=np.int32),
        "instrument": np.array([tims, tims, tims, tims, tims], dtype=np.int8),
        "is_e180": np.array([True, False, False, False, False], dtype=np.bool_),
        "is_val": np.array([False, False, False, False, True], dtype=np.bool_),
        "is_enveda_np": np.array([False, True, False, False, False], dtype=np.bool_),
        "is_metasci_timstof": np.array([False, False, True, False, False], dtype=np.bool_),
        "is_timstof_np": np.array([False, False, False, True, False], dtype=np.bool_),
        "ce_known": np.array([True, False, True, False, False], dtype=np.bool_),
    }
    hyg = TS2.apply_w25a_timstof_hygiene(sp_b, mode="s2b_fulldata")
    assert hyg["native_enveda_timstof"] == 1
    assert hyg["native_metasci_timstof"] == 1
    assert hyg["remapped_total"] == 2  # idx 3 (is_timstof_np) + idx 4 (stray null-CE timsTOF)
    assert hyg["remaining_non_e180_stray_timstof"] == 0
    assert int(sp_b["instrument"][0]) == tims  # e180 preserved
    assert int(sp_b["instrument"][1]) == tims  # native Enveda preserved even with ce_known=False!
    assert int(sp_b["instrument"][2]) == tims  # native MetaSci preserved
    assert int(sp_b["instrument"][3]) == qtof  # GNPS timsTOF remapped -> QTOF
    assert int(sp_b["instrument"][4]) == qtof  # stray null-CE timsTOF remapped -> QTOF

    # s2a_leakfree MUST refuse Enveda/MetaSci rows
    with pytest.raises(AssertionError):
        TS2.apply_w25a_timstof_hygiene(dict(sp_b), mode="s2a_leakfree")

    # _collate_s2_batch MUST NOT clobber native Enveda timsTOF with ce_known=False!
    g = CHEM.featurize_subdag("CC(=O)Oc1ccccc1C(=O)O")
    assert g is not None
    sp_col = {
        "mol_idx": np.array([0], dtype=np.int32),
        "adduct": np.array([1], dtype=np.int8),
        "instrument": np.array([tims], dtype=np.int8),
        "ce_kind": np.array([0], dtype=np.int8),
        "ce_min": np.array([0.0], dtype=np.float32),
        "ce_ev": np.array([0.0], dtype=np.float32),
        "ce_max": np.array([0.0], dtype=np.float32),
        "ce_known": np.array([False], dtype=np.bool_),
        "prec_mz": np.array([181.05], dtype=np.float32),
        "peak_ptr": np.array([0, 2], dtype=np.int64),
        "peak_mz": np.array([121.0289, 139.0395], dtype=np.float32),
        "peak_int": np.array([1.0, 0.5], dtype=np.float32),
    }
    item = TS2._collate_s2_batch(np.array([0], dtype=np.int64), sp_col, [g], rng=None)
    assert item is not None and int(item[0]["instrument"][0].item()) == tims

    # 2. Stage-1-calibrated 5-tier LR projection covers ALL 17/17 modules cleanly
    proj = TS2.compute_s2_calibrated_lr_projections()
    assert proj["all_17_projected_ge_0_01_ep1"] is True
    assert proj["all_17_projected_ge_0_02_ep_final"] is True
    assert len(proj["modules"]) == len(MOD.TRACKED_MODULES)
    m_tiny = MOD.SubDAGModel(_tiny_cfg())
    pgs = TS2.build_w35a_s2_param_groups(m_tiny)
    assert sum(len(g["params"]) for g in pgs) == sum(1 for p in m_tiny.parameters() if p.requires_grad)


def test_stage2_ensemble_bundle_1x_featurization_and_bf16_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    m1 = MOD.SubDAGModel(cfg).eval()
    torch.manual_seed(17)
    m2 = MOD.SubDAGModel(cfg).eval()
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    MOD.save_checkpoint(p1, m1, epoch=16, global_step=100, ema_state=m1.state_dict())
    MOD.save_checkpoint(p2, m2, epoch=3, global_step=200, ema_state=m2.state_dict())

    ens_p = tmp_path / "subdag_v5_s1_s2_ens50.pt"
    man = SCORE.build_subdag_ensemble_bundle(
        [p1, p2], ens_p,
        member_names=["s1_ema", "s2b_ema"],
        weights=[0.5, 0.5],
        combine="raw_mean",
        default_metric="entropy",
    )
    assert man["format"] == "subdag_v5_ensemble_v1"
    assert man["default_metric"] == "entropy"
    assert man["weights_only_roundtrip_exact"] is True

    # Must refuse nested ensembles
    with pytest.raises(ValueError, match="nest ensemble"):
        SCORE.build_subdag_ensemble_bundle([ens_p, p1], tmp_path / "nested.pt")

    # `load_subdag_bundle` must reject NaN and negative per-member weights fail-closed
    raw_bundle = torch.load(ens_p, map_location="cpu", weights_only=True)
    for bad_w in ([float("nan"), 1.0], [1.5, -0.5], [float("inf"), 1.0], [0.0, 0.0]):
        bad_p = tmp_path / f"bad_w_{abs(hash(tuple(str(x) for x in bad_w)))}.pt"
        bad_payload = dict(raw_bundle)
        bad_payload["weights"] = bad_w
        torch.save(bad_payload, bad_p)
        with pytest.raises(ValueError, match="Invalid weights"):
            SCORE.load_subdag_bundle(bad_p, device="cpu")

    h1 = SCORE.load_subdag_bundle(p1, device="cpu")
    h2 = SCORE.load_subdag_bundle(p2, device="cpu")
    he = SCORE.load_subdag_bundle(ens_p, device="cpu")
    assert h1.is_ensemble is False and h1.default_metric == "hybrid" and h1.default_metric_explicit is False
    assert he.is_ensemble is True and he.default_metric == "entropy" and he.default_metric_explicit is True

    mids = ["d|m1", "d|m1"]
    smis = ["C[C@H](O)C(=O)O[C@@H]1CC[C@H](O)C1", "C[C@@H](O)C(=O)O[C@H]1CC[C@@H](O)C1"]
    q = {"d|m1": [{"mz": [85.0289, 103.0395, 131.0708], "inten": [0.4, 1.0, 0.7], "precursor_mz": 203.0914, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": [40.0]}]}

    s1 = SCORE.score_subdag_bundle_queries(h1, mids, smis, q, device="cpu", batch_size=2, n_proc=1, use_amp=False)
    s2 = SCORE.score_subdag_bundle_queries(h2, mids, smis, q, device="cpu", batch_size=2, n_proc=1, use_amp=False)

    calls: list[int] = []
    orig_f = SCORE.featurize_smiles_map

    def _spy(*a, **kw):
        calls.append(len(a[0]) if a else 0)
        return orig_f(*a, **kw)

    monkeypatch.setattr(SCORE, "featurize_smiles_map", _spy)
    se = SCORE.score_subdag_bundle_queries(he, mids, smis, q, device="cpu", batch_size=2, n_proc=1, use_amp=False)
    monkeypatch.setattr(SCORE, "featurize_smiles_map", orig_f)
    assert len(calls) == 1
    for met in ("hybrid", "entropy", "cosine"):
        assert float(np.max(np.abs(se[met] - (0.5 * s1[met] + 0.5 * s2[met])))) <= 1e-6

    p3 = SCORE.run_bundle_p3_and_parity(he, mids, smis, q, device="cpu", use_amp=False, n_check=2, batch_size=2, run_parity=True)
    assert p3["p3"]["p3_pass"] is True
    assert p3["p3"]["p3_blind_max_abs"] == 0.0
    assert p3["p3"]["p3_stereo_max_abs_diff"] == 0.0
    assert p3["gpu_cpu_parity"]["passed"] is True

    # Hardware-checked BF16 guard: CPU -> False, Turing T4 (7,5) -> False, Ampere A100 (8,0) -> True
    assert MOD.is_bf16_amp_supported("cpu") is False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (7, 5))
    assert MOD.is_bf16_amp_supported("cuda") is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 0))
    assert MOD.is_bf16_amp_supported("cuda") is True


def test_stage2_step_a_gate_fail_closed() -> None:
    from pipeline.results.w35a_subdag_fwd_v5 import eval_stage2 as ES2

    def _good_rep() -> dict:
        return {
            "model_health": {"passed": True, "returncode": 0},
            "p3": {"p3_pass": True},
            "gpu_cpu_parity": {"passed": True},
            "spread_ratio_s2a_vs_s1": {k: {"pass_le_1_25": True, "two_sided_ratio": 1.05} for k in ES2.REQUIRED_STEP_A_SPREAD_KEYS},
            "spread_ratio_s2a_vs_s1_entropy": {k: {"pass_le_1_25": True, "two_sided_ratio": 1.04} for k in ES2.REQUIRED_STEP_A_SPREAD_KEYS},
            "s0_2_exposure_did_vs_s1": {k: {"pass_le_0_10": True, "mean_did_z": 0.01} for k in ES2.REQUIRED_STEP_A_S0_2_KEYS},
            "vs_s1_by_variant": {
                "s2a_solo": {
                    "enveda_168": {"hybrid": {"delta": 0.005}, "entropy": {"delta": 0.008}},
                    "timsbench_17": {"hybrid": {"delta": 0.020}, "entropy": {"delta": 0.030}},
                },
                "ens50_s1_s2a": {
                    "enveda_168": {"hybrid": {"delta": 0.004}, "entropy": {"delta": 0.006}},
                    "timsbench_17": {"hybrid": {"delta": 0.015}, "entropy": {"delta": 0.025}},
                },
            },
        }

    ok, reasons = ES2.check_step_a_to_step_b_gate(_good_rep())
    assert ok is True and reasons[0].startswith("PASS")

    # Fail-closed on every missing or failing requirement
    for bad_key in ("model_health", "p3", "gpu_cpu_parity", "spread_ratio_s2a_vs_s1", "spread_ratio_s2a_vs_s1_entropy", "s0_2_exposure_did_vs_s1"):
        r = _good_rep()
        r.pop(bad_key)
        assert ES2.check_step_a_to_step_b_gate(r)[0] is False

    r_s02 = _good_rep()
    r_s02["s0_2_exposure_did_vs_s1"]["unlocked_new"] = {"pass_le_0_10": False, "mean_did_z": 0.14}
    assert ES2.check_step_a_to_step_b_gate(r_s02)[0] is False

    r_tb = _good_rep()
    r_tb["vs_s1_by_variant"]["s2a_solo"]["timsbench_17"]["entropy"]["delta"] = -0.01
    r_tb["vs_s1_by_variant"]["ens50_s1_s2a"]["timsbench_17"]["entropy"]["delta"] = -0.01
    assert ES2.check_step_a_to_step_b_gate(r_tb)[0] is False


def test_stage2_colab_driver_live_signatures_isolated_tar_and_smoke_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    from pipeline.colab_client import ColabSession
    from pipeline.results.w35a_subdag_fwd_v5 import colab_run_w35a_s2 as CS2

    # 1. Verify isolated w35a_s2_code.tar.gz unpacks and imports train_stage2.py + eval_stage2.py cleanly!
    tar_p = tmp_path / "w35a_s2_code.tar.gz"
    CS2.build_w35a_s2_code_tar(tar_p)
    iso = tmp_path / "iso_s2"
    iso.mkdir()
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(iso, filter="data")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(iso)
    for script in ("train_stage2.py", "eval_stage2.py"):
        proc = subprocess.run(
            [sys.executable, str(iso / "pipeline" / "results" / "w35a_subdag_fwd_v5" / script), "--help"],
            env=env, capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Isolated import failed for {script}: {proc.stderr}"

    # 2. SignatureCheckedSession verifies EVERY ColabSession method call against live signatures!
    recorded_calls: list[str] = []

    class SignatureCheckedSession:
        def __init__(self, *a, **kw):
            inspect.signature(ColabSession.__init__).bind(None, *a, **kw)
            self.session = a[0]
            self.allocated_gpu = "A100"
            self.max_cu_budget = kw.get("max_cu_budget", 33.0)
            recorded_calls.append("init")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            recorded_calls.append("exit")
            return False

        def exec_python(self, *a, **kw):
            inspect.signature(ColabSession.exec_python).bind(None, *a, **kw)
            recorded_calls.append("exec_python")
            code = a[0]
            if "os.path.isfile" in code:
                return subprocess.CompletedProcess([], 0, stdout="{}\n", stderr="")
            return subprocess.CompletedProcess([], 0, stdout="OK\n", stderr="")

        def upload_file_chunked(self, *a, **kw):
            inspect.signature(ColabSession.upload_file_chunked).bind(None, *a, **kw)
            recorded_calls.append("upload")
            return str(a[1])

        def download_file_chunked(self, *a, **kw):
            inspect.signature(ColabSession.download_file_chunked).bind(None, *a, **kw)
            recorded_calls.append("download")
            rp, lp = str(a[0]), Path(a[1])
            lp.parent.mkdir(parents=True, exist_ok=True)
            if rp.endswith(".record.json"):
                lp.write_text((RES_DIR / "cpu_smoke_s2a.record.json").read_text(encoding="utf-8"), encoding="utf-8")
            elif rp.endswith("eval_s2a_report.json"):
                lp.write_text(json.dumps({
                    "model_health": {"passed": True, "returncode": 0},
                    "p3": {"p3_pass": True},
                    "gpu_cpu_parity": {"passed": True},
                    "spread_ratio_s2a_vs_s1": {k: {"pass_le_1_25": True} for k in ("enveda_168", "timsbench_17", "dev04_all")},
                    "spread_ratio_s2a_vs_s1_entropy": {k: {"pass_le_1_25": True} for k in ("enveda_168", "timsbench_17", "dev04_all")},
                    "s0_2_exposure_did_vs_s1": {k: {"pass_le_0_10": True, "mean_did_z": 0.0} for k in ("train_all", "train_non_e180", "unlocked_new")},
                    "vs_s1_by_variant": {
                        "s2a_solo": {
                            "enveda_168": {"hybrid": {"delta": 0.01}, "entropy": {"delta": 0.01}},
                            "timsbench_17": {"hybrid": {"delta": 0.02}, "entropy": {"delta": 0.02}},
                        },
                    },
                }), encoding="utf-8")
            else:
                lp.write_bytes(b"stub")
            return str(lp)

        def launch_detached(self, *a, **kw):
            inspect.signature(ColabSession.launch_detached).bind(None, *a, **kw)
            recorded_calls.append(f"launch:{kw.get('job_prefix', '')}")
            return "pid"

        def poll_remote_job(self, *a, **kw):
            inspect.signature(ColabSession.poll_remote_job).bind(None, *a, **kw)
            recorded_calls.append(f"poll:{kw.get('job_prefix', '')}")
            return {"status": "done"}

    # Stub only `_build_and_verify_plan` and `_make_tar_files` to avoid re-hashing 600MB in pytest
    monkeypatch.setattr(CS2, "_build_and_verify_plan", lambda _a: {"cu_budget": {"A100": {"worst_case_cu": 32.4}}})
    monkeypatch.setattr(CS2, "_make_tar_files", lambda _s, dst, _f: (dst.write_bytes(b"tar"), dst)[1])
    args = CS2.build_arg_parser().parse_args([
        "--work-dir", str(tmp_path / "work"),
        "--plan-out", str(tmp_path / "plan.json"),
    ])
    rc = CS2.run_driver(args, session_cls=SignatureCheckedSession)
    assert rc == 0
    assert "launch:/content/w35a_subdag_s2/jobs/s2a_train" in recorded_calls
    assert "launch:/content/w35a_subdag_s2/jobs/s2a_eval" in recorded_calls
    assert "launch:/content/w35a_subdag_s2/jobs/s2b_train" in recorded_calls
    assert "launch:/content/w35a_subdag_s2/jobs/s2b_eval" in recorded_calls
    assert recorded_calls[-1] == "exit"

    # 3. Verify committed Phase-2 plan & full-size 24.90M CPU smoke records pass ALL checks!
    plan_s2 = json.loads((RES_DIR / "colab_launch_plan_s2.json").read_text(encoding="utf-8"))
    assert plan_s2["verified_inputs"]["casmi_files_read"] == 0
    assert plan_s2["cu_budget"]["A100"]["within_approved_ceiling"] is True
    assert plan_s2["cu_budget"]["L4"]["within_approved_ceiling"] is True
    assert plan_s2["stage1_calibrated_lr_projections"]["all_17_projected_ge_0_01_ep1"] is True
    assert plan_s2["stage1_calibrated_lr_projections"]["all_17_projected_ge_0_02_ep_final"] is True

    smoke_s2 = json.loads((RES_DIR / "cpu_smoke_s2_summary.json").read_text(encoding="utf-8"))
    assert smoke_s2["all_checks_passed"] is True
    assert smoke_s2["s2a"]["model_health_cli_rc"] == 0
    assert smoke_s2["s2b"]["model_health_cli_rc"] == 0
    assert smoke_s2["ensemble_bundle_smoke"]["featurize_smiles_map_calls"] == 1
    assert smoke_s2["ensemble_bundle_smoke"]["weights_only_roundtrip_exact"] is True
    assert smoke_s2["ensemble_bundle_smoke"]["p3_ens50"]["p3_pass"] is True
    assert MH.check_record(json.loads((RES_DIR / "cpu_smoke_s2a.record.json").read_text(encoding="utf-8"))) == []
    assert MH.check_record(json.loads((RES_DIR / "cpu_smoke_s2b.record.json").read_text(encoding="utf-8"))) == []
