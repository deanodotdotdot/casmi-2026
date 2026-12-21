#!/usr/bin/env python3
"""Full-size (~30.54M param) CPU smoke, official `model_health.py` CLI, DeviceEMA, P3==0, and `weights_only=True` check."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.ringexo_fwd.dataset import (  # noqa: E402
    collate_train_batch,
    load_stage1_pack,
    precompute_mol_graphs,
)
from pipeline.ringexo_fwd.featurizer import ADDUCTS, CE_KINDS, INSTRUMENTS, MAX_FRAGS, MAX_RINGS  # noqa: E402
from pipeline.ringexo_fwd.infer import score_candidate_queries  # noqa: E402
from pipeline.ringexo_fwd.loss import compute_dual_space_loss  # noqa: E402
from pipeline.ringexo_fwd.model import (  # noqa: E402
    TRACKED_MODULES,
    RingExoConfig,
    RingExoFwdModel,
    compute_model_health,
    load_checkpoint,
    save_checkpoint,
    snapshot_init_weights,
    verify_tracked_module_coverage,
)
from pipeline.ringexo_fwd.train import DeviceEMA, build_optimizer_param_groups  # noqa: E402

DEFAULT_PACK = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack")


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(4)
    torch.manual_seed(20261213)
    np.random.seed(20261213)

    out_dir = ROOT / "build" / "w31a_ringexo_fwd_v4" / "cpu_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(__file__).resolve().parent

    smiles, sp = load_stage1_pack(DEFAULT_PACK)
    is_val = sp["is_val"].astype(bool)
    train_pool = np.flatnonzero(~is_val)

    # Select 64 diverse real training spectra spanning ALL adducts, instruments, CE kinds, and molecule sizes
    rng = np.random.default_rng(20261213)
    picked: list[int] = []
    seen_s: set[int] = set()

    def _add_where(mask: np.ndarray, k: int) -> None:
        cand = train_pool[mask[train_pool]]
        if len(cand) == 0:
            return
        rng.shuffle(cand)
        added = 0
        for si in cand:
            sii = int(si)
            if sii in seen_s:
                continue
            mi = int(sp["mol_idx"][sii])
            if len(smiles[mi]) > 140:
                continue
            seen_s.add(sii)
            picked.append(sii)
            added += 1
            if added >= k:
                break

    for aid in range(1, len(ADDUCTS)):
        _add_where(sp["adduct"] == aid, 3)
    for iid in range(len(INSTRUMENTS)):
        _add_where(sp["instrument"] == iid, 3)
    for cid in range(len(CE_KINDS)):
        _add_where(sp["ce_kind"] == cid, 3)
    while len(picked) < 64:
        _add_where(np.ones(len(sp["mol_idx"]), dtype=bool), 64 - len(picked))
    picked = picked[:64]

    uniq_m = sorted(set(int(sp["mol_idx"][i]) for i in picked))
    g_sub = precompute_mol_graphs([smiles[i] for i in uniq_m], n_proc=1, max_frags=MAX_FRAGS, max_rings=MAX_RINGS)
    mol_graphs = [None] * len(smiles)
    for mi, g in zip(uniq_m, g_sub):
        mol_graphs[mi] = g
    picked = [si for si in picked if mol_graphs[int(sp["mol_idx"][si])] is not None]
    picked_arr = np.asarray(picked, dtype=np.int64)

    # Full-size production model (~30.54M params) + device-resident `_foreach_lerp_` EMA
    device = torch.device("cpu")
    model = RingExoFwdModel(RingExoConfig()).to(device)
    n_params = verify_tracked_module_coverage(model)
    init_snap = snapshot_init_weights(model)
    ema = DeviceEMA(model, device=device)

    opt = torch.optim.AdamW(
        build_optimizer_param_groups(model, lr=6e-4, cond_emb_lr_mult=4.0, cond_mlp_lr_mult=2.0, weight_decay=1e-4),
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    n_epochs = 8
    batch_size = 8
    global_step = 0
    ep_losses: list[float] = []
    step_times_ms: list[float] = []
    for ep in range(1, n_epochs + 1):
        model.train()
        ep_rng = np.random.default_rng(20261213 + ep * 97)
        perm = ep_rng.permutation(picked_arr)
        l_sum, n_cnt = 0.0, 0
        for s0 in range(0, len(perm), batch_size):
            b_idx = perm[s0 : min(s0 + batch_size, len(perm))]
            packed = collate_train_batch(
                b_idx, sp, mol_graphs,
                rng=ep_rng, adduct_drop=0.10, inst_drop=0.20, ce_drop=0.20,
            )
            assert packed is not None
            batch, t_mz, t_in, t_va, t_sw = packed
            t_step = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss, m = compute_dual_space_loss(out, t_mz, t_in, t_va, sample_weight=t_sw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            global_step += 1
            eff_ema = min(0.995, (1.0 + global_step) / (10.0 + global_step))
            ema.update(model, eff_ema)
            step_times_ms.append(1000.0 * (time.perf_counter() - t_step))
            bs = int(batch["batch_size"])
            l_sum += m["loss"] * bs
            n_cnt += bs
        ep_losses.append(round(l_sum / max(n_cnt, 1), 5))
        print(f"[smoke] ep {ep}/{n_epochs} step={global_step} loss={ep_losses[-1]:.5f}", flush=True)

    assert global_step >= 50, f"Expected >= 50 steps, got {global_step}"

    # Save checkpoint (including EMA) & write committed `.record.json` for direct Opus audit
    ckpt_p = save_checkpoint(
        out_dir / "ringexo_v4_cpu_smoke.pt",
        model,
        ema_state=ema.cpu_state_dict(),
        meta={"epoch": n_epochs, "global_step": global_step, "train_loss_ep1": ep_losses[0], "train_loss_last": ep_losses[-1]},
    )
    health = compute_model_health(model, init_snap)
    rec = {
        "schema_version": "ringexo_fwd_record/v4",
        "checkpoint": ckpt_p.name,
        "n_params": n_params,
        "meta": {
            "epoch": n_epochs,
            "global_step": global_step,
            "train_loss_ep1": ep_losses[0],
            "train_loss_last": ep_losses[-1],
            "max_frags": MAX_FRAGS,
        },
        **health,
    }
    rec_text = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    rec_p = ckpt_p.with_suffix(".record.json")
    rec_p.write_text(rec_text, encoding="utf-8")
    committed_rec_p = res_dir / "cpu_smoke.record.json"
    committed_rec_p.write_text(rec_text, encoding="utf-8")

    mh_proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(committed_rec_p)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(mh_proc.stdout, mh_proc.stderr, flush=True)

    # weights_only=True bit-exact roundtrip + unstripped chiral (R)/(S) & (E)/(Z) stereo test (fresh graph_cache=None)
    model.eval()
    reloaded, _ = load_checkpoint(ckpt_p, device="cpu", use_ema=False)

    test_smis_a = [
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)ccc1O",
        "C[C@H](O)C(=O)N[C@@H](Cc1ccccc1)C(=O)O",
        "C/C=C/C(=O)Oc1ccc(O)cc1",
    ]
    test_smis_b = [
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)ccc1O",
        "C[C@@H](O)C(=O)N[C@H](Cc1ccccc1)C(=O)O",
        "C/C=C\\C(=O)Oc1ccc(O)cc1",
    ]
    queries = {
        "q0": [{"mz": [151.003, 287.055, 303.050], "inten": [0.4, 0.7, 1.0], "precursor_mz": 479.1184, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 30.0}],
        "q1": [{"mz": [120.081, 166.086], "inten": [0.6, 1.0], "precursor_mz": 238.1074, "adduct": "[M+H]+", "instrument_type": "Orbitrap", "ce_ev": 25.0}],
        "q2": [{"mz": [69.034, 111.044], "inten": [0.5, 1.0], "precursor_mz": 179.0703, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
    }
    blind_q = {
        k: [{"mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"], "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"]}]
        for k, v in queries.items()
    }
    mids = ["q0", "q1", "q2"]
    s_orig = score_candidate_queries(model, test_smis_a, mids, queries, device="cpu", batch_size=3, n_proc=1, graph_cache=None, use_amp=False)
    s_rel_a = score_candidate_queries(reloaded, test_smis_a, mids, queries, device="cpu", batch_size=3, n_proc=1, graph_cache=None, use_amp=False)
    s_rel_b = score_candidate_queries(reloaded, test_smis_b, mids, queries, device="cpu", batch_size=3, n_proc=1, graph_cache=None, use_amp=False)
    s_blind = score_candidate_queries(reloaded, test_smis_a, mids, blind_q, device="cpu", batch_size=3, n_proc=1, graph_cache=None, use_amp=False)

    rt_max_diff = max(float(np.max(np.abs(s_orig[k] - s_rel_a[k]))) for k in ("hybrid", "cosine", "entropy", "nl_hybrid"))
    p3_blind = max(float(np.max(np.abs(s_blind[k]))) for k in ("hybrid", "cosine", "entropy", "nl_hybrid"))
    p3_stereo = max(float(np.max(np.abs(s_rel_a[k] - s_rel_b[k]))) for k in ("hybrid", "cosine", "entropy", "nl_hybrid"))

    rel_vals = list(health["rel_l2"].values())
    summary = {
        "schema_version": "w31a_cpu_smoke/v2",
        "n_params": int(n_params),
        "max_frags": MAX_FRAGS,
        "n_tracked_modules": len(TRACKED_MODULES),
        "n_smoke_mols": len(uniq_m),
        "n_smoke_spectra": len(picked),
        "epochs": n_epochs,
        "global_step": global_step,
        "mean_step_ms_cpu": round(float(np.mean(step_times_ms)), 1),
        "median_step_ms_cpu": round(float(np.median(step_times_ms)), 1),
        "elapsed_seconds": round(time.time() - t0, 1),
        "train_loss_ep1": ep_losses[0],
        "train_loss_last": ep_losses[-1],
        "train_loss_dropped": bool(ep_losses[-1] < ep_losses[0]),
        "min_rel_l2": round(min(rel_vals), 6),
        "max_rel_l2": round(max(rel_vals), 6),
        "rel_l2": {k: round(v, 6) for k, v in sorted(health["rel_l2"].items())},
        "conditioning_norms_min": {
            k: round(min(d.values()), 6) for k, d in health["conditioning_norms"].items()
        },
        "committed_record_json": str(committed_rec_p.relative_to(ROOT)),
        "model_health_cli_rc": int(mh_proc.returncode),
        "model_health_pass": bool(mh_proc.returncode == 0),
        "p3_blind_max_abs": p3_blind,
        "p3_stereo_max_abs_diff": p3_stereo,
        "weights_only_roundtrip_max_abs_diff": rt_max_diff,
        "weights_only_roundtrip_bit_exact": bool(rt_max_diff == 0.0),
    }
    out_json = res_dir / "cpu_smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if (summary["model_health_pass"] and p3_blind == 0.0 and p3_stereo == 0.0 and rt_max_diff == 0.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
