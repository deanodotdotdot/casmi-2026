"""Step-based multi-view trainer for W13-C1 MA-1A-Lite (`pipeline.subformula_ranker.train_multiview`).

Warm-starts the shipped v2 checkpoint (`--warm-start-ckpt`, strict allowlist of new modules), turns on the
MA-1A-Lite flags (`use_sy_conditioning`, `use_view_quality_pooler`; Graphormer checkpointing with
`--grad-checkpointing`), and trains on molecule-grouped multi-view micro-batches (`G=16`, `E[V]=2.40`).

  - Health: `init_snapshot` is captured AFTER the warm start, so `rel_l2` measures movement from v2 for pretrained
    modules and from initialisation for new ones; records list `expected_modules` / `expected_scalars`.
  - LR groups (AdamW): Graphormer `4e-5`, other pretrained (peak transformer, FP head, projections, scorer) `5e-5`,
    conditioner `8e-5`, new modules (SY projection, view pooler) `3e-4`; 200-step linear warmup then cosine.
  - Schedule: `K=4` hard negatives for steps `1..k_ramp_step`, `K=8` after; `grad_accum` micro-batches per step.
  - Every `--ckpt-every` (500) steps: full resumable state (model, EMA, optimizer, scheduler, Python/NumPy/Torch
    RNG, sampler epoch/cursor, memory banks, step-timing log) + `last.pt` + `last.record.json`.
  - In-trainer CU auto-abort at step `--cu-check-step` (100, `K=4`) and at `k_ramp_step + 50` (`K=8`): projects the
    billed L4 CU with `pipeline.colab_job.project_cu_from_step_timings` plus startup and `360 s` per segment setup
    at `2.73 CU/hr`; if the projection exceeds `--cu-hard-cap`, saves a checkpoint and exits with code 3.
  - MA-1A-Joint: `--cross-view-fusion` adds the cross-view peak fusion (`--cross-view-n-layers`, default 2), the joint
    all-view MaxSim and the fused Head-1 FP (loss weights `MultiViewLossWeights.joint()`); a newly initialised fusion
    module trains at `lr_new`. `--joint-maxsim-only` is the ablation without fusion. `--v-choices` / `--v-probs` set the
    views-per-molecule draw; `--source-fracs e180,real_other,sim,t25` overrides the source mix.
  - MA-1A-Joint-Rxn: `--rxn-pair-bias` (implies `--cross-view-fusion`) adds the 12-dim fp32 cross-view chemistry pair
    bias (`CrossViewPeakFusion.rxn_pair_mlp`, `--rxn-pair-hidden`, default 32). Parameters the warm start newly
    initialised train at `lr_new`: the whole fusion from v2 / MA-1A-Lite, only `rxn_pair_mlp` from MA-1A-Joint.
  - `--probe`: worst-case VRAM/throughput check (forced `V=4`, `K=8`, large molecules, 64 peaks per view);
    writes `probe_report.json` and exits with code 4 if peak VRAM exceeds `--vram-limit-gb`.

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.colab_job import project_cu_from_step_timings
from pipeline.flare.graph_data import CompactGraphCache, move_graph_batch
from pipeline.model_health import check_record
from pipeline.paths import INPUTS
from pipeline.subformula_ranker.fp_targets import tanimoto_metrics_np
from pipeline.subformula_ranker.model import SubformulaRankerConfig, SubformulaRankerModel, score_candidates
from pipeline.subformula_ranker.multiview import (
    ClsMemoryBank,
    MolIdMemoryBank,
    MultiViewLossWeights,
    multiview_loss,
    uniform_view_weights,
    warm_start_from_checkpoint,
)
from pipeline.subformula_ranker.multiview_data import (
    EXCLUSION_FILE,
    MA0B_N_EXCLUDED,
    CursorSampler,
    MultiViewBatchDataset,
    MultiViewMixConfig,
    SOURCE_NAMES,
    V_CHOICES,
    V_PROBS,
    build_val_groups,
    identity_collate,
    load_multiview_pack,
    materialize_groups,
)
from pipeline.subformula_ranker.tokenizer import TokenizerConfig

DEFAULT_PACK_DIR: Path = INPUTS / "w13_unified_timstof_pack"
DEFAULT_WARM_START: Path = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
SEGMENT_SETUP_SECONDS: float = 360.0
EXIT_CU_ABORT: int = 3
EXIT_PROBE_VRAM: int = 4
EXIT_INCOMPLETE: int = 5  # stopped (wall or segment) before total_steps: resume from resume_state.pt


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="W13-C1 MA-1A-Lite multi-view warm-start trainer")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--t25-pack-dir", type=Path, default=None, help="T25 pack dir; only [M+Na]+ rows are loaded")
    ap.add_argument("--real-only", action="store_true", help="Zero simulated spectra (50:50 real_e180:real_other)")
    ap.add_argument("--exclusion-file", type=Path, default=EXCLUSION_FILE)
    ap.add_argument("--expected-n-excluded", type=int, default=MA0B_N_EXCLUDED)
    ap.add_argument("--simulable-mask", type=Path, default=None)
    ap.add_argument("--banned-ik14-file", type=Path, default=None)
    ap.add_argument("--warm-start-ckpt", type=Path, default=DEFAULT_WARM_START)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--no-sy-conditioning", action="store_true")
    ap.add_argument("--no-view-pooler", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true")
    # MA-1A-Joint (all off by default: the MA-1A-Lite model and objective)
    ap.add_argument("--cross-view-fusion", action="store_true",
                    help="MA-1A-Joint: cross-view peak fusion + joint all-view MaxSim + fused Head-1 FP")
    ap.add_argument("--cross-view-n-layers", type=int, default=2)
    ap.add_argument("--rxn-pair-bias", action="store_true",
                    help="MA-1A-Joint-Rxn: 12-dim cross-view chemistry pair bias in the fusion (implies --cross-view-fusion)")
    ap.add_argument("--rxn-pair-hidden", type=int, default=32)
    ap.add_argument("--joint-maxsim-only", action="store_true",
                    help="Ablation: joint all-view MaxSim on unfused per-view tokens (no fusion, no fused FP head)")
    ap.add_argument("--v-choices", type=str, default=",".join(str(v) for v in V_CHOICES),
                    help="Comma-separated views-per-molecule choices for the sampler")
    ap.add_argument("--v-probs", type=str, default=",".join(f"{p:.2f}" for p in V_PROBS),
                    help="Comma-separated probabilities for --v-choices (sum to 1)")
    ap.add_argument("--source-fracs", type=str, default=None,
                    help="Comma-separated e180,real_other,sim,t25 molecule-source fractions (not with --real-only)")
    # schedule & batching
    ap.add_argument("--total-steps", type=int, default=2400)
    ap.add_argument("--k-ramp-step", type=int, default=1200)
    ap.add_argument("--k-initial", type=int, default=4)
    ap.add_argument("--k-final", type=int, default=8)
    ap.add_argument("--g", type=int, default=16, help="Distinct molecules per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--batches-per-epoch", type=int, default=4800)
    ap.add_argument("--memory-bank-size", type=int, default=256)
    ap.add_argument("--cls-bank-size", type=int, default=256)
    ap.add_argument("--lr-graphormer", type=float, default=4e-5)
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--lr-conditioner", type=float, default=8e-5)
    ap.add_argument("--lr-new", type=float, default=3e-4)
    ap.add_argument("--lr-min-mult", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema-decay", type=float, default=0.995, help="0.995: a 2,400-step warm start (0.999 lags too far)")
    ap.add_argument("--clip-norm", type=float, default=2.0)
    ap.add_argument("--fp-pos-weight", type=float, default=1.0)
    ap.add_argument("--sim-subformula-dropout", type=float, default=0.20)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=500)
    # checkpoints & compute guards
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--cu-hard-cap", type=float, default=12.0)
    ap.add_argument("--cu-check-step", type=int, default=100)
    ap.add_argument("--cu-ramp-check-offset", type=int, default=50)
    ap.add_argument("--k8-cost-ratio", type=float, default=1.35, help="Assumed K=8/K=4 step cost before K=8 is measured")
    ap.add_argument("--gpu-name", type=str, default="L4")
    ap.add_argument("--segment-setup-seconds", type=float, default=SEGMENT_SETUP_SECONDS)
    ap.add_argument("--segment-seconds", type=float, default=4 * 3600.0)
    ap.add_argument("--max-wall-seconds", type=int, default=0)
    ap.add_argument("--stop-after-step", type=int, default=0, help="Save and stop cleanly after this step (segment end)")
    # probe
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe-top-n", type=int, default=256, help="Probe pool: the N heaviest molecules with 4 real views")
    ap.add_argument("--check-data-only", action="store_true",
                    help="0 CU: load the packs with this exact configuration, write data_check.json, exit (no training)")
    ap.add_argument("--vram-limit-gb", type=float, default=20.0)
    # runtime
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    return ap


# --------------------------------------------------------------------------------------------- helpers
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict[str, Any]:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_model_from_warm_start(path: Path, *, sy: bool, pooler: bool, grad_ckpt: bool, cross_view_fusion: bool = False,
                                cross_view_n_layers: int = 2, joint_maxsim: bool = False, fused_fp_head: bool = False,
                                rxn_pair_bias: bool = False, rxn_pair_hidden: int = 32,
                                ) -> tuple[SubformulaRankerModel, dict[str, Any]]:
    """Architecture comes from the warm-start checkpoint; only the MA-1A flags are switched on.

    The MA-1A-Joint (and Joint-Rxn) flags are switched on when asked; they are never switched off for a checkpoint that
    already has them (its weights would not load). A checkpoint that already has the fusion module keeps its layer
    count, and one that already has the chemistry bias keeps its hidden width."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg_d = dict(ckpt["config"])
    cfg_d.update(use_sy_conditioning=bool(sy), use_view_quality_pooler=bool(pooler),
                 grad_checkpointing=bool(grad_ckpt), graphormer_grad_checkpointing=bool(grad_ckpt))
    src_fusion = bool(cfg_d.get("use_cross_view_fusion", False))
    if cross_view_fusion and src_fusion and int(cfg_d.get("cross_view_n_layers", 2)) != int(cross_view_n_layers):
        raise ValueError(f"warm-start checkpoint has cross_view_n_layers={cfg_d.get('cross_view_n_layers')}, "
                         f"asked for {cross_view_n_layers}")
    if cross_view_fusion and not src_fusion:
        cfg_d["cross_view_n_layers"] = int(cross_view_n_layers)
    cfg_d["use_cross_view_fusion"] = src_fusion or bool(cross_view_fusion)
    cfg_d["use_joint_maxsim"] = bool(cfg_d.get("use_joint_maxsim", False)) or bool(joint_maxsim)
    cfg_d["use_fused_fp_head"] = bool(cfg_d.get("use_fused_fp_head", False)) or bool(fused_fp_head)
    src_rxn = bool(cfg_d.get("use_rxn_pair_bias", False))
    if rxn_pair_bias and src_rxn and int(cfg_d.get("rxn_pair_hidden", 32)) != int(rxn_pair_hidden):
        raise ValueError(f"warm-start checkpoint has rxn_pair_hidden={cfg_d.get('rxn_pair_hidden')}, asked for {rxn_pair_hidden}")
    if rxn_pair_bias and not src_rxn:
        if not cfg_d["use_cross_view_fusion"]:
            raise ValueError("rxn_pair_bias needs the cross-view fusion (cross_view_fusion=True)")
        cfg_d["rxn_pair_hidden"] = int(rxn_pair_hidden)
    cfg_d["use_rxn_pair_bias"] = src_rxn or bool(rxn_pair_bias)
    cfg = SubformulaRankerConfig.from_dict(cfg_d)
    model = SubformulaRankerModel(cfg=cfg, graphormer_args=ckpt.get("graphormer_args"),
                                  tokenizer_cfg=TokenizerConfig.from_dict(ckpt.get("tokenizer_config", {})))
    info = warm_start_from_checkpoint(model, path)
    return model, info


def param_groups(model: SubformulaRankerModel, args: argparse.Namespace,
                 warm_info: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Four disjoint AdamW groups (every trainable parameter in exactly one group).

    A `cross_view_fusion` parameter joins `new` only when the warm start initialised it (its key is in
    `warm_info["new_keys"]`: the whole fusion from v2 or MA-1A-Lite, only `rxn_pair_mlp` from MA-1A-Joint); loaded from
    a checkpoint that already has it, it is `backbone`. Without `warm_info` the whole fusion is `new`."""
    ids = lambda mods: {id(p) for m in mods if m is not None for p in m.parameters()}  # noqa: E731
    fusion = getattr(model, "cross_view_fusion", None)
    new_ids = ids([model.spec_encoder.conditioner.sy_proj, model.view_quality_pooler])
    if fusion is not None:
        new_keys = None if warm_info is None else {str(k) for k in warm_info.get("new_keys", [])}
        new_ids |= {id(p) for n, p in fusion.named_parameters() if new_keys is None or f"cross_view_fusion.{n}" in new_keys}
    graph_ids = ids([model.mol_encoder.graphormer])
    cond_ids = ids([model.spec_encoder.conditioner]) - new_ids
    groups: dict[str, list[torch.nn.Parameter]] = {"graphormer": [], "backbone": [], "conditioner": [], "new": []}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        key = "new" if id(p) in new_ids else "graphormer" if id(p) in graph_ids else "conditioner" if id(p) in cond_ids else "backbone"
        groups[key].append(p)
    lrs = {"graphormer": args.lr_graphormer, "backbone": args.lr_backbone, "conditioner": args.lr_conditioner, "new": args.lr_new}
    return [{"name": k, "params": v, "lr": float(lrs[k]), "base_lr": float(lrs[k])} for k, v in groups.items() if v]


def parse_v_schedule(choices: str, probs: str) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Parse `--v-choices` / `--v-probs` (same length, choices >= 1 and distinct, probabilities >= 0 summing to 1)."""
    vc = tuple(int(x) for x in str(choices).split(",") if x.strip())
    vp = tuple(float(x) for x in str(probs).split(",") if x.strip())
    if not vc or len(vc) != len(vp):
        raise ValueError(f"--v-choices {vc} and --v-probs {vp} must be non-empty and the same length")
    if min(vc) < 1 or len(set(vc)) != len(vc):
        raise ValueError(f"--v-choices must be distinct integers >= 1, got {vc}")
    if min(vp) < 0 or abs(sum(vp) - 1.0) > 1e-6:
        raise ValueError(f"--v-probs must be >= 0 and sum to 1, got {vp}")
    return vc, vp


def build_mix_config(args: argparse.Namespace) -> MultiViewMixConfig:
    """Source mix: the MA-1A-Lite defaults (T25 10% when its pack is given, else simulated 50%), or `--source-fracs`."""
    if getattr(args, "source_fracs", None):
        if args.real_only:
            raise ValueError("--source-fracs cannot be combined with --real-only (which fixes 50:50 real_e180:real_other)")
        f = [float(x) for x in str(args.source_fracs).split(",") if x.strip()]
        if len(f) != 4:
            raise ValueError(f"--source-fracs needs 4 values e180,real_other,sim,t25, got {f}")
        return MultiViewMixConfig(frac_e180=f[0], frac_real_other=f[1], frac_sim=f[2], frac_t25=f[3], real_only=False,
                                  sim_subformula_dropout=float(args.sim_subformula_dropout))
    return MultiViewMixConfig(real_only=bool(args.real_only), sim_subformula_dropout=float(args.sim_subformula_dropout),
                              frac_t25=0.10 if args.t25_pack_dir is not None else 0.0,
                              frac_sim=0.40 if args.t25_pack_dir is not None else 0.50)


def lr_multiplier(step: int, *, warmup: int, total: int, min_mult: float) -> float:
    wu = max(1, int(warmup))
    if step < wu:
        return float(step + 1) / float(wu)
    prog = min(1.0, float(step - wu) / float(max(1, total - wu)))
    return float(min_mult) + (1.0 - float(min_mult)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.data.mul_(float(decay)).add_(p.data, alpha=1.0 - float(decay))
        for be, b in zip(ema.buffers(), model.buffers()):
            be.data.copy_(b.data)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    nb = device.type == "cuda"
    out = dict(batch)
    out["spec_batch"] = {k: v.to(device, non_blocking=nb) for k, v in batch["spec_batch"].items()}
    out["cand_graphs"] = move_graph_batch(batch["cand_graphs"], device, non_blocking=nb)
    for k in ("view_index", "view_mask", "view_group", "fp_targets", "pos_cand_idx", "hn_cand_idx", "hn_valid",
              "mol_indices", "cand_mol_indices"):
        out[k] = batch[k].to(device, non_blocking=nb)
    return out


# --------------------------------------------------------------------------------------------- CU guard
def cu_guard_check(
    *, step: int, timing_lines: list[str], total_steps: int, k_ramp_step: int, phase: str, startup_s: float,
    prior_billed_s: float, elapsed_train_s: float, cu_hard_cap: float, gpu: str = "L4",
    k8_cost_ratio: float = 1.35, setup_s: float = SEGMENT_SETUP_SECONDS, segment_s: float = 4 * 3600.0,
    min_delta_steps: int = 50, segment_wall_s: float | None = None,
) -> dict[str, Any]:
    """Project billed CU from this segment's step timings. `abort=True` when the projection exceeds `cu_hard_cap`, OR
    when the remaining steps cannot finish inside THIS segment's wall budget (`segment_wall_s`): the launcher's
    worst-case ledger accounting cannot fund a second full segment under the same cap, so a run that needs one is
    stopped at the check (with a full checkpoint) instead of after the money is spent."""
    rate = float(APPROX_CU_PER_HR.get(str(gpu).upper(), max(APPROX_CU_PER_HR.values())))
    if phase == "k8":
        lines = [ln for ln in timing_lines if int(ln.split()[1].split("/")[0]) >= int(k_ramp_step)]
    else:
        lines = list(timing_lines)
    proj = project_cu_from_step_timings("\n".join(lines), total_steps=int(total_steps), gpu=gpu, min_delta_steps=int(min_delta_steps))
    if proj is None:
        return {"step": int(step), "phase": phase, "abort": False, "reason": "insufficient timing lines", "projection": None}
    sps = float(proj["sec_per_step"])
    remaining = max(0, int(total_steps) - int(step))
    if phase == "k4":
        k4_rem = max(0, int(k_ramp_step) - int(step))
        rem_s = k4_rem * sps + (remaining - k4_rem) * sps * float(k8_cost_ratio)
    else:
        rem_s = remaining * sps
    run_s = float(prior_billed_s) + float(startup_s) + float(elapsed_train_s) + rem_s
    n_segments = max(1, math.ceil(run_s / float(segment_s)))
    billed_cu = (run_s + n_segments * float(setup_s)) * rate / 3600.0
    this_segment_s = float(startup_s) + float(elapsed_train_s) + rem_s
    wall = float(segment_wall_s) if segment_wall_s else float(segment_s) - float(setup_s)
    over_cap, over_wall = billed_cu > float(cu_hard_cap), this_segment_s > wall
    reason = "over_cu_cap" if over_cap else ("cannot_finish_in_segment" if over_wall else "ok")
    return {"step": int(step), "phase": phase, "abort": bool(over_cap or over_wall), "reason": reason, "projection": proj,
            "sec_per_step": sps, "projected_billed_cu": round(billed_cu, 4), "cu_hard_cap": float(cu_hard_cap),
            "n_segments": n_segments, "projected_segment_s": round(this_segment_s, 1), "segment_wall_s": wall,
            "cu_per_hr": rate, "setup_s_per_segment": float(setup_s)}


def movement(model: SubformulaRankerModel, init_snapshot: Mapping[str, Mapping[str, torch.Tensor]]) -> dict[str, float]:
    """Relative L2 movement from the warm start per health group, plus `conditioner_pretrained`: the `conditioner` group
    WITHOUT the new `sy_proj` parameters, so the pretrained adduct/energy/polarity embeddings are judged on their own."""
    out = dict(model.build_health_record(init_snapshot)["rel_l2"])
    cur = dict(model.spec_encoder.conditioner.named_parameters())
    d2 = b2 = 0.0
    for k, w0 in init_snapshot.get("conditioner", {}).items():
        if k.startswith("sy_proj.") or k not in cur:
            continue
        d2 += float((cur[k].detach().cpu().float() - w0).pow(2).sum())
        b2 += float(w0.pow(2).sum())
    out["conditioner_pretrained"] = math.sqrt(d2) / max(math.sqrt(b2), 1e-12)
    return out


def build_val_batches(args: argparse.Namespace, pack: Any) -> list[dict[str, Any]]:
    """Deterministic validation micro-batches (real views only, no PG-02 dropout) for the held-out molecules."""
    val_groups = build_val_groups(pack) if int(args.val_size) > 0 else []
    vrng = np.random.default_rng(int(args.seed) + 4242)
    val_cache = CompactGraphCache(max_size=20000, canonicalized=False, fp16_x=True, strip_stereo=False)
    ds_kw = pack.dataset_kwargs
    return [materialize_groups(val_groups[i: i + int(args.g)], pack.sampler.store_list, vrng, smiles=ds_kw["smiles"],
                               formulas=ds_kw["formulas"], fp_source=ds_kw["fp_source"], tok_cfg=ds_kw["tok_cfg"],
                               template_bank=ds_kw["template_bank"], aug_cfg=ds_kw["aug_cfg"], graph_cache=val_cache,
                               sim_dropout=0.0)
            for i in range(0, len(val_groups), int(args.g))]


def data_check_config(args: argparse.Namespace) -> dict[str, Any]:
    """Every argument that changes which molecules the sampler holds (the launcher binds its data-check record to it)."""
    vc, vp = parse_v_schedule(getattr(args, "v_choices", "1,2,3,4"), getattr(args, "v_probs", "0.20,0.35,0.30,0.15"))
    return {"g": int(args.g), "val_size": int(args.val_size), "seed": int(args.seed), "probe": bool(args.probe),
            "probe_top_n": int(args.probe_top_n) if args.probe else 0, "real_only": bool(args.real_only),
            "t25": args.t25_pack_dir is not None, "expected_n_excluded": args.expected_n_excluded,
            # the probe forces K=8 throughout (see `train_multiview`); the launcher parses unprocessed arguments
            "k_initial": 8 if args.probe else int(args.k_initial), "k_final": 8 if args.probe else int(args.k_final),
            # non-default sampler options only, so records written before these options existed still match
            **({"v_schedule": [list(vc), list(vp)]} if (vc, vp) != (tuple(V_CHOICES), tuple(V_PROBS)) else {}),
            **({"source_fracs": str(args.source_fracs)} if getattr(args, "source_fracs", None) else {})}


# --------------------------------------------------------------------------------------------- validation
@torch.no_grad()
def evaluate_val(model: SubformulaRankerModel, val_batches: list[dict[str, Any]], device: torch.device) -> dict[str, float]:
    """Same-formula MRR with pooled (learned), uniform-mean and single-view scoring + pooled FP Tanimoto."""
    if not val_batches:
        return {}
    was = model.training
    model.eval()
    rr = {"pooled": [], "uniform": [], "view": []}
    fp_p, fp_t = [], []
    for raw in val_batches:
        b = move_batch(raw, device)
        enc = model.encode_spectra(b["spec_batch"])
        cand = model.encode_molecules(b["cand_graphs"])
        vi, vm = b["view_index"].clamp(min=0), b["view_mask"].bool()
        fused = model.fuse_molecule_views(enc, b["spec_batch"], b["view_index"], vm) if model.cfg.uses_joint_views else None
        if fused is not None:
            w_fp, w_h2 = fused["w_fp"], fused["w_h2"]
        elif model.view_quality_pooler is not None:
            w_fp, w_h2 = model.view_quality_pooler.pool_weights(enc["view_gate_logits"], b["view_index"], vm)
        else:
            w_fp = w_h2 = uniform_view_weights(vm)
        sc = score_candidates(enc["peak_tokens"], enc["peak_mask"], enc["peak_weights"], enc["global_vec"],
                              cand["atom_tokens"], cand["atom_mask"], cand["global_vec"],
                              alpha=float(model.scorer.alpha), gamma=float(model.scorer.gamma))["score"].float()
        uni = torch.einsum("gv,gvm->gm", uniform_view_weights(vm), sc[vi])
        if fused is not None and "pt_joint" in fused:
            # "pooled" is the joint all-view MaxSim (the live scorer's molecule score); "uniform"/"view" stay pre-fusion
            pooled = torch.stack([
                score_candidates(fused["pt_joint"][gi], fused["pm_joint"][gi], fused["pw_joint"][gi], fused["gv_joint"][gi],
                                 cand["atom_tokens"], cand["atom_mask"], cand["global_vec"],
                                 alpha=float(model.scorer.alpha), gamma=float(model.scorer.gamma))["score"].float()
                for gi in range(vm.shape[0])])
        else:
            pooled = torch.einsum("gv,gvm->gm", w_h2, sc[vi])
        fp_mol = (fused["fp_logits_mol"].float() if fused is not None and "fp_logits_mol" in fused
                  else torch.einsum("gv,gvb->gb", w_fp, enc["fp_logits"].float()[vi]))
        fp_p.append(torch.sigmoid(fp_mol).cpu().numpy())
        fp_t.append(b["fp_targets"].cpu().numpy())
        pos, hn, hv = b["pos_cand_idx"], b["hn_cand_idx"], b["hn_valid"]
        for gi in range(pos.shape[0]):
            negs = hn[gi][hv[gi]]
            if negs.numel() == 0:
                continue
            for key, mat in (("pooled", pooled[gi]), ("uniform", uni[gi])):
                rr[key].append(1.0 / (1 + int((mat[negs] >= mat[pos[gi]]).sum())))
            for v in vi[gi][vm[gi]].tolist():
                rr["view"].append(1.0 / (1 + int((sc[v][negs] >= sc[v][pos[gi]]).sum())))
    if was:
        model.train()
    fpm = tanimoto_metrics_np(np.concatenate(fp_p), np.concatenate(fp_t))
    return {"val_sf_mrr_pooled": round(float(np.mean(rr["pooled"])), 5) if rr["pooled"] else 0.0,
            "val_sf_mrr_uniform": round(float(np.mean(rr["uniform"])), 5) if rr["uniform"] else 0.0,
            "val_sf_mrr_view": round(float(np.mean(rr["view"])), 5) if rr["view"] else 0.0,
            "val_n_mols": len(rr["pooled"]),
            "val_fp_softT_pooled": round(float(fpm.get("soft_tanimoto_mean", 0.0)), 5)}


# --------------------------------------------------------------------------------------------- checkpoints
def save_resume_state(path: Path, **state: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def save_all(out_dir: Path, *, model, ema, optimizer, scheduler, sampler, bank, cls_bank, init_snapshot, global_step,
             timing_log, billed_s, warm_info, meta, args) -> None:
    sd_cpu = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}  # noqa: E731
    save_resume_state(
        out_dir / "resume_state.pt", global_step=int(global_step), model_state_dict=sd_cpu(model),
        ema_state_dict=sd_cpu(ema), optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
        rng_state=rng_state(), sampler_state=sampler.state_dict(), bank_state=bank.state_dict(),
        cls_bank_state=cls_bank.state_dict(), init_snapshot=init_snapshot, timing_log=list(timing_log),
        billed_seconds=float(billed_s), warm_start=warm_info, config=model.cfg.to_dict(), args=vars(args),
    )
    model.save(out_dir / "last.pt", metadata=meta)
    ema.save(out_dir / "last_ema.pt", metadata={**meta, "ema_decay": float(args.ema_decay)})
    rec = model.build_health_record(init_snapshot, extra=meta)
    rec["model_health_failures"] = check_record(rec)
    _save_json_atomic(out_dir / "last.record.json", rec)
    ema_rec = ema.build_health_record(init_snapshot, extra={**meta, "weights": "ema"})
    ema_rec["model_health_failures"] = check_record(ema_rec)
    _save_json_atomic(out_dir / "last_ema.record.json", ema_rec)


def _sha256_or_none(path: Path | str | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- main loop
def train_multiview(args: argparse.Namespace) -> dict[str, Any]:
    t_proc = time.monotonic()
    seed_everything(int(args.seed))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_amp = device.type == "cuda" and not args.no_amp and torch.cuda.is_bf16_supported()
    if args.probe:
        args.k_initial = args.k_final = 8
        args.ckpt_every = 0
    if args.k_ramp_step < 1 or args.k_ramp_step > args.total_steps:
        args.k_ramp_step = args.total_steps

    if args.rxn_pair_bias:
        args.cross_view_fusion = True  # the chemistry bias lives inside the cross-view fusion
    if args.cross_view_fusion and args.joint_maxsim_only:
        raise ValueError("--cross-view-fusion and --joint-maxsim-only are exclusive")
    v_choices, v_probs = parse_v_schedule(args.v_choices, args.v_probs)
    model, warm_info = build_model_from_warm_start(
        Path(args.warm_start_ckpt), sy=not args.no_sy_conditioning, pooler=not args.no_view_pooler,
        grad_ckpt=bool(args.grad_checkpointing), cross_view_fusion=bool(args.cross_view_fusion),
        cross_view_n_layers=int(args.cross_view_n_layers),
        joint_maxsim=bool(args.cross_view_fusion or args.joint_maxsim_only), fused_fp_head=bool(args.cross_view_fusion),
        rxn_pair_bias=bool(args.rxn_pair_bias), rxn_pair_hidden=int(args.rxn_pair_hidden))
    _log(f"[startup] warm start {args.warm_start_ckpt}: loaded={warm_info['n_loaded']} new={warm_info['n_new']}")
    init_snapshot = model.snapshot_init_weights()  # AFTER the warm start
    model.to(device)
    ema = copy.deepcopy(model).to(device)
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(param_groups(model, args, warm_info), weight_decay=float(args.weight_decay))
    sched_fn = lambda s: lr_multiplier(s, warmup=args.warmup_steps, total=args.total_steps, min_mult=args.lr_min_mult)  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=sched_fn)

    mix = build_mix_config(args)
    pack = load_multiview_pack(
        args.pack_dir, t25_dir=args.t25_pack_dir, exclusion_file=args.exclusion_file, mix=mix, tok_cfg=model.tokenizer_cfg,
        simulable_mask_path=args.simulable_mask, banned_ik14_file=args.banned_ik14_file, g=int(args.g),
        batches_per_epoch=int(args.batches_per_epoch), k_initial=int(args.k_initial), k_final=int(args.k_final),
        k_ramp_micro_batch=int(args.k_ramp_step) * int(args.grad_accum), seed=int(args.seed), val_size=int(args.val_size),
        expected_n_excluded=args.expected_n_excluded, force_v=4 if args.probe else None,
        probe_top_n=int(args.probe_top_n) if args.probe else 0, v_choices=v_choices, v_probs=v_probs,
    )
    sampler = pack.sampler
    _log(f"[startup] multi-view pack ready: {pack.stats}")
    data_check = {"mode": "probe" if args.probe else "lite", "real_only": bool(args.real_only),
                  "t25": args.t25_pack_dir is not None, "g": int(args.g), "probe_pool": sampler.probe_stats,
                  "config": data_check_config(args),
                  "bucket_sizes": {SOURCE_NAMES[i]: int(sampler.buckets[i].size) for i in range(4)},
                  "fractions": {SOURCE_NAMES[i]: round(float(sampler.fracs[i]), 6) for i in range(4)},
                  "dataset_stats": pack.stats,
                  "inputs_sha256": {"simulable_mask": _sha256_or_none(args.simulable_mask),
                                    "banned_ik14_file": _sha256_or_none(args.banned_ik14_file)},
                  "casmi_files_read": 0}
    _log(f"[data-check] {json.dumps({k: data_check[k] for k in ('mode', 'bucket_sizes', 'fractions', 'probe_pool')})}")
    if args.check_data_only:
        # one plan + one materialized micro-batch per configuration, so the record proves the real packs load end to end
        bt = MultiViewBatchDataset(sampler, total_micro_batches=1, **pack.dataset_kwargs)[0]
        data_check["first_batch"] = {"n_groups": int(bt["mol_indices"].numel()), "n_views": int(bt["view_mask"].sum()),
                                     "max_views": int(bt["n_views"].max()), "n_candidates": int(bt["cand_mol_indices"].numel())}
        # the validation path (groups, batches, one `evaluate_val` call) runs here too, so it never first runs on a VM
        vb = build_val_batches(args, pack)
        data_check["validation"] = {"val_size": int(args.val_size), "n_val_mols": int(len(pack.val_mols)),
                                    "n_val_batches": len(vb), "n_val_groups": int(sum(int(b["mol_indices"].numel()) for b in vb)),
                                    "evaluate_val_first_batch": evaluate_val(model, vb[:1], device) if vb else {}}
        _save_json_atomic(out_dir / "data_check.json", data_check)
        return {"status": "data_check_only", "global_step": 0, **data_check}
    _save_json_atomic(out_dir / "data_check.json", data_check)  # also written by every training run (downloaded)
    bank, cls_bank = MolIdMemoryBank(int(args.memory_bank_size)), ClsMemoryBank(int(args.cls_bank_size))

    global_step, timing_log, billed_prior_s = 0, [], 0.0
    if args.resume is not None:
        if not Path(args.resume).is_file():
            raise FileNotFoundError(f"--resume {args.resume} does not exist (refusing to restart from step 0)")
        rs = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model_state_dict"], strict=True)
        ema.load_state_dict(rs["ema_state_dict"], strict=True)
        optimizer.load_state_dict(rs["optimizer_state_dict"])
        scheduler.load_state_dict(rs["scheduler_state_dict"])
        sampler.load_state_dict(rs["sampler_state"])
        bank.load_state_dict(rs["bank_state"])
        cls_bank.load_state_dict(rs["cls_bank_state"])
        init_snapshot = rs["init_snapshot"]
        global_step = int(rs["global_step"])
        timing_log = list(rs.get("timing_log", []))
        billed_prior_s = float(rs.get("billed_seconds", 0.0))  # setup is added per segment inside cu_guard_check
        set_rng_state(rs["rng_state"])
        _log(f"Resuming from {args.resume}: global_step={global_step} sampler={sampler.state_dict()}")
    if sampler.global_index() != global_step * int(args.grad_accum):
        raise RuntimeError(f"sampler cursor {sampler.global_index()} != global_step*grad_accum {global_step * args.grad_accum}")

    val_batches = build_val_batches(args, pack)
    ds_kw = pack.dataset_kwargs

    total_micro = int(args.total_steps) * int(args.grad_accum)
    dataset = MultiViewBatchDataset(sampler, total_micro_batches=total_micro, **ds_kw)
    loader = DataLoader(dataset, batch_size=None, sampler=CursorSampler(sampler.global_index(), total_micro),
                        num_workers=int(args.num_workers), collate_fn=identity_collate, pin_memory=(device.type == "cuda"),
                        persistent_workers=False, generator=torch.Generator().manual_seed(int(args.seed)))
    weights = MultiViewLossWeights.joint() if model.cfg.uses_joint_views else MultiViewLossWeights()
    experiment = ("w15_ma1a_joint_rxn" if model.cfg.use_rxn_pair_bias else "w15_ma1a_joint" if model.cfg.uses_joint_views
                  else "w15_ma1a_lite")
    meta_base = {"experiment": experiment, "warm_start": {k: v for k, v in warm_info.items() if k != "new_keys"},
                 "warm_start_new_keys": warm_info["new_keys"], "dataset_stats": pack.stats, "loss_weights": weights.to_dict(),
                 "lr_groups": {g["name"]: g["base_lr"] for g in optimizer.param_groups}, "grad_accum": int(args.grad_accum),
                 "g": int(args.g), "k_schedule": [int(args.k_initial), int(args.k_final), int(args.k_ramp_step)],
                 "memory_bank_size": int(args.memory_bank_size), "probe": bool(args.probe), "casmi_files_read": 0,
                 "v_choices": list(v_choices), "v_probs": list(v_probs), "source_fractions": pack.stats["source_fractions"]}
    startup_s = time.monotonic() - t_proc
    t_loop = time.monotonic()
    timing_log.append(f"step {global_step}/{args.total_steps} elapsed=0.000s")
    seg_first_line = len(timing_log) - 1
    seg_start_step = global_step
    first_checked = k8_checked = False
    sums: dict[str, float] = {}
    n_micro = 0
    cu_checks: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    status = "completed"
    peak_vram = 0.0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    def _meta(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        return {**meta_base, "global_step": global_step, "total_steps": int(args.total_steps),
                "completed": bool(global_step >= int(args.total_steps)), "status": status, "sampler_state": sampler.state_dict(),
                "cu_checks": cu_checks, "history_tail": history[-5:], **(extra or {})}

    def _save() -> None:
        save_all(out_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler, sampler=sampler, bank=bank,
                 cls_bank=cls_bank, init_snapshot=init_snapshot, global_step=global_step, timing_log=timing_log,
                 billed_s=billed_prior_s + startup_s + (time.monotonic() - t_loop), warm_info=warm_info, meta=_meta(),
                 args=args)

    for raw in loader:
        b = move_batch(raw, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = multiview_loss(model, b, bank=bank, cls_bank=cls_bank, weights=weights, fp_pos_weight=float(args.fp_pos_weight))
        (out["loss"] / float(args.grad_accum)).backward()
        bank.push(out["pos_atoms"], out["pos_mask"], out["pos_glob"], b["mol_indices"])
        cls_bank.push(out["cls_views"], out["view_mol_ids"])
        for k in ("loss", "l_mol_h2_sf", "l_view_h2_sf", "l_mol_fp_bce", "l_view_fp_bce", "l_mol_global_infonce", "l_cross_view_align"):
            sums[k] = sums.get(k, 0.0) + float(out[k].detach().item())
        n_micro += 1
        sampler.advance(1)
        if n_micro % int(args.grad_accum) != 0:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.clip_norm))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        update_ema(ema, model, float(args.ema_decay))
        global_step += 1
        el = time.monotonic() - t_loop
        timing_log.append(f"step {global_step}/{args.total_steps} elapsed={el:.3f}s")
        if device.type == "cuda":
            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 1e9)
        if args.log_every > 0 and global_step % int(args.log_every) == 0:
            avg = {k: v / n_micro for k, v in sums.items()}
            history.append({"step": global_step, **{k: round(v, 5) for k, v in avg.items()}, "elapsed_s": round(el, 2)})
            _log(f"step {global_step}/{args.total_steps} loss={avg['loss']:.4f} sf={avg['l_mol_h2_sf']:.4f} "
                 f"fp={avg['l_mol_fp_bce']:.4f} align={avg['l_cross_view_align']:.4f} "
                 f"lr={optimizer.param_groups[0]['lr']:.3g} K={sampler.k_for(sampler.global_index())} "
                 f"elapsed={el:.1f}s peak_vram_gb={peak_vram:.2f}")
            sums, n_micro = {}, 0
        seg_lines = timing_log[seg_first_line:]
        seg_steps = global_step - seg_start_step
        wall_s = float(args.max_wall_seconds) if args.max_wall_seconds > 0 else None
        common = dict(timing_lines=seg_lines, total_steps=args.total_steps, k_ramp_step=args.k_ramp_step, startup_s=startup_s,
                      prior_billed_s=billed_prior_s, cu_hard_cap=args.cu_hard_cap, gpu=args.gpu_name,
                      k8_cost_ratio=args.k8_cost_ratio, setup_s=args.segment_setup_seconds, segment_s=args.segment_seconds,
                      segment_wall_s=wall_s)
        # Each segment owes two checks: a first check once `cu_check_step` steps are timed in it, and a K=8 check once
        # `cu_ramp_check_offset` K=8 steps are timed in it. A check counts as done ONLY when it returned a projection;
        # one that is due but lacks timing lines is retried at the next step. A first check that lands in the K=8
        # phase is timed on this segment's K=8 lines only and also discharges the K=8 check (coincident checks).
        check = None
        in_k8 = global_step > int(args.k_ramp_step)
        k8_timed = global_step - max(int(args.k_ramp_step), seg_start_step) if in_k8 else 0
        first_due = not first_checked and seg_steps >= int(args.cu_check_step)
        k8_due = (not k8_checked and in_k8 and k8_timed >= int(args.cu_ramp_check_offset)
                  and global_step < int(args.total_steps))
        if first_due or k8_due:
            phase = "k8" if in_k8 else "k4"
            need = min(100, max(1, k8_timed if phase == "k8" else seg_steps))
            if k8_due and not first_due:
                need = int(args.cu_ramp_check_offset)
            check = cu_guard_check(step=global_step, phase=phase, elapsed_train_s=el, min_delta_steps=need, **common)
            if check["projection"] is None:
                check = None  # not enough timed steps yet: retry next step, never mark done
            else:
                first_checked = first_checked or first_due
                k8_checked = k8_checked or phase == "k8"
        if check is not None:
            check["rel_l2_raw"] = movement(model, init_snapshot)
            check["rel_l2_ema"] = movement(ema, init_snapshot)
        if check is not None:
            cu_checks.append(check)
            _log(f"[cu-guard] step {global_step}: {json.dumps({k: v for k, v in check.items() if k != 'projection'})}")
            if check["abort"]:
                status = "cu_abort"
                _save()
                _save_json_atomic(out_dir / "cu_abort.json", check)
                break
        if args.ckpt_every > 0 and global_step % int(args.ckpt_every) == 0:
            _save()
        if args.val_every > 0 and global_step % int(args.val_every) == 0 and val_batches:
            vm = evaluate_val(ema, val_batches, device)
            history.append({"step": global_step, **vm})
            _log(f"[val] step {global_step}/{args.total_steps} (EMA): {vm}")
        if args.max_wall_seconds > 0 and (time.monotonic() - t_proc) >= float(args.max_wall_seconds):
            status = "wall_stop_incomplete" if global_step < int(args.total_steps) else "completed"
            break
        if int(args.stop_after_step) > 0 and global_step >= int(args.stop_after_step):
            status = "segment_stop_incomplete" if global_step < int(args.total_steps) else "completed"
            break

    if status == "completed" and global_step < int(args.total_steps):
        status = "loader_exhausted_incomplete"
    val_final = evaluate_val(ema, val_batches, device) if (val_batches and not args.probe) else {}
    if status != "cu_abort" and not args.probe:
        _save()
    summary = {"out_dir": str(out_dir), "status": status, "global_step": global_step, "total_steps": int(args.total_steps),
               "completed": bool(global_step >= int(args.total_steps)), "cu_checks": cu_checks,
               "startup_s": round(startup_s, 2), "train_wall_s": round(time.monotonic() - t_loop, 2),
               "peak_vram_gb": round(peak_vram, 3), "val_final_ema": val_final, "history": history,
               "dataset_stats": pack.stats, "casmi_files_read": 0}
    if args.probe:
        sps = [c for c in cu_checks if c.get("sec_per_step")]
        el = time.monotonic() - t_loop
        summary["probe"] = {"steps": global_step, "sec_per_step_k8": round(el / max(1, global_step), 4),
                            "peak_vram_gb": round(peak_vram, 3), "vram_limit_gb": float(args.vram_limit_gb),
                            "vram_ok": bool(peak_vram < float(args.vram_limit_gb)), "cu_checks": sps,
                            "status": status, "ema_decay": float(args.ema_decay), "total_steps": int(args.total_steps),
                            "completed": bool(status == "completed" and global_step >= int(args.total_steps)),
                            # movement from the warm start after the probe's steps, both weight sets (manager policy)
                            "rel_l2_raw": movement(model, init_snapshot),
                            "rel_l2_ema": movement(ema, init_snapshot),
                            "probe_pool": sampler.probe_stats}
        _save_json_atomic(out_dir / "probe_report.json", summary["probe"])
    _save_json_atomic(out_dir / "train_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    summary = train_multiview(args)
    if summary["status"] == "data_check_only":
        return 0
    if summary["status"] == "cu_abort":
        return EXIT_CU_ABORT
    if args.probe:  # success needs the full probe (every step timed) AND peak VRAM under the limit
        if not summary["probe"]["completed"]:
            return EXIT_INCOMPLETE
        return 0 if summary["probe"]["vram_ok"] else EXIT_PROBE_VRAM
    return 0 if summary["completed"] and summary["status"] == "completed" else EXIT_INCOMPLETE


if __name__ == "__main__":
    sys.exit(main())
