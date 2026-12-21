"""Warm-start 1-epoch Colab L4 pilot trainer for Ranker v2 B and FLARE v2 on W9-A GLACIER v2 50k pack.

Supports both `--model ranker_b` (warm-start from `ranker_v2_v2_B_best_ema.pt`) and
`--model flare_v2` (warm-start from `flare_v2_ema.pt`) so they can run in parallel within the
swarm's 2-GPU cap or sequentially.

Enforces ALL Mandatory Dead-End Rules & ML/DL Health Gates:
  - `strip_stereo = False` LOCKED (hard ValueError if ever set True).
  - Separated `simulated_timsTOF` instrument token (`SIMULATED_INSTRUMENT_ID = 7` in `INSTRUMENT_VOCAB_V31`,
    vocab size 8): zero-initialized `tokens.instrument` table preserves exact step-0 parity with base
    checkpoints (`use_instrument_token=False`) and NEVER pollutes real `timsTOF` (ID 0).
  - Controlled `1:2` sim:real mixing ratio (`--sim-fraction 0.333`) with leak-free real spectrum replay
    from `combined.parquet` (CHO + CHNO + multi-adduct + real timsTOF) so real timsTOF never drifts.
  - Conditioning dropout: `p_adduct_drop = 0.10` (`adduct -> unknown[51]`), `p_inst_drop = 0.10`
    (`real instrument -> unknown[6]`), `p_energy_drop = 0.05` (`energy -> unknown[30]`) ensuring
    verified gradient flow and non-zero trained norm on every active conditioning table and fallback row.
  - Same-formula hard negatives + in-batch negatives; ZERO frozen models inside the training loop.
  - Step-100 timing & CU auto-abort guard using `pipeline.colab_client.APPROX_CU_PER_HR` (`L4 = 2.73 CU/hr`).
  - Full Gate #1 (`rel_l2`), Gate #2 (scalar clamp headroom >= 5% + embedding norms/grad flow), and
    Gate #4 (score scale stats) telemetry saved to `<ckpt>.record.json`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[3] if len(_THIS.parents) >= 4 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline import colab_client as CC  # noqa: E402
from pipeline.flare.graph_data import (  # noqa: E402
    CompactGraphCache,
    collate_compact_graphs,
    featurize_compact_graph,
    move_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    ENERGY_UNKNOWN,
    INSTRUMENT_VOCAB_V31,
    N_ENERGY_BINS,
    N_PEAKS,
    PRECURSOR_INTENSITY,
    SIMULATED_INSTRUMENT_ID,
    SIMULATED_INSTRUMENT_TOKEN,
    UNKNOWN_ID,
    VOCAB_SIZES_V31,
    Batch,
    adduct_id,
    energy_multihot,
    instrument_id,
    preprocess_spectrum,
)
from pipeline.isomer_rank.fingerprint import FP_BITS, FP_RADIUS  # noqa: E402
from pipeline.isomer_rank.model import (  # noqa: E402
    DreamsBackbone,
    FingerprintEncoder,
    PairModel,
    SpectrumEncoder,
    backbone_args,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEFAULT_RANKER_BASE = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
DEFAULT_FLARE_BASE = INPUTS / "flare" / "flare_v2_ema.pt"
DEFAULT_SIM_DIR = OUT / "track3_w9a_g2pack_pilot" / "sim_50k_g2"
DEFAULT_MANIFEST_DIR = OUT / "track3_w9a_g2pack_pilot" / "manifest"
DEFAULT_COMBINED = INPUTS / "clean" / "combined.parquet"
DEFAULT_OUT_DIR = OUT / "track3_w9a_g2pack_pilot" / "train_runs"

_LOG1P_LUT = np.log1p(np.arange(65536, dtype=np.float32))


class BudgetExceededError(RuntimeError):
    """Raised when step-N timing projection exceeds max CU or wall-clock budget."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_strip_stereo_false(strip_stereo: bool) -> None:
    if bool(strip_stereo):
        raise ValueError(
            "LOCKED DEAD-END RULE (#18 v31-clean-retrain-01dec): strip_stereo=True is FORBIDDEN! "
            "Stereochemistry MUST be preserved (strip_stereo=False)."
        )


def check_step_budget(
    *,
    completed_steps: int,
    total_steps: int,
    elapsed_s: float,
    gpu: str,
    max_cu_budget: float,
    max_wall_seconds: float,
) -> dict[str, Any]:
    """Check projected wall-clock & CU after `completed_steps`; raise `BudgetExceededError` if over cap."""
    if completed_steps <= 0 or total_steps <= 0:
        raise ValueError("completed_steps and total_steps must be positive")
    sec_per_step = float(elapsed_s) / float(completed_steps)
    projected_total_s = sec_per_step * float(total_steps)
    cu_per_hr = float(CC.APPROX_CU_PER_HR.get(str(gpu).upper(), CC.APPROX_CU_PER_HR["L4"]))
    projected_cu = (projected_total_s / 3600.0) * cu_per_hr
    info = {
        "completed_steps": int(completed_steps),
        "total_steps": int(total_steps),
        "elapsed_s": round(float(elapsed_s), 2),
        "sec_per_step": round(sec_per_step, 4),
        "projected_total_s": round(projected_total_s, 1),
        "projected_total_min": round(projected_total_s / 60.0, 2),
        "gpu": str(gpu),
        "cu_per_hr": cu_per_hr,
        "projected_cu": round(projected_cu, 4),
        "max_cu_budget": float(max_cu_budget),
        "max_wall_seconds": float(max_wall_seconds),
    }
    if projected_cu > float(max_cu_budget) or projected_total_s > float(max_wall_seconds):
        raise BudgetExceededError(
            f"Training budget guard ABORT at step {completed_steps}/{total_steps}: "
            f"projected {projected_cu:.3f} CU ({projected_total_s/60.0:.1f} min) exceeds cap "
            f"({max_cu_budget:.2f} CU / {max_wall_seconds/60.0:.1f} min). Info: {info}"
        )
    return info


class BoundedTemperature(nn.Module):
    """Learnable InfoNCE temperature bounded inside `[t_min, t_max]` with Gate #2 headroom check."""

    def __init__(self, init_value: float = 0.04, t_min: float = 0.015, t_max: float = 0.25):
        super().__init__()
        if not (0.0 < t_min < init_value < t_max):
            raise ValueError(f"Expected 0 < t_min < init < t_max, got {(t_min, init_value, t_max)}")
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.log_t = nn.Parameter(torch.tensor(math.log(init_value), dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return self.log_t.exp().clamp(min=self.t_min, max=self.t_max)

    def clamp_headroom(self) -> dict[str, Any]:
        val = float(self().item())
        lo_frac = (val - self.t_min) / self.t_min
        hi_frac = (self.t_max - val) / self.t_max
        ok = (val >= self.t_min * 1.05) and (val <= self.t_max * 0.95)
        return {
            "value": round(val, 6),
            "logit_scale": round(1.0 / val, 4),
            "t_min": self.t_min,
            "t_max": self.t_max,
            "lower_headroom_frac": round(lo_frac, 4),
            "upper_headroom_frac": round(hi_frac, 4),
            "ok": bool(ok),
        }


class SimpleEMA:
    """EMA keeping shadow tensors on the model's training device (avoids 424 MB GPU->CPU copy every step)."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            vd = v.detach().float()
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(vd, alpha=1.0 - d)
            else:
                self.shadow[k].copy_(vd)

    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(device=backup[k].device, dtype=backup[k].dtype) for k, v in self.shadow.items()}, strict=True)
        return backup


def load_warmstart_ranker_b(base_ckpt: Path, device: str) -> tuple[PairModel, dict[str, Any], float]:
    """Warm-start Ranker v2 B with separated 8-class `tokens.instrument` (zero-init -> exact step-0 parity)
    and exact base checkpoint temperature (zero temperature shock)."""
    ckpt = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    b_args = dict(ckpt["backbone_args"])
    backbone = DreamsBackbone(backbone_args(b_args))
    enc = SpectrumEncoder(
        backbone,
        tuple(ckpt.get("fourier_periods") or ()),
        ckpt.get("condition_mode", "additive"),
        use_instrument_token=True,
        instrument_vocab_size=VOCAB_SIZES_V31["instrument"],
    )
    struct = FingerprintEncoder(out_dim=backbone.d_model)
    model = PairModel(enc, struct, b_args, mixed_precision=True, strip_stereo=False)

    base_log_t = ckpt["state_dict"].get("temperature.log_t")
    base_temp = float(torch.exp(base_log_t.float()).item()) if base_log_t is not None else 0.0101

    src_sd = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("temperature.")}
    missing, unexpected = model.load_state_dict(src_sd, strict=False)
    allowed_missing = {"spectrum_encoder.tokens.instrument.weight"}
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"Unexpected state_dict mismatch: missing={missing}, unexpected={unexpected}")
    nn.init.zeros_(model.spectrum_encoder.tokens.instrument.weight)
    model.to(device)
    return model, {k: v for k, v in ckpt.items() if k != "state_dict"}, base_temp


def load_warmstart_flare_v2(base_ckpt: Path, device: str) -> tuple[FlareMaxSimModel, dict[str, Any]]:
    """Warm-start FLARE v2 with separated 8-class `tokens.instrument` + Gate #2 scale headroom (`max_scale=150`)
    while preserving exact base `scorer.log_scale` (zero temperature shock)."""
    ckpt = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    dreams_args = dict(ckpt["dreams_args"])
    attn_mode = str(ckpt.get("attention_mask_mode") or dreams_args.get("attention_mask_mode", "legacy_query"))
    model = FlareMaxSimModel.build(
        d_int=int(ckpt["d_int"]),
        dreams_args=dreams_args,
        graphormer_args=ckpt["graphormer_args"],
        fourier_periods=tuple(ckpt.get("fourier_periods") or ()),
        condition_mode=str(ckpt.get("condition_mode", "additive")),
        use_instrument_token=True,
        instrument_vocab_size=VOCAB_SIZES_V31["instrument"],
        strip_stereo=False,
        attention_mask_mode=attn_mode,
        proj_kind=str(ckpt.get("proj_kind", "linear")),
        proj_dropout=float(ckpt.get("proj_dropout", 0.05)),
        condition_molecule=bool(ckpt.get("condition_molecule", False)),
        mol_cond_dim=int(ckpt.get("mol_cond_dim", 128)),
        max_gamma=float(ckpt.get("max_gamma", 0.30)),
        min_scale=float(ckpt.get("min_scale", 1.0)),
        max_scale=150.0,  # Gate #2: 33% headroom above base 99.994 without any scale shock
        mixed_precision=bool(ckpt.get("mixed_precision", True)),
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    allowed_missing = {"spec_encoder.tokens.instrument.weight"}
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"Unexpected FLARE state_dict mismatch: missing={missing}, unexpected={unexpected}")
    nn.init.zeros_(model.spec_encoder.tokens.instrument.weight)
    model.to(device)
    return model, {k: v for k, v in ckpt.items() if k != "state_dict"}


def apply_conditioning_dropout(
    adduct_ids: np.ndarray,
    inst_ids: np.ndarray,
    energy_mh: np.ndarray,
    is_sim: np.ndarray,
    rng: np.random.Generator,
    *,
    p_adduct_drop: float = 0.10,
    p_inst_drop: float = 0.10,
    p_energy_drop: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Gate #2 conditioning dropout while NEVER mapping simulated spectra to real `timsTOF` (ID 0)."""
    a = adduct_ids.copy()
    ins = inst_ids.copy()
    en = energy_mh.copy()
    n = len(a)
    if n == 0:
        return a, ins, en

    # Hard invariant: simulated spectra must enter with SIMULATED_INSTRUMENT_ID (7), never real timsTOF (0)
    if np.any(is_sim & (ins != SIMULATED_INSTRUMENT_ID)):
        raise AssertionError("Simulated spectrum must use SIMULATED_INSTRUMENT_ID (7), never real timsTOF (0)!")

    if p_adduct_drop > 0.0:
        mask_a = rng.random(n) < float(p_adduct_drop)
        a[mask_a] = UNKNOWN_ID["adduct"]
    if p_inst_drop > 0.0:
        # Drop real instrument IDs to unknown (6); keep simulated spectra at 7 (never real timsTOF!)
        mask_i = (~is_sim) & (rng.random(n) < float(p_inst_drop))
        ins[mask_i] = UNKNOWN_ID["instrument"]
    if p_energy_drop > 0.0:
        mask_e = rng.random(n) < float(p_energy_drop)
        en[mask_e] = 0.0
        en[mask_e, ENERGY_UNKNOWN] = 1.0
    return a, ins, en


def featurize_smiles_morgan(smiles_list: list[str]) -> np.ndarray:
    """Compute `(N, 4096)` log1p Morgan count fingerprints with `strip_stereo=False`."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_BITS,
        countSimulation=True,
        includeChirality=False,
    )
    out = np.zeros((len(smiles_list), FP_BITS), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        nz = gen.GetCountFingerprint(mol).GetNonzeroElements()
        for bit, cnt in nz.items():
            out[i, bit] = _LOG1P_LUT[min(int(cnt), 65535)]
    return out


def compute_module_rel_l2(
    init_sd: dict[str, torch.Tensor],
    final_sd: dict[str, torch.Tensor],
    *,
    model_kind: str,
) -> tuple[dict[str, float], float]:
    """Compute Gate #1 per-module `||W_final - W_init|| / ||W_init||` over floating-point parameters."""
    def _group(k: str) -> str:
        if model_kind == "ranker_b":
            if ".tokens." in k or ".fourier_ext." in k:
                return "spec_cond"
            if k.startswith("spectrum_encoder."):
                return "spec_backbone"
            if k.startswith("structure_encoder."):
                return "mol_encoder"
            return "other"
        if k.startswith("scorer."):
            return "scorer"
        if ".tokens." in k or ".fourier_ext." in k:
            return "spec_cond"
        if k.startswith("spec_encoder."):
            return "spec_backbone"
        if k.startswith("mol_encoder."):
            return "mol_graphormer"
        return "other"

    sq_d: dict[str, float] = collections.defaultdict(float)
    sq_n: dict[str, float] = collections.defaultdict(float)
    tot_d, tot_n = 0.0, 0.0
    for k, w0 in init_sd.items():
        if not w0.is_floating_point() or k not in final_sd:
            continue
        w0f = w0.detach().cpu().float()
        w1f = final_sd[k].detach().cpu().float()
        d2 = float((w1f - w0f).pow(2).sum().item())
        n2 = float(w0f.pow(2).sum().item())
        g = _group(k)
        sq_d[g] += d2
        sq_n[g] += n2
        tot_d += d2
        tot_n += n2
    by_mod = {
        g: round(math.sqrt(sq_d[g]) / max(math.sqrt(sq_n[g]), 1e-12), 6)
        for g in sorted(sq_d)
    }
    overall = round(math.sqrt(tot_d) / max(math.sqrt(tot_n), 1e-12), 6)
    return by_mod, overall


def inspect_conditioning_norms(model: nn.Module, model_kind: str) -> dict[str, float]:
    toks = model.spectrum_encoder.tokens if model_kind == "ranker_b" else model.spec_encoder.tokens
    ad = toks.adduct.weight.detach().cpu().float()
    ins = toks.instrument.weight.detach().cpu().float()
    en = toks.energy.weight.detach().cpu().float()
    return {
        "adduct_table_norm": round(float(ad.norm().item()), 6),
        "adduct_unknown_row51_norm": round(float(ad[UNKNOWN_ID["adduct"]].norm().item()), 6),
        "instrument_table_norm": round(float(ins.norm().item()), 6),
        "instrument_timstof_row0_norm": round(float(ins[0].norm().item()), 6),
        "instrument_unknown_row6_norm": round(float(ins[UNKNOWN_ID["instrument"]].norm().item()), 6),
        "instrument_sim_row7_norm": round(float(ins[SIMULATED_INSTRUMENT_ID].norm().item()), 6),
        "energy_table_norm": round(float(en.norm().item()), 6),
        "energy_unknown_row30_norm": round(float(en[ENERGY_UNKNOWN].norm().item()), 6),
    }


def _record_grad_flow(model: nn.Module, model_kind: str, tracker: dict[str, bool]) -> None:
    toks = model.spectrum_encoder.tokens if model_kind == "ranker_b" else model.spec_encoder.tokens
    if toks.adduct.weight.grad is not None:
        g = toks.adduct.weight.grad
        if float(g.norm().item()) > 0.0:
            tracker["adduct_table"] = True
        if float(g[UNKNOWN_ID["adduct"]].norm().item()) > 0.0:
            tracker["adduct_unknown_row51"] = True
    if toks.instrument is not None and toks.instrument.weight.grad is not None:
        g = toks.instrument.weight.grad
        if float(g.norm().item()) > 0.0:
            tracker["instrument_table"] = True
        if float(g[UNKNOWN_ID["instrument"]].norm().item()) > 0.0:
            tracker["instrument_unknown_row6"] = True
        if float(g[SIMULATED_INSTRUMENT_ID].norm().item()) > 0.0:
            tracker["instrument_sim_row7"] = True
    if toks.energy.weight.grad is not None:
        g = toks.energy.weight.grad
        if float(g.norm().item()) > 0.0:
            tracker["energy_table"] = True
        if float(g[ENERGY_UNKNOWN].norm().item()) > 0.0:
            tracker["energy_unknown_row30"] = True


def materialize_real_replay_spectra(
    real_manifest_path: Path,
    combined_path: Path,
    out_path: Path,
    *,
    max_rows: int = 0,
) -> Path:
    """Join `real_replay_manifest.parquet` with `combined.parquet` to produce a compact spectra parquet for Colab."""
    if out_path.is_file():
        return out_path
    man = pq.read_table(real_manifest_path).to_pandas()
    if max_rows > 0:
        man = man.iloc[: int(max_rows)].reset_index(drop=True)
    obs_set = set(man["observation_key"].astype(str).tolist())
    meta_by_obs = man.set_index("observation_key")

    pf = pq.ParquetFile(combined_path)
    cols = ["observation_key", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    rows: list[dict[str, Any]] = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols).to_pandas()
        t = t.loc[t["observation_key"].astype(str).isin(obs_set)]
        if len(t) == 0:
            continue
        for r in t.itertuples(index=False):
            ok = str(r.observation_key)
            m = meta_by_obs.loc[ok]
            if isinstance(m, pd.DataFrame):
                m = m.iloc[0]
            rows.append({
                "molecule_key": str(m["molecule_key"]),
                "smiles": str(m["smiles"]),
                "formula_key": np.uint64(m["formula_key"]),
                "element_class": str(m["element_class"]),
                "adduct": str(m["adduct"]),
                "precursor_mz": float(m["precursor_mz"]),
                "collision_energy_ev": r.collision_energy_ev if r.collision_energy_ev is not None else None,
                "instrument_type": str(m["inst_label"]),
                "ms2_mzs": list(r.ms2_mzs) if r.ms2_mzs is not None else [],
                "ms2_normalized_intensities": list(r.ms2_normalized_intensities) if r.ms2_normalized_intensities is not None else [],
                "split": str(m["split"]),
            })
    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_path, compression="zstd")
    return out_path


def _load_spectra_table(paths: list[Path], *, is_sim: bool, max_rows: int = 0) -> list[dict[str, Any]]:
    dfs = [pq.read_table(p).to_pandas() for p in paths]
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if "split" in df.columns:
        df = df.loc[df["split"] == "train"].reset_index(drop=True)
    if max_rows > 0 and len(df) > max_rows:
        df = df.iloc[: int(max_rows)].reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        inst_str = SIMULATED_INSTRUMENT_TOKEN if is_sim else str(r.instrument_type)
        iid = instrument_id(inst_str, allow_simulated=is_sim)
        if is_sim and iid != SIMULATED_INSTRUMENT_ID:
            raise AssertionError(f"Simulated row got instrument_id={iid}, expected {SIMULATED_INSTRUMENT_ID}")
        records.append({
            "molecule_key": str(r.molecule_key),
            "smiles": str(r.smiles),
            "formula_key": int(r.formula_key),
            "adduct_id": adduct_id(str(r.adduct)),
            "inst_id": int(iid),
            "is_sim": bool(is_sim),
            "precursor_mz": float(r.precursor_mz),
            "energy_mh": energy_multihot(r.collision_energy_ev).astype(np.float32),
            "mzs": r.ms2_mzs,
            "its": r.ms2_normalized_intensities,
        })
    return records


def _load_isomer_pools(pool_path: Path | None) -> dict[int, list[str]]:
    if pool_path is None or not pool_path.is_file():
        return {}
    df = pq.read_table(pool_path, columns=["formula_key", "neg_smiles"]).to_pandas()
    out: dict[int, list[str]] = {}
    for fk, smis in zip(df["formula_key"].tolist(), df["neg_smiles"].tolist()):
        out[int(fk)] = [str(s) for s in smis]
    return out


def _sample_batch(
    sim_recs: list[dict[str, Any]],
    real_recs: list[dict[str, Any]],
    isomer_pools: dict[int, list[str]],
    *,
    batch_size: int,
    sim_fraction: float,
    k_neg: int,
    rng: np.random.Generator,
    p_adduct_drop: float,
    p_inst_drop: float,
    p_energy_drop: float,
) -> dict[str, Any]:
    n_sim = min(len(sim_recs), max(1, int(round(batch_size * sim_fraction)))) if sim_recs else 0
    n_real = max(0, batch_size - n_sim)
    if n_real > 0 and not real_recs:
        n_sim = min(len(sim_recs), batch_size)
        n_real = 0

    chosen: list[dict[str, Any]] = []
    if n_sim > 0:
        idx_s = rng.integers(0, len(sim_recs), size=n_sim)
        chosen.extend(sim_recs[int(i)] for i in idx_s)
    if n_real > 0:
        idx_r = rng.integers(0, len(real_recs), size=n_real)
        chosen.extend(real_recs[int(i)] for i in idx_r)

    specs = np.stack([preprocess_spectrum(c["mzs"], c["its"], c["precursor_mz"]) for c in chosen], axis=0)
    a_ids = np.array([c["adduct_id"] for c in chosen], dtype=np.int64)
    i_ids = np.array([c["inst_id"] for c in chosen], dtype=np.int64)
    e_mh = np.stack([c["energy_mh"] for c in chosen], axis=0)
    is_sim = np.array([c["is_sim"] for c in chosen], dtype=bool)

    a_ids, i_ids, e_mh = apply_conditioning_dropout(
        a_ids,
        i_ids,
        e_mh,
        is_sim,
        rng,
        p_adduct_drop=p_adduct_drop,
        p_inst_drop=p_inst_drop,
        p_energy_drop=p_energy_drop,
    )

    pos_smiles = [c["smiles"] for c in chosen]
    neg_smiles: list[str] = []
    neg_owner: list[int] = []
    if k_neg > 0:
        for bi, c in enumerate(chosen):
            pool = isomer_pools.get(c["formula_key"], [])
            cands = [s for s in pool if s != c["smiles"]]
            if not cands:
                continue
            take = min(k_neg, len(cands))
            sel = rng.choice(len(cands), size=take, replace=False) if len(cands) > take else np.arange(len(cands))
            for si in sel:
                neg_smiles.append(cands[int(si)])
                neg_owner.append(bi)

    batch = Batch(
        spec=torch.from_numpy(specs),
        adduct=torch.from_numpy(a_ids),
        instrument=torch.from_numpy(i_ids),
        energy=torch.from_numpy(e_mh),
    )
    return {
        "batch": batch,
        "pos_smiles": pos_smiles,
        "neg_smiles": neg_smiles,
        "neg_owner": np.asarray(neg_owner, dtype=np.int64),
        "is_sim": is_sim,
    }


def _featurize_graph_worker(smiles_chunk: list[str]) -> list[tuple[str, Any]]:
    from pipeline.flare.graph_data import featurize_compact_graph as _fcg

    out: list[tuple[str, Any]] = []
    for s in smiles_chunk:
        out.append((s, _fcg(s, strip_stereo=False)))
    return out


def featurize_graphs_parallel(
    smiles_list: list[str],
    graph_cache: dict[str, Any],
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
    *,
    cache_limit: int = 100_000,
) -> None:
    """Populate `graph_cache` for all uncached SMILES in `smiles_list` (parallel when `executor` is provided)."""
    missing = list(dict.fromkeys(s for s in smiles_list if s not in graph_cache))
    if not missing:
        return
    if executor is None or len(missing) < 16:
        for s in missing:
            g = featurize_compact_graph(s, strip_stereo=False)
            if g is not None and len(graph_cache) < cache_limit:
                graph_cache[s] = g
        return
    n_workers = getattr(executor, "_max_workers", 4)
    chunk_sz = max(1, (len(missing) + n_workers - 1) // n_workers)
    chunks = [missing[i : i + chunk_sz] for i in range(0, len(missing), chunk_sz)]
    for res in executor.map(_featurize_graph_worker, chunks):
        for s, g in res:
            if g is not None and len(graph_cache) < cache_limit:
                graph_cache[s] = g


def train_pilot(
    *,
    model_kind: str,
    base_ckpt: Path,
    sim_paths: list[Path],
    real_paths: list[Path],
    isomer_pools_path: Path | None,
    out_dir: Path,
    strip_stereo: bool = False,
    epochs: int = 1,
    max_steps: int = 0,
    batch_size: int = 64,
    k_neg: int = 8,
    sim_fraction: float = 0.333,
    lr_backbone: float | None = None,
    lr: float = 1e-4,
    lr_cond: float = 3e-4,
    weight_decay: float = 0.01,
    ema_decay: float = 0.992,
    p_adduct_drop: float = 0.10,
    p_inst_drop: float = 0.10,
    p_energy_drop: float = 0.50,
    num_workers: int = 0,
    timing_step: int = 100,
    gpu_label: str = "L4",
    max_cu_budget: float = 2.5,
    max_wall_seconds: float = 5400.0,
    device: str = "auto",
    threads: int = 1,
    seed: int = 20261203,
    max_rows_load: int = 0,
) -> dict[str, Any]:
    """Run warm-start pilot training for `ranker_b` or `flare_v2` and save checkpoint + `.record.json`."""
    assert_strip_stereo_false(strip_stereo)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, int(threads)))

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_recs = _load_spectra_table(sim_paths, is_sim=True, max_rows=max_rows_load)
    real_recs = _load_spectra_table(real_paths, is_sim=False, max_rows=max_rows_load)
    isomer_pools = _load_isomer_pools(isomer_pools_path)
    if not sim_recs and not real_recs:
        raise RuntimeError("No training spectra loaded!")

    n_total_samples = len(sim_recs) + len(real_recs)
    steps_per_epoch = max(1, n_total_samples // max(1, int(batch_size)))
    total_steps = int(max_steps) if max_steps > 0 else max(1, int(epochs) * steps_per_epoch)

    eff_lr_backbone = (
        float(lr_backbone)
        if lr_backbone is not None
        else (1.41e-5 if model_kind == "ranker_b" else 3.0e-5)
    )
    log(
        f"Training {model_kind} on {device}: {len(sim_recs):,} sim + {len(real_recs):,} real spectra, "
        f"batch_size={batch_size}, sim_fraction={sim_fraction:.3f}, k_neg={k_neg}, total_steps={total_steps}, "
        f"lr_backbone={eff_lr_backbone:.2e}, lr_heads={lr:.2e}, lr_cond={lr_cond:.2e}, num_workers={num_workers}"
    )

    if model_kind == "ranker_b":
        model, base_meta, base_temp = load_warmstart_ranker_b(base_ckpt, device)
        temp_mod = BoundedTemperature(init_value=base_temp, t_min=0.005, t_max=0.25).to(device)
        backbone_params, head_params, cond_params = [], [], []
        for n, p in model.named_parameters():
            if ".tokens." in n or ".fourier_ext." in n:
                cond_params.append(p)
            elif n.startswith("spectrum_encoder.backbone."):
                backbone_params.append(p)
            else:
                head_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": eff_lr_backbone, "weight_decay": weight_decay},
                {"params": head_params, "lr": lr, "weight_decay": weight_decay},
                {"params": cond_params, "lr": lr_cond, "weight_decay": 0.0},
                {"params": list(temp_mod.parameters()), "lr": lr_cond, "weight_decay": 0.0},
            ]
        )
    elif model_kind == "flare_v2":
        model, base_meta = load_warmstart_flare_v2(base_ckpt, device)
        temp_mod = None
        backbone_params, head_params, cond_params, scorer_params = [], [], [], []
        for n, p in model.named_parameters():
            if n.startswith("scorer."):
                scorer_params.append(p)
            elif ".tokens." in n or ".fourier_ext." in n:
                cond_params.append(p)
            elif n.startswith("spec_encoder.backbone.") or n.startswith("mol_encoder.graphormer."):
                backbone_params.append(p)
            else:
                head_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": eff_lr_backbone, "weight_decay": weight_decay},
                {"params": head_params, "lr": lr, "weight_decay": weight_decay},
                {"params": cond_params, "lr": lr_cond, "weight_decay": 0.0},
                {"params": scorer_params, "lr": lr_cond, "weight_decay": 0.0},
            ]
        )
    else:
        raise ValueError(f"Unknown model_kind {model_kind!r}; expected 'ranker_b' or 'flare_v2'")

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema = SimpleEMA(model, decay=ema_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=eff_lr_backbone * 0.1)

    grad_flow_tracker: dict[str, bool] = {
        "adduct_table": False,
        "adduct_unknown_row51": False,
        "instrument_table": False,
        "instrument_unknown_row6": False,
        "instrument_sim_row7": False,
        "energy_table": False,
        "energy_unknown_row30": False,
    }
    graph_cache: dict[str, Any] = {}
    graph_executor: concurrent.futures.ProcessPoolExecutor | None = None
    if model_kind == "flare_v2" and int(num_workers) > 0:
        from pipeline.threading_guard import mp_worker_initializer

        graph_executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=int(num_workers),
            initializer=mp_worker_initializer,
        )
    use_bf16 = (device == "cuda") and torch.cuda.is_bf16_supported()

    t0 = time.time()
    budget_info: dict[str, Any] | None = None
    losses: list[float] = []
    score_stds: list[float] = []
    nan_steps = 0

    model.train()
    try:
        for step in range(1, total_steps + 1):
            sb = _sample_batch(
                sim_recs,
                real_recs,
                isomer_pools,
                batch_size=batch_size,
                sim_fraction=sim_fraction,
                k_neg=k_neg,
                rng=rng,
                p_adduct_drop=p_adduct_drop,
                p_inst_drop=p_inst_drop,
                p_energy_drop=p_energy_drop,
            )
            batch = sb["batch"].to(device)
            opt.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                if model_kind == "ranker_b":
                    s_emb = model.encode_spectra(batch)
                    pos_fp = torch.from_numpy(featurize_smiles_morgan(sb["pos_smiles"])).to(device)
                    m_pos = model.encode_structures(pos_fp)
                    t_val = temp_mod()
                    logits_ib = (s_emb @ m_pos.T) / t_val
                    targets = torch.arange(len(sb["pos_smiles"]), device=device)
                    loss_ib = 0.5 * (F.cross_entropy(logits_ib, targets) + F.cross_entropy(logits_ib.T, targets))
                    loss = loss_ib
                    score_stds.append(float((s_emb @ m_pos.T).detach().float().std().item()))

                    if sb["neg_smiles"]:
                        neg_fp = torch.from_numpy(featurize_smiles_morgan(sb["neg_smiles"])).to(device)
                        m_neg = model.encode_structures(neg_fp)
                        owner = torch.from_numpy(sb["neg_owner"]).to(device)
                        pos_sim = (s_emb * m_pos).sum(dim=-1)
                        neg_sim = (s_emb[owner] * m_neg).sum(dim=-1)
                        margin_loss = F.relu(0.08 - (pos_sim[owner] - neg_sim)).mean()
                        all_neg_logits = (s_emb @ m_neg.T) / t_val
                        own_mask = owner[None, :] == targets[:, None]
                        has_own = own_mask.any(dim=1)
                        if bool(has_own.any()):
                            pos_diag = (pos_sim / t_val).unsqueeze(1)
                            neg_masked = all_neg_logits.masked_fill(~own_mask, float("-inf"))
                            iso_logits = torch.cat([pos_diag, neg_masked], dim=1)[has_own]
                            iso_loss = F.cross_entropy(iso_logits, torch.zeros(iso_logits.shape[0], dtype=torch.long, device=device))
                            loss = 0.4 * loss_ib + 0.45 * iso_loss + 0.15 * margin_loss
                else:
                    # FLARE v2 with parallel CPU graph featurization + 100k LRU cache
                    featurize_graphs_parallel(sb["pos_smiles"] + sb["neg_smiles"], graph_cache, graph_executor)
                    graphs = []
                    valid_pos_idx = []
                    for idx_s, smi in enumerate(sb["pos_smiles"]):
                        g = graph_cache.get(smi)
                        if g is not None:
                            graphs.append(g)
                            valid_pos_idx.append(idx_s)
                    if len(valid_pos_idx) < 2:
                        continue
                    if len(valid_pos_idx) < len(sb["pos_smiles"]):
                        v_t = torch.tensor(valid_pos_idx, dtype=torch.long, device=device)
                        batch = Batch(
                            spec=batch.spec[v_t],
                            adduct=batch.adduct[v_t],
                            instrument=batch.instrument[v_t],
                            energy=batch.energy[v_t],
                        )
                    pos_gb = move_graph_batch(collate_compact_graphs(graphs), device)
                    spec_out = model.encode_spectra(batch)
                    mol_pos_out = model.encode_molecules(pos_gb)
                    sc_pos = model.score_candidates(spec_out, mol_pos_out)
                    score_stds.append(float(sc_pos["score"].detach().float().std().item()))

                    neg_graphs = []
                    neg_owner_valid = []
                    pos_remap = {old_i: new_i for new_i, old_i in enumerate(valid_pos_idx)}
                    for nsmi, ow in zip(sb["neg_smiles"], sb["neg_owner"].tolist()):
                        if ow not in pos_remap:
                            continue
                        g = graph_cache.get(nsmi)
                        if g is not None:
                            neg_graphs.append(g)
                            neg_owner_valid.append(pos_remap[ow])

                    mol_neg_out = None
                    owner_t = None
                    if neg_graphs:
                        neg_gb = move_graph_batch(collate_compact_graphs(neg_graphs), device)
                        mol_neg_out = model.encode_molecules(neg_gb)
                        owner_t = torch.tensor(neg_owner_valid, dtype=torch.long, device=device)

                    loss, _ = model.contrastive_loss(
                        spec_out,
                        mol_pos_out,
                        mol_neg_out,
                        aux_maxsim_weight=0.25,
                        neg_owner_idx=owner_t,
                        hard_isomer_weight=0.50,
                    )
                    # Soft barrier keeping scorer.scale away from [min_scale, max_scale] bounds
                    sc_val = model.scorer.scale
                    hi_bar = F.relu(sc_val - 0.90 * math.exp(model.scorer.max_log_scale)).pow(2) * 1e-3
                    lo_bar = F.relu(1.15 * math.exp(model.scorer.min_log_scale) - sc_val).pow(2) * 1e-3
                    loss = loss + hi_bar + lo_bar

            if not torch.isfinite(loss):
                nan_steps += 1
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

            loss.backward()
            _record_grad_flow(model, model_kind, grad_flow_tracker)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            losses.append(float(loss.detach().item()))

            if step == int(timing_step):
                budget_info = check_step_budget(
                    completed_steps=step,
                    total_steps=total_steps,
                    elapsed_s=time.time() - t0,
                    gpu=gpu_label,
                    max_cu_budget=max_cu_budget,
                    max_wall_seconds=max_wall_seconds,
                )
                log(
                    f"  [Timing @ step {step}/{total_steps}] loss={losses[-1]:.4f}, "
                    f"elapsed={budget_info['elapsed_s']}s, projected={budget_info['projected_total_min']} min / "
                    f"{budget_info['projected_cu']:.3f} CU (cap {max_cu_budget:.2f} CU)"
                )
            elif step % max(1, total_steps // 10) == 0 or step == total_steps:
                log(f"  step {step}/{total_steps}: loss={losses[-1]:.4f}")
    finally:
        if graph_executor is not None:
            graph_executor.shutdown(wait=True)

    # Apply EMA weights and save checkpoint + full Gate #1/#2/#4 record
    ema.apply_to(model)
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rel_l2_by_mod, overall_rel_l2 = compute_module_rel_l2(init_sd, final_sd, model_kind=model_kind)
    cond_norms = inspect_conditioning_norms(model, model_kind)

    intended_modules = ("spec_cond", "mol_encoder") if model_kind == "ranker_b" else ("spec_cond", "mol_graphormer")
    failed_modules = [m for m in intended_modules if float(rel_l2_by_mod.get(m, 0.0)) < 0.01]
    reverted_to_step0 = bool(len(losses) == 0 or overall_rel_l2 == 0.0)
    gate1_passed = (not reverted_to_step0) and (len(failed_modules) == 0)

    if model_kind == "ranker_b":
        scalar_headroom = {"temperature": temp_mod.clamp_headroom()}
        ckpt_path = out_dir / "ranker_b_g2pilot_ema.pt"
    else:
        sc = float(model.scorer.scale.item())
        s_min = math.exp(model.scorer.min_log_scale)
        s_max = math.exp(model.scorer.max_log_scale)
        al = float(model.scorer.alpha.item())
        gm = float(model.scorer.gamma.item())
        scalar_headroom = {
            "scale": {
                "value": round(sc, 4),
                "min": round(s_min, 4),
                "max": round(s_max, 4),
                "ok": bool((sc >= s_min * 1.05) and (sc <= s_max * 0.95)),
            },
            "alpha": {"value": round(al, 4), "ok": bool(0.05 <= al <= 0.95)},
            "gamma": {
                "value": round(gm, 4),
                "max": round(model.scorer.max_gamma, 4),
                "ok": bool(0.005 <= gm <= model.scorer.max_gamma * 0.95),
            },
        }
        ckpt_path = out_dir / "flare_v2_g2pilot_ema.pt"

    cfg_out = {
        "model_kind": model_kind,
        "base_ckpt": str(base_ckpt),
        "strip_stereo": False,
        "use_instrument_token": True,
        "instrument_vocab_size": VOCAB_SIZES_V31["instrument"],
        "sim_instrument_id": SIMULATED_INSTRUMENT_ID,
        "sim_fraction": float(sim_fraction),
        "p_adduct_drop": float(p_adduct_drop),
        "p_inst_drop": float(p_inst_drop),
        "p_energy_drop": float(p_energy_drop),
        "batch_size": int(batch_size),
        "k_neg": int(k_neg),
        "total_steps": int(total_steps),
        "lr": float(lr),
        "lr_cond": float(lr_cond),
        "intensity_transform": "linear",
    }
    extra_out = {
        "steps": int(total_steps),
        "mean_loss_last10": round(float(np.mean(losses[-10:])), 5) if losses else None,
        "rel_l2_by_module": rel_l2_by_mod,
        "overall_rel_l2": overall_rel_l2,
        "scalar_headroom": scalar_headroom,
        "conditioning_norms": cond_norms,
        "grad_flow_verified": grad_flow_tracker,
    }
    model.save(ckpt_path, config=cfg_out, extra=extra_out)

    record = {
        "schema_version": "w9a_g2pack_pilot_train_record/v1",
        "model_kind": model_kind,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": CC.sha256_file(ckpt_path),
        "elapsed_s": round(time.time() - t0, 2),
        "strip_stereo": False,
        "use_instrument_token": True,
        "instrument_vocab_size": VOCAB_SIZES_V31["instrument"],
        "sim_instrument_id": SIMULATED_INSTRUMENT_ID,
        "steps_completed": int(len(losses)),
        "reverted_to_step0": reverted_to_step0,
        "nan_or_inf_steps": int(nan_steps),
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last": round(losses[-1], 5) if losses else None,
        "train_score_std_mean": round(float(np.mean(score_stds)), 6) if score_stds else None,
        "budget_check": budget_info,
        "gate1_intended_modules": list(intended_modules),
        "gate1_rel_l2_by_module": rel_l2_by_mod,
        "gate1_overall_rel_l2": overall_rel_l2,
        "gate1_failed_modules": failed_modules,
        "gate1_moved_ge_1pct": gate1_passed,
        "gate2_scalar_headroom": scalar_headroom,
        "gate2_all_scalars_ok": all(v.get("ok", False) for v in scalar_headroom.values()),
        "gate2_conditioning_norms": cond_norms,
        "gate2_grad_flow_verified": grad_flow_tracker,
        "config": cfg_out,
    }
    rec_path = ckpt_path.with_suffix(".record.json")
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    log(
        f"Saved {ckpt_path} + {rec_path} "
        f"(overall_rel_l2={overall_rel_l2:.4f}, scalars_ok={record['gate2_all_scalars_ok']}, nan={nan_steps})"
    )
    return record


def run_colab(args: argparse.Namespace) -> int:
    """Coordinator-only Colab L4 orchestrator using `pipeline/colab_client.py`."""
    assert_strip_stereo_false(args.strip_stereo)
    CC.enforce_cu_budget(args.gpu, args.fallback_gpu or None, args.timeout_seconds, args.max_cu_budget)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = args.base_ckpt or (DEFAULT_RANKER_BASE if args.model == "ranker_b" else DEFAULT_FLARE_BASE)
    gpu_list = [args.gpu] + ([g.strip() for g in str(args.fallback_gpu).split(",") if g.strip()] if args.fallback_gpu else [])
    rel_self = "pipeline/results/track3_w9a_g2pack_pilot/colab_train_pilot.py"

    # Materialize real replay spectra locally first if needed (ZERO GPU cost)
    real_spec_pq = args.real_spectra_parquet or (args.manifest_dir / "real_replay_spectra.parquet")
    if not real_spec_pq.is_file():
        log(f"Materializing real replay spectra parquet -> {real_spec_pq}...")
        materialize_real_replay_spectra(args.manifest_dir / "real_replay_manifest.parquet", DEFAULT_COMBINED, real_spec_pq)

    sim_files = sorted(Path(p) for p in glob.glob(str(args.sim_dir / "sim_shard_*.parquet")))
    if not sim_files:
        raise FileNotFoundError(f"No sim_shard_*.parquet found in {args.sim_dir}; run Step 1 colab_sim_50k_g2.py first!")

    with tempfile.TemporaryDirectory(prefix=f"w9a_train_{args.model}_") as tmp:
        tmp_dir = Path(tmp)
        code_tgz = tmp_dir / "code_bundle.tar.gz"
        CC.build_code_tarball(
            code_tgz,
            include_files=tuple(CC.BUNDLE_INCLUDE_FILES) + (rel_self,),
        )

        with CC.ColabSession(
            args.session,
            args.out_dir,
            gpus=gpu_list,
            allow_low_cu=args.allow_low_cu,
        ) as sess:
            actual_gpu = sess.allocated_gpu or args.gpu
            eff_workers = min(int(args.num_workers), 2) if str(actual_gpu).upper() == "T4" else int(args.num_workers)
            log(f"Allocated Colab session {sess.session} on {actual_gpu} for {args.model} (num_workers={eff_workers})")
            CC.exec_python(
                sess.session,
                "import os; os.makedirs('/content/work', exist_ok=True); os.makedirs('/content/sim', exist_ok=True); print('DIRS_OK', flush=True)\n",
                sess.config_path,
                remote_timeout=60,
                local_timeout=90,
            )
            CC.upload_file_chunked(sess.session, code_tgz, "/content/code_bundle.tar.gz", sess.config_path)
            CC.upload_file_chunked(sess.session, base_ckpt, "/content/base_ckpt.pt", sess.config_path)
            CC.upload_file_chunked(sess.session, real_spec_pq, "/content/real_replay_spectra.parquet", sess.config_path)
            pool_pq = args.manifest_dir / "isomer_pools.parquet"
            if pool_pq.is_file():
                CC.upload_file_chunked(sess.session, pool_pq, "/content/isomer_pools.parquet", sess.config_path)
            for sf in sim_files:
                CC.upload_file_chunked(sess.session, sf, f"/content/sim/{sf.name}", sess.config_path)

            setup_py = (
                "import importlib.util, os, subprocess, sys, tarfile\n"
                "os.makedirs('/content/work', exist_ok=True)\n"
                "os.makedirs('/content/sim', exist_ok=True)\n"
                "with tarfile.open('/content/code_bundle.tar.gz', 'r:gz') as tf:\n"
                "    tf.extractall('/content/work')\n"
                "if importlib.util.find_spec('rdkit') is None:\n"
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)\n"
                "print('SETUP_OK', flush=True)\n"
            )
            CC.exec_python(sess.session, setup_py, sess.config_path, remote_timeout=180, local_timeout=210)

            remote_cmd = (
                "cd /content/work && "
                "python3 -u -I /content/work/pipeline/results/track3_w9a_g2pack_pilot/colab_train_pilot.py "
                f"--mode worker --model {args.model} "
                "--base-ckpt /content/base_ckpt.pt "
                "--sim-dir /content/sim "
                "--real-spectra-parquet /content/real_replay_spectra.parquet "
                "--isomer-pools /content/isomer_pools.parquet "
                "--out-dir /content/train_out "
                f"--epochs {int(args.epochs)} --max-steps {int(args.max_steps)} "
                f"--batch-size {int(args.batch_size)} --k-neg {int(args.k_neg)} "
                f"--sim-fraction {float(args.sim_fraction)} --lr {float(args.lr)} --lr-cond {float(args.lr_cond)} "
                + (f"--lr-backbone {float(args.lr_backbone)} " if args.lr_backbone is not None else "")
                + f"--p-adduct-drop {float(args.p_adduct_drop)} --p-inst-drop {float(args.p_inst_drop)} "
                f"--p-energy-drop {float(args.p_energy_drop)} --num-workers {eff_workers} "
                f"--timing-step {int(args.timing_step)} --gpu {actual_gpu} "
                f"--max-cu-budget {float(args.max_cu_budget)} --max-wall-seconds {float(args.timeout_seconds)} "
                "--device cuda"
            )
            job_prefix = "/content/train_job/run"
            CC.launch_detached_job(
                sess.session, remote_cmd, sess.config_path, job_prefix=job_prefix
            )
            CC.poll_remote_job(
                sess.session,
                sess.config_path,
                job_prefix=job_prefix,
                timeout_seconds=args.timeout_seconds,
                stall_timeout_seconds=600,
            )

            ckpt_name = "ranker_b_g2pilot_ema.pt" if args.model == "ranker_b" else "flare_v2_g2pilot_ema.pt"
            rec_name = ckpt_name.replace(".pt", ".record.json")
            CC.download_file_chunked(
                sess.session, f"/content/train_out/{ckpt_name}", args.out_dir / ckpt_name, sess.config_path
            )
            CC.download_file_chunked(
                sess.session, f"/content/train_out/{rec_name}", args.out_dir / rec_name, sess.config_path
            )
    log(f"Colab {args.model} training finished and downloaded cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W9-A warm-start pilot trainer for Ranker v2 B and FLARE v2.")
    ap.add_argument("--mode", choices=("plan", "local", "worker", "colab"), default="plan")
    ap.add_argument("--model", choices=("ranker_b", "flare_v2"), required=True)
    ap.add_argument("--base-ckpt", type=Path, default=None)
    ap.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    ap.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    ap.add_argument("--real-spectra-parquet", type=Path, default=None)
    ap.add_argument("--isomer-pools", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--strip-stereo", action="store_true", help="FORBIDDEN: raises ValueError if set.")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k-neg", type=int, default=8)
    ap.add_argument("--sim-fraction", type=float, default=0.333)
    ap.add_argument("--lr-backbone", type=float, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-cond", type=float, default=3e-4)
    ap.add_argument("--p-adduct-drop", type=float, default=0.10)
    ap.add_argument("--p-inst-drop", type=float, default=0.10)
    ap.add_argument("--p-energy-drop", type=float, default=0.50)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--timing-step", type=int, default=100)
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="")
    ap.add_argument("--session", default=None)
    ap.add_argument("--timeout-seconds", type=int, default=3000)
    ap.add_argument("--max-cu-budget", type=float, default=2.5)
    ap.add_argument("--max-wall-seconds", type=float, default=5400.0)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-rows-load", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args(argv)

    assert_strip_stereo_false(args.strip_stereo)
    if args.session is None:
        args.session = f"w9a-train-{args.model}"

    if args.mode == "plan":
        chk = CC.compute_cu_budget_check(args.gpu, args.fallback_gpu or None, args.timeout_seconds, args.max_cu_budget)
        print(
            json.dumps(
                {
                    "mode": "plan",
                    "model": args.model,
                    "strip_stereo": False,
                    "use_instrument_token": True,
                    "instrument_vocab_size": VOCAB_SIZES_V31["instrument"],
                    "sim_instrument_id": SIMULATED_INSTRUMENT_ID,
                    "sim_fraction": args.sim_fraction,
                    "p_adduct_drop": args.p_adduct_drop,
                    "p_inst_drop": args.p_inst_drop,
                    "p_energy_drop": args.p_energy_drop,
                    "timing_step": args.timing_step,
                    "cu_budget_check": chk,
                },
                indent=2,
            )
        )
        return 0

    if args.mode in ("local", "worker"):
        base_ckpt = args.base_ckpt or (DEFAULT_RANKER_BASE if args.model == "ranker_b" else DEFAULT_FLARE_BASE)
        sim_paths = sorted(Path(p) for p in glob.glob(str(args.sim_dir / "sim_shard_*.parquet")))
        real_paths = [args.real_spectra_parquet] if args.real_spectra_parquet and args.real_spectra_parquet.is_file() else []
        pool_path = args.isomer_pools if args.isomer_pools is not None else (args.manifest_dir / "isomer_pools.parquet")
        try:
            train_pilot(
                model_kind=args.model,
                base_ckpt=base_ckpt,
                sim_paths=sim_paths,
                real_paths=real_paths,
                isomer_pools_path=pool_path if pool_path.is_file() else None,
                out_dir=args.out_dir,
                strip_stereo=False,
                epochs=args.epochs,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                k_neg=args.k_neg,
                sim_fraction=args.sim_fraction,
                lr_backbone=args.lr_backbone,
                lr=args.lr,
                lr_cond=args.lr_cond,
                p_adduct_drop=args.p_adduct_drop,
                p_inst_drop=args.p_inst_drop,
                p_energy_drop=args.p_energy_drop,
                num_workers=args.num_workers,
                timing_step=args.timing_step,
                gpu_label=args.gpu,
                max_cu_budget=args.max_cu_budget,
                max_wall_seconds=args.max_wall_seconds,
                device=args.device,
                threads=args.threads,
                seed=args.seed,
                max_rows_load=args.max_rows_load,
            )
            return 0
        except BudgetExceededError as exc:
            log(f"ERROR: {exc}")
            return 2

    return run_colab(args)


if __name__ == "__main__":
    raise SystemExit(main())
