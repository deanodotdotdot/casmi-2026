"""Unified Stage 1 & Stage 2 GPU trainer for GLACIER v2 (positive AND negative, BF16-safe, VRAM-aware).

Supports:
  - `--polarity positive` (all 4 H-family adducts: [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+; H2O/2H2O losses)
  - `--polarity negative` (all 4 N-family adducts: [M-H]-, [M+CH2O2-H]-, [M+Cl]-, [M-H2O-H]-; H2O/2H2O/CO2/CO losses,
    optional `adduct_ion_channels` + `cl_fragment_channel`, precursor-peak downweighting `--precursor-weight 0.25`)
  - `--stage 1` (intensity stage only, fragment stage frozen) or `--stage 2` (joint fragment + intensity stage with
    exact depth-<=3 MAGMa breakpoint supervision + frozen teacher distillation)
  - `--upgrade-from-ckpt` (exact step-0-parity checkpoint upgrade: tanh -> softplus analytic inversion + optional
    zero-gated `adduct_ion_channels` / `cl_fragment_channel` expansion)
  - BF16 mixed precision (`--amp-dtype bf16|none`; never FP16) with strict FP32 fragment masses, losses, and eval
    (`allow_tf32=False` during every validation pass)
  - VRAM-aware microbatching + gradient accumulation preserving `--effective-batch` across H100/G4/A100/L4/T4
  - All merged `exp-glacier-fixes` enabled by default: size-bucket loss scaling, `anchor_eval_mode=True`, disjoint
    Stage 2 grad clipping, `min_lr_ratio=0.01`, `SelectionSmoother`, `TopKCheckpointManager`, and RDKit chemical-class
    + MW sample upweighting (`steroid/terpenoid`, `lipid`, `high_mw >= 500 Da`).

Usage:
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/stage12_v2_train.py \
      --polarity positive --stage 2 --name s2_arm3_v2 --upgrade-from-ckpt /path/to/s2_arm3/best.pt \
      --gate-type softplus --steps 12000 --effective-batch 128 --device cuda
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/stage12_v2_train.py \
      --polarity negative --stage 1 --name s1_neg_v2 --release-ckpt /path/to/glacier_msg.ckpt \
      --gate-type softplus --adduct-ion-channels --cl-fragment-channel --steps 12000 --effective-batch 128 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_neg" / "scripts"))

import common as POS_C  # noqa: E402
import neg_common as NEG_C  # noqa: E402
import stage2_train as S2  # noqa: E402
import train as S1  # noqa: E402
import v2_common as V2  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    INTEN_INSTRUMENTS,
    VALID_GATE_TYPES,
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402

NUM_BINS = V2.GLACIER_NUM_BINS
UPPER = V2.GLACIER_UPPER_LIMIT
SCALE = V2.GLACIER_SCALE
MAX_PEAKS = V2.FULL_TOP


class V2SpectrumBatchDataset(torch.utils.data.Dataset):
    """Multi-adduct positive/negative Graphormer featurizer + optional Stage 2 breakpoint target loader."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        adducts: np.ndarray,
        mol_ids: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        cut_precursor: bool,
        inten_instruments: tuple[str, ...],
        row_store: S2.CompactLabelStore | None = None,
        mol_store: S2.CompactLabelStore | None = None,
        use_mol_union: bool = True,
        cache_max_mols: int = 4000,
        precursor_weight: float = 1.0,
    ):
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.adducts = adducts
        self.mol_ids = mol_ids
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.cut_precursor = bool(cut_precursor)
        self.inten_instruments = tuple(inten_instruments)
        self.row_store = row_store
        self.mol_store = mol_store
        self.use_mol_union = bool(use_mol_union)
        self.cache_max_mols = int(cache_max_mols)
        self.precursor_weight = float(precursor_weight)
        self._mz = None
        self._it = None
        self._off = None
        self._cache: collections.OrderedDict[str, dict | None] | None = None

    def _init_worker(self) -> None:
        if self._mz is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._mz = np.load(self.table_dir / "peaks_mz.npy", mmap_mode="r")
            self._it = np.load(self.table_dir / "peaks_it.npy", mmap_mode="r")
            self._off = np.load(self.table_dir / "offsets.npy")
            self._cache = collections.OrderedDict()

    def _feat(self, s: str) -> dict | None:
        assert self._cache is not None
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        try:
            f = features_of(s, compact_edge_input=True)
        except Exception:  # noqa: BLE001
            f = None
        self._cache[s] = f
        if len(self._cache) > self.cache_max_mols:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        self._init_worker()
        rows_in = self.batches[idx]
        feats, en_list, ad_list, inst_list, kept_rows = [], [], [], [], []
        cuts, tgt_mzs, tgt_ws = [], [], []
        bp_targets = [] if self.row_store is not None else None

        for r in rows_in:
            r = int(r)
            s = str(self.smiles[r])
            f = self._feat(s)
            if f is None:
                continue
            a, b = int(self._off[r]), int(self._off[r + 1])
            pmz = float(self.precursor_mz[r])
            ad = str(self.adducts[r])
            mz = np.asarray(self._mz[a:b], dtype=np.float64)
            it = np.asarray(self._it[a:b], dtype=np.float64)
            tcut = V2.term_cut_for_adduct(pmz, ad)
            cut = min(tcut, UPPER - 1e-6) if self.cut_precursor else V2.full_cut_for_adduct(pmz, ad, max_mz=UPPER)
            m = mz <= cut
            mz, it = mz[m], it[m]
            if len(mz) == 0:
                continue
            w = NEG_C.weight_target_peaks(
                mz, it, tcut, precursor_weight=1.0 if self.cut_precursor else self.precursor_weight
            )
            if float(np.linalg.norm(w)) <= 0.0:
                continue

            feats.append(f)
            en_list.append(float(self.energies[r]))
            ad_list.append(ad)
            inst_list.append(str(self.instruments[r]))
            kept_rows.append(r)
            cuts.append(cut)
            tgt_mzs.append(mz)
            tgt_ws.append(w)
            if bp_targets is not None:
                nat = int(f["g"]["num_atoms"])
                bp_targets.append(
                    S2._unpack_targets(r, int(self.mol_ids[r]), nat, self.row_store, self.mol_store, self.use_mol_union)
                )

        if not kept_rows:
            return None
        n = len(kept_rows)
        batch = prepare(feats, en_list, ad_list, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((n, MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((n, MAX_PEAKS), dtype=torch.float32)
        for j, (mz, w) in enumerate(zip(tgt_mzs, tgt_ws)):
            k = min(len(mz), MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
        cut_bin = torch.tensor([int(math.floor(c * SCALE)) + 1 for c in cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
            "bp_targets": bp_targets,
        }


@torch.no_grad()
def evaluate_validation_v2(
    net: TrainableGLACIER,
    val_loader,
    df_all: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    device: str,
    track_frag_cov: bool = False,
    selection_weights: tuple[float, float, float] = (0.45, 0.40, 0.15),
) -> dict:
    """Strict FP32 non-TF32 validation across all adducts, C,H,O, Steroids/Terpenoids, Lipids, and High-MW."""
    from pipeline.glacier import strongest

    prev_modes = [(m, m.training) for m in net.modules()]
    net.dropout_joint(False, False)
    t0 = time.time()
    records = []
    try:
        with V2.tf32_disabled(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
            for item in val_loader:
                if item is None:
                    continue
                batch = to_device(item["batch"], device)
                prop = net.proposals(batch)
                masses, inten, valid_pos, counts = net.spectrum_rows(batch, prop=prop)
                rows_cpu = item["rows"].tolist()
                counts_cpu = counts.detach().cpu().tolist()
                m_cpu = masses.detach().cpu()
                i_cpu = inten.detach().cpu()
                vp_cpu = valid_pos.detach().cpu() if track_frag_cov else None
                for j, r in enumerate(rows_cpu):
                    smz, sit = merged(net, m_cpu[j], i_cpu[j], counts_cpu[j])
                    smz_s, sit_s = strongest(smz, sit)
                    _, _, eh = NEG_C.sparsity_metrics(sit_s)
                    a, b = int(offsets[r]), int(offsets[r + 1])
                    pmz = float(df_all["precursor_mz"].iat[r])
                    ad = str(df_all["adduct"].iat[r])
                    rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                    rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                    fv = V2.full_peaks_for_adduct(rmz, rit, pmz, ad)
                    cos_full = POS_C.cosine_against_sim(fv[0], fv[1], fv[2], smz_s, sit_s) if fv is not None else float("nan")
                    tv = V2.term_peaks_for_adduct(rmz, rit, pmz, ad)
                    cos_term = POS_C.cosine_against_sim(tv[0], tv[1], tv[2], smz_s, sit_s) if tv is not None else float("nan")
                    frag_cov = float("nan")
                    if track_frag_cov and tv is not None and vp_cpu is not None:
                        k_slots = int(counts_cpu[j]) * net.shifts * net.output_size
                        vm = m_cpu[j, :k_slots][vp_cpu[j, :k_slots]].numpy().astype(np.float64)
                        cand_m = np.sort(np.unique(vm[vm <= tv[0]])) if len(vm) else np.zeros(0, dtype=np.float64)
                        frag_cov = POS_C.coverage_forward(tv[1], tv[3], cand_m)
                    records.append((
                        str(df_all["molecule_key"].iat[r]),
                        str(df_all["ingest_lib"].iat[r]),
                        ad,
                        bool(df_all["cho_only"].iat[r]),
                        bool(df_all["is_steroid_terpene"].iat[r]) if "is_steroid_terpene" in df_all.columns else False,
                        bool(df_all["is_lipid"].iat[r]) if "is_lipid" in df_all.columns else False,
                        bool(df_all["is_high_mw"].iat[r]) if "is_high_mw" in df_all.columns else False,
                        int(df_all["heavy_atoms"].iat[r]),
                        cos_full,
                        cos_term,
                        eh,
                        frag_cov,
                    ))
    finally:
        for m, was in prev_modes:
            m.train(was)

    vdf = pd.DataFrame(
        records,
        columns=[
            "molecule_key", "ingest_lib", "adduct", "cho_only", "is_steroid_terpene", "is_lipid",
            "is_high_mw", "heavy_atoms", "cos_full", "cos_term", "exp_h", "frag_cov",
        ],
    )
    if vdf.empty:
        return {"n_spectra": 0, "n_molecules": 0, "balanced_score": float("nan"), "cos_term_mol": float("nan")}

    mol_agg = vdf.groupby("molecule_key", as_index=False).agg(
        cos_full=("cos_full", "mean"),
        cos_term=("cos_term", "mean"),
        exp_h=("exp_h", "mean"),
        frag_cov=("frag_cov", "mean"),
        cho_only=("cho_only", "first"),
        is_steroid_terpene=("is_steroid_terpene", "first"),
        is_lipid=("is_lipid", "first"),
        is_high_mw=("is_high_mw", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        is_enveda180=("ingest_lib", lambda x: bool((x == "enveda-180").any())),
    )

    def _m(mask) -> float | None:
        return round(float(mol_agg.loc[mask, "cos_term"].mean()), 6) if mask.any() else None

    m_env = mol_agg["is_enveda180"]
    m_oth = ~m_env
    m_cho = mol_agg["cho_only"]
    m_ster = mol_agg["is_steroid_terpene"]
    m_lip = mol_agg["is_lipid"]
    m_hmw = mol_agg["is_high_mw"]

    env_ct = float(mol_agg.loc[m_env, "cos_term"].mean()) if m_env.any() else float("nan")
    oth_ct = float(mol_agg.loc[m_oth, "cos_term"].mean()) if m_oth.any() else float("nan")
    cho_ct = float(mol_agg.loc[m_cho, "cos_term"].mean()) if m_cho.any() else float("nan")
    all_ct = float(mol_agg["cos_term"].mean())
    bal = S1.compute_balanced_score(env_ct, oth_ct, cho_ct, all_ct, weights=selection_weights)

    by_adduct = {}
    for ad, g in vdf.groupby("adduct"):
        gm = g.groupby("molecule_key")["cos_term"].mean()
        by_adduct[str(ad)] = {"n_mols": int(len(gm)), "cos_term": round(float(gm.mean()), 5)}

    res = {
        "n_spectra": int(len(vdf)),
        "n_molecules": int(len(mol_agg)),
        "cos_term_mol": round(all_ct, 6),
        "cos_full_mol": round(float(mol_agg["cos_full"].mean()), 6),
        "enveda180_cos_term": _m(m_env),
        "other_cos_term": _m(m_oth),
        "cho_cos_term": _m(m_cho),
        "steroid_terpene_cos_term": _m(m_ster),
        "lipid_cos_term": _m(m_lip),
        "high_mw_cos_term": _m(m_hmw),
        "exp_h": round(float(mol_agg["exp_h"].mean()), 2),
        "by_adduct": by_adduct,
        "balanced_score": round(float(bal), 6),
        "seconds": round(time.time() - t0, 1),
    }
    if track_frag_cov:
        res["frag_cov_term"] = round(float(mol_agg["frag_cov"].mean()), 5)
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--polarity", choices=("positive", "negative"), required=True)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", default=None)
    ap.add_argument("--labels", default=None, help="Stage 2 labels.parquet path")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--release-ckpt", default=str(V2.GLACIER_CKPT))
    ap.add_argument("--init", default=None, help="load existing TrainableGLACIER checkpoint directly")
    ap.add_argument("--upgrade-from-ckpt", default=None, help="upgrade existing checkpoint with step-0 parity (e.g. tanh->softplus)")
    ap.add_argument("--teacher-ckpt", default=None, help="Stage 2 frozen fragment teacher (defaults to init/upgrade)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--losses", nargs="*", default=None, help="neutral-loss channels (defaults: pos=H2O 2H2O, neg=H2O 2H2O CO2 CO)")
    ap.add_argument("--own-encoder", action="store_true", default=True)
    ap.add_argument("--no-own-encoder", dest="own_encoder", action="store_false")
    ap.add_argument("--gate-type", choices=VALID_GATE_TYPES, default="softplus")
    ap.add_argument("--adduct-ion-channels", action="store_true", default=False)
    ap.add_argument("--cl-fragment-channel", action="store_true", default=False)
    ap.add_argument("--cut-precursor", action="store_true", default=False)
    ap.add_argument("--precursor-weight", type=float, default=None, help="defaults: 1.0 positive, 0.25 negative")
    ap.add_argument("--steps", type=int, default=12000, help="total optimizer steps")
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--effective-batch", type=int, default=128, help="target effective optimizer batch size")
    ap.add_argument("--batch", type=int, default=64, help="requested microbatch size (clamped safely by VRAM)")
    ap.add_argument("--grad-accum", type=int, default=0, help="explicit grad_accum (0 = auto from effective-batch & VRAM)")
    ap.add_argument("--amp-dtype", choices=("bf16", "none", "auto"), default="auto")
    # Learning rates (linearly tuned for B_eff=128)
    ap.add_argument("--frag-enc-lr", type=float, default=2.5e-5)
    ap.add_argument("--frag-dec-lr", type=float, default=6.0e-5)
    ap.add_argument("--inten-enc-lr", type=float, default=3.0e-5)
    ap.add_argument("--inten-dec-lr", type=float, default=6.0e-5)
    ap.add_argument("--gate-lr", type=float, default=3.0e-3)
    ap.add_argument("--frag-weight", type=float, default=0.15)
    ap.add_argument("--distill-weight", type=float, default=None, help="defaults: 0.20 positive, 0.10 negative")
    ap.add_argument("--tau", type=float, default=S2.LINSAT_TAU)
    ap.add_argument("--freeze-frag-encoder", action="store_true", default=False)
    ap.add_argument("--no-mol-union", action="store_true", default=False)
    ap.add_argument("--anchor-eval-mode", action="store_true", default=True)
    ap.add_argument("--no-anchor-eval-mode", dest="anchor_eval_mode", action="store_false")
    ap.add_argument("--frag-grad-clip", type=float, default=1.0)
    ap.add_argument("--inten-grad-clip", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)
    ap.add_argument("--scale-microbatch-loss", action="store_true", default=True)
    ap.add_argument("--no-scale-microbatch-loss", dest="scale_microbatch_loss", action="store_false")
    ap.add_argument("--selection-smooth-window", type=int, default=2)
    ap.add_argument("--keep-top-k", type=int, default=3)
    ap.add_argument("--selection-weights", nargs=3, type=float, default=[0.45, 0.40, 0.15])
    # Draw weights
    ap.add_argument("--timstof-share", type=float, default=0.35)
    ap.add_argument("--cho-weight", type=float, default=3.5)
    ap.add_argument("--steroid-terpene-weight", type=float, default=2.5)
    ap.add_argument("--lipid-weight", type=float, default=2.0)
    ap.add_argument("--high-mw-weight", type=float, default=2.5)
    ap.add_argument("--large-weight", type=float, default=1.5)
    ap.add_argument("--max-struct-mult", type=float, default=8.0)
    ap.add_argument("--np-weight", type=float, default=1.5)
    ap.add_argument("--timstof-cl-weight", type=float, default=3.5)
    ap.add_argument("--pos-non-mh-timstof-boost", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--val-batch", type=int, default=48)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")

    if args.table is None:
        args.table = str(V2.POS_TABLE_DIR if args.polarity == "positive" else V2.NEG_TABLE_DIR)
    if args.labels is None and args.stage == 2:
        args.labels = str((V2.POS_LABELS_DIR if args.polarity == "positive" else V2.NEG_LABELS_DIR) / "labels.parquet")
    if args.out_root is None:
        if args.polarity == "positive":
            args.out_root = str(V2.POS_STAGE2_DIR)
        else:
            args.out_root = str(V2.NEG_STAGE1_DIR if args.stage == 1 else V2.NEG_STAGE2_DIR)
    if args.losses is None:
        args.losses = list(V2.POS_LOSSES if args.polarity == "positive" else V2.NEG_LOSSES)
    if args.precursor_weight is None:
        args.precursor_weight = 1.0 if args.polarity == "positive" else 0.25
    if args.distill_weight is None:
        args.distill_weight = 0.20 if args.polarity == "positive" else 0.10

    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    if args.amp_dtype == "auto":
        use_bf16 = bool(is_cuda and torch.cuda.is_bf16_supported())
    else:
        use_bf16 = args.amp_dtype == "bf16"
    dev_type = "cuda" if is_cuda else "cpu"

    if not is_cuda:
        torch.set_num_threads(args.threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # VRAM-aware microbatching + gradient accumulation preserving effective batch size
    if args.grad_accum > 0:
        micro_b = max(1, int(args.batch))
        grad_accum = int(args.grad_accum)
        vram_gb = (
            round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 1)
            if is_cuda else 0.0
        )
    else:
        micro_b, grad_accum, vram_gb = V2.resolve_vram_microbatch(
            args.effective_batch, args.batch, 1, args.device, stage=f"stage{args.stage}"
        )

    table_dir = Path(args.table)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    adducts_meta = list(V2.POS_ADDUCTS if args.polarity == "positive" else V2.NEG_ADDUCTS)

    with lock(out):
        cfg_doc = {
            **vars(args),
            "resolved_micro_batch": micro_b,
            "resolved_grad_accum": grad_accum,
            "resolved_effective_batch": micro_b * grad_accum,
            "use_bf16": use_bf16,
            "vram_gb": vram_gb,
        }
        if not args.resume or not (out / "config.json").exists():
            V2.write_json(cfg_doc, out / "config.json")

        df = pd.read_parquet(table_dir / "spectra.parquet")
        assert set(df["split"].unique()) <= {"train", "val"}, "Refusing to train on unexpected splits!"
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        row_store = mol_store = None
        _, mol_ids = np.unique(df["molecule_key"].astype(str).to_numpy(), return_inverse=True)
        mol_ids = mol_ids.astype(np.int32)
        labelled_mask = np.ones(len(df), dtype=bool)
        if args.stage == 2:
            if not args.labels or not Path(args.labels).exists():
                raise FileNotFoundError(f"Stage 2 requires --labels: {args.labels}")
            V2.log(f"Loading Stage 2 MAGMa labels from {args.labels}...")
            row_store, mol_store, mol_ids = S2.load_label_store(Path(args.labels), df)
            labelled_mask = row_store.row_to_pos >= 0

        peak_col = "n_peaks_frag" if args.cut_precursor else "n_peaks_full"
        valid_rows = (df[peak_col] > 0).to_numpy()
        train_idx = np.flatnonzero((df["split"] == "train").to_numpy() & valid_rows & labelled_mask)
        val_idx = np.flatnonzero((df["split"] == "val").to_numpy() & valid_rows)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = V2.compute_v2_draw_weights(
            train_df,
            polarity=args.polarity,
            timstof_share=args.timstof_share,
            cho_weight=args.cho_weight,
            steroid_terpene_weight=args.steroid_terpene_weight,
            lipid_weight=args.lipid_weight,
            high_mw_weight=args.high_mw_weight,
            large_weight=args.large_weight,
            max_struct_mult=args.max_struct_mult,
            np_weight=args.np_weight,
            timstof_cl_weight=args.timstof_cl_weight,
            pos_non_mh_timstof_boost=args.pos_non_mh_timstof_boost,
        )
        total_microbatches = int(args.steps) * grad_accum + 64
        train_batches = S1.build_size_bucketed_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, total_microbatches, micro_b, args.seed
        )
        val_batches = S1.build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.val_batch)
        bucket_weights = S1.effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), micro_b, S1.SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )

        V2.log(
            f"GLACIER v2 Stage {args.stage} [{args.polarity}] {args.name}: device={args.device} (vram={vram_gb}GB, bf16={use_bf16}), "
            f"micro_b={micro_b} x accum={grad_accum} (eff={micro_b * grad_accum}), "
            f"train={len(train_idx):,} rows ({train_df['molecule_key'].nunique():,} mols), val={len(val_idx):,} rows"
        )

        # Load / initialize / upgrade model
        start_step = 0
        best_balanced = -1e9
        best_overall = -1e9
        resume_state = None
        teacher_ckpt_path = args.teacher_ckpt or args.upgrade_from_ckpt or args.init or args.release_ckpt

        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            local_last = rpath.parent / "last.pt"
            load_p = local_last if local_last.exists() else Path(resume_state["model_path"])
            net = TrainableGLACIER.load(load_p, device=args.device)
            start_step = int(resume_state["step"])
            best_balanced = float(resume_state["best_balanced"])
            best_overall = float(resume_state.get("best_overall", -1e9))
            teacher_ckpt_path = args.teacher_ckpt or resume_state.get("teacher_path", teacher_ckpt_path)
            V2.log(f"Resumed {args.name} from step {start_step} (best_bal={best_balanced:.6f})")
        elif args.upgrade_from_ckpt:
            net = TrainableGLACIER.upgrade_from_checkpoint(
                args.upgrade_from_ckpt,
                gate_type=args.gate_type,
                adduct_ion_channels=args.adduct_ion_channels,
                cl_fragment_channel=args.cl_fragment_channel,
                device=args.device,
            )
            V2.log(
                f"Upgraded checkpoint {args.upgrade_from_ckpt} -> gate={net.gate_type}, "
                f"adduct_ions={net.adduct_ion_channels}, cl_frag={net.cl_fragment_channel}"
            )
        elif args.init:
            net = TrainableGLACIER.load(args.init, device=args.device)
        else:
            net = TrainableGLACIER.from_release(
                args.release_ckpt,
                losses=tuple(args.losses),
                inten_instruments=INTEN_INSTRUMENTS,
                own_encoder=args.own_encoder,
                gate_type=args.gate_type,
                adduct_ion_channels=args.adduct_ion_channels,
                cl_fragment_channel=args.cl_fragment_channel,
            ).to(args.device)

        teacher = None
        if args.stage == 2 and args.distill_weight > 0.0:
            t_src = TrainableGLACIER.load(teacher_ckpt_path, device="cpu")
            teacher = S2.FrozenFragmentTeacher(t_src).to(args.device)
            del t_src

        # Low-RAM VM worker clamp (< 24 GiB)
        n_workers = int(args.workers)
        cache_max_mols = 6000
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    if int(line.split()[1]) / (1024 * 1024) < 24.0:
                        n_workers = min(n_workers, 2)
                        cache_max_mols = 2000
                    break
        except Exception:  # noqa: BLE001
            pass

        sm_arr = df["glacier_smiles"].to_numpy()
        ad_arr = df["adduct"].astype(str).to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        start_mb = start_step * grad_accum
        stop_mb = stop_target * grad_accum
        remaining_batches = train_batches[start_mb : min(len(train_batches), stop_mb + 32)]

        train_ds = V2SpectrumBatchDataset(
            table_dir, remaining_batches, sm_arr, ad_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments,
            row_store=row_store, mol_store=mol_store, use_mol_union=not args.no_mol_union,
            cache_max_mols=cache_max_mols, precursor_weight=args.precursor_weight,
        )
        val_ds = V2SpectrumBatchDataset(
            table_dir, val_batches, sm_arr, ad_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments, row_store=None,
            cache_max_mols=cache_max_mols, precursor_weight=1.0,
        )
        pin_mem = is_cuda
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=4 if n_workers else None, persistent_workers=bool(n_workers), pin_memory=pin_mem,
            generator=torch.Generator().manual_seed(args.seed),
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=2 if n_workers else None, persistent_workers=False, pin_memory=pin_mem,
            generator=torch.Generator().manual_seed(args.seed),
        )

        if args.stage == 1:
            opt, params = S1.make_optimizer(
                net, lr=args.inten_dec_lr, encoder_lr=args.inten_enc_lr, gate_lr=args.gate_lr, weight_decay=args.weight_decay
            )
            frag_params, inten_params = [], params
        else:
            opt, params = S2.make_stage2_optimizer(
                net,
                frag_enc_lr=args.frag_enc_lr,
                frag_dec_lr=args.frag_dec_lr,
                inten_enc_lr=args.inten_enc_lr,
                inten_dec_lr=args.inten_dec_lr,
                gate_lr=args.gate_lr,
                weight_decay=args.weight_decay,
                freeze_frag_encoder=args.freeze_frag_encoder,
            )
            frag_params, inten_params = S2.split_stage2_param_groups(net)
        base_lrs = [g["lr"] for g in opt.param_groups]
        if resume_state is not None:
            opt.load_state_dict(resume_state["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        st[k] = v.to(args.device)

        sel_weights = tuple(float(w) for w in args.selection_weights)
        smoother = S1.SelectionSmoother.from_state_dict(
            resume_state.get("selection_smoother") if resume_state else None,
            default_window=args.selection_smooth_window,
        )
        top_k_mgr = S1.TopKCheckpointManager.from_state_dict(
            out,
            resume_state.get("top_k_manager") if resume_state else None,
            default_k=args.keep_top_k,
        )

        V2.log(
            f"Trainable params: {sum(p.numel() for p in params):,} "
            f"(frag={sum(p.numel() for p in frag_params):,}, inten={sum(p.numel() for p in inten_params):,}) | "
            f"losses={list(net.losses)} | gate={net.gate_type} | adduct_ions={net.adduct_ion_channels} | cl_frag={net.cl_fragment_channel}"
        )
        if args.stage == 1:
            net.dropout(True)
        else:
            net.dropout_joint(True, True)

        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = evaluate_validation_v2(
                net, val_loader, df, peaks_mz, peaks_it, offsets, args.device,
                track_frag_cov=(args.stage == 2), selection_weights=sel_weights,
            )
            best_balanced = float(vres["balanced_score"]) if np.isfinite(vres.get("balanced_score", float("nan"))) else -1e9
            best_overall = float(vres["cos_term_mol"]) if np.isfinite(vres.get("cos_term_mol", float("nan"))) else -1e9
            V2.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": cfg_doc, "polarity": args.polarity, "adducts": adducts_meta}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)
            net.save(out / "best_overall.pt", meta0)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        # Restore RNG states AFTER teacher/model/optimizer/DataLoader setup so nothing clobbers them
        if resume_state is not None:
            if "torch_rng_state" in resume_state:
                torch.set_rng_state(resume_state["torch_rng_state"])
            if is_cuda and "cuda_rng_state_all" in resume_state and len(resume_state["cuda_rng_state_all"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(resume_state["cuda_rng_state_all"])

        run_spec = run_fm = run_fd = 0.0
        run_gn_frag = run_gn_inten = run_clip_frag = run_clip_inten = 0.0
        n_all = n_mb = n_opt_steps = 0
        t_last = time.time()
        opt.zero_grad(set_to_none=True)
        mb_in_step = 0
        cur_step = start_step

        for item in train_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], args.device)
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)

            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=use_bf16):
                prop = net.proposals(batch) if args.stage == 1 else net.proposals_with_logits(batch)
                masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)

            # Losses ALWAYS in strict FP32 outside autocast
            spec_losses = S1.spectrum_loss(masses, inten.float(), valid_pos, cut_bin, tgt_bin, tgt_w)
            spec_mb_scale = S1.microbatch_loss_scale(
                len(spec_losses), micro_b, grad_accum=grad_accum, enabled=args.scale_microbatch_loss
            )
            loss = spec_losses.mean() * spec_mb_scale

            fparts = {"frag_match": 0.0, "frag_distill": 0.0, "n_valid": len(spec_losses)}
            if args.stage == 2:
                prop_fp32 = {
                    **prop,
                    "frag_logits": prop["frag_logits"].float(),
                    "frag_card_logits": prop["frag_card_logits"].float(),
                }
                frag_loss_raw, fparts = S2.compute_stage2_frag_loss(
                    net,
                    batch,
                    prop_fp32,
                    item["bp_targets"],
                    teacher,
                    tau=args.tau,
                    distill_weight=args.distill_weight,
                    anchor_eval_mode=args.anchor_eval_mode,
                )
                frag_mb_scale = S1.microbatch_loss_scale(
                    int(fparts.get("n_valid", len(spec_losses))), micro_b, grad_accum=grad_accum, enabled=args.scale_microbatch_loss
                )
                loss = loss + args.frag_weight * (frag_loss_raw * frag_mb_scale)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {cur_step + 1}: {loss.item()}")

            loss.backward()

            with torch.no_grad():
                l_cpu = spec_losses.detach().cpu().numpy()
                run_spec += float(l_cpu.sum())
                n_all += len(l_cpu)
                run_fm += float(fparts["frag_match"])
                run_fd += float(fparts["frag_distill"])
                n_mb += 1

            mb_in_step += 1
            if mb_in_step < grad_accum:
                continue

            cur_step += 1
            sc = S1.lr_scale(cur_step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            if args.stage == 1:
                gn_i = float(torch.nn.utils.clip_grad_norm_(inten_params, args.inten_grad_clip).item())
                clip_info = {
                    "grad_norm_frag": 0.0,
                    "grad_norm_inten": gn_i,
                    "clipped_frag": 0.0,
                    "clipped_inten": 1.0 if gn_i > args.inten_grad_clip else 0.0,
                }
            else:
                clip_info = S2.clip_stage2_grad_norms(
                    frag_params, inten_params, frag_max_norm=args.frag_grad_clip, inten_max_norm=args.inten_grad_clip
                )

            opt.step()
            opt.zero_grad(set_to_none=True)
            net.clamp_gates_()
            mb_in_step = 0

            run_gn_frag += clip_info["grad_norm_frag"]
            run_gn_inten += clip_info["grad_norm_inten"]
            run_clip_frag += clip_info["clipped_frag"]
            run_clip_inten += clip_info["clipped_inten"]
            n_opt_steps += 1

            if cur_step % args.log_every == 0 or cur_step == args.steps or cur_step == stop_target:
                el = time.time() - t_last
                denom_st = max(1, n_opt_steps)
                denom_mb = max(1, n_mb)
                gs = net.gate_summary()
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if is_cuda else 0.0
                rec = {
                    "step": cur_step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / denom_st, 4),
                    "lr_scale": round(sc, 6),
                    "train_spec_loss": round(run_spec / max(n_all, 1), 6),
                    "train_frag_match": round(run_fm / denom_mb, 5),
                    "train_frag_distill": round(run_fd / denom_mb, 5),
                    "grad_norm_frag": round(run_gn_frag / denom_st, 4),
                    "grad_norm_inten": round(run_gn_inten / denom_st, 4),
                    "clip_rate_frag": round(run_clip_frag / denom_st, 4),
                    "clip_rate_inten": round(run_clip_inten / denom_st, 4),
                    "peak_vram_mb": peak_mb,
                    **gs,
                }
                V2.log(
                    f"step {cur_step}/{args.steps}: spec={rec['train_spec_loss']:.4f} "
                    f"frag_m={rec['train_frag_match']:.3f} dist={rec['train_frag_distill']:.4f} "
                    f"gn=(f:{rec['grad_norm_frag']:.2f},i:{rec['grad_norm_inten']:.2f}) "
                    f"{rec['sec_per_step']:.3f}s/st vram={peak_mb:.0f}MB"
                )
                write_log(rec)
                run_spec = run_fm = run_fd = 0.0
                run_gn_frag = run_gn_inten = run_clip_frag = run_clip_inten = 0.0
                n_all = n_mb = n_opt_steps = 0
                t_last = time.time()

            is_eval_step = (cur_step % args.eval_every == 0) or (cur_step == args.steps)
            is_stop_step = cur_step >= stop_target
            meta_s = None
            if is_eval_step:
                vres = evaluate_validation_v2(
                    net, val_loader, df, peaks_mz, peaks_it, offsets, args.device,
                    track_frag_cov=(args.stage == 2), selection_weights=sel_weights,
                )
                raw_bal = float(vres.get("balanced_score", float("nan")))
                bal = smoother.update(raw_bal)
                vres["selection_score_raw"] = round(raw_bal, 6) if np.isfinite(raw_bal) and raw_bal > S1.INVALID_SCORE_SENTINEL else None
                vres["selection_score_smooth"] = round(bal, 6) if np.isfinite(bal) else None
                ov = float(vres.get("cos_term_mol", float("nan")))
                is_best_bal = bool(np.isfinite(bal) and bal > best_balanced)
                is_best_ov = bool(np.isfinite(ov) and ov > best_overall)
                meta_s = {"step": cur_step, "val": vres, "config": cfg_doc, "polarity": args.polarity, "adducts": adducts_meta}
                if is_best_bal:
                    best_balanced = bal
                    net.save(out / "best.pt", meta_s)
                if is_best_ov:
                    best_overall = ov
                    net.save(out / "best_overall.pt", meta_s)
                top_k_mgr.record(net, cur_step, bal, meta_s)
                V2.log(f"step {cur_step} val (best_bal={is_best_bal}, smooth={bal:.6f}, best_ov={is_best_ov}): {json.dumps(vres)}")
                write_log({"step": cur_step, "seconds": round(time.time() - t0, 1), "val": vres, "is_best_bal": is_best_bal, "is_best_ov": is_best_ov})

            if is_eval_step or is_stop_step:
                if meta_s is None:
                    meta_s = {"step": cur_step, "config": cfg_doc, "polarity": args.polarity, "adducts": adducts_meta}
                net.save(out / "last.pt", meta_s)
                state_tmp = out / "train_state.pt.tmp"
                state_payload = {
                    "step": cur_step,
                    "best_balanced": best_balanced,
                    "best_overall": best_overall,
                    "selection_smoother": smoother.state_dict(),
                    "top_k_manager": top_k_mgr.state_dict(),
                    "model_path": str(out / "last.pt"),
                    "teacher_path": str(teacher_ckpt_path),
                    "optimizer_state": opt.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                }
                if is_cuda:
                    state_payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
                torch.save(state_payload, state_tmp)
                state_tmp.rename(out / "train_state.pt")

            if is_stop_step:
                break


if __name__ == "__main__":
    main()
