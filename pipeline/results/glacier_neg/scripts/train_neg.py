"""Stage 1 GPU trainer for native negative-mode timsTOF GLACIER (`s1_neg`).

Trains the full intensity stage (`inten_root_module` + `inten_decoder` + `inten_encoder` + `token_mapper` +
`output_map` + `output_map_ext` + `output_ext_gate`) across all 4 negative adducts (`[M-H]-`, `[M+CH2O2-H]-`,
`[M+Cl]-`, `[M-H2O-H]-`) and 4 negative neutral-loss channels (`H2O`, `2H2O`, `CO2`, `CO`), scoring formate/Cl
spectra below `[M-H]- + 0.05 Da` and `[M-H]-`/`[M-H2O-H]-` below `precursor + 0.05 Da`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_neg/scripts/train_neg.py --name s1_neg --steps 25000 --device cuda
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import neg_common as C  # noqa: E402
import train as S1  # noqa: E402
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

NUM_BINS = C.GLACIER_NUM_BINS
UPPER = C.GLACIER_UPPER_LIMIT
SCALE = C.GLACIER_SCALE
MAX_PEAKS = C.FULL_TOP


def compute_neg_draw_weights(
    df: pd.DataFrame,
    timstof_share: float = 0.35,
    cho_weight: float = 5.0,
    large_weight: float = 2.0,
    np_weight: float = 1.5,
    timstof_cl_weight: float = 1.0,
) -> np.ndarray:
    """Per-molecule balanced draw weights for negative-mode training with C,H,O, large NP, rare-adduct, and timsTOF [M+Cl]- weighting."""
    _, mol_inv = np.unique(df["molecule_key"].to_numpy(), return_inverse=True)
    per_mol = np.bincount(mol_inv)
    cho = df["cho_only"].to_numpy(dtype=bool)
    large = df["heavy_atoms"].to_numpy() > 30
    libs = df["ingest_lib"].astype(str).to_numpy()
    adducts = df["adduct"].astype(str).to_numpy()
    is_tims = libs == "enveda-180"
    is_np = np.isin(libs, list(C.NP_LIBS)) & (~is_tims)

    tw = float(timstof_cl_weight)
    if not math.isfinite(tw) or tw < 0.0:
        raise ValueError(f"timstof_cl_weight must be a finite number >= 0, got {timstof_cl_weight}")
    adduct_mult = np.ones(len(df), dtype=np.float64)
    adduct_mult[adducts == "[M+CH2O2-H]-"] = 1.15
    adduct_mult[adducts == "[M+Cl]-"] = 1.35
    adduct_mult[adducts == "[M-H2O-H]-"] = 5.0
    if tw != 1.0:
        is_tims_inst = (
            df["instrument_class"].astype(str).to_numpy() == "timsTOF"
            if "instrument_class" in df.columns
            else is_tims
        )
        adduct_mult[(adducts == "[M+Cl]-") & is_tims_inst] *= tw

    w = np.ones(len(df), dtype=np.float64)
    w *= np.where(cho, cho_weight, 1.0)
    w *= np.where(large & (~is_tims), large_weight, 1.0)
    w *= np.where(is_np, np_weight, 1.0)
    w *= adduct_mult
    w /= per_mol[mol_inv]
    if is_tims.any() and (~is_tims).any():
        tims_sum = float(w[is_tims].sum())
        other_sum = float(w[~is_tims].sum())
        if tims_sum > 0.0 and other_sum > 0.0:
            w[is_tims] *= timstof_share / tims_sum
            w[~is_tims] *= (1.0 - timstof_share) / other_sum
    tot = float(w.sum())
    if tot <= 0.0:
        return np.full(len(df), 1.0 / max(1, len(df)), dtype=np.float64)
    return w / tot


class NegSpectrumBatchDataset(torch.utils.data.Dataset):
    """On-the-fly CPU Graphormer featurization for negative-mode spectra across all 4 negative adducts."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        adducts: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        cut_precursor: bool,
        inten_instruments: tuple[str, ...] = INTEN_INSTRUMENTS,
        cache_max_mols: int = 4000,
        precursor_weight: float = 1.0,
    ):
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.adducts = adducts
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.cut_precursor = bool(cut_precursor)
        self.inten_instruments = tuple(inten_instruments)
        self.cache_max_mols = int(cache_max_mols)
        self.precursor_weight = float(precursor_weight)
        self._mz = None
        self._it = None
        self._off = None
        self._cache: collections.OrderedDict[str, dict | None] | None = None

    def _init_worker(self):
        if self._mz is None:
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
            if self.cut_precursor:
                cut = min(C.neg_term_cut(pmz, ad), UPPER - 1e-6)
                m = mz <= cut
                mz, it = mz[m], it[m]
            else:
                cut = C.neg_full_cut(pmz, ad, max_mz=UPPER)
                m = mz <= cut
                mz, it = mz[m], it[m]
            if len(mz) == 0:
                continue
            tcut = C.neg_term_cut(pmz, ad)
            w = C.weight_target_peaks(mz, it, tcut, precursor_weight=1.0 if self.cut_precursor else self.precursor_weight)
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
        }


@torch.no_grad()
def evaluate_validation_neg(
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
    """Evaluate strictly on the 2% held-out negative validation split (cosines, per-adduct breakdown, optional frag_cov)."""
    net.dropout_joint(False, False)
    t0 = time.time()
    loss_sum = 0.0
    n_tot = 0
    row_records = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in val_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], device)
            cut_bin = item["cut_bin"].to(device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(device, non_blocking=True)
            tgt_w = item["tgt_w"].to(device, non_blocking=True)
            prop = net.proposals(batch)
            masses, inten, valid_pos, counts = net.spectrum_rows(batch, prop=prop)
            losses = S1.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            loss_sum += float(losses.sum().item())
            n_tot += len(losses)

            cand_m_list = net.valid_candidate_masses(batch, prop=prop, extra_losses=net.losses) if track_frag_cov else None

            rows_cpu = item["rows"].tolist()
            counts_cpu = counts.detach().cpu().tolist()
            m_cpu = masses.detach().cpu()
            i_cpu = inten.detach().cpu()
            l_cpu = losses.detach().cpu().tolist()
            for j, r in enumerate(rows_cpu):
                smz, sit = merged(net, m_cpu[j], i_cpu[j], counts_cpu[j])
                a, b = int(offsets[r]), int(offsets[r + 1])
                pmz = float(df_all["precursor_mz"].iat[r])
                ad = str(df_all["adduct"].iat[r])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                fv = C.neg_full_cleaned_peaks(rmz, rit, pmz, ad)
                cos_full = C.cosine_against_sim(fv[0], fv[1], fv[2], smz, sit) if fv is not None else float("nan")
                tv = C.neg_term_peaks(rmz, rit, pmz, ad)
                if tv is not None:
                    t_cut, t_mz, t_w, t_it = tv
                    cos_term = C.cosine_against_sim(t_cut, t_mz, t_w, smz, sit)
                    frag_cov = C.coverage_forward(t_mz, t_it, cand_m_list[j][cand_m_list[j] <= t_cut]) if cand_m_list is not None else float("nan")
                else:
                    cos_term = float("nan")
                    frag_cov = float("nan")
                row_records.append((
                    str(df_all["molecule_key"].iat[r]),
                    str(df_all["ingest_lib"].iat[r]),
                    ad,
                    bool(df_all["cho_only"].iat[r]),
                    int(df_all["heavy_atoms"].iat[r]),
                    int(counts_cpu[j]),
                    float(l_cpu[j]),
                    cos_full,
                    cos_term,
                    frag_cov,
                ))
    if not row_records:
        return {"n_spectra": 0, "n_molecules": 0, "seconds": round(time.time() - t0, 1)}
    vdf = pd.DataFrame(
        row_records,
        columns=["molecule_key", "ingest_lib", "adduct", "cho_only", "heavy_atoms", "n_frags", "loss", "cos_full", "cos_term", "frag_cov"],
    )
    mol_agg = vdf.groupby("molecule_key", as_index=False).agg(
        loss=("loss", "mean"),
        cos_full=("cos_full", "mean"),
        cos_term=("cos_term", "mean"),
        frag_cov=("frag_cov", "mean"),
        n_frags=("n_frags", "mean"),
        cho_only=("cho_only", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        is_enveda180=("ingest_lib", lambda x: (x == "enveda-180").any()),
    )
    m_env = mol_agg["is_enveda180"]
    m_oth = ~m_env
    m_cho = mol_agg["cho_only"]
    m_chol = m_cho & (mol_agg["heavy_atoms"] > 30)

    env_ct = float(mol_agg.loc[m_env, "cos_term"].mean()) if m_env.any() else float("nan")
    oth_ct = float(mol_agg.loc[m_oth, "cos_term"].mean()) if m_oth.any() else float("nan")
    cho_ct = float(mol_agg.loc[m_cho, "cos_term"].mean()) if m_cho.any() else float("nan")
    chol_ct = float(mol_agg.loc[m_chol, "cos_term"].mean()) if m_chol.any() else float("nan")
    balanced = S1.compute_balanced_score(env_ct, oth_ct, cho_ct, float(mol_agg["cos_term"].mean()), weights=selection_weights)
    by_adduct = {
        str(ad): round(float(g["cos_term"].mean()), 5)
        for ad, g in vdf.groupby("adduct")
        if g["cos_term"].notna().any()
    }

    out = {
        "n_spectra": int(n_tot),
        "n_molecules": int(len(mol_agg)),
        "val_loss_spec": round(loss_sum / max(n_tot, 1), 6),
        "val_loss_mol": round(float(mol_agg["loss"].mean()), 6),
        "cos_full_mol": round(float(mol_agg["cos_full"].mean()), 6),
        "cos_term_mol": round(float(mol_agg["cos_term"].mean()), 6),
        "balanced_score": round(float(balanced), 6),
        "enveda180_cos_term": round(env_ct, 6) if np.isfinite(env_ct) else None,
        "other_cos_term": round(oth_ct, 6) if np.isfinite(oth_ct) else None,
        "cho_cos_term": round(cho_ct, 6) if np.isfinite(cho_ct) else None,
        "cho_large_cos_term": round(chol_ct, 6) if np.isfinite(chol_ct) else None,
        "by_adduct_cos_term": by_adduct,
        "mean_n_frags": round(float(mol_agg["n_frags"].mean()), 2),
        "seconds": round(time.time() - t0, 1),
    }
    if track_frag_cov:
        out["frag_cov_all"] = round(float(mol_agg["frag_cov"].mean()), 5)
        out["frag_cov_cho"] = round(float(mol_agg.loc[m_cho, "frag_cov"].mean()), 5) if m_cho.any() else None
        out["frag_cov_cho_large"] = round(float(mol_agg.loc[m_chol, "frag_cov"].mean()), 5) if m_chol.any() else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="s1_neg")
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--out-root", default=str(C.STAGE1_DIR))
    ap.add_argument("--release-ckpt", default=str(C.GLACIER_CKPT))
    ap.add_argument("--init", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--losses", nargs="*", default=list(C.NEG_LOSSES))
    ap.add_argument("--own-encoder", action="store_true", default=True)
    ap.add_argument("--no-own-encoder", dest="own_encoder", action="store_false")
    ap.add_argument("--gate-type", choices=VALID_GATE_TYPES, default="tanh", help="neutral-loss/adduct gate activation ('tanh' or 'softplus')")
    ap.add_argument("--adduct-ion-channels", action="store_true", help="enable explicit HCOO-, Cl-, and [F+Cl]- negative-mode channels")
    ap.add_argument("--no-cl-fragment-channel", dest="cl_fragment_channel", action="store_false", default=True, help="disable [F+Cl]- fragment channel when --adduct-ion-channels is set")
    ap.add_argument("--cut-precursor", action="store_true")
    ap.add_argument("--precursor-weight", type=float, default=1.0, help="weight on precursor-region peaks (e.g. 0.25 to avoid Orbitrap [M+Cl]- precursor dominance)")
    ap.add_argument("--timstof-cl-weight", type=float, default=1.0, help="sampling multiplier for timsTOF [M+Cl]- rows")
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--encoder-lr", type=float, default=5e-5)
    ap.add_argument("--gate-lr", type=float, default=5e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01, help="cosine LR decay floor as fraction of base LR")
    ap.add_argument("--scale-microbatch-loss", action="store_true", default=True, help="scale microbatch loss by len(batch)/batch to eliminate size-bucket distortion")
    ap.add_argument("--no-scale-microbatch-loss", dest="scale_microbatch_loss", action="store_false")
    ap.add_argument("--selection-smooth-window", type=int, default=2, help="rolling-mean eval window for checkpoint selection (1 = raw)")
    ap.add_argument("--keep-top-k", type=int, default=3, help="retain top-K validation checkpoints on disk (0 = disabled)")
    ap.add_argument("--selection-weights", nargs=3, type=float, default=[0.45, 0.40, 0.15], metavar=("W_ENV", "W_OTH", "W_CHO"))
    ap.add_argument("--timstof-share", type=float, default=0.35)
    ap.add_argument("--cho-weight", type=float, default=5.0)
    ap.add_argument("--large-weight", type=float, default=2.0)
    ap.add_argument("--np-weight", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    table_dir = Path(args.table)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)

    with lock(out):
        C.write_json(vars(args), out / "config.json")
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        peak_col = "n_peaks_frag" if args.cut_precursor else "n_peaks_full"
        valid_rows = (df[peak_col] > 0).to_numpy()
        train_idx = np.flatnonzero((df["split"] == "train").to_numpy() & valid_rows)
        val_idx = np.flatnonzero((df["split"] == "val").to_numpy() & valid_rows)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = compute_neg_draw_weights(
            train_df,
            args.timstof_share,
            args.cho_weight,
            args.large_weight,
            args.np_weight,
            timstof_cl_weight=args.timstof_cl_weight,
        )
        train_batches = S1.build_size_bucketed_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, args.steps, args.batch, args.seed
        )
        val_batches = S1.build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.batch)
        bucket_weights = S1.effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), args.batch, S1.SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )

        ad_shares = {ad: round(float(probs[train_df["adduct"] == ad].sum()), 4) for ad in C.NEG_ADDUCTS if (train_df["adduct"] == ad).any()}
        C.log(
            f"Stage 1 {args.name}: device={args.device}, train_rows={len(train_idx):,} ({train_df['molecule_key'].nunique():,} mols), "
            f"val_rows={len(val_idx):,} ({df.iloc[val_idx]['molecule_key'].nunique():,} mols), "
            f"enveda180_draw={probs[train_df['ingest_lib'] == 'enveda-180'].sum():.3f}, "
            f"cho_draw={probs[train_df['cho_only']].sum():.3f}, adduct_draw={ad_shares}, "
            f"scale_mb={args.scale_microbatch_loss}, prec_w={args.precursor_weight}, tims_cl_w={args.timstof_cl_weight}, min_lr={args.min_lr_ratio}"
        )
        C.log(f"Effective size-bucket weights: {json.dumps(bucket_weights)}")

        start_step = 0
        best_balanced = -1e9
        best_overall = -1e9
        resume_state = None
        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            net = TrainableGLACIER.load(resume_state["model_path"], device=args.device)
            start_step = int(resume_state["step"])
            best_balanced = float(resume_state.get("best_balanced", resume_state.get("best_val_metric", -1e9)))
            best_overall = float(resume_state.get("best_overall", -1e9))
            C.log(f"Resumed {args.name} from step {start_step} (best_balanced={best_balanced:.6f})")
        elif args.init:
            net = TrainableGLACIER.load(args.init, device=args.device)
        else:
            net = TrainableGLACIER.from_release(
                args.release_ckpt,
                losses=args.losses,
                own_encoder=args.own_encoder,
                inten_instruments=INTEN_INSTRUMENTS,
                gate_type=args.gate_type,
                adduct_ion_channels=args.adduct_ion_channels,
                cl_fragment_channel=args.cl_fragment_channel if args.adduct_ion_channels else False,
            ).to(args.device)

        sm_arr = df["glacier_smiles"].to_numpy()
        ad_arr = df["adduct"].astype(str).to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        cho_arr = df["cho_only"].to_numpy(dtype=bool)

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        remaining_batches = train_batches[start_step:stop_target]
        train_ds = NegSpectrumBatchDataset(
            table_dir, remaining_batches, sm_arr, ad_arr, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments, precursor_weight=args.precursor_weight,
        )
        val_ds = NegSpectrumBatchDataset(
            table_dir, val_batches, sm_arr, ad_arr, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments, precursor_weight=1.0,
        )
        pin_mem = args.device.startswith("cuda") and torch.cuda.is_available()
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=4 if args.workers else None, persistent_workers=bool(args.workers), pin_memory=pin_mem,
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=2 if args.workers else None, persistent_workers=False, pin_memory=pin_mem,
        )

        opt, params = S1.make_optimizer(net, args.lr, args.encoder_lr, args.gate_lr, args.weight_decay)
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

        C.log(
            f"Trainable params: {sum(p.numel() for p in params):,} | losses={list(net.losses)} | "
            f"own_encoder={net.own_encoder} | gate_type={net.gate_type} | adduct_ions={net.adduct_ion_channels} | "
            f"inten_instruments={list(net.inten_instruments)} | sel_weights={sel_weights}"
        )
        net.dropout(True)
        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = evaluate_validation_neg(
                net, val_loader, df, peaks_mz, peaks_it, offsets, args.device, track_frag_cov=True, selection_weights=sel_weights
            )
            net.dropout(True)
            best_balanced = float(vres["balanced_score"]) if np.isfinite(vres.get("balanced_score", float("nan"))) else -1e9
            best_overall = float(vres["cos_term_mol"]) if np.isfinite(vres.get("cos_term_mol", float("nan"))) else -1e9
            C.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": vars(args), "polarity": "negative", "adducts": list(C.NEG_ADDUCTS)}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)
            net.save(out / "best_overall.pt", meta0)

        run_loss, run_cho, n_all, n_cho, n_steps = 0.0, 0.0, 0, 0, 0
        t_last = time.time()

        for offset_step, item in enumerate(train_loader, start=1):
            step = start_step + offset_step
            if item is None:
                continue
            sc = S1.lr_scale(step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            batch = to_device(item["batch"], args.device)
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)

            masses, inten, valid_pos, _ = net.spectrum_rows(batch)
            losses = S1.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            mb_scale = S1.microbatch_loss_scale(len(losses), args.batch, grad_accum=1, enabled=args.scale_microbatch_loss)
            loss = losses.mean() * mb_scale

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            net.clamp_gates_()

            with torch.no_grad():
                l_cpu = losses.detach().cpu().numpy()
                r_cpu = item["rows"].numpy()
                is_cho = cho_arr[r_cpu]
                run_loss += float(l_cpu.sum())
                n_all += len(l_cpu)
                n_steps += 1
                if is_cho.any():
                    run_cho += float(l_cpu[is_cho].sum())
                    n_cho += int(is_cho.sum())

            if step % args.log_every == 0 or step == args.steps or step == stop_target:
                el = time.time() - t_last
                gs = net.gate_summary()
                gate_vals = gs["ext_gate"]
                rec = {
                    "step": step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / max(1, n_steps), 4),
                    "lr": round(opt.param_groups[0]["lr"], 8),
                    "train_loss": round(run_loss / max(n_all, 1), 6),
                    "train_loss_cho": round(run_cho / max(n_cho, 1), 6) if n_cho else None,
                    **gs,
                }
                C.log(
                    f"step {step}/{args.steps}: loss={rec['train_loss']:.4f} "
                    f"(cho={rec['train_loss_cho'] if rec['train_loss_cho'] is not None else 'n/a'}) "
                    f"lr={rec['lr']:.2e} {rec['sec_per_step']:.3f}s/step gate={gate_vals}"
                )
                write_log(rec)
                run_loss, run_cho, n_all, n_cho, n_steps = 0.0, 0.0, 0, 0, 0
                t_last = time.time()

            if step % args.eval_every == 0 or step == args.steps or step == stop_target:
                vres = evaluate_validation_neg(
                    net, val_loader, df, peaks_mz, peaks_it, offsets, args.device, track_frag_cov=False, selection_weights=sel_weights
                )
                net.dropout(True)
                raw_bal = float(vres.get("balanced_score", float("nan")))
                bal = smoother.update(raw_bal)
                vres["selection_score_raw"] = round(raw_bal, 6) if np.isfinite(raw_bal) and raw_bal > S1.INVALID_SCORE_SENTINEL else None
                vres["selection_score_smooth"] = round(bal, 6) if np.isfinite(bal) else None
                ov = float(vres.get("cos_term_mol", float("nan")))
                is_best_bal = bool(np.isfinite(bal) and bal > best_balanced)
                is_best_ov = bool(np.isfinite(ov) and ov > best_overall)
                meta_s = {"step": step, "val": vres, "config": vars(args), "polarity": "negative", "adducts": list(C.NEG_ADDUCTS)}
                if is_best_bal:
                    best_balanced = bal
                    net.save(out / "best.pt", meta_s)
                if is_best_ov:
                    best_overall = ov
                    net.save(out / "best_overall.pt", meta_s)
                net.save(out / "last.pt", meta_s)
                top_k_mgr.record(net, step, bal, meta_s)
                state_tmp = out / "train_state.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "best_balanced": best_balanced,
                        "best_overall": best_overall,
                        "best_val_metric": best_balanced,
                        "selection_smoother": smoother.state_dict(),
                        "top_k_manager": top_k_mgr.state_dict(),
                        "model_path": str(out / "last.pt"),
                        "optimizer_state": opt.state_dict(),
                    },
                    state_tmp,
                )
                state_tmp.rename(out / "train_state.pt")
                C.log(f"step {step} val (best_bal={is_best_bal}, smooth={bal:.6f}, best_ov={is_best_ov}): {json.dumps(vres)}")
                write_log({"step": step, "seconds": round(time.time() - t0, 1), "val": vres, "is_best_bal": is_best_bal, "is_best_ov": is_best_ov})


if __name__ == "__main__":
    main()
