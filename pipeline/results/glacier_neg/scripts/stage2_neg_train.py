"""Stage 2 joint fragment-decoder + intensity-head GPU trainer for native negative-mode GLACIER (`s2_neg`).

Initializes from converged `s1_neg/best.pt`, unfreezes BOTH the fragment stage (`root_module`, `formula_mapper`,
`fragment_decoder`, `frag_card_mapper`) AND the intensity stage (`inten_root_module`, `inten_decoder`,
`inten_encoder`, `token_mapper`, `output_map`, `output_map_ext`, `output_ext_gate`), supervised jointly by:
  - exact negative-mode depth-<=3 MAGMa breakpoint BCE (Hungarian-matched across all 4 decoder layers),
  - light frozen-teacher distillation on unmatched slots (`distill_weight = 0.10`, lighter than positive mode so
    negative-mode fragmentation bonds adapt cleanly without slot collapse), and
  - matched-peak spectral cosine on the model's own predicted fragments (`<= [M-H]- + 0.05 Da` for formate/Cl).

Usage:
  .venv/bin/python -I pipeline/results/glacier_neg/scripts/stage2_neg_train.py \
      --name s2_neg --init build/glacier_neg/stage1/s1_neg/best.pt \
      --labels build/glacier_neg/stage2/labels/labels.parquet --steps 25000 --device cuda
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
import stage2_train as S2POS  # noqa: E402
import train as S1POS  # noqa: E402
import train_neg as S1NEG  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    TrainableGLACIER,
    features_of,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402


class NegStage2BatchDataset(torch.utils.data.Dataset):
    """On-the-fly CPU Graphormer featurization + negative-mode adduct conditioning + compact Stage 2 breakpoint targets."""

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
        row_store: S2POS.CompactLabelStore | None = None,
        mol_store: S2POS.CompactLabelStore | None = None,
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
            if self.cut_precursor:
                cut = min(C.neg_term_cut(pmz, ad), S1NEG.UPPER - 1e-6)
            else:
                cut = C.neg_full_cut(pmz, ad, max_mz=S1NEG.UPPER)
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
            if bp_targets is not None:
                nat = int(f["g"]["num_atoms"])
                bp_targets.append(
                    S2POS._unpack_targets(r, int(self.mol_ids[r]), nat, self.row_store, self.mol_store, self.use_mol_union)
                )

        if not kept_rows:
            return None
        n = len(kept_rows)
        batch = prepare(feats, en_list, ad_list, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((n, S1NEG.MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((n, S1NEG.MAX_PEAKS), dtype=torch.float32)
        for j, (mz, w) in enumerate(zip(tgt_mzs, tgt_ws)):
            k = min(len(mz), S1NEG.MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * S1NEG.SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
        cut_bin = torch.tensor([int(math.floor(c * S1NEG.SCALE)) + 1 for c in cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
            "bp_targets": bp_targets,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="s2_neg")
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--labels", default=str(C.STAGE2_DIR / "labels" / "labels.parquet"))
    ap.add_argument("--out-root", default=str(C.STAGE2_DIR))
    ap.add_argument("--init", required=True)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--cut-precursor", action="store_true")
    ap.add_argument("--precursor-weight", type=float, default=1.0, help="weight on precursor-region peaks (e.g. 0.25 to avoid Orbitrap [M+Cl]- precursor dominance)")
    ap.add_argument("--timstof-cl-weight", type=float, default=1.0, help="sampling multiplier for timsTOF [M+Cl]- rows")
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frag-enc-lr", type=float, default=2e-5)
    ap.add_argument("--frag-dec-lr", type=float, default=5e-5)
    ap.add_argument("--inten-enc-lr", type=float, default=1.5e-5)
    ap.add_argument("--inten-dec-lr", type=float, default=3e-5)
    ap.add_argument("--gate-lr", type=float, default=2e-3)
    ap.add_argument("--frag-weight", type=float, default=0.15)
    ap.add_argument("--distill-weight", type=float, default=0.10)
    ap.add_argument("--tau", type=float, default=S2POS.LINSAT_TAU)
    ap.add_argument("--freeze-frag-encoder", action="store_true")
    ap.add_argument("--no-mol-union", action="store_true")
    ap.add_argument("--anchor-eval-mode", action="store_true", help="compute student distillation logits in eval (no-dropout) mode so step-0 distill is 0.0")
    ap.add_argument("--frag-grad-clip", type=float, default=1.0)
    ap.add_argument("--inten-grad-clip", type=float, default=1.0)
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

        C.log(f"Loading negative Stage 2 breakpoint labels from {args.labels}...")
        row_store, mol_store, mol_ids = S2POS.load_label_store(Path(args.labels), df)
        labelled_mask = row_store.row_to_pos >= 0

        peak_col = "n_peaks_frag" if args.cut_precursor else "n_peaks_full"
        valid_rows = (df[peak_col] > 0).to_numpy()
        train_idx = np.flatnonzero((df["split"] == "train").to_numpy() & valid_rows & labelled_mask)
        val_idx = np.flatnonzero((df["split"] == "val").to_numpy() & valid_rows)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = S1NEG.compute_neg_draw_weights(
            train_df,
            args.timstof_share,
            args.cho_weight,
            args.large_weight,
            args.np_weight,
            timstof_cl_weight=args.timstof_cl_weight,
        )
        train_batches = S1POS.build_size_bucketed_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, args.steps, args.batch, args.seed
        )
        val_batches = S1POS.build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.batch)
        bucket_weights = S1POS.effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), args.batch, S1POS.SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )

        C.log(
            f"Stage 2 {args.name}: device={args.device}, train_rows={len(train_idx):,} ({train_df['molecule_key'].nunique():,} mols), "
            f"val_rows={len(val_idx):,} ({df.iloc[val_idx]['molecule_key'].nunique():,} mols), "
            f"enveda180_draw={probs[train_df['ingest_lib'] == 'enveda-180'].sum():.3f}, "
            f"cho_draw={probs[train_df['cho_only']].sum():.3f}, large_draw={probs[train_df['heavy_atoms'] > 30].sum():.3f}, "
            f"scale_mb={args.scale_microbatch_loss}, anchor_eval={args.anchor_eval_mode}, prec_w={args.precursor_weight}, tims_cl_w={args.timstof_cl_weight}"
        )
        C.log(f"Effective size-bucket weights: {json.dumps(bucket_weights)}")

        start_step = 0
        best_balanced = -1e9
        best_overall = -1e9
        resume_state = None
        teacher_ckpt_path = args.teacher_ckpt or args.init
        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            net = TrainableGLACIER.load(resume_state["model_path"], device=args.device)
            start_step = int(resume_state["step"])
            best_balanced = float(resume_state["best_balanced"])
            best_overall = float(resume_state.get("best_overall", -1e9))
            teacher_ckpt_path = args.teacher_ckpt or resume_state.get("teacher_path", args.init)
            C.log(f"Resumed {args.name} from step {start_step} (best_balanced={best_balanced:.6f}, teacher={teacher_ckpt_path})")
        else:
            net = TrainableGLACIER.load(args.init, device=args.device)

        teacher = None
        if args.distill_weight > 0.0:
            t_src = TrainableGLACIER.load(teacher_ckpt_path, device="cpu")
            teacher = S2POS.FrozenFragmentTeacher(t_src).to(args.device)
            del t_src

        sm_arr = df["glacier_smiles"].to_numpy()
        ad_arr = df["adduct"].astype(str).to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        cho_arr = df["cho_only"].to_numpy(dtype=bool)

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        remaining_batches = train_batches[start_step:stop_target]
        train_ds = NegStage2BatchDataset(
            table_dir, remaining_batches, sm_arr, ad_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments,
            row_store=row_store, mol_store=mol_store, use_mol_union=not args.no_mol_union,
            precursor_weight=args.precursor_weight,
        )
        val_ds = NegStage2BatchDataset(
            table_dir, val_batches, sm_arr, ad_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments, row_store=None, precursor_weight=1.0,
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

        opt, params = S2POS.make_stage2_optimizer(
            net,
            frag_enc_lr=args.frag_enc_lr,
            frag_dec_lr=args.frag_dec_lr,
            inten_enc_lr=args.inten_enc_lr,
            inten_dec_lr=args.inten_dec_lr,
            gate_lr=args.gate_lr,
            weight_decay=args.weight_decay,
            freeze_frag_encoder=args.freeze_frag_encoder,
        )
        frag_params, inten_params = S2POS.split_stage2_param_groups(net)
        base_lrs = [g["lr"] for g in opt.param_groups]
        if resume_state is not None:
            opt.load_state_dict(resume_state["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        st[k] = v.to(args.device)

        sel_weights = tuple(float(w) for w in args.selection_weights)
        smoother = S1POS.SelectionSmoother.from_state_dict(
            resume_state.get("selection_smoother") if resume_state else None,
            default_window=args.selection_smooth_window,
        )
        top_k_mgr = S1POS.TopKCheckpointManager.from_state_dict(
            out,
            resume_state.get("top_k_manager") if resume_state else None,
            default_k=args.keep_top_k,
        )

        C.log(
            f"Stage 2 trainable params: {sum(p.numel() for p in params):,} "
            f"(frag={sum(p.numel() for p in frag_params):,}, inten={sum(p.numel() for p in inten_params):,}) | "
            f"losses={list(net.losses)} | own_encoder={net.own_encoder} | gate_type={net.gate_type} | "
            f"adduct_ions={net.adduct_ion_channels} | frag_w={args.frag_weight} | distill_w={args.distill_weight} | tau={args.tau}"
        )
        net.dropout_joint(True, True)
        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = S1NEG.evaluate_validation_neg(
                net, val_loader, df, peaks_mz, peaks_it, offsets, args.device, track_frag_cov=True, selection_weights=sel_weights
            )
            net.dropout_joint(True, True)
            best_balanced = float(vres["balanced_score"]) if np.isfinite(vres.get("balanced_score", float("nan"))) else -1e9
            best_overall = float(vres["cos_term_mol"]) if np.isfinite(vres.get("cos_term_mol", float("nan"))) else -1e9
            C.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": vars(args), "polarity": "negative", "adducts": list(C.NEG_ADDUCTS)}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)
            net.save(out / "best_overall.pt", meta0)

        run_spec, run_cho, run_fm, run_fd, n_all, n_cho, n_steps = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
        run_gn_frag = run_gn_inten = run_clip_frag = run_clip_inten = 0.0
        t_last = time.time()

        for offset_step, item in enumerate(train_loader, start=1):
            step = start_step + offset_step
            if item is None:
                continue
            sc = S1POS.lr_scale(step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            batch = to_device(item["batch"], args.device)
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)

            prop = net.proposals_with_logits(batch)
            masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
            spec_losses = S1POS.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            spec_mb_scale = S1POS.microbatch_loss_scale(
                len(spec_losses), args.batch, grad_accum=1, enabled=args.scale_microbatch_loss
            )
            spec_loss = spec_losses.mean() * spec_mb_scale

            frag_loss_raw, fparts = S2POS.compute_stage2_frag_loss(
                net,
                batch,
                prop,
                item["bp_targets"],
                teacher,
                tau=args.tau,
                distill_weight=args.distill_weight,
                anchor_eval_mode=args.anchor_eval_mode,
            )
            frag_mb_scale = S1POS.microbatch_loss_scale(
                int(fparts.get("n_valid", len(spec_losses))), args.batch, grad_accum=1, enabled=args.scale_microbatch_loss
            )
            loss = spec_loss + args.frag_weight * (frag_loss_raw * frag_mb_scale)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_info = S2POS.clip_stage2_grad_norms(
                frag_params, inten_params, frag_max_norm=args.frag_grad_clip, inten_max_norm=args.inten_grad_clip
            )
            opt.step()
            net.clamp_gates_()

            with torch.no_grad():
                l_cpu = spec_losses.detach().cpu().numpy()
                r_cpu = item["rows"].numpy()
                is_cho = cho_arr[r_cpu]
                run_spec += float(l_cpu.sum())
                n_all += len(l_cpu)
                run_fm += fparts["frag_match"]
                run_fd += fparts["frag_distill"]
                run_gn_frag += clip_info["grad_norm_frag"]
                run_gn_inten += clip_info["grad_norm_inten"]
                run_clip_frag += clip_info["clipped_frag"]
                run_clip_inten += clip_info["clipped_inten"]
                n_steps += 1
                if is_cho.any():
                    run_cho += float(l_cpu[is_cho].sum())
                    n_cho += int(is_cho.sum())

            if step % args.log_every == 0 or step == args.steps or step == stop_target:
                el = time.time() - t_last
                denom_st = max(1, n_steps)
                gs = net.gate_summary()
                gate_vals = gs["ext_gate"]
                rec = {
                    "step": step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / denom_st, 4),
                    "lr_scale": round(sc, 6),
                    "train_spec_loss": round(run_spec / max(n_all, 1), 6),
                    "train_spec_cho": round(run_cho / max(n_cho, 1), 6) if n_cho else None,
                    "train_frag_match": round(run_fm / denom_st, 5),
                    "train_frag_distill": round(run_fd / denom_st, 5),
                    "grad_norm_frag": round(run_gn_frag / denom_st, 4),
                    "grad_norm_inten": round(run_gn_inten / denom_st, 4),
                    "clip_rate_frag": round(run_clip_frag / denom_st, 4),
                    "clip_rate_inten": round(run_clip_inten / denom_st, 4),
                    **gs,
                }
                C.log(
                    f"step {step}/{args.steps}: spec={rec['train_spec_loss']:.4f} "
                    f"(cho={rec['train_spec_cho'] if rec['train_spec_cho'] is not None else 'n/a'}) "
                    f"frag_m={rec['train_frag_match']:.3f} dist={rec['train_frag_distill']:.4f} "
                    f"gn=(f:{rec['grad_norm_frag']:.2f},i:{rec['grad_norm_inten']:.2f}) "
                    f"{rec['sec_per_step']:.3f}s/step gate={gate_vals}"
                )
                write_log(rec)
                run_spec, run_cho, run_fm, run_fd, n_all, n_cho, n_steps = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
                run_gn_frag = run_gn_inten = run_clip_frag = run_clip_inten = 0.0
                t_last = time.time()

            if step % args.eval_every == 0 or step == args.steps or step == stop_target:
                vres = S1NEG.evaluate_validation_neg(
                    net, val_loader, df, peaks_mz, peaks_it, offsets, args.device, track_frag_cov=True, selection_weights=sel_weights
                )
                net.dropout_joint(True, True)
                raw_bal = float(vres.get("balanced_score", float("nan")))
                bal = smoother.update(raw_bal)
                vres["selection_score_raw"] = round(raw_bal, 6) if np.isfinite(raw_bal) and raw_bal > S1POS.INVALID_SCORE_SENTINEL else None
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
                        "selection_smoother": smoother.state_dict(),
                        "top_k_manager": top_k_mgr.state_dict(),
                        "model_path": str(out / "last.pt"),
                        "teacher_path": str(teacher_ckpt_path),
                        "optimizer_state": opt.state_dict(),
                    },
                    state_tmp,
                )
                state_tmp.rename(out / "train_state.pt")
                C.log(f"step {step} val (best_bal={is_best_bal}, smooth={bal:.6f}, best_ov={is_best_ov}): {json.dumps(vres)}")
                write_log({"step": step, "seconds": round(time.time() - t0, 1), "val": vres, "is_best_bal": is_best_bal, "is_best_ov": is_best_ov})


if __name__ == "__main__":
    main()
